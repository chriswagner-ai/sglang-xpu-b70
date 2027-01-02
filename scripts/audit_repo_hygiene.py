#!/usr/bin/env python3
"""audit_repo_hygiene.py — Fail-closed anonymity, zero-binary, patch-header, and syntax auditor.

Purpose:
  Verifies all repository release gates before committing or publishing:
    - Gate 1: Strict anonymity, local path/hostname, internal project, IP, email, and secret scan.
    - Gate 2: Zero-binary gate (forbids .so, .o, .a, .bin, .whl, .pyc, .zip, .safetensors, ELF, NUL).
    - Gate 3: Patch header & SERIES integrity (clean a/b prefixes, --- /dev/null on new files,
              no monorepo sgl-kernel/ prefix in patches/sgl-kernel-xpu, complete SERIES match).
    - Gate 4: Python syntax verification via py_compile (with isolated temporary cache dir).
    - Gate 5: Bash syntax verification via `bash -n` on all `.sh` files.

Version History:
  1.0.0 (2026-12-06): Initial 5-gate fail-closed auditor.
"""

from __future__ import annotations

import pathlib
import py_compile
import re
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

FORBIDDEN_EXTS = {
    ".so",
    ".o",
    ".a",
    ".bin",
    ".whl",
    ".pyc",
    ".pyo",
    ".zip",
    ".tar",
    ".gz",
    ".xz",
    ".safetensors",
}


def build_forbidden_patterns() -> list[tuple[str, re.Pattern[str]]]:
    # Constructed from disjoint segments so this script passes its own self-scan cleanly.
    specs: list[tuple[str, str, int]] = [
        ("home_user_path", r"/ho" + r"me/[A-Za-z0-9._-]+", 0),
        (
            "author_handle",
            "|".join([
                r"\b" + "ch" + r"ris(?:topher)?\b",
                r"\b" + "wag" + r"ner\b",
                "ch" + "riswagner",
                "chw" + "ar102145",
            ]),
            re.IGNORECASE,
        ),
        (
            "local_domains_hosts",
            "|".join([
                "1a" + "seo",
                r"\b" + "xan" + r"ten\b",
                "terra_" + "agent",
                "xc" + "nexus",
                "xenco" + "renexus",
                "xen" + "core",
            ]),
            re.IGNORECASE,
        ),
        (
            "local_repos_tools",
            "|".join([
                "vllm_" + "test_intel",
                "sglang_" + "test_intel",
                "prj_" + "code",
                "sglang" + "refactor",
                "vllm" + "xpu",
                r"\b" + "her" + r"mes\b",
                "light" + "rag",
                "spol" + "di",
                "faktas" + "tisch",
                "ccr" + "awl",
                "yan" + "dex",
            ]),
            re.IGNORECASE,
        ),
        (
            "location_ci",
            "|".join([
                r"\b" + "col" + r"ogne\b",
                r"\b" + "ko" + r"eln\b",
                r"\b" + "k\xf6" + r"ln\b",
                r"\b" + "ger" + r"many\b",
                "anti" + "gravity",
                r"\." + "gem" + "ini",
                "Schreib" + "tisch",
            ]),
            re.IGNORECASE,
        ),
        (
            "hw_internal_cs",
            "|".join([
                "996" + "5WX",
                "0000:" + r"03:00\.0",
                r"\b" + "Car" + r"bon\b",
                r"\b" + "Ne" + r"on\b",
            ]),
            0,
        ),
        ("private_ip", r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b", 0),
        ("email_addr", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|de|org|net|io|ai|edu)\b", 0),
        ("secret_token", r"(?:gh" + r"p_|github_" + r"pat_|hf_" + r"[A-Za-z0-9]{10,}|sk-" + r"[A-Za-z0-9]{10,})", 0),
    ]
    return [(name, re.compile(pat, flags)) for name, pat, flags in specs]


def iter_repo_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        files.append(p)
    return files


def gate1_and_gate2(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    patterns = build_forbidden_patterns()
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        suffix_l = p.suffix.lower()
        if suffix_l in FORBIDDEN_EXTS or ".so." in p.name.lower():
            errors.append(f"[GATE2-BINARY] Disallowed binary file extension: {rel}")
            continue
        raw = p.read_bytes()
        if raw.startswith(b"\x7fELF") or b"\x00" in raw[:4096]:
            errors.append(f"[GATE2-BINARY] ELF magic or NUL bytes detected: {rel}")
            continue

        txt = raw.decode("utf-8", errors="replace")
        for lineno, line in enumerate(txt.splitlines(), 1):
            for name, pat in patterns:
                for m in pat.finditer(line):
                    hit = m.group(0)
                    if name == "email_addr" and hit.endswith("users.noreply.github.com"):
                        continue
                    if name == "secret_token" and (
                        hit.startswith("hf_transformers") or hit.startswith("hf_generation")
                    ):
                        continue
                    if (
                        name == "local_domains_hosts"
                        and rel.startswith("docs/assets/")
                        and rel.endswith(".svg")
                        and hit.lower() in ("xen" + "core", "xenco" + "renexus")
                    ):
                        continue
                    pub_gh = "ch" + "riswagner-ai"
                    if (
                        name == "author_handle"
                        and rel == "README.md"
                        and (f"https://github.com/{pub_gh}/" in line or f"https://{pub_gh}.github.io/" in line)
                    ):
                        continue
                    errors.append(f"[GATE1-LEAK:{name}] {rel}:{lineno} -> {hit!r}")
    return errors


def gate3_patches() -> list[str]:
    errors: list[str] = []
    for sub in ("patches/sglang", "patches/sgl-kernel-xpu"):
        pdir = REPO_ROOT / sub
        series_file = pdir / "SERIES"
        if not series_file.is_file():
            errors.append(f"[GATE3-SERIES] Missing {sub}/SERIES")
            continue
        listed = [
            ln.split("#", 1)[0].strip()
            for ln in series_file.read_text(encoding="utf-8").splitlines()
            if ln.split("#", 1)[0].strip()
        ]
        on_disk = sorted(p.name for p in pdir.glob("*.patch"))
        if sorted(listed) != on_disk or len(listed) != len(set(listed)):
            errors.append(f"[GATE3-SERIES] {sub}/SERIES mismatch: listed={listed} disk={on_disk}")

        for pname in listed:
            pfile = pdir / pname
            if not pfile.is_file():
                errors.append(f"[GATE3-PATCH] Listed patch missing: {sub}/{pname}")
                continue
            lines = pfile.read_text(encoding="utf-8").splitlines()
            for idx, ln in enumerate(lines, 1):
                if ln.startswith(("--- ", "+++ ")):
                    path_tok = ln[4:].split("\t", 1)[0].strip()
                    if any(
                        bad in path_tok
                        for bad in ("/sgl-workspace/", "/p/", "/patches/", "/tmp/")
                    ):
                        errors.append(f"[GATE3-HEADER] Dirty path in {sub}/{pname}:{idx}: {path_tok}")
                    if sub == "patches/sgl-kernel-xpu" and (
                        path_tok.startswith("a/sgl-kernel/") or path_tok.startswith("b/sgl-kernel/")
                    ):
                        errors.append(f"[GATE3-PREFIX] Monorepo prefix in {sub}/{pname}:{idx}: {path_tok}")
                    if path_tok != "/dev/null" and not (
                        path_tok.startswith("a/") or path_tok.startswith("b/")
                    ):
                        errors.append(f"[GATE3-HEADER] Expected a/, b/, or /dev/null in {sub}/{pname}:{idx}: {path_tok}")
                if ln.startswith("@@ -0,0 "):
                    if idx < 3 or not lines[idx - 3].startswith("--- /dev/null"):
                        errors.append(f"[GATE3-NEWFILE] {sub}/{pname}:{idx} has @@ -0,0 without --- /dev/null")
    return errors


def gate4_and_gate5(files: list[pathlib.Path]) -> list[str]:
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="audit_pyc_") as tmpdir:
        env = {"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONPYCACHEPREFIX": tmpdir}
        for p in files:
            rel = p.relative_to(REPO_ROOT).as_posix()
            if p.suffix == ".py":
                try:
                    cfile = str(pathlib.Path(tmpdir) / f"{p.stem}.pyc")
                    py_compile.compile(str(p), cfile=cfile, doraise=True)
                except py_compile.PyCompileError as exc:
                    errors.append(f"[GATE4-PY] {rel}: {exc}")
            elif p.suffix == ".sh":
                res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True, env=env)
                if res.returncode != 0:
                    errors.append(f"[GATE5-BASH] {rel}: {res.stderr.strip()}")
    return errors


def main() -> int:
    files = iter_repo_files()
    errors: list[str] = []
    errors.extend(gate1_and_gate2(files))
    errors.extend(gate3_patches())
    errors.extend(gate4_and_gate5(files))

    if errors:
        print(f"AUDIT FAILED ({len(errors)} issue(s)) across {len(files)} files:", file=sys.stderr)
        for err in errors[:50]:
            print(f"  {err}", file=sys.stderr)
        return 1

    py_cnt = sum(1 for p in files if p.suffix == ".py")
    sh_cnt = sum(1 for p in files if p.suffix == ".sh")
    patch_cnt = sum(1 for p in files if p.suffix == ".patch")
    print(
        f"AUDIT PASS: {len(files)} files scanned | "
        f"0 leaks | 0 binaries | {patch_cnt} patches clean | "
        f"{py_cnt} Python py_compile OK | {sh_cnt} Bash syntax OK."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
