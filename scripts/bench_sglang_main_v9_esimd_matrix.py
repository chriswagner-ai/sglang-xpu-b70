#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired Topology Matrix Harness: SGLang `main-v8` vs `main-v9-esimd`
across TP=1 (`dflash2` + `none`), TP=2 (`dflash2` + `HiCache=1`), and TP=4 (`dflash2`)
on Intel Arc Pro B70 (`BMG-G31` / Xe2) with `sglang-xpu:main-k090-neo2644`.

Persists BOTH:
  - Metrics scorecard (`main_v8_vs_main_v9_esimd_matrix.json`)
  - Complete raw completions sidecar (`main_v8_vs_main_v9_esimd_raw_outputs.jsonl`)

Usage:
  # Run all 4 topologies (requires built .so extensions via scripts/build_main_v9_esimd.sh):
  python3 scripts/bench_sglang_main_v9_esimd_matrix.py

  # Run a subset of topologies into a custom output directory:
  python3 scripts/bench_sglang_main_v9_esimd_matrix.py \
      --topos tp1_dflash2 tp1_none \
      --out-dir benchmarks/main_v8_vs_main_v9_esimd/local_run

Version History:
  1.0.0 (2027-01-02): Portable public harness with dynamic DRM PCI BDF discovery and
                      unified `serve_sglang_main_v9_esimd.sh` toggling (`main-v9` vs `main-v8`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_SCRIPT = REPO_ROOT / "scripts" / "serve_sglang_main_v9_esimd.sh"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmarks" / "main_v8_vs_main_v9_esimd" / "local_run"
DEFAULT_SERVED_MODEL = "Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound"

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def discover_card_bdfs() -> dict[int, str]:
    """Discover Intel GPU DRM card index -> PCI BDF dynamically (PCI-ID order, render-capable only)."""
    bdfs: list[str] = []
    for dev_link in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
        dev = Path(dev_link)
        vfile = dev / "vendor"
        drm_dir = dev / "drm"
        try:
            if not vfile.is_file() or vfile.read_text().strip().lower() != "0x8086":
                continue
            if not drm_dir.is_dir() or not any(p.name.startswith("renderD") for p in drm_dir.iterdir()):
                continue
            bdf = dev.resolve().name
        except OSError:
            continue
        if re.match(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$", bdf):
            if bdf not in bdfs:
                bdfs.append(bdf)
    bdfs.sort()
    return {idx: bdf for idx, bdf in enumerate(bdfs)}


def select_topo_cards(
    tp: int, card_bdfs: dict[int, str], explicit_cards: list[int] | None = None
) -> list[int]:
    """Select highest `tp` Intel GPU indices by default (avoids desktop Card 0 when N > TP)."""
    if explicit_cards is not None:
        if len(explicit_cards) != tp:
            raise ValueError(f"--cards specifies {len(explicit_cards)} GPU(s), but topology requires TP={tp}")
        return list(explicit_cards)
    avail = sorted(card_bdfs.keys())
    if len(avail) < tp:
        raise RuntimeError(
            f"Topology requires TP={tp}, but only {len(avail)} Intel render-capable GPU(s) detected: {card_bdfs}"
        )
    return avail[-tp:]


def find_card_energy_path(bdf: str) -> Path | None:
    for hw in glob.glob(f"/sys/bus/pci/devices/{bdf}/drm/card*/device/hwmon/hwmon*"):
        lbl = Path(hw) / "energy1_label"
        inp = Path(hw) / "energy1_input"
        if inp.exists() and (not lbl.exists() or "card" in lbl.read_text().strip().lower()):
            return inp
    for hw in glob.glob(f"/sys/bus/pci/devices/{bdf}/hwmon/hwmon*"):
        inp = Path(hw) / "energy1_input"
        if inp.exists():
            return inp
    return None


def read_total_energy_uj(paths: list[Path | None]) -> int | None:
    tot = 0
    for p in paths:
        if p is None:
            return None
        try:
            tot += int(p.read_text().strip())
        except Exception:
            return None
    return tot


def read_vram_map_gib(card_bdfs: dict[int, str]) -> dict[int, float]:
    out: dict[int, float] = {}
    dmem = Path("/sys/fs/cgroup/dmem.current")
    if not dmem.exists():
        return out
    for line in dmem.read_text().splitlines():
        for idx, bdf in card_bdfs.items():
            if line.startswith(f"drm/{bdf}/vram0 "):
                out[idx] = round(int(line.split()[1]) / (1024**3), 2)
    return out


def check_container_spill_kib(container: str, bdfs: list[str]) -> int:
    bdfs_repr = repr(set(bdfs))
    py_cmd = (
        f"import pathlib; bdfs={bdfs_repr}; mx=0\n"
        "for p in pathlib.Path('/proc').iterdir():\n"
        " if not p.name.isdigit(): continue\n"
        " fd=p/'fdinfo'\n"
        " if not fd.exists(): continue\n"
        " for f in fd.iterdir():\n"
        "  try: t=f.read_text()\n"
        "  except Exception: continue\n"
        "  if not any(b in t for b in bdfs): continue\n"
        "  vr=sy=0\n"
        "  for ln in t.splitlines():\n"
        "   if ln.startswith('drm-resident-vram0:'):\n"
        "    ps=ln.split(); v=int(ps[1]); u=ps[2] if len(ps)>2 else 'KiB'\n"
        "    vr=v*1024 if u=='MiB' else (v//1024 if u=='B' else v)\n"
        "   elif ln.startswith('drm-resident-system:'):\n"
        "    ps=ln.split(); v=int(ps[1]); u=ps[2] if len(ps)>2 else 'KiB'\n"
        "    sy=v*1024 if u=='MiB' else (v//1024 if u=='B' else v)\n"
        "  if vr > 512*1024: mx=max(mx, sy)\n"
        "print(mx)\n"
    )
    try:
        out = subprocess.check_output(
            ["docker", "exec", container, "python3", "-c", py_cmd], text=True, timeout=15
        ).strip()
        return int(out.splitlines()[-1])
    except Exception:
        return -1


def stream_chat(
    base_url: str,
    served_model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.0,
) -> dict:
    payload = json.dumps(
        {
            "model": served_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    sse_steps = 0
    usage = {}
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    txt = delta.get("content") or delta.get("reasoning_content") or ""
                    if txt:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks.append(txt)
                        sse_steps += 1
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} on /v1/chat/completions: {body[:400]}") from e
    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(t_end - (t_first or t_end), 1e-6)
    comp = int(usage.get("completion_tokens") or max(1, len(text) // 4))
    ptok = int(usage.get("prompt_tokens") or 0)
    decode_tps = max(comp - 1, 1) / decode_s
    est_steps = max(sse_steps - 1, 1)
    ms_step_sse = decode_s * 1000.0 / est_steps
    return {
        "text": text,
        "sha16": hashlib.sha256(text.encode()).hexdigest()[:16],
        "cjk": len(CJK_RE.findall(text)),
        "prompt_tokens": ptok,
        "completion_tokens": comp,
        "sse_steps": sse_steps,
        "ttft_s": ttft,
        "decode_s": decode_s,
        "total_s": t_end - t0,
        "decode_tps": decode_tps,
        "ms_step_sse": round(ms_step_sse, 3),
    }


def generate_exact_steps(base_url: str, prompt: str, max_new_tokens: int) -> dict:
    """Call SGLang native /generate for exact meta_info.spec_verify_ct and cached_tokens."""
    payload = json.dumps(
        {
            "text": prompt,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": max_new_tokens},
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        obj = json.loads(resp.read().decode("utf-8", errors="replace"))
    wall_s = time.perf_counter() - t0
    meta = obj.get("meta_info") or {}
    text = obj.get("text") or ""
    comp = int(meta.get("completion_tokens") or 0)
    ptok = int(meta.get("prompt_tokens") or 0)
    vct = int(meta.get("spec_verify_ct") or 0)
    cached = int(meta.get("cached_tokens") or 0)
    e2e = float(meta.get("e2e_latency") or wall_s)
    steps = vct if vct > 0 else max(comp, 1)
    avg_acc = round((comp / vct - 1.0), 3) if vct > 0 else 0.0
    ms_step = round(e2e * 1000.0 / steps, 3)
    tps = round(comp / max(e2e, 1e-6), 2)
    return {
        "text": text,
        "sha16": hashlib.sha256(text.encode()).hexdigest()[:16],
        "cjk": len(CJK_RE.findall(text)),
        "prompt_tokens": ptok,
        "completion_tokens": comp,
        "cached_tokens": cached,
        "spec_verify_ct": vct,
        "avg_acc": avg_acc,
        "e2e_s": round(e2e, 4),
        "ms_step": ms_step,
        "e2e_tps": tps,
    }


def build_long_prompt(nonce: str, repeats: int) -> tuple[str, list[str]]:
    needles = [
        ("NEEDLE_ALPHA", "B70-XE2-9417"),
        ("NEEDLE_BETA", "PORT-48219"),
        ("NEEDLE_GAMMA", "SYCL-K883-Z"),
        ("NEEDLE_DELTA", "GDDR6-608GBS"),
        ("NEEDLE_EPSILON", "XPU-V050-OK"),
    ]
    filler_unit = (
        f"[log-block {nonce}] Intel Arc Pro B70 BMG-G31 telemetry frame: "
        "Xe2 core clock nominal, GDDR6 channels 0-7 clean, Level Zero queue steady, "
        "PCIe Gen5 x16 link active, thermal headroom positive, zero ECC errors.\n"
    )
    parts = [f"System dossier nonce={nonce}. Remember the five exact passkey values embedded below.\n"]
    step = max(1, repeats // (len(needles) + 1))
    n_idx = 0
    for i in range(repeats):
        parts.append(f"[{i:04d}] " + filler_unit)
        if n_idx < len(needles) and (i + 1) == step * (n_idx + 1):
            k, v = needles[n_idx]
            parts.append(f"*** IMPORTANT RECORD: {k} = {v} ***\n")
            n_idx += 1
    while n_idx < len(needles):
        k, v = needles[n_idx]
        parts.append(f"*** IMPORTANT RECORD: {k} = {v} ***\n")
        n_idx += 1
    parts.append(
        "\nTask: List all five exact passkey values (NEEDLE_ALPHA through NEEDLE_EPSILON) verbatim, one per line, followed by a brief 2-sentence status summary."
    )
    return "".join(parts), [v for _, v in needles]


def stop_container(cname: str) -> None:
    subprocess.run(["docker", "stop", "-t", "15", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_server(
    cname: str,
    host: str,
    port: int,
    env_overrides: dict[str, str],
    timeout_s: int = 420,
) -> float:
    stop_container(cname)
    env = os.environ.copy()
    env.update(env_overrides)
    env["CONTAINER_NAME"] = cname
    env["PORT"] = str(port)
    env["HOST"] = host
    env["DETACH"] = "1"
    t0 = time.perf_counter()
    subprocess.check_call(["bash", str(SERVE_SCRIPT)], env=env)
    deadline = t0 + timeout_s
    base_url = f"http://{host}:{port}"
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            pass
        chk = subprocess.run(["docker", "ps", "-q", "-f", f"name=^{cname}$"], capture_output=True, text=True)
        if not chk.stdout.strip():
            logs = subprocess.run(["docker", "logs", "--tail", "80", cname], capture_output=True, text=True)
            raise RuntimeError(f"Container {cname} exited early!\n{logs.stdout}\n{logs.stderr}")
        time.sleep(2.0)
    raise TimeoutError(f"Container {cname} not healthy within {timeout_s}s")


def run_energy_wrapped(energy_paths: list[Path | None], fn):
    e0 = read_total_energy_uj(energy_paths)
    t0 = time.perf_counter()
    res = fn()
    wall_s = time.perf_counter() - t0
    e1 = read_total_energy_uj(energy_paths)
    power_w = None
    j_per_tok = None
    if e0 is not None and e1 is not None and e1 >= e0 and wall_s > 0:
        joules = (e1 - e0) / 1e6
        power_w = round(joules / wall_s, 1)
        toks = (
            sum(x["completion_tokens"] for x in res)
            if isinstance(res, list)
            else int(res.get("completion_tokens") or 1)
        )
        j_per_tok = round(joules / max(toks, 1), 3)
    return res, round(wall_s, 4), power_w, j_per_tok


def record_raw(raw_fh, topo_name: str, arm_name: str, case_name: str, text: str, meta: dict) -> None:
    raw_fh.write(
        json.dumps(
            {
                "topology": topo_name,
                "arm": arm_name,
                "case": case_name,
                "text": text,
                "meta": meta,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    raw_fh.flush()


ARM_V9_ENV = {
    "B70_SGL_MOE_ESIMD": "1",
    "B70_SGL_MOE_MAX_TOKENS": "auto",
    "B70_SGL_QSA_ESIMD": "1",
    "B70_SGL_QSA_ESIMD_MAX_ROWS": "64",
    "B70_SGL_QSA_MQA_ESIMD": "1",
    "B70_SGL_GDN_ESIMD": "1",
    "B70_SGL_FAST_TOPK": "1",
    "B70_SGL_HC_ESIMD": "1",
    "B70_SGL_HC_ESIMD_MAX_M": "64",
}

ARM_V8_ENV = {
    "B70_SGL_MOE_ESIMD": "0",
    "B70_SGL_QSA_ESIMD": "0",
    "B70_SGL_QSA_MQA_ESIMD": "0",
    "B70_SGL_GDN_ESIMD": "0",
    "B70_SGL_FAST_TOPK": "0",
    "B70_SGL_HC_ESIMD": "0",
}

TOPOS = [
    {
        "name": "tp1_dflash2",
        "tp": 1,
        "long_repeats": 560,
        "base_env": {
            "TP": "1",
            "MEM_FRAC": "0.88",
            "MAX_LEN": "49152",
            "PLE_OFFLOAD": "pinned",
            "HICACHE": "0",
            "SPEC": "dflash2",
            "DFLASH_BLOCK_SIZE": "8",
            "MAX_REQS": "4",
            "GRAPH_BS": "1 2 4",
            "EXTRA_SGLANG_ARGS": "--max-mamba-cache-size 20",
        },
    },
    {
        "name": "tp1_none",
        "tp": 1,
        "long_repeats": 560,
        "base_env": {
            "TP": "1",
            "MEM_FRAC": "0.88",
            "MAX_LEN": "49152",
            "PLE_OFFLOAD": "pinned",
            "HICACHE": "0",
            "SPEC": "none",
            "MAX_REQS": "4",
            "GRAPH_BS": "1 2 4",
            "EXTRA_SGLANG_ARGS": "--max-mamba-cache-size 20",
        },
    },
    {
        "name": "tp2_dflash2_hicache",
        "tp": 2,
        "long_repeats": 960,
        "base_env": {
            "TP": "2",
            "MEM_FRAC": "0.72",
            "MAX_LEN": "131072",
            "PLE_OFFLOAD": "pinned",
            "HICACHE": "1",
            "SPEC": "dflash2",
            "DFLASH_BLOCK_SIZE": "8",
            "MAX_REQS": "8",
        },
    },
    {
        "name": "tp4_dflash2",
        "tp": 4,
        "long_repeats": 960,
        "base_env": {
            "TP": "4",
            "MEM_FRAC": "0.70",
            "MAX_LEN": "131072",
            "PLE_OFFLOAD": "pinned",
            "HICACHE": "0",
            "SPEC": "dflash2",
            "DFLASH_BLOCK_SIZE": "8",
            "MAX_REQS": "8",
        },
    },
]


def run_arm(
    topo: dict,
    arm_name: str,
    extra_env: dict[str, str],
    long_nonce: str,
    raw_fh,
    *,
    card_bdfs: dict[int, str],
    cards: list[int],
    out_dir: Path,
    host: str,
    port: int,
    model: str,
    served_model: str,
) -> dict:
    cname = f"b70-sgl-mat-{topo['name']}-{arm_name}".replace("_", "-")
    bdfs = [card_bdfs[c] for c in cards if c in card_bdfs]
    energy_paths = [find_card_energy_path(b) for b in bdfs]
    ze_mask = ",".join(str(c) for c in cards)
    env = {"MODEL": model, "SERVED_NAME": served_model, "ZE_MASK": ze_mask, **topo["base_env"], **extra_env}
    if env.get("HICACHE") == "1":
        # Isolate per-arm L3 NVMe HiCache directory so consecutive arms never contaminate each other
        env["HICACHE_L3_HOST_DIR"] = str((out_dir / f"hicache_l3_{topo['name']}_{arm_name}").resolve())
    base_url = f"http://{host}:{port}"
    label = f"{topo['name']}:{arm_name}"
    print(f"\n================ STARTING {label} (ZE_MASK={ze_mask}) ================", flush=True)
    try:
        boot_s = start_server(cname, host, port, env)
        vram = read_vram_map_gib(card_bdfs)
        res: dict = {
            "topology": topo["name"],
            "arm": arm_name,
            "boot_s": round(boot_s, 1),
            "vram_gib": {str(c): vram.get(c) for c in cards},
        }
        print(f"[{label}] Healthy in {boot_s:.1f}s | VRAM GiB = {res['vram_gib']}", flush=True)

        _ = stream_chat(base_url, served_model, [{"role": "user", "content": "Say OK in 3 words."}], 16)

        g_code_prompt = "<|im_start|>user\nWrite a clean Python 3.12 async HTTP connection pool with retry backoff and type hints.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        r, wall_s, pw, jpt = run_energy_wrapped(energy_paths, lambda: generate_exact_steps(base_url, g_code_prompt, 384))
        record_raw(raw_fh, topo["name"], arm_name, "gen_short_code", r["text"], {k: v for k, v in r.items() if k != "text"})
        res["gen_short_code"] = {k: v for k, v in r.items() if k != "text"} | {"wall_s": wall_s, "power_w": pw, "j_per_tok": jpt}

        p_prose = [{"role": "user", "content": "Explain in 220 words how modern GPU memory hierarchies hide GDDR6 latency using L2 cache tiling and subgroup parallelism."}]
        r, wall_s, pw, jpt = run_energy_wrapped(energy_paths, lambda: stream_chat(base_url, served_model, p_prose, 256))
        record_raw(raw_fh, topo["name"], arm_name, "short_prose", r["text"], {k: v for k, v in r.items() if k != "text"})
        res["short_prose"] = {k: v for k, v in r.items() if k != "text"} | {"wall_s": wall_s, "power_w": pw, "j_per_tok": jpt}

        p_json = [{"role": "user", "content": "Output a strict JSON array of 10 synthetic server telemetry records, each with keys host, gpu_temp_c, vram_used_gib, tbp_watts, status. Output JSON only."}]
        r, wall_s, pw, jpt = run_energy_wrapped(energy_paths, lambda: stream_chat(base_url, served_model, p_json, 256))
        record_raw(raw_fh, topo["name"], arm_name, "short_json", r["text"], {k: v for k, v in r.items() if k != "text"})
        res["short_json"] = {k: v for k, v in r.items() if k != "text"} | {"wall_s": wall_s, "power_w": pw, "j_per_tok": jpt}

        long_prompt, expected_needles = build_long_prompt(long_nonce, topo["long_repeats"])
        r, wall_s, pw, jpt = run_energy_wrapped(energy_paths, lambda: stream_chat(base_url, served_model, [{"role": "user", "content": long_prompt}], 192))
        hits = sum(1 for v in expected_needles if v in r["text"])
        ptoks = r["prompt_tokens"]
        prefill_tps = ptoks / max(r["ttft_s"], 1e-6)
        record_raw(raw_fh, topo["name"], arm_name, "long_cold", r["text"], {"prompt_tokens": ptoks, "needles_hit": f"{hits}/5", "cjk": r["cjk"]})
        res["long_cold"] = {
            "prompt_tokens": ptoks,
            "ttft_s": round(r["ttft_s"], 3),
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(r["decode_tps"], 1),
            "ms_step_sse": r["ms_step_sse"],
            "needles_hit": f"{hits}/5",
            "cjk": r["cjk"],
            "power_w": pw,
        }

        warm_prompt = long_prompt + "\nNow write a structured 200-word incident postmortem summarizing why the telemetry log is healthy."
        r, wall_s, pw, jpt = run_energy_wrapped(energy_paths, lambda: stream_chat(base_url, served_model, [{"role": "user", "content": warm_prompt}], 256))
        record_raw(raw_fh, topo["name"], arm_name, "long_warm", r["text"], {k: v for k, v in r.items() if k != "text"})
        res["long_warm"] = {k: v for k, v in r.items() if k != "text"} | {"wall_s": wall_s, "power_w": pw, "j_per_tok": jpt}

        g_warm_prompt = f"<|im_start|>user\n{long_prompt}\nSummarize the telemetry health in 180 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
        r, wall_s, pw, jpt = run_energy_wrapped(energy_paths, lambda: generate_exact_steps(base_url, g_warm_prompt, 256))
        record_raw(raw_fh, topo["name"], arm_name, "gen_long_warm", r["text"], {k: v for k, v in r.items() if k != "text"})
        res["gen_long_warm"] = {k: v for k, v in r.items() if k != "text"} | {"wall_s": wall_s, "power_w": pw, "j_per_tok": jpt}

        def run_c4():
            prompts_c4 = [
                [{"role": "user", "content": f"Write a clean Python 3.12 implementation of a thread-safe ring buffer variant #{i} with push, pop, and resize methods."}]
                for i in range(4)
            ]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                return [f.result() for f in [ex.submit(stream_chat, base_url, served_model, p, 256) for p in prompts_c4]]

        r_list, wall_s, pw, jpt = run_energy_wrapped(energy_paths, run_c4)
        tot_out = sum(x["completion_tokens"] for x in r_list)
        agg_tps = tot_out / max(wall_s, 1e-6)
        cjk_c4 = sum(x["cjk"] for x in r_list)
        for i, item in enumerate(r_list):
            record_raw(raw_fh, topo["name"], arm_name, f"c4_code_{i}", item["text"], {"completion_tokens": item["completion_tokens"], "cjk": item["cjk"]})
        res["c4_code"] = {
            "total_out_tokens": tot_out,
            "wall_s": wall_s,
            "agg_tps": round(agg_tps, 1),
            "power_w": pw,
            "j_per_tok": jpt,
            "cjk": cjk_c4,
        }

        res["spill_kib"] = check_container_spill_kib(cname, bdfs)
        try:
            logs = subprocess.check_output(["docker", "logs", cname], stderr=subprocess.STDOUT, text=True, timeout=15)
            b70_hits = [
                ln.strip()
                for ln in logs.splitlines()
                if any(
                    k in ln
                    for k in (
                        "B70_SGL_",
                        "b70_sglang_",
                        "b70_gdn_esimd_sgl",
                        "flashinfer is unavailable",
                        "KV Cache is allocated",
                        "Capture cuda graph end",
                    )
                )
            ]
            res["activation_log_lines"] = b70_hits[:80]
        except Exception as e:
            res["activation_log_lines"] = [f"log_err: {e}"]
        return res
    finally:
        stop_container(cname)
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired main-v8 vs main-v9-esimd topology matrix benchmark")
    parser.add_argument("--topos", nargs="*", default=[t["name"] for t in TOPOS], help="Topologies to run")
    parser.add_argument("--cards", default="", help="Optional comma-separated GPU indices override (e.g. '2,3')")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON/JSONL")
    parser.add_argument("--model", default="int4_int4ple", help="MODEL passed to serve_sglang_main_v9_esimd.sh")
    parser.add_argument("--served-model", default=DEFAULT_SERVED_MODEL, help="Served model name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8027)
    args = parser.parse_args()

    card_bdfs = discover_card_bdfs()
    explicit_cards = [int(x.strip()) for x in args.cards.split(",") if x.strip()] if args.cards.strip() else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "main_v8_vs_main_v9_esimd_matrix.json"
    out_raw = args.out_dir / "main_v8_vs_main_v9_esimd_raw_outputs.jsonl"

    selected = [t for t in TOPOS if t["name"] in set(args.topos)]
    all_res = {}
    with out_raw.open("w", encoding="utf-8") as raw_fh:
        for topo in selected:
            cards = select_topo_cards(topo["tp"], card_bdfs, explicit_cards)
            nonce = f"sgl-{topo['name']}-{uuid.uuid4().hex[:10]}"
            r_v9 = run_arm(
                topo, "main_v9_esimd", ARM_V9_ENV, nonce, raw_fh,
                card_bdfs=card_bdfs, cards=cards, out_dir=args.out_dir,
                host=args.host, port=args.port,
                model=args.model, served_model=args.served_model,
            )
            r_v8 = run_arm(
                topo, "main_v8", ARM_V8_ENV, nonce, raw_fh,
                card_bdfs=card_bdfs, cards=cards, out_dir=args.out_dir,
                host=args.host, port=args.port,
                model=args.model, served_model=args.served_model,
            )
            all_res[topo["name"]] = {"main_v8": r_v8, "main_v9_esimd": r_v9}
            out_json.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    print(f"Saved scorecard: {out_json}\nSaved raw outputs: {out_raw}")


if __name__ == "__main__":
    main()
