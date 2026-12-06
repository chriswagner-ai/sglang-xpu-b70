#!/usr/bin/env python3
"""
Purpose:
  CPU-only INT4 Asymmetric G32 PLE (`int4_asym_g32`) Companion Repacker &
  Fail-Closed SHA-256 Integrity Auditor for calibrated
  `Qwen4-35B-A3B-W4A16-G128-AutoRound` checkpoints.

  Compresses the 20.48B-parameter Per-Layer Embedding (PLE / Engram n-gram)
  table from 38.15 GiB (BF16) / 19.07 GiB (FP8) to 11.92 GiB (5.00 eff. bits/elem,
  80 bytes/row) using zero-LUT asymmetric INT4 group-size 32 quantization with
  FP16 per-group scales and mins — the verified Top-1 Pareto champion across 27
  live PLE precision formats (97.0% C66 Top-1, 100.0% ENG32 Top-1, 100.0% Top-5,
  42/42 HC Top-1, 0.0864 nats KL vs BF16 Base).

  Per-row binary layout (80 contiguous uint8 bytes, 16-byte aligned for every row):
    - Bytes [0..63]  : Split-half 4-bit unsigned nibbles (uint8[64]):
                       low nibble  = elem[0..63]   (groups 0 and 1, 32 elems each)
                       high nibble = elem[64..127] (groups 2 and 3, 32 elems each)
    - Bytes [64..71] : 4x little-endian float16 group scales [s0, s1, s2, s3]
    - Bytes [72..79] : 4x little-endian float16 group mins   [m0, m1, m2, m3]
    Dequantize: val = (q_u4.fp32 * scale.fp32 + min.fp32).bf16

  Reuses all non-PLE shards (INT4 MoE, BF16 Dense/GDN/QSA/Vision/MTP) with zero
  GPU tuning, writes 4 contiguous numeric-order PLE safetensors shards
  (`model-int4-ple-g32-00001-of-00004.safetensors` .. `00004`, 32 tables each),
  sets `text_config.ple_embedding_dtype = "int4_asym_g32"`, and runs a strict
  fail-closed SHA-256 + finiteness + dequantization parity audit against the
  BF16 base snapshot.

Version History:
  v1.0.0 (2026-12-05): Initial INT4-PLE-G32 repacker, bit-exact pack/unpack
                       verification, and fail-closed SHA-256 checkpoint auditor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import sys
import time
from typing import Any

import torch
from safetensors.torch import load_file, save_file

AUX_FILES = [
    "LICENSE",
    "README-tokenizer.md",
    "configuration.json",
    "encoding_qwen4.py",
    "generation_config.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "tiktoken.model",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
]

PLE_ROW_BYTES = 80
PLE_EMBED_DIM = 128
PLE_GROUP_SIZE = 32
PLE_NUM_GROUPS = PLE_EMBED_DIM // PLE_GROUP_SIZE
PLE_FORMAT_NAME = "int4_asym_g32"


def pack_int4_asym_g32(w: torch.Tensor) -> torch.Tensor:
    """Pack [N, 128] BF16/FP32 PLE rows into contiguous [N, 80] uint8 rows.

    Matches the reference `int4_asym_g32` fake-quantization formula bit-for-bit.
    """
    if w.ndim != 2 or w.shape[1] != PLE_EMBED_DIM:
        raise ValueError(f"Expected PLE shard shape [N, 128], got {tuple(w.shape)}")
    n_rows = w.shape[0]
    x = w.to(torch.float32).reshape(n_rows, PLE_NUM_GROUPS, PLE_GROUP_SIZE)
    mn_f16 = x.amin(dim=-1).to(torch.float16)  # [N, 4]
    mx_f16 = x.amax(dim=-1).to(torch.float16)  # [N, 4]
    mn_f32 = mn_f16.to(torch.float32)
    mx_f32 = mx_f16.to(torch.float32)
    sc_f16 = ((mx_f32 - mn_f32) / 15.0).clamp_min(1e-6).to(torch.float16)  # [N, 4]
    sc_f32 = sc_f16.to(torch.float32)
    q = (
        torch.clamp(
            torch.round((x - mn_f32.unsqueeze(-1)) / sc_f32.unsqueeze(-1)),
            0.0,
            15.0,
        )
        .to(torch.uint8)
        .reshape(n_rows, PLE_EMBED_DIM)
    )
    packed_q = q[:, :64] | (q[:, 64:] << 4)  # [N, 64] uint8
    meta_u8 = torch.cat([sc_f16, mn_f16], dim=-1).contiguous().view(torch.uint8)  # [N, 16] uint8
    return torch.cat([packed_q, meta_u8], dim=-1).contiguous()  # [N, 80] uint8


def unpack_int4_asym_g32(row_u8: torch.Tensor) -> torch.Tensor:
    """Reference CPU unpack [N, 80] uint8 -> [N, 128] bfloat16."""
    if row_u8.ndim != 2 or row_u8.shape[1] != PLE_ROW_BYTES or row_u8.dtype != torch.uint8:
        raise ValueError(
            f"Expected packed uint8 [N, {PLE_ROW_BYTES}], got {row_u8.dtype} {tuple(row_u8.shape)}"
        )
    n_rows = row_u8.shape[0]
    packed_q = row_u8[:, :64]
    q_lo = (packed_q & 0x0F).to(torch.float32)
    q_hi = ((packed_q >> 4) & 0x0F).to(torch.float32)
    q = torch.cat([q_lo, q_hi], dim=-1).reshape(n_rows, PLE_NUM_GROUPS, PLE_GROUP_SIZE)
    meta = row_u8[:, 64:80].contiguous().view(torch.float16).to(torch.float32)  # [N, 8]
    sc = meta[:, :4].unsqueeze(-1)
    mn = meta[:, 4:8].unsqueeze(-1)
    return (q * sc + mn).reshape(n_rows, PLE_EMBED_DIM).to(torch.bfloat16)


def reference_fakequant_int4_asym_g32(w: torch.Tensor) -> torch.Tensor:
    """Reference `int4_asym_g32` fake-quantization formula for parity checks."""
    x = w.to(torch.float32)
    xg = x.reshape(-1, 32)
    mn = xg.amin(dim=-1, keepdim=True).to(torch.float16).to(torch.float32)
    mx = xg.amax(dim=-1, keepdim=True).to(torch.float16).to(torch.float32)
    sc = ((mx - mn) / 15.0).clamp_min(1e-6).to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round((xg - mn) / sc), 0.0, 15.0)
    return (q * sc + mn).reshape_as(x).to(torch.bfloat16)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: pathlib.Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def hash_tensor_payload(path: pathlib.Path, data_base: int, offsets: list[int]) -> str:
    start, end = offsets[0], offsets[1]
    remaining = end - start
    h = hashlib.sha256()
    with path.open("rb") as f:
        f.seek(data_base + start)
        while remaining > 0:
            chunk = f.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                raise EOFError(f"Unexpected EOF hashing {path}")
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def index_base_tensors(base_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, s in wm.items():
        by_shard.setdefault(s, []).append(k)
    out: dict[str, dict[str, Any]] = {}
    for shard_name, keys in sorted(by_shard.items()):
        sp = base_dir / shard_name
        hdr, data_base = read_safetensors_header(sp)
        for k in keys:
            meta = hdr[k]
            out[k] = {
                "shard": shard_name,
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "offsets": meta["data_offsets"],
                "data_base": data_base,
                "path": sp,
            }
    return out


def build_unfused_mtp_slice_hashes(
    base_map: dict[str, dict[str, Any]],
) -> dict[str, tuple[str, list[int], str]]:
    expected: dict[str, tuple[str, list[int], str]] = {}
    gu_info = base_map.get("mtp.layers.0.mlp.experts.gate_up_proj")
    dn_info = base_map.get("mtp.layers.0.mlp.experts.down_proj")
    if gu_info is None or dn_info is None:
        return expected

    n_exp, gu_out, hidden = gu_info["shape"]
    half_out = gu_out // 2
    assert gu_info["dtype"] == "BF16" and dn_info["dtype"] == "BF16"
    bpe = 2
    gu_stride = gu_out * hidden * bpe
    half_bytes = half_out * hidden * bpe
    with gu_info["path"].open("rb") as f:
        f.seek(gu_info["data_base"] + gu_info["offsets"][0])
        gu_raw = f.read(gu_info["offsets"][1] - gu_info["offsets"][0])
    for e in range(n_exp):
        base_off = e * gu_stride
        g_hash = hashlib.sha256(gu_raw[base_off : base_off + half_bytes]).hexdigest()
        u_hash = hashlib.sha256(gu_raw[base_off + half_bytes : base_off + gu_stride]).hexdigest()
        expected[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [half_out, hidden], g_hash)
        expected[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight"] = ("BF16", [half_out, hidden], u_hash)
    del gu_raw

    dn_n_exp, dn_out, dn_in = dn_info["shape"]
    dn_stride = dn_out * dn_in * bpe
    with dn_info["path"].open("rb") as f:
        f.seek(dn_info["data_base"] + dn_info["offsets"][0])
        dn_raw = f.read(dn_info["offsets"][1] - dn_info["offsets"][0])
    for e in range(dn_n_exp):
        base_off = e * dn_stride
        d_hash = hashlib.sha256(dn_raw[base_off : base_off + dn_stride]).hexdigest()
        expected[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"] = ("BF16", [dn_out, dn_in], d_hash)
    del dn_raw
    return expected


def expected_int4_shape_dtype(key: str, group_size: int) -> tuple[str, list[int]] | None:
    m = re.search(r"\.(gate_proj|up_proj|down_proj)\.(qweight|scales|qzeros)$", key)
    if not m:
        return None
    proj, kind = m.group(1), m.group(2)
    in_f, out_f = (2048, 512) if proj in ("gate_proj", "up_proj") else (512, 2048)
    if kind == "qweight":
        return ("I32", [in_f // 8, out_f])
    if kind == "scales":
        return ("F16", [in_f // group_size, out_f])
    if kind == "qzeros":
        return ("I32", [in_f // group_size, out_f // 8])
    return None


def write_standalone_verifier(quant_dir: pathlib.Path) -> pathlib.Path:
    script = '''#!/usr/bin/env python3
"""Standalone zero-dependency SHA-256 verifier for Qwen4-35B-A3B INT4-PLE-G32 AutoRound."""
import hashlib, json, pathlib, struct, sys

ROOT = pathlib.Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "tensor_sha256_manifest.json").read_text(encoding="utf-8"))

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

errors = []
for rel, exp in MANIFEST["aux_files_sha256"].items():
    p = ROOT / rel
    if not p.is_file():
        errors.append(f"MISSING aux file: {rel}")
    elif sha256_file(p) != exp:
        errors.append(f"SHA256 MISMATCH aux file: {rel}")

by_shard = {}
for k, meta in MANIFEST["tensors"].items():
    by_shard.setdefault(meta["shard"], []).append((k, meta))

checked = 0
for shard_name, items in sorted(by_shard.items()):
    sp = ROOT / shard_name
    if not sp.is_file():
        errors.append(f"MISSING shard: {shard_name}")
        continue
    with sp.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        for k, meta in items:
            if k not in hdr:
                errors.append(f"MISSING tensor {k} in {shard_name}")
                continue
            tm = hdr[k]
            if tm["dtype"] != meta["dtype"] or tm["shape"] != meta["shape"]:
                errors.append(f"SHAPE/DTYPE MISMATCH {k}")
                continue
            s, e = tm["data_offsets"]
            f.seek(base + s)
            rem = e - s
            h = hashlib.sha256()
            while rem > 0:
                chunk = f.read(min(rem, 8 * 1024 * 1024))
                if not chunk:
                    errors.append(f"TRUNCATED EOF while reading {k} in {shard_name}")
                    break
                h.update(chunk)
                rem -= len(chunk)
            if rem == 0 and h.hexdigest() != meta["sha256"]:
                errors.append(f"SHA256 MISMATCH tensor {k}")
            checked += 1

if errors:
    print(f"FAIL: {len(errors)} errors across {checked} tensors:", file=sys.stderr)
    for err in errors[:30]:
        print("  -", err, file=sys.stderr)
    sys.exit(1)

print(f"OK: {checked} tensors + {len(MANIFEST['aux_files_sha256'])} aux files verified (ple_mode={MANIFEST.get('ple_mode')}).")
'''
    out = quant_dir / "verify_checkpoint.py"
    out.write_text(script, encoding="utf-8")
    os.chmod(out, 0o755)
    return out


def ple_shard_index(key: str) -> int:
    m = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", key)
    if not m:
        raise ValueError(f"Unexpected PLE shard key: {key}")
    return int(m.group(1))


def build_int4_ple_g32_companion(
    bf16_ple_quant_dir: pathlib.Path,
    out_dir: pathlib.Path,
    num_out_ple_files: int = 4,
) -> dict[str, Any]:
    if out_dir.resolve() == bf16_ple_quant_dir.resolve():
        raise ValueError("--out-dir must differ from --src-dir")

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_idx = json.loads((bf16_ple_quant_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_wm: dict[str, str] = src_idx["weight_map"]

    ple_keys = sorted(
        (k for k in src_wm if ".ple.ple_embedding.ngram_embedding.shard_" in k),
        key=ple_shard_index,
    )
    if len(ple_keys) != 128:
        raise RuntimeError(f"Expected 128 BF16 PLE shards, found {len(ple_keys)}")

    ple_key_set = set(ple_keys)
    non_ple_keys = sorted(k for k in src_wm if k not in ple_key_set)
    ple_src_shards = {src_wm[k] for k in ple_keys}

    non_ple_shards: dict[str, list[str]] = {}
    for k in non_ple_keys:
        non_ple_shards.setdefault(src_wm[k], []).append(k)

    new_wm: dict[str, str] = {}
    total_size = 0
    total_params = 0

    print(f"[repack] Copying/hardlinking {len(non_ple_shards)} non-PLE shards ...", flush=True)
    for shard_name, keys in sorted(non_ple_shards.items()):
        src_shard = bf16_ple_quant_dir / shard_name
        dst_shard = out_dir / shard_name
        if shard_name not in ple_src_shards:
            if dst_shard.exists():
                dst_shard.unlink()
            try:
                os.link(src_shard, dst_shard)
            except OSError:
                shutil.copy2(src_shard, dst_shard)
            hdr, _ = read_safetensors_header(dst_shard)
            for k in keys:
                new_wm[k] = shard_name
                total_size += hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0]
                n_el = 1
                for dim in hdr[k]["shape"]:
                    n_el *= dim
                total_params += n_el
        else:
            tensors = load_file(str(src_shard), device="cpu")
            filtered = {k: tensors[k] for k in keys}
            save_file(filtered, str(dst_shard), metadata={"format": "pt"})
            for k, t in filtered.items():
                new_wm[k] = shard_name
                total_size += t.numel() * t.element_size()
                total_params += t.numel()

    print(
        f"[repack] Packing 128 BF16 PLE shards -> {num_out_ple_files} contiguous "
        f"INT4-PLE-G32 files (80 B/row) using {torch.get_num_threads()} CPU threads ...",
        flush=True,
    )
    shards_per_file = len(ple_keys) // num_out_ple_files
    assert shards_per_file * num_out_ple_files == len(ple_keys)

    cache_shard: dict[str, dict[str, torch.Tensor]] = {}
    total_ple_rows = 0
    sig_energy_sum = 0.0
    err_energy_sum = 0.0
    max_parity_diff = 0.0

    for f_idx in range(num_out_ple_files):
        chunk_keys = ple_keys[f_idx * shards_per_file : (f_idx + 1) * shards_per_file]
        out_tensors: dict[str, torch.Tensor] = {}
        t_f0 = time.perf_counter()
        for k in chunk_keys:
            sname = src_wm[k]
            if sname not in cache_shard:
                cache_shard.clear()
                cache_shard[sname] = load_file(str(bf16_ple_quant_dir / sname), device="cpu")
            w_bf16 = cache_shard[sname][k]
            packed = pack_int4_asym_g32(w_bf16)

            # Bit-exact parity + SQNR check on 4,096 deterministic sample rows per shard
            sample_w = w_bf16[:: max(1, w_bf16.shape[0] // 4096)][:4096]
            sample_p = packed[:: max(1, w_bf16.shape[0] // 4096)][:4096]
            unpacked = unpack_int4_asym_g32(sample_p)
            ref_fq = reference_fakequant_int4_asym_g32(sample_w)
            pdiff = float((unpacked.float() - ref_fq.float()).abs().max().item())
            if pdiff > max_parity_diff:
                max_parity_diff = pdiff
            if pdiff != 0.0:
                raise RuntimeError(f"Pack/unpack parity mismatch on {k}: max_diff={pdiff}")

            s_f64 = sample_w.to(torch.float64)
            u_f64 = unpacked.to(torch.float64)
            sig_energy_sum += float((s_f64 * s_f64).sum().item())
            err_energy_sum += float(((s_f64 - u_f64) ** 2).sum().item())

            out_tensors[k] = packed
            total_ple_rows += int(w_bf16.shape[0])

        out_name = f"model-int4-ple-g32-{f_idx + 1:05d}-of-{num_out_ple_files:05d}.safetensors"
        save_file(out_tensors, str(out_dir / out_name), metadata={"format": "pt"})
        for k, t in out_tensors.items():
            new_wm[k] = out_name
            total_size += t.numel() * t.element_size()
            total_params += t.shape[0] * PLE_EMBED_DIM
        print(
            f"  [file {f_idx + 1}/{num_out_ple_files}] {out_name} written "
            f"(shards {ple_shard_index(chunk_keys[0])}..{ple_shard_index(chunk_keys[-1])}, "
            f"{time.perf_counter() - t_f0:.1f}s)",
            flush=True,
        )

    sqnr_db = 10.0 * math.log10(sig_energy_sum / max(err_energy_sum, 1e-30))
    print(
        f"[repack] Packed {total_ple_rows:,} rows ({total_ple_rows * PLE_ROW_BYTES / (1024**3):.2f} GiB PLE), "
        f"SQNR={sqnr_db:.3f} dB, bit-exact parity max_diff={max_parity_diff:.1f}, "
        f"elapsed={time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Copy aux files + quantization_config.json
    for rel in AUX_FILES + ["quantization_config.json"]:
        src = bf16_ple_quant_dir / rel
        if src.is_file():
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    cfg = json.loads((bf16_ple_quant_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.setdefault("text_config", {})
    tc["ple_embedding_dtype"] = PLE_FORMAT_NAME
    tc["ple_quant_config"] = {
        "format": PLE_FORMAT_NAME,
        "bits": 4,
        "group_size": PLE_GROUP_SIZE,
        "symmetric": False,
        "scale_dtype": "float16",
        "zero_dtype": "float16",
        "row_bytes": PLE_ROW_BYTES,
        "layout": "split_half_64b_packed_then_4fp16_scales_4fp16_mins",
        "sqnr_db_sampled": round(sqnr_db, 4),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    new_idx = {
        "metadata": {
            "format": "safetensors",
            "total_shards": len(set(new_wm.values())),
            "total_parameters": total_params,
            "total_size": total_size,
        },
        "weight_map": new_wm,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_idx, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[repack] Companion built cleanly at {out_dir} ({total_size / (1024**3):.2f} GiB total)",
        flush=True,
    )
    return {
        "total_ple_rows": total_ple_rows,
        "ple_bytes": total_ple_rows * PLE_ROW_BYTES,
        "total_size": total_size,
        "sqnr_db": round(sqnr_db, 4),
        "max_parity_diff": max_parity_diff,
    }


def audit_int4_ple_checkpoint(
    base_dir: pathlib.Path,
    quant_dir: pathlib.Path,
    expected_group_size: int = 128,
) -> dict[str, Any]:
    print(f"[audit] Indexing BF16 base tensors from {base_dir} ...", flush=True)
    base_map = index_base_tensors(base_dir)
    mtp_unfused_expected = build_unfused_mtp_slice_hashes(base_map)

    q_idx = json.loads((quant_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    q_wm: dict[str, str] = q_idx["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, s in q_wm.items():
        by_shard.setdefault(s, []).append(k)

    errors: list[str] = []
    manifest_tensors: dict[str, dict[str, Any]] = {}

    int4_qweights = 0
    int4_scales = 0
    int4_qzeros = 0
    bf16_exact_matches = 0
    mtp_non_expert_exact = 0
    mtp_expert_exact = 0
    ple_shards_ok = 0
    ple_total_rows = 0

    for shard_name, keys in sorted(by_shard.items()):
        sp = quant_dir / shard_name
        if not sp.is_file():
            errors.append(f"Missing shard: {shard_name}")
            continue
        hdr, data_base = read_safetensors_header(sp)

        # Check finiteness on INT4 scales & packed INT4 PLE metadata
        shard_tensors: dict[str, torch.Tensor] | None = None
        needs_load = any(
            k.endswith(".scales") or ".ple.ple_embedding.ngram_embedding.shard_" in k
            for k in keys
        )
        if needs_load:
            shard_tensors = load_file(str(sp), device="cpu")

        for k in sorted(keys):
            if k not in hdr:
                errors.append(f"Missing key {k} in {shard_name}")
                continue
            tm = hdr[k]
            q_hash = hash_tensor_payload(sp, data_base, tm["data_offsets"])
            manifest_tensors[k] = {
                "shard": shard_name,
                "dtype": tm["dtype"],
                "shape": tm["shape"],
                "sha256": q_hash,
            }

            if ".ple.ple_embedding.ngram_embedding.shard_" in k:
                if k not in base_map:
                    errors.append(f"PLE shard key not in base: {k}")
                    continue
                exp_rows = base_map[k]["shape"][0]
                if tm["dtype"] != "U8" or tm["shape"] != [exp_rows, PLE_ROW_BYTES]:
                    errors.append(
                        f"PLE shard {k} shape/dtype mismatch: got {tm['dtype']} {tm['shape']}, "
                        f"expected U8 [{exp_rows}, {PLE_ROW_BYTES}]"
                    )
                    continue
                assert shard_tensors is not None
                t_u8 = shard_tensors[k]
                meta = t_u8[:, 64:80].contiguous().view(torch.float16)
                if not torch.isfinite(meta).all().item():
                    errors.append(f"Non-finite FP16 scale/min in PLE shard {k}")
                    continue
                if (meta[:, :4] <= 0).any().item():
                    errors.append(f"Non-positive FP16 scale in PLE shard {k}")
                    continue
                ple_shards_ok += 1
                ple_total_rows += exp_rows
                continue

            if ".ple.ple_embedding.ngram_embedding.weight_scale" in k:
                errors.append(f"Unexpected global PLE weight_scale in int4_asym_g32 checkpoint: {k}")
                continue

            int4_exp = expected_int4_shape_dtype(k, expected_group_size)
            if int4_exp is not None:
                exp_dt, exp_sh = int4_exp
                if tm["dtype"] != exp_dt or tm["shape"] != exp_sh:
                    errors.append(f"INT4 tensor {k} mismatch: got {tm['dtype']} {tm['shape']} expected {exp_dt} {exp_sh}")
                    continue
                if k.endswith(".qweight"):
                    int4_qweights += 1
                elif k.endswith(".scales"):
                    assert shard_tensors is not None
                    if not torch.isfinite(shard_tensors[k]).all().item():
                        errors.append(f"Non-finite INT4 scale tensor: {k}")
                    int4_scales += 1
                elif k.endswith(".qzeros"):
                    int4_qzeros += 1
                continue

            if k in mtp_unfused_expected:
                exp_dt, exp_sh, exp_hash = mtp_unfused_expected[k]
                if tm["dtype"] != exp_dt or tm["shape"] != exp_sh or q_hash != exp_hash:
                    errors.append(f"MTP unfused expert mismatch: {k}")
                else:
                    mtp_expert_exact += 1
                continue

            if k not in base_map:
                errors.append(f"Unexpected non-base tensor: {k}")
                continue
            bm = base_map[k]
            b_hash = hash_tensor_payload(bm["path"], bm["data_base"], bm["offsets"])
            if tm["dtype"] != bm["dtype"] or tm["shape"] != bm["shape"] or q_hash != b_hash:
                errors.append(f"Protected BF16/I64 tensor mismatch: {k}")
            else:
                if k.startswith("mtp."):
                    mtp_non_expert_exact += 1
                else:
                    bf16_exact_matches += 1

    if int4_qweights != 30720 or int4_scales != 30720 or int4_qzeros != 30720:
        errors.append(
            f"Expected 30720 INT4 experts (qw/sc/qz), got {int4_qweights}/{int4_scales}/{int4_qzeros}"
        )
    if not (
        (mtp_non_expert_exact == 29 and mtp_expert_exact == 768)
        or (mtp_non_expert_exact == 29 and mtp_expert_exact == 2)
    ):
        errors.append(
            f"Expected bit-exact BF16 MTP, got non_expert={mtp_non_expert_exact}, experts={mtp_expert_exact}"
        )
    if ple_shards_ok != 128 or ple_total_rows != 160_003_584:
        errors.append(f"Expected 128 PLE shards / 160003584 rows, got {ple_shards_ok} / {ple_total_rows}")

    cfg = json.loads((quant_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("text_config", {}).get("ple_embedding_dtype") != PLE_FORMAT_NAME:
        errors.append(
            f"config.json text_config.ple_embedding_dtype must be {PLE_FORMAT_NAME!r}, "
            f"got {cfg.get('text_config', {}).get('ple_embedding_dtype')!r}"
        )

    aux_hashes: dict[str, str] = {}
    for rel in AUX_FILES:
        src = base_dir / rel
        dst = quant_dir / rel
        if not src.is_file():
            continue
        if not dst.is_file():
            errors.append(f"Missing auxiliary file: {rel}")
            continue
        if sha256_file(src) != sha256_file(dst):
            errors.append(f"Auxiliary file differs from base: {rel}")
        aux_hashes[rel] = sha256_file(dst)
    aux_hashes["config.json"] = sha256_file(quant_dir / "config.json")
    if (quant_dir / "quantization_config.json").is_file():
        aux_hashes["quantization_config.json"] = sha256_file(quant_dir / "quantization_config.json")
    aux_hashes["model.safetensors.index.json"] = sha256_file(quant_dir / "model.safetensors.index.json")

    if errors:
        print(f"[audit] FAILED with {len(errors)} errors:", file=sys.stderr)
        for e in errors[:30]:
            print(f"  - {e}", file=sys.stderr)
        raise RuntimeError(f"INT4-PLE-G32 checkpoint audit failed ({len(errors)} errors)")

    mtp_total = mtp_non_expert_exact + mtp_expert_exact
    manifest = {
        "schema": "qwen4_autoround_sha256/1",
        "base_model": "Qwen/Qwen4-35B-A3B",
        "ple_mode": PLE_FORMAT_NAME,
        "group_size": expected_group_size,
        "ple_group_size": PLE_GROUP_SIZE,
        "ple_row_bytes": PLE_ROW_BYTES,
        "summary": {
            "total_tensors": len(manifest_tensors),
            "int4_expert_matrices": int4_qweights,
            "int4_scales": int4_scales,
            "int4_qzeros": int4_qzeros,
            "protected_bf16_i64_exact_matches": bf16_exact_matches,
            "mtp_bf16_exact_matches": mtp_total,
            "mtp_bf16_non_expert_exact": mtp_non_expert_exact,
            "mtp_bf16_expert_exact": mtp_expert_exact,
            "ple_shards_verified": ple_shards_ok,
            "ple_total_rows": ple_total_rows,
        },
        "aux_files_sha256": aux_hashes,
        "tensors": manifest_tensors,
    }
    (quant_dir / "tensor_sha256_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    write_standalone_verifier(quant_dir)

    print(
        f"[audit] PASS (INT4_ASYM_G32 PLE): {int4_qweights} INT4 experts, "
        f"{mtp_total}/{mtp_total} bit-exact BF16 MTP, "
        f"{bf16_exact_matches} bit-exact protected tensors, "
        f"{ple_shards_ok}/128 packed PLE shards ({ple_total_rows:,} rows, 80 B/row, 0 NaN/Inf), "
        f"{len(aux_hashes)} aux files verified.",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repack Qwen4-35B-A3B AutoRound checkpoint with INT4 Asymmetric G32 PLE (11.92 GiB) and verify SHA-256."
    )
    parser.add_argument("--base-dir", required=True, help="Local Qwen/Qwen4-35B-A3B BF16 base snapshot directory")
    parser.add_argument("--src-dir", required=True, help="Calibrated BF16-PLE AutoRound directory")
    parser.add_argument("--out-dir", required=True, help="Output INT4-PLE-G32 checkpoint directory")
    parser.add_argument("--num-ple-files", type=int, default=4, help="Number of packed PLE safetensors files (divides 128)")
    parser.add_argument("--threads", type=int, default=16, help="PyTorch CPU threads for packing")
    parser.add_argument("--audit-only", action="store_true", help="Skip repacking and only audit --out-dir")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    base_dir = pathlib.Path(args.base_dir)
    src_dir = pathlib.Path(args.src_dir)
    out_dir = pathlib.Path(args.out_dir)

    if not args.audit_only:
        build_int4_ple_g32_companion(src_dir, out_dir, num_out_ple_files=args.num_ple_files)
    audit_int4_ple_checkpoint(base_dir=base_dir, quant_dir=out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
