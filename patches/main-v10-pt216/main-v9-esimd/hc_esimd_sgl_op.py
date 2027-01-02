#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SGLang main-v9-esimd Integration Helper for Xe2 ESIMD Fused HyperConnection Kernels.

Layered non-destructively over `patches/main-v8/` as a `:ro` container overlay.

Provides:
  - Env toggle `B70_SGL_HC_ESIMD` (default "1"; set "0" to force exact main-v8 stock path).
  - Auto-discovery of `b70_sglang_hc_esimd*.so` (via `B70_SGL_HC_ESIMD_SO`, normal
    sys.path import, `/patches/`, or alongside this module).
  - Zero-sync, XPUGraph-capture-safe dispatch for `GatedResidual.mix`:
      * 1 <= M <= MAX_ESIMD_M (64): full all-ESIMD `hc_mix_esimd` (M=1 256B/128B streaming
        GEMV; M=2..64 hardware `lsc_load_2d(Transposed=true)` + XMX `dpas<8, M_REP>`
        down+reduce+silu + up+SIMD16 gate_mix, 0 weight repack, 0 gate DRAM traffic).
      * M > MAX_ESIMD_M (prefill): `F.linear(normed, down_inj_w)` + 1-kernel
        `hc_split_silu_esimd` (replaces 2x `.contiguous()` + `hc_silu`) +
        `F.linear(act, up_w)` + `hc_gate_mix`.
  - 1-time active / fallback logger for live TP=1/2/4 activation verification.
"""

from __future__ import annotations

import glob
import importlib.util
import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_TRIED = False
_LOGGED_ACTIVE: set[str] = set()
_LOGGED_FALLBACK: set[str] = set()

# Empirical silicon crossover verified on 80-site Cold-L2 XPUGraph (Card 2, BMG-G31):
# All-ESIMD wins across the entire M = 1..64 range; M > 64 uses prefill split_silu + oneDNN.
_DEFAULT_MAX_ESIMD_M = 64


def is_b70_sgl_hc_esimd_enabled() -> bool:
    return os.getenv("B70_SGL_HC_ESIMD", "1") == "1"


def _max_esimd_m() -> int:
    raw = os.getenv("B70_SGL_HC_ESIMD_MAX_M", "")
    if raw:
        try:
            return max(0, min(64, int(raw)))
        except ValueError:
            pass
    return _DEFAULT_MAX_ESIMD_M


def _load_so_file(path: str):
    spec = importlib.util.spec_from_file_location("b70_sglang_hc_esimd", path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_ext():
    global _EXT, _EXT_TRIED
    if not _EXT_TRIED:
        _EXT_TRIED = True
        env_so = os.getenv("B70_SGL_HC_ESIMD_SO", "").strip()
        if env_so and os.path.isfile(env_so):
            try:
                _EXT = _load_so_file(env_so)
            except Exception as exc:
                logger.warning("B70_SGL_HC_ESIMD failed loading %s: %s", env_so, exc)
                _EXT = None
        if _EXT is None:
            for loader in (
                lambda: __import__("b70_sglang_hc_esimd"),
                lambda: __import__("sglang.srt.layers.b70_sglang_hc_esimd", fromlist=["*"]),
            ):
                try:
                    _EXT = loader()
                    break
                except Exception:
                    _EXT = None
        if _EXT is None:
            here = os.path.dirname(os.path.abspath(__file__))
            for d in (here, "/patches", "/sgl-workspace/patches"):
                matches = sorted(glob.glob(os.path.join(d, "b70_sglang_hc_esimd*.so")))
                if matches:
                    try:
                        _EXT = _load_so_file(matches[0])
                        if _EXT is not None:
                            break
                    except Exception:
                        _EXT = None
        if _EXT is None:
            logger.warning("B70_SGL_HC_ESIMD extension unavailable; using main-v8 SYCL HC path")
    return _EXT


def _log_active_once(tag: str, msg: str) -> None:
    if tag not in _LOGGED_ACTIVE:
        _LOGGED_ACTIVE.add(tag)
        logger.info("B70_SGL_HC_ESIMD ACTIVE [%s]: %s", tag, msg)


def _log_fallback_once(tag: str, msg: str) -> None:
    if tag not in _LOGGED_FALLBACK:
        _LOGGED_FALLBACK.add(tag)
        logger.info("B70_SGL_HC_ESIMD FALLBACK [%s]: %s", tag, msg)


def can_use_hc_mix_esimd(
    normed_c: torch.Tensor,
    down_inj_w: torch.Tensor,
    up_w: torch.Tensor,
    lowrank: int,
    hc_count: int,
    has_inject: bool,
) -> bool:
    if not is_b70_sgl_hc_esimd_enabled():
        return False
    ext = _load_ext()
    if ext is None:
        return False
    if normed_c.ndim != 2 or not normed_c.is_xpu or normed_c.dtype != torch.bfloat16:
        return False
    M, K = normed_c.shape
    max_m = _max_esimd_m()
    if M <= 0 or M > max_m:
        return False
    if hc_count != 4 and M > 32:
        return False
    if K < 128 or (K % 128) != 0:
        _log_fallback_once("k_mod128", f"K={K} not multiple of 128")
        return False
    if lowrank < 64 or (lowrank % 64) != 0:
        _log_fallback_once("lr_mod64", f"lowrank={lowrank} not multiple of 64")
        return False
    if (K % hc_count) != 0 or ((K // hc_count) % 16) != 0:
        _log_fallback_once("h_mod16", f"K={K}, hc_count={hc_count} invalid hidden_size")
        return False
    if (
        not down_inj_w.is_xpu
        or down_inj_w.dtype != torch.bfloat16
        or not down_inj_w.is_contiguous()
        or down_inj_w.shape[1] != K
        or down_inj_w.shape[0] < lowrank + (hc_count if has_inject else 0)
    ):
        _log_fallback_once("down_w", f"down_inj_w shape/dtype/contig incompatible: {tuple(down_inj_w.shape)}")
        return False
    if (
        not up_w.is_xpu
        or up_w.dtype != torch.bfloat16
        or not up_w.is_contiguous()
        or up_w.shape != (K, lowrank)
    ):
        _log_fallback_once("up_w", f"up_w shape/dtype/contig incompatible: {tuple(up_w.shape)}")
        return False
    if (
        (normed_c.data_ptr() & 63) != 0
        or (down_inj_w.data_ptr() & 63) != 0
        or (up_w.data_ptr() & 63) != 0
    ):
        _log_fallback_once("align64", "tensor pointer not 64B aligned")
        return False
    return True


def run_hc_mix_esimd(
    normed_c: torch.Tensor,
    down_inj_w: torch.Tensor,
    up_w: torch.Tensor,
    lowrank: int,
    hc_count: int,
    has_inject: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    ext = _load_ext()
    M, K = normed_c.shape
    _log_active_once(
        "mix_m1" if M == 1 else "mix_dpas",
        f"M={M}, K={K}, LR={lowrank}, HC={hc_count}, has_inject={has_inject}",
    )
    return ext.hc_mix_esimd(normed_c, down_inj_w, up_w, lowrank, hc_count, has_inject)


def try_hc_split_silu_esimd(
    proj: torch.Tensor,
    lowrank: int,
    hc_count: int,
    has_inject: bool,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    if not is_b70_sgl_hc_esimd_enabled():
        return None
    ext = _load_ext()
    if ext is None:
        return None
    if (
        proj.ndim != 2
        or not proj.is_xpu
        or proj.dtype != torch.bfloat16
        or proj.stride(1) != 1
        or (proj.stride(0) % 16) != 0
        or (lowrank % 16) != 0
        or proj.shape[1] < lowrank + (hc_count if has_inject else 0)
        or (proj.data_ptr() & 31) != 0
    ):
        return None
    _log_active_once(
        "prefill_split_silu",
        f"M={proj.shape[0]}, proj_stride0={proj.stride(0)}, LR={lowrank}, HC={hc_count}",
    )
    return ext.hc_split_silu_esimd(proj, lowrank, hc_count, has_inject)
