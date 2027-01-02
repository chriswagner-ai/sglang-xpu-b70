"""Row-wise top-k of a score matrix, resolved once per platform.

Staged `main-v9` overlay target:
  /sgl-workspace/sglang/python/sglang/kernels/ops/sampling/topk.py

Runtime toggle:
  B70_SGL_FAST_TOPK=1 (default) enables zero-spill 2-stage Xe2 SYCL exact top-k
  (`b70_sglang_fast_topk`) on Intel XPU for BF16/FP32 tensors (`1 <= k <= 64`,
  `V >= 1024`), replacing the slow `torch.topk` fallback on large vocabularies
  (DFlash2 candidate selector & sparse verify). Set `B70_SGL_FAST_TOPK=0` to disable.
"""

from __future__ import annotations

import glob
import importlib
import importlib.util
import logging
import os
from typing import Any

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

logger = logging.getLogger(__name__)

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None

_B70_SGL_FAST_TOPK_MOD: Any = None
_B70_SGL_FAST_TOPK_LOGGED_ACTIVE = False
_B70_SGL_FAST_TOPK_LOGGED_FALLBACKS: set[str] = set()
_B70_FAST_TOPK_MIN_V = 1024
_B70_FAST_TOPK_MAX_K = 64


def _load_b70_sgl_fast_topk() -> Any | None:
    global _B70_SGL_FAST_TOPK_MOD
    if _B70_SGL_FAST_TOPK_MOD is not None:
        return None if _B70_SGL_FAST_TOPK_MOD is False else _B70_SGL_FAST_TOPK_MOD

    candidates: list[str] = []
    env_so = os.getenv("B70_SGL_FAST_TOPK_SO", "").strip()
    if env_so:
        candidates.append(env_so)
    here = os.path.dirname(os.path.abspath(__file__))
    for directory in ("/patches", here):
        candidates.extend(
            sorted(glob.glob(os.path.join(directory, "b70_sglang_fast_topk*.so")))
        )

    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            spec = importlib.util.spec_from_file_location("b70_sglang_fast_topk", path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "fast_topk_xpu"):
                    _B70_SGL_FAST_TOPK_MOD = mod
                    logger.info("[B70_SGL_FAST_TOPK] Loaded extension from %s", path)
                    return mod
        except Exception as exc:  # pragma: no cover - fallback guard
            logger.warning(
                "[B70_SGL_FAST_TOPK] Failed to load extension from %s: %s", path, exc
            )

    try:
        mod = importlib.import_module("b70_sglang_fast_topk")
        if hasattr(mod, "fast_topk_xpu"):
            _B70_SGL_FAST_TOPK_MOD = mod
            return mod
    except Exception:
        pass

    _B70_SGL_FAST_TOPK_MOD = False
    return None


def _try_b70_sgl_fast_topk(
    scores: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    global _B70_SGL_FAST_TOPK_LOGGED_ACTIVE
    if os.getenv("B70_SGL_FAST_TOPK", "1") != "1":
        return None
    if (
        not scores.is_xpu
        or scores.ndim < 1
        or scores.dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    v = int(scores.shape[-1])
    if k < 1 or k > _B70_FAST_TOPK_MAX_K or v < k or v < _B70_FAST_TOPK_MIN_V:
        if v >= _B70_FAST_TOPK_MIN_V and "k_bounds" not in _B70_SGL_FAST_TOPK_LOGGED_FALLBACKS:
            _B70_SGL_FAST_TOPK_LOGGED_FALLBACKS.add("k_bounds")
            logger.info("[B70_SGL_FAST_TOPK] fallback (k=%d, V=%d) -> torch.topk", k, v)
        return None

    mod = _load_b70_sgl_fast_topk()
    if mod is None:
        if "ext_missing" not in _B70_SGL_FAST_TOPK_LOGGED_FALLBACKS:
            _B70_SGL_FAST_TOPK_LOGGED_FALLBACKS.add("ext_missing")
            logger.info("[B70_SGL_FAST_TOPK] fallback (extension unavailable) -> torch.topk")
        return None

    orig_shape = scores.shape
    s2d = scores if (scores.ndim == 2 and scores.is_contiguous()) else scores.reshape(-1, v).contiguous()
    if not _B70_SGL_FAST_TOPK_LOGGED_ACTIVE:
        _B70_SGL_FAST_TOPK_LOGGED_ACTIVE = True
        logger.info(
            "[B70_SGL_FAST_TOPK] active: shape=%s dtype=%s k=%d",
            tuple(orig_shape),
            scores.dtype,
            k,
        )
    vals, idxs = mod.fast_topk_xpu(s2d, int(k))
    if scores.ndim != 2:
        out_shape = (*orig_shape[:-1], int(k))
        vals = vals.reshape(out_shape)
        idxs = idxs.reshape(out_shape)
    return vals, idxs


def radix_topk(
    scores: torch.Tensor, k: int, sorted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending unless ``sorted`` is False.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    Without FlashInfer, or for a tensor that is not on the GPU, this is
    ``torch.topk``.
    """
    if _flashinfer_top_k is not None and scores.is_cuda:
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(), k, sorted=sorted, deterministic=True
        )
    if scores.is_xpu:
        fast_out = _try_b70_sgl_fast_topk(scores, k)
        if fast_out is not None:
            return fast_out
    return torch.topk(scores, k, dim=-1, sorted=sorted)


__all__ = ["radix_topk"]
