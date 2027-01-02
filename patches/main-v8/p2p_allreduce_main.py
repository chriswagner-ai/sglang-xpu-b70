"""Intel XPU BAR2 Posted-Write P2P AllReduce + Fused RMSNorm + FP8 Wire Compression (`sgl_kernel.p2p_allreduce`).

Purpose:
  Expose `sgl_xpu_p2p_ar` (`v0.3.5`) inside `sgl_kernel` for `TP=2` (1-hop direct BAR2) and
  `TP=4` (single-kernel 2-stage Hypercube Butterfly `rank^1 -> rank^2`) on Intel Arc Pro B70
  (BMG-G31), providing:
    - Idempotent `GroupCoordinator` Level-Zero IPC arena bootstrap (`maybe_init_xpu_p2p`) scoped
      strictly to matching TP rank tuples (`tp`, `attn_tp`, `moe_tp`)
    - Out-of-place `try_xpu_p2p_allreduce` (`BF16` wire for Target, `BF16` / `auto` / `FP8 e4m3fn`
      wire for speculative `DFlash2` drafter via `B70_P2P_DRAFT_FP8_WIRE=0|auto|1`)
    - Register-resident fused `try_xpu_p2p_allreduce_add_rmsnorm` (`RMSNorm` `weight_offset=0.0`
      and `GemmaRMSNorm` `weight_offset=1.0`), 100% `torch.xpu.XPUGraph` capture & replay safe.

Version history:
  0.3.7 (2026-12-06): Export public `within_p2p_threshold` for fused AR+RMSNorm gate (`add_norm.py`),
                      fix `B70_P2P_MAX_ROWS_TP{2,4}=0` semantics (explicit `<=0` strictly disables
                      P2P instead of falling back to bytes; unset/empty defers to `max_p2p_bytes`),
                      and add divisibility/shape guards in `try_xpu_p2p_allreduce_add_rmsnorm`
                      before `.view(-1, weight.numel())`.
  0.3.6 (2026-12-06): Replace fixed TP=4 row limit (`48` rows, calibrated on Qwen3.8 hidden=5120)
                      with model-agnostic payload byte threshold (`B70_P2P_MAX_BYTES_TP4=524288`,
                      512 KiB; `B70_P2P_MAX_BYTES_TP2=8388608`, 8 MiB). Empirical TP=4 crossover
                      on Qwen4-35B-A3B (`hidden=2048`) confirmed BAR2 P2P server decode peak gains
                      of +3.1% to +5.1% on nospec <=512 KiB and DFlash2 b=4 256 KiB, break-even
                      knee (-1.0%) at b=4 512 KiB, while oneCCL overtakes at >=1 MiB (+2.1-4.7%).
                      Preserves legacy `B70_P2P_MAX_ROWS_TP{2,4}` as explicit overrides when set.
  0.3.5 (2026-11-30): Add rank-tuple group matching (`_INIT_RANKS`) and `B70_P2P_DRAFT_FP8_WIRE=0|auto|1`.
  0.3.0 (2026-11-30): Initial `sgl-kernel-xpu` Python API & TP communicator state manager.
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_P2P_EXT = None
_P2P_EXT_FAILED = False
_INIT_DONE = False
_INIT_WORLD_SIZE = 0
_INIT_RANKS: Optional[Tuple[int, ...]] = None
_IN_DRAFT_FORWARD = False
_ELIGIBLE_GROUP_NAMES = frozenset({"tp", "attn_tp", "attention_tp", "moe_tp"})


def _get_ext():
    global _P2P_EXT, _P2P_EXT_FAILED
    if _P2P_EXT is not None:
        return _P2P_EXT
    if _P2P_EXT_FAILED:
        return None
    try:
        import sgl_xpu_p2p_ar as ext
        _P2P_EXT = ext
        return ext
    except Exception as exc:
        _P2P_EXT_FAILED = True
        logger.warning("[B70] sgl_xpu_p2p_ar unavailable, falling back to oneCCL: %s", exc)
        return None


def set_draft_forward_context(active: bool) -> None:
    global _IN_DRAFT_FORWARD
    _IN_DRAFT_FORWARD = active


def _resolve_draft_fp8_wire(input_: torch.Tensor) -> bool:
    if not _IN_DRAFT_FORWARD:
        return False
    mode = os.environ.get("B70_P2P_DRAFT_FP8_WIRE", "auto").strip().lower()
    if mode in ("1", "true", "on", "fp8"):
        return True
    if mode in ("auto",):
        # Gate-1 crossover: FP8 wire beats BF16 wire at >= 1 MiB (>= 103 rows @ K=5120)
        return (input_.numel() * input_.element_size()) >= (1024 * 1024)
    return False


def maybe_init_xpu_p2p(
    cpu_group,
    rank_in_group: int,
    world_size: int,
    device: torch.device,
    ranks: Optional[Sequence[int]] = None,
    group_name: str = "tp",
) -> bool:
    global _INIT_DONE, _INIT_WORLD_SIZE, _INIT_RANKS
    if os.environ.get("B70_P2P_ALLREDUCE", "1") != "1":
        return False
    if world_size not in (2, 4) or device is None or device.type != "xpu":
        return False
    base_name = group_name.split(":")[0] if group_name else ""
    if base_name not in _ELIGIBLE_GROUP_NAMES:
        return False
    ranks_tuple = tuple(int(r) for r in ranks) if ranks is not None else tuple(range(world_size))
    if _INIT_DONE:
        return _INIT_WORLD_SIZE == world_size and _INIT_RANKS == ranks_tuple
    ext = _get_ext()
    if ext is None:
        return False
    try:
        dev_idx = device.index if device.index is not None else torch.xpu.current_device()
        my_info = ext.init_p2p_arena(int(dev_idx), int(rank_in_group), int(world_size))
        all_infos = [None] * world_size
        dist.all_gather_object(all_infos, my_info, group=cpu_group)
        ext.connect_p2p_peers(all_infos)
        _INIT_DONE = True
        _INIT_WORLD_SIZE = world_size
        _INIT_RANKS = ranks_tuple
        slot_mib = getattr(ext, "SLOT_BYTES", 0) // (1024 * 1024)
        row_ovr = max_p2p_rows(world_size)
        logger.info(
            "[B70] sgl-kernel-xpu BAR2 P2P AllReduce v0.3.8 ACTIVE (%s): rank=%d/%d ranks=%s "
            "dev=xpu:%d slot=%dMiB max_bytes=%dKiB max_rows_override=%s fused_norm=%s draft_fp8_wire=%s",
            group_name,
            rank_in_group,
            world_size,
            list(ranks_tuple),
            dev_idx,
            slot_mib,
            max_p2p_bytes(world_size) // 1024,
            str(row_ovr) if row_ovr is not None else "none",
            os.environ.get("B70_P2P_FUSED_AR_NORM", "1"),
            os.environ.get("B70_P2P_DRAFT_FP8_WIRE", "auto"),
        )
        return True
    except Exception as exc:
        logger.warning("[B70] sgl_xpu_p2p_ar init failed on rank %d (staying on oneCCL): %s", rank_in_group, exc)
        return False


def is_xpu_p2p_ready(expected_world_size: int = 0) -> bool:
    if not _INIT_DONE or _P2P_EXT is None:
        return False
    return _P2P_EXT.is_p2p_initialized(expected_world_size)


def max_p2p_bytes(world_size: int = 0) -> int:
    """Model-agnostic payload byte threshold for BAR2 P2P AllReduce vs oneCCL crossover.

    Empirically validated on 4x Intel Arc Pro B70 across both hidden=5120 (Qwen3.8-27B,
    ~51 rows @ 512 KiB) and hidden=2048 (Qwen4-35B-A3B, 128 rows @ 512 KiB):
      - TP=4 (2-stage Hypercube): BAR2 P2P peak wins <= 512 KiB nospec / <= 256 KiB b=4
        (+3.1% to +5.1%), parity knee (-1.0%) at b=4 512 KiB; oneCCL wins >= 1 MiB.
      - TP=2 (1-hop direct BAR2): BAR2 P2P wins up to the full 8 MiB arena slot.
    """
    ws = world_size or _INIT_WORLD_SIZE
    if ws == 4:
        return int(os.environ.get("B70_P2P_MAX_BYTES_TP4", str(512 * 1024)))
    chunked = os.environ.get("B70_P2P_CHUNKED_TP2", "1") == "1"
    default_tp2 = 32 * 1024 * 1024 if chunked else 8 * 1024 * 1024
    return int(os.environ.get("B70_P2P_MAX_BYTES_TP2", str(default_tp2)))


def max_p2p_rows(world_size: int = 0) -> Optional[int]:
    """Explicit legacy row-count override (None defers to `max_p2p_bytes`; <=0 disables P2P)."""
    ws = world_size or _INIT_WORLD_SIZE
    key = "B70_P2P_MAX_ROWS_TP4" if ws == 4 else "B70_P2P_MAX_ROWS_TP2"
    raw = os.environ.get(key, "").strip()
    return int(raw) if raw else None


def within_p2p_threshold(rows: int, nbytes: int, world_size: int = 0) -> bool:
    if rows <= 0 or nbytes <= 0:
        return False
    row_override = max_p2p_rows(world_size)
    if row_override is not None:
        return row_override > 0 and rows <= row_override
    return nbytes <= max_p2p_bytes(world_size)


_within_p2p_threshold = within_p2p_threshold


def try_xpu_p2p_allreduce(input_: torch.Tensor, *, force_fp8_wire: Optional[bool] = None) -> Optional[torch.Tensor]:
    if not _INIT_DONE or _P2P_EXT is None:
        return None
    if input_.dim() < 1 or input_.shape[-1] <= 0:
        return None
    rows = input_.numel() // input_.shape[-1]
    nbytes = input_.numel() * input_.element_size()
    if not within_p2p_threshold(rows, nbytes, _INIT_WORLD_SIZE):
        return None
    use_fp8 = _resolve_draft_fp8_wire(input_) if force_fp8_wire is None else force_fp8_wire
    slot_bytes = getattr(_P2P_EXT, "SLOT_BYTES", 8 * 1024 * 1024)
    if (
        nbytes > slot_bytes
        and _INIT_WORLD_SIZE == 2
        and os.environ.get("B70_P2P_CHUNKED_TP2", "1") == "1"
        and input_.dtype == torch.bfloat16
        and not torch.xpu.is_current_stream_capturing()
    ):
        # 2x8MiB BAR2 P2P on ivhd0 is 1.92x faster than FP32 oneCCL on 16 MiB
        # (0.444 ms vs 0.854 ms) with max_diff=0.00000 (bit-identical FP32 accum).
        orig_shape = input_.shape
        hidden = int(input_.shape[-1])
        row_bytes = hidden * input_.element_size()
        chunk_rows = slot_bytes // row_bytes
        if chunk_rows >= 1:
            inp_2d = input_.contiguous().view(-1, hidden)
            total_rows = inp_2d.shape[0]
            if _P2P_EXT.can_p2p_allreduce(inp_2d[: min(chunk_rows, total_rows)], False):
                out = torch.empty_like(inp_2d)
                for off in range(0, total_rows, chunk_rows):
                    end = min(off + chunk_rows, total_rows)
                    out[off:end].copy_(_P2P_EXT.p2p_allreduce(inp_2d[off:end], False))
                return out.view(orig_shape)
        return None
    if not _P2P_EXT.can_p2p_allreduce(input_, use_fp8):
        if use_fp8 and _P2P_EXT.can_p2p_allreduce(input_, False):
            use_fp8 = False
        else:
            return None
    orig_shape = input_.shape
    out = _P2P_EXT.p2p_allreduce(input_, use_fp8)
    return out.view(orig_shape)


def try_xpu_p2p_allreduce_add_rmsnorm(
    input_: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    weight_offset: float = 0.0,
    expected_world_size: int = 0,
    force_fp8_wire: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not _INIT_DONE or _P2P_EXT is None:
        return None
    if expected_world_size > 0 and _INIT_WORLD_SIZE != expected_world_size:
        return None
    hidden_dim = weight.numel()
    if hidden_dim <= 0 or input_.numel() <= 0 or (input_.numel() % hidden_dim) != 0:
        return None
    if residual.numel() != input_.numel():
        return None
    orig_shape = input_.shape
    res_shape = residual.shape
    x_c = input_.contiguous().view(-1, hidden_dim) if input_.dim() != 2 or input_.shape[-1] != hidden_dim or not input_.is_contiguous() else input_
    if not within_p2p_threshold(x_c.shape[0], x_c.numel() * x_c.element_size(), _INIT_WORLD_SIZE):
        return None
    r_c = residual.contiguous().view(-1, hidden_dim) if residual.dim() != 2 or residual.shape[-1] != hidden_dim or not residual.is_contiguous() else residual
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    use_fp8 = _resolve_draft_fp8_wire(x_c) if force_fp8_wire is None else force_fp8_wire
    if not _P2P_EXT.can_p2p_allreduce_add_rmsnorm(x_c, r_c, w_c, use_fp8):
        if use_fp8 and _P2P_EXT.can_p2p_allreduce_add_rmsnorm(x_c, r_c, w_c, False):
            use_fp8 = False
        else:
            return None
    n_out, r_out = _P2P_EXT.p2p_allreduce_add_rmsnorm(
        x_c, r_c, w_c, float(eps), float(weight_offset), use_fp8
    )
    return n_out.view(orig_shape), r_out.view(res_shape)
