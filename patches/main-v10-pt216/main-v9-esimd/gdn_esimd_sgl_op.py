#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SGLang main-v9-esimd Integration Helper for Xe2 ESIMD Fused GDN Decode & Verify + RMSNormGated.

Layered non-destructively over `patches/main-v8/` as a `:ro` container overlay.

Provides:
  - Env toggle `B70_SGL_GDN_ESIMD` (default "1"; set "0" to force exact main-v8 stock path).
  - Pure host-metadata fast-path invariant check (0 GPU-CPU syncs, 100% XPUGraph capture-safe)
    for both plain decode (`is_decode`) and speculative target_verify (`is_target_verify`,
    DFlash2 b=8 / NEXTN b=4).
  - Transparent compatibility with HiCache (`page_first` / `envelope_layout` strided slot pitch,
    `extra_buffer` via `track_mamba_state_decode` and post-verify `scatter_mamba_states_after_mtp_verify`).
  - Automatic clean fallback on prefill/extend, EAGLE tree verify (`retrieve_parent_token != None`),
    ReplaySSM, lossless tuple verify, FP8 out_proj, non-FP32 ssm_state, or D > 16.
  - 1-time active / fallback logger for live TP=1/2/4 activation verification.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_TRIED = False
_SCRATCH_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_LOGGED_ACTIVE: set[str] = set()
_LOGGED_FALLBACK: set[str] = set()


def is_b70_sgl_gdn_esimd_enabled() -> bool:
    return os.getenv("B70_SGL_GDN_ESIMD", "1") == "1"


def _load_ext():
    global _EXT, _EXT_TRIED
    if not _EXT_TRIED:
        _EXT_TRIED = True
        for loader in (
            lambda: __import__("b70_gdn_esimd_sgl"),
            lambda: __import__("sglang.srt.models.b70_gdn_esimd_sgl", fromlist=["*"]),
        ):
            try:
                _EXT = loader()
                break
            except Exception:
                _EXT = None
        if _EXT is None:
            logger.warning("B70_SGL_GDN_ESIMD extension unavailable")
    return _EXT


def _is_xpu_capturing() -> bool:
    fn = getattr(torch.xpu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _get_scratch(device: torch.device, min_qkv_elems: int, min_db_elems: int):
    idx = device.index if device.index is not None else 0
    cached = _SCRATCH_CACHE.get(idx)
    if (
        cached is None
        or cached[0].numel() < min_qkv_elems
        or cached[1].numel() < min_db_elems
    ):
        if _is_xpu_capturing():
            return None, None
        qkv_buf = torch.empty((max(min_qkv_elems, 64 * 8192),), device=device, dtype=torch.float32)
        db_buf = torch.empty((max(min_db_elems, 64 * 32 * 2),), device=device, dtype=torch.float32)
        _SCRATCH_CACHE[idx] = (qkv_buf, db_buf)
        return qkv_buf, db_buf
    return cached


def _log_fallback_once(kind: str, reason: str) -> None:
    key = f"{kind}:{reason}"
    if key not in _LOGGED_FALLBACK:
        _LOGGED_FALLBACK.add(key)
        logger.info("B70_SGL_GDN_ESIMD fallback (%s): %s", kind, reason)


def can_use_b70_sgl_gdn_esimd(
    *,
    is_verify: bool,
    B: int,
    D: int,
    M: int,
    Hk: int,
    Hv: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_kernel_size: int,
    activation: str,
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor | None,
    norm_group_size: int | None,
    norm_before_gate: bool,
    norm_activation: str,
    cache_indices: torch.Tensor | None,
    query_start_loc: torch.Tensor | None = None,
    inter_conv: torch.Tensor | None = None,
    inter_ssm: torch.Tensor | None = None,
    inter_state_indices: torch.Tensor | None = None,
    retrieve_parent_token: torch.Tensor | None = None,
) -> tuple[bool, str]:
    if not is_b70_sgl_gdn_esimd_enabled():
        return False, "env_disabled"
    if _load_ext() is None:
        return False, "ext_missing"
    if B <= 0 or D <= 0 or D > 16 or M != B * D:
        return False, f"shape_B{B}_D{D}_M{M}"
    if head_k_dim != 128 or head_v_dim != 128 or conv_kernel_size != 4:
        return False, f"head_conv_{head_k_dim}_{head_v_dim}_{conv_kernel_size}"
    if Hv <= 0 or Hk <= 0 or (Hv % Hk) != 0:
        return False, f"heads_{Hk}_{Hv}"
    if activation not in ("silu", "swish"):
        return False, f"act_{activation}"
    if norm_bias is not None or norm_group_size is not None or not norm_before_gate:
        return False, "norm_cfg"
    if norm_activation not in ("sigmoid", "silu", "swish"):
        return False, f"norm_act_{norm_activation}"
    if retrieve_parent_token is not None:
        return False, "eagle_tree_verify"

    conv_dim = (2 * Hk + Hv) * 128
    if (
        not isinstance(projected_qkvz, torch.Tensor)
        or not projected_qkvz.is_xpu
        or projected_qkvz.dim() != 2
        or projected_qkvz.dtype != torch.bfloat16
        or projected_qkvz.stride(1) != 1
        or (projected_qkvz.data_ptr() % 32) != 0
        or (projected_qkvz.stride(0) % 16) != 0
        or projected_qkvz.size(1) < conv_dim + Hv * 128
    ):
        return False, "qkvz_layout"
    if (
        not isinstance(projected_ba, torch.Tensor)
        or not projected_ba.is_xpu
        or projected_ba.dim() != 2
        or projected_ba.dtype != torch.bfloat16
        or projected_ba.stride(1) != 1
        or projected_ba.size(1) < 2 * Hv
    ):
        return False, "ba_layout"
    if (
        conv_state is None
        or not conv_state.is_xpu
        or conv_state.dim() != 3
        or conv_state.dtype != torch.bfloat16
        or conv_state.size(1) != conv_dim
        or conv_state.size(2) != 3
        or conv_state.stride(2) != 1
        or conv_state.stride(1) != 3
        or (conv_state.stride(0) % 8) != 0
        or (conv_state.data_ptr() % 16) != 0
    ):
        return False, "conv_state_layout"
    if (
        ssm_state is None
        or not ssm_state.is_xpu
        or ssm_state.dim() != 4
        or ssm_state.dtype != torch.float32
        or ssm_state.size(1) != Hv
        or ssm_state.size(2) != 128
        or ssm_state.size(3) != 128
        or ssm_state.stride(3) != 1
        or ssm_state.stride(2) != 128
        or ssm_state.stride(1) != 128 * 128
        or (ssm_state.stride(0) % 16) != 0
        or (ssm_state.data_ptr() % 64) != 0
    ):
        return False, "ssm_state_layout"
    if conv_state.size(0) < ssm_state.size(0):
        return False, "slot_count_mismatch"
    if (
        not conv_weights.is_xpu
        or not conv_weights.is_contiguous()
        or conv_weights.dtype != torch.bfloat16
        or conv_weights.shape != (conv_dim, 4)
        or (conv_weights.data_ptr() % 64) != 0
    ):
        return False, "conv_weights_layout"
    if conv_bias is not None and (
        not conv_bias.is_xpu
        or not conv_bias.is_contiguous()
        or conv_bias.dtype != torch.bfloat16
        or conv_bias.numel() != conv_dim
        or (conv_bias.data_ptr() % 64) != 0
    ):
        return False, "conv_bias_layout"
    if (
        not A_log.is_xpu
        or not A_log.is_contiguous()
        or A_log.dtype != torch.float32
        or A_log.numel() != Hv
    ):
        return False, "A_log_layout"
    if (
        not dt_bias.is_xpu
        or not dt_bias.is_contiguous()
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or dt_bias.numel() != Hv
    ):
        return False, "dt_bias_layout"
    if (
        not norm_weight.is_xpu
        or not norm_weight.is_contiguous()
        or norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or norm_weight.numel() != 128
        or (norm_weight.data_ptr() % 64) != 0
    ):
        return False, "norm_weight_layout"
    if (
        cache_indices is None
        or not cache_indices.is_xpu
        or not cache_indices.is_contiguous()
        or cache_indices.dtype != torch.int32
        or cache_indices.numel() < B
    ):
        return False, "cache_indices_layout"
    if query_start_loc is not None and (
        not query_start_loc.is_xpu
        or not query_start_loc.is_contiguous()
        or query_start_loc.dtype != torch.int32
        or query_start_loc.numel() < B + 1
    ):
        return False, "qsl_layout"

    if is_verify:
        if (
            inter_conv is None
            or not inter_conv.is_xpu
            or inter_conv.dim() != 4
            or inter_conv.dtype != torch.bfloat16
            or inter_conv.size(1) < D
            or inter_conv.size(2) != conv_dim
            or inter_conv.size(3) != 3
        ):
            return False, "inter_conv_layout"
        if (
            inter_ssm is None
            or not inter_ssm.is_xpu
            or inter_ssm.dim() != 5
            or inter_ssm.dtype != torch.float32
            or inter_ssm.size(1) < D
            or inter_ssm.size(2) != Hv
            or inter_ssm.size(3) != 128
            or inter_ssm.size(4) != 128
            or inter_ssm.stride(4) != 1
            or inter_ssm.stride(3) != 128
            or inter_ssm.stride(2) != 128 * 128
            or (inter_ssm.stride(1) % 16) != 0
            or (inter_ssm.stride(0) % 16) != 0
            or (inter_ssm.data_ptr() % 64) != 0
        ):
            return False, "inter_ssm_layout"
        if inter_conv.size(0) < inter_ssm.size(0):
            return False, "inter_slot_mismatch"
        if (
            inter_state_indices is None
            or not inter_state_indices.is_xpu
            or not inter_state_indices.is_contiguous()
            or inter_state_indices.dtype != torch.int32
            or inter_state_indices.numel() < B
        ):
            return False, "inter_indices_layout"

    return True, "ok"


def try_sglang_gdn_esimd_forward(
    module,
    projected_states_qkvz: torch.Tensor,
    projected_states_ba: torch.Tensor,
    forward_batch,
    mode: int = -1,
) -> torch.Tensor | None:
    """Drop-in fast path called from `Qwen3_5GatedDeltaNet.forward` right after `_forward_input_proj`.

    Returns `normed_out` of shape `[M, Hv * 128]` (ready for `self.out_proj(...)`),
    or `None` to fall back cleanly to the exact `main-v8` stock path.
    """
    if not is_b70_sgl_gdn_esimd_enabled():
        return None
    if not isinstance(projected_states_qkvz, torch.Tensor) or not isinstance(projected_states_ba, torch.Tensor):
        return None
    if not projected_states_qkvz.is_xpu:
        return None

    is_decode = forward_batch.forward_mode.is_decode()
    is_verify = forward_batch.forward_mode.is_target_verify()
    if not (is_decode or is_verify):
        return None

    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.layers.attention.linear.utils import (
        select_verify_intermediate_state_indices,
    )
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    backend = getattr(backend, "linear_attn_backend", backend)
    if not isinstance(backend, GDNAttnBackend):
        return None

    # Check FP8 out_proj or prefill graph scope (fall back cleanly)
    from sglang.srt.models.qwen3_5 import _fp8_tuple_input
    from sglang.srt.layers.radix_linear_attention import is_in_prefill_graph_scope

    M = projected_states_qkvz.shape[0]
    if is_in_prefill_graph_scope() or _fp8_tuple_input(module.out_proj, M):
        return None

    layer = module.attn
    layer_cache = backend.state_layer_cache(layer.layer_id)
    metadata = backend.forward_metadata
    if metadata is None:
        return None

    # ReplaySSM and lossless tuple verify fall back to stock GDNAttnBackend
    if (
        getattr(metadata, "replayssm_write_pos", None) is not None
        or getattr(layer_cache, "replayssm_d", None) is not None
        or getattr(layer_cache, "replayssm_rawv", None) is not None
    ):
        _log_fallback_once("verify" if is_verify else "decode", "replayssm_enabled")
        return None

    conv_states = layer_cache.conv[0]
    ssm_states = layer_cache.temporal
    cache_indices = metadata.mamba_cache_indices
    query_start_loc = metadata.query_start_loc

    Hk = layer.num_k_heads
    Hv = layer.num_v_heads
    norm = module.norm
    norm_act = getattr(norm, "activation", "silu") or "silu"

    if is_decode:
        B = int(forward_batch.batch_size)
        D = 1
        ok, reason = can_use_b70_sgl_gdn_esimd(
            is_verify=False,
            B=B,
            D=D,
            M=M,
            Hk=Hk,
            Hv=Hv,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            conv_kernel_size=module.conv_kernel_size,
            activation=layer.activation,
            projected_qkvz=projected_states_qkvz,
            projected_ba=projected_states_ba,
            conv_state=conv_states,
            ssm_state=ssm_states,
            conv_weights=layer.conv_weights,
            conv_bias=layer.bias,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            norm_weight=norm.weight,
            norm_bias=norm.bias,
            norm_group_size=norm.group_size,
            norm_before_gate=norm.norm_before_gate,
            norm_activation=norm_act,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )
        if not ok:
            _log_fallback_once("decode", reason)
            return None

        needs_scratch = (mode in (2, 3)) or (mode < 0 and Hv != 2 * Hk)
        scr_qkv, scr_db = (None, None)
        if needs_scratch:
            scr_qkv, scr_db = _get_scratch(projected_states_qkvz.device, M * (2 * Hk + Hv) * 128, M * Hv * 2)
            if scr_qkv is None:
                _log_fallback_once("decode", "capture_scratch_grow")
                return None

        out = torch.empty((M, Hv, 128), device=projected_states_qkvz.device, dtype=projected_states_qkvz.dtype)
        ext = _load_ext()
        ext.gdn_fused_decode_sgl(
            out,
            projected_states_qkvz,
            projected_states_ba,
            conv_states,
            ssm_states,
            layer.conv_weights,
            layer.bias,
            layer.A_log,
            layer.dt_bias,
            norm.weight,
            float(norm.eps),
            norm_act == "sigmoid",
            cache_indices,
            query_start_loc,
            Hk,
            Hv,
            mode,
            scr_qkv,
            scr_db,
        )
        # Preserve HiCache / extra_buffer decode state tracking 100% identically!
        backend.track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        if "decode" not in _LOGGED_ACTIVE:
            _LOGGED_ACTIVE.add("decode")
            logger.info(
                "B70_SGL_GDN_ESIMD active (decode): B=%d Hk=%d Hv=%d qkvz_stride=%d conv_stride0=%d ssm_stride0=%d",
                B, Hk, Hv, projected_states_qkvz.stride(0), conv_states.stride(0), ssm_states.stride(0),
            )
        return out.reshape(M, Hv * 128)

    # target_verify path
    if getattr(forward_batch, "ragged_verify_layout", None) is not None:
        _log_fallback_once("verify", "ragged_verify_layout")
        return None
    spec_info = forward_batch.spec_info
    if spec_info is None:
        return None
    D = int(spec_info.draft_token_num)
    if D <= 0 or (M % D) != 0:
        _log_fallback_once("verify", f"M{M}_not_div_D{D}")
        return None
    B = M // D
    if getattr(layer_cache, "intermediate_ssm_u", None) is not None:
        _log_fallback_once("verify", "lossless_tuple_verify")
        return None
    inter_ssm = getattr(layer_cache, "intermediate_ssm", None)
    inter_conv_list = getattr(layer_cache, "intermediate_conv_window", None)
    inter_conv = inter_conv_list[0] if inter_conv_list else None
    inter_indices = select_verify_intermediate_state_indices(
        backend.verify_intermediate_state_indices,
        forward_batch.req_pool_indices,
        lambda: cache_indices[:B] >= 0,
        backend.req_to_token_pool.size,
        metadata.verify_scratch_rows,
    )

    ok, reason = can_use_b70_sgl_gdn_esimd(
        is_verify=True,
        B=B,
        D=D,
        M=M,
        Hk=Hk,
        Hv=Hv,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        conv_kernel_size=module.conv_kernel_size,
        activation=layer.activation,
        projected_qkvz=projected_states_qkvz,
        projected_ba=projected_states_ba,
        conv_state=conv_states,
        ssm_state=ssm_states,
        conv_weights=layer.conv_weights,
        conv_bias=layer.bias,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        norm_weight=norm.weight,
        norm_bias=norm.bias,
        norm_group_size=norm.group_size,
        norm_before_gate=norm.norm_before_gate,
        norm_activation=norm_act,
        cache_indices=cache_indices,
        query_start_loc=query_start_loc,
        inter_conv=inter_conv,
        inter_ssm=inter_ssm,
        inter_state_indices=inter_indices,
        retrieve_parent_token=metadata.retrieve_parent_token,
    )
    if not ok:
        _log_fallback_once("verify", reason)
        return None

    needs_scratch = (mode in (2, 3)) or (mode < 0 and not (Hv == 2 * Hk and B * Hk >= 8))
    scr_qkv, scr_db = (None, None)
    if needs_scratch:
        scr_qkv, scr_db = _get_scratch(projected_states_qkvz.device, M * (2 * Hk + Hv) * 128, M * Hv * 2)
        if scr_qkv is None:
            _log_fallback_once("verify", "capture_scratch_grow")
            return None

    out = torch.empty((M, Hv, 128), device=projected_states_qkvz.device, dtype=projected_states_qkvz.dtype)
    ext = _load_ext()
    ext.gdn_fused_verify_sgl(
        out,
        projected_states_qkvz,
        projected_states_ba,
        conv_states,
        ssm_states,
        inter_conv,
        inter_ssm,
        layer.conv_weights,
        layer.bias,
        layer.A_log,
        layer.dt_bias,
        norm.weight,
        float(norm.eps),
        norm_act == "sigmoid",
        cache_indices,
        inter_indices,
        query_start_loc,
        B,
        D,
        Hk,
        Hv,
        mode,
        scr_qkv,
        scr_db,
    )
    if "verify" not in _LOGGED_ACTIVE:
        _LOGGED_ACTIVE.add("verify")
        policy = "1k_zs" if (Hv == 2 * Hk and B * Hk >= 8) else "2k_sv4"
        logger.info(
            "B70_SGL_GDN_ESIMD active (verify/%s): B=%d D=%d Hk=%d Hv=%d qkvz_stride=%d conv_stride0=%d ssm_stride0=%d ic_strides=%s",
            policy, B, D, Hk, Hv, projected_states_qkvz.stride(0), conv_states.stride(0),
            ssm_states.stride(0), tuple(inter_conv.stride()),
        )
    return out.reshape(M, Hv * 128)
