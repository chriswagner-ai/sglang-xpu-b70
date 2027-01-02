#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# serve_sglang_main_v9_esimd.sh — Turnkey launcher for SGLang `main` (`21648df5`) +
# `main-v9-esimd` (6 Zero-Spill Xe2 Intel ESIMD/SYCL engines + BAR2 P2P v0.3.8 + HiCache L3).
#
# Purpose:
#   Mounts non-destructive `:ro` Python overlays (`patches/main-v8/` + `patches/main-v9-esimd/`)
#   and compiled BMG AOT `.so` extensions (`build/main-v9-esimd/`) cleanly onto the pinned
#   `sglang-xpu:main-k090-neo2644` container (`Python 3.12.3`, `torch 2.14.0+xpu`,
#   `sglang-kernel-xpu 0.9.0`, `NEO 26.44.40734.8`, `IGC 2.43.9`).
#
#   All 6 `main-v9-esimd` Xe2 ESIMD/SYCL engines are independently toggleable (default `1`;
#   setting any toggle to `0` restores the exact `main-v8` overlay for that component):
#     1. `B70_SGL_MOE_ESIMD=1`      : Zero-repack K-inner direct ESIMD INT4 MoE (`320 -> 80` launches/step)
#     2. `B70_SGL_QSA_ESIMD=1`      : 5->1 launch ESIMD+DPAS+LSC2D HW-VNNI QSA sparse attention + fused gate
#     3. `B70_SGL_QSA_MQA_ESIMD=1`  : Request-grouped (`rpr=8/4/1`) ESIMD+DPAS+LSC2D QSA Indexer MQA decode
#     4. `B70_SGL_GDN_ESIMD=1`      : Single-kernel zero-spill ESIMD GDN decode/verify + RMSNormGated + Split-V4
#     5. `B70_SGL_FAST_TOPK=1`      : Zero-spill 2-stage SYCL BF16/FP32 radix_topk replacing torch.topk fallback
#     6. `B70_SGL_HC_ESIMD=1`       : Zero-spill XMX-DPAS ESIMD HyperConnection GatedResidual.mix (`80` sites)
#
# Quick start:
#   1. docker build -f docker/Dockerfile.main-k090-neo2644 -t sglang-xpu:main-k090-neo2644 .
#   2. bash scripts/build_main_v9_esimd.sh
#   3. TP=2 SPEC=dflash2 HICACHE=1 bash scripts/serve_sglang_main_v9_esimd.sh
#   4. DRY_RUN=1 TP=4 SPEC=dflash2 bash scripts/serve_sglang_main_v9_esimd.sh
#
# Version History:
#   1.0.0 (2027-01-02): Portable public launcher for `main-v9-esimd` over `main-v8`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=lib_b70_sglang_env.sh
source "${SCRIPT_DIR}/lib_b70_sglang_env.sh"

IMAGE="${IMAGE:-sglang-xpu:main-k090-neo2644}"
MODEL="${MODEL:-int4_int4ple}"           # int4_int4ple | int4_fp8ple | int4_bf16ple | bf16 | <path>
TP="${TP:-2}"                            # 1 | 2 | 4
ZE_MASK="${ZE_MASK:-}"                   # auto: highest TP Intel GPU indices (e.g. 1-GPU->0; 2-GPU->1/0,1; 4-GPU->3/2,3/0,1,2,3)
PORT="${PORT:-8027}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-131072}"
MEM_FRAC="${MEM_FRAC:-auto}"
CHUNK_SIZE="${CHUNK_SIZE:-4096}"
MAX_REQS="${MAX_REQS:-8}"
PLE_OFFLOAD="${PLE_OFFLOAD:-pinned}"     # pinned | gpu
TEXT_ONLY="${TEXT_ONLY:-1}"
KV_FP4_QUANT="${KV_FP4_QUANT:-0}"
DISABLE_GRAPH="${DISABLE_GRAPH:-0}"
GRAPH_BS="${GRAPH_BS:-}"
HICACHE="${HICACHE:-1}"                  # 1=enable 3-tier HiCache (L1 GDDR6 -> L2 DDR5 -> L3 NVMe)
HICACHE_SIZE="${HICACHE_SIZE:-}"
HICACHE_STORAGE_BACKEND="${HICACHE_STORAGE_BACKEND:-fast_file}"
HICACHE_READ_WORKERS="${HICACHE_READ_WORKERS:-8}"
HICACHE_WRITE_POLICY="${HICACHE_WRITE_POLICY:-write_through}"
HICACHE_IO_BACKEND="${HICACHE_IO_BACKEND:-kernel}"
HICACHE_MEM_LAYOUT="${HICACHE_MEM_LAYOUT:-page_first}"
HICACHE_L3_HOST_DIR="${HICACHE_L3_HOST_DIR:-${HOME}/.cache/sglang-main-hicache-l3}"
LINEAR_ATTN="${LINEAR_ATTN:-triton}"
LINEAR_ATTN_DECODE="${LINEAR_ATTN_DECODE:-intel_xpu}"
LINEAR_ATTN_PREFILL="${LINEAR_ATTN_PREFILL:-intel_xpu}"
LINEAR_ATTN_VERIFY="${LINEAR_ATTN_VERIFY:-intel_xpu}"
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-float32}"
MAMBA_FULL_MEMORY_RATIO="${MAMBA_FULL_MEMORY_RATIO:-0.22}"
B70_XPU_SYCL_HC="${B70_XPU_SYCL_HC:-1}"
SPEC="${SPEC:-none}"                     # none | nextn | dflash2
MTP_STEPS="${MTP_STEPS:-3}"
MTP_TOPK="${MTP_TOPK:-1}"
MTP_DRAFT_TOKENS="${MTP_DRAFT_TOKENS:-4}"
DRAFT_MODEL="${DRAFT_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
ENABLE_NEXTN_OVERLAYS="${ENABLE_NEXTN_OVERLAYS:-1}"
CKPT_LEVEL="${CKPT_LEVEL:-3}"
MAMBA_STRATEGY="${MAMBA_STRATEGY:-extra_buffer}"
ENABLE_TRITON_XPU_OVERLAYS="${ENABLE_TRITON_XPU_OVERLAYS:-1}"
ENABLE_QSA_XPU_OVERLAYS="${ENABLE_QSA_XPU_OVERLAYS:-1}"
ENABLE_P2P_OVERLAYS="${ENABLE_P2P_OVERLAYS:-1}"
ENABLE_GDN_SCHED_OVERLAYS="${ENABLE_GDN_SCHED_OVERLAYS:-1}"
P2P_AR="${P2P_AR:-1}"
P2P_FUSED_NORM="${P2P_FUSED_NORM:-1}"
P2P_CHUNKED_TP2="${P2P_CHUNKED_TP2:-1}"
P2P_MAX_BYTES_TP2="${P2P_MAX_BYTES_TP2:-33554432}"
P2P_MAX_BYTES_TP4="${P2P_MAX_BYTES_TP4:-524288}"
ONECCL_STATIC_STAGE="${ONECCL_STATIC_STAGE:-1}"
REASONING_PARSER="${REASONING_PARSER:-qwen4}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen4}"
PIN_MODE="${PIN_MODE:-tp${TP}}"
DP_REP="${DP_REP:-0}"
CPUSET="${CPUSET:-auto}"
CCL_AFF="${CCL_AFF:-auto}"
HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:-}"
DETACH="${DETACH:-1}"
DRY_RUN="${DRY_RUN:-0}"

# main-v9-esimd ESIMD/SYCL toggles (all independently toggleable)
B70_SGL_MOE_ESIMD="${B70_SGL_MOE_ESIMD:-1}"
B70_SGL_MOE_MAX_TOKENS="${B70_SGL_MOE_MAX_TOKENS:-auto}"
B70_SGL_QSA_ESIMD="${B70_SGL_QSA_ESIMD:-1}"
B70_SGL_QSA_ESIMD_MAX_ROWS="${B70_SGL_QSA_ESIMD_MAX_ROWS:-64}"
B70_SGL_QSA_MQA_ESIMD="${B70_SGL_QSA_MQA_ESIMD:-1}"
B70_SGL_GDN_ESIMD="${B70_SGL_GDN_ESIMD:-1}"
B70_SGL_FAST_TOPK="${B70_SGL_FAST_TOPK:-1}"
B70_SGL_HC_ESIMD="${B70_SGL_HC_ESIMD:-1}"
B70_SGL_HC_ESIMD_MAX_M="${B70_SGL_HC_ESIMD_MAX_M:-64}"

MAIN_V8_DIR="${MAIN_V8_DIR:-${REPO_ROOT}/patches/main-v8}"
MAIN_V9_DIR="${MAIN_V9_DIR:-${REPO_ROOT}/patches/main-v9-esimd}"
BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build/main-v9-esimd}"
EXT_SUFFIX="${EXT_SUFFIX:-.cpython-312-x86_64-linux-gnu.so}"
SITE_PKG="${SITE_PKG:-/opt/venv/lib/python3.12/site-packages}"
SGL_PKG="${SGL_PKG:-/sgl-workspace/sglang/python/sglang}"

QWEN4_MODELS_ROOT="${QWEN4_MODELS_ROOT:-${HOME}/models/qwen4-35b-a3b-autoround}"
BF16_SNAP_ROOT="${HOME}/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots"

resolve_qwen4_quant_dir() {
    local explicit_dir="$1"
    local hf_basename="$2"
    local repack_basename="$3"

    if [[ -n "${explicit_dir}" ]]; then
        MODEL_HOST_DIR="${explicit_dir}"
        MODEL_CONTAINER_PATH="/models/target"
        MOUNT_TARGET_MODEL=1
        return 0
    fi
    for cand in "${QWEN4_MODELS_ROOT}/${hf_basename}" "${QWEN4_MODELS_ROOT}/${repack_basename}"; do
        if [[ -d "${cand}" ]]; then
            MODEL_HOST_DIR="${cand}"
            MODEL_CONTAINER_PATH="/models/target"
            MOUNT_TARGET_MODEL=1
            return 0
        fi
    done
    local snap
    snap="$(ls -1dt "${HOME}/.cache/huggingface/hub"/models--*--"${hf_basename}"/snapshots/* 2>/dev/null | head -n 1 || true)"
    if [[ -n "${snap}" && -d "${snap}" ]]; then
        local repo_cache_name
        repo_cache_name="$(basename "$(dirname "$(dirname "${snap}")")")"
        MODEL_HOST_DIR="${snap}"
        MODEL_CONTAINER_PATH="/root/.cache/huggingface/hub/${repo_cache_name}/snapshots/$(basename "${snap}")"
        MOUNT_TARGET_MODEL=0
        return 0
    fi
    MODEL_HOST_DIR="${QWEN4_MODELS_ROOT}/${hf_basename}"
    MODEL_CONTAINER_PATH="/models/target"
    MOUNT_TARGET_MODEL=1
}

MODEL_CONTAINER_PATH="/models/target"
MOUNT_TARGET_MODEL=1
case "${MODEL}" in
    bf16)
        BF16_SNAP="$(ls -1dt "${BF16_SNAP_ROOT}"/* 2>/dev/null | head -n 1 || true)"
        if [[ -z "${BF16_SNAP}" || ! -d "${BF16_SNAP}" ]]; then
            if [[ "${DRY_RUN}" == "1" ]]; then
                BF16_SNAP="${BF16_SNAP_ROOT}/<snapshot>"
            else
                echo "ERROR: BF16 HF snapshot not found under ${BF16_SNAP_ROOT}" >&2
                exit 1
            fi
        fi
        MODEL_HOST_DIR="${BF16_SNAP}"
        MODEL_CONTAINER_PATH="/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/$(basename "${BF16_SNAP}")"
        MOUNT_TARGET_MODEL=0
        SERVED_NAME="Qwen/Qwen4-35B-A3B"
        ;;
    int4_bf16ple)
        resolve_qwen4_quant_dir "${INT4_BF16PLE_DIR:-}" "Qwen4-35B-A3B-W4A16-G128-AutoRound" "Qwen4-35B-A3B-W4A16-G128-AutoRound"
        SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-W4A16-G128-AutoRound}"
        ;;
    int4_fp8ple)
        resolve_qwen4_quant_dir "${INT4_FP8PLE_DIR:-}" "Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE" "Qwen4-35B-A3B-W4A16-G128-FP8PLE-AutoRound"
        SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE}"
        ;;
    int4_int4ple)
        resolve_qwen4_quant_dir "${INT4_INT4PLE_DIR:-}" "Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32" "Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound"
        SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound}"
        ;;
    *)
        MODEL_HOST_DIR="${MODEL}"
        if [[ ! -d "${MODEL}" && "${MODEL}" == */* && "${MODEL}" != /* ]]; then
            # HuggingFace Hub repo ID (e.g. Qwen/Qwen4-35B-A3B)
            MODEL_CONTAINER_PATH="${MODEL}"
            MOUNT_TARGET_MODEL=0
        fi
        SERVED_NAME="${SERVED_NAME:-$(basename "${MODEL}")}"
        ;;
esac

if [[ "${DRY_RUN}" != "1" && "${MOUNT_TARGET_MODEL}" == "1" && ! -d "${MODEL_HOST_DIR}" ]]; then
    echo "ERROR: Model directory not found: ${MODEL_HOST_DIR}" >&2
    echo "Set MODEL=/path/to/checkpoint or QWEN4_MODELS_ROOT=/path/to/models." >&2
    exit 1
fi

if [[ -z "${ZE_MASK}" ]]; then
    if [[ "${TP}" != "1" && "${TP}" != "2" && "${TP}" != "4" ]]; then
        echo "ERROR: Unsupported TP=${TP} (expected 1, 2, or 4)" >&2
        exit 1
    fi
    GPU_COUNT="$(python3 - "${TP}" <<'PY'
import glob, os, pathlib, sys
sim = os.environ.get("B70_SIM_GPU_COUNT", "").strip()
if sim.isdigit():
    print(int(sim))
    sys.exit(0)
bdfs = set()
for dev_link in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
    dev = pathlib.Path(dev_link)
    vfile = dev / "vendor"
    drm_dir = dev / "drm"
    try:
        if not vfile.is_file() or vfile.read_text().strip().lower() != "0x8086":
            continue
        if not drm_dir.is_dir() or not any(p.name.startswith("renderD") for p in drm_dir.iterdir()):
            continue
        bdfs.add(dev.resolve().name)
    except OSError:
        continue
if bdfs:
    print(len(bdfs))
    sys.exit(0)
renders = glob.glob("/dev/dri/renderD*")
print(len(renders) if renders else int(sys.argv[1]))
PY
)"
    if (( GPU_COUNT < TP )); then
        if [[ "${DRY_RUN}" == "1" ]]; then
            echo "[serve-main-v9-esimd] WARNING: Requested TP=${TP} exceeds detected Intel GPUs (${GPU_COUNT}); using 0..$((TP - 1)) for DRY_RUN." >&2
            ZE_MASK="$(seq -s, 0 $((TP - 1)))"
        else
            echo "ERROR: Requested TP=${TP} but only ${GPU_COUNT} Intel GPU(s) detected (set ZE_MASK explicitly to override)." >&2
            exit 1
        fi
    else
        ZE_MASK="$(seq -s, $((GPU_COUNT - TP)) $((GPU_COUNT - 1)))"
    fi
fi

if [[ "${MEM_FRAC}" == "auto" ]]; then
    safe_frac="$(b70_resolve_safe_mem_frac "${TP}" "${ZE_MASK}")"
    if [[ "${TP}" -eq 1 ]]; then
        MEM_FRAC="$(awk -v a="${safe_frac}" 'BEGIN { printf "%.2f", (a < 0.82 ? a : 0.82) }')"
    else
        MEM_FRAC="$(awk -v a="${safe_frac}" 'BEGIN { printf "%.2f", (a < 0.72 ? a : 0.72) }')"
    fi
fi

b70_resolve_cpu_pinning "${PIN_MODE}" "${TP}" "${DP_REP}" "${CPUSET}" "${CCL_AFF}"

TRITON_DIR="$(b70_resolve_triton_cache_dir "${IMAGE}")"
DOCKER_VOLS=(
    -v /dev/dri/by-path:/dev/dri/by-path:ro
    -v "${HOME}/.cache/huggingface:/root/.cache/huggingface"
)
if [[ -n "${TRITON_DIR}" ]]; then
    if [[ "${DRY_RUN}" != "1" ]]; then
        mkdir -p "${TRITON_DIR}/sglang/triton" "${TRITON_DIR}/sglang/inductor" "${TRITON_DIR}/triton"
    fi
    DOCKER_VOLS+=(
        -v "${TRITON_DIR}/sglang:/root/.cache/sglang"
        -v "${TRITON_DIR}/triton:/root/.triton"
    )
fi
if [[ "${MOUNT_TARGET_MODEL}" == "1" ]]; then
    DOCKER_VOLS+=(-v "${MODEL_HOST_DIR}:/models/target:ro")
fi

# Helper: mount a compiled .so extension cleanly (never let Docker synthesize an empty dir)
mount_optional_so() {
    local mod_name="$1"
    local label="$2"
    local so_path="${BUILD_DIR}/${mod_name}${EXT_SUFFIX}"
    if [[ -f "${so_path}" || "${DRY_RUN}" == "1" ]]; then
        DOCKER_VOLS+=(-v "${so_path}:${SITE_PKG}/${mod_name}${EXT_SUFFIX}:ro")
    else
        echo "[serve-main-v9-esimd] WARNING: ${so_path} not built yet (${label} will fall back cleanly). Run: bash scripts/build_main_v9_esimd.sh" >&2
    fi
}

# Core overlays (select v9 override where active so Docker never receives duplicate mount targets)
DOCKER_VOLS+=(
    -v "${MAIN_V8_DIR}/fast_file_store_main.py:${SGL_PKG}/srt/mem_cache/storage/fast_file/fast_file_store.py:ro"
)

if [[ "${ENABLE_QSA_XPU_OVERLAYS}" == "1" && "${B70_SGL_QSA_ESIMD}" == "1" ]]; then
    DOCKER_VOLS+=(-v "${MAIN_V9_DIR}/qwen4_exp_int4_ple_v9.py:${SGL_PKG}/srt/models/qwen4_exp.py:ro")
else
    DOCKER_VOLS+=(-v "${MAIN_V8_DIR}/qwen4_exp_int4_ple_main.py:${SGL_PKG}/srt/models/qwen4_exp.py:ro")
fi

# Track S5C: HyperConnection XMX-DPAS ESIMD
if [[ "${B70_SGL_HC_ESIMD}" == "1" ]]; then
    mount_optional_so "b70_sglang_hc_esimd" "B70_SGL_HC_ESIMD"
    DOCKER_VOLS+=(
        -v "${MAIN_V9_DIR}/hc_esimd_sgl_op.py:${SITE_PKG}/hc_esimd_sgl_op.py:ro"
        -v "${MAIN_V9_DIR}/hyperconnection_v9.py:${SGL_PKG}/srt/layers/hyperconnection.py:ro"
    )
else
    DOCKER_VOLS+=(-v "${MAIN_V8_DIR}/hyperconnection_main.py:${SGL_PKG}/srt/layers/hyperconnection.py:ro")
fi

if [[ "${ENABLE_TRITON_XPU_OVERLAYS}" == "1" ]]; then
    DOCKER_VOLS+=(
        -v "${MAIN_V8_DIR}/qwen4_ngram_main.py:${SGL_PKG}/kernels/ops/embeddings/qwen4_ngram.py:ro"
        -v "${MAIN_V8_DIR}/qwen4_gate_main.py:${SGL_PKG}/kernels/ops/elementwise/qwen4_gate.py:ro"
        -v "${MAIN_V8_DIR}/qwen4_short_conv_main.py:${SGL_PKG}/kernels/ops/mamba/qwen4_short_conv.py:ro"
        -v "${MAIN_V8_DIR}/small_copy_main.py:${SGL_PKG}/kernels/ops/memory/small_copy.py:ro"
        -v "${MAIN_V8_DIR}/dspark_dispatch_main.py:${SGL_PKG}/kernels/ops/speculative/dspark/dispatch.py:ro"
        -v "${MAIN_V8_DIR}/dflash_utils_main.py:${SGL_PKG}/srt/speculative/dflash_utils.py:ro"
        -v "${MAIN_V8_DIR}/kernels_dflash_main.py:${SGL_PKG}/kernels/ops/speculative/dflash.py:ro"
        -v "${MAIN_V8_DIR}/dflash_model_main.py:${SGL_PKG}/srt/models/dflash.py:ro"
        -v "${MAIN_V8_DIR}/memory_pool_main.py:${SGL_PKG}/srt/mem_cache/memory_pool.py:ro"
    )
fi

if [[ "${ENABLE_QSA_XPU_OVERLAYS}" == "1" ]]; then
    DOCKER_VOLS+=(
        -v "${MAIN_V8_DIR}/qsa_kernel_main.py:${SGL_PKG}/srt/layers/attention/qsa/kernel.py:ro"
        -v "${MAIN_V8_DIR}/qsa_sparse_attn_main.py:${SGL_PKG}/srt/layers/attention/qsa/sparse_attn.py:ro"
        -v "${MAIN_V8_DIR}/qsa_indexer_ops_main.py:${SGL_PKG}/kernels/ops/attention/qsa_indexer.py:ro"
        -v "${MAIN_V8_DIR}/qsa_graph_metadata_main.py:${SGL_PKG}/srt/layers/attention/qsa/graph_metadata.py:ro"
    )
    # Track S2: QSA 5->1 ESIMD + DPAS + LSC2D sparse attention + fused gate
    if [[ "${B70_SGL_QSA_ESIMD}" == "1" ]]; then
        mount_optional_so "b70_sglang_qsa_esimd" "B70_SGL_QSA_ESIMD"
        DOCKER_VOLS+=(
            -v "${MAIN_V9_DIR}/qwen_sparse_attn_backend_v9.py:${SGL_PKG}/srt/layers/attention/qwen_sparse_attn_backend.py:ro"
            -v "${MAIN_V9_DIR}/qsa_indexer_v9.py:${SGL_PKG}/srt/layers/attention/qsa/qsa_indexer.py:ro"
        )
    else
        DOCKER_VOLS+=(
            -v "${MAIN_V8_DIR}/qwen_sparse_attn_backend_main.py:${SGL_PKG}/srt/layers/attention/qwen_sparse_attn_backend.py:ro"
            -v "${MAIN_V8_DIR}/qsa_indexer_main.py:${SGL_PKG}/srt/layers/attention/qsa/qsa_indexer.py:ro"
        )
    fi
    # Track S4A: Request-grouped ESIMD+DPAS QSA Indexer MQA decode
    if [[ "${B70_SGL_QSA_MQA_ESIMD}" == "1" ]]; then
        mount_optional_so "b70_sglang_qsa_mqa_esimd" "B70_SGL_QSA_MQA_ESIMD"
        DOCKER_VOLS+=(
            -v "${MAIN_V9_DIR}/qsa_mqa_v9.py:${SGL_PKG}/srt/layers/attention/qsa/mqa.py:ro"
        )
    else
        DOCKER_VOLS+=(
            -v "${MAIN_V8_DIR}/qsa_mqa_main.py:${SGL_PKG}/srt/layers/attention/qsa/mqa.py:ro"
        )
    fi
fi

# Track S1: MoE INT4 ESIMD
if [[ "${B70_SGL_MOE_ESIMD}" == "1" ]]; then
    mount_optional_so "b70_sglang_moe_esimd" "B70_SGL_MOE_ESIMD"
    DOCKER_VOLS+=(
        -v "${MAIN_V9_DIR}/moe_wna16_v9.py:${SGL_PKG}/srt/layers/quantization/moe_wna16.py:ro"
    )
fi

# Track S3: GDN ESIMD + RMSNormGated
if [[ "${B70_SGL_GDN_ESIMD}" == "1" ]]; then
    mount_optional_so "b70_gdn_esimd_sgl" "B70_SGL_GDN_ESIMD"
    DOCKER_VOLS+=(
        -v "${MAIN_V9_DIR}/gdn_esimd_sgl_op.py:${SITE_PKG}/gdn_esimd_sgl_op.py:ro"
        -v "${MAIN_V9_DIR}/qwen3_5_v9.py:${SGL_PKG}/srt/models/qwen3_5.py:ro"
    )
fi

# Track S5A: Fast SYCL radix_topk (DFlash2 selector)
if [[ "${B70_SGL_FAST_TOPK}" == "1" ]]; then
    mount_optional_so "b70_sglang_fast_topk" "B70_SGL_FAST_TOPK"
    DOCKER_VOLS+=(
        -v "${MAIN_V9_DIR}/topk_v9.py:${SGL_PKG}/kernels/ops/sampling/topk.py:ro"
    )
fi

# BAR2 P2P AllReduce v0.3.8 + fused Residual+RMSNorm
if [[ "${ENABLE_P2P_OVERLAYS}" == "1" ]]; then
    mount_optional_so "sgl_xpu_p2p_ar" "BAR2 P2P v0.3.8"
    DOCKER_VOLS+=(
        -v "${MAIN_V8_DIR}/p2p_allreduce_main.py:${SITE_PKG}/sgl_kernel/p2p_allreduce.py:ro"
        -v "${MAIN_V8_DIR}/parallel_state_main.py:${SGL_PKG}/srt/distributed/parallel_state.py:ro"
        -v "${MAIN_V8_DIR}/add_norm_main.py:${SGL_PKG}/srt/layers/layer_boundary/residual/add_norm.py:ro"
        -v "${MAIN_V8_DIR}/allreduce_fusion_main.py:${SGL_PKG}/srt/layers/layer_boundary/fusions/allreduce.py:ro"
        -v "${MAIN_V8_DIR}/layernorm_main.py:${SGL_PKG}/srt/layers/layernorm.py:ro"
    )
fi

if [[ "${ENABLE_GDN_SCHED_OVERLAYS}" == "1" ]]; then
    DOCKER_VOLS+=(
        -v "${MAIN_V8_DIR}/gdn_xpu_main.py:${SGL_PKG}/srt/layers/attention/linear/kernels/gdn_xpu.py:ro"
        -v "${MAIN_V8_DIR}/hybrid_linear_attn_backend_main.py:${SGL_PKG}/srt/layers/attention/hybrid_linear_attn_backend.py:ro"
        -v "${MAIN_V8_DIR}/scheduler_main.py:${SGL_PKG}/srt/managers/scheduler.py:ro"
    )
fi

if [[ "${ENABLE_NEXTN_OVERLAYS}" == "1" ]]; then
    DOCKER_VOLS+=(
        -v "${MAIN_V8_DIR}/verify_sampling_main.py:${SGL_PKG}/kernels/ops/speculative/verify_sampling.py:ro"
        -v "${MAIN_V8_DIR}/eagle_utils_main.py:${SGL_PKG}/srt/speculative/eagle_utils.py:ro"
        -v "${MAIN_V8_DIR}/speculative_hook_main.py:${SGL_PKG}/srt/arg_groups/speculative_hook.py:ro"
        -v "${MAIN_V8_DIR}/eagle_worker_v2_main.py:${SGL_PKG}/srt/speculative/eagle_worker_v2.py:ro"
    )
fi

DOCKER_ENVS=(
    -e "ZE_ENABLE_PCI_ID_DEVICE_ORDER=1"
    -e "ZE_AFFINITY_MASK=${ZE_MASK}"
    -e "SGL_KERNEL_ARCH=_xe20"
    -e "SYCL_UR_USE_LEVEL_ZERO_V2=1"
    -e "SYCL_CACHE_PERSISTENT=0"
    -e "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1"
    -e "HF_HUB_OFFLINE=${HF_HUB_OFFLINE}"
    -e "SGLANG_ENABLE_WAR_BARRIER=1"
    -e "SGLANG_ENABLE_EMBED_REPLICATION=1"
    -e "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=${B70_SMALL_COPY:-1}"
    -e "SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED=${B70_SMALL_COPY_VEC:-1}"
    -e "B70_QSA_XE2_TRITON_CFG=${B70_QSA_XE2_TRITON_CFG:-1}"
    -e "B70_QSA_XE20_SPARSE=${B70_QSA_XE20_SPARSE:-1}"
    -e "B70_QSA_XE20_PREP=${B70_QSA_XE20_PREP:-1}"
    -e "B70_QSA_FAST_TOPK=${B70_QSA_FAST_TOPK:-1}"
    -e "B70_DSPARK_XPU_TRITON=${B70_DSPARK_XPU_TRITON:-1}"
    -e "B70_XPU_SYCL_HC=${B70_XPU_SYCL_HC}"
    -e "B70_KV_FP4_QUANT=${KV_FP4_QUANT}"
    -e "B70_OPT13_GDN_CHUNK_PREFILL=${B70_OPT13_GDN_CHUNK_PREFILL:-auto}"
    -e "B70_OPT13_GDN_CHUNK_MIN_TOKENS=${B70_OPT13_GDN_CHUNK_MIN_TOKENS:-64}"
    -e "B70_OPT13_GPU_ONLY_SEQLENS=${B70_OPT13_GPU_ONLY_SEQLENS:-1}"
    -e "B70_XPU_EAGLE_SAMPLING=${B70_XPU_EAGLE_SAMPLING:-1}"
    -e "B70_XPU_EAGLE_AUTO_REJECTION=${B70_XPU_EAGLE_AUTO_REJECTION:-1}"
    -e "B70_XPU_EAGLE_TOPK1_TRITON=${B70_XPU_EAGLE_TOPK1_TRITON:-1}"
    -e "B70_P2P_ALLREDUCE=${P2P_AR}"
    -e "B70_P2P_FUSED_AR_NORM=${P2P_FUSED_NORM}"
    -e "B70_P2P_CHUNKED_TP2=${P2P_CHUNKED_TP2}"
    -e "B70_P2P_MAX_BYTES_TP2=${P2P_MAX_BYTES_TP2}"
    -e "B70_P2P_MAX_BYTES_TP4=${P2P_MAX_BYTES_TP4}"
    -e "B70_ONECCL_STATIC_STAGE=${ONECCL_STATIC_STAGE}"
    -e "B70_SGL_MOE_ESIMD=${B70_SGL_MOE_ESIMD}"
    -e "B70_SGL_MOE_MAX_TOKENS=${B70_SGL_MOE_MAX_TOKENS}"
    -e "B70_SGL_QSA_ESIMD=${B70_SGL_QSA_ESIMD}"
    -e "B70_SGL_QSA_ESIMD_MAX_ROWS=${B70_SGL_QSA_ESIMD_MAX_ROWS}"
    -e "B70_SGL_QSA_MQA_ESIMD=${B70_SGL_QSA_MQA_ESIMD}"
    -e "B70_SGL_GDN_ESIMD=${B70_SGL_GDN_ESIMD}"
    -e "B70_SGL_FAST_TOPK=${B70_SGL_FAST_TOPK}"
    -e "B70_SGL_HC_ESIMD=${B70_SGL_HC_ESIMD}"
    -e "B70_SGL_HC_ESIMD_MAX_M=${B70_SGL_HC_ESIMD_MAX_M}"
    -e "OMP_NUM_THREADS=2"
    -e "MKL_NUM_THREADS=2"
    -e "OPENBLAS_NUM_THREADS=2"
    -e "TORCH_NUM_THREADS=2"
    -e "FI_TCP_IFACE=lo"
    -e "FI_PROVIDER=tcp"
    -e "GLOO_SOCKET_IFNAME=lo"
    -e "SGLANG_CACHE_DIR=/root/.cache/sglang"
    -e "TRITON_CACHE_DIR=/root/.cache/sglang/triton"
    -e "TORCHINDUCTOR_CACHE_DIR=/root/.cache/sglang/inductor"
)

# Never pass CCL_* env vars on TP=1 (avoids single-card oneCCL overhead/hangs)
if [[ "${TP}" -gt 1 ]]; then
    DOCKER_ENVS+=(
        -e "CCL_ZE_IPC_EXCHANGE=drmfd"
        -e "CCL_ENABLE_SYCL_KERNELS=1"
        -e "CCL_ATL_TRANSPORT=ofi"
        -e "CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0"
        -e "CCL_WORKER_COUNT=1"
    )
    if [[ -n "${B70_RESOLVED_CCL_AFF}" ]]; then
        DOCKER_ENVS+=(-e "CCL_WORKER_AFFINITY=${B70_RESOLVED_CCL_AFF}")
    fi
fi

if [[ "${HICACHE}" == "1" ]]; then
    if [[ "${DRY_RUN}" != "1" ]]; then
        mkdir -p "${HICACHE_L3_HOST_DIR}"
    fi
    DOCKER_VOLS+=(-v "${HICACHE_L3_HOST_DIR}:/root/.cache/sglang-hicache-l3")
    DOCKER_ENVS+=(-e "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/root/.cache/sglang-hicache-l3")
fi

MODEL_OVERRIDE_JSON="$(python3 - "${TEXT_ONLY}" <<'PY'
import json, sys
text_only = sys.argv[1] == "1"
ov = {}
if text_only:
    ov["language_model_only"] = True
print(json.dumps(ov) if ov else "")
PY
)"

MODEL_TAG="$(basename "${MODEL}")"
CONTAINER_NAME="${CONTAINER_NAME:-b70-sglang-v9-esimd-${MODEL_TAG}-tp${TP}-p${PORT}}"
CONTAINER_NAME="$(printf '%s' "${CONTAINER_NAME}" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9-' '-' | sed 's/^-//;s/-$//')"
RENDER_GID="$(stat -c '%g' /dev/dri/renderD128 2>/dev/null || echo "render")"

SGLANG_ARGS=(
    python3 -m sglang.launch_server
    --model-path "${MODEL_CONTAINER_PATH}"
    --served-model-name "${SERVED_NAME}"
    --device xpu
    --host 0.0.0.0
    --port "${PORT}"
    --tp-size "${TP}"
    --trust-remote-code
    --dtype bfloat16
    --context-length "${MAX_LEN}"
    --mem-fraction-static "${MEM_FRAC}"
    --chunked-prefill-size "${CHUNK_SIZE}"
    --max-running-requests "${MAX_REQS}"
    --attention-backend intel_xpu
    --hybrid-cache-checkpoints-level "${CKPT_LEVEL}"
    --reasoning-parser "${REASONING_PARSER}"
    --tool-call-parser "${TOOL_CALL_PARSER}"
    --mamba-ssm-dtype "${MAMBA_SSM_DTYPE}"
    --mamba-full-memory-ratio "${MAMBA_FULL_MEMORY_RATIO}"
)

if [[ -n "${LINEAR_ATTN}" ]]; then SGLANG_ARGS+=(--linear-attn-backend "${LINEAR_ATTN}"); fi
if [[ -n "${LINEAR_ATTN_DECODE}" ]]; then SGLANG_ARGS+=(--linear-attn-decode-backend "${LINEAR_ATTN_DECODE}"); fi
if [[ -n "${LINEAR_ATTN_PREFILL}" ]]; then SGLANG_ARGS+=(--linear-attn-prefill-backend "${LINEAR_ATTN_PREFILL}"); fi
if [[ -n "${LINEAR_ATTN_VERIFY}" ]]; then SGLANG_ARGS+=(--linear-attn-verify-backend "${LINEAR_ATTN_VERIFY}"); fi
if [[ -n "${MAMBA_STRATEGY}" ]]; then SGLANG_ARGS+=(--mamba-radix-cache-strategy "${MAMBA_STRATEGY}"); fi
if [[ "${PLE_OFFLOAD}" == "pinned" ]]; then
    SGLANG_ARGS+=(--ple-offload-embedding --ple-offload-backend pinned)
elif [[ "${PLE_OFFLOAD}" == "gpu" ]]; then
    SGLANG_ARGS+=(--no-ple-offload-embedding)
fi
if [[ -n "${MODEL_OVERRIDE_JSON}" ]]; then SGLANG_ARGS+=(--json-model-override-args "${MODEL_OVERRIDE_JSON}"); fi
if [[ "${TEXT_ONLY}" == "1" ]]; then SGLANG_ARGS+=(--disable-multimodal); fi

if [[ "${HICACHE}" == "1" ]]; then
    hc_sz="${HICACHE_SIZE:-}"
    if [[ -z "${hc_sz}" ]]; then
        if [[ "${TP}" -ge 4 ]]; then hc_sz=10
        elif [[ "${TP}" -eq 2 ]]; then hc_sz=16
        else hc_sz=20
        fi
    fi
    SGLANG_ARGS+=(
        --enable-hierarchical-cache
        --hicache-size "${hc_sz}"
        --hicache-write-policy "${HICACHE_WRITE_POLICY}"
        --hicache-io-backend "${HICACHE_IO_BACKEND}"
        --hicache-mem-layout "${HICACHE_MEM_LAYOUT}"
        --hicache-storage-backend "${HICACHE_STORAGE_BACKEND}"
    )
    if [[ "${HICACHE_STORAGE_BACKEND}" == "fast_file" && "${HICACHE_READ_WORKERS}" -gt 1 ]]; then
        SGLANG_ARGS+=(--hicache-storage-backend-extra-config "{\"read_workers\": ${HICACHE_READ_WORKERS}}")
    fi
fi

if [[ "${DISABLE_GRAPH}" == "1" ]]; then
    SGLANG_ARGS+=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)
else
    if [[ -z "${GRAPH_BS}" ]]; then
        GRAPH_BS="$(b70_default_graph_bs "${TP}" "${MAX_REQS}")"
    fi
    # shellcheck disable=SC2206
    GRAPH_BS_ARR=(${GRAPH_BS})
    SGLANG_ARGS+=(--cuda-graph-backend-decode full --cuda-graph-bs-decode "${GRAPH_BS_ARR[@]}")
fi

if [[ -n "${EXTRA_SGLANG_ARGS}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${EXTRA_SGLANG_ARGS})
    SGLANG_ARGS+=("${EXTRA_ARR[@]}")
fi

if [[ "${SPEC}" == "nextn" ]]; then
    SGLANG_ARGS+=(
        --speculative-algorithm NEXTN
        --speculative-num-steps "${MTP_STEPS}"
        --speculative-eagle-topk "${MTP_TOPK}"
        --speculative-num-draft-tokens "${MTP_DRAFT_TOKENS}"
    )
elif [[ "${SPEC}" == "dflash2" ]]; then
    DRAFT_ARG="${DRAFT_MODEL}"
    if [[ -d "${DRAFT_MODEL}" ]]; then
        DOCKER_VOLS+=(-v "${DRAFT_MODEL}:/models/draft:ro")
        DRAFT_ARG="/models/draft"
    else
        SNAP_ROOT="${HOME}/.cache/huggingface/hub/models--${DRAFT_MODEL//\//--}/snapshots"
        if [[ -d "${SNAP_ROOT}" ]]; then
            SNAP_DIR="$(ls -1dt "${SNAP_ROOT}"/* 2>/dev/null | head -n 1 || true)"
            if [[ -n "${SNAP_DIR}" ]]; then
                DRAFT_ARG="/root/.cache/huggingface/hub/models--${DRAFT_MODEL//\//--}/snapshots/$(basename "${SNAP_DIR}")"
            fi
        fi
    fi
    SGLANG_ARGS+=(
        --speculative-algorithm DFLASH
        --speculative-draft-model-path "${DRAFT_ARG}"
        --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE}"
        --speculative-draft-kv-cache-dtype bf16
    )
fi

DOCKER_CMD=(
    docker run
    --name "${CONTAINER_NAME}"
    --device /dev/dri:/dev/dri
    --group-add video
    --group-add "${RENDER_GID}"
    --cap-add=SYS_PTRACE
    --ipc=host
    --shm-size=32g
    --ulimit memlock=-1:-1
    -p "${HOST}:${PORT}:${PORT}"
)
if [[ -n "${B70_RESOLVED_CPUSET}" ]]; then DOCKER_CMD+=(--cpuset-cpus="${B70_RESOLVED_CPUSET}"); fi
if [[ "${DETACH}" == "1" ]]; then DOCKER_CMD+=(-d); else DOCKER_CMD+=(--rm); fi
DOCKER_CMD+=("${DOCKER_VOLS[@]}" "${DOCKER_ENVS[@]}" "${IMAGE}" "${SGLANG_ARGS[@]}")

echo "=== serve_sglang_main_v9_esimd.sh (v1.0.0) ==="
echo "  Container : ${CONTAINER_NAME}"
echo "  Image     : ${IMAGE}"
echo "  Model     : ${MODEL_HOST_DIR} (${SERVED_NAME})"
echo "  Spec      : ${SPEC} (dflash_block=${DFLASH_BLOCK_SIZE}, mtp_steps=${MTP_STEPS})"
echo "  Topology  : TP=${TP}, ZE_MASK=${ZE_MASK}, CPUSET=${B70_RESOLVED_CPUSET:-unpinned}, PORT=${HOST}:${PORT}"
echo "  v9 ESIMD  : MOE=${B70_SGL_MOE_ESIMD}(max=${B70_SGL_MOE_MAX_TOKENS}) QSA=${B70_SGL_QSA_ESIMD} MQA=${B70_SGL_QSA_MQA_ESIMD} GDN=${B70_SGL_GDN_ESIMD} TOPK=${B70_SGL_FAST_TOPK} HC=${B70_SGL_HC_ESIMD}(max=${B70_SGL_HC_ESIMD_MAX_M})"

if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'CMD:'; printf ' %q' "${DOCKER_CMD[@]}"; echo
    exit 0
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    docker stop -t 15 "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

"${DOCKER_CMD[@]}"
if [[ "${DETACH}" == "1" ]]; then
    echo "Started ${CONTAINER_NAME}. Tail logs with: docker logs -f ${CONTAINER_NAME}"
fi
