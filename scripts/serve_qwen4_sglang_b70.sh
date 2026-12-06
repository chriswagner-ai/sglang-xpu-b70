#!/usr/bin/env bash
# serve_qwen4_sglang_b70.sh — Isolated SGLang-XPU Qwen4-35B-A3B + Golden Stack v6 + DFlash2 launcher.
#
# Purpose:
#   Launches `Qwen/Qwen4-35B-A3B` (BF16 or calibrated AutoRound W4A16-G128 BF16-PLE / FP8-PLE /
#   INT4-PLE-G32) inside the `sglang-xpu-b70:qwen4-v6` container with Golden Stack v6 (`P2P v0.3.7`)
#   runtime guardrails from `scripts/lib_b70_sglang_env.sh` and optional `RadixArk/Qwen4-35B-A3B-Dflash2`
#   speculative decoding + XPUGraph + native Xe20 SYCL W4A16 MoE.
#
# Version History:
#   1.4.0 (2026-12-06): Pass --disable-multimodal when TEXT_ONLY=1; support DP=2 x TP=2 CPU pinning,
#                       CONTAINER_NAME override, INT4-PLE-G32 overlay, and EXTRA_SGLANG_ARGS passthrough.
#   1.5.0 (2026-12-06): Sanitized public launcher targeting `sglang-xpu-b70:qwen4-v6` and configurable
#                       `QWEN4_MODELS_ROOT` (no hardcoded local paths).
#   1.5.1 (2026-12-06): Auto-resolve both HF-Hub (`...-AutoRound-{FP8PLE,INT4PLE-G32}`) and local repack
#                       (`...-{FP8PLE,INT4PLE-G32}-AutoRound`) directory names plus HF snapshot cache;
#                       document & guard Qwen4 `HICACHE=0` constraint on `sglang@23abe0e4f`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_b70_sglang_env.sh
source "${SCRIPT_DIR}/lib_b70_sglang_env.sh"

IMAGE="${IMAGE:-sglang-xpu-b70:qwen4-v6}"
MODEL="${MODEL:-int4_bf16ple}"          # bf16 | int4_bf16ple | int4_fp8ple | int4_int4ple | <path>
SPEC="${SPEC:-none}"                    # none | dflash2
DRAFT_MODEL="${DRAFT_MODEL:-RadixArk/Qwen4-35B-A3B-Dflash2}"
TP="${TP:-1}"                           # 1 | 2 | 4
ZE_MASK="${ZE_MASK:-}"                  # default: TP=1->3, TP=2->1,3, TP=4->0,1,2,3
PORT="${PORT:-8021}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-32768}"
MEM_FRAC="${MEM_FRAC:-auto}"
CHUNK_SIZE="${CHUNK_SIZE:-auto}"
SYCL_W4A16_MOE="${SYCL_W4A16_MOE:-1}"
KV_FP4_QUANT="${KV_FP4_QUANT:-1}"       # 1=official Qwen4 FP4 KV round-trip, 0=disable for BF16 parity
PLE_OFFLOAD="${PLE_OFFLOAD:-pinned}"    # pinned | gpu
DFLASH_INT4="${DFLASH_INT4:-0}"         # 0=lossless BF16 draft, 1=W4A16 draft quant
LMHEAD_INT4="${LMHEAD_INT4:-0}"         # 0=BF16 draft lm_head, 1=INT4 draft lm_head
DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
DFLASH_BLOCK_VERIFY="${DFLASH_BLOCK_VERIFY:-0}"
TEXT_ONLY="${TEXT_ONLY:-0}"             # 1=skip visual tower
DISABLE_GRAPH="${DISABLE_GRAPH:-0}"     # 1=--disable-cuda-graph (debug/comparison)
GRAPH_BS="${GRAPH_BS:-}"                # default: auto from b70_default_graph_bs
MAX_REQS="${MAX_REQS:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
HICACHE="${HICACHE:-0}"                 # Keep 0 on sglang@23abe0e4f (Qwen4 HiCache L3 NVMe unsupported; 3-tier L3 applies to Qwen3.8)
HICACHE_SIZE="${HICACHE_SIZE:-}"
PIN_MODE="${PIN_MODE:-tp${TP}}"         # tp1 | tp2 | tp4 | dp2
DP_REP="${DP_REP:-0}"                   # 0 or 1 when PIN_MODE=dp2
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:-}"
DETACH="${DETACH:-1}"
DRY_RUN="${DRY_RUN:-0}"

QWEN4_MODELS_ROOT="${QWEN4_MODELS_ROOT:-${HOME}/models/qwen4-35b-a3b-autoround}"
BF16_SNAP_ROOT="${HOME}/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots"
export B70_QWEN4_INT4_PLE="${B70_QWEN4_INT4_PLE:-1}"

# Resolve local directory (either HF repo basename or local repack basename) or HF Hub cache snapshot.
# Sets MODEL_HOST_DIR, MODEL_CONTAINER_PATH, and MOUNT_TARGET_MODEL.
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
        SERVED_NAME="Qwen4-35B-A3B-W4A16-G128-AutoRound"
        ;;
    int4_fp8ple)
        resolve_qwen4_quant_dir "${INT4_FP8PLE_DIR:-}" "Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE" "Qwen4-35B-A3B-W4A16-G128-FP8PLE-AutoRound"
        SERVED_NAME="Qwen4-35B-A3B-W4A16-G128-AutoRound-FP8PLE"
        ;;
    int4_int4ple)
        resolve_qwen4_quant_dir "${INT4_INT4PLE_DIR:-}" "Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32" "Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound"
        SERVED_NAME="Qwen4-35B-A3B-W4A16-G128-AutoRound-INT4PLE-G32"
        ;;
    *)
        MODEL_HOST_DIR="${MODEL}"
        SERVED_NAME="${SERVED_NAME:-$(basename "${MODEL}")}"
        ;;
esac

if [[ "${HICACHE}" == "1" ]]; then
    if [[ "${MODEL}" == "int4_int4ple" ]]; then
        echo "ERROR: Qwen4 INT4-PLE-G32 (int4_asym_g32) does not support HiCache / enable_hi_engram, and Qwen4 HiCache L3 NVMe is unsupported on sglang@23abe0e4f. Keep HICACHE=0." >&2
        exit 1
    fi
    echo "WARNING: Qwen4 HiCache L3 NVMe is unsupported on pinned pre-v1.0 sglang@23abe0e4f (3-tier L3 NVMe applies to Qwen3.8 on Golden Stack v6)." >&2
fi

if [[ "${DRY_RUN}" != "1" && ! -d "${MODEL_HOST_DIR}" ]]; then
    echo "ERROR: Model directory not found: ${MODEL_HOST_DIR}" >&2
    exit 1
fi

if [[ -z "${ZE_MASK}" ]]; then
    case "${TP}" in
        1) ZE_MASK="3" ;;
        2) ZE_MASK="1,3" ;;
        4) ZE_MASK="0,1,2,3" ;;
        *) echo "ERROR: Unsupported TP=${TP}" >&2; exit 1 ;;
    esac
fi

if [[ "${MEM_FRAC}" == "auto" ]]; then
    if [[ "${TP}" -eq 1 ]]; then
        MEM_FRAC="0.90"
    else
        safe_frac="$(b70_resolve_safe_mem_frac "${TP}" "${ZE_MASK}")"
        # Qwen4 hybrid (30x GDN + 10x QSA + ViT + DFlash2) needs extra activation/oneCCL headroom
        # during chunked prefill; 0.72 yields ~480K KV tokens on TP=2 (~3.6x 131K).
        MEM_FRAC="$(awk -v a="${safe_frac}" 'BEGIN { printf "%.2f", (a < 0.72 ? a : 0.72) }')"
    fi
fi

if [[ "${CHUNK_SIZE}" == "auto" ]]; then
    if [[ "${TP}" -eq 1 ]]; then
        CHUNK_SIZE="$(b70_default_chunk_size "${tp:-${TP}}")"
    else
        CHUNK_SIZE="4096"
    fi
fi

# Resolve CPU pinning (physical cores, zero SMT)
b70_resolve_cpu_pinning "${PIN_MODE}" "${TP}" "${DP_REP}" "${CPUSET:-auto}" "${CCL_AFF:-auto}"

if [[ "${HICACHE}" == "1" ]]; then
    export B70_HICACHE_L3_HOST_DIR="${B70_HICACHE_L3_HOST_DIR:-${HOME}/.cache/sglang-hicache-l3}"
    export B70_MAMBA_HOST_ONLY_CKPT="${B70_MAMBA_HOST_ONLY_CKPT:-1}"
fi

# Build Docker volumes (includes JIT caches + optional INT4-PLE overlay when B70_QWEN4_INT4_PLE=1)
b70_build_docker_vols "${IMAGE}" "${B70_PATCH_DIR}"

# Mount local model dir read-only at /models/target (skip for HF cache snapshots)
if [[ "${MOUNT_TARGET_MODEL}" == "1" ]]; then
    B70_DOCKER_VOLS+=(-v "${MODEL_HOST_DIR}:/models/target:ro")
fi

# Build XPU runtime env flags (Gotcha #20 & #26 handled inside)
export DFLASH_INT4 LMHEAD_INT4
b70_build_docker_envs "${TP}" "${ZE_MASK}" "${B70_RESOLVED_CCL_AFF}"
B70_DOCKER_ENVS+=(
    -e "B70_QWEN4_SYCL_W4A16_MOE=${SYCL_W4A16_MOE}"
)

# Resolve local cached snapshot path for DFlash2 drafter (offline-safe)
DRAFT_ARG="${DRAFT_MODEL}"
if [[ "${SPEC}" == "dflash2" && ! -d "${DRAFT_MODEL}" ]]; then
    SNAP_ROOT="${HOME}/.cache/huggingface/hub/models--${DRAFT_MODEL//\//--}/snapshots"
    if [[ -d "${SNAP_ROOT}" ]]; then
        SNAP_DIR="$(ls -1dt "${SNAP_ROOT}"/* 2>/dev/null | head -n 1 || true)"
        if [[ -n "${SNAP_DIR}" ]]; then
            DRAFT_ARG="/root/.cache/huggingface/hub/models--${DRAFT_MODEL//\//--}/snapshots/$(basename "${SNAP_DIR}")"
        fi
    fi
fi

# Build JSON model override args (kv_fp4_quant / language_model_only)
MODEL_OVERRIDE_JSON="$(python3 - "${KV_FP4_QUANT}" "${TEXT_ONLY}" <<'PY'
import json, sys
kv_fp4 = sys.argv[1] == "1"
text_only = sys.argv[2] == "1"
ov = {}
if not kv_fp4:
    ov.setdefault("text_config", {})["kv_fp4_quant"] = False
if text_only:
    ov["language_model_only"] = True
print(json.dumps(ov) if ov else "")
PY
)"

CONTAINER_NAME="${CONTAINER_NAME:-b70-sglang-qwen4-${MODEL}-${SPEC}-tp${TP}-p${PORT}}"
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
    --reasoning-parser qwen3
    --tool-call-parser qwen3_coder
    --mamba-ssm-dtype bfloat16
)

if [[ "${KV_CACHE_DTYPE}" != "auto" ]]; then
    SGLANG_ARGS+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
fi

if [[ "${PLE_OFFLOAD}" == "pinned" ]]; then
    SGLANG_ARGS+=(--ple-offload-embedding --ple-offload-backend pinned)
elif [[ "${PLE_OFFLOAD}" == "gpu" ]]; then
    SGLANG_ARGS+=(--no-ple-offload-embedding)
fi

if [[ -n "${MODEL_OVERRIDE_JSON}" ]]; then
    SGLANG_ARGS+=(--json-model-override-args "${MODEL_OVERRIDE_JSON}")
fi
if [[ "${TEXT_ONLY}" == "1" ]]; then
    SGLANG_ARGS+=(--disable-multimodal)
fi

if [[ "${HICACHE}" == "1" ]]; then
    hc_sz="${HICACHE_SIZE:-}"
    if [[ -z "${hc_sz}" ]]; then
        if [[ "${TP}" -ge 4 ]]; then hc_sz=12
        elif [[ "${TP}" -eq 2 ]]; then hc_sz=24
        else hc_sz=32
        fi
    fi
    SGLANG_ARGS+=(
        --enable-hierarchical-cache
        --hicache-size "${hc_sz}"
        --hicache-write-policy "${HICACHE_WRITE_POLICY:-write_through}"
        --hicache-io-backend "${HICACHE_IO_BACKEND:-kernel}"
        --hicache-mem-layout "${HICACHE_MEM_LAYOUT:-page_first}"
        --hicache-storage-backend "${HICACHE_STORAGE_BACKEND:-fast_file}"
    )
fi

if [[ -n "${EXTRA_SGLANG_ARGS}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${EXTRA_SGLANG_ARGS})
    SGLANG_ARGS+=("${EXTRA_ARR[@]}")
fi

if [[ "${DISABLE_GRAPH}" == "1" ]]; then
    SGLANG_ARGS+=(--disable-cuda-graph)
else
    if [[ -z "${GRAPH_BS}" ]]; then
        GRAPH_BS="$(b70_default_graph_bs "${TP}" "${MAX_REQS}")"
    fi
    # shellcheck disable=SC2206
    GRAPH_BS_ARR=(${GRAPH_BS})
    SGLANG_ARGS+=(--cuda-graph-backend-decode full --cuda-graph-bs-decode "${GRAPH_BS_ARR[@]}")
fi

if [[ "${SPEC}" == "dflash2" ]]; then
    SGLANG_ARGS+=(
        --speculative-algorithm DFLASH
        --speculative-draft-model-path "${DRAFT_ARG}"
        --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE}"
        --speculative-draft-kv-cache-dtype bf16
    )
    if [[ "${DFLASH_BLOCK_VERIFY}" == "1" ]]; then
        SGLANG_ARGS+=(--speculative-use-block-verification)
    fi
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

if [[ -n "${B70_RESOLVED_CPUSET}" ]]; then
    DOCKER_CMD+=(--cpuset-cpus="${B70_RESOLVED_CPUSET}")
fi

if [[ "${DETACH}" == "1" ]]; then
    DOCKER_CMD+=(-d)
else
    DOCKER_CMD+=(--rm)
fi

DOCKER_CMD+=("${B70_DOCKER_VOLS[@]}" "${B70_DOCKER_ENVS[@]}" "${IMAGE}" "${SGLANG_ARGS[@]}")

echo "=== serve_qwen4_sglang_b70.sh ==="
echo "  Container : ${CONTAINER_NAME}"
echo "  Image     : ${IMAGE}"
echo "  Model     : ${MODEL_HOST_DIR} (${SERVED_NAME})"
echo "  Spec      : ${SPEC} (draft=${DRAFT_ARG}, block=${DFLASH_BLOCK_SIZE}, int4=${DFLASH_INT4})"
echo "  Topology  : TP=${TP}, ZE_MASK=${ZE_MASK}, CPUSET=${B70_RESOLVED_CPUSET:-unpinned}, PORT=${HOST}:${PORT}"
echo "  Knobs     : MEM_FRAC=${MEM_FRAC}, MAX_LEN=${MAX_LEN}, CHUNK=${CHUNK_SIZE}, PLE=${PLE_OFFLOAD}, TEXT_ONLY=${TEXT_ONLY}, HICACHE=${HICACHE}, P2P_TP4=${P2P_MAX_ROWS_TP4:+rows:${P2P_MAX_ROWS_TP4}}${P2P_MAX_ROWS_TP4:-bytes:${P2P_MAX_BYTES_TP4:-524288}}, SYCL_W4A16_MOE=${SYCL_W4A16_MOE}, KV_FP4=${KV_FP4_QUANT}, GRAPH=$((1 - DISABLE_GRAPH)), INT4_PLE=${B70_QWEN4_INT4_PLE}"

if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'CMD:'; printf ' %q' "${DOCKER_CMD[@]}"; echo
    exit 0
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
    echo "Stopping prior container ${CONTAINER_NAME} gracefully..."
    docker stop -t 15 "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker rm "${CONTAINER_NAME}" >/dev/null 2>&1 || true
fi

"${DOCKER_CMD[@]}"
if [[ "${DETACH}" == "1" ]]; then
    echo "Started ${CONTAINER_NAME}. Tail logs with: docker logs -f ${CONTAINER_NAME}"
fi
