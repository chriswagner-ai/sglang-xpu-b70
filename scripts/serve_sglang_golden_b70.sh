#!/usr/bin/env bash
# serve_sglang_golden_b70.sh — Turnkey SGLang-XPU + DFlash2 Golden Stack v6 Launcher for Intel Arc Pro B70
#
# Purpose:
#   Launch the verified Golden Stack v6 configuration for dense/hybrid models + DFlash2
#   on 1x, 2x, or 4x Intel Arc Pro B70 (BMG-G31, 32 GiB GDDR6 per card) in five topologies:
#     - MODE=tp1      : Single headless card throughput (ZE_MASK=2, MAX_REQS=4, MAX_MAMBA=16)
#     - MODE=tp1_long : Single headless card long-context (ZE_MASK=2, MAX_REQS=2, MAX_MAMBA=8)
#     - MODE=tp2      : 2-card BAR2 P2P pair (ZE_MASK=2,3, MAX_REQS=16, MAX_MAMBA=64)
#     - MODE=tp4      : 4-card Hypercube P2P chassis (ZE_MASK=0,1,2,3, MAX_REQS=32, MAX_MAMBA=128)
#     - MODE=dp2      : 2x TP=2 simultaneous BAR2 P2P replicas ({0,1} on :30000 + {2,3} on :30001)
#   Sources scripts/lib_b70_sglang_env.sh as the single source of truth for JIT caches,
#   Desktop-Card-0 cgroup VRAM guardrails, and XPU runtime flags. Binds strictly to 127.0.0.1 by default.
#
# Version history:
#   1.5.1 (2026-12-01): Hardware & model portability hardening (auto physical P-core pinning,
#                       parametrized QUANT, SPEC_ALGO, LINEAR_ATTN, and EXTRA_SGLANG_ARGS).
#   1.6.0 (2026-12-06): Sanitized public launcher targeting baked `sglang-xpu-b70:golden-v6` image
#                       and P2P v0.3.7 512 KiB byte-gate defaults.
#   1.6.1 (2026-12-06): Add `--ulimit memlock=-1:-1` and video/render group grants to `docker run`
#                       for BAR2 P2P and `HICACHE=1` L2 pinned DDR5 parity with Qwen4 launcher.

set -euo pipefail

MODE="${MODE:-tp2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
IMAGE="${IMAGE:-sglang-xpu-b70:golden-v6}"
MODEL="${MODEL:-SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16}"
QUANT="${QUANT:-gptq}"
SPEC_ALGO="${SPEC_ALGO:-DFLASH}"
DRAFT="${DRAFT:-incoai/Qwen3.8-27B-DFlash2}"
DRAFT_QUANT="${DRAFT_QUANT:-unquant}"
DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
LINEAR_ATTN="${LINEAR_ATTN:-intel_xpu}"
EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:-}"
CPUSET="${CPUSET:-auto}"
CCL_AFF="${CCL_AFF:-auto}"
PAGE_SIZE="${PAGE_SIZE:-64}"
DECODE_ATTN="${DECODE_ATTN:-intel_xpu}"
OVERLAP="${OVERLAP:-1}"
CKPT_LEVEL="${CKPT_LEVEL:-3}"
MAMBA_STRATEGY="${MAMBA_STRATEGY:-extra_buffer_lazy}"
TEXT_ONLY="${TEXT_ONLY:-1}"
KV_RING="${KV_RING:-1}"
KV_DTYPE="${KV_DTYPE:-auto}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-auto}"
DRAFT_FP8="${DRAFT_FP8:-0}"
PRUNE_GRAPH_BS="${PRUNE_GRAPH_BS:-1}"
HICACHE="${HICACHE:-0}"
STOP_TIMEOUT="${STOP_TIMEOUT:-15}"
AUX_GRAPH="${AUX_GRAPH:-0}"
export B70_EAGER_AUX_GRAPH="${B70_EAGER_AUX_GRAPH:-0}"
export B70_SCHEDULER_SHM_SYNC="${B70_SCHEDULER_SHM_SYNC:-1}"
export B70_GDN_VERIFY_NOSPILL="${B70_GDN_VERIFY_NOSPILL:-1}"
export B70_OPT13_BACKEND="${B70_OPT13_BACKEND:-1}"
export B70_OPT13_GDN_CHUNK_PREFILL="${B70_OPT13_GDN_CHUNK_PREFILL:-1}"
export B70_OPT13_GPU_ONLY_SEQLENS="${B70_OPT13_GPU_ONLY_SEQLENS:-1}"
export B70_OPT13_SPEC_TRITON_META="${B70_OPT13_SPEC_TRITON_META:-1}"
export B70_OPT13_DRAFT_GQA="${B70_OPT13_DRAFT_GQA:-1}"
P2P_AR="${P2P_AR:-1}"
P2P_FUSED_NORM="${P2P_FUSED_NORM:-1}"
DRAFT_FP8_WIRE="${DRAFT_FP8_WIRE:-auto}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen3_coder}"
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
DRY_RUN="${DRY_RUN:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib_b70_sglang_env.sh
source "${SCRIPT_DIR}/lib_b70_sglang_env.sh"

graceful_stop_container() {
    local cname="$1"
    if docker inspect "${cname}" >/dev/null 2>&1; then
        local st
        st="$(docker inspect --format '{{.State.Status}}' "${cname}" 2>/dev/null || echo "unknown")"
        if [[ "${st}" == "running" ]]; then
            echo "[Stop] Draining ${cname} gracefully (timeout=${STOP_TIMEOUT}s)..."
            docker stop -t "${STOP_TIMEOUT}" "${cname}" >/dev/null 2>&1 || true
        fi
        docker rm -f "${cname}" >/dev/null 2>&1 || true
    fi
}

run_one() {
    local cname="$1"
    local req_cpuset="$2"
    local ze_mask="$3"
    local req_ccl_aff="$4"
    local tp="$5"
    local port="$6"
    local mem_frac="$7"
    local max_reqs="$8"
    local max_mamba="$9"
    local default_ctx="${10:-65536}"
    local replica_idx="${11:-0}"

    local ctx_len="${CONTEXT_LEN:-${default_ctx}}"
    local chunk_sz
    chunk_sz="${CHUNK_SIZE:-$(b70_default_chunk_size "${tp}")}"

    b70_resolve_cpu_pinning "${MODE}" "${tp}" "${replica_idx}" "${req_cpuset}" "${req_ccl_aff}"
    local cpuset="${B70_RESOLVED_CPUSET}"
    local ccl_aff="${B70_RESOLVED_CCL_AFF}"
    local cpu_note="${B70_RESOLVED_CPU_NOTE}"

    if [[ "${DRY_RUN}" != "1" ]]; then
        graceful_stop_container "${cname}"
    fi
    if [[ -z "${mem_frac}" || "${mem_frac}" == "auto" ]]; then
        mem_frac="$(b70_resolve_safe_mem_frac "${tp}" "${ze_mask}")"
    fi

    local eff_kv_ring="${KV_RING}"
    if [[ "${SPEC_ALGO}" != "DFLASH" ]]; then
        eff_kv_ring="0"
    fi
    export B70_DFLASH_KV_RING="${eff_kv_ring}"
    if [[ "${HICACHE}" == "1" ]]; then
        export B70_HICACHE_L3_HOST_DIR="${B70_HICACHE_L3_HOST_DIR:-${HOME}/.cache/sglang-hicache-l3}"
        export B70_MAMBA_HOST_ONLY_CKPT="${B70_MAMBA_HOST_ONLY_CKPT:-1}"
    fi

    b70_build_docker_vols "${IMAGE}" "${B70_PATCH_DIR}"
    b70_build_docker_envs "${tp}" "${ze_mask}" "${ccl_aff}"

    local model_cli=()
    if [[ -n "${QUANT}" && "${QUANT}" != "none" && "${QUANT}" != "auto" ]]; then
        model_cli+=(--quantization "${QUANT}")
    fi
    if [[ -n "${LINEAR_ATTN}" && "${LINEAR_ATTN}" != "none" ]]; then
        model_cli+=(
            --linear-attn-backend "${LINEAR_ATTN}"
            --mamba-radix-cache-strategy "${MAMBA_STRATEGY}" --mamba-ssm-dtype bfloat16
            --hybrid-cache-checkpoints-level "${CKPT_LEVEL}"
            --max-mamba-cache-size "${max_mamba}"
        )
    fi
    if [[ "${SPEC_ALGO}" == "DFLASH" ]]; then
        model_cli+=(
            --speculative-algorithm DFLASH
            --speculative-draft-model-path "${DRAFT}"
            --speculative-draft-model-quantization "${DRAFT_QUANT}"
            --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE}"
        )
    elif [[ -n "${SPEC_ALGO}" && "${SPEC_ALGO}" != "none" && "${SPEC_ALGO}" != "off" ]]; then
        model_cli+=(--speculative-algorithm "${SPEC_ALGO}")
        if [[ -n "${DRAFT}" && "${DRAFT}" != "none" && "${SPEC_ALGO}" != "NEXTN" && "${SPEC_ALGO}" != "NGRAM" ]]; then
            model_cli+=(--speculative-draft-model-path "${DRAFT}")
        fi
    fi

    local extra_cli=()
    if [[ "${OVERLAP}" != "1" ]]; then
        extra_cli+=(--disable-overlap-schedule)
    fi
    if [[ "${TEXT_ONLY}" == "1" ]]; then
        extra_cli+=(
            --json-model-override-args '{"language_model_only": true}'
            --disable-multimodal
        )
    fi
    if [[ "${SPEC_ALGO}" == "DFLASH" && "${eff_kv_ring}" != "1" ]]; then
        extra_cli+=(--speculative-draft-window-size 2048)
    fi
    if [[ "${KV_DTYPE}" != "auto" ]]; then
        extra_cli+=(--kv-cache-dtype "${KV_DTYPE}")
    fi
    if [[ "${DRAFT_FP8}" == "1" ]]; then
        extra_cli+=(
            --speculative-draft-attention-backend triton
            --speculative-draft-kv-cache-dtype fp8_e4m3
        )
    elif [[ "${DRAFT_KV_DTYPE}" != "auto" ]]; then
        extra_cli+=(--speculative-draft-kv-cache-dtype "${DRAFT_KV_DTYPE}")
    fi
    if [[ "${PRUNE_GRAPH_BS}" == "1" ]]; then
        local gbs_str
        gbs_str="${GRAPH_BS:-$(b70_default_graph_bs "${tp}" "${max_reqs}")}"
        # shellcheck disable=SC2206
        local gbs_arr=(${gbs_str})
        extra_cli+=(--cuda-graph-bs-decode "${gbs_arr[@]}")
    else
        extra_cli+=(--cuda-graph-max-bs-decode "${max_reqs}")
    fi
    if [[ "${HICACHE}" == "1" ]]; then
        local hc_sz="${HICACHE_SIZE:-}"
        if [[ -z "${hc_sz}" ]]; then
            if [[ "${tp}" -ge 4 ]]; then hc_sz=12
            elif [[ "${tp}" -eq 2 ]]; then hc_sz=24
            else hc_sz=32
            fi
        fi
        extra_cli+=(
            --enable-hierarchical-cache
            --hicache-size "${hc_sz}"
            --hicache-write-policy "${HICACHE_WRITE_POLICY:-write_through}"
            --hicache-io-backend "${HICACHE_IO_BACKEND:-kernel}"
            --hicache-mem-layout "${HICACHE_MEM_LAYOUT:-page_first}"
            --hicache-storage-backend "${HICACHE_STORAGE_BACKEND:-fast_file}"
        )
    fi
    if [[ -n "${TOOL_CALL_PARSER}" && "${TOOL_CALL_PARSER}" != "none" ]]; then
        extra_cli+=(--tool-call-parser "${TOOL_CALL_PARSER}")
    fi
    if [[ -n "${REASONING_PARSER}" && "${REASONING_PARSER}" != "none" ]]; then
        extra_cli+=(--reasoning-parser "${REASONING_PARSER}")
    fi
    if [[ -n "${EXTRA_SGLANG_ARGS}" ]]; then
        # shellcheck disable=SC2206
        local user_extra=(${EXTRA_SGLANG_ARGS})
        extra_cli+=("${user_extra[@]}")
    fi

    local docker_cpu_args=()
    if [[ -n "${cpuset}" ]]; then
        docker_cpu_args+=(--cpuset-cpus="${cpuset}")
    fi

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[DRY_RUN] cname=${cname} tp=${tp} cpuset=${cpuset:-none}(${cpu_note}) ccl_aff=${ccl_aff:-none} ze=${ze_mask} port=${HOST}:${port} mem_frac=${mem_frac} chunk=${chunk_sz} ctx=${ctx_len} quant=${QUANT} spec=${SPEC_ALGO} ring=${eff_kv_ring} kv=${KV_DTYPE}/${DRAFT_KV_DTYPE} opt13=${B70_OPT13_GDN_CHUNK_PREFILL}/${B70_OPT13_GPU_ONLY_SEQLENS}/${B70_OPT13_DRAFT_GQA}"
        echo "[DRY_RUN] triton_cache=${B70_RESOLVED_TRITON_CACHE_DIR:-<disabled>}"
        echo "[DRY_RUN] model_cli=${model_cli[*]}"
        echo "[DRY_RUN] extra_cli=${extra_cli[*]}"
        echo "[DRY_RUN] vols=${#B70_DOCKER_VOLS[@]} tokens | envs=${#B70_DOCKER_ENVS[@]} tokens"
        return 0
    fi

    local render_gid
    render_gid="$(stat -c '%g' /dev/dri/renderD128 2>/dev/null || echo "render")"

    docker run -d --name "${cname}" \
        --device=/dev/dri --group-add video --group-add "${render_gid}" \
        --cap-add=SYS_PTRACE --ipc=host --shm-size=32g --ulimit memlock=-1:-1 --network=host \
        "${docker_cpu_args[@]}" \
        "${B70_DOCKER_VOLS[@]}" \
        "${B70_DOCKER_ENVS[@]}" \
        "${IMAGE}" \
        python3 -m sglang.launch_server \
            --model-path "${MODEL}" \
            --device xpu --dtype bfloat16 \
            --tp-size "${tp}" --disable-custom-all-reduce \
            --attention-backend intel_xpu --decode-attention-backend "${DECODE_ATTN}" --page-size "${PAGE_SIZE}" \
            --chunked-prefill-size "${chunk_sz}" \
            --max-running-requests "${max_reqs}" \
            --context-length "${ctx_len}" --mem-fraction-static "${mem_frac}" \
            --cuda-graph-backend-decode full \
            "${model_cli[@]}" \
            "${extra_cli[@]}" \
            --host "${HOST}" --port "${port}"

    echo "Launched ${cname} (TP=${tp}, CPUSET=${cpuset:-none}[${cpu_note}], ZE=${ze_mask}, MEM_FRAC=${mem_frac}, CTX=${ctx_len}, QUANT=${QUANT}, SPEC=${SPEC_ALGO}, RING=${eff_kv_ring}, KV=${KV_DTYPE}/${DRAFT_KV_DTYPE}, OPT13=${B70_OPT13_GDN_CHUNK_PREFILL}/${B70_OPT13_GPU_ONLY_SEQLENS}/${B70_OPT13_DRAFT_GQA}, TRITON_CACHE=${B70_RESOLVED_TRITON_CACHE_DIR:-off}) on http://${HOST}:${port}"
}

case "${MODE}" in
    tp1)
        _ze="${ZE_MASK:-2}"
        run_one "b70-sglang-golden-tp1" "${CPUSET}" "${_ze}" "${CCL_AFF}" 1 "${PORT}" "${MEM_FRAC:-auto}" "${MAX_REQS:-4}" "${MAX_MAMBA:-16}" "65536" 0
        ;;
    tp1_long)
        _ze="${ZE_MASK:-2}"
        run_one "b70-sglang-golden-tp1" "${CPUSET}" "${_ze}" "${CCL_AFF}" 1 "${PORT}" "${MEM_FRAC:-auto}" "${MAX_REQS:-2}" "${MAX_MAMBA:-8}" "131072" 0
        ;;
    tp2)
        _ze="${ZE_MASK:-2,3}"
        run_one "b70-sglang-golden-tp2" "${CPUSET}" "${_ze}" "${CCL_AFF}" 2 "${PORT}" "${MEM_FRAC:-auto}" "${MAX_REQS:-16}" "${MAX_MAMBA:-64}" "131072" 0
        ;;
    tp4)
        _ze="${ZE_MASK:-0,1,2,3}"
        run_one "b70-sglang-golden-tp4" "${CPUSET}" "${_ze}" "${CCL_AFF}" 4 "${PORT}" "${MEM_FRAC:-auto}" "${MAX_REQS:-32}" "${MAX_MAMBA:-128}" "262144" 0
        ;;
    dp2)
        if [[ "${DRY_RUN}" != "1" ]]; then
            graceful_stop_container "b70-sglang-golden-dp0"
            graceful_stop_container "b70-sglang-golden-dp1"
        fi
        run_one "b70-sglang-golden-dp0" "${CPUSET_DP0:-${CPUSET}}" "0,1" "${CCL_AFF_DP0:-${CCL_AFF}}" 2 "${PORT}" "${MEM_FRAC_DP0:-auto}" 16 64 "131072" 0
        run_one "b70-sglang-golden-dp1" "${CPUSET_DP1:-${CPUSET}}" "2,3" "${CCL_AFF_DP1:-${CCL_AFF}}" 2 "$((PORT + 1))" "${MEM_FRAC_DP1:-auto}" 16 64 "131072" 1
        ;;
    *)
        echo "Unknown MODE=${MODE}. Supported: tp1 | tp1_long | tp2 | tp4 | dp2" >&2
        exit 1
        ;;
esac
