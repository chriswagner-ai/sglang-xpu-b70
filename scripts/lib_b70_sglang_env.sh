#!/usr/bin/env bash
# lib_b70_sglang_env.sh — Single source of truth for Intel Arc Pro B70 SGLang-XPU runtime wiring.
#
# Purpose:
#   Centralizes Intel Arc Pro B70 (BMG-G31 / Xe2) Level Zero / oneCCL / loopback guardrails,
#   topology memory/chunk/graph-bucket defaults, Desktop-Card-0 cgroup VRAM admission,
#   portable physical-core CPU pinning, and self-invalidating persistent Triton + PyTorch Inductor
#   cache keying (`<image_sha12>_neo-<neo_ver>_igc-<igc_ver>`) for both `main-v9-esimd`
#   (`scripts/serve_sglang_main_v9_esimd.sh`, `docker/Dockerfile.main-k090-neo2644`) and
#   Golden Stack v6 + Qwen4 (`docker/Dockerfile.golden-v6`, `docker/Dockerfile.qwen4-v6`).
#
# Version History:
#   1.0.0 (2026-11-30): Initial shared B70 SGLang runtime library with auto-keyed Triton cache.
#   1.2.0 (2026-11-30): Persist both sglang and triton JIT caches.
#   1.4.0 (2026-12-01): Scoped SGLANG/TRITON/TORCHINDUCTOR cache env vars + Desktop-Card-0 guard + pruned graph buckets.
#   1.5.0 (2026-12-01): Golden Stack v6 defaults (Patches #17-#19) + 0.85 GiB Desktop-Card-0 VRAM reserve.
#   1.5.1 (2026-12-01): Portable physical-core CPU pinning (uniform 6..24+ core & Intel Hybrid P+E CPUs).
#   1.5.2 (2026-12-06): Replace hardcoded B70_P2P_MAX_ROWS_TP4=48 with model-agnostic byte gate
#                       B70_P2P_MAX_BYTES_TP4=524288 (512 KiB).
#   1.6.0 (2026-12-06): Public clean release: baked-image defaults (no redundant full-file Python mounts
#                       or prebuilt .so mounts), dpkg-query/pacman NEO+IGC detection, dynamic Card-0
#                       PCI BDF lookup (`B70_DESKTOP_CARD_BDF=auto`), and optional `B70_QWEN4_INT4_PLE=1`
#                       loader mount (`patches/qwen4/qwen4_exp_int4_ple.py`).

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    echo "ERROR: lib_b70_sglang_env.sh must be sourced, not executed directly." >&2
    exit 1
fi

B70_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B70_REPO_ROOT="$(cd "${B70_LIB_DIR}/.." && pwd)"
B70_PATCH_DIR="${B70_PATCH_DIR:-${B70_REPO_ROOT}/patches}"

# Compute a self-invalidating Triton+Inductor cache directory keyed by Docker image ID + host NEO + IGC versions.
# Set B70_TRITON_CACHE=0 to disable mounting JIT caches (e.g., sterile cold-compile benchmark).
b70_resolve_triton_cache_dir() {
    local image="${1:-sglang-xpu-b70:golden-v6}"
    if [[ "${B70_TRITON_CACHE:-1}" == "0" ]]; then
        echo ""
        return 0
    fi
    if [[ -n "${B70_HOST_TRITON_CACHE_DIR:-}" ]]; then
        echo "${B70_HOST_TRITON_CACHE_DIR}"
        return 0
    fi
    local img_id neo_ver igc_ver key
    img_id="$(docker image inspect --format '{{.Id}}' "${image}" 2>/dev/null | sed 's/^sha256://' | cut -c1-12 || true)"
    [[ -n "${img_id}" ]] || img_id="$(printf '%s' "${image}" | sed 's/[^A-Za-z0-9._-]/_/g')"

    neo_ver=""
    igc_ver=""
    if command -v dpkg-query >/dev/null 2>&1; then
        neo_ver="$(dpkg-query -W -f='${Version}' intel-opencl-icd 2>/dev/null || true)"
        igc_ver="$(dpkg-query -W -f='${Version}' intel-igc-core-2 2>/dev/null || true)"
    fi
    if [[ -z "${neo_ver}" ]] && command -v pacman >/dev/null 2>&1; then
        neo_ver="$(pacman -Q intel-compute-runtime 2>/dev/null | awk '{print $2}' || true)"
    fi
    if [[ -z "${igc_ver}" ]] && command -v pacman >/dev/null 2>&1; then
        igc_ver="$(pacman -Q intel-graphics-compiler 2>/dev/null | awk '{print $2}' || true)"
    fi

    neo_ver="$(printf '%s' "${neo_ver:-unknown}" | sed 's/[^A-Za-z0-9._-]/_/g')"
    igc_ver="$(printf '%s' "${igc_ver:-unknown}" | sed 's/[^A-Za-z0-9._-]/_/g')"
    key="${img_id}_neo-${neo_ver}_igc-${igc_ver}"
    echo "${HOME}/.cache/triton-sglang/${key}"
}

# Populate B70_DOCKER_VOLS with standard host mounts, JIT caches, and optional Qwen4 INT4-PLE overlay.
b70_build_docker_vols() {
    local image="${1:-sglang-xpu-b70:golden-v6}"
    local patch_dir="${2:-${B70_PATCH_DIR}}"
    local triton_dir
    triton_dir="$(b70_resolve_triton_cache_dir "${image}")"

    B70_DOCKER_VOLS=(
        -v /dev/dri/by-path:/dev/dri/by-path:ro
        -v "${HOME}/.cache/huggingface:/root/.cache/huggingface"
    )
    if [[ -n "${triton_dir}" ]]; then
        if [[ "${DRY_RUN:-0}" != "1" ]]; then
            mkdir -p "${triton_dir}/sglang/triton" "${triton_dir}/sglang/inductor" "${triton_dir}/triton"
        fi
        B70_DOCKER_VOLS+=(
            -v "${triton_dir}/sglang:/root/.cache/sglang"
            -v "${triton_dir}/triton:/root/.triton"
        )
    fi
    B70_RESOLVED_TRITON_CACHE_DIR="${triton_dir}"

    if [[ -n "${B70_HICACHE_L3_HOST_DIR:-}" ]]; then
        if [[ "${DRY_RUN:-0}" != "1" ]]; then
            mkdir -p "${B70_HICACHE_L3_HOST_DIR}"
        fi
        B70_DOCKER_VOLS+=(
            -v "${B70_HICACHE_L3_HOST_DIR}:/root/.cache/sglang-hicache-l3"
        )
    fi

    if [[ -n "${B70_FP8_KV_SCALES_HOST_JSON:-}" && -f "${B70_FP8_KV_SCALES_HOST_JSON}" ]]; then
        B70_DOCKER_VOLS+=(
            -v "${B70_FP8_KV_SCALES_HOST_JSON}:/tmp/b70_fp8_kv_scales.json:ro"
        )
    fi

    if [[ "${B70_QWEN4_INT4_PLE:-0}" == "1" && -f "${patch_dir}/qwen4/qwen4_exp_int4_ple.py" ]]; then
        B70_DOCKER_VOLS+=(
            -v "${patch_dir}/qwen4/qwen4_exp_int4_ple.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py:ro"
        )
    fi
}

# Populate B70_DOCKER_ENVS with verified Xe2 / Level Zero / oneCCL / Golden Stack v6 env flags.
# Args: <tp> <ze_mask> <ccl_affinity>
b70_build_docker_envs() {
    local tp="$1"
    local ze_mask="$2"
    local ccl_aff="$3"

    local p2p_ar="${P2P_AR:-1}"
    local p2p_norm="${P2P_FUSED_NORM:-1}"
    local draft_fp8_wire="${DRAFT_FP8_WIRE:-auto}"
    local p2p_max_bytes_tp4="${P2P_MAX_BYTES_TP4:-524288}"
    local p2p_max_rows_tp4="${P2P_MAX_ROWS_TP4:-}"
    local dflash_int4="${DFLASH_INT4:-1}"
    local lmhead_int4="${LMHEAD_INT4:-1}"
    local defer_gather="${DEFER_GATHER:-1}"
    local aux_graph="${AUX_GRAPH:-0}"
    local overlap="${OVERLAP:-1}"

    B70_DOCKER_ENVS=(
        -e ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
        -e ZE_AFFINITY_MASK="${ze_mask}"
        -e SGL_KERNEL_ARCH=_xe20
        -e SYCL_UR_USE_LEVEL_ZERO_V2=1
        -e SYCL_CACHE_PERSISTENT=0
        -e UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1
        -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
        -e SGLANG_ENABLE_EMBED_REPLICATION=1
        -e SGLANG_OPT_DFLASH_TP_AUX_FC=1
        -e SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER="${defer_gather}"
        -e SGLANG_OPT_DFLASH_AUX_GRAPH="${aux_graph}"
        -e SGLANG_OPT_DFLASH_COMMIT_METADATA=1
        -e SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY="${B70_SMALL_COPY:-1}"
        -e SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED="${B70_SMALL_COPY_VEC:-1}"
        -e B70_SGLANG_BIDIR_SWA_FIX="${B70_SGLANG_BIDIR_SWA_FIX:-1}"
        -e B70_SGLANG_DFLASH_INT4="${dflash_int4}"
        -e B70_SGLANG_DRAFT_LMHEAD_INT4="${lmhead_int4}"
        -e B70_SGLANG_FUSED_CANDIDATE_AG=1
        -e B70_SGLANG_GROUPED_CONV_TRITON=1
        -e B70_OPT13_GDN_CHUNK_PREFILL="${B70_OPT13_GDN_CHUNK_PREFILL:-1}"
        -e B70_OPT13_GDN_CHUNK_MIN_TOKENS="${B70_OPT13_GDN_CHUNK_MIN_TOKENS:-64}"
        -e B70_OPT13_GPU_ONLY_SEQLENS="${B70_OPT13_GPU_ONLY_SEQLENS:-1}"
        -e B70_OPT13_SPEC_TRITON_META="${B70_OPT13_SPEC_TRITON_META:-1}"
        -e B70_OPT13_DRAFT_GQA="${B70_OPT13_DRAFT_GQA:-1}"
        -e B70_P2P_ALLREDUCE="${p2p_ar}"
        -e B70_P2P_FUSED_AR_NORM="${p2p_norm}"
        -e B70_P2P_DRAFT_FP8_WIRE="${draft_fp8_wire}"
        -e B70_P2P_MAX_BYTES_TP4="${p2p_max_bytes_tp4}"
        -e OMP_NUM_THREADS=2
        -e MKL_NUM_THREADS=2
        -e OPENBLAS_NUM_THREADS=2
        -e TORCH_NUM_THREADS=2
        # Pin libfabric/gloo to loopback so unrelated Docker bridges never stall distributed init.
        -e FI_TCP_IFACE=lo
        -e FI_PROVIDER=tcp
        -e GLOO_SOCKET_IFNAME=lo
    )

    if [[ -n "${B70_RESOLVED_TRITON_CACHE_DIR:-}" ]]; then
        B70_DOCKER_ENVS+=(
            -e SGLANG_CACHE_DIR=/root/.cache/sglang
            -e TRITON_CACHE_DIR=/root/.cache/sglang/triton
            -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/sglang/inductor
        )
    fi

    if [[ -n "${p2p_max_rows_tp4}" ]]; then
        B70_DOCKER_ENVS+=(-e B70_P2P_MAX_ROWS_TP4="${p2p_max_rows_tp4}")
    fi
    if [[ "${overlap}" == "1" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_ENABLE_WAR_BARRIER=1)
    fi
    if [[ "${B70_DFLASH_KV_RING:-0}" == "1" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1)
    fi
    if [[ "${B70_EAGER_AUX_GRAPH:-0}" == "1" ]]; then
        B70_DOCKER_ENVS+=(-e B70_EAGER_AUX_GRAPH=1)
    fi
    if [[ "${B70_SCHEDULER_SHM_SYNC:-0}" == "1" && "${tp}" -gt 1 ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_OPT_SCHEDULER_SHM_SYNC=1)
    fi
    if [[ "${B70_REUSE_STAGED_INPUTS:-0}" == "1" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS=1)
    fi
    if [[ "${B70_MAMBA_HOST_ONLY_CKPT:-0}" == "1" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1)
    fi
    if [[ -n "${B70_HICACHE_L3_HOST_DIR:-}" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/root/.cache/sglang-hicache-l3)
    fi
    if [[ -n "${B70_FP8_KV_SCALES_HOST_JSON:-}" && -f "${B70_FP8_KV_SCALES_HOST_JSON}" ]]; then
        B70_DOCKER_ENVS+=(-e B70_FP8_KV_SCALES_JSON=/tmp/b70_fp8_kv_scales.json)
    fi
    if [[ -n "${SGLANG_ADMIN_API_KEY:-}" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_ADMIN_API_KEY="${SGLANG_ADMIN_API_KEY}")
    fi
    if [[ -n "${SGLANG_XPU_SPEC_DECODE_MAX_QLEN:-}" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_XPU_SPEC_DECODE_MAX_QLEN="${SGLANG_XPU_SPEC_DECODE_MAX_QLEN}")
    fi
    if [[ -n "${SGLANG_XPU_SPEC_DECODE_MAX_SPLITS:-}" ]]; then
        B70_DOCKER_ENVS+=(-e SGLANG_XPU_SPEC_DECODE_MAX_SPLITS="${SGLANG_XPU_SPEC_DECODE_MAX_SPLITS}")
    fi
    if [[ -n "${B70_ONECCL_STATIC_STAGE:-}" ]]; then
        B70_DOCKER_ENVS+=(-e B70_ONECCL_STATIC_STAGE="${B70_ONECCL_STATIC_STAGE}")
    fi

    # Never pass CCL_* env vars on TP=1 (avoids single-card oneCCL overhead/hangs).
    if [[ "${tp}" -gt 1 ]]; then
        B70_DOCKER_ENVS+=(
            -e CCL_ZE_IPC_EXCHANGE=drmfd
            -e CCL_ENABLE_SYCL_KERNELS=1
            -e CCL_ATL_TRANSPORT=ofi
            -e CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
            -e CCL_WORKER_COUNT=1
        )
        if [[ -n "${ccl_aff}" ]]; then
            B70_DOCKER_ENVS+=(-e CCL_WORKER_AFFINITY="${ccl_aff}")
        fi
    fi
}

# Return safe validated chunked-prefill-size per TP topology.
b70_default_chunk_size() {
    local tp="$1"
    if [[ "${tp}" -eq 1 ]]; then
        echo "4096"
    else
        echo "8192"
    fi
}

# Return safe validated mem-fraction-static per TP topology (headless baseline).
b70_default_mem_frac() {
    local tp="$1"
    case "${tp}" in
        1) echo "0.87" ;;
        2) echo "0.73" ;;
        4) echo "0.72" ;;
        *) echo "0.72" ;;
    esac
}

# Desktop-aware memory fraction: when GPU 0 participates and holds >512 MiB of active desktop VRAM,
# deducts that usage + 0.85 GiB reserve so Card 0 never hits 100% dmem.capacity.
# Set B70_BENCH_STERILE=1 to bypass adjustment and use exact baseline fractions.
b70_resolve_safe_mem_frac() {
    local tp="$1"
    local ze_mask="${2:-}"
    local base
    base="$(b70_default_mem_frac "${tp}")"
    if [[ "${B70_BENCH_STERILE:-0}" == "1" ]]; then
        echo "${base}"
        return 0
    fi
    local card0_bdf="${B70_DESKTOP_CARD_BDF:-auto}"
    if [[ "${card0_bdf}" == "auto" && -L /sys/class/drm/card0/device ]]; then
        card0_bdf="$(basename "$(readlink -f /sys/class/drm/card0/device)")"
    fi
    if [[ ",${ze_mask}," == *",0,"* && "${card0_bdf}" != "auto" && -n "${card0_bdf}" && -r /sys/fs/cgroup/dmem.current ]]; then
        python3 - "${base}" "${card0_bdf}" <<'PY'
import pathlib, sys
base = float(sys.argv[1])
target_key = f"drm/{sys.argv[2]}/vram0"
used_b = 0
for line in pathlib.Path("/sys/fs/cgroup/dmem.current").read_text().splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0] == target_key:
        used_b = int(parts[1])
        break
used_gib = used_b / (1024 ** 3)
if used_gib > 0.5:
    adj = round(max(0.58, base - (used_gib + 0.85) / 31.89), 2)
    print(f"{adj:.2f}")
else:
    print(f"{base:.2f}")
PY
        return 0
    fi
    echo "${base}"
}

# Pruned XPUGraph decode batch-size buckets covering standard concurrency points.
b70_default_graph_bs() {
    local tp="$1"
    local max_reqs="${2:-}"
    case "${tp}" in
        1)
            if [[ "${max_reqs}" == "2" ]]; then
                echo "1 2"
            else
                echo "1 2 3 4"
            fi
            ;;
        2) echo "1 2 3 4 6 8 12 16" ;;
        4) echo "1 2 3 4 6 8 12 16 24 32" ;;
        *) echo "1 2 4 8 16" ;;
    esac
}

# Portable physical-core CPU pinning & CCL_WORKER_AFFINITY resolver.
# Populates B70_RESOLVED_CPUSET and B70_RESOLVED_CCL_AFF (empty = unpinned).
# Honors CPUSET=none|off, explicit CPUSET/CCL_AFF overrides, and CPUSET=auto (default):
# selects physical P-cores (zero SMT, zero Intel E-cores) so Docker never fails with
# out-of-range CPU indices on 6/8/12/16/24+-core or Intel Hybrid hosts.
# Args: <mode> <tp> [replica_idx] [req_cpuset] [req_ccl_aff]
b70_resolve_cpu_pinning() {
    local mode="$1"
    local tp="$2"
    local replica_idx="${3:-0}"
    local req_cpuset="${4:-auto}"
    local req_ccl="${5:-auto}"

    local res
    res="$(python3 - "${mode}" "${tp}" "${replica_idx}" "${req_cpuset}" "${req_ccl}" <<'PY'
import glob, os, pathlib, sys

mode, tp_s, rep_s, req_cpuset, req_ccl = sys.argv[1:6]
tp = int(tp_s)
rep = int(rep_s)

def expand_cpulist(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))

def fmt_cpulist(cpus: list[int]) -> str:
    if not cpus:
        return ""
    cpus = sorted(set(cpus))
    ranges = []
    start = prev = cpus[0]
    for c in cpus[1:]:
        if c == prev + 1:
            prev = c
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = c
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)

# Explicit opt-out
if req_cpuset.lower() in ("none", "off", "0"):
    ccl = "" if req_ccl.lower() in ("", "auto", "none", "off") else req_ccl
    print(f"|{ccl}|unpinned")
    sys.exit(0)

# Explicit manual cpuset override
if req_cpuset and req_cpuset.lower() != "auto":
    if req_ccl and req_ccl.lower() not in ("auto", "none", "off"):
        ccl = req_ccl
    elif req_ccl.lower() in ("none", "off"):
        ccl = ""
    else:
        parsed = expand_cpulist(req_cpuset)
        ccl = ",".join(str(c) for c in parsed[-tp:]) if (tp > 1 and len(parsed) >= tp) else ""
    print(f"{req_cpuset}|{ccl}|manual")
    sys.exit(0)

# Auto-detect physical cores (zero SMT) and separate Intel Hybrid P-cores vs E-cores
sim = os.environ.get("B70_SIM_CPU_TOPO", "").strip()
pcores: list[int] = []
ecores: list[int] = []

if sim:
    if sim.startswith("uniform:"):
        n = int(sim.split(":", 1)[1])
        pcores = list(range(n))
    elif sim.startswith("hybrid:"):
        parts = sim.split(":")
        np = int(parts[1].rstrip("pP"))
        ne = int(parts[2].rstrip("eE"))
        pcores = [2 * i for i in range(np)]
        ecores = list(range(2 * np, 2 * np + ne))
else:
    seen_groups: set[tuple[int, ...]] = set()
    phys: list[tuple[int, int, int]] = []
    for sib_path in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")):
        cdir = pathlib.Path(sib_path).parent.parent
        cid = int(cdir.name[3:])
        online_p = cdir / "online"
        if online_p.exists() and online_p.read_text().strip() == "0":
            continue
        try:
            sibs = tuple(expand_cpulist(pathlib.Path(sib_path).read_text().strip()))
        except Exception:
            sibs = (cid,)
        if not sibs or sibs in seen_groups:
            continue
        seen_groups.add(sibs)
        rep_cpu = sibs[0]
        cap = 0
        cap_p = pathlib.Path(f"/sys/devices/system/cpu/cpu{rep_cpu}/cpu_capacity")
        if cap_p.exists():
            try:
                cap = int(cap_p.read_text().strip())
            except Exception:
                cap = 0
        khz = 0
        khz_p = pathlib.Path(f"/sys/devices/system/cpu/cpu{rep_cpu}/cpufreq/cpuinfo_max_freq")
        if khz_p.exists():
            try:
                khz = int(khz_p.read_text().strip())
            except Exception:
                khz = 0
        phys.append((rep_cpu, cap, khz))
    phys.sort(key=lambda x: x[0])
    caps = [x[1] for x in phys if x[1] > 0]
    khzs = [x[2] for x in phys if x[2] > 0]
    if caps and max(caps) > min(caps) * 1.05:
        thresh = max(caps) * 0.90
        pcores = [x[0] for x in phys if x[1] >= thresh]
        ecores = [x[0] for x in phys if x[1] < thresh]
    elif khzs and max(khzs) > min(khzs) * 1.08:
        thresh = max(khzs) * 0.90
        pcores = [x[0] for x in phys if x[2] >= thresh]
        ecores = [x[0] for x in phys if x[2] < thresh]
    else:
        pcores = [x[0] for x in phys]

# Fast path: verified 24+ physical-core uniform CCD layout (e.g., 24C workstation)
if not ecores and len(pcores) >= 24 and pcores[:24] == list(range(24)):
    if mode in ("tp1", "tp1_long"):
        cpuset_s, ccl_s = "12-17", "17"
    elif mode == "tp2":
        cpuset_s, ccl_s = "12-17", "16,17"
    elif mode == "tp4":
        cpuset_s, ccl_s = "6-23", "20,21,22,23"
    elif mode == "dp2":
        cpuset_s, ccl_s = ("6-11", "10,11") if rep == 0 else ("12-17", "16,17")
    else:
        cpuset_s, ccl_s = "6-23", ",".join(str(c) for c in range(24 - tp, 24))
    if req_ccl and req_ccl.lower() not in ("auto", ""):
        ccl_s = "" if req_ccl.lower() in ("none", "off") else req_ccl
    print(f"{cpuset_s}|{ccl_s}|auto-24c-ccd")
    sys.exit(0)

# Portable path: smaller uniform CPUs (6..23 physical cores) or Intel Hybrid P+E CPUs
if ecores:
    avail = list(pcores)
else:
    if len(pcores) >= 12 and mode != "dp2":
        avail = pcores[2:]
    elif len(pcores) >= 6:
        avail = pcores[1:]
    else:
        avail = list(pcores)

if mode == "dp2":
    if len(avail) < 6:
        print("||auto-unpinned-small-cpu")
        sys.exit(0)
    mid = len(avail) // 2
    chunk = avail[:mid] if rep == 0 else avail[mid:]
else:
    if len(avail) < tp + 1:
        print("||auto-unpinned-small-cpu")
        sys.exit(0)
    if tp <= 2 and len(avail) > 6:
        chunk = avail[-6:]
    else:
        chunk = avail

cpuset_s = fmt_cpulist(chunk)
if req_ccl and req_ccl.lower() not in ("auto", ""):
    ccl_s = "" if req_ccl.lower() in ("none", "off") else req_ccl
else:
    ccl_s = ",".join(str(c) for c in chunk[-tp:]) if tp > 1 else str(chunk[-1])
tag = f"auto-hybrid-{len(pcores)}p{len(ecores)}e" if ecores else f"auto-{len(pcores)}c"
print(f"{cpuset_s}|{ccl_s}|{tag}")
PY
)"
    IFS='|' read -r B70_RESOLVED_CPUSET B70_RESOLVED_CCL_AFF B70_RESOLVED_CPU_NOTE <<< "${res}"
}
