#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_main_v9_esimd.sh — Unified CPU-only BMG AOT builder (+ IGC 0-spill audit) for
# SGLang-XPU `main-v9-esimd` (6 Xe2 ESIMD/SYCL engines + BAR2 P2P v0.3.8).
#
# Purpose:
#   Compiles all 7 C++/ESIMD/SYCL Python extensions from plain-text source under
#   `patches/main-v9-esimd/src/` into gitignored `build/main-v9-esimd/` (or `build/main-v10-pt216/`
#   via `scripts/build_main_v10_pt216.sh`) using the container-native `icpx` (`compiler/latest`:
#   `icpx 2026.1.1` on `torch 2.14.0+xpu`, `icpx 2026.3.1` on `torch 2.16.0+xpu`) toolchain
#   (zero GPU required, `--network none`).
#
#   Extensions built (default `KERNELS="moe qsa qsa_mqa gdn fast_topk hc p2p"`):
#     1. moe       : b70_sglang_moe_esimd       (10/10 BMG AOT kernels, 128-GRF, 0 B spill)
#     2. qsa       : b70_sglang_qsa_esimd       (14/14 BMG AOT kernels, 256-GRF, 0 B spill)
#     3. qsa_mqa   : b70_sglang_qsa_mqa_esimd   ( 6/ 6 BMG AOT kernels, 128-GRF, 0 B spill)
#     4. gdn       : b70_gdn_esimd_sgl          (14/14 BMG AOT kernels, 128-GRF, 0 B spill)
#     5. fast_topk : b70_sglang_fast_topk       ( 6/ 6 BMG AOT kernels, 128-GRF, 0 B spill)
#     6. hc        : b70_sglang_hc_esimd        (18/18 BMG AOT kernels, 128-GRF, 0 B spill)
#     7. p2p       : sgl_xpu_p2p_ar             (PCIe 5.0 BAR2 P2P v0.3.8 + fused RMSNorm)
#
# Usage:
#   # Build all 7 extensions into build/main-v9-esimd/ (CPU-only Docker compile):
#   bash scripts/build_main_v9_esimd.sh
#
#   # Build a subset:
#   KERNELS="moe qsa qsa_mqa gdn fast_topk hc" bash scripts/build_main_v9_esimd.sh
#
#   # Inspect exact container/compiler commands without executing:
#   DRY_RUN=1 bash scripts/build_main_v9_esimd.sh
#
#   # Build directly inside an already-running sglang-xpu:main-k090-neo2644 container:
#   IN_CONTAINER=1 bash scripts/build_main_v9_esimd.sh
#
# Version History:
#   1.1.0 (2027-01-02): Resolve `/opt/intel/oneapi/compiler/latest` for both oneAPI 2026.1 (PT 2.14) and 2026.2 (PT 2.16).
#   1.0.0 (2027-01-02): Unified 7-extension BMG AOT builder + fail-closed IGC GRF spill audit.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-sglang-xpu:main-k090-neo2644}"
SRC_DIR="${SRC_DIR:-${REPO_ROOT}/patches/main-v9-esimd/src}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/main-v9-esimd}"
IN_CONTAINER="${IN_CONTAINER:-0}"
PYTHON="${PYTHON:-/opt/venv/bin/python3}"
AOT_DEVICE="${AOT_DEVICE:-bmg}"
BUILD_CPUS="${BUILD_CPUS:-4}"
VERIFY_SPILL="${VERIFY_SPILL:-1}"
DRY_RUN="${DRY_RUN:-0}"

DEFAULT_KERNELS=(moe qsa qsa_mqa gdn fast_topk hc p2p)
if [[ -n "${KERNELS:-}" ]]; then
    # shellcheck disable=SC2206
    TARGET_KERNELS=(${KERNELS})
else
    TARGET_KERNELS=("${DEFAULT_KERNELS[@]}")
fi

audit_igc_spills() {
    local mod_name="$1"
    local dump_dir="$2"
    local filter_regex="$3"
    local expect_128="${4:-0}"

    "${PYTHON}" - "${mod_name}" "${dump_dir}" "${filter_regex}" "${expect_128}" <<'PY'
import glob, os, re, sys

mod_name, dump_dir, filter_re, expect_128_s = sys.argv[1:5]
expect_128 = expect_128_s == "1"
asm_files = sorted(glob.glob(os.path.join(dump_dir, "*.asm")))
if filter_re:
    pat = re.compile(filter_re)
    matched = [f for f in asm_files if pat.search(os.path.basename(f))]
    if matched:
        asm_files = matched

if not asm_files:
    raise SystemExit(f"[{mod_name}] ERROR: No IGC .asm dumps found in {dump_dir} (filter={filter_re!r})")

bad = 0
for p in asm_files:
    bn = os.path.basename(p)
    txt = open(p, "r", errors="ignore").read()
    m_grf = re.search(r"numGRF\s*[:=]\s*(\d+)", txt)
    m_spill = re.search(r"spill\w*\s*[:=]\s*(\d+)", txt, re.I)
    grf = int(m_grf.group(1)) if m_grf else -1
    spill_hdr = int(m_spill.group(1)) if m_spill else 0
    ss_ops = [
        ln.strip()
        for ln in txt.splitlines()
        if not ln.strip().startswith("//")
        and re.search(
            r"\.(?:ss|ssidx)\b|\b(?:lsc_load|lsc_store|send[a-z]*)\b[^\n]*\b(?:ss|scratch)\b|\bscratch_rw\b|\bspill_fill\b",
            ln,
            re.I,
        )
    ]
    print(
        f"  [IGC:{mod_name}] {bn[:72]:72s} | numGRF={grf:3d} | spillMem={spill_hdr:4d} B | ss_ops={len(ss_ops)}"
    )
    if spill_hdr > 0 or ss_ops or (expect_128 and grf != 128):
        bad += 1

if bad > 0:
    raise SystemExit(f"[{mod_name}] ERROR: GRF spill or unexpected GRF mode detected in {bad}/{len(asm_files)} kernel(s)!")
print(f"[{mod_name}] ZERO-SPILL VERIFIED: {len(asm_files)}/{len(asm_files)} BMG AOT kernels (0 B GRF spill, ss_ops=0).")
PY
}

compile_one_inside() {
    local target="$1"
    local src_file="" mod_name="" xs_opts="" extra_link=() extra_inc=() extra_flags=()
    local check_spill="${VERIFY_SPILL}" filter_re="" expect_128="0"

    case "${target}" in
        moe)
            src_file="b70_sglang_moe_esimd.cpp"
            mod_name="b70_sglang_moe_esimd"
            xs_opts="-device ${AOT_DEVICE}"
            filter_re=""
            expect_128="1"
            ;;
        qsa)
            src_file="b70_sglang_qsa_esimd.cpp"
            mod_name="b70_sglang_qsa_esimd"
            xs_opts="-device ${AOT_DEVICE} -options -cl-intel-enable-auto-large-GRF-mode"
            extra_flags=(-fsycl-max-parallel-link-jobs=2)
            filter_re="B70Sgl"
            ;;
        qsa_mqa)
            src_file="b70_sglang_qsa_mqa_esimd.cpp"
            mod_name="b70_sglang_qsa_mqa_esimd"
            xs_opts="-device ${AOT_DEVICE} -options -cl-intel-enable-auto-large-GRF-mode"
            extra_flags=(-fsycl-max-parallel-link-jobs=2)
            filter_re="B70Sgl"
            expect_128="1"
            ;;
        gdn)
            src_file="b70_gdn_esimd_sgl.cpp"
            mod_name="b70_gdn_esimd_sgl"
            xs_opts="-device ${AOT_DEVICE}"
            filter_re="SglGdn|SglEsimd"
            expect_128="1"
            ;;
        fast_topk)
            src_file="b70_sglang_fast_topk.cpp"
            mod_name="b70_sglang_fast_topk"
            xs_opts="-device ${AOT_DEVICE}"
            filter_re=""
            expect_128="1"
            ;;
        hc)
            src_file="b70_sglang_hc_esimd.cpp"
            mod_name="b70_sglang_hc_esimd"
            xs_opts="-device ${AOT_DEVICE}"
            filter_re="SglHc"
            expect_128="1"
            ;;
        p2p)
            src_file="sgl_xpu_p2p_ar_v3.cpp"
            mod_name="sgl_xpu_p2p_ar"
            xs_opts="-device ${AOT_DEVICE}"
            extra_flags=(-DTORCH_API_INCLUDE_EXTENSION_H)
            extra_inc=("-I/usr/include/level_zero")
            extra_link=(-lze_loader -lsycl)
            check_spill="0"
            ;;
        *)
            echo "ERROR: Unknown kernel target '${target}' (valid: ${DEFAULT_KERNELS[*]})" >&2
            exit 1
            ;;
    esac

    local src_path="${SRC_DIR}/${src_file}"
    if [[ ! -f "${src_path}" ]]; then
        echo "ERROR: Missing source file: ${src_path}" >&2
        exit 1
    fi

    local py_inc pybind_inc torch_dir ext_suffix
    if [[ "${DRY_RUN}" == "1" ]]; then
        py_inc="<PYTHON_INCLUDE>"
        pybind_inc="<PYBIND11_INCLUDE>"
        torch_dir="<TORCH_DIR>"
        ext_suffix=".cpython-312-x86_64-linux-gnu.so"
    else
        py_inc="$("${PYTHON}" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
        pybind_inc="$("${PYTHON}" -c 'import pybind11; print(pybind11.get_include())' 2>/dev/null || true)"
        torch_dir="$("${PYTHON}" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
        ext_suffix="$("${PYTHON}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    fi
    if [[ -n "${pybind_inc}" ]]; then
        extra_inc+=("-I${pybind_inc}")
    fi

    local out_so="${OUT_DIR}/${mod_name}${ext_suffix}"
    local cmd=(
        icpx
        -O3
        -std=c++20
        -shared
        -fPIC
        -fsycl
        "${extra_flags[@]}"
        -fsycl-targets=spir64_gen
        -Xs "${xs_opts}"
        "-DTORCH_EXTENSION_NAME=${mod_name}"
        "-I${py_inc}"
        "-I${torch_dir}/include"
        "-I${torch_dir}/include/torch/csrc/api/include"
        "${extra_inc[@]}"
        "${src_path}"
        -o "${out_so}"
        "-L${torch_dir}/lib"
        "-Wl,-rpath,${torch_dir}/lib:/opt/intel/oneapi/compiler/latest/lib"
        -ltorch -ltorch_cpu -ltorch_xpu -ltorch_python -lc10 -lc10_xpu
        "${extra_link[@]}"
    )

    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '[build-main-v9-esimd][DRY_RUN][%s]:' "${target}"
        printf ' %q' "${cmd[@]}"
        printf '\n'
        return 0
    fi

    mkdir -p "${OUT_DIR}"
    local dump_dir="/tmp/igc_dump_${mod_name}_$$"
    rm -rf "${dump_dir}"
    local igc_env=(OMP_NUM_THREADS="${BUILD_CPUS}")
    if [[ "${check_spill}" == "1" ]]; then
        mkdir -p "${dump_dir}"
        igc_env+=(IGC_ShaderDumpEnable=1 "IGC_DumpToCustomDir=${dump_dir}")
    fi

    echo "[build-main-v9-esimd] Compiling ${mod_name} -> ${out_so} ($(icpx --version | head -n 1), AOT: ${AOT_DEVICE})..."
    env "${igc_env[@]}" "${cmd[@]}"
    echo "[build-main-v9-esimd] Built ${out_so} ($(du -h "${out_so}" | awk '{print $1}'))"

    if [[ "${check_spill}" == "1" ]]; then
        audit_igc_spills "${mod_name}" "${dump_dir}" "${filter_re}" "${expect_128}"
        rm -rf "${dump_dir}"
    fi
}

if [[ "${IN_CONTAINER}" == "1" ]]; then
    if [[ "${DRY_RUN}" != "1" ]] && ! command -v icpx >/dev/null 2>&1; then
        set +u
        # shellcheck disable=SC1091
        source /opt/intel/oneapi/compiler/latest/env/vars.sh >/dev/null 2>&1 || true
        set -u
        export PATH="/opt/intel/oneapi/compiler/latest/bin:${PATH}"
    fi
    if [[ "${DRY_RUN}" != "1" ]] && ! command -v icpx >/dev/null 2>&1; then
        echo "ERROR: icpx not found inside container." >&2
        exit 1
    fi
    for k in "${TARGET_KERNELS[@]}"; do
        compile_one_inside "${k}"
    done
    echo "[build-main-v9-esimd] Done (${#TARGET_KERNELS[@]} extension(s) in ${OUT_DIR})."
    exit 0
fi

# Validate kernel names upfront on host before launching container
for k in "${TARGET_KERNELS[@]}"; do
    case "${k}" in
        moe|qsa|qsa_mqa|gdn|fast_topk|hc|p2p) ;;
        *)
            echo "ERROR: Unknown kernel target '${k}' (valid: ${DEFAULT_KERNELS[*]})" >&2
            exit 1
            ;;
    esac
done

if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUT_DIR}"
fi

DOCKER_CMD=(
    docker run --rm --network none
    --cpus="${BUILD_CPUS}"
    --user "$(id -u):$(id -g)"
    --entrypoint /bin/bash
    -v "${SCRIPT_DIR}/build_main_v9_esimd.sh:/work/build_main_v9_esimd.sh:ro"
    -v "${SRC_DIR}:/src:ro"
    -v "${OUT_DIR}:/out"
    -e HOME=/tmp
    -e IN_CONTAINER=1
    -e SRC_DIR=/src
    -e OUT_DIR=/out
    -e PYTHON="${PYTHON}"
    -e AOT_DEVICE="${AOT_DEVICE}"
    -e BUILD_CPUS="${BUILD_CPUS}"
    -e VERIFY_SPILL="${VERIFY_SPILL}"
    -e DRY_RUN="${DRY_RUN}"
    -e SYCL_CACHE_PERSISTENT=0
    -e "KERNELS=${TARGET_KERNELS[*]}"
    "${IMAGE}"
    /work/build_main_v9_esimd.sh
)

if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[build-main-v9-esimd] DRY_RUN=1 (CPU-only Docker compile):'
    printf ' %q' "${DOCKER_CMD[@]}"
    printf '\n'
    # Also print resolved per-kernel compiler commands for full transparency
    for k in "${TARGET_KERNELS[@]}"; do
        compile_one_inside "${k}"
    done
    exit 0
fi

exec "${DOCKER_CMD[@]}"
