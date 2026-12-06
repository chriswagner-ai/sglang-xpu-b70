#!/usr/bin/env bash
# build_native_extensions.sh — Compile native C++/SYCL extensions from source inside the SGLang-XPU environment.
#
# Purpose:
#   Reproducibly builds the three native components from plain-text source without
#   shipping precompiled .so binaries in Git:
#     1. p2p     : `sgl_xpu_p2p_ar` (csrc/xpu/sgl_xpu_p2p_ar_v3.cpp from Patch #09) via icpx -fsycl
#     2. gdn     : `libsgl-ops-sycl-gdn_attention.so` (128-GRF gated_delta_rule.hpp from Patch #15)
#     3. hicache : `hicache_hash_cpp` (patches/native/hicache_hash_binding_shim.cpp for Patch #16)
#
# Version History:
#   1.0.0 (2026-12-06): Initial source-only native extension builder.
#   1.1.0 (2026-12-06): Install rebuilt libsgl-ops-sycl-gdn_attention.so into site-packages/sgl_kernel/_xe20/
#                       after incremental CMake rebuild so runtime does not load a stale pre-patch copy.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ONLY="all"
SGL_KERNEL_DIR="/sgl-workspace/sgl-kernel-xpu"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: build_native_extensions.sh [OPTIONS]

Options:
  --only <p2p|gdn|hicache|all>   Component to build (default: all)
  --sgl-kernel-dir <path>        sgl-kernel-xpu root directory (default: /sgl-workspace/sgl-kernel-xpu)
  --dry-run                      Print exact compiler/CMake commands without executing
  -h, --help                     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only)
            ONLY="${2:?Missing value for --only}"
            shift 2
            ;;
        --sgl-kernel-dir)
            SGL_KERNEL_DIR="${2:?Missing value for --sgl-kernel-dir}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

resolve_python_paths() {
    local mode="$1"
    python3 - "${mode}" <<'PY'
import pathlib, sys, sysconfig

dry = sys.argv[1] == "1"
site_pkg = sysconfig.get_paths()["purelib"]
ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".cpython-312-x86_64-linux-gnu.so"
py_inc = sysconfig.get_path("include")

try:
    import pybind11
    pybind_inc = pybind11.get_include()
except Exception:
    if not dry:
        raise SystemExit("ERROR: pybind11 Python package is required")
    pybind_inc = "<PYBIND11_INCLUDE>"

try:
    import torch
    import torch.utils.cpp_extension as ce
    torch_incs = ":".join(ce.include_paths())
    torch_lib = str(pathlib.Path(torch.__file__).resolve().parent / "lib")
except Exception:
    if not dry:
        raise SystemExit("ERROR: torch (XPU) Python package is required")
    torch_incs = "<TORCH_INCLUDE>:<TORCH_API_INCLUDE>"
    torch_lib = "<TORCH_LIB>"

print(f"{site_pkg}|{ext_suffix}|{py_inc}|{pybind_inc}|{torch_incs}|{torch_lib}")
PY
}

ensure_oneapi_env() {
    if command -v icpx >/dev/null 2>&1; then
        return 0
    fi
    if [[ "${DRY_RUN}" == "1" ]]; then
        return 0
    fi
    if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
        # Intel setvars.sh references unset variables and non-zero probes under set -euo pipefail.
        set +euo pipefail
        # shellcheck disable=SC1091
        source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 || true
        set -euo pipefail
    fi
    if ! command -v icpx >/dev/null 2>&1; then
        echo "ERROR: Intel icpx compiler not found in PATH and /opt/intel/oneapi/setvars.sh unavailable." >&2
        exit 1
    fi
}

IFS='|' read -r SITE_PKG PY_EXT_SUFFIX PY_INC PYBIND_INC TORCH_INCS_COLON TORCH_LIB \
    <<< "$(resolve_python_paths "${DRY_RUN}")"

ONEAPI_LIB="${CMPLR_ROOT:-/opt/intel/oneapi/compiler/2026.1}/lib"
TORCH_INC_FLAGS=()
IFS=':' read -r -a _tincs <<< "${TORCH_INCS_COLON}"
for d in "${_tincs[@]}"; do
    [[ -n "${d}" ]] && TORCH_INC_FLAGS+=(-I"${d}")
done

build_p2p() {
    local src="${SGL_KERNEL_DIR}/csrc/xpu/sgl_xpu_p2p_ar_v3.cpp"
    local out="${SITE_PKG}/sgl_xpu_p2p_ar${PY_EXT_SUFFIX}"
    ensure_oneapi_env

    local cmd=(
        icpx -O3 -std=c++20 -fsycl -shared -fPIC
        -DTORCH_EXTENSION_NAME=sgl_xpu_p2p_ar
        -DTORCH_API_INCLUDE_EXTENSION_H
        -I"${PY_INC}"
        -I"${PYBIND_INC}"
        "${TORCH_INC_FLAGS[@]}"
        "${src}"
        -o "${out}"
        -L"${TORCH_LIB}"
        -Wl,-rpath,"${TORCH_LIB}:${ONEAPI_LIB}"
        -ltorch -ltorch_cpu -ltorch_xpu -ltorch_python -lc10 -lc10_xpu
        -lze_loader -lsycl
    )

    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '[DRY_RUN][p2p]'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    if [[ ! -f "${src}" ]]; then
        echo "ERROR: Missing BAR2 P2P source (apply Patch #09 first): ${src}" >&2
        exit 1
    fi
    echo "[Build][p2p] Compiling ${src} -> ${out}"
    "${cmd[@]}"
}

build_gdn() {
    local build_dir="${SGL_KERNEL_DIR}/build"
    local built_so="${build_dir}/src/libsgl-ops-sycl-gdn_attention.so"
    local dst_site="${SITE_PKG}/sgl_kernel/_xe20/libsgl-ops-sycl-gdn_attention.so"
    local dst_tree="${SGL_KERNEL_DIR}/python/sgl_kernel/_xe20/libsgl-ops-sycl-gdn_attention.so"
    ensure_oneapi_env

    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "[DRY_RUN][gdn] If ${build_dir} exists: cmake --build ${build_dir} --target sgl-ops-sycl-gdn_attention && install -m 0644 ${built_so} -> ${dst_site} (+ strip --strip-unneeded)"
        echo "[DRY_RUN][gdn] Else: pip install --no-cache-dir --no-build-isolation --no-deps --config-settings=cmake.define.DPCPP_SYCL_TARGET=bmg -e ${SGL_KERNEL_DIR}"
        return 0
    fi

    if [[ ! -d "${SGL_KERNEL_DIR}" ]]; then
        echo "ERROR: Missing sgl-kernel-xpu directory: ${SGL_KERNEL_DIR}" >&2
        exit 1
    fi

    if [[ -d "${build_dir}" ]]; then
        echo "[Build][gdn] Incremental CMake rebuild (target: sgl-ops-sycl-gdn_attention) in ${build_dir}"
        cmake --build "${build_dir}" --target sgl-ops-sycl-gdn_attention -j "${BUILD_JOBS:-8}"
        if [[ ! -f "${built_so}" ]]; then
            echo "ERROR: Expected rebuilt GDN library not found: ${built_so}" >&2
            exit 1
        fi
        local installed=0
        for dst in "${dst_site}" "${dst_tree}"; do
            if [[ -d "$(dirname "${dst}")" ]]; then
                echo "[Install][gdn] Updating ${dst}"
                install -m 0644 "${built_so}" "${dst}"
                if command -v strip >/dev/null 2>&1; then
                    strip --strip-unneeded "${dst}" || true
                fi
                installed=$((installed + 1))
            fi
        done
        if [[ "${installed}" -eq 0 ]]; then
            echo "ERROR: Could not locate installed sgl_kernel/_xe20/ directory under ${SITE_PKG} or ${SGL_KERNEL_DIR}/python" >&2
            exit 1
        fi
    else
        echo "[Build][gdn] Full editable sgl-kernel-xpu build (DPCPP_SYCL_TARGET=bmg)"
        export CMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)'):${CMAKE_PREFIX_PATH:-}"
        export MAX_JOBS="${BUILD_JOBS:-8}" CMAKE_BUILD_PARALLEL_LEVEL="${BUILD_JOBS:-8}"
        export USE_MLA=OFF USE_QSA=OFF USE_MOE=ON USE_FMHA=ON USE_GDN=ON
        pip install -v --no-cache-dir --no-build-isolation --no-deps \
            --config-settings=cmake.define.DPCPP_SYCL_TARGET=bmg \
            --config-settings=cmake.define.USE_MLA=OFF \
            --config-settings=cmake.define.USE_QSA=OFF \
            -e "${SGL_KERNEL_DIR}"
    fi
}

build_hicache() {
    local src="${REPO_ROOT}/patches/native/hicache_hash_binding_shim.cpp"
    local out="${SITE_PKG}/hicache_hash_cpp${PY_EXT_SUFFIX}"
    local crypto_link=("-lcrypto")
    if [[ -e /usr/lib/x86_64-linux-gnu/libcrypto.so.3 ]]; then
        crypto_link=("/usr/lib/x86_64-linux-gnu/libcrypto.so.3")
    fi

    local cmd=(
        g++ -O3 -std=c++17 -shared -fPIC
        -DTORCH_EXTENSION_NAME=hicache_hash_cpp
        -I"${PY_INC}"
        -I"${PYBIND_INC}"
        "${src}"
        -o "${out}"
        "${crypto_link[@]}"
    )

    if [[ "${DRY_RUN}" == "1" ]]; then
        printf '[DRY_RUN][hicache]'; printf ' %q' "${cmd[@]}"; echo
        return 0
    fi
    if [[ ! -f "${src}" ]]; then
        echo "ERROR: Missing HiCache shim source: ${src}" >&2
        exit 1
    fi
    echo "[Build][hicache] Compiling ${src} -> ${out}"
    "${cmd[@]}"
}

case "${ONLY}" in
    p2p)
        build_p2p
        ;;
    gdn)
        build_gdn
        ;;
    hicache)
        build_hicache
        ;;
    all)
        build_p2p
        build_gdn
        build_hicache
        ;;
    *)
        echo "ERROR: Unsupported --only=${ONLY}. Expected p2p|gdn|hicache|all." >&2
        exit 1
        ;;
esac
