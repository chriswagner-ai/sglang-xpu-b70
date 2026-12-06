#!/usr/bin/env bash
# apply_patches.sh — Deterministic SERIES-ordered patch applier for SGLang-XPU Golden Stack v6 + Qwen4.
#
# Purpose:
#   Applies all normalized patches in deterministic SERIES order (preventing
#   locale-dependent glob ordering issues such as 12b sorting before 12_) onto
#   pinned sgl-project/sglang (23abe0e4f) and sgl-project/sgl-kernel-xpu (65f1e78d)
#   trees, plus optional Qwen4 XPU unlocks.
#
# Version History:
#   1.0.0 (2026-12-06): Initial SERIES-based applier for sglang, sgl-kernel-xpu, and qwen4.
#   1.1.0 (2026-12-06): Add `--with-int4-ple` / `--target int4-ple` and fail-closed apply-order
#                       guard ensuring `patch_sglang_qwen4_xpu.py` runs strictly BEFORE
#                       installing `qwen4_exp_int4_ple.py`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TARGET="all"
SGLANG_DIR="/sgl-workspace/sglang"
SGL_KERNEL_DIR="/sgl-workspace/sgl-kernel-xpu"
WITH_INT4_PLE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: apply_patches.sh [OPTIONS]

Options:
  --target <sglang|sgl-kernel-xpu|qwen4|int4-ple|all>
                               Patch target (default: all)
  --with-int4-ple              Also install `patches/qwen4/qwen4_exp_int4_ple.py` over
                               `sglang/srt/models/qwen4_exp.py` AFTER `patch_sglang_qwen4_xpu.py`
  --sglang-dir <path>          SGLang git checkout root (default: /sgl-workspace/sglang)
  --sgl-kernel-dir <path>      sgl-kernel-xpu git checkout root (default: /sgl-workspace/sgl-kernel-xpu)
  --dry-run                    Validate SERIES files and print patch actions without modifying trees
  -h, --help                   Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --target)
            TARGET="${2:?Missing value for --target}"
            shift 2
            ;;
        --sglang-dir)
            SGLANG_DIR="${2:?Missing value for --sglang-dir}"
            shift 2
            ;;
        --sgl-kernel-dir)
            SGL_KERNEL_DIR="${2:?Missing value for --sgl-kernel-dir}"
            shift 2
            ;;
        --with-int4-ple)
            WITH_INT4_PLE=1
            shift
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

apply_series() {
    local label="$1"
    local patch_dir="$2"
    local target_dir="$3"
    local series_file="${patch_dir}/SERIES"

    if [[ ! -f "${series_file}" ]]; then
        echo "ERROR: Missing SERIES file: ${series_file}" >&2
        exit 1
    fi

    if [[ "${DRY_RUN}" != "1" && ! -d "${target_dir}" ]]; then
        echo "ERROR: Target directory does not exist for ${label}: ${target_dir}" >&2
        exit 1
    fi

    local count=0
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%%#*}"
        line="$(printf '%s' "${line}" | xargs)"
        [[ -z "${line}" ]] && continue
        local pfile="${patch_dir}/${line}"
        if [[ ! -f "${pfile}" ]]; then
            echo "ERROR: Patch listed in ${series_file} not found: ${pfile}" >&2
            exit 1
        fi
        count=$((count + 1))
        if [[ "${DRY_RUN}" == "1" ]]; then
            echo "[DRY_RUN][${label}] (${count}) patch -d ${target_dir} -p1 --forward --batch < ${pfile}"
        else
            echo "[Apply][${label}] (${count}) ${line} -> ${target_dir}"
            LC_ALL=C patch -d "${target_dir}" -p1 --forward --batch < "${pfile}"
        fi
    done < "${series_file}"

    if [[ "${count}" -eq 0 ]]; then
        echo "ERROR: SERIES file is empty: ${series_file}" >&2
        exit 1
    fi
    echo "[OK] ${label}: ${count} patch(es) processed."
}

apply_qwen4() {
    local patcher="${REPO_ROOT}/patches/qwen4/patch_sglang_qwen4_xpu.py"
    local pkg_dir="${SGLANG_DIR}/python/sglang"
    local q4_model="${pkg_dir}/srt/models/qwen4_exp.py"

    if [[ ! -f "${patcher}" ]]; then
        echo "ERROR: Missing Qwen4 patcher: ${patcher}" >&2
        exit 1
    fi

    if [[ "${DRY_RUN}" == "1" ]]; then
        local pyc_tmp
        pyc_tmp="$(mktemp -d)"
        PYTHONPYCACHEPREFIX="${pyc_tmp}" python3 -m py_compile "${patcher}"
        rm -rf "${pyc_tmp}"
        echo "[DRY_RUN][qwen4] python3 ${patcher} ${pkg_dir}"
    else
        if [[ ! -d "${pkg_dir}/srt" ]]; then
            echo "ERROR: Invalid SGLang package dir (missing srt/): ${pkg_dir}" >&2
            exit 1
        fi
        if [[ -f "${q4_model}" ]] && grep -q '_PLE_INT4_ASYM_G32_DTYPE' "${q4_model}"; then
            echo "ERROR: Apply-order violation: ${q4_model} already contains qwen4_exp_int4_ple.py." >&2
            echo "       Always run patch_sglang_qwen4_xpu.py FIRST on clean sglang@23abe0e4f, and install" >&2
            echo "       qwen4_exp_int4_ple.py AFTERWARD (or use: apply_patches.sh --target all --with-int4-ple)." >&2
            exit 1
        fi
        echo "[Apply][qwen4] python3 ${patcher} ${pkg_dir}"
        python3 "${patcher}" "${pkg_dir}"
    fi
}

apply_int4_ple() {
    local src="${REPO_ROOT}/patches/qwen4/qwen4_exp_int4_ple.py"
    local pkg_dir="${SGLANG_DIR}/python/sglang"
    local cfg_file="${pkg_dir}/srt/configs/qwen4_exp.py"
    local dst="${pkg_dir}/srt/models/qwen4_exp.py"

    if [[ ! -f "${src}" ]]; then
        echo "ERROR: Missing INT4-PLE overlay: ${src}" >&2
        exit 1
    fi

    if [[ "${DRY_RUN}" == "1" ]]; then
        local pyc_tmp
        pyc_tmp="$(mktemp -d)"
        PYTHONPYCACHEPREFIX="${pyc_tmp}" python3 -m py_compile "${src}"
        rm -rf "${pyc_tmp}"
        echo "[DRY_RUN][int4-ple] install -m 0644 ${src} ${dst}"
    else
        if [[ ! -f "${cfg_file}" ]] || ! grep -q 'Qwen4MoeConfig' "${cfg_file}"; then
            echo "ERROR: Apply-order violation: run patch_sglang_qwen4_xpu.py FIRST before installing qwen4_exp_int4_ple.py" >&2
            echo "       (missing Qwen4MoeConfig in ${cfg_file})." >&2
            exit 1
        fi
        echo "[Apply][int4-ple] Installing ${src} -> ${dst}"
        install -m 0644 "${src}" "${dst}"
    fi
}

case "${TARGET}" in
    sgl-kernel-xpu)
        apply_series "sgl-kernel-xpu" "${REPO_ROOT}/patches/sgl-kernel-xpu" "${SGL_KERNEL_DIR}"
        ;;
    sglang)
        apply_series "sglang" "${REPO_ROOT}/patches/sglang" "${SGLANG_DIR}"
        ;;
    qwen4)
        apply_qwen4
        if [[ "${WITH_INT4_PLE}" == "1" ]]; then
            apply_int4_ple
        fi
        ;;
    int4-ple)
        apply_int4_ple
        ;;
    all)
        apply_series "sgl-kernel-xpu" "${REPO_ROOT}/patches/sgl-kernel-xpu" "${SGL_KERNEL_DIR}"
        apply_series "sglang" "${REPO_ROOT}/patches/sglang" "${SGLANG_DIR}"
        apply_qwen4
        if [[ "${WITH_INT4_PLE}" == "1" ]]; then
            apply_int4_ple
        fi
        ;;
    *)
        echo "ERROR: Unsupported --target=${TARGET}. Expected sglang|sgl-kernel-xpu|qwen4|int4-ple|all." >&2
        exit 1
        ;;
esac
