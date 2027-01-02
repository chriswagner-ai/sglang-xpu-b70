#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# build_main_v10_pt216.sh — CPU-only BMG AOT builder (+ IGC 0-spill audit) for
# SGLang `main` (`c04e2116`, 2027-01-02) + `torch 2.16.0+xpu` + `icpx 2026.3.1`.
#
# Delegates to `scripts/build_main_v9_esimd.sh` using the shared C++/ESIMD/SYCL
# sources in `patches/main-v9-esimd/src/`, compiling into `build/main-v10-pt216/`
# inside `sglang-xpu:main-20270102-pt216-neo2644` (zero GPU required).
#
# Version History:
#   1.0.0 (2027-01-02): Initial PyTorch 2.16.0+xpu / icpx 2026.3.1 builder wrapper.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export IMAGE="${IMAGE:-sglang-xpu:main-20270102-pt216-neo2644}"
export OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/main-v10-pt216}"
export SRC_DIR="${SRC_DIR:-${REPO_ROOT}/patches/main-v9-esimd/src}"

exec bash "${SCRIPT_DIR}/build_main_v9_esimd.sh" "$@"
