# Pinned Upstream Commits, Toolchain, Driver Checksums & Release Changelog

Every patch, overlay, and ESIMD/SYCL kernel in this repository was developed, compiled, and validated against the exact software stacks below.

---

## 1. `v2.1.0` (`main-v10-pt216` — Recommended) Stack Pins (`docker/Dockerfile.main-20270102-pt216-neo2644`)

### 1a. Upstream Git & Wheel Pins

| Component | Repository / Source | Pinned Commit / Version | SHA-256 / Notes |
| :--- | :--- | :--- | :--- |
| **SGLang** | `https://github.com/sgl-project/sglang.git` | `c04e2116eb6ff48b36f9f64b1ba5809806201d23` | `2027-01-02` (post-`v1.0.1`, `+597` commits over `21648df5`); Rust TreeCore `_MAX_SUPPORTED_TORCH=(2, 16)` + relaxed `pyproject_xpu.toml` torch pin |
| **sglang-kernel-xpu** | `sgl-project/whl` (`sglang-kernel-xpu-v0.9.0`) | `sglang_kernel_xpu-0.9.0-cp310-abi3-manylinux_2_38_x86_64.whl` | `36a9f10cc6d9adaf26bcb1884d7bc6e3b53a42a09f7bfd38c553b38951a8a239` (verified runtime-compatible with `torch 2.16.0+xpu`) |
| **PyTorch / Triton XPU** | `https://download.pytorch.org/whl/xpu` | `torch==2.16.0+xpu`, `torchvision==0.29.2+xpu`, `torchaudio==2.11.1+xpu`, `triton-xpu==3.9.1` | Ubuntu `24.04`, Python `3.12.3`; requires `FI_PROVIDER_PATH=/opt/venv/lib/libfabric` for `oneccl==2022.2.1` (`libfabric 2.6.13`) |
| **Intel oneAPI** | Intel APT repo | `intel-deep-learning-essentials=2026.2.0-631` | Container-native `icpx 2026.3.1.20261218` (BMG AOT `-fsycl-targets=spir64_gen -Xs "-device bmg"`, `68/68` kernels `0 B` GRF spill), APT `oneCCL 2022.3`, `MKL 2026.3` |
| **XGrammar / TVM-FFI** | PyPI | `xgrammar==0.1.33`, `apache-tvm-ffi==0.1.11` | Pinned inside `Dockerfile.main-20270102-pt216-neo2644` |

*(Uses the identical SHA-256 verified `NEO 26.44.40734.8` / `IGC 2.43.9+23453` / `Level Zero 1.34.0` driver package set listed in §2b below.)*

---

## 2. `v2.0.0` (`main-v9-esimd` / `main-v8`) Stack Pins (`docker/Dockerfile.main-k090-neo2644`)

### 2a. Upstream Git & Wheel Pins

| Component | Repository / Source | Pinned Commit / Version | SHA-256 / Notes |
| :--- | :--- | :--- | :--- |
| **SGLang** | `https://github.com/sgl-project/sglang.git` | `21648df5a9561fe088d68bcde2e5eafcd05fc198` | Editable install (`pyproject_xpu.toml`) + Rust TreeCore (`#60820`) + `libssl-dev` (`ensure_native_hash()`) |
| **sglang-kernel-xpu** | `sgl-project/whl` (`sglang-kernel-xpu-v0.9.0`) | `sglang_kernel_xpu-0.9.0-cp310-abi3-manylinux_2_38_x86_64.whl` | `36a9f10cc6d9adaf26bcb1884d7bc6e3b53a42a09f7bfd38c553b38951a8a239` |
| **PyTorch / Triton XPU** | `https://download.pytorch.org/whl/xpu` | `torch==2.14.0+xpu`, `torchvision==0.29.0+xpu`, `torchaudio==2.11.0+xpu`, `triton-xpu` (`3.8.0`) | Ubuntu `24.04`, Python `3.12.3` |
| **Intel oneAPI** | Intel APT repo | `intel-deep-learning-essentials=2026.1.3-10` | Container-native `icpx 2026.1.1` (BMG AOT `-fsycl-targets=spir64_gen -Xs "-device bmg"`), `oneCCL 2022.1`, MKL `2026.1`, MPI `2021.18` |
| **XGrammar / TVM-FFI** | PyPI | `xgrammar==0.1.33`, `apache-tvm-ffi==0.1.11` | Pinned inside `Dockerfile.main-k090-neo2644` |

### 2b. Intel Graphics Userspace Drivers (`NEO 26.44` / `IGC 2.43.9`, SHA-256 Verified)

| Package | Version | SHA-256 |
| :--- | :--- | :--- |
| `intel-igc-core-2` | `2.43.9+23453` | `552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f` |
| `intel-igc-opencl-2` | `2.43.9+23453` | `aec09bf2e1f30f6bfb79597a42b3f7d89935c5835c5cfbf863f28ceff48fc88d6` |
| `libigdgmm12` | `22.10.2` | `053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d` |
| `intel-ocloc` | `26.44.40734.8-0` | `fc73b67627c85682c2f9c47266f30fe20922801a65e62f863923af07fd67617e` |
| `intel-opencl-icd` | `26.44.40734.8-0` | `9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22` |
| `libze-intel-gpu1` | `26.44.40734.8-0` | `9e0a335ffeee6d38974b275d074ef2a95c48ddddbd507af810418857278e8142` |
| `libze1` | `1.34.0+u24.04` | `45210e4549cd965ad7b9f160eefe53cbcdba01af341bea7ac7ba0aedeeb613ba` |
| `libze-dev` | `1.34.0+u24.04` | `2813bb3b06d0d8c0f3c771051defabdd74da2e454661cd654ebabcfb5ab21c01` |

---

## 3. Historical Golden Stack v6 Pins (`docker/Dockerfile.golden-v6` & `docker/Dockerfile.qwen4-v6`)

### 3a. Upstream Git Pins

| Component | Repository | Pinned Commit / Version | Build Notes |
| :--- | :--- | :--- | :--- |
| **SGLang** | `https://github.com/sgl-project/sglang.git` | `23abe0e4f1550728a376cdf2307aeab0a563384d` (`0.5.24.dev2590+g23abe0e4f`) | Editable install from `python/pyproject_xpu.toml` (stripping external `sglang-kernel-xpu` dep to use local build) |
| **sgl-kernel-xpu** | `https://github.com/sgl-project/sgl-kernel-xpu.git` | `65f1e78d203dfc81f0967c983528ab0793ad5a2e` (`0.0.8`) | Built with `DPCPP_SYCL_TARGET=bmg`, `USE_MLA=OFF`, `USE_QSA=OFF`, `USE_MOE=ON`, `USE_FMHA=ON`, `USE_GDN=ON` |
| **torch_memory_saver** | `https://github.com/fzyzcjy/torch_memory_saver.git` | `a5c99f11b18ebb8e9fda71a68812e476ae49e417` | Built with `TMS_PLATFORM=xpu` |
| **XGrammar** | PyPI | `xgrammar==0.1.33` | Installed `--no-deps` |

### 3b. Intel Graphics Userspace Drivers (`NEO 26.40` / `IGC 2.42.6`, SHA-256 Verified)

| Package | Version | SHA-256 |
| :--- | :--- | :--- |
| `intel-igc-core-2` | `2.42.6+23070` | `e20539632f2d99875d8f8b225d5da58b31f98baa54bb47c6328aa98ec473ab9d` |
| `intel-igc-opencl-2` | `2.42.6+23070` | `7f5593cf828503ffb8450967768bde9209e22753bc576296e846b5a751011fa3` |
| `libigdgmm12` | `22.10.2` | `053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d` |
| `intel-ocloc` | `26.40.40196.8-0` | `b2868d6d7958cc5ca28fa9b48a7d39961760ee39ef07673d5b58894dd53d6b4e` |
| `intel-opencl-icd` | `26.40.40196.8-0` | `96046069e94680b761df6e83ddc64244721178b826e3e1f8af3ca104cfd0c7c2` |
| `libze-intel-gpu1` | `26.40.40196.8-0` | `d9c86b2bb195baea6936c2708846cd1fceeadc39bc5e167f728858a5ca6fb86e` |
| `libze1` | `1.34.0+u24.04` | `45210e4549cd965ad7b9f160eefe53cbcdba01af341bea7ac7ba0aedeeb613ba` |
| `libze-dev` | `1.34.0+u24.04` | `2813bb3b06d0d8c0f3c771051defabdd74da2e454661cd654ebabcfb5ab21c01` |

---

## 4. Target Hardware Envelope

- **GPU:** `1x / 2x / 4x Intel Arc Pro B70` (`BMG-G31` / Xe2, `32` Xe2 cores/card, `32 GiB` GDDR6 @ `608 GB/s`, `24 MiB` L2, PCIe Gen5 x16).
- **Linux Host KMD:** `xe` kernel driver (`iommu=pt`, `pcie_aspm=off` recommended for low-latency PCIe BAR2 P2P).

---

## 5. Release Changelog

- **`v2.1.0` (`2027-01-02`) — SGLang `2027-01-02` (`c04e2116`, post-`v1.0.1`) + `PyTorch 2.16.0+xpu` + `Triton 3.9.1` + `icpx 2026.3.1`:**
  - Adds reproducible `docker/Dockerfile.main-20270102-pt216-neo2644`, `36` rebased Python overlays in `patches/main-v10-pt216/` (sharing `patches/main-v9-esimd/src/`), `scripts/build_main_v10_pt216.sh` (`compiler/latest` support in `build_main_v9_esimd.sh`), `scripts/serve_sglang_main_v10_pt216.sh`, and warm-cache paired raw JSON scorecard `benchmarks/pt214_vs_pt216/`.
  - Fixes & documents 5 upstream `PT 2.16` / `SGLang 2027-01-02` compatibility issues: `oneccl 2022.2.1` / `libfabric 2.6.13` `FI_PROVIDER_PATH=/opt/venv/lib/libfabric` bug, Rust TreeCore `_MAX_SUPPORTED_TORCH=(2, 16)`, `pyproject_xpu.toml` torch pin, `#62699` unconditional CUDA query in `qsa/sparse_attn.py`, and `icpx 2026.3.1` `compiler/latest` + deprecated env cleanup.
  - Achieves `16/16` solo `ms/step` wins vs. `v2.0.0` (`PT 2.14`), `+20.5%` to `+27.1%` faster long-context prefill (`45.6K–79.9K`, up to `5,022 prefill tok/s` on `TP=2`), `+17.2%` `TP=1` `C=4` (`396.9 tok/s`), `294.8 tok/s` Code & `476.2 tok/s` JSON on `TP=4`, and `-236..246 MiB/card` (`-0.23..0.24 GiB/card`) VRAM (`+3,456` KV tokens on `TP=1`) with `12/12` bit-exact short rows (`sha_eq=True`), `68/68` BMG AOT kernels at `0 B` GRF spill, `0 KiB` DRM/TTM spill, and `80/80` raw outputs audited.
- **`v2.0.0` (`2027-01-02`) — `main-v9-esimd` Xe2 Intel ESIMD & Megakernel Fusion (`6/6` Engines, `68/68` Zero-Spill BMG Kernels):**
  - Adds reproducible `docker/Dockerfile.main-k090-neo2644` (`sglang@21648df5` + `sglang-kernel-xpu==0.9.0` + `NEO 26.44.40734.8` / `IGC 2.43.9`), `patches/main-v8/` (`31` base overlays + BAR2 P2P `v0.3.8`), `patches/main-v9-esimd/` (`10` overlays + `7` C++/ESIMD/SYCL sources), unified CPU-only BMG AOT builder `scripts/build_main_v9_esimd.sh` (+ fail-closed IGC GRF zero-spill verifier), portable launcher `scripts/serve_sglang_main_v9_esimd.sh`, benchmark harness `scripts/bench_sglang_main_v9_esimd_matrix.py`, and paired raw JSON scorecard `benchmarks/main_v8_vs_main_v9_esimd/`.
  - Cuts `main-v8 -> main-v9-esimd` decode step latency across all 4 live topologies (`-25.7%` to `-42.4%` latency / `+34.6%` to `+73.7%` step rate; `C=4` `+38.5%` to `+67.2%`) at `0 B` IGC AOT GRF spill (`68/68` kernels, `ss_ops=0`), `0 KiB` DRM/TTM VRAM spill (`8/8` arms), `5/5` needles, `0` CJK bleed, and `80/80` raw outputs verified.
  - Preserves all Golden Stack v6 (`opt-0 vs opt-13`) patches, Dockerfiles, launchers, and raw JSON benchmarks intact.
- **`v1.0.0` (`2026-12-06`) — Golden Stack v6 (`22` Patches `#01..#19`) + Qwen4 `int4_asym_g32` PLE & `opt-0 vs opt-13` Raw JSONs:**
  - Initial source-only Golden Stack v6 release (`4.08x` `TP=4` decode speedup on `Qwen3.8-27B + DFlash2`, BAR2 P2P `v0.3.7`, `128`-GRF GDN verify, `Qwen4-35B-A3B` XPU + `int4_asym_g32` PLE).
