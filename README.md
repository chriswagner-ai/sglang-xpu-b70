# Intel Arc Pro B70 (`BMG-G31` / Xe2) SGLang-XPU Patch Suite

An unofficial, strictly source-only (**zero binaries**, **Apache-2.0**) community engineering patch suite, container build recipe, and runtime guardrail kit for running **SGLang** (`DFlash2`, hybrid `GatedDeltaNet` + Attention, `Qwen3.8`, and `Qwen4-35B-A3B` incl. `int4_asym_g32` PLE) at peak hardware efficiency across **1x, 2x, and 4x Intel Arc Pro B70 (32 GiB GDDR6)** GPUs.

---

## Key Capabilities

- **Golden Stack v6 (`22` Patches `#01..#19`, `+2,997 / -186` LOC):**
  - Eliminates negative `TP=1 -> TP=4` scaling (`80.2 -> 76.5 tok/s` Stock becomes `129.4 -> 215.8 -> 312.1 tok/s` on `Qwen3.8-27B-GPTQ-Int4 + DFlash2`, **`4.08x` decode speedup** at `0 B` VRAM spill).
  - **PCIe 5.0 BAR2 P2P AllReduce + Fused RMSNorm (`v0.3.7`, `#09` & `#10`):** Custom SYCL 1-hop (`TP=2`) & 2-stage Hypercube Butterfly (`TP=4`) with `512 KiB` model-agnostic `TP=4` byte gate (`B70_P2P_MAX_BYTES_TP4=524288`) and `within_p2p_threshold()` norm fusion.
  - **`128-GRF` Zero-Spill GDN Verify (`#15`):** `HasParentTree=false` SYCL template specialization doubles Xe2 EU occupancy across GatedDeltaNet layers.
  - **Zero-D2H Frame & Triton GDN Chunked Prefill (`#17`–`#19`):** `needs_cpu_seq_lens=False`, 1-launch `1.3 us` Triton spec metadata, non-causal Draft Split-KV, and `+26.9%..+45.2%` cold prefill boost.
  - **Paged `DFlashDraftKVRing` & `oneCCL` Static IPC Staging (`#12`, `#13b`):** Frees up to `509K` BF16 KV tokens on `TP=4` (`0 KiB` TTM spill).
- **Qwen4-35B-A3B XPU & `int4_asym_g32` PLE (`patches/qwen4/`):**
  - Upstream `#55220` + `#45142` (`DFlash2` `hc_contract`), AutoRound-VL prefix normalization, `Qwen4Tokenizer` Vision fix, Xe20 SYCL XMX INT4 W4A16 MoE (`bitwise_xor_(0x88)`), chunked USM pinned PLE, and pure-Triton graph-safe QSA MQA (`36–40x` decode speedup).
  - **Fused Triton `int4_asym_g32` PLE (`qwen4_exp_int4_ple.py` + `scripts/quant_qwen4_repack_int4ple_g32.py`):** Compresses the `20.48B` N-gram PLE table from `38.15 GiB` (`BF16`) to **`11.92 GiB`** (`80 B/row`, `0` LUT, `0/18` Holm-Bonferroni quality drops across `24,480` responses), achieving **`1,641.55 tok/s`** (`DP=2 x TP=2`, `0.431 J/tok`) and **`1,613.77 tok/s`** (`TP=4` `0 GiB` Host-PLE, `0.445 J/tok`).

---

## Platform Note — Do NVIDIA CUDA / AMD ROCm Users Need These Patches?

- **Golden Stack v6 (`#01..#19`) & `sgl-kernel-xpu/`:** Strictly **Intel XPU / Xe2** runtime, SYCL kernel, and BAR2 P2P optimizations (`no-op` / not needed on CUDA or ROCm).
- **Qwen4 Model Fixes (`patch_sglang_qwen4_xpu.py`):** Only the model-level PR `#55220`/`#45142`, AutoRound-VL prefix normalization, `content_format="openai"` Vision fix, and QSA ring widening apply on CUDA/ROCm until merged upstream.
- **`int4_asym_g32` PLE (`qwen4_exp_int4_ple.py`):** Uses standard Triton kernels (`XPUGraph` and `CUDAGraph` safe).

---

## Exact Upstream Pins

- **`sgl-project/sglang`:** `23abe0e4f1550728a376cdf2307aeab0a563384d` (`0.5.24.dev2590+g23abe0e4f`)
- **`sgl-project/sgl-kernel-xpu`:** `65f1e78d203dfc81f0967c983528ab0793ad5a2e` (`0.0.8`, `DPCPP_SYCL_TARGET=bmg`, `USE_MLA=OFF USE_QSA=OFF USE_MOE=ON USE_FMHA=ON USE_GDN=ON`)
- **`fzyzcjy/torch_memory_saver`:** `a5c99f11b18ebb8e9fda71a68812e476ae49e417` (`TMS_PLATFORM=xpu`)
- **Toolchain & Drivers:** Ubuntu `24.04`, Python `3.12`, PyTorch `2.14.0+xpu`, Triton `3.8.0`, oneAPI `2026.1.3-10`, NEO `26.40.40196.8`, IGC `2.42.6+23070`, Level Zero `1.34.0` (full SHA-256 table in [VERSIONS.md](VERSIONS.md)).

---

## Repository Layout

```text
sglang-xpu-b70/
├── LICENSE                         # Apache License 2.0
├── NOTICE                          # Upstream attributions & community disclaimer
├── VERSIONS.md                     # Exact commit SHAs, driver checksums, and build flags
├── docker/
│   ├── Dockerfile.golden-v6        # Step 1a: Reproducible Golden Stack v6 base (Qwen3.8 + hybrid/dense XPU)
│   └── Dockerfile.qwen4-v6         # Step 1b: Layered Qwen4-35B-A3B + DFlash2 + INT4-PLE-G32 (FROM golden-v6)
├── patches/
│   ├── sglang/                     # 20 normalized patches + deterministic SERIES manifest
│   ├── sgl-kernel-xpu/             # 2 normalized standalone-root patches (#09 BAR2 P2P v0.3.7, #15 128-GRF GDN) + SERIES
│   ├── qwen4/                      # patch_sglang_qwen4_xpu.py + qwen4_exp_int4_ple.py + README.md
│   └── native/                     # hicache_hash_binding_shim.cpp (OpenSSL-3 ABI shim source)
├── scripts/
│   ├── apply_patches.sh            # Locale-safe SERIES patch applier (--target sglang|sgl-kernel-xpu|qwen4|all)
│   ├── build_native_extensions.sh  # Source-only compiler for BAR2 P2P, GDN 128-GRF, and HiCache hash shim
│   ├── lib_b70_sglang_env.sh       # Shared B70 runtime guardrails, auto Card-0 reserve & Triton cache keying
│   ├── serve_sglang_golden_b70.sh  # Turnkey launcher (MODE=tp1|tp1_long|tp2|tp4|dp2)
│   ├── serve_qwen4_sglang_b70.sh   # Qwen4-35B-A3B launcher (BF16 / BF16-PLE / FP8-PLE / INT4-PLE-G32)
│   ├── quant_qwen4_repack_int4ple_g32.py  # CPU-only INT4-PLE-G32 repacker + SHA-256 auditor
│   └── audit_repo_hygiene.py       # Fail-closed 5-gate anonymity, zero-binary, patch-header & syntax check
└── docs/
    ├── PATCH_CATALOG.md            # Detailed 3-tier patch breakdown & native C++/SYCL build guide
    ├── UPSTREAM_PR_PLAN.md         # 6-batch upstream PR decomposition
    └── BENCHMARKS_AND_GUARDRAILS.md # Summary tables (raw per-run JSONs in benchmarks/golden_v6_vs_stock_opt0/)
```

---

## Quick Start

### 1. Build Reproducible Docker Images (Recommended — Strict 2-Step Order)

`Dockerfile.qwen4-v6` layers cleanly `FROM sglang-xpu-b70:golden-v6` so the validated `Qwen3.8` / general Golden Stack v6 image stays untouched:

```bash
# Step 1a (MUST run first): Golden Stack v6 base (SGLang + sgl-kernel-xpu + BAR2 P2P v0.3.7 + 128-GRF GDN + HiCache shim)
docker build -f docker/Dockerfile.golden-v6 -t sglang-xpu-b70:golden-v6 .

# Step 1b (Optional, requires golden-v6 from Step 1a): Qwen4-35B-A3B + DFlash2 + Xe2 XPU + int4_asym_g32 PLE
# (ENABLE_INT4_PLE=1 is enabled by default and remains 100% compatible with BF16, BF16-PLE, and FP8-PLE)
docker build -f docker/Dockerfile.qwen4-v6 -t sglang-xpu-b70:qwen4-v6 .
```

### 2. Apply Patches Manually to Existing Checkouts (Deterministic 4-Stage Order)

Always use `scripts/apply_patches.sh` rather than shell globs so exact ordering invariants hold:
1. **`sgl-kernel-xpu` (`#09` + `#15`)** applies first (before C++/SYCL compilation, or followed by `build_native_extensions.sh --only all` which rebuilds and installs `libsgl-ops-sycl-gdn_attention.so` into `site-packages/sgl_kernel/_xe20/`).
2. **`sglang` `SERIES` (`#01..#19`)** applies in manifest order (`12_` strictly before `12b_`, `13_` strictly before `13b_/13c_`).
3. **`patch_sglang_qwen4_xpu.py`** applies Qwen4 model/AutoRound-VL/XPU unlocks (`0` file overlap with `#01..#19`).
4. **`qwen4_exp_int4_ple.py` (`--with-int4-ple`)** MUST be installed **last** (never copy `qwen4_exp_int4_ple.py` *before* running `patch_sglang_qwen4_xpu.py`, because `qwen4_exp_int4_ple.py` already incorporates those `qwen4_exp.py` edits and `patch_sglang_qwen4_xpu.py` will fail closed).

```bash
# Apply #09 & #15 to sgl-kernel-xpu (@65f1e78d), #01..#19 to sglang (@23abe0e4f), Qwen4 unlocks, and INT4-PLE-G32
bash scripts/apply_patches.sh --target all --with-int4-ple \
  --sglang-dir /path/to/sglang \
  --sgl-kernel-dir /path/to/sgl-kernel-xpu

# Rebuild & install native C++/SYCL extensions (BAR2 P2P, 128-GRF GDN into _xe20/, and HiCache hash shim)
bash scripts/build_native_extensions.sh --only all \
  --sgl-kernel-dir /path/to/sgl-kernel-xpu
```

### 3. Launch Inference (Golden Stack v6 or Qwen4-35B-A3B)

```bash
# Golden Stack v6 (TP=4, auto physical P-core pinning, Desktop-Card-0 VRAM guard)
MODE=tp4 bash scripts/serve_sglang_golden_b70.sh

# Qwen4-35B-A3B INT4-PLE-G32 (TP=4 GPU-resident PLE + DFlash2 b=4)
MODEL=int4_int4ple TP=4 PLE_OFFLOAD=gpu SPEC=dflash2 DFLASH_BLOCK_SIZE=4 MAX_REQS=64 \
  bash scripts/serve_qwen4_sglang_b70.sh

# Inspect rendered Docker command without starting containers
DRY_RUN=1 MODE=tp4 bash scripts/serve_sglang_golden_b70.sh
```

---

## Verification & Hygiene Gate

Before staging or pushing changes, run the fail-closed 5-gate auditor (privacy/leak scan, zero-binary check, `SERIES` & patch header check, `py_compile`, `bash -n`):

```bash
python3 scripts/audit_repo_hygiene.py
```

---

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE), [NOTICE](NOTICE)).
