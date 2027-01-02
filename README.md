# Intel Arc Pro B70 (`BMG-G31` / Xe2) SGLang-XPU Patch & ESIMD Suite

**License:** Apache-2.0 | **Current Release:** `v2.0.0` (`main-v9-esimd` — Six Zero-Spill Intel Xe2 ESIMD/SYCL Engines)

An unofficial, strictly source-only (**zero binaries**, **Apache-2.0**) community engineering patch suite, Intel Xe2 ESIMD/SYCL megakernel fusion pack, reproducible container build recipes, and runtime guardrail kit for running **SGLang** (`Qwen4-35B-A3B` incl. `int4_asym_g32` PLE, `DFlash2`, `HiCache` 3-tier L3 NVMe, hybrid `GatedDeltaNet` + Attention, and `Qwen3.8`) at peak hardware efficiency across **1x, 2x, and 4x Intel Arc Pro B70 (`32 GiB` GDDR6)** GPUs.

---

## Key Capabilities

### 1. `v2.0.0` (`main-v9-esimd` over `main-v8`) — Six Zero-Spill Xe2 ESIMD/SYCL Engines (`sglang@21648df5` + `sglang-kernel-xpu 0.9.0`)

Layered non-destructively via `:ro` overlays (`patches/main-v8/` + `patches/main-v9-esimd/`) and compiled cleanly from source (`scripts/build_main_v9_esimd.sh`) with container-native `icpx 2026.1.1` (`68/68` BMG AOT kernels verified at **`0 B` IGC AOT GRF register spill, `ss_ops = 0`**) and **`0 KiB` DRM/TTM host-RAM VRAM spill (`drm-resident-system = 0 KiB`)** across all `8/8` live server arms:

- **Eliminates `650–770+` kernel launches/step** across `Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32` (`40L`: `30` GDN + `10` QSA + `80` HC sites):
  1. **`B70_SGL_MOE_ESIMD=1`** (`b70_sglang_moe_esimd.cpp`, `10/10` `128`-GRF kernels): Zero-repack, zero-SLM K-inner direct ESIMD INT4 `w13_silu` + zero-atomic `w2_reduce` (`-240` launches/step; `B70_SGL_MOE_MAX_TOKENS=auto` CUTLASS DPAS crossover `12/24/48`; up to `530.5 GB/s`).
  2. **`B70_SGL_QSA_ESIMD=1`** (`b70_sglang_qsa_esimd.cpp`, `14/14` `256`-GRF auto-large-GRF kernels): Collapses `main-v8`'s 5-launch sparse attention chain into `1` ESIMD+`xmx::dpas`+`lsc_load_2d` kernel with fused `round_sigmoid` gate (`-40` launches/step; destroys `main-v8`'s `+3.6 to +9.1 ms/step` deep-context cliff across `TP=4/2/1` — `+3.57 ms` `TP=4` `78.9K`, `+5.35 ms` `TP=2` `80.8K`, `+9.07 ms` `TP=1` `45.6K`, collapsing `TP=1`'s `+9.07 ms` cliff down to `+1.15 ms/step`, up to `25.3x` faster isolated at `64K M=8`).
  3. **`B70_SGL_QSA_MQA_ESIMD=1`** (`b70_sglang_qsa_mqa_esimd.cpp`, `6/6` `128`-GRF kernels): Request-grouped (`rpr=8/4/1`) `xmx::dpas<8,8>` + `lsc_load_2d` QSA indexer scorer (`1` K-read per request, skips `<= 512` & tail `-inf` writes; `13.8x–33.0x` faster at `4K–64K M=8`, `506 GB/s` at `128K`).
  4. **`B70_SGL_GDN_ESIMD=1`** (`b70_gdn_esimd_sgl.cpp`, `14/14` `128`-GRF kernels): Single-kernel zero-spill ESIMD GDN decode/verify + fused SLM `RMSNormGated` + `TP=4 B=1` Split-V4 (`-120..-150` launches/step, `HiCache`/`extra_buffer` strided-pool safe, `505.2 GB/s` at `M=32`).
  5. **`B70_SGL_FAST_TOPK=1`** (`b70_sglang_fast_topk.cpp`, `6/6` `128`-GRF kernels): Zero-spill 2-stage SYCL BF16/FP32 `radix_topk` replacing SGLang's `torch.topk` fallback across all `DFlash2` selector call sites (`3.28x–5.75x` @ `K=16`, `13.04x` @ `K=1`).
  6. **`B70_SGL_HC_ESIMD=1`** (`b70_sglang_hc_esimd.cpp`, `18/18` `128`-GRF kernels): Zero-repack XMX-DPAS ESIMD HyperConnection `GatedResidual.mix` across all `80` replicated sites (`-240..-320` launches/step, `-0.73 to -1.55 ms/step` across all TPs).
  7. **BAR2 P2P `v0.3.8`** (`sgl_xpu_p2p_ar_v3.cpp` + `patches/main-v8/p2p_allreduce_main.py`): Single-kernel 1-hop `TP=2` (chunked up to `32 MiB`) & 2-stage Hypercube Butterfly `TP=4` (`512 KiB` gate) + fused `ResidualAdd + RMSNorm/GemmaRMSNorm` + 3-tier L1/L2/L3 NVMe `HiCache` (`fast_file`).

### 2. Golden Stack v6 (`22` Patches `#01..#19`, `+2,997 / -186` LOC, Preserved)

- Eliminates negative `TP=1 -> TP=4` scaling on `sglang@23abe0e4f` (`80.19 -> 75.24 -> 76.45 tok/s` Stock becomes `129.43 -> 215.75 -> 312.14 tok/s` on `Qwen3.8-27B-GPTQ-Int4 + DFlash2`, **`4.08x` decode speedup** at `0 B` VRAM TTM spill; raw JSONs in [`benchmarks/golden_v6_vs_stock_opt0/`](benchmarks/golden_v6_vs_stock_opt0/README.md)).
- Includes `patches/qwen4/` (`patch_sglang_qwen4_xpu.py`, `qwen4_exp_int4_ple.py`) and CPU repacker `scripts/quant_qwen4_repack_int4ple_g32.py` (`int4_asym_g32` `80 B/row` PLE: `38.15 -> 11.92 GiB`, `0/18` Holm-Bonferroni quality drops across `24,480` responses, up to `1,641.55 tok/s` on `DP=2 x TP=2`).

---

## Verified `main-v8 -> main-v9-esimd` Paired Topology Matrix (`TP=1/2/4`)

**Primary Raw JSON & Full Scorecard:** [`benchmarks/main_v8_vs_main_v9_esimd/`](benchmarks/main_v8_vs_main_v9_esimd/README.md) ([`main_v8_vs_main_v9_esimd_matrix.json`](benchmarks/main_v8_vs_main_v9_esimd/main_v8_vs_main_v9_esimd_matrix.json))  
**Model:** `Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound` (`PLE_OFFLOAD=pinned`) + `DFlash2` (`b=8`) / `SPEC=none` | **Verification:** `6/6` active on every rank (`TP0..TP3`), **`0 B` IGC AOT GRF spill (`68/68` kernels, `ss_ops=0`)**, **`0 KiB` DRM/TTM VRAM spill (`8/8` arms)**, **`5/5` verbatim passkey needles**, **`0` CJK bleed**, **`80/80` persisted raw completions audited**.  
*(Latency reduction = `(old - new) / old`; step-rate gain = `(old / new) - 1`; throughput gain = `(new - old) / old`.)*

| Topology & Mode | Workload | `main-v8` `ms/step` | **`main-v9-esimd` `ms/step`** | Latency / Step-Rate Delta | `tok/s` (`v8 -> v9`) | `J/tok` (`v8 -> v9`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`TP=1` `dflash2`** (`1x B70`, `45.6K`) | Short Prose | `32.20` | **`22.60`** | **`-9.60 ms`** (`-29.8%` / **`+42.5%`**) | `67.7 ->` **`98.1`** (`+44.9%`) | `2.632 ->` **`2.216`** (`-15.8%`) |
| | Short JSON | `32.28` | **`22.68`** | **`-9.60 ms`** (`-29.7%` / **`+42.3%`**) | `179.5 ->` **`281.1`** (**`+56.6%`**) | `1.029 ->` **`0.805`** (`-21.8%`) |
| | **`45.6K` Cold (`5/5`)** | `41.22` | **`23.93`** | **`-17.29 ms`** (**`-41.9%` / `+72.2%`**) | `57.7 ->` **`104.5`** (**`+81.1%`**) | `174.8 -> 173.9 W` |
| | **`45.6K` Warm** | `41.28` | **`23.76`** | **`-17.52 ms`** (**`-42.4%` / `+73.7%`**) | `60.0 ->` **`97.6`** (**`+62.7%`**) | `2.984 ->` **`2.250`** (`-24.6%`) |
| | **`C=4` Code (1 card)** | — | — | `-40.2%` wall / `+67.2%` rate | `216.4 ->` **`361.9`** (**`+67.2%`**) | `0.865 ->` **`0.551`** (**`-36.3%`**) |
| **`TP=1` `none`** (`1x B70`, `M=1`, `44.4K`) | Short Prose | `17.46` | **`12.97`** | **`-4.49 ms`** (`-25.7%` / **`+34.6%`**) | `57.3 ->` **`77.1`** (`+34.6%`) | `2.940 ->` **`2.441`** (`-17.0%`) |
| | **`44.4K` Cold (`5/5`)** | `18.91` | **`13.23`** | **`-5.69 ms`** (`-30.1%` / **`+43.0%`**) | `53.2 ->` **`75.6`** (`+42.1%`) | `173.2 -> 175.5 W` |
| | **`44.4K` Warm** | `18.79` | **`13.28`** | **`-5.51 ms`** (`-29.3%` / **`+41.5%`**) | `53.2 ->` **`75.6`** (`+42.1%`) | `3.196 ->` **`2.488`** (`-22.2%`) |
| | **`C=4` Code (no spec)** | — | — | `-27.8%` wall / `+38.5%` rate | `169.4 ->` **`234.7`** (**`+38.5%`**) | `1.049 ->` **`0.861`** (`-17.9%`) |
| **`TP=2` `dflash2` + `HiCache=1`** (`2x B70`, `633.5K` L1, `80.8K`) | Short Prose | `23.52` | **`15.96`** | **`-7.56 ms`** (`-32.1%` / **`+47.3%`**) | `86.1 ->` **`141.4`** (**`+64.3%`**) | `3.758 ->` **`2.682`** (`-28.6%`) |
| | Short JSON | `23.57` | **`15.95`** | **`-7.62 ms`** (`-32.3%` / **`+47.8%`**) | `240.5 ->` **`399.7`** (**`+66.2%`**) | `1.399 ->` **`1.023`** (`-26.9%`) |
| | **`80.8K` Cold (`5/5`)*** | `28.78` | **`17.40`** | **`-11.38 ms`** (**`-39.5%` / `+65.4%`**) | `88.6 ->` **`140.8`** (**`+58.9%`**) | *(L3 hit note below)* |
| | **`80.8K` Warm** | `28.87` | **`17.22`** | **`-11.65 ms`** (**`-40.3%` / `+67.6%`**) | `91.1 ->` **`162.7`** (**`+78.7%`**) | `3.873 ->` **`3.433`** (`-11.4%`) |
| | **`C=4` Code (`HiCache=1`)** | — | — | `-32.5%` wall / `+48.1%` rate | `228.2 ->` **`337.9`** (**`+48.1%`**) | `1.416 ->` **`1.187`** (`-16.2%`) |
| **`TP=4` `dflash2`** (`4x B70`, `858.4K` L1, `78.9K`) | Short Prose | `19.33` | **`13.07`** | **`-6.26 ms`** (`-32.4%` / **`+47.9%`**) | `105.5 ->` **`153.7`** (`+45.6%`) | `5.651 ->` **`4.204`** (`-25.6%`) |
| | Short JSON | `19.29` | **`13.11`** | **`-6.18 ms`** (`-32.1%` / **`+47.2%`**) | `314.7 ->` **`463.1`** (**`+47.2%`**) | `2.027 ->` **`1.511`** (`-25.5%`) |
| | **`78.9K` Cold (`5/5`)*** | `22.90` | **`14.25`** | **`-8.65 ms`** (**`-37.8%` / `+60.7%`**) | `117.9 ->` **`151.6`** (`+28.6%`) | *(JIT note below)* |
| | **`78.9K` Warm** | `22.77` | **`14.25`** | **`-8.52 ms`** (**`-37.4%` / `+59.8%`**) | `100.9 ->` **`180.8`** (**`+79.2%`**) | `6.194 ->` **`3.638`** (**`-41.3%`**) |
| | **`C=4` Code** | — | — | `-29.2%` wall / `+41.3%` rate | `367.5 ->` **`519.2`** (**`+41.3%`**) | `1.731 ->` **`1.319`** (`-23.8%`) |

*\*Transparent Harness Disclosures (details in [`benchmarks/main_v8_vs_main_v9_esimd/README.md`](benchmarks/main_v8_vs_main_v9_esimd/README.md)):*
1. **`tp2_dflash2_hicache` `long_cold`:** `main-v9-esimd` ran first and populated the shared persistent L3 NVMe HiCache directory (`TTFT = 20.234 s` for `80,833` tokens), so `main-v8` running second with the identical nonce received an L3 NVMe reload hit (`0.609 s` TTFT); post-TTFT decode (`28.780 -> 17.404 ms/step`) is completely unaffected.
2. **`tp4_dflash2` `long_cold`:** `main-v9-esimd` ran first and paid a one-time `TP=4` Triton chunk-prefill JIT compilation (`72.629 s` at `246.1 W` idle power); immediately afterward on the warm Triton cache, `gen_long_warm` (`cached_tokens = 0`, full `78,914`-token cold prefill + `~120` decode tokens) completed in **`13.921 s` (`main-v9-esimd`) vs `14.394 s` (`main-v8`)** (`-0.472 s`, zero prefill regression).

---

## Platform Note — Do NVIDIA CUDA / AMD ROCm Users Need These Patches?

- **`main-v9-esimd` (`patches/main-v9-esimd/`), `main-v8`, Golden Stack v6 (`#01..#19`), & `sgl-kernel-xpu/`:** Strictly **Intel XPU / Xe2 (`BMG-G31`)** ESIMD/SYCL kernels, runtime hooks, and BAR2 P2P optimizations (`no-op` / not needed on CUDA or ROCm).
- **`int4_asym_g32` PLE (`qwen4_exp_int4_ple*.py`):** Uses standard Triton kernels (`XPUGraph` and `CUDAGraph` safe).

---

## Exact Upstream Pins

- **`main-v9-esimd` / `main-v8` (`docker/Dockerfile.main-k090-neo2644`):**
  - `sgl-project/sglang`: `21648df5a9561fe088d68bcde2e5eafcd05fc198` + Rust TreeCore (`#60820`)
  - `sglang-kernel-xpu`: `0.9.0` (SHA-256 verified wheel)
  - Drivers & Compiler: `NEO 26.44.40734.8`, `IGC 2.43.9+23453`, `Level Zero 1.34.0`, `oneAPI 2026.1.3-10` (`icpx 2026.1.1`), `PyTorch 2.14.0+xpu`, `Triton 3.8.0`
- **Golden Stack v6 (`docker/Dockerfile.golden-v6` & `docker/Dockerfile.qwen4-v6`):**
  - `sgl-project/sglang`: `23abe0e4f1550728a376cdf2307aeab0a563384d` (`0.5.24.dev2590+g23abe0e4f`)
  - `sgl-project/sgl-kernel-xpu`: `65f1e78d203dfc81f0967c983528ab0793ad5a2e` (`0.0.8`), `torch_memory_saver@a5c99f11`
  - Drivers: `NEO 26.40.40196.8`, `IGC 2.42.6+23070`, `Level Zero 1.34.0`

Full SHA-256 checksum tables and release changelog live in [`VERSIONS.md`](VERSIONS.md).

---

## Repository Layout

```text
sglang-xpu-b70/
├── LICENSE                                  # Apache License 2.0
├── NOTICE                                   # Upstream attributions & community disclaimer
├── VERSIONS.md                              # Exact commit SHAs, driver checksums, and release changelog
├── docker/
│   ├── Dockerfile.main-k090-neo2644         # Reproducible SGLang main (21648df5) + kernel 0.9.0 + NEO 26.44
│   ├── Dockerfile.golden-v6                 # Historical Golden Stack v6 base (Qwen3.8 + hybrid/dense XPU)
│   └── Dockerfile.qwen4-v6                  # Historical layered Qwen4-35B-A3B + INT4-PLE-G32 (FROM golden-v6)
├── patches/
│   ├── main-v9-esimd/                       # 10 Python overlays + 7 C++/ESIMD/SYCL sources in src/ (68/68 BMG kernels + P2P)
│   ├── main-v8/                             # 31 base Python overlays for sglang@21648df5 + BAR2 P2P v0.3.8 + HiCache
│   ├── sglang/                              # 20 normalized Golden Stack v6 patches + SERIES
│   ├── sgl-kernel-xpu/                      # 2 normalized standalone-root patches (#09 P2P, #15 128-GRF GDN) + SERIES
│   ├── qwen4/                               # Golden Stack v6 Qwen4 unlock + qwen4_exp_int4_ple.py + README.md
│   └── native/                              # hicache_hash_binding_shim.cpp (OpenSSL-3 ABI shim source)
├── scripts/
│   ├── build_main_v9_esimd.sh               # CPU-only Docker BMG AOT builder for all 7 .so extensions + IGC 0-spill audit
│   ├── serve_sglang_main_v9_esimd.sh        # Turnkey main-v9-esimd launcher (TP=1/2/4, DFlash2/NEXTN/none, HiCache L3)
│   ├── bench_sglang_main_v9_esimd_matrix.py # Paired main-v8 vs main-v9-esimd TP=1/2/4 benchmark + raw-outputs harness
│   ├── apply_patches.sh                     # Locale-safe SERIES patch applier for Golden Stack v6
│   ├── build_native_extensions.sh           # Source-only compiler for Golden Stack v6 native extensions
│   ├── lib_b70_sglang_env.sh                # Shared B70 guardrails, Desktop-Card-0 VRAM guard & Triton cache keying
│   ├── serve_sglang_golden_b70.sh           # Golden Stack v6 launcher (MODE=tp1|tp1_long|tp2|tp4|dp2)
│   ├── serve_qwen4_sglang_b70.sh            # Historical Golden Stack v6 Qwen4-35B-A3B launcher
│   ├── quant_qwen4_repack_int4ple_g32.py    # CPU-only INT4-PLE-G32 repacker + SHA-256 auditor
│   └── audit_repo_hygiene.py                # Fail-closed 5-gate anonymity, zero-binary, patch-header & syntax check
├── benchmarks/
│   ├── main_v8_vs_main_v9_esimd/            # Primary paired TP=1/2/4 raw JSON & scorecard (v2.0.0)
│   └── golden_v6_vs_stock_opt0/             # Primary opt-0 vs opt-13 raw JSONs across TP=1/2/4 (v1.0.0)
└── docs/
    ├── PATCH_CATALOG.md                     # Detailed patch & main-v9-esimd ESIMD/SYCL engine catalog
    ├── UPSTREAM_PR_PLAN.md                  # 6-batch upstream PR decomposition
    └── BENCHMARKS_AND_GUARDRAILS.md         # Summary benchmarks (v2.0.0 + Golden v6 + Qwen4 eval) & B70 guardrails
```

---

## Quick Start

### Option A: `main-v9-esimd` (`v2.0.0` Recommended — `Qwen4-35B-A3B` + `DFlash2` + 3-Tier `HiCache` L3)

```bash
# 1. Build the reproducible base container (SGLang main@21648df5 + sglang-kernel-xpu 0.9.0 + NEO 26.44)
docker build -f docker/Dockerfile.main-k090-neo2644 -t sglang-xpu:main-k090-neo2644 .

# 2. Compile all 7 BMG AOT extensions into build/main-v9-esimd/ + verify 68/68 kernels at 0 B GRF spill (CPU-only)
bash scripts/build_main_v9_esimd.sh

# 3a. Serve on 1x B70 (TP=1, DFlash2 b=8, 49K ctx, 22.6–23.9 ms/step, 361.9 tok/s C=4 @ 0.551 J/tok)
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=1 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=49152 MEM_FRAC=0.88 HICACHE=0 MAX_REQS=4 GRAPH_BS="1 2 4" \
EXTRA_SGLANG_ARGS="--max-mamba-cache-size 20" \
bash scripts/serve_sglang_main_v9_esimd.sh

# 3b. Serve on 2x B70 (TP=2, DFlash2 b=8, 131K ctx, 3-tier L1/L2/L3 NVMe HiCache, 15.95–17.40 ms/step)
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=2 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=131072 HICACHE=1 \
bash scripts/serve_sglang_main_v9_esimd.sh

# 3c. Serve on 4x B70 (TP=4, DFlash2 b=8, 131K ctx, 858.4K L1 KV, 13.07–14.25 ms/step, 463.1 tok/s JSON)
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=4 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=131072 MEM_FRAC=0.70 HICACHE=0 \
bash scripts/serve_sglang_main_v9_esimd.sh

# Inspect rendered Docker command & mounts without starting a container (CPU-only)
DRY_RUN=1 TP=4 SPEC=dflash2 bash scripts/serve_sglang_main_v9_esimd.sh
```

*(Note: `ZE_MASK` auto-detects installed Intel GPUs and defaults to the highest `TP` indices — e.g. `0` on a 1x B70 host, `1` / `0,1` on a 2x B70 host, and `3` / `2,3` / `0,1,2,3` on a 4x B70 host — or pass `ZE_MASK=...` explicitly. Every `main-v9-esimd` engine defaults to `1` and can be toggled independently with `B70_SGL_{MOE,QSA,QSA_MQA,GDN,HC}_ESIMD=0|1` and `B70_SGL_FAST_TOPK=0|1`; setting all six to `0` reproduces the exact `main-v8` overlay baseline.)*

### Option B: Golden Stack v6 (`sglang@23abe0e4f` — `Qwen3.8` & Historical `opt-13` Baseline)

```bash
# Step 1a: Golden Stack v6 base (SGLang + sgl-kernel-xpu + BAR2 P2P v0.3.7 + 128-GRF GDN + HiCache shim)
docker build -f docker/Dockerfile.golden-v6 -t sglang-xpu-b70:golden-v6 .

# Step 1b (Optional): Layered Qwen4-35B-A3B + INT4-PLE-G32 over golden-v6
docker build -f docker/Dockerfile.qwen4-v6 -t sglang-xpu-b70:qwen4-v6 .

# Launch Golden Stack v6 (TP=4)
MODE=tp4 bash scripts/serve_sglang_golden_b70.sh
```

---

## Verification & Hygiene Gate

Before staging or pushing changes, run the fail-closed 5-gate auditor (privacy/leak scan, zero-binary check, `SERIES` & patch header check, `py_compile`, `bash -n`):

```bash
python3 scripts/audit_repo_hygiene.py
```

---

## License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
