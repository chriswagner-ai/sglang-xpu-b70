# Intel Arc Pro B70 (`BMG-G31` / Xe2) SGLang-XPU Patch & ESIMD Suite

**License:** Apache-2.0 | **Current Release:** `v2.1.0` (`main-v10-pt216` — SGLang `2027-01-02` post-`v1.0.1` + `PyTorch 2.16.0+xpu` + `Triton 3.9.1` + Six Zero-Spill Intel Xe2 ESIMD/SYCL Engines)

An unofficial, strictly source-only (**zero binaries**, **Apache-2.0**) community engineering patch suite, Intel Xe2 ESIMD/SYCL megakernel fusion pack, reproducible container build recipes, and runtime guardrail kit for running **SGLang** (`Qwen4-35B-A3B` incl. `int4_asym_g32` PLE, `DFlash2`, `HiCache` 3-tier L3 NVMe, hybrid `GatedDeltaNet` + Attention, and `Qwen3.8`) at peak hardware efficiency across **1x, 2x, and 4x Intel Arc Pro B70 (`32 GiB` GDDR6)** GPUs.

---

## Key Capabilities

### 1. `v2.1.0` (`main-v10-pt216` — Recommended) — SGLang `2027-01-02` (`c04e2116`, post-`v1.0.1`) + `PyTorch 2.16.0+xpu` + `Triton 3.9.1` + `icpx 2026.3.1`

Rebases all `36` non-destructive `:ro` overlays (`patches/main-v10-pt216/`) and all `7` C++/ESIMD/SYCL extensions (`patches/main-v9-esimd/src/`, **`68/68` BMG AOT kernels verified at `0 B` GRF spill under `icpx 2026.3.1`**) onto upstream `sglang@c04e2116eb6f` (`+597` commits ahead of `v2.0.0`, post-`v1.0.1`), `torch==2.16.0+xpu`, `triton-xpu==3.9.1`, and `oneAPI 2026.2.0` (`oneCCL 2022.2.1`):

- **16/16 solo `ms/step` wins** vs. `v2.0.0` (`PT 2.14`) across all 4 topologies (`TP=1 dflash2`, `TP=1 none`, `TP=2 dflash2 + HiCache=1`, `TP=4 dflash2`) at **100% bit-exact greedy parity (`12/12` `sha_eq=True`)** and **`0 KiB` DRM/TTM spill**.
- **`+20.5%` to `+27.1%` faster long-context prefill** (`46.1K` `TP=1`: `16.72 -> 13.87 s`; `79.9K` `TP=2`: `19.95 -> 15.91 s`, **`5,022 prefill tok/s`**; `78.0K` `TP=4`: `20.46 -> 16.10 s`, **`4,842 prefill tok/s`**).
- **`+17.2%` higher `TP=1` `C=4` concurrency** (`338.6 -> 396.9 tok/s` @ `0.539 J/tok`), **`294.8 tok/s` Code** & **`476.2 tok/s` JSON** on `TP=4`, and **`236–246 MiB` (`0.23–0.24 GiB`) less VRAM per card** (`+3,456` extra L1 KV tokens on `TP=1`: `57,088 -> 60,544`).
- **5 upstream `PyTorch 2.16.0+xpu` / `SGLang 2027-01-02` compatibility pitfalls fixed out of the box** (documented in full below — including the `oneccl 2022.2.1` / `libfabric 2.6.13` `FI_PROVIDER_PATH` packaging bug).

### 2. `v2.0.0` (`main-v9-esimd` over `main-v8`, Preserved) — Six Zero-Spill Xe2 ESIMD/SYCL Engines (`sglang@21648df5` + `torch 2.14.0+xpu`)

Layered non-destructively via `:ro` overlays (`patches/main-v8/` + `patches/main-v9-esimd/`) and compiled cleanly from source (`scripts/build_main_v9_esimd.sh`) with container-native `icpx 2026.1.1` (`68/68` BMG AOT kernels verified at **`0 B` IGC AOT GRF register spill, `ss_ops = 0`**) and **`0 KiB` DRM/TTM host-RAM VRAM spill (`drm-resident-system = 0 KiB`)** across all `8/8` live server arms:

- **Eliminates `650–770+` kernel launches/step** across `Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32` (`40L`: `30` GDN + `10` QSA + `80` HC sites):
  1. **`B70_SGL_MOE_ESIMD=1`** (`b70_sglang_moe_esimd.cpp`, `10/10` `128`-GRF kernels): Zero-repack, zero-SLM K-inner direct ESIMD INT4 `w13_silu` + zero-atomic `w2_reduce` (`-240` launches/step; `B70_SGL_MOE_MAX_TOKENS=auto` CUTLASS DPAS crossover `12/24/48`; up to `530.5 GB/s`).
  2. **`B70_SGL_QSA_ESIMD=1`** (`b70_sglang_qsa_esimd.cpp`, `14/14` `256`-GRF auto-large-GRF kernels): Collapses `main-v8`'s 5-launch sparse attention chain into `1` ESIMD+`xmx::dpas`+`lsc_load_2d` kernel with fused `round_sigmoid` gate (`-40` launches/step; destroys `main-v8`'s `+3.6 to +9.1 ms/step` deep-context cliff across `TP=4/2/1` — `+3.57 ms` `TP=4` `78.9K`, `+5.35 ms` `TP=2` `80.8K`, `+9.07 ms` `TP=1` `45.6K`, collapsing `TP=1`'s `+9.07 ms` cliff down to `+1.15 ms/step`, up to `25.3x` faster isolated at `64K M=8`).
  3. **`B70_SGL_QSA_MQA_ESIMD=1`** (`b70_sglang_qsa_mqa_esimd.cpp`, `6/6` `128`-GRF kernels): Request-grouped (`rpr=8/4/1`) `xmx::dpas<8,8>` + `lsc_load_2d` QSA indexer scorer (`1` K-read per request, skips `<= 512` & tail `-inf` writes; `13.8x–33.0x` faster at `4K–64K M=8`, `506 GB/s` at `128K`).
  4. **`B70_SGL_GDN_ESIMD=1`** (`b70_gdn_esimd_sgl.cpp`, `14/14` `128`-GRF kernels): Single-kernel zero-spill ESIMD GDN decode/verify + fused SLM `RMSNormGated` + `TP=4 B=1` Split-V4 (`-120..-150` launches/step, `HiCache`/`extra_buffer` strided-pool safe, `505.2 GB/s` at `M=32`).
  5. **`B70_SGL_FAST_TOPK=1`** (`b70_sglang_fast_topk.cpp`, `6/6` `128`-GRF kernels): Zero-spill 2-stage SYCL BF16/FP32 `radix_topk` replacing SGLang's `torch.topk` fallback across all `DFlash2` selector call sites (`3.28x–5.75x` @ `K=16`, `13.04x` @ `K=1`).
  6. **`B70_SGL_HC_ESIMD=1`** (`b70_sglang_hc_esimd.cpp`, `18/18` `128`-GRF kernels): Zero-repack XMX-DPAS ESIMD HyperConnection `GatedResidual.mix` across all `80` replicated sites (`-240..-320` launches/step, `-0.73 to -1.55 ms/step` across all TPs).
  7. **BAR2 P2P `v0.3.8`** (`sgl_xpu_p2p_ar_v3.cpp` + `patches/main-v8/p2p_allreduce_main.py`): Single-kernel 1-hop `TP=2` (chunked up to `32 MiB`) & 2-stage Hypercube Butterfly `TP=4` (`512 KiB` gate) + fused `ResidualAdd + RMSNorm/GemmaRMSNorm` + 3-tier L1/L2/L3 NVMe `HiCache` (`fast_file`).

### 3. Golden Stack v6 (`22` Patches `#01..#19`, `+2,997 / -186` LOC, Preserved)

- Eliminates negative `TP=1 -> TP=4` scaling on `sglang@23abe0e4f` (`80.19 -> 75.24 -> 76.45 tok/s` Stock becomes `129.43 -> 215.75 -> 312.14 tok/s` on `Qwen3.8-27B-GPTQ-Int4 + DFlash2`, **`4.08x` decode speedup** at `0 B` VRAM TTM spill; raw JSONs in [`benchmarks/golden_v6_vs_stock_opt0/`](benchmarks/golden_v6_vs_stock_opt0/README.md)).
- Includes `patches/qwen4/` (`patch_sglang_qwen4_xpu.py`, `qwen4_exp_int4_ple.py`) and CPU repacker `scripts/quant_qwen4_repack_int4ple_g32.py` (`int4_asym_g32` `80 B/row` PLE: `38.15 -> 11.92 GiB`, `0/18` Holm-Bonferroni quality drops across `24,480` responses, up to `1,641.55 tok/s` on `DP=2 x TP=2`).

---

## Verified `v2.0.0` (`PT 2.14`) -> `v2.1.0` (`PT 2.16` + `SGLang 2027-01-02`) Warm-Cache Paired Matrix

**Primary Raw JSON & Full Scorecard:** [`benchmarks/pt214_vs_pt216/`](benchmarks/pt214_vs_pt216/README.md) ([`pt214_vs_pt216_matrix.json`](benchmarks/pt214_vs_pt216/pt214_vs_pt216_matrix.json))  
**Verification:** Both arms run warm Triton caches (`3.8.0` vs. `3.9.1`) with all `6/6` ESIMD/SYCL engines + BAR2 P2P `v0.3.8` active on every rank, **`68/68` BMG AOT kernels at `0 B` GRF spill**, **`0 KiB` DRM/TTM spill (`8/8` arms)**, **`12/12` short rows bit-exact (`sha_eq=True`)**, **`5/5` needles**, **`0` CJK**, **`80/80` raw outputs audited**.

| Topology & Mode | Workload | `v2.0.0` (`PT 2.14`, `21648df5`) | **`v2.1.0` (`PT 2.16`, `c04e2116`)** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`TP=1` `dflash2`** (`1x B70`, `46.1K`) | `gen_short_code` (`ms/step` / `tok/s`) | `23.581 ms` (`175.10`) | **`23.406 ms` (`176.41`)** | `-0.175 ms` (`+0.7%`) |
| | `short_json` (`ms` / `tok/s` / `J/tok`) | `22.673` / `281.17` / `0.807` | **`22.503` / `283.29` / `0.792`** | `-0.170 ms` (`-1.9%` J) |
| | **`46.1K` Cold TTFT / Prefill** | `16.717 s` (`2,758.4 p/s`) | **`13.873 s` (`3,323.8 p/s`)** | **`-2.844 s` (`+20.5%`!)** |
| | **`C=4` Code (`agg tok/s` / `J/tok`)** | `338.6` (`0.634`) | **`396.9` (`0.539`)** | **`+58.3 tok/s` (`+17.2%`!)** |
| | VRAM / L1 KV Capacity | `29.85 GiB` (`57,088` tok) | **`29.62 GiB` (`60,544` tok)** | `-236 MiB` (`+3,456` KV) |
| **`TP=1` `none`** (`1x B70`, `45.6K`) | `gen_short_code` (`ms/step` / `tok/s`) | `13.143 ms` (`76.08`) | **`13.066 ms` (`76.54`)** | `-0.077 ms` (`+0.6%`) |
| | **`45.6K` Cold TTFT / Prefill** | `16.550 s` (`2,752.3 p/s`) | **`13.701 s` (`3,324.6 p/s`)** | **`-2.849 s` (`+20.8%`!)** |
| | `C=4` Code (`agg tok/s` / `J/tok`) | `236.9` (`0.855`) | **`240.2` (`0.846`)** | `+3.3 tok/s` (`+1.4%`) |
| **`TP=2` `dflash2` + `HiCache=1`** (`2x B70`, `80K`) | `gen_short_code` (`ms/step` / `tok/s`) | `17.085 ms` (`214.05`) | **`16.593 ms` (`220.40`)** | **`-0.492 ms` (`+3.0%`)** |
| | `short_json` (`ms` / `tok/s` / `J/tok`) | `15.909` / `400.70` / `1.018` | **`15.739` / `405.06` / `1.001`** | `-0.170 ms` (`+1.1%`) |
| | **`80K` Cold TTFT / Prefill** | `19.949 s` (`4,003.9 p/s`) | **`15.905 s` (`5,021.8 p/s`)** | **`-4.044 s` (`+25.4%`!)** |
| | `C=4` Code (`agg tok/s` / `J/tok`) | `345.2` (`1.178`) | **`352.0` (`1.159`)** | `+6.8 tok/s` (`+2.0%`) |
| **`TP=4` `dflash2`** (`4x B70`, `78K`) | `gen_short_code` (`ms/step` / `tok/s`) | `14.573 ms` (`289.56`) | **`14.313 ms` (`294.83`)** | **`-0.260 ms` (`+1.8%`)** |
| | `short_json` (`ms` / `tok/s` / `J/tok`) | `13.031` / `465.94` / `1.505` | **`12.750` / `476.19` / `1.475`** | **`-0.281 ms` (`+2.2%`)** |
| | **`78K` Cold TTFT / Prefill** | `20.462 s` (`3,809.6 p/s`) | **`16.100 s` (`4,841.7 p/s`)** | **`-4.362 s` (`+27.1%`!)** |
| | `C=4` Code (`agg tok/s` / `J/tok`) | `628.8` (`1.159`) | `621.8` (`1.181`) | `-1.1%` (parity) |

*(Tradeoffs: first-ever `>40K` prefill per TP head count on an empty `Triton 3.9.1` cache pays a one-time `~45–60 s` JIT compile before caching to disk permanently; warm boot is `+4–6 s` on `TP=1/4` and `+26 s` on `TP=2 HiCache=1` due to `UnifiedRadixCache` + 4-pool `HiCacheFastFile` init.)*

---

## `PyTorch 2.16.0+xpu` & `SGLang 2027-01-02` Compatibility Notes (5 Baked-In Fixes)

Upgrading SGLang from pre-v1 (`21648df5`, `torch 2.14.0+xpu`) to `c04e2116` (`2027-01-02`) + `torch 2.16.0+xpu` uncovered **5 real upstream pitfalls** — all fixed out of the box in `docker/Dockerfile.main-20270102-pt216-neo2644`, `patches/main-v10-pt216/`, `scripts/build_main_v10_pt216.sh`, and `scripts/serve_sglang_main_v10_pt216.sh`:

1. **`oneccl 2022.2.1` / `libfabric 2.6.13` Provider-Path Packaging Bug (`TP >= 2` Crash):** `torch 2.16.0+xpu` ships `/opt/venv/lib/libfabric.so.1.32.13` compiled with hardcoded default provider directory `/usr/local/lib/libfabric`, while the wheel places `libtcp-fi.so` & peers in `/opt/venv/lib/libfabric`. Any `TP >= 2` run outside `/usr/local` fails with `RuntimeError: xccl: onecclCommInitRank failed with code 11` (`fi_getinfo error: ret -61, providers 0`). **Fix:** `ENV FI_PROVIDER_PATH=/opt/venv/lib/libfabric` baked into the Dockerfile and launcher.
2. **Rust TreeCore Max-PyTorch Gate (`rust_extensions/torch_build.py:14`):** Hardcodes `_MAX_SUPPORTED_TORCH = (2, 15)` and aborts with `RuntimeError: the Rust TreeCore supports PyTorch 2.11 through 2.15; found 2.16.0+xpu`. **Fix:** Bump `_MAX_SUPPORTED_TORCH = (2, 16)` in Dockerfile before building (compiles & loads cleanly).
3. **`pyproject_xpu.toml` Hard Pin Downgrade:** Hard-pins `torch==2.14.0+xpu`, silently downgrading `2.16.0+xpu` during `uv pip install -e "."`. **Fix:** Relax indented dependency pins (`torch>=2.14.0`) while leaving `[build-system].requires` intact.
4. **Upstream `#62699` Unconditional `torch.cuda.get_device_name(0)` (`qsa/sparse_attn.py:30`):** New prefill precompiler queries CUDA without checking `torch.cuda.is_available()`, crashing on XPU-only hosts. **Fix:** Guarded in `patches/main-v10-pt216/main-v8/qsa_sparse_attn_main.py`.
5. **`icpx 2026.3.1` (`oneAPI 2026.2.0`) Compiler Paths & Deprecated Env:** `build_main_v9_esimd.sh` now resolves `/opt/intel/oneapi/compiler/latest` (supporting both `2026.1` and `2026.2`), preserves `-cl-intel-enable-auto-large-GRF-mode` on `b70_sglang_qsa_esimd` (`68/68` kernels `0 B` GRF spill under `icpx 2026.3.1`), and `serve_sglang_main_v10_pt216.sh` drops `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY` (deprecated & auto-selected in `c04e2116`).

---

## Verified `main-v8 -> main-v9-esimd` Paired Topology Matrix (`TP=1/2/4`, `v2.0.0` Baseline)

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

- **`main-v10-pt216` (`patches/main-v10-pt216/`), `main-v9-esimd` (`patches/main-v9-esimd/`), `main-v8`, Golden Stack v6 (`#01..#19`), & `sgl-kernel-xpu/`:** Strictly **Intel XPU / Xe2 (`BMG-G31`)** ESIMD/SYCL kernels, runtime hooks, and BAR2 P2P optimizations (`no-op` / not needed on CUDA or ROCm).
- **`int4_asym_g32` PLE (`qwen4_exp_int4_ple*.py`):** Uses standard Triton kernels (`XPUGraph` and `CUDAGraph` safe).

---

## Exact Upstream Pins

- **`v2.1.0` (`main-v10-pt216`, `docker/Dockerfile.main-20270102-pt216-neo2644` — Recommended):**
  - `sgl-project/sglang`: `c04e2116eb6ff48b36f9f64b1ba5809806201d23` (`2027-01-02`, post-`v1.0.1`) + Rust TreeCore
  - `sglang-kernel-xpu`: `0.9.0` (SHA-256 verified `abi3` wheel, verified runtime-compatible with `torch 2.16.0+xpu`)
  - Drivers & Compiler: `NEO 26.44.40734.8`, `IGC 2.43.9+23453`, `Level Zero 1.34.0`, `oneAPI 2026.2.0-631` (`icpx 2026.3.1`), `PyTorch 2.16.0+xpu`, `Triton 3.9.1`, `oneCCL 2022.2.1` (`FI_PROVIDER_PATH=/opt/venv/lib/libfabric`)
- **`v2.0.0` (`main-v9-esimd` / `main-v8`, `docker/Dockerfile.main-k090-neo2644`):**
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
│   ├── Dockerfile.main-20270102-pt216-neo2644 # Reproducible SGLang main (c04e2116) + PT 2.16 + Triton 3.9.1 + NEO 26.44
│   ├── Dockerfile.main-k090-neo2644         # Reproducible SGLang main (21648df5) + PT 2.14 + kernel 0.9.0 + NEO 26.44
│   ├── Dockerfile.golden-v6                 # Historical Golden Stack v6 base (Qwen3.8 + hybrid/dense XPU)
│   └── Dockerfile.qwen4-v6                  # Historical layered Qwen4-35B-A3B + INT4-PLE-G32 (FROM golden-v6)
├── patches/
│   ├── main-v10-pt216/                      # 36 rebased Python overlays for sglang@c04e2116 + PT 2.16 (shares src/)
│   ├── main-v9-esimd/                       # 10 Python overlays (PT 2.14) + 7 shared C++/ESIMD/SYCL sources in src/
│   ├── main-v8/                             # 31 base Python overlays for sglang@21648df5 + BAR2 P2P v0.3.8 + HiCache
│   ├── sglang/                              # 20 normalized Golden Stack v6 patches + SERIES
│   ├── sgl-kernel-xpu/                      # 2 normalized standalone-root patches (#09 P2P, #15 128-GRF GDN) + SERIES
│   ├── qwen4/                               # Golden Stack v6 Qwen4 unlock + qwen4_exp_int4_ple.py + README.md
│   └── native/                              # hicache_hash_binding_shim.cpp (OpenSSL-3 ABI shim source)
├── scripts/
│   ├── build_main_v10_pt216.sh              # CPU-only BMG AOT builder for PT 2.16 / icpx 2026.3.1 + IGC 0-spill audit
│   ├── serve_sglang_main_v10_pt216.sh       # Turnkey v2.1.0 launcher (sglang@c04e2116 + PT 2.16 + FI_PROVIDER_PATH)
│   ├── build_main_v9_esimd.sh               # Unified CPU-only BMG AOT builder (compiler/latest, PT 2.14 & PT 2.16)
│   ├── serve_sglang_main_v9_esimd.sh        # Turnkey v2.0.0 launcher (sglang@21648df5 + PT 2.14)
│   ├── bench_sglang_main_v9_esimd_matrix.py # Paired main-v8 vs main-v9-esimd TP=1/2/4 benchmark + raw-outputs harness
│   ├── apply_patches.sh                     # Locale-safe SERIES patch applier for Golden Stack v6
│   ├── build_native_extensions.sh           # Source-only compiler for Golden Stack v6 native extensions
│   ├── lib_b70_sglang_env.sh                # Shared B70 guardrails, Desktop-Card-0 VRAM guard & Triton cache keying
│   ├── serve_sglang_golden_b70.sh           # Golden Stack v6 launcher (MODE=tp1|tp1_long|tp2|tp4|dp2)
│   ├── serve_qwen4_sglang_b70.sh            # Historical Golden Stack v6 Qwen4-35B-A3B launcher
│   ├── quant_qwen4_repack_int4ple_g32.py    # CPU-only INT4-PLE-G32 repacker + SHA-256 auditor
│   └── audit_repo_hygiene.py                # Fail-closed 5-gate anonymity, zero-binary, patch-header & syntax check
├── benchmarks/
│   ├── pt214_vs_pt216/                      # Primary warm-cache paired PT 2.14 vs PT 2.16 raw JSON & scorecard (v2.1.0)
│   ├── main_v8_vs_main_v9_esimd/            # Primary paired main-v8 vs main-v9-esimd TP=1/2/4 raw JSON (v2.0.0)
│   └── golden_v6_vs_stock_opt0/             # Primary opt-0 vs opt-13 raw JSONs across TP=1/2/4 (v1.0.0)
└── docs/
    ├── PATCH_CATALOG.md                     # Detailed patch & main-v10-pt216 / main-v9-esimd ESIMD/SYCL engine catalog
    ├── UPSTREAM_PR_PLAN.md                  # 6-batch upstream PR decomposition
    └── BENCHMARKS_AND_GUARDRAILS.md         # Summary benchmarks (v2.1.0 + v2.0.0 + Golden v6 + Qwen4) & B70 guardrails
```

---

## Quick Start

### Option A: `main-v10-pt216` (`v2.1.0` Recommended — SGLang `2027-01-02` + `PyTorch 2.16.0+xpu` + `Triton 3.9.1` + 6/6 ESIMD)

```bash
# 1. Build the reproducible base container (sglang@c04e2116 + torch 2.16.0+xpu + triton 3.9.1 + oneAPI 2026.2 + NEO 26.44)
docker build -f docker/Dockerfile.main-20270102-pt216-neo2644 -t sglang-xpu:main-20270102-pt216-neo2644 .

# 2. Compile all 7 BMG AOT extensions into build/main-v10-pt216/ + verify 68/68 kernels at 0 B GRF spill (CPU-only)
bash scripts/build_main_v10_pt216.sh

# 3a. Serve on 1x B70 (TP=1, DFlash2 b=8, 49K ctx, 23.4 ms/step Code, 13.87 s 46.1K prefill, 396.9 tok/s C=4)
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=1 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=49152 MEM_FRAC=0.88 HICACHE=0 MAX_REQS=4 GRAPH_BS="1 2 4" \
EXTRA_SGLANG_ARGS="--max-mamba-cache-size 20" \
bash scripts/serve_sglang_main_v10_pt216.sh

# 3b. Serve on 2x B70 (TP=2, DFlash2 b=8, 131K ctx, 3-tier HiCache, 16.59 ms/step Code, 5,022 tok/s 80K prefill)
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=2 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=131072 HICACHE=1 \
bash scripts/serve_sglang_main_v10_pt216.sh

# 3c. Serve on 4x B70 (TP=4, DFlash2 b=8, 131K ctx, 14.31 ms/step Code / 294.8 tok/s, 476.2 tok/s JSON, 621.8 C=4)
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=4 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=131072 MEM_FRAC=0.70 HICACHE=0 \
bash scripts/serve_sglang_main_v10_pt216.sh

# Inspect rendered Docker command & mounts without starting a container (CPU-only)
DRY_RUN=1 TP=4 SPEC=dflash2 bash scripts/serve_sglang_main_v10_pt216.sh
```

### Option B: `main-v9-esimd` (`v2.0.0` Preserved — `sglang@21648df5` + `PyTorch 2.14.0+xpu`)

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

### Option C: Golden Stack v6 (`sglang@23abe0e4f` — `Qwen3.8` & Historical `opt-13` Baseline)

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
