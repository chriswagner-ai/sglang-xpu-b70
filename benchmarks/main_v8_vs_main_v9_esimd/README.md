# Primary Paired Benchmark Scorecard: SGLang-XPU `main-v8` vs. `main-v9-esimd` (`TP=1/2/4`)

Complete raw measurement JSON ([`main_v8_vs_main_v9_esimd_matrix.json`](main_v8_vs_main_v9_esimd_matrix.json)) and exact raw-JSON-computed analysis comparing SGLang-XPU `main-v8` (`0/6` ESIMD engines) against **`main-v9-esimd`** (`6/6` zero-spill Xe2 ESIMD/SYCL engines active on every rank) across four serving topologies (`8` live server arms, `80/80` persisted raw completions audited).

- **Hardware:** `1x / 2x / 4x Intel Arc Pro B70` (`BMG-G31` / Xe2, `32` Xe2 cores/card, `32 GiB` GDDR6 @ `608 GB/s`, `24 MiB` L2, PCIe 5.0 x16).
- **Container & Toolchain:** `sglang-xpu:main-k090-neo2644` (`sglang@21648df5`, `sglang-kernel-xpu==0.9.0`, `Python 3.12.3`, `torch 2.14.0+xpu`, `icpx 2026.1.1`, `NEO 26.44.40734.8`, `IGC 2.43.9`, `Level Zero 1.34.0`).
- **Model:** `Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound` (`PLE_OFFLOAD=pinned`, `TEXT_ONLY=1`, `KV_FP4_QUANT=0`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFLASH_BLOCK_SIZE=8`) or deterministic `SPEC=none`.
- **Reproducibility Harness:** [`../../scripts/bench_sglang_main_v9_esimd_matrix.py`](../../scripts/bench_sglang_main_v9_esimd_matrix.py) + [`../../scripts/serve_sglang_main_v9_esimd.sh`](../../scripts/serve_sglang_main_v9_esimd.sh).

---

## 1. Metric Definitions & Strict Spill Separation

- **Latency Change (`%`):** `(ms_v9 - ms_v8) / ms_v8 * 100` (negative = lower step latency).
- **Step-Rate Gain (`%`):** `(ms_v8 / ms_v9 - 1) * 100` (positive = more decode/verify steps per second; equivalent to `ms_v8 / ms_v9` speedup).
- **Throughput Change (`%`):** `(tps_v9 - tps_v8) / tps_v8 * 100`.
- **Strict Spill Separation:**
  - **Compiler Register Spill (`IGC` AOT):** **`0 B`** across all **`68/68` BMG AOT kernels** (`numGRF=128` on `54/54` MoE/MQA/GDN/TopK/HC kernels and `numGRF=256` auto-large-GRF on `14/14` QSA kernels; `spillMemUsed = 0`, `ss_ops = 0`).
  - **Runtime Host-RAM VRAM Spill (`DRM/TTM`):** **`0 KiB`** across all **`8/8` live server runs** (`drm-resident-system = 0 KiB` verified per-process via `/proc/<pid>/fdinfo`).

---

## 2. Boot, Peak VRAM, KV Pool, DRM Spill & Per-Rank Activation

| Topology | Arm | `boot_s` | Peak VRAM (`GiB`) | KV Pool Tokens | DRM Spill (`spill_kib`) | Verified Active Tracks per Rank |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **`tp1_dflash2`** (`1x B70`, `49K` max, `45.6K` deep) | `main_v8` | `39.8 s` | `{3: 29.91}` | `57,088` | `0 KiB` | Baseline `main-v8` (`torch.topk` fallback) |
| **`tp1_dflash2`** (`1x B70`, `49K` max, `45.6K` deep) | **`main_v9_esimd`** | `39.9 s` | `{3: 29.85}` | `57,088` | **`0 KiB`** | **`6/6` on `PID14`** (`MOE max=12`, `QSA 5->1`, `MQA rpr=8`, `GDN verify/1k_zs`, `FAST_TOPK k=16`, `HC mix_dpas/m1/split_silu`) |
| **`tp1_none`** (`1x B70`, `49K` max, `44.4K` deep) | `main_v8` | `35.8 s` | `{3: 29.66}` | `267,200` | `0 KiB` | Baseline `main-v8` |
| **`tp1_none`** (`1x B70`, `49K` max, `44.4K` deep) | **`main_v9_esimd`** | `35.8 s` | `{3: 29.63}` | `267,200` | **`0 KiB`** | **`5/5` on `PID14`** (`MOE max=12`, `QSA 5->1`, `MQA rpr=1`, `GDN decode`, `HC mix_dpas/m1/split_silu`; `FAST_TOPK` n/a on `SPEC=none`) |
| **`tp2_dflash2_hicache`** (`2x B70`, `131K`, `80.8K` deep) | `main_v8` | `127.4 s` | `{2: 25.47, 3: 24.75}` | `633,536` | `0 KiB` | Baseline `main-v8` (`HiCache=1` L1+L2+L3) |
| **`tp2_dflash2_hicache`** (`2x B70`, `131K`, `80.8K` deep) | **`main_v9_esimd`** | **`78.5 s`** | `{2: 25.48, 3: 24.69}` | `633,536` | **`0 KiB`** | **`6/6` on `TP0` & `TP1`** (`MOE max=24`, `QSA 5->1`, `MQA rpr=8`, `GDN verify/1k_zs`, `FAST_TOPK (21, 124160)`, `HC 3 modes`) |
| **`tp4_dflash2`** (`4x B70`, `131K`, `78.9K` deep) | `main_v8` | `46.2 s` | `{0: 25.95, 1: 22.95, 2: 22.95, 3: 22.93}` | `858,112` | `0 KiB` | Baseline `main-v8` |
| **`tp4_dflash2`** (`4x B70`, `131K`, `78.9K` deep) | **`main_v9_esimd`** | `54.1 s` | `{0: 25.88, 1: 22.89, 2: 22.87, 3: 22.85}` | **`858,432`** | **`0 KiB`** | **`6/6` on `TP0..TP3`** (`MOE max=48`, `QSA 5->1`, `MQA rpr=8`, `GDN verify/1k_zs`, `FAST_TOPK (56, 62080)`, `HC mix_dpas/m1`) |

*(Note: On `dflash2` arms, SGLang logs `"flashinfer is unavailable; the DFlash2 selector falls back to torch.topk..."` unconditionally during model init before `radix_topk` is first invoked; during graph capture, `[B70_SGL_FAST_TOPK] active` fires on every rank, confirming `b70_sglang_fast_topk` intercepts `radix_topk`.)*

---

## 3. Complete Raw-JSON Paired Matrix (`main-v8 -> main-v9-esimd`)

Every cell below is computed directly from [`main_v8_vs_main_v9_esimd_matrix.json`](main_v8_vs_main_v9_esimd_matrix.json).

### 3.1 `tp1_dflash2` (`1x B70`, `SPEC=dflash2`, `DFLASH_BLOCK_SIZE=8`, `45.6K` Deep Context)

| Workload | `main-v8` `ms/step` | `main-v9` `ms/step` | `Delta ms` | Latency Change | Step-Rate Gain | `tok/s` (`v8 -> v9`, `Delta`) | `J/tok` or Power | Notes / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `gen_short_code` (`33 -> 384`) | `33.635` | **`23.624`** | `-10.011` | **`-29.76%`** | **`+42.38%`** (`1.424x`) | `139.23 ->` **`174.78`** (`+25.53%`) | `1.245 ->` **`1.200`** (`-3.6%`) | `acc: 3.683 -> 3.129`, `0` CJK |
| `short_prose` (`54 -> 256`) | `32.202` | **`22.604`** | `-9.598` | **`-29.81%`** | **`+42.46%`** (`1.425x`) | `67.68 ->` **`98.10`** (`+44.94%`) | `2.632 ->` **`2.216`** (`-15.8%`) | `TTFT: 71.5 -> 66.3 ms`, `0` CJK |
| `short_json` (`63 -> 256`) | `32.280` | **`22.678`** | `-9.602` | **`-29.75%`** | **`+42.34%`** (`1.423x`) | `179.54 ->` **`281.11`** (**`+56.58%`**) | `1.029 ->` **`0.805`** (`-21.8%`) | `TTFT: 72.0 -> 66.3 ms`, `0` CJK |
| `long_cold` (`45,550` tok) | `41.215` | **`23.928`** | `-17.287` | **`-41.94%`** | **`+72.25%`** (`1.722x`) | `57.70 ->` **`104.50`** (**`+81.11%`**) | `174.8 -> 173.9 W` | **`5/5` needles**, `TTFT: 16.321 -> 16.696 s` |
| `long_warm` (`45,573` tok) | `41.275` | **`23.757`** | `-17.518` | **`-42.44%`** | **`+73.74%`** (`1.737x`) | `59.98 ->` **`97.58`** (**`+62.68%`**) | `2.984 ->` **`2.250`** (`-24.6%`) | `TTFT: 135.2 -> 121.3 ms` (`-10.3%`) |
| `gen_long_warm`* (`45,553` tok) | `259.030`* | **`236.886`** | `-22.144` | `-8.55%` | `+9.35%` (`1.093x`) | `9.69 ->` **`10.38`** (`+7.12%`) | `27.108 -> 26.167` (`-3.5%`) | `cached=0`, `e2e: 12.693 -> 11.844 s`, `5/5` needles |
| `c4_code` (`C=4`, `1024` out) | `n/a` | `n/a` | `n/a` | `-40.20%` wall | `+67.23%` rate | `216.4 ->` **`361.9`** (**`+67.24%`**) | `0.865 ->` **`0.551`** (**`-36.3%`**) | `wall: 4.732 -> 2.830 s`, `0` CJK |

### 3.2 `tp1_none` (`1x B70`, `SPEC=none` Deterministic `M=1`, `44.4K` Deep Context)

| Workload | `main-v8` `ms/step` | `main-v9` `ms/step` | `Delta ms` | Latency Change | Step-Rate Gain | `tok/s` (`v8 -> v9`, `Delta`) | `J/tok` or Power | Notes / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `gen_short_code` (`33 -> 384`) | `17.644` | **`13.136`** | `-4.508` | **`-25.55%`** | **`+34.32%`** (`1.343x`) | `56.68 ->` **`76.13`** (`+34.32%`) | `2.935 ->` **`2.418`** (`-17.6%`) | Exact `384` steps, `0` CJK |
| `short_prose` (`54 -> 256`) | `17.459` | **`12.969`** | `-4.490` | **`-25.72%`** | **`+34.62%`** (`1.346x`) | `57.28 ->` **`77.11`** (`+34.63%`) | `2.940 ->` **`2.441`** (`-17.0%`) | `TTFT: 68.6 -> 64.4 ms`, `0` CJK |
| `short_json` (`63 -> 256`) | `17.469` | **`12.968`** | `-4.501` | **`-25.77%`** | **`+34.71%`** (`1.347x`) | `57.24 ->` **`77.11`** (`+34.71%`) | `2.952 ->` **`2.448`** (`-17.1%`) | `TTFT: 69.3 -> 63.5 ms`, `0` CJK |
| `long_cold` (`44,428` tok) | `18.910` | **`13.225`** | `-5.685` | **`-30.06%`** | **`+42.99%`** (`1.430x`) | `53.20 ->` **`75.60`** (`+42.11%`) | `173.2 -> 175.5 W` | **`5/5` needles**, `TTFT: 16.137 -> 16.159 s` |
| `long_warm` (`44,451` tok) | `18.791` | **`13.279`** | `-5.512` | **`-29.33%`** | **`+41.51%`** (`1.415x`) | `53.22 ->` **`75.63`** (`+42.12%`) | `3.196 ->` **`2.488`** (`-22.2%`) | `TTFT: 84.4 -> 72.4 ms` (`-14.2%`) |
| `gen_long_warm`* (`44,431` tok) | `69.325`* | `96.480`* | `n/a`* | `n/a`* | `n/a`* | `e2e: 14.281 ->` **`12.060 s`** (`-15.6%`)* | `n/a`* | `cached=0` (`comp: 206 vs 125` EOS; `5/5` needles; §5.3) |
| `c4_code` (`C=4`, `1024` out) | `n/a` | `n/a` | `n/a` | `-27.81%` wall | `+38.52%` rate | `169.4 ->` **`234.7`** (**`+38.55%`**) | `1.049 ->` **`0.861`** (`-17.9%`) | `wall: 6.044 -> 4.363 s`, `0` CJK |

### 3.3 `tp2_dflash2_hicache` (`2x B70`, `HICACHE=1` 3-Tier L3 NVMe, `SPEC=dflash2`, `80.8K` Deep Context)

| Workload | `main-v8` `ms/step` | `main-v9` `ms/step` | `Delta ms` | Latency Change | Step-Rate Gain | `tok/s` (`v8 -> v9`, `Delta`) | `J/tok` or Power | Notes / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `gen_short_code` (`33 -> 384`) | `25.186` | **`16.757`** | `-8.429` | **`-33.47%`** | **`+50.30%`** (`1.503x`) | `169.41 ->` **`218.25`** (`+28.83%`) | `1.797 ->` **`1.638`** (`-8.8%`) | `acc: 3.267 -> 2.657`, `0` CJK |
| `short_prose` (`54 -> 256`) | `23.515` | **`15.960`** | `-7.555` | **`-32.13%`** | **`+47.34%`** (`1.473x`) | `86.07 ->` **`141.39`** (**`+64.28%`**) | `3.758 ->` **`2.682`** (`-28.6%`) | `TTFT: 93.8 -> 85.8 ms`, `0` CJK |
| `short_json` (`63 -> 256`) | `23.565` | **`15.948`** | `-7.617` | **`-32.32%`** | **`+47.76%`** (`1.478x`) | `240.47 ->` **`399.73`** (**`+66.23%`**) | `1.399 ->` **`1.023`** (`-26.9%`) | `TTFT: 82.5 -> 88.1 ms`, `0` CJK |
| `long_cold`* (`80,833` tok) | `28.780` | **`17.404`** | `-11.376` | **`-39.53%`** | **`+65.36%`** (`1.654x`) | `88.60 ->` **`140.80`** (**`+58.92%`**) | `279.1 -> 335.6 W`* | **`5/5` needles** (`100%` exact text match); L3 hit note §5.1 |
| `long_warm` (`80,856` tok) | `28.865` | **`17.218`** | `-11.647` | **`-40.35%`** | **`+67.64%`** (`1.676x`) | `91.07 ->` **`162.75`** (**`+78.70%`**) | `3.873 ->` **`3.433`** (`-11.4%`) | `TTFT: 1,388.9 -> 681.4 ms` (**`-50.9%`**) |
| `gen_long_warm`* (`80,836` tok) | `35.000`* | `260.414`* | `n/a`* | `n/a`* | `n/a`* | `cached: 80,832 (v8) vs 0 (v9)`* | `n/a`* | **`5/5` needles**; L3 order asymmetry (§5.1 & §5.3) |
| `c4_code` (`C=4`, `1024` out) | `n/a` | `n/a` | `n/a` | `-32.47%` wall | `+48.07%` rate | `228.2 ->` **`337.9`** (**`+48.07%`**) | `1.416 ->` **`1.187`** (`-16.2%`) | `wall: 4.488 -> 3.031 s`, `0` CJK |

### 3.4 `tp4_dflash2` (`4x B70`, `SPEC=dflash2`, `DFLASH_BLOCK_SIZE=8`, `78.9K` Deep Context)

| Workload | `main-v8` `ms/step` | `main-v9` `ms/step` | `Delta ms` | Latency Change | Step-Rate Gain | `tok/s` (`v8 -> v9`, `Delta`) | `J/tok` or Power | Notes / Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| `gen_short_code` (`33 -> 384`) | `20.725` | **`15.403`** | `-5.322` | **`-25.68%`** | **`+34.55%`** (`1.346x`) | `220.57 ->` **`273.97`** (`+24.21%`) | `2.570 ->` **`2.051`** (`-20.2%`) | `acc: 3.571 -> 3.220`, `0` CJK |
| `short_prose` (`54 -> 256`) | `19.331` | **`13.067`** | `-6.264` | **`-32.40%`** | **`+47.94%`** (`1.479x`) | `105.53 ->` **`153.66`** (**`+45.61%`**) | `5.651 ->` **`4.204`** (`-25.6%`) | `TTFT: 81.3 -> 79.5 ms`, `0` CJK |
| `short_json` (`63 -> 256`) | `19.293` | **`13.109`** | `-6.184` | **`-32.05%`** | **`+47.17%`** (`1.472x`) | `314.69 ->` **`463.13`** (**`+47.17%`**) | `2.027 ->` **`1.511`** (`-25.5%`) | **`537/537` bit-exact text match (`43` steps)** |
| `long_cold`* (`78,911` tok) | `22.899` | **`14.246`** | `-8.653` | **`-37.79%`** | **`+60.74%`** (`1.607x`) | `117.90 ->` **`151.60`** (`+28.58%`) | `623.9 -> 246.1 W`* | **`5/5` needles**; 1-time Triton JIT on TTFT (§5.2) |
| `long_warm` (`78,934` tok) | `22.766` | **`14.246`** | `-8.520` | **`-37.42%`** | **`+59.81%`** (`1.598x`) | `100.91 ->` **`180.81`** (**`+79.17%`**) | `6.194 ->` **`3.638`** (**`-41.3%`**) | `TTFT: 120.3 -> 132.0 ms`, `0` CJK |
| `gen_long_warm`* (`78,914` tok) | `306.249` | **`284.111`** | `-22.138` | `-7.23%` | `+7.79%` (`1.078x`) | `8.41 ->` **`8.62`** (`+2.50%`) | `108.503 -> 106.122` (`-2.2%`) | `cached=0`: **`e2e: 14.394 -> 13.921 s` (`-0.472 s` faster `78.9K` prefill+decode)** |
| `c4_code` (`C=4`, `1024` out) | `n/a` | `n/a` | `n/a` | `-29.22%` wall | `+41.28%` rate | `367.5 ->` **`519.2`** (**`+41.28%`**) | `1.731 ->` **`1.319`** (`-23.8%`) | `wall: 2.786 -> 1.972 s`, `0` CJK |

---

## 4. Microbenchmark-to-E2E Physics Closure & `80/80` Raw-String Verification

- **Microbenchmark-to-E2E Closure:** Summing isolated Cold-L2 `XPUGraph` component deltas (`S1 + S2 + S3 + S4A + S5A + S5C`) matches live full-server steady-state decode reductions tightly across every topology:
  - `tp1_none` short (`M=1`): `-3.63 ms` isolated -> **`-4.49 to -4.51 ms` live** (`124%` realization, super-additive due to eliminating `~720` Level Zero host-dispatch submissions/step).
  - `tp1_none` deep (`44.4K`, `M=1`): `-4.80 ms` isolated -> **`-5.51 to -5.69 ms` live** (`115%–118%`).
  - `tp1_dflash2` deep (`45.6K`, `M=8`): `-13.1 to -17.9 ms` (`40.5K..64K`) -> **`-17.29 to -17.52 ms` live** (collapsing `main-v8`'s `+9.07 ms/step` cliff down to `+1.15 ms/step`!).
  - `tp2_dflash2_hicache` deep (`80.8K`, `M=8`): `-11.21 ms` (`@ 64K`) -> **`-11.38 to -11.65 ms` live**.
  - `tp4_dflash2` deep (`78.9K`, `M=8`): `-8.41 ms` (`@ 64K`) -> **`-8.52 to -8.65 ms` live**.
- **`80/80` Raw-String & Semantic Verification (`4` topologies x `2` arms x `10` completions):**
  - All `80/80` raw completions were audited offline from the benchmark harness's `.jsonl` sidecar (`main_v8_vs_main_v9_esimd_raw_outputs.jsonl`, omitted from Git to keep the repository lean) both programmatically and by direct inspection: **`0`** `\ufffd` replacement chars, **`0`** null bytes, **`0`** CJK characters or unexpected cross-script bleeds, **`0`** repetition loops, clean JSON/Python syntax up to the `max_tokens` truncation boundary across all `short_json`, `gen_short_code`, and `32/32` `c4_code` outputs, and **`5/5` exact verbatim passkeys** across all `16/16` deep retrieval tests (`8/8` `long_cold` + `8/8` `gen_long_warm`), including `100%` bit-exact full-completion matches on `tp2_dflash2_hicache | long_cold` (`80,833` prompt tokens) and `tp4_dflash2 | short_json` (`537/537` chars).

---

## 5. Transparent Harness Disclosures (Mandatory Reading)

1. **Shared L3 NVMe `HiCache` Order Effect on `tp2_dflash2_hicache` (`long_cold` & `gen_long_warm` TTFT Only):**
   - `main-v9-esimd` ran first and populated the shared persistent host L3 NVMe `HiCache` directory (`TTFT = 20.234 s` for `80,833` prompt tokens at `3,995.0 tok/s`). When `main-v8` ran second with the identical cold nonce, it hit the L3 NVMe cache (`0.609 s` TTFT = `132,716.5 tok/s` L3 DMA restore, and `cached_tokens = 80,832` on `gen_long_warm`).
   - Post-TTFT steady-state decode (`ms_step_sse`) is measured strictly after first-token arrival and is completely unconfounded: **`28.780 -> 17.404 ms/step` (`-39.53%`)** on `long_cold` and **`28.865 -> 17.218 ms/step` (`-40.35%`)** on `long_warm` (where both arms hit cache and `main-v9-esimd` also halved `TTFT` from `1,388.9 -> 681.4 ms`, `-50.9%`).
2. **One-Time `TP=4` Triton Chunk-Prefill JIT Compile on `tp4_dflash2` `long_cold`:**
   - During `main-v9-esimd`'s first `78,911`-token prefill on `tp4_dflash2`, SGLang triggered a one-time uncached `TP=4` Triton chunk-prefill compile (`TTFT = 72.629 s` at `246.1 W` total 4-card idle power, vs `623.9 W` active compute on `main-v8`).
   - Immediately afterward on the exact same `tp4_dflash2` server with warm Triton cache, `gen_long_warm` (`cached_tokens = 0` on both arms, full `78,914`-token cold prefill + `~120` decode tokens at `914.6 W` active compute) finished in **`13.921 s` (`main-v9-esimd`) vs `14.394 s` (`main-v8`) — `-0.472 s` faster** with zero prefill regression.
3. **`gen_long_warm` `/generate` Prefix & `tp1_none` Wall-Clock Accounting:**
   - `long_cold`/`long_warm` hit `/v1/chat/completions` (prepending Qwen4's Jinja system header), whereas `gen_long_warm` sends raw `<|im_start|>user\n...` to `/generate`, causing a RadixCache prefix miss (`cached_tokens = 0`, except `tp2` `main-v8`'s L3 hit) and folding full `44.4K–78.9K` prefill into `e2e_s`. On `tp1_none`, `main-v9-esimd` finished **`2.221 s` faster in wall-clock time (`14.281 -> 12.060 s`, `-15.6%`)** and hit natural EOS cleanly at `125` tokens vs `main-v8`'s `206` tokens (making amortized `e2e_s / completion_tokens` appear higher solely due to fewer output tokens amortizing the `~10.4 s` prefill).
