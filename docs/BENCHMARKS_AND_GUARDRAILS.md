# Verified Benchmarks & Intel Arc Pro B70 Runtime Guardrails

All measurements below were collected on `4x Intel Arc Pro B70` (`BMG-G31` / Xe2, `32 GiB` GDDR6 per card, PCIe 5.0 x16) with **`0 B` VRAM TTM spill** verified via `/sys/fs/cgroup/dmem.current` and per-process fdinfo.

---

## 1. Golden Stack v6 (`22` Patches) vs. Zero-Patch Stock (`0` Patches)

**Model:** `Qwen3.8-27B-GPTQ-Int4` + `DFlash2` (`block_size=8`, enabled on **both** Zero-Patch Stock and Golden Stack v6) | **Stack:** `sglang@23abe0e4f` + `sgl-kernel-xpu@65f1e78d`, `NEO 26.40.40196.8`, `IGC 2.42.6`, `Level Zero 1.34.0`.  
**Primary Per-Run JSONs (`TP=1/2/4`, incl. boot `server_args`):** [`../benchmarks/golden_v6_vs_stock_opt0/`](../benchmarks/golden_v6_vs_stock_opt0/README.md) ([`stock_opt0_tp4.json`](../benchmarks/golden_v6_vs_stock_opt0/stock_opt0_tp4.json) vs. [`golden_v6_opt13_tp4.json`](../benchmarks/golden_v6_vs_stock_opt0/golden_v6_opt13_tp4.json)).

| Topology | Metric | Zero-Patch Stock (`0` Patches) | Golden Stack v6 (`22` Patches) | Gain |
| :---: | :--- | :---: | :---: | :---: |
| **`TP=4`** | `C=1` Steady Decode (`J/tok`) | `76.45 tok/s` (`6.91 J/tok`) | **`312.14 tok/s`** (`2.73 J/tok`) | **`4.08x`** (`-60.5%` J/tok) |
| **`TP=4`** | Solo JSON (`T=0.0`) / Python (`T=0.2`) | `111.9` / `84.6 tok/s` | **`404.6` / `312.1 tok/s`** | **`3.62x` / `3.69x`** |
| **`TP=4`** | Peak `C=32` (`J/tok`) | `1,353.5 tok/s` (`0.684 J/tok`) | **`1,773.3 tok/s`** (`0.648 J/tok`) | **`+31.0%`** |
| **`TP=4`** | Cold `32K` Decode / Warm `32K` TTFT | `46.35 tok/s` / `7,342.5 ms` | **`155.29 tok/s`** / **`126 ms`** | **`3.35x`** / **`58.3x`** |
| **`TP=4`** | Extended `64K` / `128K` Decode (`8/8` MRCR) | `N/A` (64K ctx cap) | **`157.2` / `131.0 tok/s`** (`488K–509K` KV) | Unlocked |
| **`TP=2`** | `C=1` / Peak `C=16` (`J/tok`) | `75.24` / `760.9 tok/s` | **`215.75` / `874.6 tok/s`** (`0.658 J/tok`) | **`2.87x`** / **`+14.9%`** |
| **`TP=2`** | Spill-Free BF16 KV / `120K` Decode | `60,711` / `N/A` | **`153,344`** / **`79.4 tok/s`** | **`2.53x`** KV |
| **`TP=2`** | `64K` L3 NVMe HiCache Reload (cold container restart) | `36,761.3 ms` cold | **`830.1 ms`** (`77,840.5 tok/s`) | **`44.3x`** |
| **`TP=1`** | `C=1` / Peak `C=4` (`J/tok`) | `80.19` / `251.8 tok/s` (`1.13 J/t`) | **`129.43` / `334.2 tok/s`** (`0.977 J/t`) | **`1.61x`** / **`+32.7%`** |
| **`TP=1`** | Spill-Free KV (`BF16` / `FP8`) & `32K`/`64K` Decode | `12,957` / `N/A` | **`35,328`** (`79.8 tok/s` `32K`) / **`133.0K`** (`47.0 tok/s` `64K`) | **`2.73x–10.26x`** KV |

**Key Finding:** Unpatched Stock had **negative multi-GPU scaling** at `C=1` (`80.19 -> 75.24 -> 76.45 tok/s`) due to eager launch gaps (`urEnqueueUSMMemcpy` `175.16 ms`) and `oneCCL` AllReduce overhead. Golden Stack v6 + BAR2 P2P turns this into `129.43 -> 215.75 -> 312.14 tok/s` (`4.08x` vs Stock `TP=4`) with `99.91%` GPU saturation.

---

## 2. Qwen4-35B-A3B Scientific Eval & `INT4-PLE-G32` Champions

### Uniform `TP=4` Quality Evaluation (`24,480` Responses, `TEXT_ONLY=1`, `temp=0.0`)

`INT4-PLE-G32` (`35.21 GiB`, `3.01x` compression vs. `105.84 GiB` `BF16 Base`, `11.92 GiB` PLE) achieved **`0/18` statistically significant degradations** (Holm-Bonferroni corrected across all `18` McNemar tests at `alpha=0.05`; `563/563` statistical assertions independently verified across all `24,480` per-item traces with `0.00` drift, `0 / 5,978` calibration-prompt overlaps):

| Benchmark (`N`, Thinking) | `BF16 Base` (`105.84 GiB`) | `INT4 + BF16-PLE` (`61.44 GiB`) | `INT4 + FP8-PLE` (`42.37 GiB`) | `INT4-PLE-G32` (`35.21 GiB`, `3.01x`) |
| :--- | :---: | :---: | :---: | :---: |
| **Coding (`542`, OFF: `HE+` + `MBPP+`)** | `79.70%` (`HE+ 88.41%`) | `80.26%` (`HE+ 87.80%`) | `80.07%` (`HE+ 89.02%`) | **`81.00%`** (`HE+ 90.24%`) |
| **`MATH-500` (`500`, Thinking ON, `8192`)** | `90.00%` | `91.00%` | `91.00%` | **`90.20%`** (`2/500` loops, parity) |
| **`IFEval` Prompt-Strict (`541`, OFF)** | `78.93%` (`Inst 85.61%`) | `78.00%` (`Inst 84.41%`) | `78.37%` (`Inst 85.25%`) | **`78.37%`** (`Inst 85.13%`) |
| **`Global-MMLU DE` (`2,000` unbiased + `500` `CS`)** | `73.90%` / `75.00%` | `73.75%` / `76.20%` | `73.40%` / `75.40%` | **`74.40%`** / **`75.00%`** |
| **Agentic / Safety / `30.6K` MRCR Gate (`42`)** | `36/42` (`85.71%`) | `36/42` (`85.71%`) | `38/42` (`90.48%`) | **`37/42` (`88.10%`, `0/42` reg., `32/32` MRCR)** |
| **`TriviaQA` EN Containment (`2,000`, OFF)** | **`76.60%`** (`EM 62.40%`) | `75.50%` (`EM 63.00%`) | `75.05%` (`EM 63.10%`) | `75.10%` (`EM 63.20%`, `p_holm=0.353` ns) |

- **GPU-Resident vs. Host-Pinned `INT4-PLE-G32` Parity (`N=200` stratified slice, `TP=4`):** `78.50%` (`PLE=gpu`) vs. `76.50%` (`PLE=pinned` Run 1, `p=0.481`) vs. `77.50%` (`BF16 Base`, `p=0.824`), `23/25` (`0:0`) exact parity on `MATH-500`.

### Single-Run `INT4-PLE-G32` Speed & Energy Champions (`P2P v0.3.7` `512 KiB` Gate)

| Regime | Topology & Stack | PLE Placement | E2E / Peak (`tok/s`) | Per-Stream (`1000 / TPOT`) | BF16 KV | Energy (`J/tok`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **1x B70 Multi-Stream** | `TP=1` `nospec` (`C=16`) | Host DDR5 (`11.9 GiB`) | **`385.26`** / `413.5` | `24.8 t/s/u` (`40.3 ms`) | `207.5K` | `0.491 J/tok` |
| **4x B70 Interactive SLA** | `TP=4` `DFlash2 b=4` (`C=64`) | **GPU VRAM (`2.98 GiB/c`, `0` Host-PLE)** | **`1,467.36`** / `1,857.4` | **`28.4 t/s/u` (`35.2 ms`)** | `443.4K` | `0.553 J/tok` |
| **4x B70 Bulk (`0` Host-PLE)** | `TP=4` `nospec` (`C=128`, `MEM_FRAC=0.65`) | **GPU VRAM (`2.98 GiB/c`, `0` Host-PLE)** | **`1,613.77`** / `1,917.59` | `13.4 t/s/u` (`74.9 ms`) | `609.7K` | `0.445 J/tok` |
| **4x B70 Fleet & Max KV** | **`DP=2 x TP=2` `nospec` (`C=96`)** | Host DDR5 (`2x 11.9 GiB`) | **`1,641.55`** / `1,794.4` | `17.7 t/s/u` (`56.4 ms`) | **`1,126.5K`** | **`0.431 J/tok`** |

*(Reference Qwen4 `BF16 Base` `TP=4` `C=32`: `818.9 tok/s`, `169.3K` KV, `64.68 GiB` steady / `75.24 GiB` peak host RAM, `0.810 J/tok`. Note: `FP8-PLE` `TP=4` GPU-VRAM `DFlash2 b=8` previously hit `C=1` `133.50 tok/s` code and `C=32` `883.84 tok/s` E2E / `1,063.62` Peak at `368K` KV.)*

---

## 3. Essential Intel Arc Pro B70 (`Xe2`) Runtime Guardrails

1. **Loopback Pinning (`Gotcha #26`):** Always export `FI_PROVIDER=tcp FI_TCP_IFACE=lo GLOO_SOCKET_IFNAME=lo` so unrelated Docker bridges never stall `oneCCL` / `torch.distributed` initialization.
2. **Single-Card `TP=1` Rule (`Gotcha #20`):** Never pass `CCL_*` environment variables when `TP=1`.
3. **Host Pinned Memory Lock:** Always pass `--ulimit memlock=-1:-1 --shm-size=32g --cap-add=SYS_PTRACE --ipc=host` to `docker run` when using BAR2 P2P or pinned host PLE (`11.92–38.15 GiB`).
4. **SYCL / Level Zero Flags:** Keep `SGL_KERNEL_ARCH=_xe20 SYCL_UR_USE_LEVEL_ZERO_V2=1 SYCL_CACHE_PERSISTENT=0 UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1` and persist Triton/Inductor caches keyed by image + NEO + IGC version (`scripts/lib_b70_sglang_env.sh`).
5. **Desktop Card-0 Headroom:** When Card 0 drives a display, deduct active desktop VRAM + `0.85 GiB` reserve via `b70_resolve_safe_mem_frac()` (`dmem.current`) to guarantee `0 B` TTM spill.
6. **P2P Byte Threshold (`v0.3.7`):** Default `B70_P2P_MAX_BYTES_TP4=524288` (`512 KiB`) routes small decode/verify payloads over BAR2 P2P + fused RMSNorm while letting `oneCCL` handle `>= 1 MiB` prefill tensors.
7. **3-Tier `HiCache` Scope (`Qwen3.8` vs. `Qwen4` on `sglang@23abe0e4f`):** Full L1 GDDR6 -> L2 DDR5 -> L3 NVMe `HiCache` (`HICACHE=1`, `830.1 ms` cold-restart reload) is validated for `Qwen3.8` on Golden Stack v6 (`serve_sglang_golden_b70.sh`). On this pre-v1.0 SGLang pin, `Qwen4` does not support L3 NVMe `HiCache` (and `int4_asym_g32` rejects `enable_hi_engram`) — keep `HICACHE=0` in `serve_qwen4_sglang_b70.sh`.
