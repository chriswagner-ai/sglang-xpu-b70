# Paired Warm-Cache Matrix: `v2.0.0` (`PT 2.14`) vs. `v2.1.0` (`PT 2.16` + `SGLang 2027-01-02`)

**Primary Raw Scorecard:** [`pt214_vs_pt216_matrix.json`](pt214_vs_pt216_matrix.json)  
**Model:** `Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound` (`PLE_OFFLOAD=pinned`) + `DFlash2` (`b=8`) / `SPEC=none`  
**Hardware:** `1x / 2x / 4x Intel Arc Pro B70` (`BMG-G31` / Xe2, `32 GiB` GDDR6, PCIe 5.0 x16), `NEO 26.44.40734.8`, `IGC 2.43.9`, `Level Zero 1.34.0`.

## Arms Compared (Both Warm Triton Cache, All 6/6 ESIMD/SYCL + BAR2 P2P v0.3.8 Active)

- **`pt214_v9` (`v2.0.0`):** `sglang-xpu:main-k090-neo2644` (`sglang@21648df5a956`, `torch 2.14.0+xpu`, `triton-xpu 3.8.0`, `oneAPI 2026.1.3` / `icpx 2026.1.1`, `oneccl 2022.1.1`, `sglang-kernel-xpu 0.9.0`).
- **`pt216_v10` (`v2.1.0`):** `sglang-xpu:main-20270102-pt216-neo2644` (`sglang@c04e2116eb6f`, `torch 2.16.0+xpu`, `triton-xpu 3.9.1`, `oneAPI 2026.2.0-631` / `icpx 2026.3.1`, `oneccl 2022.2.1` + `FI_PROVIDER_PATH=/opt/venv/lib/libfabric`, `sglang-kernel-xpu 0.9.0`).

## Verification Gates

- **Compiler GRF Spill:** `0 B` IGC AOT GRF register spill (`68/68` BMG AOT kernels `bad=0`, `ss_ops=0`) under both `icpx 2026.1.1` and `icpx 2026.3.1`.
- **Runtime DRM/TTM Spill:** **`0 KiB`** (`drm-resident-system = 0 KiB`) across all `8/8` live server runs.
- **Bit-Exact Greedy Parity & Raw-Output Audit:** **`12/12` short-context rows bit-exact (`sha_eq=True`)** between `PT 2.14` and `PT 2.16`; **`80/80` raw completions audited**: `0` empty, `0` CJK, `0` Cyrillic, **`5/5` verbatim passkey needles on all `8/8` runs**.

## Full Paired Warm-Cache Results

| Topology & Mode | Workload | `PT 2.14` (`v2.0.0`) | **`PT 2.16` (`v2.1.0`)** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **`TP=1` `dflash2`** (`1x B70`, `46.1K`) | `gen_short_code` (`ms/step` / `tok/s`) | `23.581 ms` (`175.10`) | **`23.406 ms` (`176.41`)** | `-0.175 ms` (`+0.7%`) |
| | `short_prose` (`ms` / `tok/s` / `J/tok`) | `22.584` / `98.18` / `2.221` | **`22.440` / `98.81` / `2.182`** | `-0.144 ms` (`-1.8%` J) |
| | `short_json` (`ms` / `tok/s` / `J/tok`) | `22.673` / `281.17` / `0.807` | **`22.503` / `283.29` / `0.792`** | `-0.170 ms` (`-1.9%` J) |
| | **`long_cold` `46.1K` TTFT / Prefill** | `16.717 s` (`2,758.4 p/s`) | **`13.873 s` (`3,323.8 p/s`)** | **`-2.844 s` (`+20.5%`!)** |
| | `long_warm` (`ms` / `tok/s` / TTFT) | `23.849` / `111.38` / `0.084 s` | **`23.680` / `114.56` / `0.081 s`** | `-0.169 ms` (`+2.9%`) |
| | **`c4_code` (`agg tok/s` / `J/tok`)** | `338.6` (`0.634`) | **`396.9` (`0.539`)** | **`+58.3 tok/s` (`+17.2%`!)** |
| | VRAM / L1 KV Capacity | `29.85 GiB` (`57,088` tok) | **`29.62 GiB` (`60,544` tok)** | `-236 MiB` (`+3,456` KV) |
| **`TP=1` `none`** (`1x B70`, `M=1`, `45.6K`) | `gen_short_code` (`ms/step` / `tok/s`) | `13.143 ms` (`76.08`) | **`13.066 ms` (`76.54`)** | `-0.077 ms` (`+0.6%`) |
| | `short_prose` / `short_json` (`tok/s`) | `77.11` / `77.10` | **`77.46` / `77.45`** | `+0.5%` |
| | **`long_cold` `45.6K` TTFT / Prefill** | `16.550 s` (`2,752.3 p/s`) | **`13.701 s` (`3,324.6 p/s`)** | **`-2.849 s` (`+20.8%`!)** |
| | `long_warm` (`ms` / `tok/s`) | `13.325` / `75.71` | **`13.157` / `76.00`** | `-0.168 ms` |
| | `c4_code` (`agg tok/s` / `J/tok`) | `236.9` (`0.855`) | **`240.2` (`0.846`)** | `+3.3 tok/s` (`+1.4%`) |
| **`TP=2` `dflash2` + `HiCache=1`** (`2x B70`, `79.9K`) | `gen_short_code` (`ms/step` / `tok/s`) | `17.085 ms` (`214.05`) | **`16.593 ms` (`220.40`)** | **`-0.492 ms` (`+3.0%`)** |
| | `short_prose` (`ms` / `tok/s`) | `15.938` / `141.59` | **`15.696` / `143.77`** | `-0.242 ms` (`+1.5%`) |
| | `short_json` (`ms` / `tok/s` / `J/tok`) | `15.909` / `400.70` / `1.018` | **`15.739` / `405.06` / `1.001`** | `-0.170 ms` (`+1.1%`) |
| | **`long_cold` `79.9K` TTFT / Prefill** | `19.949 s` (`4,003.9 p/s`) | **`15.905 s` (`5,021.8 p/s`)** | **`-4.044 s` (`+25.4%`!)** |
| | `long_warm` (`ms` / `tok/s` / TTFT)* | `17.156` / `170.85` / `0.537 s` | **`16.942`** / `158.44` / **`0.446 s`** | `-0.214 ms` (`-16.9%` TTFT) |
| | `c4_code` (`agg tok/s` / `J/tok`) | `345.2` (`1.178`) | **`352.0` (`1.159`)** | `+6.8 tok/s` (`+2.0%`) |
| | VRAM (Cards 2 / 3) | `25.43 / 24.69 GiB` | **`25.19 / 24.46 GiB`** | `-246 / -236 MiB` |
| **`TP=4` `dflash2`** (`4x B70`, `78.0K`) | `gen_short_code` (`ms/step` / `tok/s`) | `14.573 ms` (`289.56`) | **`14.313 ms` (`294.83`)** | **`-0.260 ms` (`+1.8%`)** |
| | `short_prose` (`ms` / `tok/s`) | `12.982` / `154.67` | **`12.813` / `156.71`** | `-0.169 ms` (`+1.3%`) |
| | `short_json` (`ms` / `tok/s` / `J/tok`) | `13.031` / `465.94` / `1.505` | **`12.750` / `476.19` / `1.475`** | **`-0.281 ms` (`+2.2%`)** |
| | **`long_cold` `78.0K` TTFT / Prefill** | `20.462 s` (`3,809.6 p/s`) | **`16.100 s` (`4,841.7 p/s`)** | **`-4.362 s` (`+27.1%`!)** |
| | `long_warm` (`ms` / `tok/s` / TTFT)* | `14.090` / `159.38` / `0.116 s` | **`13.961`** / `141.59` / **`0.110 s`** | `-0.129 ms` |
| | `c4_code` (`agg tok/s` / `J/tok`) | `628.8` (`1.159`) | `621.8` (`1.181`) | `-1.1%` (parity) |
| | VRAM (Cards 0..3) | `26.04 / 22.53 / 22.53 / 22.51` | **`25.81 / 22.30 / 22.30 / 22.28`** | `-236 MiB/card` (`-0.23 GiB`) |

## Transparent Disclosures & Tradeoffs

1. **One-time cold `Triton 3.9.1` JIT compile:** On an empty `~/.cache/triton-sglang/` directory, the very first `>40K` prefill per TP head count pays a one-time `~45-60 s` Triton JIT compile (`62.5-78.5 s` total TTFT on run 1); every subsequent run hits the persistent disk cache and achieves the `13.7-16.1 s` warm-cache TTFTs above.
2. **Warm server boot time:** `v2.1.0` (`sglang@c04e2116` + `torch 2.16.0+xpu`) boots `+4 to +6 s` slower on `TP=1/4` (`43.8 s` / `54.0 s`) and `+26 s` slower on `TP=2 HiCache=1` (`78.4 s` vs. `52.1 s`, due to `UnifiedRadixCache` + 4-pool `HiCacheFastFile` init).
3. **`TP=4 C=4`:** `621.8` vs. `628.8 tok/s` (`-1.1%`, `1.65 s` vs. `1.63 s` wall time) is within single-run variance.
4. **\*`long_warm` `decode_tps` on `TP=2` / `TP=4`:** While per-step latency (`ms_step_sse`) improved monotonically on every topology (`17.156 -> 16.942 ms` on `TP=2`, `14.090 -> 13.961 ms` on `TP=4`), long-context `80K` FP reduction order differs slightly between `Triton 3.8.0` and `Triton 3.9.1`, shifting the greedy continuation length/acceptance trajectory (`TP=2`: `88 -> 96` SSE steps; `TP=4`: `129 -> 256` output tokens) and thus headline `decode_tps`.
