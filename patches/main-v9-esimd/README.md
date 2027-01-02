# SGLang-XPU `main-v9-esimd` — Six Zero-Spill Intel Xe2 ESIMD / SYCL Engines (`68/68` BMG AOT Kernels)

This directory provides the `main-v9-esimd` Intel Arc Pro B70 (`BMG-G31` / Xe2) megakernel-fusion suite: **6 zero-spill Xe2 ESIMD/SYCL C++ engines** (`68/68` BMG AOT kernels verified at `0 B` IGC GRF register spill, `ss_ops = 0`), **BAR2 P2P v0.3.8** (`sgl_xpu_p2p_ar_v3.cpp`), and **10 conflict-free `:ro` Python overlays** layered cleanly over [`../main-v8/`](../main-v8/README.md) inside `sglang-xpu:main-k090-neo2644` (`Python 3.12.3`, `torch 2.14.0+xpu`, `sglang-kernel-xpu 0.9.0`, container-native `icpx 2026.1.1`).

Across `Qwen4-35B-A3B` (`40L`: `30` GDN + `10` QSA + `80` HC sites + `INT4-PLE-G32`), enabling all six engines eliminates **`650–770+` kernel launches/step** while keeping **`0 B` IGC AOT GRF register spill (`ss_ops = 0`)** and **`0 KiB` DRM/TTM host-RAM VRAM spill (`drm-resident-system = 0 KiB`)**.

---

## 1. Engine & Overlay Architecture (`68/68` BMG AOT Kernels, `0 B` GRF Spill)

| Track & Env Toggle (Default `1`) | C++ Source (`src/`) & Overlays | BMG AOT Kernels (`0 B` GRF Spill) | Launch Cut / Step | Isolated Cold-L2 `XPUGraph` Win (`TP=1 / TP=2 / TP=4`) |
| :--- | :--- | :---: | :---: | :--- |
| **S1. `B70_SGL_MOE_ESIMD=1`**<br>(`B70_SGL_MOE_MAX_TOKENS=auto`) | `b70_sglang_moe_esimd.cpp`<br>`moe_wna16_v9.py` | `10/10`<br>(`128` GRF) | `-240` | Zero-repack, zero-SLM K-inner direct ESIMD INT4 `w13_silu` + zero-atomic `w2_reduce` (`auto` crossover `12 / 24 / 48` -> CUTLASS DPAS). `M=1`: **`-2.182 / -2.450 / -2.480 ms`** (`2.77x–5.20x`); `M=8`: **`-1.278 / -1.494 / -1.975 ms`** (`530.5 GB/s`). |
| **S2. `B70_SGL_QSA_ESIMD=1`**<br>(`B70_SGL_QSA_ESIMD_MAX_ROWS=64`) | `b70_sglang_qsa_esimd.cpp`<br>`qwen_sparse_attn_backend_v9.py`, `qsa_indexer_v9.py`, `qwen4_exp_int4_ple_v9.py` | `14/14`<br>(`256` GRF, auto-large-GRF) | `-40` | Collapses `main-v8`'s 5-launch sparse attention chain into `1` ESIMD+`xmx::dpas`+`lsc_load_2d` kernel with fused `round_sigmoid` gate (`> 2 GiB int64_t` safe). `64K M=8`: **`-13.911 / -7.095 / -3.827 ms`** (`12.5x–25.3x`!); `64K M=1`: **`-2.357 / -1.477 / -1.165 ms`**. |
| **S4A. `B70_SGL_QSA_MQA_ESIMD=1`** | `b70_sglang_qsa_mqa_esimd.cpp`<br>`qsa_mqa_v9.py` | `6/6`<br>(`128` GRF) | `0` (`-90%` DRAM) | Request-grouped (`rpr=8/4/1`) `xmx::dpas<8,8>` + `lsc_load_2d` QSA indexer scorer (1 K-read per request, skips `<= 512` & tail `-inf` writes). Replicated all TPs (`128K` window): `4K–64K M=8` **`-1.251 to -1.459 ms`** (`13.8x–33.0x`); `128K M=8` **`-1.879 ms`** (`506 GB/s`). |
| **S3. `B70_SGL_GDN_ESIMD=1`** | `b70_gdn_esimd_sgl.cpp`<br>`gdn_esimd_sgl_op.py`, `qwen3_5_v9.py` | `14/14`<br>(`128` GRF) | `-120..-150` | Single-kernel zero-spill ESIMD GDN decode/verify + fused SLM `RMSNormGated` + `TP=4 B=1` Split-V4 (`HiCache` / `extra_buffer` strided pool & `> 2 GiB` safe). `verify M=8`: **`-0.202 / -0.185 / -0.267 ms`**; `decode M=1`: **`-0.256 / -0.218 / -0.201 ms`** (`505.2 GB/s` @ `M=32`). |
| **S5A. `B70_SGL_FAST_TOPK=1`** | `b70_sglang_fast_topk.cpp`<br>`topk_v9.py` | `6/6`<br>(`128` GRF) | `-20+` | Zero-spill 2-stage SYCL BF16/FP32 `radix_topk` replacing SGLang's `torch.topk` fallback across all `DFlash2` selector call sites. `V=248K/124K/62K M=8 K=16`: **`4.73x / 5.06x / 3.28x`** BF16 & **`5.75x / 5.55x / 4.05x`** FP32 (`K=1`: `13.04x`). |
| **S5C. `B70_SGL_HC_ESIMD=1`**<br>(`B70_SGL_HC_ESIMD_MAX_M=64`) | `b70_sglang_hc_esimd.cpp`<br>`hc_esimd_sgl_op.py`, `hyperconnection_v9.py` | `18/18`<br>(`128` GRF) | `-240..-320` | All-ESIMD `GatedResidual.mix` across all `80` replicated sites (`M=1` 256B streaming GEMV; `M=2..64` `lsc_load_2d(Transposed=true)` + `xmx::dpas` + fused SIMD16 `gate_mix`; `M > 64` `split_silu`, `0 B` weight repack). Replicated all TPs: `M=1` **`-0.796 ms`**, `M=8` **`-0.731 ms`**, `M=64` **`-1.549 ms`** (`1.57x`). |
| **BAR2 P2P `v0.3.8`**<br>(`ENABLE_P2P_OVERLAYS=1`) | `sgl_xpu_p2p_ar_v3.cpp`<br>(`../main-v8/p2p_allreduce_main.py` + 4 hooks) | SYCL P2P | Fused AR+Norm | Single-kernel 1-hop (`TP=2`, chunked up to `32 MiB`) & 2-stage Hypercube Butterfly (`TP=4`, `512 KiB` gate) BAR2 P2P AllReduce + fused `ResidualAdd + RMSNorm/GemmaRMSNorm` + FP8 draft wire compression. |

---

## 2. Building All 7 Extensions (CPU-Only Docker Compile, Zero GPU Required)

No `.so` binaries are tracked in Git. Build all 7 extensions into gitignored `build/main-v9-esimd/` using container-native `icpx 2026.1.1` + automatic fail-closed IGC GRF zero-spill verification (`IGC_ShaderDumpEnable=1`):

```bash
# 1. Build the reproducible base container (one-time)
docker build -f docker/Dockerfile.main-k090-neo2644 -t sglang-xpu:main-k090-neo2644 .

# 2. Compile all 7 BMG AOT extensions + verify 68/68 kernels at 0 B GRF spill (CPU-only, --network none)
bash scripts/build_main_v9_esimd.sh

# Optional: inspect exact docker/icpx compile commands without running
DRY_RUN=1 bash scripts/build_main_v9_esimd.sh

# Optional: compile only a subset
KERNELS="moe qsa qsa_mqa gdn fast_topk hc" bash scripts/build_main_v9_esimd.sh
```

Compiler flags match our verified Phase B builds:
- `moe`, `gdn`, `fast_topk`, `hc`: `-O3 -std=c++20 -shared -fPIC -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg"`
- `qsa`, `qsa_mqa`: adds `-fsycl-max-parallel-link-jobs=2` and `-Xs "-device bmg -options -cl-intel-enable-auto-large-GRF-mode"`
- `p2p`: adds `-DTORCH_API_INCLUDE_EXTENSION_H -I/usr/include/level_zero -lze_loader -lsycl`

---

## 3. Clean Toggle & Rollback Semantics

Every `main-v9-esimd` track defaults to `1` and can be toggled independently at launch time via [`../../scripts/serve_sglang_main_v9_esimd.sh`](../../scripts/serve_sglang_main_v9_esimd.sh):
- Setting any `B70_SGL_*` toggle to `0` mounts the exact corresponding [`../main-v8/`](../main-v8/README.md) module (or bypasses the ESIMD fast path cleanly).
- If a compiled `.so` is absent in `build/main-v9-esimd/`, `serve_sglang_main_v9_esimd.sh` emits a warning, omits that `.so` mount, and the Python overlay falls back cleanly to the `main-v8` / `oneCCL` path without crashing.
- Live paired `TP=1/2/4` results and raw measurement JSON are published in [`../../benchmarks/main_v8_vs_main_v9_esimd/`](../../benchmarks/main_v8_vs_main_v9_esimd/README.md).
