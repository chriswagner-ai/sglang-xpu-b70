# SGLang-XPU Patch & Intel Xe2 ESIMD Engine Catalog

This repository maintains three complete, non-overlapping source-only stacks for Intel Arc Pro B70 (`BMG-G31` / Xe2):
1. **`main-v10-pt216` (`v2.1.0`, Recommended):** `36` `:ro` Python overlays (`patches/main-v10-pt216/{main-v8,main-v9-esimd}/`) rebased onto `sglang@c04e2116` (`2027-01-02`, post-`v1.0.1`) + `PyTorch 2.16.0+xpu` + `Triton 3.9.1` + `oneAPI 2026.2.0` (`icpx 2026.3.1`), sharing the same `7` zero-spill C++/ESIMD/SYCL sources in `patches/main-v9-esimd/src/` (`68/68` BMG AOT kernels at `0 B` GRF spill under `icpx 2026.3.1`, compiled via `scripts/build_main_v10_pt216.sh`, launched via `scripts/serve_sglang_main_v10_pt216.sh`, `docker/Dockerfile.main-20270102-pt216-neo2644`).
2. **`main-v9-esimd` over `main-v8` (`v2.0.0`, Preserved):** `6` zero-spill Xe2 ESIMD/SYCL C++ engines (`68/68` BMG AOT kernels, `0 B` GRF spill under `icpx 2026.1.1`) + BAR2 P2P `v0.3.8` + `10` `:ro` v9 overlays layered over `31` `:ro` `main-v8` overlays on pinned `sglang@21648df5` + `PyTorch 2.14.0+xpu` + `sglang-kernel-xpu 0.9.0` (`docker/Dockerfile.main-k090-neo2644`).
3. **Golden Stack v6 (`v1.0.0`, Preserved):** `22` normalized patches (`#01..#19`, `+2,997 / -186` LOC) plus the `Qwen4-35B-A3B` XPU unlock suite (`patch_sglang_qwen4_xpu.py` + `qwen4_exp_int4_ple.py`) on pinned `sglang@23abe0e4f` + `sgl-kernel-xpu@65f1e78d` (`docker/Dockerfile.golden-v6` & `docker/Dockerfile.qwen4-v6`).

---

## 1. `main-v10-pt216` / `main-v9-esimd` Six Zero-Spill Xe2 ESIMD/SYCL Engines (`patches/main-v9-esimd/src/`)

All `6` ESIMD/SYCL engines plus BAR2 P2P `v0.3.8` are built from plain-text source under `patches/main-v9-esimd/src/` via `scripts/build_main_v10_pt216.sh` (`PT 2.16` / `icpx 2026.3.1`) or `scripts/build_main_v9_esimd.sh` (`PT 2.14` / `icpx 2026.1.1`) with CPU-only Docker compilation and fail-closed `IGC_ShaderDumpEnable=1` GRF spill verification:

| Track & Toggle | C++ Source & `:ro` Overlays | BMG AOT Kernels (`0 B` GRF Spill) | Launch Cut / Step | Mechanism & Verified Cold-L2 `XPUGraph` Win |
| :--- | :--- | :---: | :---: | :--- |
| **S1. `B70_SGL_MOE_ESIMD=1`**<br>(`MAX_TOKENS=auto`) | `src/b70_sglang_moe_esimd.cpp`<br>`moe_wna16_v9.py` | `10/10`<br>(`128` GRF) | `-240` | Zero-repack, zero-SLM, zero-barrier K-inner direct-index ESIMD INT4 `w13_silu` + zero-atomic `w2_reduce` (`auto` crossover `12/24/48` hands large batches to CUTLASS XMX DPAS). `M=1`: **`-2.182 / -2.450 / -2.480 ms`** (`2.77x–5.20x`); `M=8`: **`-1.278 / -1.494 / -1.975 ms`** (`530.5 GB/s`). |
| **S2. `B70_SGL_QSA_ESIMD=1`**<br>(`MAX_ROWS=64`) | `src/b70_sglang_qsa_esimd.cpp`<br>`qwen_sparse_attn_backend_v9.py`, `qsa_indexer_v9.py`, `qwen4_exp_int4_ple_v9.py` | `14/14`<br>(`256` GRF, auto-large-GRF) | `-40` | Collapses `main-v8`'s 5-launch sparse attention chain into `1` zero-workspace ESIMD+`xmx::dpas`+`lsc_load_2d` kernel with fused `round_sigmoid` gate (`> 2 GiB int64_t` safe, single-sigmoid verified). `64K M=8`: **`-13.911 / -7.095 / -3.827 ms`** (`12.5x–25.3x`); `64K M=1`: **`-2.357 / -1.477 / -1.165 ms`**. |
| **S4A. `B70_SGL_QSA_MQA_ESIMD=1`** | `src/b70_sglang_qsa_mqa_esimd.cpp`<br>`qsa_mqa_v9.py` | `6/6`<br>(`128` GRF) | `0` (`-90%` DRAM) | Request-grouped (`rpr=8/4/1`) `xmx::dpas<8,8>` + `lsc_load_2d` QSA indexer scorer (`1` K-read per request, skips `<= 512` & tail `-inf` writes). Replicated all TPs (`128K` window): `4K–64K M=8` **`-1.251 to -1.459 ms`** (`13.8x–33.0x`); `128K M=8` **`-1.879 ms`** (`506 GB/s`). |
| **S3. `B70_SGL_GDN_ESIMD=1`** | `src/b70_gdn_esimd_sgl.cpp`<br>`gdn_esimd_sgl_op.py`, `qwen3_5_v9.py` | `14/14`<br>(`128` GRF) | `-120..-150` | Single-kernel zero-spill ESIMD GDN decode/verify + fused SLM `RMSNormGated` + `TP=4 B=1` `2k_sv4` Split-V4 (`HiCache` / `extra_buffer` strided pool & `> 2 GiB` safe). `verify M=8`: **`-0.202 / -0.185 / -0.267 ms`**; `decode M=1`: **`-0.256 / -0.218 / -0.201 ms`** (`505.2 GB/s` @ `M=32`). |
| **S5A. `B70_SGL_FAST_TOPK=1`** | `src/b70_sglang_fast_topk.cpp`<br>`topk_v9.py` | `6/6`<br>(`128` GRF) | `-20+` | Zero-spill 2-stage SYCL BF16/FP32 `radix_topk` replacing SGLang's `torch.topk` fallback across all `DFlash2` selector call sites. `V=248K/124K/62K M=8 K=16`: **`4.73x / 5.06x / 3.28x`** BF16 & **`5.75x / 5.55x / 4.05x`** FP32 (`K=1`: `13.04x`). |
| **S5C. `B70_SGL_HC_ESIMD=1`**<br>(`MAX_M=64`) | `src/b70_sglang_hc_esimd.cpp`<br>`hc_esimd_sgl_op.py`, `hyperconnection_v9.py` | `18/18`<br>(`128` GRF) | `-240..-320` | All-ESIMD `GatedResidual.mix` across all `80` replicated sites (`M=1` 256B streaming GEMV; `M=2..64` `lsc_load_2d(Transposed=true)` + `xmx::dpas` + fused SIMD16 `gate_mix`; `M > 64` `split_silu`; `0 B` weight repack). Replicated all TPs: `M=1` **`-0.796 ms`**, `M=8` **`-0.731 ms`**, `M=64` **`-1.549 ms`** (`1.57x`). |
| **BAR2 P2P `v0.3.8`**<br>(`ENABLE_P2P_OVERLAYS=1`) | `src/sgl_xpu_p2p_ar_v3.cpp`<br>`../main-v8/p2p_allreduce_main.py` + 4 hooks | SYCL P2P | Fused AR+Norm | 1-hop `TP=2` (chunked up to `32 MiB`, `B70_P2P_CHUNKED_TP2=1`) & 2-stage Hypercube Butterfly `TP=4` (`512 KiB` byte gate) + fused `ResidualAdd + RMSNorm/GemmaRMSNorm` + `oneCCL` static staging. |

See [`../patches/main-v8/README.md`](../patches/main-v8/README.md) for the `31` base overlays (`fast_file` L3 NVMe HiCache, Qwen4 `int4_asym_g32` PLE, Triton XPU ops, QSA Xe2 fallback, GDN FP32 scheduler, and NEXTN/DFlash2 hooks) and [`../patches/main-v9-esimd/README.md`](../patches/main-v9-esimd/README.md) for detailed build & rollback flags.

---

## 2. Golden Stack v6 (`patches/sglang/` & `patches/sgl-kernel-xpu/`, Preserved)

All `22` Golden Stack v6 patches (`#01..#19`, `+2,997 / -186` LOC) plus the `Qwen4-35B-A3B` XPU unlock suite (`patch_sglang_qwen4_xpu.py` + `qwen4_exp_int4_ple.py`) have zero file overlap and apply cleanly onto the pinned `sglang@23abe0e4f` and `sgl-kernel-xpu@65f1e78d` trees.

### Tier 1 — Focused Platform Gates & Bugfixes (`11` Patches)

| ID | Patch File | Target Repo & File | Mechanism & Verified Effect |
| :---: | :--- | :--- | :--- |
| **`01`** | `01_overrides_xpu_mamba_extra_buffer.patch` | `sglang`: `srt/arg_groups/overrides.py` | Removes double `if is_xpu: return False`; fixes boot crash on default page sizes and unlocks `extra_buffer` (`UnifiedRadixCache` Turn-2 `32K` TTFT `7,342 ms -> 126 ms`, `58.3x`). |
| **`03`** | `03_memory_pool_xpu_triton_prefix_valid.patch` | `sglang`: `srt/mem_cache/memory_pool.py` | Unlocks Triton prefix-valid kernel for `_is_xpu`. |
| **`04`** | `04_logits_processor_xpu_defer_plain_gather.patch` | `sglang`: `srt/layers/logits_processor.py` | Enables `deferred_local_argmax` path on XPU. |
| **`05`** | `05_kernels_dflash_xpu_triton_accept.patch` | `sglang`: `kernels/ops/speculative/dflash.py` | Opens Triton `dflash` token acceptance selector to XPU. |
| **`06`** | `06_dflash_worker_v2_xpu_aux_graph_and_commit.patch` | `sglang`: `srt/speculative/dflash_worker_v2.py` | Moves post-verify Mamba commit indexing on-device for overlap scheduling. |
| **`08`** | `08_managers_utils_xpu_war_barrier.patch` | `sglang`: `srt/managers/utils.py` | Enables WAR barrier synchronization for XPU overlap schedule. |
| **`12b`** | `12b_small_copy_xpu.patch` | `sglang`: `kernels/ops/memory/small_copy.py` | Enables vectorized batched small-field copy kernel on XPU. |
| **`13b`** | `13b_dflash_draft_ring_xpu.patch` | `sglang`: `srt/speculative/dflash_draft_ring.py` | Enables paged `DFlashDraftKVRing` (`2.14 -> 0.34 GiB/card` draft KV on `TP=4`). |
| **`13c`** | `13c_memory_pool_xpu_fused_fp8_prefix.patch` | `sglang`: `srt/mem_cache/memory_pool.py` | Unlocks `set_kv_buffer_prefix_valid_tiled_fp8` on XPU (`35 -> 5` kernel launches/step). |
| **`17`** | `17_gdn_xpu_chunk_prefill.patch` | `sglang`: `srt/layers/attention/linear/kernels/gdn_xpu.py` | Routes aligned GDN prefill chunks (`_total_tokens > 64`) to Triton `chunk_gated_delta_rule` instead of the serial `O(L)` SYCL loop (`+26.9%..+45.2%` cold prefill across `TP=1/2/4`). |
| **`18`** | `18_scheduler_xpu_gpu_only_seqlens.patch` | `sglang`: `srt/managers/scheduler.py` | Opens `gpu_only_lens` to `_is_xpu`, removing per-step blocking D2H `seq_lens` copies. |

### Tier 2 — Core XPU Attention, Speculative & Memory Architecture (`7` Patches)

| ID | Patch File | Target Repo & File | Mechanism & Verified Effect |
| :---: | :--- | :--- | :--- |
| **`02`** | `02_xpu_backend_hybrid_decode_graph.patch` | `sglang`: `srt/layers/attention/xpu_backend.py` | Enables Hybrid GDN + Full-Attention `XPUGraph` decode capture (`page_size=64`). |
| **`07`** | `07_dflash_xpu_int4_draft_and_lmhead.patch` | `sglang`: `srt/models/dflash.py` | Env-gated W4A16 INT4 quantization for DFlash2 draft model & draft `lm_head` (`B70_SGLANG_DFLASH_INT4`, `B70_SGLANG_DRAFT_LMHEAD_INT4`, `-2.2 GiB/card`). |
| **`11`** | `11_xpu_backend_spec_decode_split_kv.patch` | `sglang`: `srt/layers/attention/xpu_backend.py` | 32-core Split-KV speculative verification (`3.35x` decode speedup at `32K`). |
| **`12`** | `12_xpu_oneccl_static_ipc_staging.patch` | `sglang`: `srt/distributed/parallel_state.py` | Fixed-address `oneCCL` static IPC staging buffer (`B70_ONECCL_STATIC_STAGE=1`), preventing `+1.7..+5.3 GiB` IPC handle VRAM pinning leaks. |
| **`13`** | `13_xpu_backend_bidir_fp8kv_and_ring.patch` | `sglang`: `srt/layers/attention/xpu_backend.py` | Bidirectional DFlash2 SWA `(2047, 2047)` mask fix (`MAT +4.4%..+15.1%`), `DFlashDraftKVRing` wiring, and FP8 KV descale plumbing. |
| **`14`** | `14_dflash_xpu_eager_aux_graph_prewarm.patch` | `sglang`: `srt/speculative/dflash_worker_v2.py` | Fixes aux capture workspace UAF, avoids unfenced `EAGER_AUX` deadlock at `TP=4 C=32`, and prunes decode buckets for fast boot. |
| **`19`** | `19_xpu_backend_gpu_seqlens_triton_meta_and_draft_gqa.patch` | `sglang`: `srt/layers/attention/xpu_backend.py` | `needs_cpu_seq_lens=False` (`urEnqueueUSMMemcpy` `175.16 -> 3.00 ms`), 1-launch Triton spec metadata (`1.3 us/step`), non-causal Draft Split-KV GQA, Hybrid-SWA global layer unlock (`Gemma-3/4`), `dcp_size <= 1`, and `_b70_is_graph` capture safety guards. |

### Tier 3 — Native C++/SYCL Kernels & Build Shims (`4` Patches + Native Source)

| ID | Patch / Source File | Target Repo & File | Mechanism & Build Notes |
| :---: | :--- | :--- | :--- |
| **`09`** | `patches/sgl-kernel-xpu/09_sgl_kernel_xpu_bar2_p2p_allreduce.patch` | `sgl-kernel-xpu`: `csrc/xpu/sgl_xpu_p2p_ar_v3.cpp`, `python/sgl_kernel/p2p_allreduce.py`, `python/sgl_kernel/__init__.py` | **BAR2 P2P v0.3.7:** Single-kernel 1-hop (`TP=2`) & 2-stage Hypercube Butterfly (`TP=4`) PCIe 5.0 BAR2 P2P AllReduce + fused ResidualAdd + RMSNorm/GemmaRMSNorm + Block-32 FP8 drafter wire compression. Includes `v0.3.7` model-agnostic `512 KiB` byte gate (`B70_P2P_MAX_BYTES_TP4=524288`), public `within_p2p_threshold()`, strict `<=0` disable semantics, and shape divisibility guards. |
| **`10`** | `patches/sglang/10_sglang_xpu_p2p_comm_and_norm_fusion.patch` | `sglang`: `parallel_state.py`, `add_norm.py`, `fusions/allreduce.py`, `layernorm.py` | Hooks `sgl_kernel.p2p_allreduce` into SGLang communicators and fused Residual+RMSNorm boundary (`add_norm.py` updated to `within_p2p_threshold` for `v0.3.7`). |
| **`15`** | `patches/sgl-kernel-xpu/15_sgl_kernel_xpu_gdn_verify_128grf.patch` | `sgl-kernel-xpu`: `src/sycl/gdn_attn/gated_delta_rule.hpp` | Adds `bool HasParentTree = true` template parameter; when `retrieve_parent_token == nullptr`, specializes `HasParentTree = false` so `gated_delta_rule_verify_kernel` compiles cleanly in **`128-GRF` with `0` register spills** (`2x` Xe2 EU occupancy instead of `256-GRF` `[RetryManager]` fallback). |
| **`16`** | `patches/sglang/16_hicache_native_hash_prebuilt_fallback.patch` + `patches/native/hicache_hash_binding_shim.cpp` | `sglang`: `srt/mem_cache/cpp_utils/native_hash.py` | Allows importing prebuilt `hicache_hash_cpp` (`libcrypto.so.3` OpenSSL-3 ABI shim without requiring `libssl-dev` headers inside slim containers), enabling 3-tier L1 -> L2 -> L3 NVMe HiCache (`64,614` tokens reloaded in `830.1 ms` / `77,840.5 tok/s`). |

---

## 3. How Native C++/SYCL Extensions Are Compiled

No `.so` binaries are stored in Git.
- **`main-v10-pt216` (`v2.1.0`, `7` extensions: `moe`, `qsa`, `qsa_mqa`, `gdn`, `fast_topk`, `hc`, `p2p`):** Run `bash scripts/build_main_v10_pt216.sh` (CPU-only Docker compile inside `sglang-xpu:main-20270102-pt216-neo2644` with `icpx 2026.3.1` -> `build/main-v10-pt216/`, with automated fail-closed IGC GRF zero-spill check across all `68/68` kernels).
- **`main-v9-esimd` (`v2.0.0`, same `7` extensions):** Run `bash scripts/build_main_v9_esimd.sh` (CPU-only Docker compile inside `sglang-xpu:main-k090-neo2644` with `icpx 2026.1.1` -> `build/main-v9-esimd/`, `68/68` kernels `0 B` GRF spill).
- **Golden Stack v6 (`3` extensions: `p2p`, `gdn`, `hicache`):** Compiled reproducibly by `docker/Dockerfile.golden-v6` or `scripts/build_native_extensions.sh --only all`.

---

## 4. Golden Stack v6 Qwen4-35B-A3B XPU Fixes & `int4_asym_g32` (`patches/qwen4/`)

- **`patch_sglang_qwen4_xpu.py`:** Applies PR `#55220` (`Qwen4MoeConfig`, `Qwen4Config`, `kv_fp4_quant`), PR `#45142` (`set_dflash_layers_to_capture` using `hc_contract`), AutoRound-VL prefix normalization (`model.layers.*` -> `model.language_model.layers.*`), `Qwen4Tokenizer` Vision `content_format="openai"`, QSA pending-ring widening (`stride=16`), pure-Triton graph-safe QSA MQA decode (`36-40x` speedup, `-8.9 ms/step @ 131K`) and prefill (`0` OOM at `64K/131K`), chunked `<=4 GiB` USM pinned host PLE offload, and native Xe20 SYCL DPAS INT4 W4A16 MoE (`moe_grouped_mm_nt_xe20_w4a16` with load-time `bitwise_xor_(0x88)`).
- **`qwen4_exp_int4_ple.py`:** Self-contained `sglang/srt/models/qwen4_exp.py` drop-in adding fused Triton `int4_asym_g32` (`80 B/row` = `64 B` split-half nibbles + `4x FP16` scales + `4x FP16` mins) on-the-fly dequantize-and-gather for both GPU-VRAM PLE and chunked pinned Host-RAM PLE.
