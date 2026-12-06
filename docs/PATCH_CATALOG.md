# Golden Stack v6 & Qwen4 XPU Patch Catalog

All `22` Golden Stack v6 patches (`#01..#19`, `+2,997 / -186` LOC) plus the `Qwen4-35B-A3B` XPU unlock suite (`patch_sglang_qwen4_xpu.py` + `qwen4_exp_int4_ple.py`) have zero file overlap and apply cleanly onto the pinned `sglang@23abe0e4f` and `sgl-kernel-xpu@65f1e78d` trees.

---

## 1. Golden Stack v6 (`patches/sglang/` & `patches/sgl-kernel-xpu/`)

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

## 2. How the 3 Native C++/SYCL Extensions Are Compiled

No `.so` binaries are stored in Git. All native extensions are compiled reproducibly by `docker/Dockerfile.golden-v6` or `scripts/build_native_extensions.sh`:

1. **`sgl_xpu_p2p_ar` (`csrc/xpu/sgl_xpu_p2p_ar_v3.cpp`, Patch `#09`):**
   Compiled standalone with Intel oneAPI DPC++ (`icpx -O3 -std=c++20 -fsycl -shared -fPIC`) against PyTorch XPU, pybind11, Level Zero (`-lze_loader`), and SYCL (`-lsycl`) directly into `site-packages/sgl_xpu_p2p_ar<EXT_SUFFIX>`. If not compiled, `sgl_kernel.p2p_allreduce` falls back cleanly to `oneCCL`.
2. **`libsgl-ops-sycl-gdn_attention.so` (`src/sycl/gdn_attn/gated_delta_rule.hpp`, Patch `#15`):**
   Patch `#15` modifies the SYCL header template **before** building `sgl-kernel-xpu` with `DPCPP_SYCL_TARGET=bmg` in `Dockerfile.golden-v6`. On an existing checkout, `scripts/build_native_extensions.sh --only gdn` runs an incremental `cmake --build ... --target sgl-ops-sycl-gdn_attention` and installs + strips the rebuilt `.so` directly into `site-packages/sgl_kernel/_xe20/libsgl-ops-sycl-gdn_attention.so`.
3. **`hicache_hash_cpp` (`patches/native/hicache_hash_binding_shim.cpp`, Patch `#16`):**
   `docker/Dockerfile.golden-v6` (`ENABLE_HICACHE_SHIM=1` by default) and `scripts/build_native_extensions.sh --only hicache` compile `hicache_hash_cpp<EXT_SUFFIX>` with `g++ -O3 -std=c++17 -shared -fPIC` directly against `libcrypto.so.3` so `HICACHE=1` starts with zero runtime JIT compilation (even inside slim containers lacking `libssl-dev`).

---

## 3. Qwen4-35B-A3B XPU Fixes & `int4_asym_g32` (`patches/qwen4/`)

- **`patch_sglang_qwen4_xpu.py`:** Applies PR `#55220` (`Qwen4MoeConfig`, `Qwen4Config`, `kv_fp4_quant`), PR `#45142` (`set_dflash_layers_to_capture` using `hc_contract`), AutoRound-VL prefix normalization (`model.layers.*` -> `model.language_model.layers.*`), `Qwen4Tokenizer` Vision `content_format="openai"`, QSA pending-ring widening (`stride=16`), pure-Triton graph-safe QSA MQA decode (`36-40x` speedup, `-8.9 ms/step @ 131K`) and prefill (`0` OOM at `64K/131K`), chunked `<=4 GiB` USM pinned host PLE offload, and native Xe20 SYCL DPAS INT4 W4A16 MoE (`moe_grouped_mm_nt_xe20_w4a16` with load-time `bitwise_xor_(0x88)`).
- **`qwen4_exp_int4_ple.py`:** Self-contained `sglang/srt/models/qwen4_exp.py` drop-in adding fused Triton `int4_asym_g32` (`80 B/row` = `64 B` split-half nibbles + `4x FP16` scales + `4x FP16` mins) on-the-fly dequantize-and-gather for both GPU-VRAM PLE and chunked pinned Host-RAM PLE.
