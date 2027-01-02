# SGLang `main-v8` Xe2 SYCL & HiCache Base Overlay Layer (`31` Modules)

This directory contains the `31` read-only (`:ro`) Python overlays targeting pinned upstream `sgl-project/sglang` (`21648df5a9561fe088d68bcde2e5eafcd05fc198`) + `sglang-kernel-xpu==0.9.0` (`docker/Dockerfile.main-k090-neo2644`).

`patches/main-v9-esimd/` layers cleanly on top of `patches/main-v8/` via `scripts/serve_sglang_main_v9_esimd.sh`. Setting all six `B70_SGL_*` environment toggles to `0` reproduces this exact `main-v8` baseline.

## Included Overlay Groups

| Group | Files (`31` total) | Purpose |
| :--- | :--- | :--- |
| **Core Model & Storage** (`3`) | `fast_file_store_main.py`, `qwen4_exp_int4_ple_main.py`, `hyperconnection_main.py` | 3-tier L3 NVMe `fast_file` HiCache store, fused Triton `int4_asym_g32` PLE + QSA/conv XPU unlocks, and `sgl_kernel.hc` SYCL HyperConnection wiring (`hc_silu`, `hc_gate_mix`, `hc_combine`, `hc_combine_norm`, lazy merged `down+inject` GEMM). |
| **Triton XPU & Speculative Utils** (`9`) | `qwen4_ngram_main.py`, `qwen4_gate_main.py`, `qwen4_short_conv_main.py`, `small_copy_main.py`, `dspark_dispatch_main.py`, `dflash_utils_main.py`, `kernels_dflash_main.py`, `dflash_model_main.py`, `memory_pool_main.py` | Opens XPU Triton kernels for Qwen4 N-gram/gate/short-conv, vectorized batched small-field copy, DSpark/DFlash2 acceptance & candidate paths, and paged KV pool helpers. |
| **QSA Xe2 Attention & Indexer** (`7`) | `qsa_kernel_main.py`, `qsa_mqa_main.py`, `qsa_sparse_attn_main.py`, `qwen_sparse_attn_backend_main.py`, `qsa_indexer_main.py`, `qsa_indexer_ops_main.py`, `qsa_graph_metadata_main.py` | Xe2 16-lane subgroup Triton schedule, logical-to-physical block mapping, and XPUGraph metadata support for Qwen4 Sparse Attention (replaced on the decode/verify hot path by `main-v9-esimd` Tracks S2 & S4A). |
| **BAR2 P2P v0.3.8 & Fused Norms** (`5`) | `p2p_allreduce_main.py`, `parallel_state_main.py`, `add_norm_main.py`, `allreduce_fusion_main.py`, `layernorm_main.py` | PCIe 5.0 BAR2 P2P AllReduce `v0.3.8` (`TP=2` chunked up to `32 MiB`, `TP=4` Hypercube Butterfly up to `512 KiB`), fused ResidualAdd + RMSNorm/GemmaRMSNorm, and static `oneCCL` IPC staging (`B70_ONECCL_STATIC_STAGE=1`). |
| **GDN & Scheduler** (`3`) | `gdn_xpu_main.py`, `hybrid_linear_attn_backend_main.py`, `scheduler_main.py` | SYCL FP32 `gated_delta_rule` / `gated_delta_rule_verify` with Triton fallback on interior-tracked HiCache tail chunks, hybrid linear backend wiring, and `gpu_only_lens` (`B70_OPT13_GPU_ONLY_SEQLENS=1`). |
| **NEXTN / EAGLE Speculative** (`4`) | `verify_sampling_main.py`, `eagle_utils_main.py`, `speculative_hook_main.py`, `eagle_worker_v2_main.py` | XPU Triton rejection/verify sampling and speculative worker hooks for `NEXTN` and `DFlash2`. |
