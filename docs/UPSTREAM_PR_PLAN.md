# Upstream PR Decomposition Plan (`sglang` & `sgl-kernel-xpu`)

Rather than submitting a monolithic patch set, these `22` Golden Stack v6 patches and Qwen4 XPU unlocks are structured into **6 focused, independently reviewable upstream PR batches**. *(For the `v2.0.0` Intel Xe2 ESIMD/SYCL megakernel engines targeting `sglang@21648df5` + `sglang-kernel-xpu 0.9.0`, see [`../patches/main-v9-esimd/README.md`](../patches/main-v9-esimd/README.md).)*

---

## Path-Prefix Normalization Note (Monorepo vs. Standalone Repos)

Upstream hosts `sgl-kernel-xpu` as its own standalone repository (`sgl-project/sgl-kernel-xpu`), whereas some unified patch exports reference `sgl-kernel/...` paths. In this repository:

- **`patches/sglang/` (`20` patches):** All paths are relative to the `sgl-project/sglang` root (`python/sglang/...`).
- **`patches/sgl-kernel-xpu/` (`2` patches: `#09` & `#15`):** Both patches consistently target the standalone **`sgl-project/sgl-kernel-xpu` root**:
  - `#09`: `csrc/xpu/sgl_xpu_p2p_ar_v3.cpp`, `python/sgl_kernel/p2p_allreduce.py`, `python/sgl_kernel/__init__.py` (with `--- /dev/null` for newly added files)
  - `#15`: `src/sycl/gdn_attn/gated_delta_rule.hpp`

Both sets apply cleanly via `git apply` or `patch -p1` from their respective repository roots.

---

## 6-PR Batch Breakdown

| Batch | Target Repo | Included Patches | Scope & Reviewer Rationale |
| :--- | :--- | :--- | :--- |
| **PR-1: Tier-1 XPU Platform Gates** | `sglang` | `#01`, `#03`, `#04`, `#05`, `#08`, `#12b`, `#13b`, `#13c`, `#18` | Small (`1-20` LOC each) pure-Python fixes opening existing `is_cuda`/`is_hip` Triton paths, `extra_buffer`, `DFlashDraftKVRing`, WAR barrier, and `gpu_only_lens` to `_is_xpu` / `"intel_xpu"`. Lowest review risk, immediate wins (`58.3x` Warm TTFT on `#01`). |
| **PR-2: GDN Triton Chunked Prefill Gate** | `sglang` | `#17` | Isolated `13`-line fix in `gdn_xpu.py`: routes aligned prefill chunks (`_total_tokens > 64`) to Triton `chunk_gated_delta_rule` instead of the serial `O(L)` SYCL loop (`+27%..+45%` cold prefill). |
| **PR-3: XPU Hybrid XPUGraph, Split-KV & DFlash2** | `sglang` | `#02`, `#11`, `#13`, `#19` (`xpu_backend.py`); `#06`, `#14` (`dflash_worker_v2.py`); `#07` (`dflash.py`) | Core `XPUAttentionBackend` and `DFlash2` speculative execution architecture: hybrid GDN+Attention graph capture, 32-core Split-KV, Bidirectional SWA `(2047, 2047)`, `needs_cpu_seq_lens=False` + 1-launch Triton spec metadata, non-causal Draft Split-KV, Hybrid-SWA guards, and env-gated INT4 draft quant. |
| **PR-4: oneCCL IPC Staging & HiCache Hardening** | `sglang` | `#12` (`parallel_state.py`), `#16` (`native_hash.py` + `libssl-dev` in `Dockerfile.xpu`) | Prevents `oneCCL` IPC handle VRAM pinning leaks via static staging buffers (`#12`) and allows prebuilt `hicache_hash_cpp` / adds `libssl-dev` for out-of-the-box L3 HiCache (`#16`). |
| **PR-5: `sgl-kernel-xpu` Native SYCL Kernels & BAR2 P2P** | `sgl-kernel-xpu` + `sglang` | `#15` (standalone `sgl-kernel-xpu` PR); `#09` (`sgl-kernel-xpu` BAR2 P2P `v0.3.7`) + `#10` (`sglang` P2P + `add_norm.py` fusion) | `#15` (`+41/-38` LOC `HasParentTree=false` `128-GRF` 0-spill specialization) is completely self-contained and ready for immediate `sgl-kernel-xpu` PR submission. `#09` (wired into `CMakeLists.txt` behind `USE_XPU_P2P_AR=ON`) pairs with `#10` (`within_p2p_threshold` `512 KiB` byte gate + fused RMSNorm). |
| **PR-6: Qwen4-35B-A3B XPU & `int4_asym_g32` PLE** | `sglang` | `patches/qwen4/patch_sglang_qwen4_xpu.py` + `qwen4_exp_int4_ple.py` | Splits naturally into: (a) GPU-agnostic AutoRound-VL prefix normalization + `Qwen4Tokenizer` `content_format="openai"` + QSA pending-ring widening; (b) XPU Triton QSA MQA + Xe20 SYCL W4A16 MoE + chunked pinned PLE; and (c) optional `int4_asym_g32` Triton PLE kernel. |
