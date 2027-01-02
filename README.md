# SGLang-XPU Performance Pack for Intel Arc Pro B70 (`Xe2`)

**Release:** `v2.1.0` · **License:** Apache-2.0 · **Hardware:** 1x / 2x / 4x Intel Arc Pro B70 (`32 GiB` GDDR6) · **Base:** `SGLang` `2027-01-02` (`c04e2116`, post-`v1.0.1`, `PyTorch 2.16.0+xpu`, `Triton 3.9.1`)

A strictly source-only (**zero binaries**) patch suite, **6 zero-spill Intel Xe2 ESIMD/SYCL kernel engines**, and reproducible Docker launcher for running **`Qwen4-35B-A3B` (`INT4-PLE-G32`) + `DFlash2` + 3-Tier L3 NVMe `HiCache`** at peak hardware efficiency across 1x, 2x, and 4x Intel Arc Pro B70 GPUs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sglang_b70_hero_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/sglang_b70_hero_light.svg">
    <img alt="SGLang-XPU v2.1.0 decode latency and prefill speedup on 1x, 2x, and 4x Intel Arc Pro B70" src="docs/assets/sglang_b70_hero_light.svg" width="920">
  </picture>
</p>

---

## Performance at a Glance (`v2.1.0`, Warm Triton Cache)

Measured on `Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32` (`PLE_OFFLOAD=pinned`) + `DFlash2` (`b=8`) with `68/68` BMG AOT kernels at `0 B` GRF spill, `0 KiB` DRM/TTM spill, `12/12` bit-exact short rows (`sha_eq=True`), `5/5` needles, and `0` CJK bleed across `80/80` audited raw completions. Full paired matrices live in [`benchmarks/pt214_vs_pt216/`](benchmarks/pt214_vs_pt216/README.md) and [`docs/BENCHMARKS_AND_GUARDRAILS.md`](docs/BENCHMARKS_AND_GUARDRAILS.md).

| Setup | Decode Step Time (JSON / Code) | Code / JSON Peak | Cold Prefill (`v2.0 -> v2.1`) | Concurrency / VRAM vs `PT 2.14` |
| :--- | :--- | :--- | :--- | :--- |
| **1x B70 (`TP=1`, `DFlash2`)**<br>`49K` ctx | **`22.50`** / **`23.41 ms`**<br>(`-30.3%` vs `main-v8`) | `176.4` / **`283.3 tok/s`** | `46.1K`: **`13.87 s`** (`3,324 p/s`, **`+20.5%`**) | **`396.9 tok/s`** `C=4` (`+17.2%`)<br>`-236 MiB` (`+3,456` L1 KV) |
| **1x B70 (`TP=1`, no spec)**<br>`49K` ctx, `M=1` | **`12.91`** / **`13.07 ms`**<br>(`-26.1%` vs `main-v8`) | **`76.5`** / **`77.5 tok/s`** | `45.6K`: **`13.70 s`** (`3,325 p/s`, **`+20.8%`**) | **`240.2 tok/s`** `C=4`<br>`-246 MiB` VRAM |
| **2x B70 (`TP=2`, `HiCache=1`)**<br>`131K` ctx, 3-Tier L3 NVMe | **`15.74`** / **`16.59 ms`**<br>(`-33.2%` vs `main-v8`) | **`220.4`** / **`405.1 tok/s`** | `79.9K`: **`15.91 s`** (**`5,022 p/s`**, **`+25.4%`**) | **`352.0 tok/s`** `C=4`<br>`-246 / -236 MiB` VRAM |
| **4x B70 (`TP=4`, `DFlash2`)**<br>`131K` ctx | **`12.75`** / **`14.31 ms`**<br>(`-33.9%` vs `main-v8`) | **`294.8`** / **`476.2 tok/s`** | `78.0K`: **`16.10 s`** (**`4,842 p/s`**, **`+27.1%`**) | **`621.8 tok/s`** `C=4` (parity)<br>`-236 MiB/card` VRAM |

---

## How It Works

```mermaid
flowchart LR
    A["SGLang main (c04e2116)<br/>PyTorch 2.16.0+xpu + Triton 3.9.1"] --> B["36 Read-Only Overlays (:ro)<br/>patches/main-v10-pt216/"]
    B --> C["6 Zero-Spill Xe2 ESIMD Engines<br/>MoE · QSA · MQA · GDN · Fast Top-K · HC DPAS"]
    B --> D["BAR2 P2P v0.3.8 + HiCache L3<br/>1-Hop TP=2 · Butterfly TP=4 · FastFile NVMe"]
    C --> E["XPUGraph Decode & Prefill<br/>12.75 ms/step (TP=4) · 5,022 p/s (TP=2)"]
    D --> E
```

### What's Inside (All 6 Engines Independently Toggleable)

- **INT4 MoE ESIMD (`B70_SGL_MOE_ESIMD=1`)** — Zero-repack K-inner direct ESIMD `w13_silu` + zero-atomic `w2_reduce` (`-240` launches/step, up to `530.5 GB/s`).
- **QSA 5→1 Sparse Attention ESIMD (`B70_SGL_QSA_ESIMD=1`)** — Fused ESIMD+`xmx::dpas`+`lsc_load_2d` sparse GQA + `round_sigmoid` gate (destroys the `+3.6..+9.1 ms` deep-context cliff).
- **QSA Indexer MQA ESIMD (`B70_SGL_QSA_MQA_ESIMD=1`)** — Request-grouped (`rpr=8/4/1`) DPAS scorer (`13.8x–33.0x` faster at `4K–64K`, `506 GB/s` at `128K`).
- **GDN + RMSNormGated ESIMD (`B70_SGL_GDN_ESIMD=1`)** — Single-kernel zero-spill GDN decode/verify + `Split-V4`, `HiCache` strided-pool safe (`-120..-150` launches/step).
- **Fast SYCL Radix Top-K (`B70_SGL_FAST_TOPK=1`)** — Zero-spill 2-stage BF16/FP32 `radix_topk` replacing `torch.topk` in DFlash2 (`3.3x–13.0x` faster).
- **HyperConnection XMX-DPAS ESIMD (`B70_SGL_HC_ESIMD=1`)** — All-ESIMD `GatedResidual.mix` across all `80` replicated sites (`18/18` `128-GRF`, `0 B` spill, `-0.73..-1.55 ms/step`).

---

## Quickstart (`v2.1.0` — 3 Steps)

```bash
# 1. Build the reproducible base image (sglang@c04e2116 + torch 2.16.0+xpu + triton 3.9.1 + NEO 26.44)
docker build -f docker/Dockerfile.main-20270102-pt216-neo2644 -t sglang-xpu:main-20270102-pt216-neo2644 .

# 2. Compile all 7 BMG AOT extensions into build/main-v10-pt216/ + verify 68/68 kernels at 0 B GRF spill (CPU-only)
bash scripts/build_main_v10_pt216.sh
```

**3a. Serve on 1x B70 (`TP=1`, `DFlash2`, `49K` ctx):**

```bash
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=1 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=49152 MEM_FRAC=0.88 HICACHE=0 MAX_REQS=4 GRAPH_BS="1 2 4" \
EXTRA_SGLANG_ARGS="--max-mamba-cache-size 20" \
bash scripts/serve_sglang_main_v10_pt216.sh
```

**3b. Serve on 2x B70 (`TP=2`, `DFlash2`, `131K` ctx, 3-Tier L3 NVMe `HiCache`):**

```bash
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=2 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=131072 HICACHE=1 \
bash scripts/serve_sglang_main_v10_pt216.sh
```

**3c. Serve on 4x B70 (`TP=4`, `DFlash2`, `131K` ctx, `294.8` Code / `476.2` JSON):**

```bash
MODEL=/path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound \
TP=4 SPEC=dflash2 DFLASH_BLOCK_SIZE=8 MAX_LEN=131072 MEM_FRAC=0.70 HICACHE=0 \
bash scripts/serve_sglang_main_v10_pt216.sh
```

*(Tip: `ZE_MASK` auto-detects installed Intel GPUs for `1x` / `2x` / `4x` hosts, or pass `ZE_MASK=...` explicitly. Pass `DRY_RUN=1` to inspect the generated `docker run` command without starting a container.)*

---

<details>
<summary><strong>5 Upstream <code>PyTorch 2.16.0+xpu</code> &amp; <code>SGLang 2027-01-02</code> Pitfalls (All Fixed Out of the Box — click to expand)</strong></summary>

1. **`oneccl 2022.2.1` / `libfabric 2.6.13` provider-path bug (`TP >= 2` crash):** `/opt/venv/lib/libfabric.so.1.32.13` hardcodes `/usr/local/lib/libfabric`, causing `onecclCommInitRank failed with code 11` (`fi_getinfo error: ret -61`) inside any venv. **Fixed** via `ENV FI_PROVIDER_PATH=/opt/venv/lib/libfabric` in Dockerfile and launcher.
2. **Rust TreeCore PyTorch gate (`rust_extensions/torch_build.py:16`):** Hardcodes `_MAX_SUPPORTED_TORCH = (2, 15)`. **Fixed** by bumping to `(2, 16)` before build.
3. **`pyproject_xpu.toml` downgrade pin:** Hard-pins `torch==2.14.0+xpu`. **Fixed** by relaxing indented dependency pins (`torch>=2.14.0`) while leaving `[build-system]` untouched.
4. **Upstream `#62699` unconditional CUDA query (`qsa/sparse_attn.py:30`):** Calls `torch.cuda.get_device_name(0)` on XPU-only hosts. **Fixed** with `torch.cuda.is_available()` guard in `patches/main-v10-pt216/main-v8/qsa_sparse_attn_main.py`.
5. **`icpx 2026.3.1` & env hygiene:** `build_main_v9_esimd.sh` resolves `/opt/intel/oneapi/compiler/latest` (supporting both `2026.1` and `2026.2`), preserves auto-large-GRF on QSA (`68/68` kernels `0 B` spill), and drops deprecated `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY`.

</details>

<details>
<summary><strong>Preserved Legacy Stacks (<code>v2.0.0</code> PyTorch 2.14 &amp; <code>v1.0.0</code> Golden Stack v6 — click to expand)</strong></summary>

- **`v2.0.0` (`sglang@21648df5` + `torch 2.14.0+xpu`):** Build `docker/Dockerfile.main-k090-neo2644`, run `bash scripts/build_main_v9_esimd.sh`, and launch `scripts/serve_sglang_main_v9_esimd.sh`.
- **`v1.0.0` Golden Stack v6 (`sglang@23abe0e4f` — `Qwen3.8` `4.08x` `TP=4` decode speedup):** Build `docker/Dockerfile.golden-v6` (and optionally `docker/Dockerfile.qwen4-v6`) and launch `MODE=tp4 bash scripts/serve_sglang_golden_b70.sh`.
- **Platform note:** All ESIMD/SYCL engines and BAR2 P2P patches are strictly Intel XPU / Xe2 (not needed on CUDA or ROCm); only the Triton `int4_asym_g32` PLE decoder is backend-agnostic.

</details>

---

## Deep-Dive Documentation, Raw Evidence & Hygiene Gate

| Document | Contents |
| :--- | :--- |
| [`benchmarks/pt214_vs_pt216/`](benchmarks/pt214_vs_pt216/README.md) | Complete warm-cache paired `v2.0.0` (`PT 2.14`) vs `v2.1.0` (`PT 2.16`) scorecard + raw JSON & cold-JIT / boot tradeoffs |
| [`benchmarks/main_v8_vs_main_v9_esimd/`](benchmarks/main_v8_vs_main_v9_esimd/README.md) | Complete `main-v8 -> main-v9-esimd` paired `TP=1/2/4` raw JSON (`v2.0.0` ESIMD ablation) |
| [`docs/BENCHMARKS_AND_GUARDRAILS.md`](docs/BENCHMARKS_AND_GUARDRAILS.md) | Consolidated benchmarks (`v2.1.0`, `v2.0.0`, Golden v6, `24,480`-sample Qwen4 eval), all 5 `PT 2.16` fixes, and B70 guardrails |
| [`docs/PATCH_CATALOG.md`](docs/PATCH_CATALOG.md) | Full ESIMD engine table (`68/68` kernels), `22` Golden Stack v6 patches (`#01..#19`), and `int4_asym_g32` repacker |
| [`docs/UPSTREAM_PR_PLAN.md`](docs/UPSTREAM_PR_PLAN.md) | 6-batch upstream PR decomposition plan |
| [`VERSIONS.md`](VERSIONS.md) | Exact commit SHAs, wheel pins, SHA-256 driver checksums, and release changelog |

Before committing changes, run the fail-closed 5-gate hygiene check:

```bash
python3 scripts/audit_repo_hygiene.py
```

### Companion Agent Skill & Sibling Stack

- **[`llm-xpu-optimization-skill`](https://github.com/chriswagner-ai/llm-xpu-optimization-skill)** ([**Interactive 38-Path Web Atlas**](https://chriswagner-ai.github.io/llm-xpu-optimization-skill/)) — Drop-in `SKILL.md` + zero-dependency `< 5 ms` offline BM25 CLI distilling the 8-layer (`S0..S7`) / 38-path optimization methodology, 9-stage Day-1 causal playbook, and 8-Gate verification rubric behind this stack for local & frontier coding agents.
- **[`vllm-xpu-b70`](https://github.com/chriswagner-ai/vllm-xpu-b70)** — Companion source-only `vLLM-XPU` patch & 6-engine zero-spill Xe2 ESIMD suite for 1x / 2x / 4x Intel Arc Pro B70.

---

## License

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
