# Primary Per-Run Benchmark Artifacts: Zero-Patch Stock (`opt-0`) vs. Golden Stack v6 (`opt-13`)

Complete, unmixed per-topology raw measurement JSONs backing Section 2 of [`../../docs/BENCHMARKS_AND_GUARDRAILS.md`](../../docs/BENCHMARKS_AND_GUARDRAILS.md) on `4x Intel Arc Pro B70` (`32 GiB` GDDR6 per card, PCIe 5.0 x16, `0 B` VRAM TTM spill).

Both stacks ran the identical target model (`SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16`) **with `DFlash2` active** (`speculative_algorithm="DFLASH"`, `incoai/Qwen3.8-27B-DFlash2`, `speculative_dflash_block_size=8`), verified directly inside each file's `server_args_verified_from_boot_log` block.

## Workload Axis Separation (Ceteris Paribus)

To prevent cross-pillar comparisons, note that each run JSON records three distinct measurement pillars:

1. **Pillar C — `C=1..32` Steady-State Concurrency Window (`results.pillar_c.sweep`, 15.0 s active window after 3.0 s ramp, mixed SQL/Python/Kubernetes prompts at `temperature=0.0`):**
   - `TP=4` `C=1`: **`76.45 tok/s`** (`MAT=4.631`, `6.91 J/tok`, [`stock_opt0_tp4.json`](stock_opt0_tp4.json)) -> **`312.14 tok/s`** (`MAT=5.370`, `2.73 J/tok`, [`golden_v6_opt13_tp4.json`](golden_v6_opt13_tp4.json)) = **`4.08x`**.
   - `TP=4` `C=32`: **`1,353.53 tok/s`** (`0.684 J/tok`) -> **`1,773.27 tok/s`** (`0.648 J/tok`) = **`+31.0%`**.
2. **Pillar B1 — `C=1` Long-Form Archetypes (`results.pillar_b.solo_c1`, `max_tokens=896`, TTFT-split prefill vs. decode board energy):**
   - `json_openapi_t00` (`temperature=0.0`): **`111.86 tok/s`** (`MAT=6.446`, [`stock_opt0_tp4.json`](stock_opt0_tp4.json)) -> **`404.56 tok/s`** (`MAT=6.540`, [`golden_v6_opt13_tp4.json`](golden_v6_opt13_tp4.json)) = **`3.62x`**.
   - `python_async_t02` (`temperature=0.2`): **`84.59 tok/s`** (`MAT=5.149`, [`stock_opt0_tp4.json`](stock_opt0_tp4.json)) -> **`312.08 tok/s`** (`MAT=5.180`, [`golden_v6_opt13_tp4.json`](golden_v6_opt13_tp4.json)) = **`3.69x`**.
   - `en_systems_t07` / `de_arch_t07` / `es_storage_t07` / `zh_vm_t07` (`temperature=0.7`): multilingual technical prose decode & TTFT-split `J/tok`.
3. **Pillar A — Context-Depth Ladder (`results.pillar_a`, `256..32K` tokens, `N=3` cold + 4-language warm `UnifiedRadixCache` Turn-2 `TTFT`, `temperature=0.0`).**

## Files

| File | Stack | Topology | `page_size` | `C=1` Steady (`Pillar C`) | Solo JSON `T=0.0` (`Pillar B1`) | Solo Python `T=0.2` (`Pillar B1`) | Peak Multi-Stream (`Pillar C`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`stock_opt0_tp1.json`](stock_opt0_tp1.json) | Zero-Patch Stock (`0` patches) | `TP=1` | `1` | `80.19 tok/s` | `108.35 tok/s` | `85.82 tok/s` | `251.77 tok/s` (`C=4`) |
| [`stock_opt0_tp2.json`](stock_opt0_tp2.json) | Zero-Patch Stock (`0` patches) | `TP=2` | `1` | `75.24 tok/s` | `113.93 tok/s` | `86.64 tok/s` | `760.93 tok/s` (`C=16`) |
| [`stock_opt0_tp4.json`](stock_opt0_tp4.json) | Zero-Patch Stock (`0` patches) | `TP=4` | `1` | `76.45 tok/s` | `111.86 tok/s` | `84.59 tok/s` | `1,353.53 tok/s` (`C=32`) |
| [`golden_v6_opt13_tp1.json`](golden_v6_opt13_tp1.json) | Golden Stack v6 (`22` patches) | `TP=1` | `64` | `129.43 tok/s` | `161.48 tok/s` | `134.06 tok/s` | `334.21 tok/s` (`C=4`) |
| [`golden_v6_opt13_tp2.json`](golden_v6_opt13_tp2.json) | Golden Stack v6 (`22` patches) | `TP=2` | `64` | `215.75 tok/s` | `285.39 tok/s` | `217.78 tok/s` | `874.56 tok/s` (`C=16`) |
| [`golden_v6_opt13_tp4.json`](golden_v6_opt13_tp4.json) | Golden Stack v6 (`22` patches) | `TP=4` | `64` | `312.14 tok/s` | `404.56 tok/s` | `312.08 tok/s` | `1,773.27 tok/s` (`C=32`) |
