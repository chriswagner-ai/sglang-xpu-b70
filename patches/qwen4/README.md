# Qwen4-35B-A3B Intel XPU Support & `int4_asym_g32` PLE Kernel

This directory provides SGLang support for `Qwen4-35B-A3B` on Intel Arc Pro B70 (`BMG-G31` / Xe2), including speculative decoding (`DFlash2`), native Xe20 SYCL INT4 MoE, pure-Triton QSA, and optional 4-bit Per-Layer Embedding (`int4_asym_g32`) compression.

## Components

| File | Scope | Purpose |
| :--- | :--- | :--- |
| `patch_sglang_qwen4_xpu.py` | SGLang (`23abe0e4f`) | Fail-closed Python patcher (`0` file overlap with Golden Stack v6 patches `#01..#19`). Applies upstream Qwen4 registration/config (`#55220`), `DFlash2` aux hidden-state capture (`#45142`), AutoRound-VL prefix normalization, `Qwen4Tokenizer` multimodal `content_format="openai"`, QSA pending-ring stride widening (`block_size=8`), pure-Triton graph-safe QSA MQA prefill/decode kernels, chunked `<=4 GiB` USM pinned host PLE offload, and native Xe20 SYCL DPAS W4A16 MoE (`bitwise_xor_(0x88)`). |
| `qwen4_exp_int4_ple.py` | Overlay for `sglang/srt/models/qwen4_exp.py` | Full drop-in `qwen4_exp.py` loader adding the fused Triton `int4_asym_g32` (`80 B/row`) on-the-fly dequantize-and-gather kernel (`num_warps=1`, zero LUT, `XPUGraph`/`CUDAGraph` safe) for both GPU-VRAM PLE and chunked pinned Host-RAM PLE. |

## Critical Apply Order

> **Important:** `qwen4_exp_int4_ple.py` already incorporates all `qwen4_exp.py` model edits from `patch_sglang_qwen4_xpu.py` plus the fused Triton `int4_asym_g32` gather kernel (`100%` backward-compatible with `BF16`, `BF16-PLE`, and `FP8-PLE` checkpoints).
> - **Always run `patch_sglang_qwen4_xpu.py` FIRST** onto an unmodified `sgl-project/sglang` tree (`@23abe0e4f`), and **copy or `:ro`-mount `qwen4_exp_int4_ple.py` SECOND** over `sglang/srt/models/qwen4_exp.py`.
> - **Never copy `qwen4_exp_int4_ple.py` before running `patch_sglang_qwen4_xpu.py`** — otherwise `patch_sglang_qwen4_xpu.py`'s fail-closed `_replace_once` anchors on `qwen4_exp.py` will abort.

Recommended one-step command (enforces exact order automatically):

```bash
bash scripts/apply_patches.sh --target all --with-int4-ple \
  --sglang-dir /path/to/sglang \
  --sgl-kernel-dir /path/to/sgl-kernel-xpu
```

Or standalone on a `sgl-project/sglang` checkout (`@23abe0e4f`):

```bash
# Step 1: Apply Qwen4 model & XPU unlocks across all 18 SGLang modules
python3 patches/qwen4/patch_sglang_qwen4_xpu.py /path/to/sglang/python/sglang

# Step 2 (Optional if baked via Dockerfile.qwen4-v6): Install int4_asym_g32 PLE loader
cp patches/qwen4/qwen4_exp_int4_ple.py /path/to/sglang/python/sglang/srt/models/qwen4_exp.py
```

`docker/Dockerfile.qwen4-v6` (`ENABLE_INT4_PLE=1` by default) executes Step 1 -> Step 2 during image build; `scripts/serve_qwen4_sglang_b70.sh` (`B70_QWEN4_INT4_PLE=1`) also supports mounting `qwen4_exp_int4_ple.py` read-only at runtime:

```bash
-v "$(pwd)/patches/qwen4/qwen4_exp_int4_ple.py:/sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py:ro"
```

## Packed `int4_asym_g32` Binary Format (`80 B/row`)

Each of the `128` logical PLE shards (`1,250,028` rows x `128` elements = `160,003,584` rows total, `11.92 GiB` vs. `38.15 GiB` BF16 / `19.07 GiB` FP8) is stored row-wise as `uint8[N, 80]` (`5.00` effective bits/element, `SQNR = 22.136 dB`, zero lookup table):

| Byte Offset | Width | Payload | Decoding |
| :--- | :---: | :--- | :--- |
| `0 .. 63` | `64 B` (`uint8[64]`) | Split-half unsigned 4-bit nibbles (`[0, 15]`) | Low nibble `b & 0x0F` = elements `0..63`; high nibble `(b >> 4) & 0x0F` = elements `64..127` |
| `64 .. 71` | `8 B` (`float16[4]`) | Per-group scales (`s_0 .. s_3`, group size `32`) | `s_g = (max_g - min_g) / 15.0` |
| `72 .. 79` | `8 B` (`float16[4]`) | Per-group minimums (`m_0 .. m_3`) | `x_hat = q * s_g + m_g` |

`config.json` sets `text_config.ple_embedding_dtype = "int4_asym_g32"`.

## GPU-VRAM vs. Pinned Host-RAM PLE

- **GPU-VRAM PLE (`PLE_OFFLOAD=gpu` -> `--no-ple-offload-embedding`):**
  - `INT4-PLE-G32`: `2.98 GiB/GPU` on `TP=4`, `0 GiB` Host-PLE RAM, `~609.7K` BF16 KV (`nospec`) or `~443.4K` KV (`DFlash2 b=4`).
  - `FP8-PLE`: `4.77 GiB/GPU` on `TP=4` (`368K` KV with `DFlash2 b=8`).
- **Pinned Host-RAM PLE (`PLE_OFFLOAD=pinned` -> `--ple-offload-embedding --ple-offload-backend pinned`):**
  - Required on `TP=1` (`32 GiB` card) and recommended for maximum KV capacity (`1,126.5K` combined KV on `DP=2 x TP=2` with `INT4-PLE-G32`, `~11.92 GiB` USM-pinned DDR5 per replica).
  - Requires `--ulimit memlock=-1:-1 --shm-size=32g` in Docker (`ulimit -l unlimited` on bare metal).

## Repacking & Auditing Checkpoints

Use `scripts/quant_qwen4_repack_int4ple_g32.py` to convert an existing calibrated `BF16-PLE` AutoRound checkpoint into a SHA-256-verified `INT4-PLE-G32` checkpoint on CPU:

```bash
python3 scripts/quant_qwen4_repack_int4ple_g32.py \
  --base-dir /path/to/Qwen4-35B-A3B \
  --src-dir /path/to/Qwen4-35B-A3B-W4A16-G128-AutoRound \
  --out-dir /path/to/Qwen4-35B-A3B-W4A16-G128-INT4PLE-G32-AutoRound
```
