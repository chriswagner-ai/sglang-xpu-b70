// SPDX-License-Identifier: Apache-2.0
// Intel Arc Pro B70 (BMG-G31 / Xe2) Production Fused ESIMD GDN Decode & Verify Kernels
// for SGLang-XPU main-v9 (`sglang-xpu:main-k090-neo2644`, Python 3.12, torch 2.14.0+xpu).
//
// Collapses SGLang main-v8's 5-kernel decode chain (150 launches/step) and 6-kernel
// target_verify chain (180 launches/step) across 30 GDN layers into 1 single zero-spill,
// zero-fence, zero-atomic ESIMD kernel (`mode 0: 1k_zs`, 0 global scratch) + Split-V4
// rescue (`mode 3: 2k_sv4`, 32+ WGs) for TP=4 B=1 verify:
//
//   Replaced main-v8 decode chain (5 kernels/L -> 1 kernel/L):
//     fused_qkvzba_split_reshape_cat_contiguous + causal_conv1d_update_xpu +
//     aten::clamp + sgl_kernel.gated_delta_rule + FLA RMSNormGated
//
//   Replaced main-v8 target_verify chain (6 kernels/L -> 1 kernel/L on TP=1/2 & TP=4 M>=16):
//     fused_qkvzba_split_reshape_cat_contiguous + causal_conv1d_update_verify_xpu +
//     fused_qkv_split_gdn_prefill + aten::clamp + sgl_kernel.gated_delta_rule_verify +
//     FLA RMSNormGated
//
// Exact SGLang Memory Layout & Safety Guarantees:
//   - `conv_state`: [num_slots, conv_dim, 3] BF16, arbitrary int64_t stride(0) (HiCache /
//     page_first / envelope_layout safe; > 2 GiB pool safe). Read-write on decode,
//     READ-ONLY on target_verify.
//   - `ssm_state`: [num_slots, Hv, 128, 128] FP32, arbitrary int64_t stride(0) (> 2 GiB safe).
//     Read-write on decode, READ-ONLY on target_verify.
//   - `inter_conv`: [num_inter_slots, >= D, conv_dim, 3] BF16 — supports BOTH SGLang's
//     deduplicated overlapping as_strided view (stride=(s0, 1, s_ch>=D+2, 1)) AND dense
//     layout (stride=(s0, s1, 3, 1)) AND arbitrary strides!
//   - `inter_ssm`: [num_inter_slots, >= D, Hv, 128, 128] FP32, 0-based `inter_state_indices >= 0`!
//   - `projected_qkvz`: 32B aligned, stride(0) % 16 == 0 (supports TP=4 fused in_proj_qkvz+ba
//     3088-BF16 row stride with zero fallback!).
//   - `PAD_SLOT_ID = -1`: handled natively in-kernel (kills 30x aten::clamp/step, skips all
//     state R/W, zeroes padded/inactive `out` rows without Memset, zero NaN propagation).

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <cstdint>

namespace esimd = sycl::ext::intel::esimd;

namespace {

constexpr int HEAD_DIM = 128;
constexpr int CONV_W = 4;
constexpr int MAX_D = 16;

ESIMD_INLINE float bf16_bits_to_fp32(uint16_t raw) {
  uint32_t u = static_cast<uint32_t>(raw) << 16u;
  return sycl::bit_cast<float>(u);
}

template <int N>
ESIMD_INLINE esimd::simd<float, N> bf16_to_fp32(esimd::simd<uint16_t, N> v) {
  esimd::simd<uint32_t, N> u = esimd::simd<uint32_t, N>(v) << 16u;
  return u.template bit_cast_view<float>();
}

template <int N>
ESIMD_INLINE esimd::simd<uint16_t, N> fp32_to_bf16_rne(esimd::simd<float, N> f) {
  esimd::simd<uint32_t, N> u = f.template bit_cast_view<uint32_t>();
  esimd::simd<uint32_t, N> lsb = (u >> 16u) & 1u;
  u = u + 0x7FFFu + lsb;
  return esimd::simd<uint16_t, N>(u >> 16u);
}

template <int N>
ESIMD_INLINE esimd::simd<float, N> round_bf16(esimd::simd<float, N> f) {
  return bf16_to_fp32<N>(fp32_to_bf16_rne<N>(f));
}

ESIMD_INLINE float rsqrt_precise(float x) {
  float r = esimd::rsqrt(x);
  return r * (1.5f - 0.5f * x * r * r);
}

ESIMD_INLINE float hsum128(esimd::simd<float, 128> v) {
  auto s64 = v.select<64, 1>(0) + v.select<64, 1>(64);
  auto s32 = s64.select<32, 1>(0) + s64.select<32, 1>(32);
  auto s16 = s32.select<16, 1>(0) + s32.select<16, 1>(16);
  auto s8  = s16.select<8, 1>(0)  + s16.select<8, 1>(8);
  auto s4  = s8.select<4, 1>(0)   + s8.select<4, 1>(4);
  return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

ESIMD_INLINE esimd::simd<float, 128> load_state_row_fp32(const float* row_ptr) {
  esimd::properties props_ld{
      esimd::cache_hint_L1<esimd::cache_hint::streaming>,
      esimd::cache_hint_L2<esimd::cache_hint::cached>,
      esimd::alignment<64>};
  esimd::simd<float, 128> v;
  v.select<64, 1>(0)  = esimd::block_load<float, 64>(row_ptr, props_ld);
  v.select<64, 1>(64) = esimd::block_load<float, 64>(row_ptr + 64, props_ld);
  return v;
}

ESIMD_INLINE void store_state_row_fp32(float* row_ptr, esimd::simd<float, 128> v) {
  esimd::properties props_st{
      esimd::cache_hint_L1<esimd::cache_hint::uncached>,
      esimd::cache_hint_L2<esimd::cache_hint::write_back>,
      esimd::alignment<64>};
  esimd::block_store<float, 64>(row_ptr,      v.select<64, 1>(0),  props_st);
  esimd::block_store<float, 64>(row_ptr + 64, v.select<64, 1>(64), props_st);
}

ESIMD_INLINE esimd::simd<float, 128> slm_load_128(uint32_t byte_off) {
  esimd::simd<float, 128> v;
  v.select<64, 1>(0)  = esimd::slm_block_load<float, 64>(byte_off);
  v.select<64, 1>(64) = esimd::slm_block_load<float, 64>(byte_off + 256);
  return v;
}

ESIMD_INLINE void slm_store_128(uint32_t byte_off, esimd::simd<float, 128> v) {
  esimd::slm_block_store<float, 64>(byte_off,       v.select<64, 1>(0));
  esimd::slm_block_store<float, 64>(byte_off + 256, v.select<64, 1>(64));
}

ESIMD_INLINE float load_fp32_or_bf16_1(const void* ptr, int idx, bool is_fp32) {
  if (is_fp32) {
    return reinterpret_cast<const float*>(ptr)[idx];
  } else {
    return bf16_bits_to_fp32(reinterpret_cast<const uint16_t*>(ptr)[idx]);
  }
}

// Load 32 channels x 3 taps from SGLang [slots, conv_dim, 3] BF16 (192B = 128B + 64B coalesced).
ESIMD_INLINE void load_conv_state_32x3(
    const uint16_t* cs_ch_ptr,
    esimd::simd<uint16_t, 32>& s0_u,
    esimd::simd<uint16_t, 32>& s1_u,
    esimd::simd<uint16_t, 32>& s2_u) {
  esimd::properties p16{esimd::alignment<16>};
  esimd::simd<uint16_t, 64> lo = esimd::block_load<uint16_t, 64>(cs_ch_ptr, p16);
  esimd::simd<uint16_t, 32> hi = esimd::block_load<uint16_t, 32>(cs_ch_ptr + 64, p16);
  // First 21 channels live in lo[0..62]; ch 21 spans lo[63], hi[0], hi[1]; ch 22..31 in hi[2..31].
  // Unpack via 96-element register staging (3 GRFs, zero spill).
  esimd::simd<uint16_t, 96> raw;
  raw.select<64, 1>(0)  = lo;
  raw.select<32, 1>(64) = hi;
  s0_u = raw.select<32, 3>(0);
  s1_u = raw.select<32, 3>(1);
  s2_u = raw.select<32, 3>(2);
}

// Store 32 channels x 3 taps into SGLang [slots, conv_dim, 3] BF16 (192B = 128B + 64B coalesced).
ESIMD_INLINE void store_conv_state_32x3(
    uint16_t* cs_ch_ptr,
    esimd::simd<uint16_t, 32> s0_u,
    esimd::simd<uint16_t, 32> s1_u,
    esimd::simd<uint16_t, 32> s2_u) {
  esimd::properties p16{esimd::alignment<16>};
  esimd::simd<uint16_t, 96> raw;
  raw.select<32, 3>(0) = s0_u;
  raw.select<32, 3>(1) = s1_u;
  raw.select<32, 3>(2) = s2_u;
  esimd::block_store<uint16_t, 64>(cs_ch_ptr,      raw.select<64, 1>(0),  p16);
  esimd::block_store<uint16_t, 32>(cs_ch_ptr + 64, raw.select<32, 1>(64), p16);
}

// Store 32 channels x 1 tap column at `col` into deduplicated `inter_conv` [slots, conv_dim, stride_ch].
// Uses native 16-bit scatter across 32 channels (32 channels x 2B = 64B total per tap, ~0.2 us/L).
ESIMD_INLINE void scatter_dedup_ic_col(
    uint16_t* ic_ch_base,
    int64_t stride_ic_ch,
    int col,
    esimd::simd<uint16_t, 32> vals) {
  esimd::simd<uint32_t, 32> idx(0, 1);
  esimd::simd<uint32_t, 32> byte_off = idx * static_cast<uint32_t>(stride_ic_ch * 2) + static_cast<uint32_t>(col * 2);
  esimd::scatter<uint16_t, 32>(ic_ch_base, byte_off, vals);
}

// Store 32 channels x 2 adjacent taps (packed uint32) into deduplicated `inter_conv` when stride_ic_ch is even.
ESIMD_INLINE void scatter_dedup_ic_pair_u32(
    uint16_t* ic_ch_base,
    int64_t stride_ic_ch,
    int col,
    esimd::simd<uint16_t, 32> v0,
    esimd::simd<uint16_t, 32> v1) {
  esimd::simd<uint32_t, 32> packed = esimd::simd<uint32_t, 32>(v0) | (esimd::simd<uint32_t, 32>(v1) << 16u);
  esimd::simd<uint32_t, 32> idx(0, 1);
  esimd::simd<uint32_t, 32> byte_off = idx * static_cast<uint32_t>(stride_ic_ch * 2) + static_cast<uint32_t>(col * 2);
  esimd::scatter<uint32_t, 32>(reinterpret_cast<uint32_t*>(ic_ch_base), byte_off, packed);
}

// Store arbitrary-stride `inter_conv` window [t, ch_base..ch_base+31, 0..2].
ESIMD_INLINE void store_generic_ic_window(
    uint16_t* ic_slot_base,
    int64_t stride_ic_step,
    int64_t stride_ic_ch,
    int64_t stride_ic_tap,
    int t,
    int ch_base,
    esimd::simd<uint16_t, 32> w0,
    esimd::simd<uint16_t, 32> w1,
    esimd::simd<uint16_t, 32> w2) {
  uint16_t* p = ic_slot_base + static_cast<int64_t>(t) * stride_ic_step + static_cast<int64_t>(ch_base) * stride_ic_ch;
  if (stride_ic_tap == 1 && stride_ic_ch == 3 && ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u)) {
    store_conv_state_32x3(p, w0, w1, w2);
  } else {
    esimd::simd<uint32_t, 32> idx(0, 1);
    esimd::simd<uint32_t, 32> ch_bytes = idx * static_cast<uint32_t>(stride_ic_ch * 2);
    const uint32_t tap_bytes = static_cast<uint32_t>(stride_ic_tap * 2);
    esimd::scatter<uint16_t, 32>(p, ch_bytes, w0);
    esimd::scatter<uint16_t, 32>(p, ch_bytes + tap_bytes, w1);
    esimd::scatter<uint16_t, 32>(p, ch_bytes + 2u * tap_bytes, w2);
  }
}

// ============================================================================
// Mode 0: TRUE 1-Kernel Zero-Spill ESIMD Megakernel (B * Hk WGs, WG_SIZE=64)
//   - IS_VERIFY == false (decode, D=1): updates conv_state & ssm_state in-place.
//   - IS_VERIFY == true (target_verify, 1<=D<=16): conv_state & ssm_state READ-ONLY;
//     writes snapshots to inter_conv & inter_ssm at 0-based inter_state_indices[req].
//   - Sequential hv0 -> hv1 with ALL 64 threads (ROWS_PER_TH = 2 -> 16 GRFs/h ZERO SPILL!).
//   - ZERO barriers & ZERO exp/log inside the recurrence loop! ZERO global scratch!
// ============================================================================
template <bool IS_VERIFY, bool IS_SIGMOID>
struct SglGdn1KZeroSpillTag {};

template <bool IS_VERIFY, bool IS_SIGMOID>
void launch_sgl_gdn_1k_zerospill(
    sycl::queue& q,
    uint16_t* out_ptr,                  // [B * D, Hv, 128] bf16
    const uint16_t* qkvz_ptr,           // [B * D, >= conv_dim + Hv*128] bf16
    const uint16_t* ba_ptr,             // [B * D, >= 2*Hv] bf16
    uint16_t* conv_state_ptr,           // [num_slots, conv_dim, 3] bf16
    float* ssm_state_ptr,               // [num_slots, Hv, 128, 128] fp32
    uint16_t* inter_conv_ptr,           // [num_inter_slots, >=D, conv_dim, 3] bf16 (verify only)
    float* inter_ssm_ptr,               // [num_inter_slots, >=D, Hv, 128, 128] fp32 (verify only)
    const uint16_t* conv_w_ptr,         // [conv_dim, 4] bf16
    const uint16_t* conv_bias_ptr,      // optional [conv_dim] bf16
    const float* A_log_ptr,             // [Hv] fp32
    const void* dt_bias_ptr,            // [Hv] bf16/fp32
    bool dt_bias_is_fp32,
    const void* norm_w_ptr,             // [128] bf16/fp32
    bool norm_w_is_fp32,
    float eps,
    const int32_t* cache_indices_ptr,   // [B] int32 (<0 = PAD_SLOT_ID)
    const int32_t* inter_indices_ptr,   // [B] int32 (0-based, verify only)
    const int32_t* qsl_ptr,             // optional [B+1] int32
    int B, int D, int Hk, int Hv,
    int num_slots, int num_inter_slots,
    int64_t stride_qkvz_row,
    int64_t stride_ba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ic_slot,
    int64_t stride_ic_step,
    int64_t stride_ic_ch,
    int64_t stride_ic_tap,
    bool is_dedup_ic,
    int64_t stride_is_slot,
    int64_t stride_is_step) {
  constexpr int WG_SIZE = 64; // 64 threads x 2 rows = 128 V-rows -> 16 GRFs/h ZERO SPILL!
  // SLM Layout (33,024 B <= 128 KiB):
  //   OFF_Q      = 0     : [MAX_D, 128] fp32 = 8192 B
  //   OFF_K      = 8192  : [MAX_D, 128] fp32 = 8192 B
  //   OFF_V0     = 16384 : [MAX_D, 128] fp32 = 8192 B (reused for O0 in epilogue)
  //   OFF_V1     = 24576 : [MAX_D, 128] fp32 = 8192 B (reused for O1 in epilogue)
  //   OFF_DECAY0 = 32768 : [16] fp32 = 64 B
  //   OFF_BETA0  = 32832 : [16] fp32 = 64 B
  //   OFF_DECAY1 = 32896 : [16] fp32 = 64 B
  //   OFF_BETA1  = 32960 : [16] fp32 = 64 B
  constexpr uint32_t OFF_Q      = 0;
  constexpr uint32_t OFF_K      = 8192;
  constexpr uint32_t OFF_V0     = 16384;
  constexpr uint32_t OFF_V1     = 24576;
  constexpr uint32_t OFF_DECAY0 = 32768;
  constexpr uint32_t OFF_BETA0  = 32832;
  constexpr uint32_t OFF_DECAY1 = 32896;
  constexpr uint32_t OFF_BETA1  = 32960;
  constexpr uint32_t SLM_BYTES  = 33024;

  const int conv_dim = (2 * Hk + Hv) * HEAD_DIM;
  const int num_wgs = B * Hk;
  const float q_scale = 0.08838834764831845f;

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglGdn1KZeroSpillTag<IS_VERIFY, IS_SIGMOID>>(
        sycl::nd_range<1>(num_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<SLM_BYTES>();

          const int wg_id = static_cast<int>(item.get_group(0));
          const int tid   = static_cast<int>(item.get_local_id(0));
          const int req   = wg_id / Hk;
          const int hk    = wg_id - req * Hk;
          const int hv0   = hk * 2;
          const int step_cap = IS_VERIFY ? D : 1;
          const int base_row = req * step_cap;

          esimd::properties p64{esimd::alignment<64>};
          esimd::properties p32{esimd::alignment<32>};

          const int slot = cache_indices_ptr[req];
          int qlen = step_cap;
          if (qsl_ptr != nullptr) {
            const int q = qsl_ptr[req + 1] - qsl_ptr[req];
            if (q < qlen) qlen = q;
          }
          if (qlen < 0) qlen = 0;

          const bool valid_req = (slot >= 0 && slot < num_slots && qlen > 0);

          if (!valid_req) {
            if (tid < 2 * step_cap) {
              const int h_loc = (tid >= step_cap) ? 1 : 0;
              const int t     = (tid >= step_cap) ? (tid - step_cap) : tid;
              esimd::simd<uint16_t, 128> z128(0);
              const int64_t out_off = (static_cast<int64_t>(base_row + t) * Hv + (hv0 + h_loc)) * HEAD_DIM;
              esimd::block_store<uint16_t, 128>(out_ptr + out_off, z128, p64);
            }
            return;
          }

          int inter_slot = -1;
          bool write_inter = false;
          if constexpr (IS_VERIFY) {
            inter_slot = inter_indices_ptr[req];
            write_inter = (inter_slot >= 0 && inter_slot < num_inter_slots);
          }

          // Phase 1A: tid 0..15 do Conv1D+SiLU+state update; tid 16,17 precompute decay/beta!
          if (tid < 16) {
            const int blk = tid >> 2; // 0:Q, 1:K, 2:V0, 3:V1
            const int sub = (tid & 3) * 32;
            int ch_base = 0;
            uint32_t slm_base = 0;
            if (blk == 0)      { ch_base = hk * HEAD_DIM + sub;           slm_base = OFF_Q; }
            else if (blk == 1) { ch_base = (Hk + hk) * HEAD_DIM + sub;    slm_base = OFF_K; }
            else if (blk == 2) { ch_base = (2 * Hk + hv0) * HEAD_DIM + sub;     slm_base = OFF_V0; }
            else               { ch_base = (2 * Hk + hv0 + 1) * HEAD_DIM + sub; slm_base = OFF_V1; }

            esimd::simd<uint16_t, 128> w_raw =
                esimd::block_load<uint16_t, 128>(conv_w_ptr + static_cast<int64_t>(ch_base) * CONV_W, p64);
            esimd::simd<float, 32> w0 = bf16_to_fp32<32>(w_raw.select<32, 4>(0));
            esimd::simd<float, 32> w1 = bf16_to_fp32<32>(w_raw.select<32, 4>(1));
            esimd::simd<float, 32> w2 = bf16_to_fp32<32>(w_raw.select<32, 4>(2));
            esimd::simd<float, 32> w3 = bf16_to_fp32<32>(w_raw.select<32, 4>(3));
            esimd::simd<float, 32> bias(0.0f);
            if (conv_bias_ptr != nullptr) {
              bias = bf16_to_fp32<32>(esimd::block_load<uint16_t, 32>(conv_bias_ptr + ch_base, p64));
            }

            uint16_t* cs_ch = conv_state_ptr + static_cast<int64_t>(slot) * stride_conv_slot + static_cast<int64_t>(ch_base) * 3;
            esimd::simd<uint16_t, 32> s0_u, s1_u, s2_u;
            load_conv_state_32x3(cs_ch, s0_u, s1_u, s2_u);

            esimd::simd<float, 32> f0 = bf16_to_fp32<32>(s0_u);
            esimd::simd<float, 32> f1 = bf16_to_fp32<32>(s1_u);
            esimd::simd<float, 32> f2 = bf16_to_fp32<32>(s2_u);

            if constexpr (!IS_VERIFY) {
              // Plain decode (D == 1): in-place conv_state update [s1, s2, x0]
              esimd::simd<uint16_t, 32> x0_u =
                  esimd::block_load<uint16_t, 32>(qkvz_ptr + static_cast<int64_t>(base_row) * stride_qkvz_row + ch_base, p32);
              store_conv_state_32x3(cs_ch, s1_u, s2_u, x0_u);
              esimd::simd<float, 32> f3 = bf16_to_fp32<32>(x0_u);
              esimd::simd<float, 32> acc = f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3 + bias;
              esimd::simd<float, 32> y = round_bf16<32>(acc / (1.0f + esimd::exp(-acc)));
              esimd::slm_block_store<float, 32>(slm_base + static_cast<uint32_t>(sub * 4), y);
            } else {
              // target_verify: conv_state is READ-ONLY; write inter_conv snapshots.
              uint16_t* ic_slot = write_inter
                                      ? (inter_conv_ptr + static_cast<int64_t>(inter_slot) * stride_ic_slot)
                                      : nullptr;
              uint16_t* ic_dedup_ch = write_inter ? (ic_slot + static_cast<int64_t>(ch_base) * stride_ic_ch) : nullptr;
              const bool use_u32_pair = write_inter && is_dedup_ic && ((stride_ic_ch & 1) == 0) &&
                                        ((reinterpret_cast<uintptr_t>(ic_dedup_ch) & 3u) == 0u);
              if (write_inter && is_dedup_ic) {
                if (use_u32_pair) {
                  scatter_dedup_ic_pair_u32(ic_dedup_ch, stride_ic_ch, 0, s1_u, s2_u);
                } else {
                  scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 0, s1_u);
                  scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 1, s2_u);
                }
              }

              esimd::simd<uint16_t, 32> cur_s1 = s1_u;
              esimd::simd<uint16_t, 32> cur_s2 = s2_u;
              esimd::simd<uint16_t, 32> prev_x(0);
              for (int t = 0; t < qlen; ++t) {
                esimd::simd<uint16_t, 32> xt_u = esimd::block_load<uint16_t, 32>(
                    qkvz_ptr + static_cast<int64_t>(base_row + t) * stride_qkvz_row + ch_base, p32);
                if (write_inter) {
                  if (is_dedup_ic) {
                    if (use_u32_pair) {
                      if ((t & 1) == 0) {
                        prev_x = xt_u;
                        if (t + 1 == qlen) {
                          scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 2 + t, xt_u);
                        }
                      } else {
                        scatter_dedup_ic_pair_u32(ic_dedup_ch, stride_ic_ch, 2 + t - 1, prev_x, xt_u);
                      }
                    } else {
                      scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 2 + t, xt_u);
                    }
                  } else {
                    store_generic_ic_window(
                        ic_slot, stride_ic_step, stride_ic_ch, stride_ic_tap, t, ch_base, cur_s1, cur_s2, xt_u);
                  }
                }
                cur_s1 = cur_s2;
                cur_s2 = xt_u;

                esimd::simd<float, 32> f3 = bf16_to_fp32<32>(xt_u);
                esimd::simd<float, 32> acc = f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3 + bias;
                esimd::simd<float, 32> y = round_bf16<32>(acc / (1.0f + esimd::exp(-acc)));
                esimd::slm_block_store<float, 32>(slm_base + static_cast<uint32_t>((t * HEAD_DIM + sub) * 4), y);
                f0 = f1; f1 = f2; f2 = f3;
              }
            }
          } else if (tid == 16 || tid == 17) {
            const int h_loc = tid - 16;
            const int hv = hv0 + h_loc;
            const float neg_A = -sycl::exp(A_log_ptr[hv]);
            const float dtb   = load_fp32_or_bf16_1(dt_bias_ptr, hv, dt_bias_is_fp32);
            esimd::simd<float, 16> dec_v(1.0f), bet_v(0.0f);
            for (int t = 0; t < qlen; ++t) {
              const int64_t ba_off = static_cast<int64_t>(base_row + t) * stride_ba_row;
              const float b_val = bf16_bits_to_fp32(ba_ptr[ba_off + hv]);
              const float a_val = bf16_bits_to_fp32(ba_ptr[ba_off + Hv + hv]);
              const float x_a   = a_val + dtb;
              const float sp    = (x_a <= 20.0f) ? sycl::log(1.0f + sycl::exp(x_a)) : x_a;
              dec_v[t] = sycl::exp(neg_A * sp);
              bet_v[t] = 1.0f / (1.0f + sycl::exp(-b_val));
            }
            esimd::slm_block_store<float, 16>(h_loc == 0 ? OFF_DECAY0 : OFF_DECAY1, dec_v);
            esimd::slm_block_store<float, 16>(h_loc == 0 ? OFF_BETA0  : OFF_BETA1,  bet_v);
          }

          esimd::barrier();

          // Phase 1B: Parallel L2-norm of Q & K
          if (tid < 2 * qlen) {
            const bool is_q = (tid < qlen);
            const int t = is_q ? tid : (tid - qlen);
            const uint32_t off = (is_q ? OFF_Q : OFF_K) + static_cast<uint32_t>(t * HEAD_DIM * 4);
            esimd::simd<float, 128> vec = slm_load_128(off);
            const float inv = rsqrt_precise(hsum128(vec * vec) + 1e-6f) * (is_q ? q_scale : 1.0f);
            slm_store_128(off, vec * inv);
          }

          esimd::barrier();

          // Phase 2: Sequential hv_local = 0, 1 — ALL 64 threads, ROWS_PER_TH = 2 (16 GRFs/h ZERO SPILL!)
          const int v0 = tid * 2;
          for (int h_loc = 0; h_loc < 2; ++h_loc) {
            const int hv = hv0 + h_loc;
            const uint32_t v_slm_base = (h_loc == 0) ? OFF_V0 : OFF_V1;
            const esimd::simd<float, 16> dec_all =
                esimd::slm_block_load<float, 16>(h_loc == 0 ? OFF_DECAY0 : OFF_DECAY1);
            const esimd::simd<float, 16> bet_all =
                esimd::slm_block_load<float, 16>(h_loc == 0 ? OFF_BETA0  : OFF_BETA1);

            const int64_t s_base = static_cast<int64_t>(slot) * stride_ssm_slot
                                 + static_cast<int64_t>(hv) * (HEAD_DIM * HEAD_DIM)
                                 + static_cast<int64_t>(v0) * HEAD_DIM;
            esimd::simd<float, 128> h0 = load_state_row_fp32(ssm_state_ptr + s_base);
            esimd::simd<float, 128> h1 = load_state_row_fp32(ssm_state_ptr + s_base + HEAD_DIM);

            esimd::simd<float, 16> o0_arr(0.0f), o1_arr(0.0f);

            const int64_t is_slot_hv_base = write_inter
                                                ? (static_cast<int64_t>(inter_slot) * stride_is_slot
                                                   + static_cast<int64_t>(hv) * (HEAD_DIM * HEAD_DIM)
                                                   + static_cast<int64_t>(v0) * HEAD_DIM)
                                                : 0;

            for (int t = 0; t < qlen; ++t) {
              const esimd::simd<float, 128> q_t = slm_load_128(OFF_Q + static_cast<uint32_t>(t * HEAD_DIM * 4));
              const esimd::simd<float, 128> k_t = slm_load_128(OFF_K + static_cast<uint32_t>(t * HEAD_DIM * 4));
              const float decay = dec_all[t];
              const float beta  = bet_all[t];

              const uint32_t v_off = v_slm_base + static_cast<uint32_t>((t * HEAD_DIM + v0) * 4);
              esimd::simd<uint32_t, 2> soff;
              soff[0] = v_off;
              soff[1] = v_off + 4u;
              auto v2 = esimd::slm_gather<float, 2>(soff);

              h0 = h0 * decay;
              { const float d = (v2[0] - hsum128(h0 * k_t)) * beta; h0 = h0 + d * k_t; o0_arr[t] = hsum128(h0 * q_t); }
              h1 = h1 * decay;
              { const float d = (v2[1] - hsum128(h1 * k_t)) * beta; h1 = h1 + d * k_t; o1_arr[t] = hsum128(h1 * q_t); }

              if constexpr (!IS_VERIFY) {
                store_state_row_fp32(ssm_state_ptr + s_base, h0);
                store_state_row_fp32(ssm_state_ptr + s_base + HEAD_DIM, h1);
              } else if (write_inter) {
                const int64_t d_base = is_slot_hv_base + static_cast<int64_t>(t) * stride_is_step;
                store_state_row_fp32(inter_ssm_ptr + d_base, h0);
                store_state_row_fp32(inter_ssm_ptr + d_base + HEAD_DIM, h1);
              }
            }

            // Epilogue: stage BF16-rounded o into v_slm_base -> 1 barrier -> 128-wide RMSNormGated!
            esimd::barrier();
            o0_arr = round_bf16<16>(o0_arr);
            o1_arr = round_bf16<16>(o1_arr);
            for (int t = 0; t < qlen; ++t) {
              const uint32_t o_off = v_slm_base + static_cast<uint32_t>((t * HEAD_DIM + v0) * 4);
              esimd::simd<uint32_t, 2> soff;
              soff[0] = o_off;
              soff[1] = o_off + 4u;
              esimd::simd<float, 2> ov;
              ov[0] = o0_arr[t];
              ov[1] = o1_arr[t];
              esimd::slm_scatter<float, 2>(soff, ov);
            }
            esimd::barrier();

            if (tid < step_cap) {
              const int t = tid;
              const int row_t = base_row + t;
              const int64_t out_off = (static_cast<int64_t>(row_t) * Hv + hv) * HEAD_DIM;
              if (t >= qlen) {
                esimd::simd<uint16_t, 128> z128(0);
                esimd::block_store<uint16_t, 128>(out_ptr + out_off, z128, p64);
              } else {
                esimd::simd<float, 128> x = slm_load_128(v_slm_base + static_cast<uint32_t>(t * HEAD_DIM * 4));
                const float rstd = rsqrt_precise(hsum128(x * x) * (1.0f / 128.0f) + eps);
                const int64_t z_off = static_cast<int64_t>(row_t) * stride_qkvz_row
                                    + conv_dim + static_cast<int64_t>(hv) * HEAD_DIM;
                esimd::simd<float, 128> z = bf16_to_fp32<128>(esimd::block_load<uint16_t, 128>(qkvz_ptr + z_off, p32));
                esimd::simd<float, 128> w;
                if (norm_w_is_fp32) {
                  const float* wp = reinterpret_cast<const float*>(norm_w_ptr);
                  w.select<64, 1>(0)  = esimd::block_load<float, 64>(wp, p64);
                  w.select<64, 1>(64) = esimd::block_load<float, 64>(wp + 64, p64);
                } else {
                  w = bf16_to_fp32<128>(esimd::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t*>(norm_w_ptr), p64));
                }
                esimd::simd<float, 128> gate;
                if constexpr (IS_SIGMOID) {
                  gate = 1.0f / (1.0f + esimd::exp(-z));
                } else {
                  gate = z / (1.0f + esimd::exp(-z));
                }
                esimd::simd<uint16_t, 128> y = fp32_to_bf16_rne<128>((x * rstd) * w * gate);
                esimd::block_store<uint16_t, 128>(out_ptr + out_off, y, p64);
              }
            }
          }
        });
  });
}

// ============================================================================
// Mode 3 (`2k_sv4`) — 3-Kernel Split-V4 Rescue for TP=4 Verify B=1 (32 WGs across 32 Xe2 cores)
//   K1: 4-th/head zero-spill Conv1D + L2-norm + Decay/Beta
//   K2: Split-V4 (NV=4, 16 th/WG, ROWS_PER_TH=2 -> 16 GRFs/h ZERO SPILL!)
//   K3: 1-pass overlapped-load ESIMD RMSNormGated (with zero-row & sum_sq==0 NaN guards)
// ============================================================================
template <bool IS_VERIFY>
struct SglGdnConv1dFastTag {};

template <bool IS_VERIFY>
void launch_sgl_conv1d_fast(
    sycl::queue& q,
    float* qkv_out_ptr,                 // [B * D, conv_dim] fp32
    float* decay_beta_ptr,              // [B * D, Hv, 2] fp32
    const uint16_t* qkvz_ptr,
    const uint16_t* ba_ptr,
    uint16_t* conv_state_ptr,
    uint16_t* inter_conv_ptr,
    const uint16_t* conv_w_ptr,
    const uint16_t* conv_bias_ptr,
    const float* A_log_ptr,
    const void* dt_bias_ptr,
    bool dt_bias_is_fp32,
    const int32_t* cache_indices_ptr,
    const int32_t* inter_indices_ptr,
    const int32_t* qsl_ptr,
    int B, int D, int Hk, int Hv,
    int num_slots, int num_inter_slots,
    int64_t stride_qkvz_row,
    int64_t stride_ba_row,
    int64_t stride_conv_slot,
    int64_t stride_ic_slot,
    int64_t stride_ic_step,
    int64_t stride_ic_ch,
    int64_t stride_ic_tap,
    bool is_dedup_ic) {
  constexpr int WG_SIZE = 4;
  constexpr uint32_t OFF_Y  = 0;
  constexpr uint32_t OFF_SQ = 8192;
  constexpr uint32_t SLM_BYTES = 8448;
  const int num_heads_total = 2 * Hk + Hv;
  const int conv_dim = num_heads_total * HEAD_DIM;
  const int num_wgs = B * num_heads_total;
  const float q_scale = 0.08838834764831845f;

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglGdnConv1dFastTag<IS_VERIFY>>(
        sycl::nd_range<1>(num_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<SLM_BYTES>();

          const int wg_id  = static_cast<int>(item.get_group(0));
          const int tid    = static_cast<int>(item.get_local_id(0));
          const int req    = wg_id / num_heads_total;
          const int hd_idx = wg_id - req * num_heads_total;
          const int ch_base = hd_idx * HEAD_DIM + tid * 32;
          const bool is_q  = (hd_idx < Hk);
          const bool is_k  = (hd_idx >= Hk && hd_idx < 2 * Hk);
          const bool is_v  = (hd_idx >= 2 * Hk);
          const int step_cap = IS_VERIFY ? D : 1;
          const int base_row = req * step_cap;

          const int slot = cache_indices_ptr[req];
          int qlen = step_cap;
          if (qsl_ptr != nullptr) {
            const int q = qsl_ptr[req + 1] - qsl_ptr[req];
            if (q < qlen) qlen = q;
          }
          if (slot < 0 || slot >= num_slots || qlen <= 0) return;

          int inter_slot = -1;
          bool write_inter = false;
          if constexpr (IS_VERIFY) {
            inter_slot = inter_indices_ptr[req];
            write_inter = (inter_slot >= 0 && inter_slot < num_inter_slots);
          }

          esimd::properties p64{esimd::alignment<64>};
          esimd::properties p32{esimd::alignment<32>};

          esimd::simd<uint16_t, 128> w_raw =
              esimd::block_load<uint16_t, 128>(conv_w_ptr + static_cast<int64_t>(ch_base) * CONV_W, p64);
          esimd::simd<float, 32> w0 = bf16_to_fp32<32>(w_raw.select<32, 4>(0));
          esimd::simd<float, 32> w1 = bf16_to_fp32<32>(w_raw.select<32, 4>(1));
          esimd::simd<float, 32> w2 = bf16_to_fp32<32>(w_raw.select<32, 4>(2));
          esimd::simd<float, 32> w3 = bf16_to_fp32<32>(w_raw.select<32, 4>(3));
          esimd::simd<float, 32> bias(0.0f);
          if (conv_bias_ptr != nullptr) {
            bias = bf16_to_fp32<32>(esimd::block_load<uint16_t, 32>(conv_bias_ptr + ch_base, p64));
          }

          uint16_t* cs_ch = conv_state_ptr + static_cast<int64_t>(slot) * stride_conv_slot + static_cast<int64_t>(ch_base) * 3;
          esimd::simd<uint16_t, 32> s0_u, s1_u, s2_u;
          load_conv_state_32x3(cs_ch, s0_u, s1_u, s2_u);

          esimd::simd<float, 32> f0 = bf16_to_fp32<32>(s0_u);
          esimd::simd<float, 32> f1 = bf16_to_fp32<32>(s1_u);
          esimd::simd<float, 32> f2 = bf16_to_fp32<32>(s2_u);

          float neg_A = 0.0f, dtb = 0.0f;
          const int hv = hd_idx - 2 * Hk;
          if (is_v && tid == 0) {
            neg_A = -sycl::exp(A_log_ptr[hv]);
            dtb   = load_fp32_or_bf16_1(dt_bias_ptr, hv, dt_bias_is_fp32);
          }

          uint16_t* ic_slot = (IS_VERIFY && write_inter)
                                  ? (inter_conv_ptr + static_cast<int64_t>(inter_slot) * stride_ic_slot)
                                  : nullptr;
          uint16_t* ic_dedup_ch = (IS_VERIFY && write_inter) ? (ic_slot + static_cast<int64_t>(ch_base) * stride_ic_ch) : nullptr;
          const bool use_u32_pair = IS_VERIFY && write_inter && is_dedup_ic && ((stride_ic_ch & 1) == 0) &&
                                    ((reinterpret_cast<uintptr_t>(ic_dedup_ch) & 3u) == 0u);
          if constexpr (IS_VERIFY) {
            if (write_inter && is_dedup_ic) {
              if (use_u32_pair) {
                scatter_dedup_ic_pair_u32(ic_dedup_ch, stride_ic_ch, 0, s1_u, s2_u);
              } else {
                scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 0, s1_u);
                scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 1, s2_u);
              }
            }
          }

          esimd::simd<uint16_t, 32> cur_s1 = s1_u;
          esimd::simd<uint16_t, 32> cur_s2 = s2_u;
          esimd::simd<uint16_t, 32> prev_x(0);
          esimd::simd<float, 16> my_sq_vec(0.0f);

          for (int t = 0; t < qlen; ++t) {
            const int row_t = base_row + t;
            esimd::simd<uint16_t, 32> xt_u =
                esimd::block_load<uint16_t, 32>(qkvz_ptr + static_cast<int64_t>(row_t) * stride_qkvz_row + ch_base, p32);
            if constexpr (!IS_VERIFY) {
              store_conv_state_32x3(cs_ch, cur_s1, cur_s2, xt_u);
            } else if (write_inter) {
              if (is_dedup_ic) {
                if (use_u32_pair) {
                  if ((t & 1) == 0) {
                    prev_x = xt_u;
                    if (t + 1 == qlen) {
                      scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 2 + t, xt_u);
                    }
                  } else {
                    scatter_dedup_ic_pair_u32(ic_dedup_ch, stride_ic_ch, 2 + t - 1, prev_x, xt_u);
                  }
                } else {
                  scatter_dedup_ic_col(ic_dedup_ch, stride_ic_ch, 2 + t, xt_u);
                }
              } else {
                store_generic_ic_window(
                    ic_slot, stride_ic_step, stride_ic_ch, stride_ic_tap, t, ch_base, cur_s1, cur_s2, xt_u);
              }
            }
            cur_s1 = cur_s2;
            cur_s2 = xt_u;

            esimd::simd<float, 32> f3 = bf16_to_fp32<32>(xt_u);
            esimd::simd<float, 32> acc = f0 * w0 + f1 * w1 + f2 * w2 + f3 * w3 + bias;
            esimd::simd<float, 32> y = round_bf16<32>(acc / (1.0f + esimd::exp(-acc)));

            if (is_v) {
              esimd::block_store<float, 32>(qkv_out_ptr + static_cast<int64_t>(row_t) * conv_dim + ch_base, y, p64);
              if (tid == 0) {
                const int64_t ba_off = static_cast<int64_t>(row_t) * stride_ba_row;
                const float b_val = bf16_bits_to_fp32(ba_ptr[ba_off + hv]);
                const float a_val = bf16_bits_to_fp32(ba_ptr[ba_off + Hv + hv]);
                const float x_a   = a_val + dtb;
                const float sp    = (x_a <= 20.0f) ? sycl::log(1.0f + sycl::exp(x_a)) : x_a;
                esimd::simd<float, 2> db;
                db[0] = sycl::exp(neg_A * sp);
                db[1] = 1.0f / (1.0f + sycl::exp(-b_val));
                esimd::properties p8{esimd::alignment<8>};
                esimd::block_store<float, 2>(decay_beta_ptr + (static_cast<int64_t>(row_t) * Hv + hv) * 2, db, p8);
              }
            } else {
              esimd::slm_block_store<float, 32>(OFF_Y + static_cast<uint32_t>((t * HEAD_DIM + tid * 32) * 4), y);
              esimd::simd<float, 32> y2 = y * y;
              esimd::simd<float, 16> s16 = y2.select<16, 1>(0) + y2.select<16, 1>(16);
              esimd::simd<float, 8>  s8  = s16.select<8, 1>(0) + s16.select<8, 1>(8);
              esimd::simd<float, 4>  s4  = s8.select<4, 1>(0)  + s8.select<4, 1>(4);
              my_sq_vec[t] = (s4[0] + s4[1]) + (s4[2] + s4[3]);
            }
            f0 = f1; f1 = f2; f2 = f3;
          }

          if (is_q || is_k) {
            esimd::slm_block_store<float, 16>(OFF_SQ + static_cast<uint32_t>(tid * 64), my_sq_vec);
            esimd::barrier();
            esimd::simd<float, 16> sq0 = esimd::slm_block_load<float, 16>(OFF_SQ + 0);
            esimd::simd<float, 16> sq1 = esimd::slm_block_load<float, 16>(OFF_SQ + 64);
            esimd::simd<float, 16> sq2 = esimd::slm_block_load<float, 16>(OFF_SQ + 128);
            esimd::simd<float, 16> sq3 = esimd::slm_block_load<float, 16>(OFF_SQ + 192);
            esimd::simd<float, 16> tot_sq = (sq0 + sq1) + (sq2 + sq3);
            for (int t = 0; t < qlen; ++t) {
              const int row_t = base_row + t;
              const float inv = rsqrt_precise(tot_sq[t] + 1e-6f) * (is_q ? q_scale : 1.0f);
              esimd::simd<float, 32> y =
                  esimd::slm_block_load<float, 32>(OFF_Y + static_cast<uint32_t>((t * HEAD_DIM + tid * 32) * 4));
              esimd::block_store<float, 32>(
                  qkv_out_ptr + static_cast<int64_t>(row_t) * conv_dim + ch_base, y * inv, p64);
            }
          }
        });
  });
}

template <bool IS_VERIFY, int NV>
struct SglGdnSplitVFastTag {};

template <bool IS_VERIFY, int NV>
void launch_sgl_gdn_splitv_fast(
    sycl::queue& q,
    uint16_t* core_out_ptr,
    const float* qkv_norm_ptr,
    const float* decay_beta_ptr,
    float* ssm_state_ptr,
    float* inter_ssm_ptr,
    const int32_t* cache_indices_ptr,
    const int32_t* inter_indices_ptr,
    const int32_t* qsl_ptr,
    int B, int D, int Hk, int Hv,
    int num_slots, int num_inter_slots,
    int64_t stride_ssm_slot,
    int64_t stride_is_slot,
    int64_t stride_is_step) {
  constexpr int BV = HEAD_DIM / NV;
  constexpr int ROWS_PER_TH = 2;
  constexpr int WG_SIZE = BV / ROWS_PER_TH; // 32 (NV=2) or 16 (NV=4)
  const int conv_dim = (2 * Hk + Hv) * HEAD_DIM;
  const int v_per_k = Hv / Hk;
  const int num_wgs = B * Hv * NV;

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglGdnSplitVFastTag<IS_VERIFY, NV>>(
        sycl::nd_range<1>(num_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int wg_id = static_cast<int>(item.get_group(0));
          const int tid   = static_cast<int>(item.get_local_id(0));
          const int iv    = wg_id % NV;
          const int tmp   = wg_id / NV;
          const int hv    = tmp % Hv;
          const int req   = tmp / Hv;
          const int hk    = hv / v_per_k;
          const int v0    = iv * BV + tid * ROWS_PER_TH;
          const int step_cap = IS_VERIFY ? D : 1;
          const int base_row = req * step_cap;

          const int slot = cache_indices_ptr[req];
          int qlen = step_cap;
          if (qsl_ptr != nullptr) {
            const int q = qsl_ptr[req + 1] - qsl_ptr[req];
            if (q < qlen) qlen = q;
          }
          if (qlen < 0) qlen = 0;

          esimd::properties p4{esimd::alignment<4>};
          if (slot < 0 || slot >= num_slots || qlen == 0) {
            esimd::simd<uint32_t, 1> z1(0u);
            for (int t = 0; t < step_cap; ++t) {
              uint16_t* dp = core_out_ptr + (static_cast<int64_t>(base_row + t) * Hv + hv) * HEAD_DIM + v0;
              esimd::block_store<uint32_t, 1>(reinterpret_cast<uint32_t*>(dp), z1, p4);
            }
            return;
          }

          int inter_slot = -1;
          bool write_inter = false;
          if constexpr (IS_VERIFY) {
            inter_slot = inter_indices_ptr[req];
            write_inter = (inter_slot >= 0 && inter_slot < num_inter_slots);
          }

          const int64_t s_base = static_cast<int64_t>(slot) * stride_ssm_slot
                               + static_cast<int64_t>(hv) * (HEAD_DIM * HEAD_DIM)
                               + static_cast<int64_t>(v0) * HEAD_DIM;
          esimd::simd<float, 128> h0 = load_state_row_fp32(ssm_state_ptr + s_base);
          esimd::simd<float, 128> h1 = load_state_row_fp32(ssm_state_ptr + s_base + HEAD_DIM);

          const int64_t is_slot_hv_base = write_inter
                                              ? (static_cast<int64_t>(inter_slot) * stride_is_slot
                                                 + static_cast<int64_t>(hv) * (HEAD_DIM * HEAD_DIM)
                                                 + static_cast<int64_t>(v0) * HEAD_DIM)
                                              : 0;

          esimd::properties p64{esimd::alignment<64>};
          esimd::properties p8{esimd::alignment<8>};

          for (int t = 0; t < qlen; ++t) {
            const int row_t = base_row + t;
            const float* qkv_row = qkv_norm_ptr + static_cast<int64_t>(row_t) * conv_dim;
            esimd::simd<float, 128> q_t, k_t;
            q_t.select<64, 1>(0)  = esimd::block_load<float, 64>(qkv_row + hk * HEAD_DIM, p64);
            q_t.select<64, 1>(64) = esimd::block_load<float, 64>(qkv_row + hk * HEAD_DIM + 64, p64);
            k_t.select<64, 1>(0)  = esimd::block_load<float, 64>(qkv_row + (Hk + hk) * HEAD_DIM, p64);
            k_t.select<64, 1>(64) = esimd::block_load<float, 64>(qkv_row + (Hk + hk) * HEAD_DIM + 64, p64);
            const float vt0 = qkv_row[(2 * Hk + hv) * HEAD_DIM + v0];
            const float vt1 = qkv_row[(2 * Hk + hv) * HEAD_DIM + v0 + 1];

            const esimd::simd<float, 2> db =
                esimd::block_load<float, 2>(decay_beta_ptr + (static_cast<int64_t>(row_t) * Hv + hv) * 2, p8);
            const float decay = db[0];
            const float beta  = db[1];

            h0 = h0 * decay;
            { const float d = (vt0 - hsum128(h0 * k_t)) * beta; h0 = h0 + d * k_t; }
            const float o0 = hsum128(h0 * q_t);

            h1 = h1 * decay;
            { const float d = (vt1 - hsum128(h1 * k_t)) * beta; h1 = h1 + d * k_t; }
            const float o1 = hsum128(h1 * q_t);

            if constexpr (!IS_VERIFY) {
              store_state_row_fp32(ssm_state_ptr + s_base, h0);
              store_state_row_fp32(ssm_state_ptr + s_base + HEAD_DIM, h1);
            } else if (write_inter) {
              const int64_t d_base = is_slot_hv_base + static_cast<int64_t>(t) * stride_is_step;
              store_state_row_fp32(inter_ssm_ptr + d_base, h0);
              store_state_row_fp32(inter_ssm_ptr + d_base + HEAD_DIM, h1);
            }

            esimd::simd<float, 2> o2;
            o2[0] = o0; o2[1] = o1;
            esimd::simd<uint16_t, 2> b2 = fp32_to_bf16_rne<2>(o2);
            esimd::simd<uint32_t, 1> u1 = b2.bit_cast_view<uint32_t>();
            uint16_t* dp = core_out_ptr + (static_cast<int64_t>(row_t) * Hv + hv) * HEAD_DIM + v0;
            esimd::block_store<uint32_t, 1>(reinterpret_cast<uint32_t*>(dp), u1, p4);
          }

          if (qlen < step_cap) {
            esimd::simd<uint32_t, 1> z1(0u);
            for (int t = qlen; t < step_cap; ++t) {
              uint16_t* dp = core_out_ptr + (static_cast<int64_t>(base_row + t) * Hv + hv) * HEAD_DIM + v0;
              esimd::block_store<uint32_t, 1>(reinterpret_cast<uint32_t*>(dp), z1, p4);
            }
          }
        });
  });
}

template <bool IS_SIGMOID>
struct SglEsimdRmsNormGatedTag {};

template <bool IS_SIGMOID>
void launch_sgl_rmsnorm_gated(
    sycl::queue& q,
    uint16_t* out_ptr,
    const uint16_t* core_in_ptr,
    const uint16_t* qkvz_ptr,
    const void* norm_w_ptr,
    bool norm_w_is_fp32,
    float eps,
    int M, int Hv, int conv_dim, int64_t stride_qkvz_row) {
  const int total_heads = M * Hv;
  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglEsimdRmsNormGatedTag<IS_SIGMOID>>(
        sycl::range<1>(total_heads),
        [=](sycl::id<1> idx) SYCL_ESIMD_KERNEL {
          const int id  = static_cast<int>(idx[0]);
          const int row = id / Hv;
          const int hv  = id - row * Hv;
          esimd::properties p64{esimd::alignment<64>};
          esimd::properties p32{esimd::alignment<32>};

          const int64_t off = (static_cast<int64_t>(row) * Hv + hv) * HEAD_DIM;
          const int64_t z_off = static_cast<int64_t>(row) * stride_qkvz_row + conv_dim + static_cast<int64_t>(hv) * HEAD_DIM;

          // Overlap all 3 in-bounds loads in parallel; K2 guarantees every row in [0, M) is finite
          // (padded/inactive rows were zeroed by K2 -> sum_sq == 0.0f skips multiplying by NaN z).
          esimd::simd<float, 128> x = bf16_to_fp32<128>(esimd::block_load<uint16_t, 128>(core_in_ptr + off, p64));
          esimd::simd<float, 128> z = bf16_to_fp32<128>(esimd::block_load<uint16_t, 128>(qkvz_ptr + z_off, p32));
          esimd::simd<float, 128> w;
          if (norm_w_is_fp32) {
            const float* wp = reinterpret_cast<const float*>(norm_w_ptr);
            w.select<64, 1>(0)  = esimd::block_load<float, 64>(wp, p64);
            w.select<64, 1>(64) = esimd::block_load<float, 64>(wp + 64, p64);
          } else {
            w = bf16_to_fp32<128>(esimd::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t*>(norm_w_ptr), p64));
          }

          const float sum_sq = hsum128(x * x);
          if (sum_sq == 0.0f) {
            esimd::simd<uint16_t, 128> z128(0);
            esimd::block_store<uint16_t, 128>(out_ptr + off, z128, p64);
            return;
          }

          const float rstd = rsqrt_precise(sum_sq * (1.0f / 128.0f) + eps);
          esimd::simd<float, 128> gate;
          if constexpr (IS_SIGMOID) {
            gate = 1.0f / (1.0f + esimd::exp(-z));
          } else {
            gate = z / (1.0f + esimd::exp(-z));
          }
          esimd::simd<uint16_t, 128> y = fp32_to_bf16_rne<128>((x * rstd) * w * gate);
          esimd::block_store<uint16_t, 128>(out_ptr + off, y, p64);
        });
  });
}

// ============================================================================
// Common Host Validation + Dispatch Helpers
// ============================================================================
void check_common_tensors(
    const torch::Tensor& out,
    const torch::Tensor& projected_qkvz,
    const torch::Tensor& projected_ba,
    const torch::Tensor& conv_state,
    const torch::Tensor& ssm_state,
    const torch::Tensor& conv_weights,
    const c10::optional<torch::Tensor>& conv_bias,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& norm_weight,
    const torch::Tensor& cache_indices,
    const c10::optional<torch::Tensor>& query_start_loc,
    int B, int M, int Hk, int Hv) {
  TORCH_CHECK(out.is_xpu() && out.is_contiguous() && out.dtype() == torch::kBFloat16);
  TORCH_CHECK(out.dim() == 3 && out.size(0) == M && out.size(1) == Hv && out.size(2) == HEAD_DIM);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 64) == 0, "out must be 64B aligned");

  TORCH_CHECK(projected_qkvz.is_xpu() && projected_qkvz.dim() == 2 &&
              projected_qkvz.dtype() == torch::kBFloat16 && projected_qkvz.stride(1) == 1);
  TORCH_CHECK(projected_qkvz.size(0) >= M);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(projected_qkvz.data_ptr()) % 32) == 0 &&
              (projected_qkvz.stride(0) % 16) == 0,
              "projected_qkvz rows must be 32B aligned (supports TP=4 3088 fused stride)");

  TORCH_CHECK(projected_ba.is_xpu() && projected_ba.dim() == 2 &&
              projected_ba.dtype() == torch::kBFloat16 && projected_ba.stride(1) == 1);
  TORCH_CHECK(projected_ba.size(0) >= M && projected_ba.size(1) >= 2 * Hv);

  const int conv_dim = (2 * Hk + Hv) * HEAD_DIM;
  TORCH_CHECK(Hv % Hk == 0 && projected_qkvz.size(1) >= conv_dim + Hv * HEAD_DIM);

  TORCH_CHECK(conv_state.is_xpu() && conv_state.dim() == 3 && conv_state.dtype() == torch::kBFloat16 &&
              conv_state.size(1) == conv_dim && conv_state.size(2) == (CONV_W - 1) &&
              conv_state.stride(2) == 1 && conv_state.stride(1) == (CONV_W - 1) &&
              (conv_state.stride(0) % 8) == 0 &&
              (reinterpret_cast<uintptr_t>(conv_state.data_ptr()) % 16) == 0,
              "conv_state must be BF16 [slots, conv_dim, 3] with 16B-aligned slot stride");

  TORCH_CHECK(ssm_state.is_xpu() && ssm_state.dim() == 4 && ssm_state.dtype() == torch::kFloat32 &&
              ssm_state.size(1) == Hv && ssm_state.size(2) == HEAD_DIM && ssm_state.size(3) == HEAD_DIM &&
              ssm_state.stride(3) == 1 && ssm_state.stride(2) == HEAD_DIM &&
              ssm_state.stride(1) == HEAD_DIM * HEAD_DIM && (ssm_state.stride(0) % 16) == 0 &&
              (reinterpret_cast<uintptr_t>(ssm_state.data_ptr()) % 64) == 0,
              "ssm_state must be FP32 [slots, Hv, 128, 128] with 64B-aligned slot stride");

  TORCH_CHECK(conv_weights.is_xpu() && conv_weights.is_contiguous() &&
              conv_weights.dtype() == torch::kBFloat16 &&
              conv_weights.dim() == 2 && conv_weights.size(0) == conv_dim && conv_weights.size(1) == CONV_W &&
              (reinterpret_cast<uintptr_t>(conv_weights.data_ptr()) % 64) == 0);
  if (conv_bias.has_value() && conv_bias.value().defined()) {
    TORCH_CHECK(conv_bias.value().is_xpu() && conv_bias.value().is_contiguous() &&
                conv_bias.value().dtype() == torch::kBFloat16 && conv_bias.value().numel() == conv_dim &&
                (reinterpret_cast<uintptr_t>(conv_bias.value().data_ptr()) % 64) == 0);
  }
  TORCH_CHECK(A_log.is_xpu() && A_log.is_contiguous() && A_log.dtype() == torch::kFloat32 && A_log.numel() == Hv);
  TORCH_CHECK(dt_bias.is_xpu() && dt_bias.is_contiguous() && dt_bias.numel() == Hv &&
              (dt_bias.dtype() == torch::kBFloat16 || dt_bias.dtype() == torch::kFloat32));
  TORCH_CHECK(norm_weight.is_xpu() && norm_weight.is_contiguous() && norm_weight.numel() == HEAD_DIM &&
              (norm_weight.dtype() == torch::kBFloat16 || norm_weight.dtype() == torch::kFloat32) &&
              (reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) % 64) == 0);

  TORCH_CHECK(cache_indices.is_xpu() && cache_indices.is_contiguous() &&
              cache_indices.dtype() == torch::kInt32 && cache_indices.numel() >= B);
  if (query_start_loc.has_value() && query_start_loc.value().defined()) {
    TORCH_CHECK(query_start_loc.value().is_xpu() && query_start_loc.value().is_contiguous() &&
                query_start_loc.value().dtype() == torch::kInt32 && query_start_loc.value().numel() >= B + 1);
  }
}

void gdn_fused_decode_sgl(
    torch::Tensor out,                                // [B, Hv, 128] bf16
    torch::Tensor projected_qkvz,                     // [B, >=conv_dim+Hv*128] bf16
    torch::Tensor projected_ba,                       // [B, >=2*Hv] bf16
    torch::Tensor conv_state,                         // [num_slots, conv_dim, 3] bf16 (in-place)
    torch::Tensor ssm_state,                          // [num_slots, Hv, 128, 128] fp32 (in-place)
    torch::Tensor conv_weights,                       // [conv_dim, 4] bf16
    c10::optional<torch::Tensor> conv_bias,           // optional [conv_dim] bf16
    torch::Tensor A_log,                              // [Hv] fp32
    torch::Tensor dt_bias,                            // [Hv] bf16/fp32
    torch::Tensor norm_weight,                        // [128] bf16/fp32
    double eps,
    bool is_sigmoid_gate,
    torch::Tensor cache_indices,                      // [>=B] int32 (<0 = PAD_SLOT_ID)
    c10::optional<torch::Tensor> query_start_loc,     // optional [>=B+1] int32
    int Hk,
    int Hv,
    int mode,                                         // -1=auto, 0=1k_zs, 2=2k_sv2, 3=2k_sv4
    c10::optional<torch::Tensor> scratch_qkv_fp32,
    c10::optional<torch::Tensor> scratch_db_fp32) {
  const int B = static_cast<int>(out.size(0));
  if (B <= 0) return;
  check_common_tensors(
      out, projected_qkvz, projected_ba, conv_state, ssm_state, conv_weights, conv_bias,
      A_log, dt_bias, norm_weight, cache_indices, query_start_loc, B, B, Hk, Hv);

  int m = mode;
  if (m < 0) {
    m = (Hv == 2 * Hk) ? 0 : 3;
  }
  if (m == 0) {
    TORCH_CHECK(Hv == 2 * Hk, "mode 0 (1k_zs) requires Hv == 2 * Hk");
  }

  const int num_slots = static_cast<int>(ssm_state.size(0));
  TORCH_CHECK(conv_state.size(0) >= num_slots);
  const int conv_dim = (2 * Hk + Hv) * HEAD_DIM;

  auto& q = c10::xpu::getCurrentXPUStream(out.device().index()).queue();
  auto* out_p  = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto* qkvz_p = reinterpret_cast<const uint16_t*>(projected_qkvz.data_ptr());
  auto* ba_p   = reinterpret_cast<const uint16_t*>(projected_ba.data_ptr());
  auto* cs_p   = reinterpret_cast<uint16_t*>(conv_state.data_ptr());
  auto* ss_p   = ssm_state.data_ptr<float>();
  auto* cw_p   = reinterpret_cast<const uint16_t*>(conv_weights.data_ptr());
  const uint16_t* cb_p = (conv_bias.has_value() && conv_bias.value().defined())
                             ? reinterpret_cast<const uint16_t*>(conv_bias.value().data_ptr())
                             : nullptr;
  auto* alog_p = A_log.data_ptr<float>();
  const bool dtb_fp32 = (dt_bias.dtype() == torch::kFloat32);
  const void* dtb_p   = dt_bias.data_ptr();
  const bool nw_fp32  = (norm_weight.dtype() == torch::kFloat32);
  const void* nw_p    = norm_weight.data_ptr();
  auto* ci_p   = cache_indices.data_ptr<int32_t>();
  const int32_t* qsl_p = (query_start_loc.has_value() && query_start_loc.value().defined())
                             ? query_start_loc.value().data_ptr<int32_t>()
                             : nullptr;

  const int64_t sq_row  = projected_qkvz.stride(0);
  const int64_t sba_row = projected_ba.stride(0);
  const int64_t sc_slot = conv_state.stride(0);
  const int64_t ss_slot = ssm_state.stride(0);

  if (m == 0) {
    if (is_sigmoid_gate) {
      launch_sgl_gdn_1k_zerospill<false, true>(
          q, out_p, qkvz_p, ba_p, cs_p, ss_p, nullptr, nullptr, cw_p, cb_p, alog_p,
          dtb_p, dtb_fp32, nw_p, nw_fp32, static_cast<float>(eps),
          ci_p, nullptr, qsl_p, B, 1, Hk, Hv, num_slots, 0,
          sq_row, sba_row, sc_slot, ss_slot, 0, 0, 0, 0, false, 0, 0);
    } else {
      launch_sgl_gdn_1k_zerospill<false, false>(
          q, out_p, qkvz_p, ba_p, cs_p, ss_p, nullptr, nullptr, cw_p, cb_p, alog_p,
          dtb_p, dtb_fp32, nw_p, nw_fp32, static_cast<float>(eps),
          ci_p, nullptr, qsl_p, B, 1, Hk, Hv, num_slots, 0,
          sq_row, sba_row, sc_slot, ss_slot, 0, 0, 0, 0, false, 0, 0);
    }
    return;
  }

  torch::Tensor qkv_buf = (scratch_qkv_fp32.has_value() && scratch_qkv_fp32.value().defined())
                              ? scratch_qkv_fp32.value()
                              : torch::empty({B, conv_dim}, ssm_state.options());
  torch::Tensor db_buf = (scratch_db_fp32.has_value() && scratch_db_fp32.value().defined())
                             ? scratch_db_fp32.value()
                             : torch::empty({B, Hv, 2}, ssm_state.options());
  TORCH_CHECK(qkv_buf.numel() >= static_cast<int64_t>(B) * conv_dim &&
              (reinterpret_cast<uintptr_t>(qkv_buf.data_ptr()) % 64) == 0);
  TORCH_CHECK(db_buf.numel() >= static_cast<int64_t>(B) * Hv * 2 &&
              (reinterpret_cast<uintptr_t>(db_buf.data_ptr()) % 8) == 0);
  float* qkv_p = qkv_buf.data_ptr<float>();
  float* db_p  = db_buf.data_ptr<float>();

  launch_sgl_conv1d_fast<false>(
      q, qkv_p, db_p, qkvz_p, ba_p, cs_p, nullptr, cw_p, cb_p, alog_p, dtb_p, dtb_fp32,
      ci_p, nullptr, qsl_p, B, 1, Hk, Hv, num_slots, 0,
      sq_row, sba_row, sc_slot, 0, 0, 0, 0, false);

  if (m == 2) {
    launch_sgl_gdn_splitv_fast<false, 2>(
        q, out_p, qkv_p, db_p, ss_p, nullptr, ci_p, nullptr, qsl_p,
        B, 1, Hk, Hv, num_slots, 0, ss_slot, 0, 0);
  } else {
    launch_sgl_gdn_splitv_fast<false, 4>(
        q, out_p, qkv_p, db_p, ss_p, nullptr, ci_p, nullptr, qsl_p,
        B, 1, Hk, Hv, num_slots, 0, ss_slot, 0, 0);
  }

  if (is_sigmoid_gate) {
    launch_sgl_rmsnorm_gated<true>(q, out_p, out_p, qkvz_p, nw_p, nw_fp32, static_cast<float>(eps), B, Hv, conv_dim, sq_row);
  } else {
    launch_sgl_rmsnorm_gated<false>(q, out_p, out_p, qkvz_p, nw_p, nw_fp32, static_cast<float>(eps), B, Hv, conv_dim, sq_row);
  }
}

void gdn_fused_verify_sgl(
    torch::Tensor out,                                // [B * D, Hv, 128] bf16
    torch::Tensor projected_qkvz,                     // [B * D, >=conv_dim+Hv*128] bf16
    torch::Tensor projected_ba,                       // [B * D, >=2*Hv] bf16
    torch::Tensor conv_state,                         // [num_slots, conv_dim, 3] bf16 (READ-ONLY)
    torch::Tensor ssm_state,                          // [num_slots, Hv, 128, 128] fp32 (READ-ONLY)
    torch::Tensor inter_conv,                         // [num_inter_slots, >=D, conv_dim, 3] bf16 (dedup or dense)
    torch::Tensor inter_ssm,                          // [num_inter_slots, >=D, Hv, 128, 128] fp32
    torch::Tensor conv_weights,                       // [conv_dim, 4] bf16
    c10::optional<torch::Tensor> conv_bias,           // optional [conv_dim] bf16
    torch::Tensor A_log,                              // [Hv] fp32
    torch::Tensor dt_bias,                            // [Hv] bf16/fp32
    torch::Tensor norm_weight,                        // [128] bf16/fp32
    double eps,
    bool is_sigmoid_gate,
    torch::Tensor cache_indices,                      // [>=B] int32 (<0 = PAD_SLOT_ID)
    torch::Tensor inter_state_indices,                // [>=B] int32 (0-based!)
    c10::optional<torch::Tensor> query_start_loc,     // optional [>=B+1] int32
    int B,
    int D,
    int Hk,
    int Hv,
    int mode,                                         // -1=auto, 0=1k_zs, 2=2k_sv2, 3=2k_sv4
    c10::optional<torch::Tensor> scratch_qkv_fp32,
    c10::optional<torch::Tensor> scratch_db_fp32) {
  if (B <= 0 || D <= 0) return;
  TORCH_CHECK(D <= MAX_D, "verify draft_token_num D must be <= 16");
  const int M = B * D;
  check_common_tensors(
      out, projected_qkvz, projected_ba, conv_state, ssm_state, conv_weights, conv_bias,
      A_log, dt_bias, norm_weight, cache_indices, query_start_loc, B, M, Hk, Hv);

  const int conv_dim = (2 * Hk + Hv) * HEAD_DIM;
  TORCH_CHECK(inter_conv.is_xpu() && inter_conv.dim() == 4 && inter_conv.dtype() == torch::kBFloat16 &&
              inter_conv.size(1) >= D && inter_conv.size(2) == conv_dim && inter_conv.size(3) == (CONV_W - 1));
  TORCH_CHECK(inter_ssm.is_xpu() && inter_ssm.dim() == 5 && inter_ssm.dtype() == torch::kFloat32 &&
              inter_ssm.size(1) >= D && inter_ssm.size(2) == Hv &&
              inter_ssm.size(3) == HEAD_DIM && inter_ssm.size(4) == HEAD_DIM &&
              inter_ssm.stride(4) == 1 && inter_ssm.stride(3) == HEAD_DIM &&
              inter_ssm.stride(2) == HEAD_DIM * HEAD_DIM &&
              (inter_ssm.stride(1) % 16) == 0 && (inter_ssm.stride(0) % 16) == 0 &&
              (reinterpret_cast<uintptr_t>(inter_ssm.data_ptr()) % 64) == 0,
              "inter_ssm must be FP32 [slots, >=D, Hv, 128, 128] with 64B-aligned step/slot strides");
  TORCH_CHECK(inter_state_indices.is_xpu() && inter_state_indices.is_contiguous() &&
              inter_state_indices.dtype() == torch::kInt32 && inter_state_indices.numel() >= B);

  const int num_slots = static_cast<int>(ssm_state.size(0));
  TORCH_CHECK(conv_state.size(0) >= num_slots);
  const int num_inter_slots = static_cast<int>(inter_ssm.size(0));
  TORCH_CHECK(inter_conv.size(0) >= num_inter_slots);

  int m = mode;
  if (m < 0) {
    // Auto policy: 1k_zs (1 single kernel, 0 scratch) whenever Hv == 2*Hk and B*Hk >= 8;
    // 2k_sv4 (32+ WGs) for TP=4 verify B=1 where B*Hk = 4 would underfill 32 Xe2 cores.
    m = (Hv == 2 * Hk && B * Hk >= 8) ? 0 : 3;
  }
  if (m == 0) {
    TORCH_CHECK(Hv == 2 * Hk, "mode 0 (1k_zs) requires Hv == 2 * Hk");
  }

  auto& q = c10::xpu::getCurrentXPUStream(out.device().index()).queue();
  auto* out_p  = reinterpret_cast<uint16_t*>(out.data_ptr());
  auto* qkvz_p = reinterpret_cast<const uint16_t*>(projected_qkvz.data_ptr());
  auto* ba_p   = reinterpret_cast<const uint16_t*>(projected_ba.data_ptr());
  auto* cs_p   = reinterpret_cast<uint16_t*>(conv_state.data_ptr());
  auto* ss_p   = ssm_state.data_ptr<float>();
  auto* ic_p   = reinterpret_cast<uint16_t*>(inter_conv.data_ptr());
  auto* is_p   = inter_ssm.data_ptr<float>();
  auto* cw_p   = reinterpret_cast<const uint16_t*>(conv_weights.data_ptr());
  const uint16_t* cb_p = (conv_bias.has_value() && conv_bias.value().defined())
                             ? reinterpret_cast<const uint16_t*>(conv_bias.value().data_ptr())
                             : nullptr;
  auto* alog_p = A_log.data_ptr<float>();
  const bool dtb_fp32 = (dt_bias.dtype() == torch::kFloat32);
  const void* dtb_p   = dt_bias.data_ptr();
  const bool nw_fp32  = (norm_weight.dtype() == torch::kFloat32);
  const void* nw_p    = norm_weight.data_ptr();
  auto* ci_p   = cache_indices.data_ptr<int32_t>();
  auto* ii_p   = inter_state_indices.data_ptr<int32_t>();
  const int32_t* qsl_p = (query_start_loc.has_value() && query_start_loc.value().defined())
                             ? query_start_loc.value().data_ptr<int32_t>()
                             : nullptr;

  const int64_t sq_row  = projected_qkvz.stride(0);
  const int64_t sba_row = projected_ba.stride(0);
  const int64_t sc_slot = conv_state.stride(0);
  const int64_t ss_slot = ssm_state.stride(0);
  const int64_t ic_slot = inter_conv.stride(0);
  const int64_t ic_step = inter_conv.stride(1);
  const int64_t ic_ch   = inter_conv.stride(2);
  const int64_t ic_tap  = inter_conv.stride(3);
  const bool is_dedup_ic = (ic_step == 1 && ic_tap == 1 && ic_ch >= D + 2);
  const int64_t is_slot = inter_ssm.stride(0);
  const int64_t is_step = inter_ssm.stride(1);

  if (m == 0) {
    if (is_sigmoid_gate) {
      launch_sgl_gdn_1k_zerospill<true, true>(
          q, out_p, qkvz_p, ba_p, cs_p, ss_p, ic_p, is_p, cw_p, cb_p, alog_p,
          dtb_p, dtb_fp32, nw_p, nw_fp32, static_cast<float>(eps),
          ci_p, ii_p, qsl_p, B, D, Hk, Hv, num_slots, num_inter_slots,
          sq_row, sba_row, sc_slot, ss_slot, ic_slot, ic_step, ic_ch, ic_tap, is_dedup_ic,
          is_slot, is_step);
    } else {
      launch_sgl_gdn_1k_zerospill<true, false>(
          q, out_p, qkvz_p, ba_p, cs_p, ss_p, ic_p, is_p, cw_p, cb_p, alog_p,
          dtb_p, dtb_fp32, nw_p, nw_fp32, static_cast<float>(eps),
          ci_p, ii_p, qsl_p, B, D, Hk, Hv, num_slots, num_inter_slots,
          sq_row, sba_row, sc_slot, ss_slot, ic_slot, ic_step, ic_ch, ic_tap, is_dedup_ic,
          is_slot, is_step);
    }
    return;
  }

  torch::Tensor qkv_buf = (scratch_qkv_fp32.has_value() && scratch_qkv_fp32.value().defined())
                              ? scratch_qkv_fp32.value()
                              : torch::empty({M, conv_dim}, ssm_state.options());
  torch::Tensor db_buf = (scratch_db_fp32.has_value() && scratch_db_fp32.value().defined())
                             ? scratch_db_fp32.value()
                             : torch::empty({M, Hv, 2}, ssm_state.options());
  TORCH_CHECK(qkv_buf.numel() >= static_cast<int64_t>(M) * conv_dim &&
              (reinterpret_cast<uintptr_t>(qkv_buf.data_ptr()) % 64) == 0);
  TORCH_CHECK(db_buf.numel() >= static_cast<int64_t>(M) * Hv * 2 &&
              (reinterpret_cast<uintptr_t>(db_buf.data_ptr()) % 8) == 0);
  float* qkv_p = qkv_buf.data_ptr<float>();
  float* db_p  = db_buf.data_ptr<float>();

  launch_sgl_conv1d_fast<true>(
      q, qkv_p, db_p, qkvz_p, ba_p, cs_p, ic_p, cw_p, cb_p, alog_p, dtb_p, dtb_fp32,
      ci_p, ii_p, qsl_p, B, D, Hk, Hv, num_slots, num_inter_slots,
      sq_row, sba_row, sc_slot, ic_slot, ic_step, ic_ch, ic_tap, is_dedup_ic);

  if (m == 2) {
    launch_sgl_gdn_splitv_fast<true, 2>(
        q, out_p, qkv_p, db_p, ss_p, is_p, ci_p, ii_p, qsl_p,
        B, D, Hk, Hv, num_slots, num_inter_slots, ss_slot, is_slot, is_step);
  } else {
    launch_sgl_gdn_splitv_fast<true, 4>(
        q, out_p, qkv_p, db_p, ss_p, is_p, ci_p, ii_p, qsl_p,
        B, D, Hk, Hv, num_slots, num_inter_slots, ss_slot, is_slot, is_step);
  }

  if (is_sigmoid_gate) {
    launch_sgl_rmsnorm_gated<true>(q, out_p, out_p, qkvz_p, nw_p, nw_fp32, static_cast<float>(eps), M, Hv, conv_dim, sq_row);
  } else {
    launch_sgl_rmsnorm_gated<false>(q, out_p, out_p, qkvz_p, nw_p, nw_fp32, static_cast<float>(eps), M, Hv, conv_dim, sq_row);
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdn_fused_decode_sgl", &gdn_fused_decode_sgl,
        "SGLang Xe2 Zero-Spill ESIMD Fused GDN Decode + RMSNormGated (mode: -1=auto, 0=1k_zs, 2=2k_sv2, 3=2k_sv4)",
        py::arg("out"),
        py::arg("projected_qkvz"),
        py::arg("projected_ba"),
        py::arg("conv_state"),
        py::arg("ssm_state"),
        py::arg("conv_weights"),
        py::arg("conv_bias"),
        py::arg("A_log"),
        py::arg("dt_bias"),
        py::arg("norm_weight"),
        py::arg("eps"),
        py::arg("is_sigmoid_gate"),
        py::arg("cache_indices"),
        py::arg("query_start_loc") = c10::nullopt,
        py::arg("Hk") = 16,
        py::arg("Hv") = 32,
        py::arg("mode") = -1,
        py::arg("scratch_qkv_fp32") = c10::nullopt,
        py::arg("scratch_db_fp32") = c10::nullopt);

  m.def("gdn_fused_verify_sgl", &gdn_fused_verify_sgl,
        "SGLang Xe2 Zero-Spill ESIMD Fused GDN Target-Verify + RMSNormGated (mode: -1=auto, 0=1k_zs, 2=2k_sv2, 3=2k_sv4)",
        py::arg("out"),
        py::arg("projected_qkvz"),
        py::arg("projected_ba"),
        py::arg("conv_state"),
        py::arg("ssm_state"),
        py::arg("inter_conv"),
        py::arg("inter_ssm"),
        py::arg("conv_weights"),
        py::arg("conv_bias"),
        py::arg("A_log"),
        py::arg("dt_bias"),
        py::arg("norm_weight"),
        py::arg("eps"),
        py::arg("is_sigmoid_gate"),
        py::arg("cache_indices"),
        py::arg("inter_state_indices"),
        py::arg("query_start_loc") = c10::nullopt,
        py::arg("B") = 1,
        py::arg("D") = 8,
        py::arg("Hk") = 16,
        py::arg("Hv") = 32,
        py::arg("mode") = -1,
        py::arg("scratch_qkv_fp32") = c10::nullopt,
        py::arg("scratch_db_fp32") = c10::nullopt);
}
