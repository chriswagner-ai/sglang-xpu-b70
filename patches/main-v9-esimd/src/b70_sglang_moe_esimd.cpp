// SPDX-License-Identifier: Apache-2.0
// Intel Arc Pro B70 (BMG-G31 / Xe2) Direct-Index 2-Launch ESIMD INT4 MoE Kernels (v2)
// for SGLang-XPU (`main-v9`, `MoeWNA16Method` K-inner row-major weight layout).
//
// Iteration 2 Xe2 Physics Upgrades over Iter 1:
//   1. ZERO SLM and ZERO WG barriers in both `w13` and `w2`: eliminates SLM bank contention
//      and barrier stalls on L2-hit correlated decode (`real40`), leveraging L1 broadcast for `x`/`mid`.
//   2. Multi-channel register blocking (`NCOLS = 4` for M>=3, `NCOLS = 1` with 256B loads for
//      M<=2 high-occupancy decode): amortizes every `x`/`mid` L1 load and BF16->FP32 conversion
//      across 8 weight rows (`4` gate + `4` up) in `w13` and 4 weight rows in `w2`.
//   3. Deferred single horizontal reduction in `w2`: folds `scale * topk_weight * rsf` directly into
//      per-channel SIMD accumulators across all `topk` experts -> 8x fewer `esimd::reduce` calls!
//   4. L2-cached / L1-streaming weight loads + N-block-outer grid swizzle (`SWIZZLE=1`) so active
//      expert weight slices stay << 24 MiB L2 across `M=8..32` correlated tokens.
//   5. All specializations verified 0-spill (`ss_ops = 0`, `numGRF = 128`) via IGC AOT dump.

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include <cmath>
#include <cstdint>

namespace {

namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kGroupSize = 128;

// Cache-hinted LSC block load: stream past L1 (preserve L1 for broadcast `x`/`mid`), cache in 24 MiB L2
template <typename T, int N, int Align>
ESIMD_INLINE esimd::simd<T, N> load_l2_only(const T* ptr) {
  return esimd::block_load<T, N>(
      ptr,
      esimd::properties{
          esimd::alignment<Align>,
          esimd::cache_hint_L1<esimd::cache_hint::streaming>,
          esimd::cache_hint_L2<esimd::cache_hint::cached>,
      });
}

// L1+L2 cached load for shared activation vector `x[m]` / `mid[m, slot]`
template <typename T, int N, int Align>
ESIMD_INLINE esimd::simd<T, N> load_l1_cached(const T* ptr) {
  return esimd::block_load<T, N>(
      ptr,
      esimd::properties{
          esimd::alignment<Align>,
          esimd::cache_hint_L1<esimd::cache_hint::cached>,
          esimd::cache_hint_L2<esimd::cache_hint::cached>,
      });
}

ESIMD_INLINE esimd::simd<float, 32> bf16_u16_to_f32_32(esimd::simd<uint16_t, 32> u) {
  esimd::simd<uint32_t, 32> b = esimd::simd<uint32_t, 32>(u) << 16;
  return b.template bit_cast_view<float>();
}

ESIMD_INLINE float bf16_u16_to_f32_scalar(uint16_t u) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(u) << 16);
}

ESIMD_INLINE uint16_t f32_to_bf16_u16_scalar(float v) {
  return sycl::bit_cast<uint16_t>(bf16(v));
}

ESIMD_INLINE int32_t load_expert_id(const void* ids_ptr, int64_t idx, bool idx_is_i64) {
  if (idx_is_i64) {
    return static_cast<int32_t>(reinterpret_cast<const int64_t*>(ids_ptr)[idx]);
  }
  return reinterpret_cast<const int32_t*>(ids_ptr)[idx];
}

ESIMD_INLINE float load_topk_weight(const void* tw_ptr, int64_t idx, bool tw_is_bf16) {
  if (tw_is_bf16) {
    return bf16_u16_to_f32_scalar(reinterpret_cast<const uint16_t*>(tw_ptr)[idx]);
  }
  return reinterpret_cast<const float*>(tw_ptr)[idx];
}

// Dot 128 consecutive K elements (64 packed signed int4 bytes = 1 full G=128 group!)
// against pre-unpacked BF16->FP32 activation halves (xe0, xo0, xe1, xo1).
ESIMD_INLINE esimd::simd<float, 32> dot128_int4_group(
    const uint8_t* w_ptr,
    const esimd::simd<float, 32>& xe0,
    const esimd::simd<float, 32>& xo0,
    const esimd::simd<float, 32>& xe1,
    const esimd::simd<float, 32>& xo1) {
  esimd::simd<uint32_t, 16> w_u32 = load_l2_only<uint32_t, 16, 64>(
      reinterpret_cast<const uint32_t*>(w_ptr));
  auto w_u8 = w_u32.template bit_cast_view<uint8_t>();

  esimd::simd<int16_t, 32> w16_0 = w_u8.template select<32, 1>(0);
  esimd::simd<int16_t, 32> lo0 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_0, int16_t(12)), int16_t(12));
  esimd::simd<int16_t, 32> hi0 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_0, int16_t(8)), int16_t(12));
  esimd::simd<float, 32> grp = esimd::simd<float, 32>(lo0) * xe0 + esimd::simd<float, 32>(hi0) * xo0;

  esimd::simd<int16_t, 32> w16_1 = w_u8.template select<32, 1>(32);
  esimd::simd<int16_t, 32> lo1 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_1, int16_t(12)), int16_t(12));
  esimd::simd<int16_t, 32> hi1 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_1, int16_t(8)), int16_t(12));
  grp += esimd::simd<float, 32>(lo1) * xe1 + esimd::simd<float, 32>(hi1) * xo1;
  return grp;
}

// Same for pre-loaded 64-byte slice inside a larger 128B/256B weight load
ESIMD_INLINE esimd::simd<float, 32> dot128_from_u8(
    esimd::simd<uint8_t, 32> b0,
    esimd::simd<uint8_t, 32> b1,
    const esimd::simd<float, 32>& xe0,
    const esimd::simd<float, 32>& xo0,
    const esimd::simd<float, 32>& xe1,
    const esimd::simd<float, 32>& xo1) {
  esimd::simd<int16_t, 32> w16_0 = b0;
  esimd::simd<int16_t, 32> lo0 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_0, int16_t(12)), int16_t(12));
  esimd::simd<int16_t, 32> hi0 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_0, int16_t(8)), int16_t(12));
  esimd::simd<float, 32> grp = esimd::simd<float, 32>(lo0) * xe0 + esimd::simd<float, 32>(hi0) * xo0;

  esimd::simd<int16_t, 32> w16_1 = b1;
  esimd::simd<int16_t, 32> lo1 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_1, int16_t(12)), int16_t(12));
  esimd::simd<int16_t, 32> hi1 = esimd::asr<int16_t>(esimd::shl<int16_t>(w16_1, int16_t(8)), int16_t(12));
  grp += esimd::simd<float, 32>(lo1) * xe1 + esimd::simd<float, 32>(hi1) * xo1;
  return grp;
}

// ============================================================================
// Kernel 1: Zero-SLM Zero-Barrier Direct-Index K-Inner W13 + Fused SiLU*Up
//   - 1 ESIMD thread computes NCOLS (2 or 4) consecutive gate+up output channels
//   - Each 128-element activation group is loaded ONCE from L1 (256B) and reused
//     across 2*NCOLS (4 or 8) weight rows!
//   - ZERO SLM, ZERO barriers, 100% max thread occupancy, coalesced output store!
// ============================================================================

template <int NCOLS, int WG_THREADS, int SWIZZLE>
class B70SglMoeW13NoSlm;

template <int NCOLS, int WG_THREADS, int SWIZZLE>
void launch_w13_noslm(
    sycl::queue& q,
    const uint16_t* x_ptr,
    const void* topk_ids_ptr,
    const uint8_t* w13_q_ptr,
    const uint16_t* w13_s_ptr,
    uint16_t* mid_ptr,
    int32_t M,
    int32_t topk,
    int32_t E,
    int32_t H,
    int32_t I,
    bool idx_is_i64) {
  const int32_t total_slots = M * topk;
  const int32_t wg_cols = WG_THREADS * NCOLS;
  const int32_t num_n_blks = (I + wg_cols - 1) / wg_cols;
  const int32_t total_wgs = total_slots * num_n_blks;
  if (total_wgs <= 0) return;

  const int32_t H_bytes = H >> 1;
  const int32_t H_groups = H >> 7;
  const int64_t expert_q_stride = static_cast<int64_t>(2 * I) * H_bytes;
  const int64_t expert_s_stride = static_cast<int64_t>(2 * I) * H_groups;

  q.submit([&](sycl::handler& h) {
    h.parallel_for<B70SglMoeW13NoSlm<NCOLS, WG_THREADS, SWIZZLE>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * WG_THREADS),
                          sycl::range<1>(WG_THREADS)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int32_t wg_id = static_cast<int32_t>(it.get_group(0));
          const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

          int32_t slot_lin, n_blk;
          if constexpr (SWIZZLE == 1) {
            n_blk = wg_id / total_slots;
            slot_lin = wg_id - n_blk * total_slots;
          } else {
            slot_lin = wg_id / num_n_blks;
            n_blk = wg_id - slot_lin * num_n_blks;
          }

          const int32_t n0 = n_blk * wg_cols + tid * NCOLS;
          if (n0 >= I) return;

          const int32_t m = slot_lin / topk;
          const int32_t eid = load_expert_id(topk_ids_ptr, slot_lin, idx_is_i64);
          uint16_t* dst = mid_ptr + static_cast<int64_t>(slot_lin) * I + n0;

          if (eid < 0 || eid >= E) {
            if constexpr (NCOLS == 1) {
              *dst = 0;
            } else {
              esimd::simd<uint16_t, NCOLS> z(0);
              esimd::block_store<uint16_t, NCOLS>(dst, z, esimd::properties{esimd::alignment<NCOLS * 2>});
            }
            return;
          }

          const uint16_t* xm_ptr = x_ptr + static_cast<int64_t>(m) * H;
          const uint8_t* w_base = w13_q_ptr + static_cast<int64_t>(eid) * expert_q_stride;
          const uint16_t* s_base = w13_s_ptr + static_cast<int64_t>(eid) * expert_s_stride;

          if constexpr (NCOLS == 1) {
            // High-occupancy M<=2 path: 1 thread = 1 channel, 256B LSC weight loads (4 groups/load!)
            const uint8_t* wg_row = w_base + static_cast<int64_t>(n0) * H_bytes;
            const uint8_t* wu_row = w_base + static_cast<int64_t>(I + n0) * H_bytes;
            const uint16_t* sg_row = s_base + static_cast<int64_t>(n0) * H_groups;
            const uint16_t* su_row = s_base + static_cast<int64_t>(I + n0) * H_groups;

            esimd::simd<float, 32> g_acc = 0.0f;
            esimd::simd<float, 32> u_acc = 0.0f;

            if (H == 2048) {
              for (int32_t blk = 0; blk < 4; ++blk) {
                esimd::simd<uint32_t, 64> wg_u32 = load_l2_only<uint32_t, 64, 64>(
                    reinterpret_cast<const uint32_t*>(wg_row + blk * 256));
                esimd::simd<uint32_t, 64> wu_u32 = load_l2_only<uint32_t, 64, 64>(
                    reinterpret_cast<const uint32_t*>(wu_row + blk * 256));
                auto wg_u8 = wg_u32.template bit_cast_view<uint8_t>();
                auto wu_u8 = wu_u32.template bit_cast_view<uint8_t>();
                const int32_t g0 = blk * 4;
#pragma unroll
                for (int32_t g = 0; g < 4; ++g) {
                  esimd::simd<uint16_t, 128> rx =
                      load_l1_cached<uint16_t, 128, 16>(xm_ptr + (g0 + g) * 128);
                  esimd::simd<float, 32> xe0 = bf16_u16_to_f32_32(rx.template select<32, 2>(0));
                  esimd::simd<float, 32> xo0 = bf16_u16_to_f32_32(rx.template select<32, 2>(1));
                  esimd::simd<float, 32> xe1 = bf16_u16_to_f32_32(rx.template select<32, 2>(64));
                  esimd::simd<float, 32> xo1 = bf16_u16_to_f32_32(rx.template select<32, 2>(65));
                  const float sg = bf16_u16_to_f32_scalar(sg_row[g0 + g]);
                  const float su = bf16_u16_to_f32_scalar(su_row[g0 + g]);
                  g_acc += dot128_from_u8(wg_u8.template select<32, 1>(g * 64),
                                          wg_u8.template select<32, 1>(g * 64 + 32),
                                          xe0, xo0, xe1, xo1) * sg;
                  u_acc += dot128_from_u8(wu_u8.template select<32, 1>(g * 64),
                                          wu_u8.template select<32, 1>(g * 64 + 32),
                                          xe0, xo0, xe1, xo1) * su;
                }
              }
            } else {
              for (int32_t g = 0; g < H_groups; ++g) {
                esimd::simd<uint16_t, 128> rx = load_l1_cached<uint16_t, 128, 16>(xm_ptr + g * 128);
                esimd::simd<float, 32> xe0 = bf16_u16_to_f32_32(rx.template select<32, 2>(0));
                esimd::simd<float, 32> xo0 = bf16_u16_to_f32_32(rx.template select<32, 2>(1));
                esimd::simd<float, 32> xe1 = bf16_u16_to_f32_32(rx.template select<32, 2>(64));
                esimd::simd<float, 32> xo1 = bf16_u16_to_f32_32(rx.template select<32, 2>(65));
                const float sg = bf16_u16_to_f32_scalar(sg_row[g]);
                const float su = bf16_u16_to_f32_scalar(su_row[g]);
                g_acc += dot128_int4_group(wg_row + g * 64, xe0, xo0, xe1, xo1) * sg;
                u_acc += dot128_int4_group(wu_row + g * 64, xe0, xo0, xe1, xo1) * su;
              }
            }
            const float gv = esimd::reduce<float>(g_acc, std::plus<>{});
            const float uv = esimd::reduce<float>(u_acc, std::plus<>{});
            const float silu_g = gv / (1.0f + esimd::exp(-gv));
            *dst = f32_to_bf16_u16_scalar(silu_g * uv);
            return;
          }

          esimd::simd<float, 32> g_acc[NCOLS];
          esimd::simd<float, 32> u_acc[NCOLS];
#pragma unroll
          for (int c = 0; c < NCOLS; ++c) {
            g_acc[c] = 0.0f;
            u_acc[c] = 0.0f;
          }

          for (int32_t g = 0; g < H_groups; ++g) {
            // Load 128 BF16 activations (256B = 1 single L1-cached load) and unpack ONCE for all 2*NCOLS rows!
            esimd::simd<uint16_t, 128> rx = load_l1_cached<uint16_t, 128, 16>(xm_ptr + g * 128);
            esimd::simd<float, 32> xe0 = bf16_u16_to_f32_32(rx.template select<32, 2>(0));
            esimd::simd<float, 32> xo0 = bf16_u16_to_f32_32(rx.template select<32, 2>(1));
            esimd::simd<float, 32> xe1 = bf16_u16_to_f32_32(rx.template select<32, 2>(64));
            esimd::simd<float, 32> xo1 = bf16_u16_to_f32_32(rx.template select<32, 2>(65));

            const int32_t byte_off = g * 64;
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
              const int32_t nc = n0 + c;
              const uint8_t* wg_p = w_base + static_cast<int64_t>(nc) * H_bytes + byte_off;
              const uint8_t* wu_p = w_base + static_cast<int64_t>(I + nc) * H_bytes + byte_off;
              const float sg = bf16_u16_to_f32_scalar(s_base[static_cast<int64_t>(nc) * H_groups + g]);
              const float su = bf16_u16_to_f32_scalar(s_base[static_cast<int64_t>(I + nc) * H_groups + g]);

              g_acc[c] += dot128_int4_group(wg_p, xe0, xo0, xe1, xo1) * sg;
              u_acc[c] += dot128_int4_group(wu_p, xe0, xo0, xe1, xo1) * su;
            }
          }

          esimd::simd<uint16_t, NCOLS> out_v;
#pragma unroll
          for (int c = 0; c < NCOLS; ++c) {
            const float gv = esimd::reduce<float>(g_acc[c], std::plus<>{});
            const float uv = esimd::reduce<float>(u_acc[c], std::plus<>{});
            const float silu_g = gv / (1.0f + esimd::exp(-gv));
            out_v[c] = f32_to_bf16_u16_scalar(silu_g * uv);
          }
          esimd::block_store<uint16_t, NCOLS>(dst, out_v, esimd::properties{esimd::alignment<NCOLS * 2>});
        });
  });
}

// ============================================================================
// Kernel 2: Zero-SLM Zero-Barrier Direct-Index K-Inner W2 + Weighted Reduction
//   - 1 ESIMD thread computes NCOLS (4 or 8) consecutive output channels of token `m`
//   - Each expert's `mid[m, slot, :]` is loaded ONCE from L1 and reused across all NCOLS rows!
//   - Scales * topk_weight * rsf folded straight into SIMD accumulators -> ONLY 1 reduce/channel!
//   - ZERO SLM, ZERO barriers, ZERO atomics!
// ============================================================================

template <int INTER_SPEC, int NCOLS, int WG_THREADS, int SWIZZLE>
class B70SglMoeW2NoSlm;

template <int INTER_SPEC, int NCOLS, int WG_THREADS, int SWIZZLE>
void launch_w2_noslm(
    sycl::queue& q,
    const uint16_t* mid_ptr,
    const void* topk_ids_ptr,
    const void* topk_weights_ptr,
    const uint8_t* w2_q_ptr,
    const uint16_t* w2_s_ptr,
    uint16_t* out_ptr,
    int32_t M,
    int32_t topk,
    int32_t E,
    int32_t H,
    int32_t I,
    float rsf,
    bool idx_is_i64,
    bool tw_is_bf16) {
  const int32_t wg_cols = WG_THREADS * NCOLS;
  const int32_t num_n_blks = (H + wg_cols - 1) / wg_cols;
  const int32_t total_wgs = M * num_n_blks;
  if (total_wgs <= 0) return;

  const int32_t I_bytes = I >> 1;
  const int32_t I_groups = I >> 7;
  const int64_t expert_q_stride = static_cast<int64_t>(H) * I_bytes;
  const int64_t expert_s_stride = static_cast<int64_t>(H) * I_groups;

  q.submit([&](sycl::handler& h) {
    h.parallel_for<B70SglMoeW2NoSlm<INTER_SPEC, NCOLS, WG_THREADS, SWIZZLE>>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(total_wgs) * WG_THREADS),
                          sycl::range<1>(WG_THREADS)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int32_t wg_id = static_cast<int32_t>(it.get_group(0));
          const int32_t tid = static_cast<int32_t>(it.get_local_id(0));

          int32_t m, n_blk;
          if constexpr (SWIZZLE == 1) {
            n_blk = wg_id / M;
            m = wg_id - n_blk * M;
          } else {
            m = wg_id / num_n_blks;
            n_blk = wg_id - m * num_n_blks;
          }

          const int32_t n0 = n_blk * wg_cols + tid * NCOLS;
          if (n0 >= H) return;

          esimd::simd<float, 32> out_acc[NCOLS];
#pragma unroll
          for (int c = 0; c < NCOLS; ++c) out_acc[c] = 0.0f;

          const int64_t m_slot_base = static_cast<int64_t>(m) * topk;
          const uint16_t* mid_m_base = mid_ptr + m_slot_base * I;

          for (int32_t slot = 0; slot < topk; ++slot) {
            const int32_t eid = load_expert_id(topk_ids_ptr, m_slot_base + slot, idx_is_i64);
            if (eid < 0 || eid >= E) continue;
            const float tw = load_topk_weight(topk_weights_ptr, m_slot_base + slot, tw_is_bf16) * rsf;

            const uint16_t* mid_s_ptr = mid_m_base + static_cast<int64_t>(slot) * I;
            const uint8_t* w_e_base = w2_q_ptr + static_cast<int64_t>(eid) * expert_q_stride +
                                      static_cast<int64_t>(n0) * I_bytes;
            const uint16_t* s_e_base = w2_s_ptr + static_cast<int64_t>(eid) * expert_s_stride +
                                       static_cast<int64_t>(n0) * I_groups;

            if constexpr (INTER_SPEC == 128) {
              // TP=4: 128 BF16 mid loaded ONCE (256B L1 load) -> reused across all NCOLS rows!
              esimd::simd<uint16_t, 128> rm = load_l1_cached<uint16_t, 128, 16>(mid_s_ptr);
              esimd::simd<float, 32> me0 = bf16_u16_to_f32_32(rm.template select<32, 2>(0));
              esimd::simd<float, 32> mo0 = bf16_u16_to_f32_32(rm.template select<32, 2>(1));
              esimd::simd<float, 32> me1 = bf16_u16_to_f32_32(rm.template select<32, 2>(64));
              esimd::simd<float, 32> mo1 = bf16_u16_to_f32_32(rm.template select<32, 2>(65));

              if constexpr (NCOLS == 4) {
                esimd::simd<uint16_t, 4> sc_v =
                    esimd::block_load<uint16_t, 4>(s_e_base, esimd::properties{esimd::alignment<8>});
                esimd::simd<uint32_t, 64> w_all = load_l2_only<uint32_t, 64, 64>(
                    reinterpret_cast<const uint32_t*>(w_e_base));
                auto w_u8 = w_all.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                  const float wsc = bf16_u16_to_f32_scalar(sc_v[c]) * tw;
                  out_acc[c] += dot128_from_u8(w_u8.template select<32, 1>(c * 64),
                                               w_u8.template select<32, 1>(c * 64 + 32),
                                               me0, mo0, me1, mo1) * wsc;
                }
              } else {
                // NCOLS == 1: 1 single 64B LSC load for channel n0!
                const float wsc = bf16_u16_to_f32_scalar(s_e_base[0]) * tw;
                out_acc[0] += dot128_int4_group(w_e_base, me0, mo0, me1, mo1) * wsc;
              }
            } else if constexpr (INTER_SPEC == 256) {
              // TP=2: 2 groups of 128 elements
              if constexpr (NCOLS == 1) {
                // 1 single 128B LSC load for entire row!
                esimd::simd<uint32_t, 32> w_all = load_l2_only<uint32_t, 32, 64>(
                    reinterpret_cast<const uint32_t*>(w_e_base));
                auto w_u8 = w_all.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int32_t g = 0; g < 2; ++g) {
                  esimd::simd<uint16_t, 128> rm = load_l1_cached<uint16_t, 128, 16>(mid_s_ptr + g * 128);
                  const float wsc = bf16_u16_to_f32_scalar(s_e_base[g]) * tw;
                  out_acc[0] += dot128_from_u8(w_u8.template select<32, 1>(g * 64),
                                               w_u8.template select<32, 1>(g * 64 + 32),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(0)),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(1)),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(64)),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(65))) * wsc;
                }
              } else {
                for (int32_t g = 0; g < 2; ++g) {
                  esimd::simd<uint16_t, 128> rm = load_l1_cached<uint16_t, 128, 16>(mid_s_ptr + g * 128);
                  esimd::simd<float, 32> me0 = bf16_u16_to_f32_32(rm.template select<32, 2>(0));
                  esimd::simd<float, 32> mo0 = bf16_u16_to_f32_32(rm.template select<32, 2>(1));
                  esimd::simd<float, 32> me1 = bf16_u16_to_f32_32(rm.template select<32, 2>(64));
                  esimd::simd<float, 32> mo1 = bf16_u16_to_f32_32(rm.template select<32, 2>(65));
#pragma unroll
                  for (int c = 0; c < NCOLS; ++c) {
                    const float wsc = bf16_u16_to_f32_scalar(s_e_base[c * 2 + g]) * tw;
                    out_acc[c] += dot128_int4_group(w_e_base + c * 128 + g * 64, me0, mo0, me1, mo1) * wsc;
                  }
                }
              }
            } else if constexpr (INTER_SPEC == 512) {
              // TP=1: 4 groups of 128 elements
              if constexpr (NCOLS == 1) {
                // 1 single 256B LSC load for entire row!
                esimd::simd<uint32_t, 64> w_all = load_l2_only<uint32_t, 64, 64>(
                    reinterpret_cast<const uint32_t*>(w_e_base));
                auto w_u8 = w_all.template bit_cast_view<uint8_t>();
                esimd::simd<uint16_t, 4> sc_v =
                    esimd::block_load<uint16_t, 4>(s_e_base, esimd::properties{esimd::alignment<8>});
#pragma unroll
                for (int32_t g = 0; g < 4; ++g) {
                  esimd::simd<uint16_t, 128> rm = load_l1_cached<uint16_t, 128, 16>(mid_s_ptr + g * 128);
                  const float wsc = bf16_u16_to_f32_scalar(sc_v[g]) * tw;
                  out_acc[0] += dot128_from_u8(w_u8.template select<32, 1>(g * 64),
                                               w_u8.template select<32, 1>(g * 64 + 32),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(0)),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(1)),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(64)),
                                               bf16_u16_to_f32_32(rm.template select<32, 2>(65))) * wsc;
                }
              } else {
                for (int32_t g = 0; g < 4; ++g) {
                  esimd::simd<uint16_t, 128> rm = load_l1_cached<uint16_t, 128, 16>(mid_s_ptr + g * 128);
                  esimd::simd<float, 32> me0 = bf16_u16_to_f32_32(rm.template select<32, 2>(0));
                  esimd::simd<float, 32> mo0 = bf16_u16_to_f32_32(rm.template select<32, 2>(1));
                  esimd::simd<float, 32> me1 = bf16_u16_to_f32_32(rm.template select<32, 2>(64));
                  esimd::simd<float, 32> mo1 = bf16_u16_to_f32_32(rm.template select<32, 2>(65));
#pragma unroll
                  for (int c = 0; c < NCOLS; ++c) {
                    const float wsc = bf16_u16_to_f32_scalar(s_e_base[c * 4 + g]) * tw;
                    out_acc[c] += dot128_int4_group(w_e_base + c * 256 + g * 64, me0, mo0, me1, mo1) * wsc;
                  }
                }
              }
            } else {
              for (int32_t g = 0; g < I_groups; ++g) {
                esimd::simd<uint16_t, 128> rm = load_l1_cached<uint16_t, 128, 16>(mid_s_ptr + g * 128);
                esimd::simd<float, 32> me0 = bf16_u16_to_f32_32(rm.template select<32, 2>(0));
                esimd::simd<float, 32> mo0 = bf16_u16_to_f32_32(rm.template select<32, 2>(1));
                esimd::simd<float, 32> me1 = bf16_u16_to_f32_32(rm.template select<32, 2>(64));
                esimd::simd<float, 32> mo1 = bf16_u16_to_f32_32(rm.template select<32, 2>(65));
#pragma unroll
                for (int c = 0; c < NCOLS; ++c) {
                  const float wsc = bf16_u16_to_f32_scalar(s_e_base[c * I_groups + g]) * tw;
                  out_acc[c] += dot128_int4_group(w_e_base + c * I_bytes + g * 64, me0, mo0, me1, mo1) * wsc;
                }
              }
            }
          }

          // ONLY ONE horizontal reduction per output channel across ALL topk experts!
          if constexpr (NCOLS == 1) {
            out_ptr[static_cast<int64_t>(m) * H + n0] =
                f32_to_bf16_u16_scalar(esimd::reduce<float>(out_acc[0], std::plus<>{}));
          } else {
            esimd::simd<uint16_t, NCOLS> out_v;
#pragma unroll
            for (int c = 0; c < NCOLS; ++c) {
              out_v[c] = f32_to_bf16_u16_scalar(esimd::reduce<float>(out_acc[c], std::plus<>{}));
            }
            esimd::block_store<uint16_t, NCOLS>(
                out_ptr + static_cast<int64_t>(m) * H + n0,
                out_v, esimd::properties{esimd::alignment<NCOLS * 2>});
          }
        });
  });
}

// ============================================================================
// Python Entry Point
// ============================================================================

torch::Tensor moe_int4_esimd_forward(
    torch::Tensor x,
    torch::Tensor w13_qweight,
    torch::Tensor w13_scales,
    torch::Tensor w2_qweight,
    torch::Tensor w2_scales,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    double routed_scaling_factor,
    int64_t ncols_w13,
    int64_t ncols_w2,
    int64_t swizzle,
    c10::optional<torch::Tensor> mid_opt,
    c10::optional<torch::Tensor> out_opt) {
  TORCH_CHECK(x.is_xpu() && x.dim() == 2 && x.dtype() == torch::kBFloat16,
              "x must be 2D XPU BF16");
  if (!x.is_contiguous() || (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 != 0)) {
    x = x.contiguous();
  }
  if (!topk_ids.is_contiguous()) topk_ids = topk_ids.contiguous();
  if (!topk_weights.is_contiguous()) topk_weights = topk_weights.contiguous();

  const auto dev = x.device();
  TORCH_CHECK(w13_qweight.device() == dev && w13_scales.device() == dev &&
                  w2_qweight.device() == dev && w2_scales.device() == dev &&
                  topk_weights.device() == dev && topk_ids.device() == dev,
              "all SGLang MoE tensors must reside on the same XPU device");

  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  TORCH_CHECK(w13_qweight.dim() == 3 && w2_qweight.dim() == 3 &&
                  w13_scales.dim() == 3 && w2_scales.dim() == 3 &&
                  w13_qweight.is_contiguous() && w2_qweight.is_contiguous() &&
                  w13_scales.is_contiguous() && w2_scales.is_contiguous(),
              "w13/w2 weights and scales must be 3D contiguous");
  TORCH_CHECK((w13_qweight.dtype() == torch::kUInt8 || w13_qweight.dtype() == torch::kInt8) &&
                  (w2_qweight.dtype() == torch::kUInt8 || w2_qweight.dtype() == torch::kInt8) &&
                  w13_scales.dtype() == torch::kBFloat16 && w2_scales.dtype() == torch::kBFloat16,
              "w13/w2 qweight must be uint8/int8 and scales BF16");

  const int32_t E = static_cast<int32_t>(w13_qweight.size(0));
  const int32_t N2 = static_cast<int32_t>(w13_qweight.size(1));
  TORCH_CHECK(E > 0 && (N2 % 2 == 0), "invalid E or 2*I");
  const int32_t I = N2 / 2;

  TORCH_CHECK(H >= 256 && (H % 256 == 0) && H <= 8192, "H must be multiple of 256 in [256, 8192]");
  TORCH_CHECK(I >= 128 && (I % 128 == 0) && I <= 4096, "I must be multiple of 128 in [128, 4096]");
  TORCH_CHECK(w13_qweight.size(2) == H / 2 && w2_qweight.size(0) == E &&
                  w2_qweight.size(1) == H && w2_qweight.size(2) == I / 2,
              "w13/w2 qweight shape mismatch");
  TORCH_CHECK(w13_scales.size(0) == E && w13_scales.size(1) == 2 * I &&
                  w13_scales.size(2) == H / kGroupSize &&
                  w2_scales.size(0) == E && w2_scales.size(1) == H &&
                  w2_scales.size(2) == I / kGroupSize,
              "w13/w2 scales must match group_size=128");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.dim() == 2 &&
                  topk_ids.size(0) == M && topk_weights.size(0) == M &&
                  topk_ids.size(1) == topk_weights.size(1),
              "topk_ids/topk_weights shape mismatch");
  const int32_t topk = static_cast<int32_t>(topk_ids.size(1));
  TORCH_CHECK(topk >= 1 && topk <= 16, "topk must be in [1, 16]");

  TORCH_CHECK(topk_ids.dtype() == torch::kInt32 || topk_ids.dtype() == torch::kInt64,
              "topk_ids must be int32 or int64");
  TORCH_CHECK(topk_weights.dtype() == torch::kFloat32 || topk_weights.dtype() == torch::kBFloat16,
              "topk_weights must be float32 or bf16");

  // Explicit LSC alignment checks
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w13_qweight.data_ptr()) % 64 == 0) &&
                  (reinterpret_cast<uintptr_t>(w2_qweight.data_ptr()) % 64 == 0),
              "w13_qweight/w2_qweight must be 64B-aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w13_scales.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(w2_scales.data_ptr()) % 8 == 0),
              "w13_scales must be 16B-aligned and w2_scales 8B-aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0),
              "x must be 16B-aligned");

  torch::Tensor out;
  if (out_opt.has_value() && out_opt.value().defined()) {
    out = out_opt.value();
    TORCH_CHECK(out.device() == dev && out.dtype() == torch::kBFloat16 &&
                    out.is_contiguous() && out.dim() == 2 &&
                    out.size(0) == M && out.size(1) == H &&
                    (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0),
                "out buffer invalid");
  } else {
    out = torch::empty({M, H}, x.options());
  }
  if (M == 0) return out;
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0),
              "out must be 16B-aligned");

  torch::Tensor mid;
  if (mid_opt.has_value() && mid_opt.value().defined()) {
    mid = mid_opt.value();
    TORCH_CHECK(mid.device() == dev && mid.dtype() == torch::kBFloat16 &&
                    mid.is_contiguous() && mid.numel() >= static_cast<int64_t>(M) * topk * I &&
                    (reinterpret_cast<uintptr_t>(mid.data_ptr()) % 16 == 0),
                "mid scratch invalid");
  } else {
    mid = torch::empty({M, topk, I}, x.options());
  }
  TORCH_CHECK((reinterpret_cast<uintptr_t>(mid.data_ptr()) % 16 == 0),
              "mid must be 16B-aligned");

  auto& queue = c10::xpu::getCurrentXPUStream(dev.index()).queue();
  const auto* x_p = reinterpret_cast<const uint16_t*>(x.data_ptr());
  const auto* w13_q_p = reinterpret_cast<const uint8_t*>(w13_qweight.data_ptr());
  const auto* w13_s_p = reinterpret_cast<const uint16_t*>(w13_scales.data_ptr());
  const auto* w2_q_p = reinterpret_cast<const uint8_t*>(w2_qweight.data_ptr());
  const auto* w2_s_p = reinterpret_cast<const uint16_t*>(w2_scales.data_ptr());
  const void* ids_p = topk_ids.data_ptr();
  const void* tw_p = topk_weights.data_ptr();
  auto* mid_p = reinterpret_cast<uint16_t*>(mid.data_ptr());
  auto* out_p = reinterpret_cast<uint16_t*>(out.data_ptr());

  const bool idx_i64 = (topk_ids.dtype() == torch::kInt64);
  const bool tw_bf16 = (topk_weights.dtype() == torch::kBFloat16);
  const float rsf = static_cast<float>(routed_scaling_factor);

  // Auto-select NCOLS if <= 0: NCOLS=1 (256B loads, max thread occupancy) for M<=2; NCOLS=4 for M>=3!
  const int64_t eff_nc13 = (ncols_w13 <= 0) ? ((M <= 2) ? 1 : 4) : ncols_w13;
  const int64_t eff_nc2 = (ncols_w2 <= 0) ? ((M <= 2) ? 1 : 4) : ncols_w2;

  // Dispatch W13 (SWIZZLE=1 N-block-outer keeps active expert slice << 24 MiB L2!)
  if (eff_nc13 == 1) {
    launch_w13_noslm<1, 16, 1>(queue, x_p, ids_p, w13_q_p, w13_s_p, mid_p, M, topk, E, H, I, idx_i64);
  } else {
    launch_w13_noslm<4, 8, 1>(queue, x_p, ids_p, w13_q_p, w13_s_p, mid_p, M, topk, E, H, I, idx_i64);
  }

  // Dispatch W2 (SWIZZLE=1 N-block-outer)
  if (eff_nc2 == 1) {
    if (I == 512) launch_w2_noslm<512, 1, 16, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
    else if (I == 256) launch_w2_noslm<256, 1, 16, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
    else if (I == 128) launch_w2_noslm<128, 1, 16, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
    else launch_w2_noslm<0, 1, 16, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
  } else {
    if (I == 512) launch_w2_noslm<512, 4, 8, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
    else if (I == 256) launch_w2_noslm<256, 4, 8, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
    else if (I == 128) launch_w2_noslm<128, 4, 8, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
    else launch_w2_noslm<0, 4, 8, 1>(queue, mid_p, ids_p, tw_p, w2_q_p, w2_s_p, out_p, M, topk, E, H, I, rsf, idx_i64, tw_bf16);
  }
  (void)swizzle;

  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_int4_esimd_forward", &moe_int4_esimd_forward,
        "2-launch zero-SLM multi-channel K-inner Intel ESIMD INT4 MoE (w13_silu + w2_reduce) for SGLang-XPU",
        py::arg("x"),
        py::arg("w13_qweight"), py::arg("w13_scales"),
        py::arg("w2_qweight"), py::arg("w2_scales"),
        py::arg("topk_weights"), py::arg("topk_ids"),
        py::arg("routed_scaling_factor") = 1.0,
        py::arg("ncols_w13") = 0,
        py::arg("ncols_w2") = 0,
        py::arg("swizzle") = 1,
        py::arg("mid") = py::none(),
        py::arg("out") = py::none());
}
