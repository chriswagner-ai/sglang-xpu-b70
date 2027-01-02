// SPDX-License-Identifier: Apache-2.0
// Intel Arc Pro B70 (BMG-G31 / Xe2) XMX-DPAS + Streaming Zero-Spill ESIMD
// Fused HyperConnection Kernels for SGLang-XPU main-v9
// (`sglang-xpu:main-k090-neo2644`, Python 3.12, torch 2.14.0+xpu).
//
// Accelerates SGLang main-v8's 80-site replicated GatedResidual.mix chain across
// ALL topologies (TP=1, TP=2, TP=4):
//   main-v8 (6 launches/site = 480 launches/step):
//     F.linear(normed, down_inj_w[272,8192]) + 2x .contiguous() + hc_silu +
//     F.linear(act, up_w[8192,256]) + hc_gate_mix
//
//   main-v9 ESIMD:
//     - M == 1 (2 launches/site = 160 launches/step, -320 launches):
//         1. SglHcDownSiluM1:  65 WGs x 32 th, 128B streaming down_inj_w (no 12-row pad)
//         2. SglHcUpGateMixM1: 64 WGs x 32 th (1.00 wave), GRF-resident FP32 act[256]
//            + 256B streaming up_w -> mixed [1, 2048] (0 SLM, 0 barriers!)
//     - 2 <= M <= 64 (Hardware lsc_load_2d(Transposed=true) + XMX xmx::dpas<8, M_REP>):
//         1. SglHcDownDpasV2:  K_STEP=32, 64B lsc_load_2d(NBlocks=2) A-loads + N_TH=2
//            reused transposed VNNI B-loads -> L2-resident partial [k_splits, M, N_pad]
//         2. SglHcDownReduceSilu: tiny L2-hot deterministic reduce + exact BF16 SiLU
//            -> activated [M, LR] + inj_logits [M, HC]
//         3. SglHcUpGateMixDpasV3: 32 WGs (1 WG/Xe2 core), K_STEP=32, L1-resident
//            lsc_load_2d(NBlocks=2) on activated (0 prologue, 0 act SLM), K_TH=2,
//            100%-active 32-thread vectorized SIMD16 gate_mix epilogue!
//            (Caller can also select oneDNN F.linear(up_w) + hc_gate_mix above empirical crossover.)
//     - M > 64 (prefill fallback):
//         4. SglHcSplitSilu: 1-launch strided proj [M, >=LR+HC] -> activated + inj_logits.
//
// Safety invariants:
//   - Zero weight repacking (0 extra VRAM). Zero cross-WG sync, zero atomics.
//   - Bit-exact deterministic across XPUGraph capture & replay.
//   - All register arrays strictly compile-time indexed -> 100% numGRF=128, 0 B spill.

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {

constexpr int MAX_DPAS_M = 64;

ESIMD_INLINE float bf16_bits_to_fp32(uint16_t raw) {
  uint32_t u = static_cast<uint32_t>(raw) << 16u;
  return sycl::bit_cast<float>(u);
}

ESIMD_INLINE uint16_t fp32_to_bf16_rne_scalar(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  uint32_t lsb = (u >> 16u) & 1u;
  u = u + 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16u);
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

ESIMD_INLINE float hsum16(esimd::simd<float, 16> v) {
  auto s8 = v.select<8, 1>(0) + v.select<8, 1>(8);
  auto s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
  return (s4[0] + s4[1]) + (s4[2] + s4[3]);
}

ESIMD_INLINE float hsum32(esimd::simd<float, 32> v) {
  return hsum16(v.select<16, 1>(0) + v.select<16, 1>(16));
}

// ============================================================================
// M == 1 Ultra-Fast Streaming GEMV Kernels (0 partial buf, 0 prologue)
// ============================================================================
struct SglHcDownSiluM1Kernel;

void launch_hc_down_silu_m1(
    sycl::queue& q,
    const uint16_t* normed_ptr,
    const uint16_t* w_ptr,
    uint16_t* act_ptr,
    uint16_t* inj_ptr,
    int K,
    int N_total,
    int lowrank,
    int hc_count) {
  constexpr int K_TH = 32;
  constexpr int N_PER_WG = 4;
  constexpr int SLM_BYTES = N_PER_WG * K_TH * static_cast<int>(sizeof(float));

  const int num_wgs = (N_total + N_PER_WG - 1) / N_PER_WG;
  const int k_chunks64 = K / 64;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  sycl::nd_range<1> ndr(
      sycl::range<1>(static_cast<size_t>(num_wgs) * K_TH),
      sycl::range<1>(K_TH));

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglHcDownSiluM1Kernel>(
        ndr,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<SLM_BYTES>();

          const int wg = static_cast<int>(item.get_group(0));
          const int kt = static_cast<int>(item.get_local_id(0));
          const int n0 = wg * N_PER_WG;

          esimd::properties props_w{
              esimd::cache_hint_L1<esimd::cache_hint::streaming>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
              esimd::alignment<64>};
          esimd::properties props_x{
              esimd::cache_hint_L1<esimd::cache_hint::cached>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
              esimd::alignment<64>};

          esimd::simd<float, 16> acc0 = 0.0f;
          esimd::simd<float, 16> acc1 = 0.0f;
          esimd::simd<float, 16> acc2 = 0.0f;
          esimd::simd<float, 16> acc3 = 0.0f;

          for (int c = kt; c < k_chunks64; c += K_TH) {
            const int64_t k_off = static_cast<int64_t>(c) * 64;
            // Issue all 4 streaming 128B weight loads back-to-back for 4x MLP hiding!
            esimd::simd<uint16_t, 64> w0 = (n0 + 0 < N_total)
                ? esimd::block_load<uint16_t, 64>(w_ptr + static_cast<int64_t>(n0 + 0) * K + k_off, props_w)
                : esimd::simd<uint16_t, 64>(0);
            esimd::simd<uint16_t, 64> w1 = (n0 + 1 < N_total)
                ? esimd::block_load<uint16_t, 64>(w_ptr + static_cast<int64_t>(n0 + 1) * K + k_off, props_w)
                : esimd::simd<uint16_t, 64>(0);
            esimd::simd<uint16_t, 64> w2 = (n0 + 2 < N_total)
                ? esimd::block_load<uint16_t, 64>(w_ptr + static_cast<int64_t>(n0 + 2) * K + k_off, props_w)
                : esimd::simd<uint16_t, 64>(0);
            esimd::simd<uint16_t, 64> w3 = (n0 + 3 < N_total)
                ? esimd::block_load<uint16_t, 64>(w_ptr + static_cast<int64_t>(n0 + 3) * K + k_off, props_w)
                : esimd::simd<uint16_t, 64>(0);

            auto x_raw = esimd::block_load<uint16_t, 64>(normed_ptr + k_off, props_x);
            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
              const int off = q4 * 16;
              auto xf = bf16_to_fp32<16>(x_raw.select<16, 1>(off));
              acc0 += xf * bf16_to_fp32<16>(w0.select<16, 1>(off));
              acc1 += xf * bf16_to_fp32<16>(w1.select<16, 1>(off));
              acc2 += xf * bf16_to_fp32<16>(w2.select<16, 1>(off));
              acc3 += xf * bf16_to_fp32<16>(w3.select<16, 1>(off));
            }
          }

          esimd::slm_scalar_store<float>(static_cast<uint32_t>((0 * K_TH + kt) * 4), hsum16(acc0));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((1 * K_TH + kt) * 4), hsum16(acc1));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((2 * K_TH + kt) * 4), hsum16(acc2));
          esimd::slm_scalar_store<float>(static_cast<uint32_t>((3 * K_TH + kt) * 4), hsum16(acc3));
          esimd::barrier();

          if (kt < N_PER_WG) {
            const int n = n0 + kt;
            if (n < N_total) {
              auto parts = esimd::slm_block_load<float, 32>(static_cast<uint32_t>((kt * K_TH) * 4));
              const uint16_t raw = fp32_to_bf16_rne_scalar(hsum32(parts));
              if (n < lowrank) {
                const float v = bf16_bits_to_fp32(raw) * inv_hc;
                const float s = v / (1.0f + sycl::exp(-v));
                act_ptr[n] = fp32_to_bf16_rne_scalar(s);
              } else if (inj_ptr != nullptr) {
                inj_ptr[n - lowrank] = raw;
              }
            }
          }
        });
  });
}

struct SglHcUpGateMixM1Kernel;

void launch_hc_up_gate_mix_m1(
    sycl::queue& q,
    const uint16_t* act_ptr,
    const uint16_t* up_w_ptr,
    const uint16_t* normed_ptr,
    uint16_t* mixed_ptr,
    int H,
    int LR,
    int hc_count) {
  constexpr int WG_SIZE = 32;
  const int num_wgs = (H + WG_SIZE - 1) / WG_SIZE;
  const int lr_chunks128 = LR / 128;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  sycl::nd_range<1> ndr(
      sycl::range<1>(static_cast<size_t>(num_wgs) * WG_SIZE),
      sycl::range<1>(WG_SIZE));

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglHcUpGateMixM1Kernel>(
        ndr,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int col = static_cast<int>(item.get_group(0)) * WG_SIZE + static_cast<int>(item.get_local_id(0));
          if (col >= H) return;

          esimd::properties props_w{
              esimd::cache_hint_L1<esimd::cache_hint::streaming>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
              esimd::alignment<64>};
          esimd::properties props_a{
              esimd::cache_hint_L1<esimd::cache_hint::cached>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
              esimd::alignment<64>};

          if (LR == 256) {
            auto a_lo = esimd::block_load<uint16_t, 128>(act_ptr, props_a);
            auto a_hi = esimd::block_load<uint16_t, 128>(act_ptr + 128, props_a);
            auto af0 = bf16_to_fp32<32>(a_lo.select<32, 1>(0));
            auto af1 = bf16_to_fp32<32>(a_lo.select<32, 1>(32));
            auto af2 = bf16_to_fp32<32>(a_lo.select<32, 1>(64));
            auto af3 = bf16_to_fp32<32>(a_lo.select<32, 1>(96));
            auto af4 = bf16_to_fp32<32>(a_hi.select<32, 1>(0));
            auto af5 = bf16_to_fp32<32>(a_hi.select<32, 1>(32));
            auto af6 = bf16_to_fp32<32>(a_hi.select<32, 1>(64));
            auto af7 = bf16_to_fp32<32>(a_hi.select<32, 1>(96));

            float mix_sum = 0.0f;
            for (int s = 0; s < hc_count; ++s) {
              const int64_t row = static_cast<int64_t>(s) * H + col;
              const uint16_t* w_row = up_w_ptr + row * 256;
              auto w_lo = esimd::block_load<uint16_t, 128>(w_row, props_w);
              auto w_hi = esimd::block_load<uint16_t, 128>(w_row + 128, props_w);

              esimd::simd<float, 32> acc = af0 * bf16_to_fp32<32>(w_lo.select<32, 1>(0));
              acc += af1 * bf16_to_fp32<32>(w_lo.select<32, 1>(32));
              acc += af2 * bf16_to_fp32<32>(w_lo.select<32, 1>(64));
              acc += af3 * bf16_to_fp32<32>(w_lo.select<32, 1>(96));
              acc += af4 * bf16_to_fp32<32>(w_hi.select<32, 1>(0));
              acc += af5 * bf16_to_fp32<32>(w_hi.select<32, 1>(32));
              acc += af6 * bf16_to_fp32<32>(w_hi.select<32, 1>(64));
              acc += af7 * bf16_to_fp32<32>(w_hi.select<32, 1>(96));

              const float g = bf16_bits_to_fp32(fp32_to_bf16_rne_scalar(hsum32(acc)));
              const float sig = 1.0f / (1.0f + sycl::exp(-g));
              mix_sum += sig * bf16_bits_to_fp32(normed_ptr[row]);
            }
            mixed_ptr[col] = fp32_to_bf16_rne_scalar(mix_sum * inv_hc);
          } else {
            float mix_sum = 0.0f;
            for (int s = 0; s < hc_count; ++s) {
              const int64_t row = static_cast<int64_t>(s) * H + col;
              const uint16_t* w_row = up_w_ptr + row * LR;
              esimd::simd<float, 32> acc = 0.0f;
              for (int c = 0; c < lr_chunks128; ++c) {
                const int off = c * 128;
                auto a_raw = esimd::block_load<uint16_t, 128>(act_ptr + off, props_a);
                auto w_raw = esimd::block_load<uint16_t, 128>(w_row + off, props_w);
                acc += bf16_to_fp32<32>(a_raw.select<32, 1>(0)) * bf16_to_fp32<32>(w_raw.select<32, 1>(0));
                acc += bf16_to_fp32<32>(a_raw.select<32, 1>(32)) * bf16_to_fp32<32>(w_raw.select<32, 1>(32));
                acc += bf16_to_fp32<32>(a_raw.select<32, 1>(64)) * bf16_to_fp32<32>(w_raw.select<32, 1>(64));
                acc += bf16_to_fp32<32>(a_raw.select<32, 1>(96)) * bf16_to_fp32<32>(w_raw.select<32, 1>(96));
              }
              if ((LR % 128) != 0) {
                const int off = lr_chunks128 * 128;
                auto a_raw = esimd::block_load<uint16_t, 64>(act_ptr + off, props_a);
                auto w_raw = esimd::block_load<uint16_t, 64>(w_row + off, props_w);
                acc += bf16_to_fp32<32>(a_raw.select<32, 1>(0)) * bf16_to_fp32<32>(w_raw.select<32, 1>(0));
                acc += bf16_to_fp32<32>(a_raw.select<32, 1>(32)) * bf16_to_fp32<32>(w_raw.select<32, 1>(32));
              }
              const float g = bf16_bits_to_fp32(fp32_to_bf16_rne_scalar(hsum32(acc)));
              const float sig = 1.0f / (1.0f + sycl::exp(-g));
              mix_sum += sig * bf16_bits_to_fp32(normed_ptr[row]);
            }
            mixed_ptr[col] = fp32_to_bf16_rne_scalar(mix_sum * inv_hc);
          }
        });
  });
}

// ============================================================================
// Kernel 1 (M = 2..64): XMX-DPAS Split-K Down+Inject Projection (K_STEP=32, N_TH=1|2)
// ============================================================================
template <int M_TILES, int M_REP, int N_TH, int K_TH>
struct SglHcDownDpasV2Kernel;

template <int M_TILES, int M_REP, int N_TH, int K_TH>
void launch_hc_down_dpas_v2(
    sycl::queue& q,
    const uint16_t* normed_ptr,
    const uint16_t* w_ptr,
    float* partial_ptr,
    int M,
    int K,
    int N_total,
    int N_pad,
    int k_splits) {
  constexpr int N_PER_WG = N_TH * 16;
  constexpr int SLM_BYTES = K_TH * M_REP * 16 * static_cast<int>(sizeof(float));

  const int num_n_wgs = (N_pad + N_PER_WG - 1) / N_PER_WG;
  const int num_wgs = num_n_wgs * k_splits;
  const int total_k32 = K / 32;
  const int k32_per_split = total_k32 / k_splits;

  const uint32_t surf_w = static_cast<uint32_t>(K * 2 - 1);
  const uint32_t w_surf_h = static_cast<uint32_t>(N_total - 1);
  const uint32_t a_surf_h = static_cast<uint32_t>(M - 1);
  const uint32_t* w32_ptr = reinterpret_cast<const uint32_t*>(w_ptr);

  sycl::nd_range<1> ndr(
      sycl::range<1>(static_cast<size_t>(num_wgs) * K_TH),
      sycl::range<1>(K_TH));

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglHcDownDpasV2Kernel<M_TILES, M_REP, N_TH, K_TH>>(
        ndr,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          esimd::slm_init<SLM_BYTES>();

          const int wg = static_cast<int>(item.get_group(0));
          const int kt = static_cast<int>(item.get_local_id(0));
          const int ks = wg / num_n_wgs;
          const int n_wg = wg % num_n_wgs;
          const int n_base = n_wg * N_PER_WG;

          const int step_begin = ks * k32_per_split;
          const int step_end = (ks + 1 == k_splits) ? total_k32 : (step_begin + k32_per_split);

          esimd::simd<float, M_REP * 16> acc[N_TH][M_TILES];
          #pragma unroll
          for (int nt = 0; nt < N_TH; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              acc[nt][mt] = 0.0f;
            }
          }

          for (int step32 = step_begin + kt; step32 < step_end; step32 += K_TH) {
            const int k_bf16 = step32 * 32;
            const int k_u32 = step32 * 16;

            esimd::simd<bf16, 256> b0_lo, b0_hi, b1_lo, b1_hi;
            {
              auto u_lo = xesimd::lsc_load_2d<
                  uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                  esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                  w32_ptr, surf_w, w_surf_h, surf_w, k_u32, n_base);
              auto u_hi = xesimd::lsc_load_2d<
                  uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                  esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                  w32_ptr, surf_w, w_surf_h, surf_w, k_u32 + 8, n_base);
              b0_lo = u_lo.template bit_cast_view<bf16>().read();
              b0_hi = u_hi.template bit_cast_view<bf16>().read();
            }
            if constexpr (N_TH == 2) {
              auto u_lo = xesimd::lsc_load_2d<
                  uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                  esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                  w32_ptr, surf_w, w_surf_h, surf_w, k_u32, n_base + 16);
              auto u_hi = xesimd::lsc_load_2d<
                  uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                  esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                  w32_ptr, surf_w, w_surf_h, surf_w, k_u32 + 8, n_base + 16);
              b1_lo = u_lo.template bit_cast_view<bf16>().read();
              b1_hi = u_hi.template bit_cast_view<bf16>().read();
            }

            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const int m0 = mt * M_REP;
              auto a_pair = xesimd::lsc_load_2d<
                  uint16_t, 16, M_REP, /*NBlocks=*/2, /*Transposed=*/false, /*Transformed=*/false,
                  esimd::cache_hint::cached, esimd::cache_hint::cached>(
                  normed_ptr, surf_w, a_surf_h, surf_w, k_bf16, m0);
              esimd::simd<bf16, M_REP * 16> a_lo =
                  a_pair.template select<M_REP * 16, 1>(0).template bit_cast_view<bf16>().read();
              esimd::simd<bf16, M_REP * 16> a_hi =
                  a_pair.template select<M_REP * 16, 1>(M_REP * 16).template bit_cast_view<bf16>().read();

              acc[0][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[0][mt], b0_lo, a_lo);
              acc[0][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[0][mt], b0_hi, a_hi);
              if constexpr (N_TH == 2) {
                acc[1][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[1][mt], b1_lo, a_lo);
                acc[1][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[1][mt], b1_hi, a_hi);
              }
            }
          }

          esimd::properties props_out64{esimd::alignment<64>};

          #pragma unroll
          for (int nt = 0; nt < N_TH; ++nt) {
            const int n0 = n_base + nt * 16;
            if (n0 < N_pad) {
              #pragma unroll
              for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int r = 0; r < M_REP; ++r) {
                  esimd::slm_block_store<float, 16>(
                      static_cast<uint32_t>((kt * M_REP + r) * 64),
                      acc[nt][mt].template select<16, 1>(r * 16));
                }
                esimd::barrier();

                if (kt < M_REP) {
                  const int m = mt * M_REP + kt;
                  if (m < M) {
                    esimd::simd<float, 16> sum = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < K_TH; ++t) {
                      sum += esimd::slm_block_load<float, 16>(
                          static_cast<uint32_t>((t * M_REP + kt) * 64));
                    }
                    float* dst = partial_ptr + (static_cast<int64_t>(ks) * M + m) * N_pad + n0;
                    esimd::block_store<float, 16>(dst, sum, props_out64);
                  }
                }
                esimd::barrier();
              }
            }
          }
        });
  });
}

// ============================================================================
// Kernel 1b (L2-hot tiny reduce): partial [k_splits, M, N_pad] -> act [M, LR] + inj [M, HC]
// ============================================================================
struct SglHcDownReduceSiluKernel;

void launch_hc_down_reduce_silu(
    sycl::queue& q,
    const float* partial_ptr,
    uint16_t* act_ptr,
    uint16_t* inj_ptr,
    int M,
    int lowrank,
    int hc_count,
    int N_pad,
    int k_splits) {
  constexpr int WG_SIZE = 16;
  const int lr_vec16 = lowrank / 16;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  sycl::nd_range<1> ndr(
      sycl::range<1>(static_cast<size_t>(M) * WG_SIZE),
      sycl::range<1>(WG_SIZE));

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglHcDownReduceSiluKernel>(
        ndr,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int m = static_cast<int>(item.get_group(0));
          const int tid = static_cast<int>(item.get_local_id(0));
          esimd::properties props_64{
              esimd::cache_hint_L1<esimd::cache_hint::cached>,
              esimd::cache_hint_L2<esimd::cache_hint::cached>,
              esimd::alignment<64>};
          esimd::properties props_32{esimd::alignment<32>};

          for (int blk = tid; blk < lr_vec16; blk += WG_SIZE) {
            const int c16 = blk * 16;
            esimd::simd<float, 16> sum = 0.0f;
            for (int ks = 0; ks < k_splits; ++ks) {
              sum += esimd::block_load<float, 16>(
                  partial_ptr + (static_cast<int64_t>(ks) * M + m) * N_pad + c16, props_64);
            }
            esimd::simd<float, 16> v = round_bf16<16>(sum) * inv_hc;
            esimd::simd<float, 16> s = v / (1.0f + esimd::exp(-v));
            esimd::block_store<uint16_t, 16>(
                act_ptr + static_cast<int64_t>(m) * lowrank + c16,
                fp32_to_bf16_rne<16>(s),
                props_32);
          }

          if (inj_ptr != nullptr) {
            for (int c = tid; c < hc_count; c += WG_SIZE) {
              float sum = 0.0f;
              for (int ks = 0; ks < k_splits; ++ks) {
                sum += partial_ptr[(static_cast<int64_t>(ks) * M + m) * N_pad + lowrank + c];
              }
              inj_ptr[static_cast<int64_t>(m) * hc_count + c] = fp32_to_bf16_rne_scalar(sum);
            }
          }
        });
  });
}

// ============================================================================
// Kernel 2 (M = 2..64): Zero-Prologue K_STEP=32 L1-A XMX-DPAS Up + 100%-Active GateMix
// ============================================================================
template <int M_TILES, int M_REP, int N_TH, int HT_WG, int S_TH, int K_TH>
struct SglHcUpGateMixDpasV3Kernel;

template <int M_TILES, int M_REP, int N_TH, int HT_WG, int S_TH, int K_TH>
void launch_hc_up_gate_mix_dpas_v3(
    sycl::queue& q,
    const uint16_t* act_ptr,
    const uint16_t* up_w_ptr,
    const uint16_t* normed_ptr,
    uint16_t* mixed_ptr,
    int M,
    int H,
    int LR,
    int hc_count) {
  constexpr int WG_SIZE = HT_WG * S_TH * K_TH;
  constexpr int H_PER_WG = HT_WG * N_TH * 16;
  // For S_TH==4, store ALL N_TH tiles at once in SLM -> 1 barrier per M_TILE & 32/32 threads active!
  constexpr int SLM_BYTES = (S_TH == 4)
      ? (WG_SIZE * N_TH * M_REP * 16 * static_cast<int>(sizeof(float)))
      : 64;

  const int num_wgs = (H + H_PER_WG - 1) / H_PER_WG;
  const int lr_k32 = LR / 32;  // LR % 64 == 0 -> exact!
  const int64_t HC_H = static_cast<int64_t>(hc_count) * H;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  const uint32_t u_surf_w = static_cast<uint32_t>(LR * 2 - 1);
  const uint32_t u_surf_h = static_cast<uint32_t>(HC_H - 1);
  const uint32_t a_surf_h = static_cast<uint32_t>(M - 1);
  const uint32_t* up_w32 = reinterpret_cast<const uint32_t*>(up_w_ptr);

  sycl::nd_range<1> ndr(
      sycl::range<1>(static_cast<size_t>(num_wgs) * WG_SIZE),
      sycl::range<1>(WG_SIZE));

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglHcUpGateMixDpasV3Kernel<M_TILES, M_REP, N_TH, HT_WG, S_TH, K_TH>>(
        ndr,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          if constexpr (S_TH == 4) {
            esimd::slm_init<SLM_BYTES>();
          }

          const int wg = static_cast<int>(item.get_group(0));
          const int tid = static_cast<int>(item.get_local_id(0));
          const int wg_h0 = wg * H_PER_WG;

          const int ht = tid / (S_TH * K_TH);
          const int st = (tid / K_TH) % S_TH;
          const int kt = tid % K_TH;
          const int h_base = wg_h0 + ht * (N_TH * 16);

          esimd::properties props_32{esimd::alignment<32>};

          if constexpr (S_TH == 4) {
            esimd::simd<float, M_REP * 16> acc[N_TH][M_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TH; ++nt) {
              #pragma unroll
              for (int mt = 0; mt < M_TILES; ++mt) {
                acc[nt][mt] = 0.0f;
              }
            }

            // K_STEP=32: full 64B cachelines on up_w AND 64B NBlocks=2 L1 loads on act!
            for (int step32 = kt; step32 < lr_k32; step32 += K_TH) {
              const int k_bf16 = step32 * 32;
              const int k_u32 = step32 * 16;

              esimd::simd<bf16, 256> b0_lo, b0_hi, b1_lo, b1_hi;
              {
                auto u_lo = xesimd::lsc_load_2d<
                    uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                    esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                    up_w32, u_surf_w, u_surf_h, u_surf_w, k_u32, st * H + h_base);
                auto u_hi = xesimd::lsc_load_2d<
                    uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                    esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                    up_w32, u_surf_w, u_surf_h, u_surf_w, k_u32 + 8, st * H + h_base);
                b0_lo = u_lo.template bit_cast_view<bf16>().read();
                b0_hi = u_hi.template bit_cast_view<bf16>().read();
              }
              if constexpr (N_TH == 2) {
                auto u_lo = xesimd::lsc_load_2d<
                    uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                    esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                    up_w32, u_surf_w, u_surf_h, u_surf_w, k_u32, st * H + h_base + 16);
                auto u_hi = xesimd::lsc_load_2d<
                    uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                    esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                    up_w32, u_surf_w, u_surf_h, u_surf_w, k_u32 + 8, st * H + h_base + 16);
                b1_lo = u_lo.template bit_cast_view<bf16>().read();
                b1_hi = u_hi.template bit_cast_view<bf16>().read();
              }

              #pragma unroll
              for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * M_REP;
                auto a_pair = xesimd::lsc_load_2d<
                    uint16_t, 16, M_REP, /*NBlocks=*/2, /*Transposed=*/false, /*Transformed=*/false,
                    esimd::cache_hint::cached, esimd::cache_hint::cached>(
                    act_ptr, u_surf_w, a_surf_h, u_surf_w, k_bf16, m0);
                esimd::simd<bf16, M_REP * 16> a_lo =
                    a_pair.template select<M_REP * 16, 1>(0).template bit_cast_view<bf16>().read();
                esimd::simd<bf16, M_REP * 16> a_hi =
                    a_pair.template select<M_REP * 16, 1>(M_REP * 16).template bit_cast_view<bf16>().read();

                acc[0][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[0][mt], b0_lo, a_lo);
                acc[0][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[0][mt], b0_hi, a_hi);
                if constexpr (N_TH == 2) {
                  acc[1][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[1][mt], b1_lo, a_lo);
                  acc[1][mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[1][mt], b1_hi, a_hi);
                }
              }
            }

            // Epilogue: 1 single barrier per M_TILE, ALL 32 threads active simultaneously!
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              #pragma unroll
              for (int nt = 0; nt < N_TH; ++nt) {
                #pragma unroll
                for (int r = 0; r < M_REP; ++r) {
                  esimd::slm_block_store<float, 16>(
                      static_cast<uint32_t>(((tid * N_TH + nt) * M_REP + r) * 64),
                      acc[nt][mt].template select<16, 1>(r * 16));
                }
              }
              esimd::barrier();

              constexpr int TOTAL_OUT = HT_WG * N_TH * M_REP;
              for (int out_idx = tid; out_idx < TOTAL_OUT; out_idx += WG_SIZE) {
                const int col_tile = out_idx / M_REP;
                const int e_r = out_idx % M_REP;
                const int e_ht = col_tile / N_TH;
                const int e_nt = col_tile % N_TH;
                const int m = mt * M_REP + e_r;
                const int eh0 = wg_h0 + col_tile * 16;
                if (m < M && eh0 < H) {
                  esimd::simd<float, 16> mix_sum = 0.0f;
                  #pragma unroll
                  for (int s = 0; s < 4; ++s) {
                    const int base_t = (e_ht * 4 + s) * K_TH;
                    esimd::simd<float, 16> g = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < K_TH; ++t) {
                      g += esimd::slm_block_load<float, 16>(
                          static_cast<uint32_t>((((base_t + t) * N_TH + e_nt) * M_REP + e_r) * 64));
                    }
                    g = round_bf16<16>(g);
                    esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-g));
                    esimd::simd<float, 16> nx = bf16_to_fp32<16>(esimd::block_load<uint16_t, 16>(
                        normed_ptr + static_cast<int64_t>(m) * HC_H + static_cast<int64_t>(s) * H + eh0,
                        props_32));
                    mix_sum += sig * nx;
                  }
                  esimd::block_store<uint16_t, 16>(
                      mixed_ptr + static_cast<int64_t>(m) * H + eh0,
                      fp32_to_bf16_rne<16>(mix_sum * 0.25f),
                      props_32);
                }
              }

              if constexpr (M_TILES > 1) {
                if (mt + 1 < M_TILES) {
                  esimd::barrier();
                }
              }
            }
          } else {
            static_assert(S_TH == 1 && K_TH == 1 && N_TH == 1, "General hc_count path");
            esimd::simd<float, M_REP * 16> mix_acc[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              mix_acc[mt] = 0.0f;
            }
            for (int s = 0; s < hc_count; ++s) {
              esimd::simd<float, M_REP * 16> acc[M_TILES];
              #pragma unroll
              for (int mt = 0; mt < M_TILES; ++mt) {
                acc[mt] = 0.0f;
              }
              for (int step32 = 0; step32 < lr_k32; ++step32) {
                const int k_bf16 = step32 * 32;
                const int k_u32 = step32 * 16;
                auto u_lo = xesimd::lsc_load_2d<
                    uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                    esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                    up_w32, u_surf_w, u_surf_h, u_surf_w, k_u32, s * H + h_base);
                auto u_hi = xesimd::lsc_load_2d<
                    uint32_t, 8, 16, 1, /*Transposed=*/true, /*Transformed=*/false,
                    esimd::cache_hint::streaming, esimd::cache_hint::cached>(
                    up_w32, u_surf_w, u_surf_h, u_surf_w, k_u32 + 8, s * H + h_base);
                auto b_lo = u_lo.template bit_cast_view<bf16>().read();
                auto b_hi = u_hi.template bit_cast_view<bf16>().read();
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                  auto a_pair = xesimd::lsc_load_2d<
                      uint16_t, 16, M_REP, /*NBlocks=*/2, /*Transposed=*/false, /*Transformed=*/false,
                      esimd::cache_hint::cached, esimd::cache_hint::cached>(
                      act_ptr, u_surf_w, a_surf_h, u_surf_w, k_bf16, mt * M_REP);
                  auto a_lo = a_pair.template select<M_REP * 16, 1>(0).template bit_cast_view<bf16>().read();
                  auto a_hi = a_pair.template select<M_REP * 16, 1>(M_REP * 16).template bit_cast_view<bf16>().read();
                  acc[mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[mt], b_lo, a_lo);
                  acc[mt] = xmx::dpas<8, M_REP, float, float, bf16, bf16>(acc[mt], b_hi, a_hi);
                }
              }
              if (h_base < H) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                  #pragma unroll
                  for (int r = 0; r < M_REP; ++r) {
                    const int m = mt * M_REP + r;
                    if (m < M) {
                      esimd::simd<float, 16> g = round_bf16<16>(acc[mt].template select<16, 1>(r * 16));
                      esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-g));
                      esimd::simd<float, 16> nx = bf16_to_fp32<16>(esimd::block_load<uint16_t, 16>(
                          normed_ptr + static_cast<int64_t>(m) * HC_H + static_cast<int64_t>(s) * H + h_base,
                          props_32));
                      mix_acc[mt].template select<16, 1>(r * 16) += sig * nx;
                    }
                  }
                }
              }
            }
            if (h_base < H) {
              #pragma unroll
              for (int mt = 0; mt < M_TILES; ++mt) {
                #pragma unroll
                for (int r = 0; r < M_REP; ++r) {
                  const int m = mt * M_REP + r;
                  if (m < M) {
                    esimd::block_store<uint16_t, 16>(
                        mixed_ptr + static_cast<int64_t>(m) * H + h_base,
                        fp32_to_bf16_rne<16>(mix_acc[mt].template select<16, 1>(r * 16) * inv_hc),
                        props_32);
                  }
                }
              }
            }
          }
        });
  });
}

// ============================================================================
// Kernel 3: Fused Split + SiLU(x / hc_count) for Prefill Fallback (any M >= 1)
// ============================================================================
struct SglHcSplitSiluKernel;

void launch_hc_split_silu(
    sycl::queue& q,
    const uint16_t* proj_ptr,
    uint16_t* act_ptr,
    uint16_t* inj_ptr,
    int M,
    int64_t proj_stride0,
    int lowrank,
    int hc_count) {
  constexpr int WG_SIZE = 16;
  const int lr_blocks = lowrank / 16;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  sycl::nd_range<1> ndr(
      sycl::range<1>(static_cast<size_t>(M) * WG_SIZE),
      sycl::range<1>(WG_SIZE));

  q.submit([&](sycl::handler& h) {
    h.parallel_for<SglHcSplitSiluKernel>(
        ndr,
        [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
          const int m = static_cast<int>(item.get_group(0));
          const int tid = static_cast<int>(item.get_local_id(0));
          const uint16_t* row_in = proj_ptr + static_cast<int64_t>(m) * proj_stride0;
          uint16_t* row_act = act_ptr + static_cast<int64_t>(m) * lowrank;

          esimd::properties props_32{esimd::alignment<32>};

          for (int blk = tid; blk < lr_blocks; blk += WG_SIZE) {
            const int off = blk * 16;
            esimd::simd<uint16_t, 16> raw =
                esimd::block_load<uint16_t, 16>(row_in + off, props_32);
            esimd::simd<float, 16> v = bf16_to_fp32<16>(raw) * inv_hc;
            esimd::simd<float, 16> s = v / (1.0f + esimd::exp(-v));
            esimd::block_store<uint16_t, 16>(row_act + off, fp32_to_bf16_rne<16>(s), props_32);
          }

          if (inj_ptr != nullptr) {
            for (int c = tid; c < hc_count; c += WG_SIZE) {
              inj_ptr[static_cast<int64_t>(m) * hc_count + c] = row_in[lowrank + c];
            }
          }
        });
  });
}

inline int choose_k_splits(int64_t K, int64_t M) {
  if (M <= 32) {
    if (K >= 2048 && (K % 2048) == 0) return 4;
    if (K >= 1024 && (K % 1024) == 0) return 2;
    return 1;
  }
  if (K >= 1024 && (K % 1024) == 0) return 2;
  return 1;
}

}  // namespace

// ============================================================================
// PyTorch / pybind11 Entry Points
// ============================================================================

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> hc_down_silu_esimd(
    const torch::Tensor& normed,
    const torch::Tensor& down_inj_w,
    int64_t lowrank,
    int64_t hc_count,
    bool has_inject) {
  TORCH_CHECK(normed.is_xpu() && down_inj_w.is_xpu(), "hc_down_silu_esimd: inputs must be on XPU");
  TORCH_CHECK(normed.dtype() == torch::kBFloat16 && down_inj_w.dtype() == torch::kBFloat16,
              "hc_down_silu_esimd: inputs must be bfloat16");
  TORCH_CHECK(normed.is_contiguous() && down_inj_w.is_contiguous(),
              "hc_down_silu_esimd: inputs must be contiguous");
  TORCH_CHECK(normed.dim() == 2 && down_inj_w.dim() == 2,
              "hc_down_silu_esimd: inputs must be 2D");
  TORCH_CHECK(lowrank > 0 && (lowrank % 16) == 0 && hc_count > 0,
              "hc_down_silu_esimd: lowrank must be positive multiple of 16 and hc_count > 0");

  const int64_t M = normed.size(0);
  const int64_t K = normed.size(1);
  const int64_t N_expected = lowrank + (has_inject ? hc_count : 0);
  const int64_t N_pad = ((N_expected + 15) / 16) * 16;
  TORCH_CHECK(down_inj_w.size(1) == K, "hc_down_silu_esimd: K mismatch");
  TORCH_CHECK(down_inj_w.size(0) >= N_expected,
              "hc_down_silu_esimd: down_inj_w rows too small");
  TORCH_CHECK(K >= 128 && (K % 128) == 0, "hc_down_silu_esimd: K must be a multiple of 128");
  TORCH_CHECK(M <= MAX_DPAS_M, "hc_down_silu_esimd: M must be <= 64");

  auto opts = normed.options();
  torch::Tensor act = torch::empty({M, lowrank}, opts);
  c10::optional<torch::Tensor> inj = has_inject
      ? c10::optional<torch::Tensor>(torch::empty({M, hc_count}, opts))
      : c10::nullopt;
  if (M == 0) {
    return std::make_tuple(act, inj);
  }

  const auto* normed_ptr = reinterpret_cast<const uint16_t*>(normed.data_ptr());
  const auto* w_ptr = reinterpret_cast<const uint16_t*>(down_inj_w.data_ptr());
  auto* act_ptr = reinterpret_cast<uint16_t*>(act.data_ptr());
  uint16_t* inj_ptr = has_inject ? reinterpret_cast<uint16_t*>(inj->data_ptr()) : nullptr;

  TORCH_CHECK((reinterpret_cast<uintptr_t>(normed_ptr) & 63u) == 0u,
              "hc_down_silu_esimd: normed pointer must be 64B aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w_ptr) & 63u) == 0u,
              "hc_down_silu_esimd: down_inj_w pointer must be 64B aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(act_ptr) & 31u) == 0u,
              "hc_down_silu_esimd: act pointer must be 32B aligned");

  auto& q = c10::xpu::getCurrentXPUStream(normed.device().index()).queue();
  const int m_i = static_cast<int>(M);
  const int k_i = static_cast<int>(K);
  const int n_i = static_cast<int>(N_expected);
  const int np_i = static_cast<int>(N_pad);
  const int lr_i = static_cast<int>(lowrank);
  const int hc_i = static_cast<int>(hc_count);

  if (m_i == 1) {
    launch_hc_down_silu_m1(q, normed_ptr, w_ptr, act_ptr, inj_ptr, k_i, n_i, lr_i, hc_i);
    return std::make_tuple(act, inj);
  }

  const int k_splits = choose_k_splits(K, M);
  torch::Tensor partial = torch::empty({k_splits, M, N_pad}, normed.options().dtype(torch::kFloat32));
  auto* partial_ptr = partial.data_ptr<float>();
  TORCH_CHECK((reinterpret_cast<uintptr_t>(partial_ptr) & 63u) == 0u,
              "hc_down_silu_esimd: partial pointer must be 64B aligned");

  if (m_i <= 4) {
    launch_hc_down_dpas_v2<1, 4, 2, 32>(q, normed_ptr, w_ptr, partial_ptr, m_i, k_i, n_i, np_i, k_splits);
  } else if (m_i <= 8) {
    launch_hc_down_dpas_v2<1, 8, 2, 32>(q, normed_ptr, w_ptr, partial_ptr, m_i, k_i, n_i, np_i, k_splits);
  } else if (m_i <= 16) {
    launch_hc_down_dpas_v2<2, 8, 2, 32>(q, normed_ptr, w_ptr, partial_ptr, m_i, k_i, n_i, np_i, k_splits);
  } else if (m_i <= 32) {
    launch_hc_down_dpas_v2<4, 8, 2, 32>(q, normed_ptr, w_ptr, partial_ptr, m_i, k_i, n_i, np_i, k_splits);
  } else {
    launch_hc_down_dpas_v2<8, 8, 1, 32>(q, normed_ptr, w_ptr, partial_ptr, m_i, k_i, n_i, np_i, k_splits);
  }
  launch_hc_down_reduce_silu(q, partial_ptr, act_ptr, inj_ptr, m_i, lr_i, hc_i, np_i, k_splits);
  return std::make_tuple(act, inj);
}

torch::Tensor hc_up_gate_mix_esimd(
    const torch::Tensor& activated,
    const torch::Tensor& up_w,
    const torch::Tensor& normed,
    int64_t hc_count) {
  TORCH_CHECK(activated.is_xpu() && up_w.is_xpu() && normed.is_xpu(),
              "hc_up_gate_mix_esimd: inputs must be on XPU");
  TORCH_CHECK(activated.dtype() == torch::kBFloat16 && up_w.dtype() == torch::kBFloat16 &&
                  normed.dtype() == torch::kBFloat16,
              "hc_up_gate_mix_esimd: inputs must be bfloat16");
  TORCH_CHECK(activated.is_contiguous() && up_w.is_contiguous() && normed.is_contiguous(),
              "hc_up_gate_mix_esimd: inputs must be contiguous");
  TORCH_CHECK(activated.dim() == 2 && up_w.dim() == 2 && normed.dim() == 2,
              "hc_up_gate_mix_esimd: inputs must be 2D");
  TORCH_CHECK(hc_count > 0, "hc_up_gate_mix_esimd: hc_count must be > 0");

  const int64_t M = activated.size(0);
  const int64_t LR = activated.size(1);
  const int64_t HC_H = normed.size(1);
  TORCH_CHECK(normed.size(0) == M, "hc_up_gate_mix_esimd: M mismatch");
  TORCH_CHECK(up_w.size(0) == HC_H && up_w.size(1) == LR, "hc_up_gate_mix_esimd: up_w shape mismatch");
  TORCH_CHECK((HC_H % hc_count) == 0, "hc_up_gate_mix_esimd: normed dim1 not divisible by hc_count");
  const int64_t H = HC_H / hc_count;
  TORCH_CHECK(H > 0 && (H % 16) == 0, "hc_up_gate_mix_esimd: hidden_size must be multiple of 16");
  TORCH_CHECK(LR >= 64 && (LR % 64) == 0, "hc_up_gate_mix_esimd: lowrank must be multiple of 64");
  TORCH_CHECK(M <= MAX_DPAS_M, "hc_up_gate_mix_esimd: M must be <= 64");
  TORCH_CHECK(hc_count == 4 || M <= 32, "hc_up_gate_mix_esimd: general hc_count != 4 requires M <= 32");

  torch::Tensor mixed = torch::empty({M, H}, activated.options());
  if (M == 0) {
    return mixed;
  }

  const auto* act_ptr = reinterpret_cast<const uint16_t*>(activated.data_ptr());
  const auto* up_w_ptr = reinterpret_cast<const uint16_t*>(up_w.data_ptr());
  const auto* normed_ptr = reinterpret_cast<const uint16_t*>(normed.data_ptr());
  auto* mixed_ptr = reinterpret_cast<uint16_t*>(mixed.data_ptr());

  TORCH_CHECK((reinterpret_cast<uintptr_t>(act_ptr) & 63u) == 0u,
              "hc_up_gate_mix_esimd: activated pointer must be 64B aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(up_w_ptr) & 63u) == 0u,
              "hc_up_gate_mix_esimd: up_w pointer must be 64B aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(normed_ptr) & 31u) == 0u,
              "hc_up_gate_mix_esimd: normed pointer must be 32B aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(mixed_ptr) & 31u) == 0u,
              "hc_up_gate_mix_esimd: mixed pointer must be 32B aligned");

  auto& q = c10::xpu::getCurrentXPUStream(activated.device().index()).queue();
  const int m_i = static_cast<int>(M);
  const int h_i = static_cast<int>(H);
  const int lr_i = static_cast<int>(LR);
  const int hc_i = static_cast<int>(hc_count);

  if (m_i == 1) {
    launch_hc_up_gate_mix_m1(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, h_i, lr_i, hc_i);
    return mixed;
  }

  if (hc_i == 4) {
    // 32 WGs x 32 th = 1,024 th (64 cols/WG = 1 WG/Xe2 core), K_TH=2, K_STEP=32, 32/32 epilogue!
    if (m_i <= 4) {
      launch_hc_up_gate_mix_dpas_v3<1, 4, 1, 4, 4, 2>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else if (m_i <= 8) {
      launch_hc_up_gate_mix_dpas_v3<1, 8, 1, 4, 4, 2>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else if (m_i <= 16) {
      launch_hc_up_gate_mix_dpas_v3<2, 8, 1, 4, 4, 2>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else if (m_i <= 32) {
      launch_hc_up_gate_mix_dpas_v3<4, 8, 1, 4, 4, 2>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else {
      launch_hc_up_gate_mix_dpas_v3<8, 8, 1, 4, 4, 2>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    }
  } else {
    if (m_i <= 4) {
      launch_hc_up_gate_mix_dpas_v3<1, 4, 1, 16, 1, 1>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else if (m_i <= 8) {
      launch_hc_up_gate_mix_dpas_v3<1, 8, 1, 16, 1, 1>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else if (m_i <= 16) {
      launch_hc_up_gate_mix_dpas_v3<2, 8, 1, 16, 1, 1>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    } else {
      launch_hc_up_gate_mix_dpas_v3<4, 8, 1, 16, 1, 1>(q, act_ptr, up_w_ptr, normed_ptr, mixed_ptr, m_i, h_i, lr_i, hc_i);
    }
  }
  return mixed;
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> hc_mix_esimd(
    const torch::Tensor& normed,
    const torch::Tensor& down_inj_w,
    const torch::Tensor& up_w,
    int64_t lowrank,
    int64_t hc_count,
    bool has_inject) {
  auto [act, inj] = hc_down_silu_esimd(normed, down_inj_w, lowrank, hc_count, has_inject);
  auto mixed = hc_up_gate_mix_esimd(act, up_w, normed, hc_count);
  return std::make_tuple(mixed, inj);
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> hc_split_silu_esimd(
    const torch::Tensor& proj,
    int64_t lowrank,
    int64_t hc_count,
    bool has_inject) {
  TORCH_CHECK(proj.is_xpu(), "hc_split_silu_esimd: proj must be on XPU");
  TORCH_CHECK(proj.dtype() == torch::kBFloat16, "hc_split_silu_esimd: proj must be bfloat16");
  TORCH_CHECK(proj.dim() == 2 && proj.stride(1) == 1,
              "hc_split_silu_esimd: proj must be 2D with inner stride 1");
  TORCH_CHECK(lowrank > 0 && (lowrank % 16) == 0 && hc_count > 0,
              "hc_split_silu_esimd: lowrank must be positive multiple of 16 and hc_count > 0");

  const int64_t M = proj.size(0);
  const int64_t needed = lowrank + (has_inject ? hc_count : 0);
  TORCH_CHECK(proj.size(1) >= needed, "hc_split_silu_esimd: proj dim1 too small");
  TORCH_CHECK((proj.stride(0) % 16) == 0,
              "hc_split_silu_esimd: proj stride(0) must be a multiple of 16 (32B aligned rows)");

  auto opts = proj.options();
  torch::Tensor act = torch::empty({M, lowrank}, opts);
  c10::optional<torch::Tensor> inj = c10::nullopt;
  if (has_inject) {
    inj = torch::empty({M, hc_count}, opts);
  }
  if (M == 0) {
    return std::make_tuple(act, inj);
  }

  const auto* proj_ptr = reinterpret_cast<const uint16_t*>(proj.data_ptr());
  auto* act_ptr = reinterpret_cast<uint16_t*>(act.data_ptr());
  uint16_t* inj_ptr = has_inject ? reinterpret_cast<uint16_t*>(inj->data_ptr()) : nullptr;

  TORCH_CHECK((reinterpret_cast<uintptr_t>(proj_ptr) & 31u) == 0u,
              "hc_split_silu_esimd: proj pointer must be 32B aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(act_ptr) & 31u) == 0u,
              "hc_split_silu_esimd: act pointer must be 32B aligned");

  auto& q = c10::xpu::getCurrentXPUStream(proj.device().index()).queue();
  launch_hc_split_silu(
      q,
      proj_ptr,
      act_ptr,
      inj_ptr,
      static_cast<int>(M),
      proj.stride(0),
      static_cast<int>(lowrank),
      static_cast<int>(hc_count));
  return std::make_tuple(act, inj);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hc_down_silu_esimd", &hc_down_silu_esimd,
        "Fused ESIMD HC down+inject GEMM + split + silu(x / hc_count) (M <= 64)");
  m.def("hc_up_gate_mix_esimd", &hc_up_gate_mix_esimd,
        "Fused ESIMD HC up GEMM + SIMD16 gate_mix (M <= 64, zero gate DRAM traffic)");
  m.def("hc_mix_esimd", &hc_mix_esimd,
        "End-to-end all-ESIMD HC mix (hc_down_silu_esimd + hc_up_gate_mix_esimd, M <= 64)");
  m.def("hc_split_silu_esimd", &hc_split_silu_esimd,
        "Fused ESIMD strided proj split + silu(x / hc_count) (any M >= 1, prefill fallback)");
}
