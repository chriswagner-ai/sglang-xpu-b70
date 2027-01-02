// SPDX-License-Identifier: Apache-2.0
// Intel Arc Pro B70 (BMG-G31 / Xe2) ESIMD + XMX DPAS + LSC-2D Request-Grouped QSA MQA Decode (S4A)
//
// Replaces SGLang main-v8's QSAMqaDecodeKernel (`QSAMqaXe20.cpp`):
//   - Eliminates 8x redundant compressed-K reads on DFlash2 verify (`RPR=8`) & 4x on NEXTN (`RPR=4`)
//     by packing Q^T [128, 4*RPR] into 4-8 KiB SLM once per WG and sharing K across all RPR rows!
//   - Replaces 128 64-bit `sdiv`/`smod` + 128 scalar 2B loads/thread with 4 hardware `lsc_load_2d`
//     loads per [8, 128] compressed K block + exact 31-bit magic reciprocal page indexing (0 divisions!).
//   - Uses full `xmx::dpas<8, 8>` (128-GRF, 0 spill) + 64B coalesced FP32 logit stores.
//   - Respects `min_scored_len` (512 for `fast_topk_v2`): skips rows <= 512 and skips writing `-inf`
//     past `context_lens[row]`, eliminating ~10 MiB/step of wasted `-inf` DRAM writes at short context!

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kLocalThreads = 8;

template <int RPR, bool SKIP_TAIL_INF>
class B70SglQsaMqaKernel;

template <int RPR, bool SKIP_TAIL_INF>
void launch_sgl_qsa_mqa(
    sycl::queue& queue,
    const bf16* q_ptr,
    const bf16* k_cache_ptr,
    const int32_t* page_table_ptr,
    const int32_t* context_lens_ptr,
    float* logits_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_page,
    int64_t stride_k_tok,
    int64_t stride_pt_row,
    int64_t stride_logits_row,
    int32_t num_reqs,
    int32_t num_pages,
    int32_t page_table_width,
    int32_t max_model_len,
    int32_t min_scored_len,
    uint32_t half_pages_per_page,  // comp_page_size / 8 (>= 1)
    uint32_t hp_magic,
    uint32_t hp_shift,
    int32_t wgs_per_req,
    float inv_scale) {
  constexpr int kQSlots = (RPR == 8) ? 2 : 1;  // each slot = 16 query cols (4 rows x 4 heads) = 4 KiB SLM
  constexpr uint32_t kSlmBytes = static_cast<uint32_t>(kQSlots) * 4096u;
  constexpr uint32_t kSurfWidthM1 = kIdxDim * sizeof(bf16) - 1u;  // 255
  const uint32_t k_pitch_m1 = static_cast<uint32_t>(stride_k_tok * sizeof(bf16) - 1);

  const size_t total_wgs = static_cast<size_t>(num_reqs) * static_cast<size_t>(wgs_per_req);

  queue.submit([&](sycl::handler& h) {
    h.parallel_for<B70SglQsaMqaKernel<RPR, SKIP_TAIL_INF>>(
        sycl::nd_range<1>(sycl::range<1>(total_wgs * kLocalThreads), sycl::range<1>(kLocalThreads)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmBytes>();

          const int32_t wg_id = static_cast<int32_t>(it.get_group(0));
          const int32_t lid = static_cast<int32_t>(it.get_local_id(0));

          const int32_t req = wg_id / wgs_per_req;
          const int32_t wg_split = wg_id - req * wgs_per_req;
          const int32_t row_base = req * RPR;

          // Load context_lens for all RPR rows of this request
          int32_t lens[RPR];
          int32_t max_len = 0;
          int32_t best_row = row_base;
#pragma unroll
          for (int r = 0; r < RPR; ++r) {
            int32_t l = context_lens_ptr[row_base + r];
            if (l < 0) l = 0;
            if (l > max_model_len) l = max_model_len;
            lens[r] = l;
            if (l > max_len) {
              max_len = l;
              best_row = row_base + r;
            }
          }

          // Instant early-out when fast_topk_v2 skips logits for all rows <= min_scored_len!
          if constexpr (SKIP_TAIL_INF) {
            if (max_len <= min_scored_len) return;
          }

          // -------- Phase 0: Cooperatively pack Q^T [128, 4*RPR] VNNI2 into 4-8 KiB SLM --------
          if constexpr (RPR == 1) {
            // Zero 4 KiB SLM first (8 threads x 2 x 256B = 4 KiB)
            esimd::simd<uint32_t, 64> zeros(0u);
            esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(lid) * 512u, zeros);
            esimd::slm_block_store<uint32_t, 64>(static_cast<uint32_t>(lid) * 512u + 256u, zeros);
            esimd::barrier();
          }

          // Each vector `v` in 0..(4*RPR - 1): row_local = v >> 2, head = v & 3
          // Slot qs = row_local >> 2 (0 or 1), col_in_qs = (row_local & 3) * 4 + head (0..15)
          // SLM byte layout: qs * 4096 + chunk * 512 + s * 64 + col_in_qs * 4 (chunk 0..7, s 0..7)
          constexpr int kNumQVecs = RPR * kIdxHeads;
          for (int v = lid; v < kNumQVecs; v += kLocalThreads) {
            const int r_loc = v >> 2;
            const int h_i = v & 3;
            const int qs = r_loc >> 2;
            const int col_in_qs = ((r_loc & 3) << 2) + h_i;
            const uint32_t* qh_u32 = reinterpret_cast<const uint32_t*>(
                q_ptr + static_cast<int64_t>(row_base + r_loc) * stride_q_row +
                static_cast<int64_t>(h_i) * stride_q_head);
            esimd::simd<uint32_t, 64> qv = esimd::block_load<uint32_t, 64>(qh_u32);
            esimd::simd<uint32_t, 8> s_offs(0u, 64u);
            s_offs += static_cast<uint32_t>(qs * 4096u + col_in_qs * 4u);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              esimd::slm_scatter<uint32_t, 8>(s_offs + static_cast<uint32_t>(c * 512u), qv.select<8, 1>(c * 8));
            }
          }
          esimd::barrier();

          // -------- Phase 1: Stream 16-key tiles (2 x [8, 128] lsc_load_2d) & DPAS --------
          const int32_t total_threads = wgs_per_req * kLocalThreads;
          const int32_t my_tid = wg_split * kLocalThreads + lid;
          const int32_t scored_len = max_len;
          const int32_t active_tiles = (scored_len + 15) >> 4;
          const int32_t total_tiles = SKIP_TAIL_INF ? active_tiles : ((max_model_len + 15) >> 4);
          const int32_t* pt_row = page_table_ptr + static_cast<int64_t>(best_row) * stride_pt_row;
          const float neg_inf = -std::numeric_limits<float>::infinity();

          for (int32_t tile = my_tid; tile < total_tiles; tile += total_threads) {
            const int32_t col0 = tile << 4;

            if constexpr (!SKIP_TAIL_INF) {
              if (col0 >= scored_len) {
                esimd::simd<float, 16> inf_v(neg_inf);
#pragma unroll
                for (int r = 0; r < RPR; ++r) {
                  float* dst = logits_ptr + static_cast<int64_t>(row_base + r) * stride_logits_row + col0;
                  if (col0 + 16 <= max_model_len) {
                    esimd::block_store<float, 16>(dst, inf_v);
                  } else {
                    for (int j = 0; j < 16; ++j) {
                      if (col0 + j < max_model_len) dst[j] = neg_inf;
                    }
                  }
                }
                continue;
              }
            }

            // Resolve physical pages for half-tile 0 (col0..col0+7) and half-tile 1 (col0+8..col0+15)
            // using exact 31-bit magic reciprocal division by half_pages_per_page (0 hardware divs!)
            const uint32_t hp0 = static_cast<uint32_t>(tile << 1);
            const uint32_t hp1 = hp0 + 1u;

            const uint32_t lp0 = static_cast<uint32_t>((static_cast<uint64_t>(hp0) * hp_magic) >> hp_shift);
            const int32_t off0 = static_cast<int32_t>(hp0 - lp0 * half_pages_per_page) << 3;
            const int32_t phys0 = (lp0 < static_cast<uint32_t>(page_table_width)) ? pt_row[lp0] : -1;
            const bool valid0 = (col0 < scored_len) && (phys0 >= 0) && (phys0 < num_pages);

            const uint32_t lp1 = static_cast<uint32_t>((static_cast<uint64_t>(hp1) * hp_magic) >> hp_shift);
            const int32_t off1 = static_cast<int32_t>(hp1 - lp1 * half_pages_per_page) << 3;
            const int32_t phys1 = (lp1 < static_cast<uint32_t>(page_table_width)) ? pt_row[lp1] : -1;
            const bool valid1 = (col0 + 8 < scored_len) && (phys1 >= 0) && (phys1 < num_pages);

            const bf16* k_ptr0 = valid0 ? (k_cache_ptr + static_cast<int64_t>(phys0) * stride_k_page +
                                           static_cast<int64_t>(off0) * stride_k_tok)
                                        : k_cache_ptr;
            const bf16* k_ptr1 = valid1 ? (k_cache_ptr + static_cast<int64_t>(phys1) * stride_k_page +
                                           static_cast<int64_t>(off1) * stride_k_tok)
                                        : k_cache_ptr;
            const int32_t y0 = valid0 ? 0 : 8;
            const int32_t y1 = valid1 ? 0 : 8;

            xesimd::config_2d_mem_access<bf16, 16, 8, 2> cfg_k0(k_ptr0, kSurfWidthM1, 7u, k_pitch_m1, 0, y0);
            xesimd::config_2d_mem_access<bf16, 16, 8, 2> cfg_k1(k_ptr1, kSurfWidthM1, 7u, k_pitch_m1, 0, y1);

            esimd::simd<float, 128> s_lo0(0.0f), s_hi0(0.0f);
            esimd::simd<float, 128> s_lo1(0.0f), s_hi1(0.0f);

#pragma unroll
            for (int step = 0; step < 4; ++step) {
              const int d = step * 32;
              if (step > 0) {
                cfg_k0.set_x(d);
                cfg_k1.set_x(d);
              }
              // Issue both 2D K loads BEFORE DPAS for maximum MLP!
              esimd::simd<bf16, 256> k0 = xesimd::lsc_load_2d<bf16, 16, 8, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k0);
              esimd::simd<bf16, 256> k1 = xesimd::lsc_load_2d<bf16, 16, 8, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k1);

              // Slot 0 (rows 0..3 or row 0)
              esimd::simd<bf16, 256> q0_a = esimd::slm_block_load<bf16, 256>(static_cast<uint32_t>((step * 2) * 512u));
              esimd::simd<bf16, 256> q0_b = esimd::slm_block_load<bf16, 256>(static_cast<uint32_t>((step * 2 + 1) * 512u));
              s_lo0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_lo0, q0_a, k0.select<128, 1>(0).read());
              s_lo0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_lo0, q0_b, k0.select<128, 1>(128).read());
              s_hi0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_hi0, q0_a, k1.select<128, 1>(0).read());
              s_hi0 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_hi0, q0_b, k1.select<128, 1>(128).read());

              if constexpr (kQSlots == 2) {
                // Slot 1 (rows 4..7) — reuses k0, k1 straight from GRF (ZERO extra DRAM reads!)
                esimd::simd<bf16, 256> q1_a = esimd::slm_block_load<bf16, 256>(4096u + static_cast<uint32_t>((step * 2) * 512u));
                esimd::simd<bf16, 256> q1_b = esimd::slm_block_load<bf16, 256>(4096u + static_cast<uint32_t>((step * 2 + 1) * 512u));
                s_lo1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_lo1, q1_a, k0.select<128, 1>(0).read());
                s_lo1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_lo1, q1_b, k0.select<128, 1>(128).read());
                s_hi1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_hi1, q1_a, k1.select<128, 1>(0).read());
                s_hi1 = xmx::dpas<8, 8, float, float, bf16, bf16>(s_hi1, q1_b, k1.select<128, 1>(128).read());
              }
            }

            // ReLU + 4-head sum + inv_scale + coalesced 64B store per row!
            s_lo0 = esimd::max<float>(s_lo0, 0.0f);
            s_hi0 = esimd::max<float>(s_hi0, 0.0f);
            if constexpr (kQSlots == 2) {
              s_lo1 = esimd::max<float>(s_lo1, 0.0f);
              s_hi1 = esimd::max<float>(s_hi1, 0.0f);
            }

            auto emit_row = [&](int r_loc, esimd::simd<float, 128>& slo, esimd::simd<float, 128>& shi, int c4) SYCL_ESIMD_FUNCTION {
              const int32_t len_r = lens[r_loc];
              if constexpr (SKIP_TAIL_INF) {
                if (len_r <= min_scored_len || col0 >= len_r) return;
              }
              esimd::simd<float, 16> out_v;
              if (valid0) {
                esimd::simd<float, 8> sum0 =
                    slo.select<8, 16>(c4 + 0) + slo.select<8, 16>(c4 + 1) +
                    slo.select<8, 16>(c4 + 2) + slo.select<8, 16>(c4 + 3);
                out_v.select<8, 1>(0) = sum0 * inv_scale;
              } else {
                out_v.select<8, 1>(0) = neg_inf;
              }
              if (valid1) {
                esimd::simd<float, 8> sum1 =
                    shi.select<8, 16>(c4 + 0) + shi.select<8, 16>(c4 + 1) +
                    shi.select<8, 16>(c4 + 2) + shi.select<8, 16>(c4 + 3);
                out_v.select<8, 1>(8) = sum1 * inv_scale;
              } else {
                out_v.select<8, 1>(8) = neg_inf;
              }

              float* dst = logits_ptr + static_cast<int64_t>(row_base + r_loc) * stride_logits_row + col0;
              if (col0 + 16 <= len_r) {
                esimd::block_store<float, 16>(dst, out_v);
              } else {
                for (int j = 0; j < 16; ++j) {
                  const int32_t col = col0 + j;
                  if (col < len_r) {
                    dst[j] = out_v[j];
                  } else if constexpr (!SKIP_TAIL_INF) {
                    if (col < max_model_len) dst[j] = neg_inf;
                  }
                }
              }
            };

            if constexpr (RPR == 1) {
              emit_row(0, s_lo0, s_hi0, 0);
            } else if constexpr (RPR == 4) {
#pragma unroll
              for (int r = 0; r < 4; ++r) emit_row(r, s_lo0, s_hi0, r * 4);
            } else {
#pragma unroll
              for (int r = 0; r < 4; ++r) emit_row(r, s_lo0, s_hi0, r * 4);
#pragma unroll
              for (int r = 0; r < 4; ++r) emit_row(4 + r, s_lo1, s_hi1, r * 4);
            }
          }
        });
  });
}

torch::Tensor qsa_mqa_decode_esimd(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor page_table,
    torch::Tensor context_lens,
    int64_t max_model_len,
    double score_scale,
    int64_t min_scored_len,
    int64_t rows_per_request) {
  TORCH_CHECK(q.is_xpu() && k_cache.is_xpu() && page_table.is_xpu() && context_lens.is_xpu(),
              "SGLang QSA MQA ESIMD requires XPU tensors");
  TORCH_CHECK(q.dim() == 3 && q.size(1) == kIdxHeads && q.size(2) == kIdxDim && q.dtype() == torch::kBFloat16);
  TORCH_CHECK(q.stride(2) == 1 && (reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0 &&
              (q.stride(0) & 1) == 0 && (q.stride(1) & 1) == 0);
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == 1 && k_cache.size(3) == kIdxDim &&
              k_cache.dtype() == torch::kBFloat16);
  TORCH_CHECK(k_cache.stride(3) == 1 && k_cache.stride(1) >= kIdxDim && (k_cache.stride(1) * 2) <= (1LL << 24) &&
              k_cache.stride(0) >= 0);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 63u) == 0 &&
              ((k_cache.stride(0) * 2) & 63) == 0 && ((k_cache.stride(1) * 2) & 63) == 0,
              "k_cache pointers/strides must be 64B aligned for Xe2 lsc_load_2d");
  TORCH_CHECK(page_table.dim() == 2 && page_table.dtype() == torch::kInt32 && page_table.stride(1) == 1 &&
              page_table.size(0) == q.size(0));
  TORCH_CHECK(context_lens.dim() == 1 && context_lens.dtype() == torch::kInt32 && context_lens.stride(0) == 1 &&
              context_lens.size(0) == q.size(0));
  TORCH_CHECK(max_model_len >= 0 && max_model_len <= std::numeric_limits<int32_t>::max());
  TORCH_CHECK(std::isfinite(score_scale) && score_scale != 0.0);

  const int32_t num_rows = static_cast<int32_t>(q.size(0));
  auto logits = torch::empty({num_rows, max_model_len}, q.options().dtype(torch::kFloat32));
  if (num_rows == 0 || max_model_len == 0) return logits;

  const int64_t comp_page_size = k_cache.size(1);
  TORCH_CHECK(comp_page_size >= 8 && comp_page_size <= (1LL << 24) && (comp_page_size & 7) == 0,
              "comp_page_size must be multiple of 8 in [8, 2^24]");
  TORCH_CHECK(k_cache.size(0) > 0 && k_cache.size(0) <= std::numeric_limits<int32_t>::max());
  TORCH_CHECK(rows_per_request == 1 || rows_per_request == 4 || rows_per_request == 8);
  TORCH_CHECK(num_rows % rows_per_request == 0);

  const uint32_t half_pages_per_page = static_cast<uint32_t>(comp_page_size >> 3);  // >= 1
  uint32_t hp_k = 0;
  while ((1ULL << hp_k) < static_cast<uint64_t>(half_pages_per_page)) ++hp_k;
  const uint32_t hp_shift = 31u + hp_k;
  const uint32_t hp_magic = static_cast<uint32_t>(
      ((1ULL << hp_shift) + static_cast<uint64_t>(half_pages_per_page) - 1ULL) / half_pages_per_page);

  const int32_t num_reqs = num_rows / static_cast<int32_t>(rows_per_request);
  const int32_t max_tiles = static_cast<int32_t>((max_model_len + 15) >> 4);
  // Target 64 WGs total (2 WGs/Xe2 core across 32 cores = 512 threads) for full GDDR6 saturation
  int32_t wgs_per_req = std::max(1, (64 + num_reqs - 1) / num_reqs);
  const int32_t max_useful_wgs = std::max(1, (max_tiles + kLocalThreads - 1) / kLocalThreads);
  if (wgs_per_req > max_useful_wgs) wgs_per_req = max_useful_wgs;

  const float inv_scale = static_cast<float>(1.0 / score_scale);
  const bool skip_tail = (min_scored_len > 0);
  auto& queue = c10::xpu::getCurrentXPUStream(q.device().index()).queue();

  auto launch = [&]<int RPR, bool SKIP>() {
    launch_sgl_qsa_mqa<RPR, SKIP>(
        queue,
        reinterpret_cast<const bf16*>(q.data_ptr()),
        reinterpret_cast<const bf16*>(k_cache.data_ptr()),
        page_table.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        num_reqs,
        static_cast<int32_t>(k_cache.size(0)),
        static_cast<int32_t>(page_table.size(1)),
        static_cast<int32_t>(max_model_len),
        static_cast<int32_t>(min_scored_len),
        half_pages_per_page,
        hp_magic,
        hp_shift,
        wgs_per_req,
        inv_scale);
  };

  if (rows_per_request == 8) {
    if (skip_tail) launch.template operator()<8, true>();
    else launch.template operator()<8, false>();
  } else if (rows_per_request == 4) {
    if (skip_tail) launch.template operator()<4, true>();
    else launch.template operator()<4, false>();
  } else {
    if (skip_tail) launch.template operator()<1, true>();
    else launch.template operator()<1, false>();
  }

  return logits;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "qsa_mqa_decode_esimd",
      &qsa_mqa_decode_esimd,
      "SGLang Xe2 ESIMD Request-Grouped (RPR=1/4/8) LSC-2D + XMX DPAS QSA MQA Decode",
      py::arg("q"),
      py::arg("k_cache"),
      py::arg("page_table"),
      py::arg("context_lens"),
      py::arg("max_model_len"),
      py::arg("score_scale") = 11.313708498984761,
      py::arg("min_scored_len") = 0,
      py::arg("rows_per_request") = 1);
}
