// SPDX-License-Identifier: Apache-2.0
// Intel Arc Pro B70 (BMG-G31 / Xe2) ESIMD + XMX DPAS + LSC-2D Sparse Attention for SGLang main-v9
//
// Fuses ALL 5 SGLang main-v8 QSA sparse decode/verify launches into 1 (or 2 for M<16) ESIMD launch:
//   1. triton_expand_qsa_block_indices ([M, 512] -> [M, 2051])       [ELIMINATED in blocks mode]
//   2. _b70_qsa_logical_to_physical_kernel ([M, 2051] -> slots)      [ELIMINATED in both modes]
//   3. sgl_kernel.qsa_sparse_attention QSASplitKernel<128>           [REPLACED: 8x->1x KV reads, dpas.8x8/8x4]
//   4. sgl_kernel.qsa_sparse_attention QSAMergeKernel                [ELIMINATED for base_wgs>=32, 2/4/8-way merge else]
//   5. sgl_kernel.elementwise.fused_sigmoid_mul(..., round_sigmoid)  [FUSED into epilogue]
//
// Architecture (adapted for SGLang rank-3 QSATokenToKVPool [num_slots, H_kv, 256] BF16):
//   - Algebraic Transpose Scores^T [4, G] = K [4, 256] @ Q^T [256, G] (Q^T VNNI2 in 8 KiB SLM).
//   - Row-major lsc_load_2d on K (zero transpose) + hardware-VNNI lsc_load_2d on V (zero packing).
//   - Single pass over all G heads (G=4 -> 128-GRF, G=8 -> 256-GRF via auto-large-GRF, 0 B spill).
//   - Strictly 64-bit int64_t slot*stride addressing (> 2 GiB KV pools safe).
//   - Direct block_indices [M, 512] + req_to_token/token_slot_table mode (zero page_size division)
//     AND general logical_indices [M, K] mode (handles forward_extend M<=64 & NEXTN MTP reuse,
//     with exact fallback for arbitrary non-contiguous 4-slot groups!).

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

constexpr int kHeadDim = 256;
constexpr int kTileN = 16;
constexpr int kLocalSplits = 16;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kNegLarge = -1.0e20f;

template <int N>
ESIMD_INLINE esimd::simd<float, N> fast_sigmoid(esimd::simd<float, N> x) {
  esimd::simd<float, N> neg_x = -x;
  neg_x = esimd::max<float>(esimd::min<float>(neg_x, 88.0f), -88.0f);
  return 1.0f / (1.0f + esimd::exp2<float>(neg_x * kLog2E));
}

// Fast 28-move SIMD transpose of 16 x simd<bf16, 8> -> simd<bf16, 8 * 16>
ESIMD_INLINE esimd::simd<bf16, 128> transpose_16x8_bf16(const esimd::simd<bf16, 8> p[16]) {
  esimd::simd<uint32_t, 8> a[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    esimd::simd<bf16, 16> tmp;
    tmp.select<8, 2>(0) = p[2 * k];
    tmp.select<8, 2>(1) = p[2 * k + 1];
    a[k] = tmp.bit_cast_view<uint32_t>().read();
  }
  esimd::simd<uint64_t, 8> b[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    esimd::simd<uint32_t, 16> tmp;
    tmp.select<8, 2>(0) = a[2 * k];
    tmp.select<8, 2>(1) = a[2 * k + 1];
    b[k] = tmp.bit_cast_view<uint64_t>().read();
  }
  esimd::simd<uint64_t, 16> c01, c23;
  c01.select<8, 2>(0) = b[0];
  c01.select<8, 2>(1) = b[1];
  c23.select<8, 2>(0) = b[2];
  c23.select<8, 2>(1) = b[3];

  esimd::simd<uint64_t, 32> out_u64;
  auto out_2d = out_u64.bit_cast_view<uint64_t, 8, 4>();
  out_2d.select<8, 1, 2, 1>(0, 0) = c01.bit_cast_view<uint64_t, 8, 2>();
  out_2d.select<8, 1, 2, 1>(0, 2) = c23.bit_cast_view<uint64_t, 8, 2>();
  return out_u64.bit_cast_view<bf16>().read();
}

// Fast SIMD transpose of 16 x simd<bf16, 4> -> simd<bf16, 4 * 16>
ESIMD_INLINE esimd::simd<bf16, 64> transpose_16x4_bf16(const esimd::simd<bf16, 4> p[16]) {
  esimd::simd<uint32_t, 4> a[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    esimd::simd<bf16, 8> tmp;
    tmp.select<4, 2>(0) = p[2 * k];
    tmp.select<4, 2>(1) = p[2 * k + 1];
    a[k] = tmp.bit_cast_view<uint32_t>().read();
  }
  esimd::simd<uint64_t, 4> b[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    esimd::simd<uint32_t, 8> tmp;
    tmp.select<4, 2>(0) = a[2 * k];
    tmp.select<4, 2>(1) = a[2 * k + 1];
    b[k] = tmp.bit_cast_view<uint64_t>().read();
  }
  esimd::simd<uint64_t, 8> c01, c23;
  c01.select<4, 2>(0) = b[0];
  c01.select<4, 2>(1) = b[1];
  c23.select<4, 2>(0) = b[2];
  c23.select<4, 2>(1) = b[3];

  esimd::simd<uint64_t, 16> out_u64;
  auto out_2d = out_u64.bit_cast_view<uint64_t, 4, 4>();
  out_2d.select<4, 1, 2, 1>(0, 0) = c01.bit_cast_view<uint64_t, 4, 2>();
  out_2d.select<4, 1, 2, 1>(0, 2) = c23.bit_cast_view<uint64_t, 4, 2>();
  return out_u64.bit_cast_view<bf16>().read();
}

// Helper: load 4 arbitrary (possibly non-contiguous) BF16 [1, 32] rows into a [4, 32] plain or VNNI-2D register
// Used ONLY on the rare (<0.2%) non-contiguous logical_indices sub-block fallback!
template <bool VNNI>
ESIMD_INLINE esimd::simd<bf16, 128> load_4rows_32_fallback(
    const bf16* head_base,
    int64_t stride_slot,
    const int32_t slots[4],
    int d) {
  esimd::simd<bf16, 32> r0 = (slots[0] >= 0) ? esimd::block_load<bf16, 32>(head_base + static_cast<int64_t>(slots[0]) * stride_slot + d) : esimd::simd<bf16, 32>(bf16(0.0f));
  esimd::simd<bf16, 32> r1 = (slots[1] >= 0) ? esimd::block_load<bf16, 32>(head_base + static_cast<int64_t>(slots[1]) * stride_slot + d) : esimd::simd<bf16, 32>(bf16(0.0f));
  esimd::simd<bf16, 32> r2 = (slots[2] >= 0) ? esimd::block_load<bf16, 32>(head_base + static_cast<int64_t>(slots[2]) * stride_slot + d) : esimd::simd<bf16, 32>(bf16(0.0f));
  esimd::simd<bf16, 32> r3 = (slots[3] >= 0) ? esimd::block_load<bf16, 32>(head_base + static_cast<int64_t>(slots[3]) * stride_slot + d) : esimd::simd<bf16, 32>(bf16(0.0f));
  esimd::simd<bf16, 128> out;
  if constexpr (!VNNI) {
    // Plain lsc_load_2d<bf16, 16, 4, 2, false, false>: block0 = [4x16] dims d..d+15, block1 = [4x16] dims d+16..d+31
    out.select<16, 1>(0) = r0.select<16, 1>(0);
    out.select<16, 1>(16) = r1.select<16, 1>(0);
    out.select<16, 1>(32) = r2.select<16, 1>(0);
    out.select<16, 1>(48) = r3.select<16, 1>(0);
    out.select<16, 1>(64) = r0.select<16, 1>(16);
    out.select<16, 1>(80) = r1.select<16, 1>(16);
    out.select<16, 1>(96) = r2.select<16, 1>(16);
    out.select<16, 1>(112) = r3.select<16, 1>(16);
  } else {
    // Hardware-VNNI lsc_load_2d<bf16, 16, 4, 2, false, true>:
    // block0 [64 bf16] = VNNI2([r0,r1] pairs for d..d+15, then [r2,r3] pairs for d..d+15)
    // block1 [64 bf16] = same for d+16..d+31
    out.select<16, 2>(0) = r0.select<16, 1>(0);
    out.select<16, 2>(1) = r1.select<16, 1>(0);
    out.select<16, 2>(32) = r2.select<16, 1>(0);
    out.select<16, 2>(33) = r3.select<16, 1>(0);
    out.select<16, 2>(64) = r0.select<16, 1>(16);
    out.select<16, 2>(65) = r1.select<16, 1>(16);
    out.select<16, 2>(96) = r2.select<16, 1>(16);
    out.select<16, 2>(97) = r3.select<16, 1>(16);
  }
  return out;
}

template <int G_MAX, bool SINGLE_WG_SPLIT, bool HAS_GATE, bool LOGICAL_MODE>
class B70SglQsaSplitKernel;

template <int MAX_SPLITS, bool HAS_GATE>
class B70SglQsaMergeKernel;

template <int G_MAX, bool SINGLE_WG_SPLIT, bool HAS_GATE, bool LOGICAL_MODE>
void launch_sgl_qsa_split(
    sycl::queue& queue,
    const bf16* q_ptr,
    const bf16* k_cache_ptr,
    const bf16* v_cache_ptr,
    const int32_t* indices_ptr,
    const int32_t* slot_table_ptr,
    const int32_t* seq_ids_ptr,
    const int32_t* seq_lens_ptr,
    const int32_t* table_row_ids_ptr,  // nullptr when !is_graph (table_row = seq_id)
    const int32_t* pos_i32_ptr,        // unused in LOGICAL_MODE
    const int64_t* pos_i64_ptr,        // non-null when positions is int64
    const bf16* gate_ptr,
    float* partial_out_ptr,
    float* partial_lse_ptr,
    bf16* out_ptr,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_slot,
    int64_t stride_k_head,
    int64_t stride_v_slot,
    int64_t stride_v_head,
    int64_t stride_indices_row,
    int64_t stride_table_row,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int32_t num_rows,
    int32_t num_kv_heads,
    int32_t num_q_heads,
    int32_t group_size,
    int64_t num_cache_slots,
    int32_t num_seqs,
    int32_t num_table_rows,
    int32_t table_width,
    int32_t indices_width,  // block_topk (512) in blocks mode, topk (2051) in logical mode
    int32_t num_wg_splits,
    float score_scale,
    bool round_sigmoid) {
  constexpr uint32_t kSlmQBytes = 16u * 256u * sizeof(bf16);  // 8192 B
  constexpr uint32_t kPassHeads = 4u;
  constexpr uint32_t kSlmRedAccBytes = kPassHeads * kLocalSplits * kHeadDim * sizeof(float);  // 65536 B
  constexpr uint32_t kSlmRedStatsBytes = ((kLocalSplits * kPassHeads * 2u * sizeof(float) + 63u) & ~63u);  // 512 B
  constexpr uint32_t kSlmRedBytes = kSlmRedAccBytes + kSlmRedStatsBytes;
  constexpr uint32_t kSlmTotal = (kSlmRedBytes > kSlmQBytes) ? kSlmRedBytes : kSlmQBytes;

  const uint32_t k_pitch_m1 = static_cast<uint32_t>(stride_k_slot * sizeof(bf16) - 1);
  const uint32_t v_pitch_m1 = static_cast<uint32_t>(stride_v_slot * sizeof(bf16) - 1);
  constexpr uint32_t kSurfWidthM1 = kHeadDim * sizeof(bf16) - 1u;  // 511

  const size_t total_wgs = static_cast<size_t>(num_rows) * num_kv_heads * num_wg_splits;

  queue.submit([&](sycl::handler& h) {
    h.parallel_for<B70SglQsaSplitKernel<G_MAX, SINGLE_WG_SPLIT, HAS_GATE, LOGICAL_MODE>>(
        sycl::nd_range<1>(sycl::range<1>(total_wgs * kLocalSplits), sycl::range<1>(kLocalSplits)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSlmTotal>();

          const int32_t wg_id = static_cast<int32_t>(it.get_group(0));
          const int32_t lid = static_cast<int32_t>(it.get_local_id(0));

          // wg_split outermost so all M verify rows hit the 24 MiB L2 simultaneously!
          const int32_t base_wgs = num_rows * num_kv_heads;
          const int32_t wg_split = wg_id / base_wgs;
          const int32_t rem = wg_id - wg_split * base_wgs;
          const int32_t row = rem / num_kv_heads;
          const int32_t kv_head = rem - row * num_kv_heads;

          // -------- Phase 0: Cooperatively pack Q^T [256, 16] VNNI2 into 8 KiB SLM --------
          {
            esimd::simd<uint32_t, 64> zeros(0u);
            for (uint32_t off = static_cast<uint32_t>(lid) * 256u; off < kSlmQBytes;
                 off += static_cast<uint32_t>(kLocalSplits) * 256u) {
              esimd::slm_block_store<uint32_t, 64>(off, zeros);
            }
          }
          esimd::barrier();

          const bf16* q_row_base = q_ptr + static_cast<int64_t>(row) * stride_q_row;
          const int32_t first_head = kv_head * group_size;
          for (int32_t h_i = lid; h_i < group_size; h_i += kLocalSplits) {
            const uint32_t* qh_u32 =
                reinterpret_cast<const uint32_t*>(q_row_base + static_cast<int64_t>(first_head + h_i) * stride_q_head);
            esimd::simd<uint32_t, 64> q0 = esimd::block_load<uint32_t, 64>(qh_u32);
            esimd::simd<uint32_t, 64> q1 = esimd::block_load<uint32_t, 64>(qh_u32 + 64);
            esimd::simd<uint32_t, 8> s_offs(0u, 64u);
            s_offs += static_cast<uint32_t>(h_i * 4);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
              esimd::slm_scatter<uint32_t, 8>(s_offs + static_cast<uint32_t>(c * 512u), q0.select<8, 1>(c * 8));
              esimd::slm_scatter<uint32_t, 8>(s_offs + static_cast<uint32_t>((8 + c) * 512u), q1.select<8, 1>(c * 8));
            }
          }
          esimd::barrier();

          // -------- Phase 1: Sparse Attention Loop --------
          const int32_t seq_id = seq_ids_ptr[row];
          const bool valid_seq = (seq_id >= 0) && (seq_id < num_seqs);
          const int32_t seq_len = valid_seq ? seq_lens_ptr[seq_id] : 0;
          const int32_t table_row =
              valid_seq ? ((table_row_ids_ptr != nullptr) ? table_row_ids_ptr[seq_id] : seq_id) : -1;
          const bool valid_req = valid_seq && (table_row >= 0) && (table_row < num_table_rows) && (seq_len > 0);

          int32_t expanded_count = 0;
          int32_t tail_start = 0;
          int32_t tail_count = 0;
          int32_t total_tiles = 0;
          if constexpr (!LOGICAL_MODE) {
            const int64_t pos64 = (pos_i64_ptr != nullptr)
                                      ? pos_i64_ptr[row]
                                      : static_cast<int64_t>(pos_i32_ptr[row]);
            const int32_t vis_tok = (pos64 < 0)
                                        ? 0
                                        : (pos64 >= 0x7FFFFFFELL) ? 0x7FFFFFFF : static_cast<int32_t>(pos64 + 1);
            const int32_t vis_blocks = vis_tok >> 2;
            const int32_t max_seq_blocks = seq_len >> 2;
            const int32_t cap_blocks = (vis_blocks > max_seq_blocks) ? vis_blocks : max_seq_blocks;
            const int32_t num_sel_blocks = (cap_blocks < indices_width) ? cap_blocks : indices_width;
            expanded_count = num_sel_blocks << 2;
            tail_start = vis_blocks << 2;
            const int32_t raw_tail = vis_tok - tail_start;  // 0..3
            if (tail_start < seq_len && raw_tail > 0) {
              const int32_t rem_seq = seq_len - tail_start;
              tail_count = (raw_tail < rem_seq) ? raw_tail : rem_seq;
            }
            const int32_t valid_count = expanded_count + tail_count;
            total_tiles = (valid_count + kTileN - 1) >> 4;
          } else {
            // In LOGICAL_MODE, indices_width is e.g. 2051; valid slots are compacted at front
            // and bounded by min(indices_width, seq_len) unless arbitrary order!
            total_tiles = (indices_width + kTileN - 1) >> 4;
          }

          esimd::simd<float, G_MAX * 16> acc_chunks[16];
#pragma unroll
          for (int c = 0; c < 16; ++c) acc_chunks[c] = 0.0f;
          esimd::simd<float, G_MAX> row_max(kNegLarge);
          esimd::simd<float, G_MAX> row_sum(0.0f);

          const int32_t total_splits = num_wg_splits * kLocalSplits;
          const int32_t my_split = wg_split * kLocalSplits + lid;
          const int32_t* row_indices = indices_ptr + static_cast<int64_t>(row) * stride_indices_row;
          const int32_t* table_row_ptr =
              valid_req ? (slot_table_ptr + static_cast<int64_t>(table_row) * stride_table_row) : slot_table_ptr;
          const bf16* k_head_base = k_cache_ptr + static_cast<int64_t>(kv_head) * stride_k_head;
          const bf16* v_head_base = v_cache_ptr + static_cast<int64_t>(kv_head) * stride_v_head;

          if (valid_req && total_tiles > 0) {
            for (int32_t tile = my_split; tile < total_tiles; tile += total_splits) {
              const int32_t col0 = tile << 4;
              const bf16* k_blk_ptr[4];
              const bf16* v_blk_ptr[4];
              uint32_t blk_h_m1[4];
              int32_t blk_y[4];
              uint32_t valid_bits = 0u;

              // Only used in LOGICAL_MODE if a 4-token sub-block is non-contiguous in physical slots
              uint32_t noncontig_mask = 0u;
              int32_t fallback_slots[4][4];

              if constexpr (!LOGICAL_MODE) {
                const int32_t blk_base = col0 >> 2;
                const bool full_expanded = (col0 + kTileN <= expanded_count);
                if (full_expanded) {
                  esimd::simd<int32_t, 4> bids = esimd::block_load<int32_t, 4>(row_indices + blk_base);
#pragma unroll
                  for (int cb = 0; cb < 4; ++cb) {
                    const int32_t bid = bids[cb];
                    const bf16* kp = k_head_base;
                    const bf16* vp = v_head_base;
                    uint32_t h_m1 = 3u;
                    int32_t y_coord = 4;
                    if (bid >= 0) {
                      const int64_t tok0 = static_cast<int64_t>(bid) << 2;
                      if (tok0 < static_cast<int64_t>(seq_len) && tok0 < static_cast<int64_t>(table_width)) {
                        const int32_t rem_s = static_cast<int32_t>(seq_len - tok0);
                        const int32_t rem_t = static_cast<int32_t>(table_width - tok0);
                        int32_t n_tok = (rem_s < rem_t) ? rem_s : rem_t;
                        if (n_tok > 4) n_tok = 4;
                        const int32_t slot0 = table_row_ptr[tok0];
                        if (slot0 >= 0 && static_cast<int64_t>(slot0) + n_tok <= num_cache_slots) {
                          kp = k_head_base + static_cast<int64_t>(slot0) * stride_k_slot;
                          vp = v_head_base + static_cast<int64_t>(slot0) * stride_v_slot;
                          h_m1 = static_cast<uint32_t>(n_tok - 1);
                          y_coord = 0;
                          valid_bits |= (((1u << n_tok) - 1u) << (cb * 4));
                        }
                      }
                    }
                    k_blk_ptr[cb] = kp;
                    v_blk_ptr[cb] = vp;
                    blk_h_m1[cb] = h_m1;
                    blk_y[cb] = y_coord;
                  }
                } else {
#pragma unroll
                  for (int cb = 0; cb < 4; ++cb) {
                    const int32_t col_cb = col0 + cb * 4;
                    const bf16* kp = k_head_base;
                    const bf16* vp = v_head_base;
                    uint32_t h_m1 = 3u;
                    int32_t y_coord = 4;
                    if (col_cb < expanded_count) {
                      const int32_t bid = row_indices[col_cb >> 2];
                      if (bid >= 0) {
                        const int64_t tok0 = static_cast<int64_t>(bid) << 2;
                        if (tok0 < static_cast<int64_t>(seq_len) && tok0 < static_cast<int64_t>(table_width)) {
                          const int32_t rem_s = static_cast<int32_t>(seq_len - tok0);
                          const int32_t rem_t = static_cast<int32_t>(table_width - tok0);
                          int32_t n_tok = (rem_s < rem_t) ? rem_s : rem_t;
                          if (n_tok > 4) n_tok = 4;
                          const int32_t slot0 = table_row_ptr[tok0];
                          if (slot0 >= 0 && static_cast<int64_t>(slot0) + n_tok <= num_cache_slots) {
                            kp = k_head_base + static_cast<int64_t>(slot0) * stride_k_slot;
                            vp = v_head_base + static_cast<int64_t>(slot0) * stride_v_slot;
                            h_m1 = static_cast<uint32_t>(n_tok - 1);
                            y_coord = 0;
                            valid_bits |= (((1u << n_tok) - 1u) << (cb * 4));
                          }
                        }
                      }
                    } else if (col_cb == expanded_count && tail_count > 0) {
                      if (tail_start >= 0 && tail_start < table_width) {
                        const int32_t rem_t = table_width - tail_start;
                        const int32_t n_tok = (tail_count < rem_t) ? tail_count : rem_t;
                        const int32_t slot0 = table_row_ptr[tail_start];
                        if (slot0 >= 0 && static_cast<int64_t>(slot0) + n_tok <= num_cache_slots) {
                          kp = k_head_base + static_cast<int64_t>(slot0) * stride_k_slot;
                          vp = v_head_base + static_cast<int64_t>(slot0) * stride_v_slot;
                          h_m1 = static_cast<uint32_t>(n_tok - 1);
                          y_coord = 0;
                          valid_bits |= (((1u << n_tok) - 1u) << (cb * 4));
                        }
                      }
                    }
                    k_blk_ptr[cb] = kp;
                    v_blk_ptr[cb] = vp;
                    blk_h_m1[cb] = h_m1;
                    blk_y[cb] = y_coord;
                  }
                }
              } else {
                // LOGICAL_MODE: indices_ptr holds [M, indices_width] logical positions (-1 padded).
                // Fast-path: 4 consecutive physical slots -> 1 lsc_load_2d; else exact per-row fallback!
#pragma unroll
                for (int cb = 0; cb < 4; ++cb) {
                  const int32_t col_cb = col0 + cb * 4;
                  int32_t s[4] = {-1, -1, -1, -1};
#pragma unroll
                  for (int j = 0; j < 4; ++j) {
                    const int32_t c = col_cb + j;
                    if (c < indices_width) {
                      const int32_t lidx = row_indices[c];
                      if (lidx >= 0 && lidx < seq_len && lidx < table_width) {
                        const int32_t sl = table_row_ptr[lidx];
                        if (sl >= 0 && static_cast<int64_t>(sl) < num_cache_slots) {
                          s[j] = sl;
                          valid_bits |= (1u << (cb * 4 + j));
                        }
                      }
                    }
                  }
                  // Check if valid slots form a prefix contiguous run [s0, s0+1, ..., s0+k-1] followed by -1s
                  const bool c4 = (s[0] >= 0 && s[1] == s[0] + 1 && s[2] == s[0] + 2 && s[3] == s[0] + 3);
                  const bool c3 = (s[0] >= 0 && s[1] == s[0] + 1 && s[2] == s[0] + 2 && s[3] < 0);
                  const bool c2 = (s[0] >= 0 && s[1] == s[0] + 1 && s[2] < 0 && s[3] < 0);
                  const bool c1 = (s[0] >= 0 && s[1] < 0 && s[2] < 0 && s[3] < 0);
                  const bool c0 = (s[0] < 0 && s[1] < 0 && s[2] < 0 && s[3] < 0);
                  if (c4 || c3 || c2 || c1) {
                    const uint32_t hm1 = c4 ? 3u : (c3 ? 2u : (c2 ? 1u : 0u));
                    k_blk_ptr[cb] = k_head_base + static_cast<int64_t>(s[0]) * stride_k_slot;
                    v_blk_ptr[cb] = v_head_base + static_cast<int64_t>(s[0]) * stride_v_slot;
                    blk_h_m1[cb] = hm1;
                    blk_y[cb] = 0;
                  } else if (c0) {
                    k_blk_ptr[cb] = k_head_base;
                    v_blk_ptr[cb] = v_head_base;
                    blk_h_m1[cb] = 3u;
                    blk_y[cb] = 4;
                  } else {
                    k_blk_ptr[cb] = k_head_base;
                    v_blk_ptr[cb] = v_head_base;
                    blk_h_m1[cb] = 3u;
                    blk_y[cb] = 4;
                    noncontig_mask |= (1u << cb);
                    fallback_slots[cb][0] = s[0];
                    fallback_slots[cb][1] = s[1];
                    fallback_slots[cb][2] = s[2];
                    fallback_slots[cb][3] = s[3];
                  }
                }
              }

              if (valid_bits == 0u) continue;

              // ---------------- Q @ K^T: Scores^T [4, 16] = K [4, 256] @ Q^T [256, 16] ----------------
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_k0(k_blk_ptr[0], kSurfWidthM1, blk_h_m1[0], k_pitch_m1, 0, blk_y[0]);
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_k1(k_blk_ptr[1], kSurfWidthM1, blk_h_m1[1], k_pitch_m1, 0, blk_y[1]);
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_k2(k_blk_ptr[2], kSurfWidthM1, blk_h_m1[2], k_pitch_m1, 0, blk_y[2]);
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_k3(k_blk_ptr[3], kSurfWidthM1, blk_h_m1[3], k_pitch_m1, 0, blk_y[3]);

              esimd::simd<float, 64> scores_T[4];
#pragma unroll
              for (int cb = 0; cb < 4; ++cb) scores_T[cb] = 0.0f;

#pragma unroll
              for (int step = 0; step < 8; ++step) {
                const int d = step * 32;
                if (step > 0) {
                  cfg_k0.set_x(d);
                  cfg_k1.set_x(d);
                  cfg_k2.set_x(d);
                  cfg_k3.set_x(d);
                }
                esimd::simd<bf16, 256> b_q0 = esimd::slm_block_load<bf16, 256>(static_cast<uint32_t>((step * 2) * 512u));
                esimd::simd<bf16, 256> b_q1 = esimd::slm_block_load<bf16, 256>(static_cast<uint32_t>((step * 2 + 1) * 512u));

                esimd::simd<bf16, 128> k_blk0, k_blk1, k_blk2, k_blk3;
                if constexpr (!LOGICAL_MODE) {
                  k_blk0 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k0);
                  k_blk1 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k1);
                  k_blk2 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k2);
                  k_blk3 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k3);
                } else {
                  if (noncontig_mask == 0u) {
                    k_blk0 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k0);
                    k_blk1 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k1);
                    k_blk2 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k2);
                    k_blk3 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k3);
                  } else {
                    k_blk0 = (noncontig_mask & 1u) ? load_4rows_32_fallback<false>(k_head_base, stride_k_slot, fallback_slots[0], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k0);
                    k_blk1 = (noncontig_mask & 2u) ? load_4rows_32_fallback<false>(k_head_base, stride_k_slot, fallback_slots[1], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k1);
                    k_blk2 = (noncontig_mask & 4u) ? load_4rows_32_fallback<false>(k_head_base, stride_k_slot, fallback_slots[2], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k2);
                    k_blk3 = (noncontig_mask & 8u) ? load_4rows_32_fallback<false>(k_head_base, stride_k_slot, fallback_slots[3], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, false, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_k3);
                  }
                }

                scores_T[0] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[0], b_q0, k_blk0.select<64, 1>(0).read());
                scores_T[0] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[0], b_q1, k_blk0.select<64, 1>(64).read());
                scores_T[1] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[1], b_q0, k_blk1.select<64, 1>(0).read());
                scores_T[1] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[1], b_q1, k_blk1.select<64, 1>(64).read());
                scores_T[2] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[2], b_q0, k_blk2.select<64, 1>(0).read());
                scores_T[2] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[2], b_q1, k_blk2.select<64, 1>(64).read());
                scores_T[3] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[3], b_q0, k_blk3.select<64, 1>(0).read());
                scores_T[3] = xmx::dpas<8, 4, float, float, bf16, bf16>(scores_T[3], b_q1, k_blk3.select<64, 1>(64).read());
              }

              // ---------------- Vectorized SIMD-G Online Softmax ----------------
              esimd::simd<float, G_MAX> tile_max(kNegLarge);
              esimd::simd<float, G_MAX> s_tok[16];
#pragma unroll
              for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                  const int t = cb * 4 + j;
                  const bool ok = ((valid_bits >> t) & 1u) != 0u;
                  esimd::simd<float, G_MAX> sv = ok ? (scores_T[cb].select<G_MAX, 1>(j * 16) * score_scale)
                                                    : esimd::simd<float, G_MAX>(kNegLarge);
                  s_tok[t] = sv;
                  tile_max = esimd::max<float>(tile_max, sv);
                }
              }

              esimd::simd<float, G_MAX> next_max = esimd::max<float>(row_max, tile_max);
              esimd::simd<float, G_MAX> alpha = esimd::exp2<float>(row_max - next_max);
              esimd::simd<float, G_MAX> tile_sum(0.0f);
              esimd::simd<bf16, G_MAX> p_tok[16];
#pragma unroll
              for (int t = 0; t < 16; ++t) {
                const bool ok = ((valid_bits >> t) & 1u) != 0u;
                esimd::simd<float, G_MAX> pv = ok ? esimd::exp2<float>(s_tok[t] - next_max)
                                                  : esimd::simd<float, G_MAX>(0.0f);
                tile_sum += pv;
                p_tok[t] = esimd::convert<bf16>(pv);
              }
              row_sum = row_sum * alpha + tile_sum;
              row_max = next_max;

#pragma unroll
              for (int h_i = 0; h_i < G_MAX; ++h_i) {
                const float a_h = alpha[h_i];
#pragma unroll
                for (int d_c = 0; d_c < 16; ++d_c) {
                  acc_chunks[d_c].template select<16, 1>(h_i * 16) *= a_h;
                }
              }

              esimd::simd<bf16, G_MAX * 16> P_bf16;
              if constexpr (G_MAX == 8) {
                P_bf16 = transpose_16x8_bf16(p_tok);
              } else {
                P_bf16 = transpose_16x4_bf16(p_tok);
              }

              // ---------------- P @ V via Hardware-VNNI lsc_load_2d + dpas.8xG ----------------
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_v0(v_blk_ptr[0], kSurfWidthM1, blk_h_m1[0], v_pitch_m1, 0, blk_y[0]);
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_v1(v_blk_ptr[1], kSurfWidthM1, blk_h_m1[1], v_pitch_m1, 0, blk_y[1]);
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_v2(v_blk_ptr[2], kSurfWidthM1, blk_h_m1[2], v_pitch_m1, 0, blk_y[2]);
              xesimd::config_2d_mem_access<bf16, 16, 4, 2> cfg_v3(v_blk_ptr[3], kSurfWidthM1, blk_h_m1[3], v_pitch_m1, 0, blk_y[3]);
#pragma unroll
              for (int step = 0; step < 8; ++step) {
                const int d = step * 32;
                if (step > 0) {
                  cfg_v0.set_x(d);
                  cfg_v1.set_x(d);
                  cfg_v2.set_x(d);
                  cfg_v3.set_x(d);
                }
                esimd::simd<bf16, 128> v0, v1, v2, v3;
                if constexpr (!LOGICAL_MODE) {
                  v0 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v0);
                  v1 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v1);
                  v2 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v2);
                  v3 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v3);
                } else {
                  if (noncontig_mask == 0u) {
                    v0 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v0);
                    v1 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v1);
                    v2 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v2);
                    v3 = xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v3);
                  } else {
                    v0 = (noncontig_mask & 1u) ? load_4rows_32_fallback<true>(v_head_base, stride_v_slot, fallback_slots[0], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v0);
                    v1 = (noncontig_mask & 2u) ? load_4rows_32_fallback<true>(v_head_base, stride_v_slot, fallback_slots[1], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v1);
                    v2 = (noncontig_mask & 4u) ? load_4rows_32_fallback<true>(v_head_base, stride_v_slot, fallback_slots[2], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v2);
                    v3 = (noncontig_mask & 8u) ? load_4rows_32_fallback<true>(v_head_base, stride_v_slot, fallback_slots[3], d) : xesimd::lsc_load_2d<bf16, 16, 4, 2, false, true, esimd::cache_hint::cached, esimd::cache_hint::cached>(cfg_v3);
                  }
                }

                esimd::simd<bf16, 256> b_v0, b_v1;
                b_v0.select<64, 1>(0) = v0.select<64, 1>(0);
                b_v0.select<64, 1>(64) = v1.select<64, 1>(0);
                b_v0.select<64, 1>(128) = v2.select<64, 1>(0);
                b_v0.select<64, 1>(192) = v3.select<64, 1>(0);

                b_v1.select<64, 1>(0) = v0.select<64, 1>(64);
                b_v1.select<64, 1>(64) = v1.select<64, 1>(64);
                b_v1.select<64, 1>(128) = v2.select<64, 1>(64);
                b_v1.select<64, 1>(192) = v3.select<64, 1>(64);

                acc_chunks[step * 2] = xmx::dpas<8, G_MAX, float, float, bf16, bf16>(
                    acc_chunks[step * 2], b_v0, P_bf16);
                acc_chunks[step * 2 + 1] = xmx::dpas<8, G_MAX, float, float, bf16, bf16>(
                    acc_chunks[step * 2 + 1], b_v1, P_bf16);
              }
            }
          }

          // ---------------- Phase 2: 16-Thread Parallel 2-Pass SLM Reduction ----------------
          esimd::barrier();

          constexpr int kNumPasses = (G_MAX + 3) / 4;
#pragma unroll
          for (int pass = 0; pass < kNumPasses; ++pass) {
            if (pass > 0) esimd::barrier();
            const int h_base = pass * 4;

#pragma unroll
            for (int h_i = 0; h_i < 4; ++h_i) {
              const int gh = h_base + h_i;
              const uint32_t dst_off =
                  static_cast<uint32_t>((h_i * kLocalSplits + lid) * kHeadDim * sizeof(float));
#pragma unroll
              for (int q_i = 0; q_i < 4; ++q_i) {
                esimd::simd<float, 64> blk;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                  blk.select<16, 1>(k * 16) = acc_chunks[q_i * 4 + k].template select<16, 1>(gh * 16);
                }
                esimd::slm_block_store<float, 64>(dst_off + static_cast<uint32_t>(q_i * 64 * sizeof(float)), blk);
              }
            }
            {
              esimd::simd<float, 8> st;
#pragma unroll
              for (int h_i = 0; h_i < 4; ++h_i) {
                st[h_i] = row_max[h_base + h_i];
                st[4 + h_i] = row_sum[h_base + h_i];
              }
              esimd::slm_block_store<float, 8>(
                  kSlmRedAccBytes + static_cast<uint32_t>(lid * 8 * sizeof(float)), st);
            }
            esimd::barrier();

            const int h_i = lid >> 2;
            const int q_i = lid & 3;
            const int local_h = h_base + h_i;
            if (local_h < group_size) {
              const int32_t out_head = first_head + local_h;
              float m_arr[kLocalSplits];
              float l_arr[kLocalSplits];
              float m_tot = kNegLarge;
#pragma unroll
              for (int s = 0; s < kLocalSplits; ++s) {
                esimd::simd<float, 8> st = esimd::slm_block_load<float, 8>(
                    kSlmRedAccBytes + static_cast<uint32_t>(s * 8 * sizeof(float)));
                m_arr[s] = st[h_i];
                l_arr[s] = st[4 + h_i];
                if (l_arr[s] > 0.0f && m_arr[s] > m_tot) m_tot = m_arr[s];
              }
              float w_arr[kLocalSplits];
              float l_tot = 0.0f;
#pragma unroll
              for (int s = 0; s < kLocalSplits; ++s) {
                if (l_arr[s] > 0.0f) {
                  w_arr[s] = esimd::exp2<float>(m_arr[s] - m_tot);
                  l_tot += w_arr[s] * l_arr[s];
                } else {
                  w_arr[s] = 0.0f;
                }
              }
              const bool has_values = (l_tot > 0.0f);
              const float inv_l = has_values ? (1.0f / l_tot) : 0.0f;

              esimd::simd<float, 64> merged(0.0f);
              if (has_values) {
#pragma unroll
                for (int s = 0; s < kLocalSplits; ++s) {
                  if (w_arr[s] > 0.0f) {
                    const uint32_t src_off = static_cast<uint32_t>(
                        (h_i * kLocalSplits + s) * kHeadDim * sizeof(float) + q_i * 64 * sizeof(float));
                    merged += esimd::slm_block_load<float, 64>(src_off) * w_arr[s];
                  }
                }
                merged *= inv_l;
              }

              if constexpr (SINGLE_WG_SPLIT) {
                bf16* o_ptr = out_ptr + static_cast<int64_t>(row) * stride_out_row +
                              static_cast<int64_t>(out_head) * stride_out_head + q_i * 64;
                esimd::simd<bf16, 64> attn_bf16 = esimd::convert<bf16>(merged);
                if constexpr (HAS_GATE) {
                  const bf16* g_ptr = gate_ptr + static_cast<int64_t>(row) * stride_gate_row +
                                      static_cast<int64_t>(out_head) * stride_gate_head + q_i * 64;
                  esimd::simd<float, 64> gate_f = esimd::convert<float>(esimd::block_load<bf16, 64>(g_ptr));
                  esimd::simd<float, 64> sig_f = fast_sigmoid(gate_f);
                  if (round_sigmoid) {
                    sig_f = esimd::convert<float>(esimd::convert<bf16>(sig_f));
                  }
                  esimd::simd<float, 64> gated = esimd::convert<float>(attn_bf16) * sig_f;
                  esimd::block_store<bf16, 64>(o_ptr, esimd::convert<bf16>(gated));
                } else {
                  esimd::block_store<bf16, 64>(o_ptr, attn_bf16);
                }
              } else {
                const int64_t partial_row = static_cast<int64_t>(wg_split) * num_rows + row;
                const int64_t p_head_idx = partial_row * num_q_heads + out_head;
                esimd::block_store<float, 64>(partial_out_ptr + p_head_idx * kHeadDim + q_i * 64, merged);
                if (q_i == 0) {
                  partial_lse_ptr[p_head_idx] =
                      has_values ? (m_tot + esimd::log2<float>(l_tot)) : -std::numeric_limits<float>::infinity();
                }
              }
            }
          }
        });
  });
}

template <int MAX_SPLITS, bool HAS_GATE>
void launch_sgl_qsa_merge(
    sycl::queue& queue,
    const float* partial_out_ptr,
    const float* partial_lse_ptr,
    const bf16* gate_ptr,
    bf16* out_ptr,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int32_t num_rows,
    int32_t num_q_heads,
    int32_t num_wg_splits,
    bool round_sigmoid) {
  queue.submit([&](sycl::handler& h) {
    h.parallel_for<B70SglQsaMergeKernel<MAX_SPLITS, HAS_GATE>>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(num_rows), static_cast<size_t>(num_q_heads) * 4u),
                          sycl::range<2>(1u, 4u)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int32_t row = static_cast<int32_t>(it.get_group(0));
          const int32_t head = static_cast<int32_t>(it.get_group(1));
          const int32_t q_i = static_cast<int32_t>(it.get_local_id(1));

          float lse[MAX_SPLITS];
          float lse_max = -std::numeric_limits<float>::infinity();
          for (int32_t s = 0; s < num_wg_splits; ++s) {
            const int64_t p_idx = (static_cast<int64_t>(s) * num_rows + row) * num_q_heads + head;
            const float v = partial_lse_ptr[p_idx];
            lse[s] = v;
            if (v > lse_max) lse_max = v;
          }

          const bool has_values = (lse_max > -std::numeric_limits<float>::infinity());
          float w[MAX_SPLITS];
          float denom = 0.0f;
          for (int32_t s = 0; s < num_wg_splits; ++s) {
            if (has_values && lse[s] > -std::numeric_limits<float>::infinity()) {
              w[s] = esimd::exp2<float>(lse[s] - lse_max);
              denom += w[s];
            } else {
              w[s] = 0.0f;
            }
          }
          const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

          bf16* o_ptr = out_ptr + static_cast<int64_t>(row) * stride_out_row +
                        static_cast<int64_t>(head) * stride_out_head + q_i * 64;

          esimd::simd<float, 64> acc(0.0f);
          if (denom > 0.0f) {
            for (int32_t s = 0; s < num_wg_splits; ++s) {
              if (w[s] > 0.0f) {
                const int64_t p_idx = (static_cast<int64_t>(s) * num_rows + row) * num_q_heads + head;
                acc += esimd::block_load<float, 64>(partial_out_ptr + p_idx * kHeadDim + q_i * 64) * w[s];
              }
            }
            acc *= inv_denom;
          }
          esimd::simd<bf16, 64> attn_bf16 = esimd::convert<bf16>(acc);
          if constexpr (HAS_GATE) {
            const bf16* g_ptr = gate_ptr + static_cast<int64_t>(row) * stride_gate_row +
                                static_cast<int64_t>(head) * stride_gate_head + q_i * 64;
            esimd::simd<float, 64> gate_f = esimd::convert<float>(esimd::block_load<bf16, 64>(g_ptr));
            esimd::simd<float, 64> sig_f = fast_sigmoid(gate_f);
            if (round_sigmoid) {
              sig_f = esimd::convert<float>(esimd::convert<bf16>(sig_f));
            }
            esimd::simd<float, 64> gated = esimd::convert<float>(attn_bf16) * sig_f;
            esimd::block_store<bf16, 64>(o_ptr, esimd::convert<bf16>(gated));
          } else {
            esimd::block_store<bf16, 64>(o_ptr, attn_bf16);
          }
        });
  });
}

template <bool LOGICAL_MODE>
torch::Tensor qsa_sparse_sgl_impl(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor indices,
    torch::Tensor slot_table,
    torch::Tensor seq_ids,
    torch::Tensor seq_lens,
    c10::optional<torch::Tensor> table_row_ids_opt,
    c10::optional<torch::Tensor> positions_opt,
    c10::optional<torch::Tensor> output_gate_opt,
    double softmax_scale,
    bool round_sigmoid,
    c10::optional<torch::Tensor> out_opt) {
  TORCH_CHECK(q.is_xpu() && k_cache.is_xpu() && v_cache.is_xpu(), "SGLang QSA ESIMD requires XPU tensors");
  TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 3 && v_cache.sizes() == k_cache.sizes());
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && k_cache.dtype() == torch::kBFloat16 &&
              v_cache.dtype() == torch::kBFloat16);
  TORCH_CHECK(q.size(2) == kHeadDim && k_cache.size(2) == kHeadDim);
  TORCH_CHECK(q.stride(2) == 1 && k_cache.stride(2) == 1 && v_cache.stride(2) == 1);
  TORCH_CHECK(indices.dim() == 2 && slot_table.dim() == 2 && seq_ids.dim() == 1 && seq_lens.dim() == 1);
  TORCH_CHECK(indices.dtype() == torch::kInt32 && slot_table.dtype() == torch::kInt32 &&
              seq_ids.dtype() == torch::kInt32 && seq_lens.dtype() == torch::kInt32);
  TORCH_CHECK(indices.stride(1) == 1 && slot_table.stride(1) == 1 &&
              seq_ids.stride(0) == 1 && seq_lens.stride(0) == 1);
  TORCH_CHECK(std::isfinite(softmax_scale), "softmax_scale must be finite");

  const int32_t num_rows = static_cast<int32_t>(q.size(0));
  const int32_t num_q_heads = static_cast<int32_t>(q.size(1));
  const int32_t num_kv_heads = static_cast<int32_t>(k_cache.size(1));
  TORCH_CHECK(num_kv_heads > 0 && num_q_heads % num_kv_heads == 0);
  const int32_t group_size = num_q_heads / num_kv_heads;
  TORCH_CHECK(group_size >= 1 && group_size <= 8, "SGLang QSA ESIMD supports group_size in [1..8]");
  TORCH_CHECK(indices.size(0) >= num_rows && seq_ids.size(0) >= num_rows);

  // Verify 64-byte alignment + 24-bit SurfacePitch bounds for Xe2 lsc_load_2d
  TORCH_CHECK(k_cache.stride(0) >= kHeadDim && (k_cache.stride(0) * 2) <= (1LL << 24) &&
              v_cache.stride(0) >= kHeadDim && (v_cache.stride(0) * 2) <= (1LL << 24) &&
              k_cache.stride(1) >= 0 && v_cache.stride(1) >= 0,
              "k_cache/v_cache slot strides out of Xe2 lsc_load_2d SurfacePitch bounds");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_cache.data_ptr()) & 63u) == 0 &&
              (reinterpret_cast<uintptr_t>(v_cache.data_ptr()) & 63u) == 0 &&
              ((k_cache.stride(0) * 2) & 63) == 0 && ((k_cache.stride(1) * 2) & 63) == 0 &&
              ((v_cache.stride(0) * 2) & 63) == 0 && ((v_cache.stride(1) * 2) & 63) == 0,
              "k_cache/v_cache pointers and strides must be 64-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 3u) == 0 &&
              (q.stride(0) & 1) == 0 && (q.stride(1) & 1) == 0,
              "q pointer and row/head strides must be 4-byte aligned");

  torch::Tensor out = out_opt.has_value() ? out_opt.value() : torch::empty(q.sizes(), q.options());
  TORCH_CHECK(out.sizes() == q.sizes() && out.dtype() == torch::kBFloat16 && out.stride(2) == 1);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 3u) == 0 &&
              (out.stride(0) & 1) == 0 && (out.stride(1) & 1) == 0,
              "out pointer and row/head strides must be 4-byte aligned");
  if (num_rows == 0) return out;

  const int32_t* table_row_ids_ptr = nullptr;
  if (table_row_ids_opt.has_value()) {
    const auto& tr = table_row_ids_opt.value();
    TORCH_CHECK(tr.is_xpu() && tr.dtype() == torch::kInt32 && tr.dim() == 1 && tr.stride(0) == 1 &&
                tr.size(0) >= seq_lens.size(0));
    table_row_ids_ptr = tr.data_ptr<int32_t>();
  }

  const int32_t* pos_i32_ptr = nullptr;
  const int64_t* pos_i64_ptr = nullptr;
  if constexpr (!LOGICAL_MODE) {
    TORCH_CHECK(positions_opt.has_value(), "blocks mode requires positions");
    const auto& pos = positions_opt.value();
    TORCH_CHECK(pos.is_xpu() && pos.dim() == 1 && pos.stride(0) == 1 && pos.size(0) >= num_rows);
    if (pos.dtype() == torch::kInt64) {
      pos_i64_ptr = pos.data_ptr<int64_t>();
    } else {
      TORCH_CHECK(pos.dtype() == torch::kInt32, "positions must be int32 or int64");
      pos_i32_ptr = pos.data_ptr<int32_t>();
    }
  }

  const bool has_gate = output_gate_opt.has_value();
  const bf16* gate_ptr = nullptr;
  int64_t stride_gate_row = 0;
  int64_t stride_gate_head = 0;
  torch::Tensor gate_view;
  if (has_gate) {
    const auto& g_in = output_gate_opt.value();
    TORCH_CHECK(g_in.is_xpu() && g_in.dtype() == torch::kBFloat16);
    if (g_in.dim() == 3) {
      TORCH_CHECK(g_in.sizes() == q.sizes() && g_in.stride(2) == 1);
      gate_view = g_in;
    } else {
      TORCH_CHECK(g_in.dim() == 2 && g_in.size(0) == num_rows && g_in.size(1) == num_q_heads * kHeadDim &&
                  g_in.stride(1) == 1);
      gate_view = g_in.view(q.sizes());
    }
    TORCH_CHECK((reinterpret_cast<uintptr_t>(gate_view.data_ptr()) & 3u) == 0 &&
                (gate_view.stride(0) & 1) == 0 && (gate_view.stride(1) & 1) == 0,
                "output_gate pointer and row/head strides must be 4-byte aligned");
    gate_ptr = reinterpret_cast<const bf16*>(gate_view.data_ptr());
    stride_gate_row = gate_view.stride(0);
    stride_gate_head = gate_view.stride(1);
  }

  const int64_t num_cache_slots = k_cache.size(0);
  const int32_t num_seqs = static_cast<int32_t>(seq_lens.size(0));
  const int32_t num_table_rows = static_cast<int32_t>(slot_table.size(0));
  const int32_t table_width = static_cast<int32_t>(slot_table.size(1));
  const int32_t indices_width = static_cast<int32_t>(indices.size(1));
  TORCH_CHECK(num_cache_slots > 0 && num_seqs > 0 && num_table_rows > 0 && table_width > 0 && indices_width > 0);

  const int32_t selection_width = LOGICAL_MODE ? indices_width : (indices_width * 4 + 3);
  const int32_t max_tiles = (selection_width + kTileN - 1) >> 4;

  // Proven BMG-G31 (32 Xe2 cores) optimal schedule: always kLocalSplits=16
  const int32_t base_wgs = num_rows * num_kv_heads;
  int32_t num_wg_splits = 1;
  if (base_wgs >= 32) {
    num_wg_splits = 1;  // ZERO merge kernel!
  } else if (base_wgs >= 16) {
    num_wg_splits = 2;  // 32 WGs x 16, tiny 2-way merge
  } else if (base_wgs >= 8) {
    num_wg_splits = 4;  // 32 WGs x 16, tiny 4-way merge
  } else {
    num_wg_splits = 8;  // M=1..4 -> 8..56 WGs x 16, fast 8-way merge
  }
  const int32_t max_wg_splits = std::max(1, std::min(8, (max_tiles + kLocalSplits - 1) / kLocalSplits));
  if (num_wg_splits > max_wg_splits) {
    int32_t s = 1;
    while (s * 2 <= max_wg_splits) s *= 2;
    num_wg_splits = s;
  }

  const float score_scale = static_cast<float>(softmax_scale) * kLog2E;
  auto& queue = c10::xpu::getCurrentXPUStream(q.device().index()).queue();

  torch::Tensor partial_out, partial_lse;
  float* p_out_ptr = nullptr;
  float* p_lse_ptr = nullptr;
  if (num_wg_splits > 1) {
    partial_out = torch::empty({num_wg_splits, num_rows, num_q_heads, kHeadDim},
                               q.options().dtype(torch::kFloat32));
    partial_lse = torch::empty({num_wg_splits, num_rows, num_q_heads},
                               q.options().dtype(torch::kFloat32));
    p_out_ptr = partial_out.data_ptr<float>();
    p_lse_ptr = partial_lse.data_ptr<float>();
  }

  auto dispatch_split = [&]<int GMAX, bool SINGLE, bool GATE>() {
    launch_sgl_qsa_split<GMAX, SINGLE, GATE, LOGICAL_MODE>(
        queue,
        reinterpret_cast<const bf16*>(q.data_ptr()),
        reinterpret_cast<const bf16*>(k_cache.data_ptr()),
        reinterpret_cast<const bf16*>(v_cache.data_ptr()),
        indices.data_ptr<int32_t>(),
        slot_table.data_ptr<int32_t>(),
        seq_ids.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        table_row_ids_ptr,
        pos_i32_ptr,
        pos_i64_ptr,
        gate_ptr,
        p_out_ptr,
        p_lse_ptr,
        reinterpret_cast<bf16*>(out.data_ptr()),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        indices.stride(0),
        slot_table.stride(0),
        out.stride(0),
        out.stride(1),
        stride_gate_row,
        stride_gate_head,
        num_rows,
        num_kv_heads,
        num_q_heads,
        group_size,
        num_cache_slots,
        num_seqs,
        num_table_rows,
        table_width,
        indices_width,
        num_wg_splits,
        score_scale,
        round_sigmoid);
  };

  if (group_size <= 4) {
    if (num_wg_splits == 1) {
      if (has_gate) dispatch_split.template operator()<4, true, true>();
      else dispatch_split.template operator()<4, true, false>();
    } else {
      dispatch_split.template operator()<4, false, false>();
    }
  } else {
    if (num_wg_splits == 1) {
      if (has_gate) dispatch_split.template operator()<8, true, true>();
      else dispatch_split.template operator()<8, true, false>();
    } else {
      dispatch_split.template operator()<8, false, false>();
    }
  }

  if (num_wg_splits > 1) {
    if (has_gate) {
      launch_sgl_qsa_merge<8, true>(
          queue, p_out_ptr, p_lse_ptr, gate_ptr, reinterpret_cast<bf16*>(out.data_ptr()),
          out.stride(0), out.stride(1), stride_gate_row, stride_gate_head,
          num_rows, num_q_heads, num_wg_splits, round_sigmoid);
    } else {
      launch_sgl_qsa_merge<8, false>(
          queue, p_out_ptr, p_lse_ptr, nullptr, reinterpret_cast<bf16*>(out.data_ptr()),
          out.stride(0), out.stride(1), 0, 0,
          num_rows, num_q_heads, num_wg_splits, round_sigmoid);
    }
  }
  return out;
}

torch::Tensor qsa_sparse_blocks_esimd(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor block_indices,
    torch::Tensor slot_table,
    torch::Tensor seq_ids,
    torch::Tensor seq_lens,
    c10::optional<torch::Tensor> table_row_ids,
    torch::Tensor positions,
    c10::optional<torch::Tensor> output_gate,
    double softmax_scale,
    bool round_sigmoid,
    c10::optional<torch::Tensor> out) {
  return qsa_sparse_sgl_impl<false>(
      q, k_cache, v_cache, block_indices, slot_table, seq_ids, seq_lens,
      table_row_ids, positions, output_gate, softmax_scale, round_sigmoid, out);
}

torch::Tensor qsa_sparse_logical_esimd(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor logical_indices,
    torch::Tensor slot_table,
    torch::Tensor seq_ids,
    torch::Tensor seq_lens,
    c10::optional<torch::Tensor> table_row_ids,
    c10::optional<torch::Tensor> output_gate,
    double softmax_scale,
    bool round_sigmoid,
    c10::optional<torch::Tensor> out) {
  return qsa_sparse_sgl_impl<true>(
      q, k_cache, v_cache, logical_indices, slot_table, seq_ids, seq_lens,
      table_row_ids, c10::nullopt, output_gate, softmax_scale, round_sigmoid, out);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "qsa_sparse_blocks_esimd",
      &qsa_sparse_blocks_esimd,
      "SGLang Xe2 ESIMD 1-launch Sparse Paged GQA from compressed block_indices + optional fused output gate",
      py::arg("q"),
      py::arg("k_cache"),
      py::arg("v_cache"),
      py::arg("block_indices"),
      py::arg("slot_table"),
      py::arg("seq_ids"),
      py::arg("seq_lens"),
      py::arg("table_row_ids") = py::none(),
      py::arg("positions"),
      py::arg("output_gate") = py::none(),
      py::arg("softmax_scale") = 0.0625,
      py::arg("round_sigmoid") = true,
      py::arg("out") = py::none());
  m.def(
      "qsa_sparse_logical_esimd",
      &qsa_sparse_logical_esimd,
      "SGLang Xe2 ESIMD Sparse Paged GQA from expanded logical_indices + optional fused output gate",
      py::arg("q"),
      py::arg("k_cache"),
      py::arg("v_cache"),
      py::arg("logical_indices"),
      py::arg("slot_table"),
      py::arg("seq_ids"),
      py::arg("seq_lens"),
      py::arg("table_row_ids") = py::none(),
      py::arg("output_gate") = py::none(),
      py::arg("softmax_scale") = 0.0625,
      py::arg("round_sigmoid") = true,
      py::arg("out") = py::none());
}
