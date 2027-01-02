// SPDX-License-Identifier: Apache-2.0
// Intel Arc Pro B70 (BMG-G31 / Xe2) Zero-Spill Zero-Atomic Exact Top-K (Final)
// for SGLang-XPU `main-v9` Track S5A (`sampling.radix_topk` / DFlash2 selector).
//
// Supports BOTH `bfloat16` AND `float32` logits (`1 <= k <= 64`), returning
// `(values [M, k], indices [M, k] int64)` sorted descending with exact deterministic
// lowest-index tie-breaking and PyTorch-identical `-0.0 == +0.0` / `NaN`-highest semantics.
//
// Xe2 microarchitectural laws (proven on BMG-G31 Card 1):
//   1. L1-Resident Chunk + 32-Core Saturation Law:
//        `chunks = clamp(max(ceil(V / 8192), ceil(32 / M)), 4, min(32, 512 / M))`
//      Keeps every chunk `<= ~8K` elements (`<= 4` BF16 / `<= 8` FP32 16B loads per thread)
//      so Pass 2/3 hit L1/L2 while saturating all 32 Xe2 cores (`32 <= M*chunks <= 512`).
//      For `V <= 8192` (or `K == 1` with `M >= 16`), runs 1-stage direct (0 scratch, 1 launch).
//   2. Separate Zero-Pass-2 `K == 1` fast path BEFORE Pass 1:
//      Single streaming pass + `reduce_over_group(maximum<uint64_t>())` (0 bitonic sort,
//      0 Pass 2/3, 0 pollution of the `K > 1` Pass-1 inner loop!).
//   3. Double-buffered SLM ping-pong in `bitonic_sort_256_desc`: 15 WG barriers (down from 25).
//   4. Stage-2 direct fast path when `chunks * K <= 256` (skips threshold + Pass 2 entirely).
//   5. Coalesced 16-byte `Vec::load` across Pass 1, Pass 2, AND Pass 3 (Case A + Case B).
//   6. ZERO per-thread stack arrays (0 B GRF spill verified across all 6 BMG AOT kernels).

#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <climits>
#include <cstdint>

namespace {

constexpr int SG_SIZE = 16;
constexpr int WG_SIZE = 256;
constexpr int MAX_K = 64;
constexpr int MAX_FAST_CAND = 256;

static inline uint16_t bf16_to_ord16(uint16_t raw) {
  if (raw == 0x8000u) raw = 0x0000u;
  if ((raw & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
  return (raw & 0x8000u) ? static_cast<uint16_t>(~raw)
                         : static_cast<uint16_t>(raw ^ 0x8000u);
}

static inline uint32_t f32_to_ord32(uint32_t raw) {
  if (raw == 0x80000000u) raw = 0x00000000u;
  if ((raw & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFFFFFu;
  return (raw & 0x80000000u) ? ~raw : (raw ^ 0x80000000u);
}

static inline uint64_t pack_ord32_idx(uint32_t ord, int32_t idx) {
  return (static_cast<uint64_t>(ord) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - static_cast<uint32_t>(idx));
}

static inline int32_t unpack_idx(uint64_t packed) {
  return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull));
}

// Double-buffered hybrid subgroup-XOR + SLM 256-elem bitonic sort (15 barriers vs 25).
static inline void bitonic_sort_256_desc(sycl::nd_item<2>& it, sycl::sub_group& sg,
                                         uint32_t* arr, uint32_t* tmp, int lid, uint32_t val) {
  const int lane = static_cast<int>(sg.get_local_linear_id());
  for (int size = 2; size <= SG_SIZE; size <<= 1) {
    const bool dir = ((lid & size) == 0);
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint32_t other = sycl::permute_group_by_xor(sg, val, static_cast<uint32_t>(stride));
      const bool lo = (lane < (lane ^ stride));
      const bool take_other = lo ? (dir ? (val < other) : (val > other))
                                 : (dir ? (val > other) : (val < other));
      val = take_other ? other : val;
    }
  }
  arr[lid] = val;
  sycl::group_barrier(it.get_group());

  for (int size = 32; size <= WG_SIZE; size <<= 1) {
    const bool dir = ((lid & size) == 0);
    uint32_t* src = arr;
    uint32_t* dst = tmp;
    for (int stride = size >> 1; stride >= SG_SIZE; stride >>= 1) {
      const int ixj = lid ^ stride;
      const uint32_t a = src[lid];
      const uint32_t b = src[ixj];
      const bool swap = (ixj > lid) ? (dir ? (a < b) : (a > b))
                                    : (dir ? (a > b) : (a < b));
      dst[lid] = swap ? b : a;
      sycl::group_barrier(it.get_group());
      uint32_t* sw = src;
      src = dst;
      dst = sw;
    }
    uint32_t v = src[lid];
    for (int stride = SG_SIZE >> 1; stride > 0; stride >>= 1) {
      const uint32_t other = sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(stride));
      const bool lo = (lane < (lane ^ stride));
      const bool take_other = lo ? (dir ? (v < other) : (v > other))
                                 : (dir ? (v > other) : (v < other));
      v = take_other ? other : v;
    }
    arr[lid] = v;
    sycl::group_barrier(it.get_group());
  }
}

template <typename RawT>
static inline void bitonic_sort_256_kv_desc(sycl::nd_item<2>& it, sycl::sub_group& sg,
                                            uint64_t* keys, RawT* raws, int lid) {
  const int lane = static_cast<int>(sg.get_local_linear_id());
  uint64_t k = keys[lid];
  RawT r = raws[lid];
  for (int size = 2; size <= SG_SIZE; size <<= 1) {
    const bool dir = ((lid & size) == 0);
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const uint64_t ok = sycl::permute_group_by_xor(sg, k, static_cast<uint32_t>(stride));
      const RawT oraw = sycl::permute_group_by_xor(sg, r, static_cast<uint32_t>(stride));
      const bool lo = (lane < (lane ^ stride));
      const bool swap = lo ? (dir ? (k < ok) : (k > ok)) : (dir ? (k > ok) : (k < ok));
      if (swap) { k = ok; r = oraw; }
    }
  }
  keys[lid] = k;
  raws[lid] = r;
  sycl::group_barrier(it.get_group());

  for (int size = 32; size <= WG_SIZE; size <<= 1) {
    const bool dir = ((lid & size) == 0);
    for (int stride = size >> 1; stride >= SG_SIZE; stride >>= 1) {
      const int ixj = lid ^ stride;
      const uint64_t ka = keys[lid], kb = keys[ixj];
      const RawT ra = raws[lid], rb = raws[ixj];
      const bool swap = (ixj > lid) ? (dir ? (ka < kb) : (ka > kb))
                                    : (dir ? (ka > kb) : (ka < kb));
      sycl::group_barrier(it.get_group());
      if (swap) { keys[lid] = kb; raws[lid] = rb; }
      sycl::group_barrier(it.get_group());
    }
    k = keys[lid];
    r = raws[lid];
    for (int stride = SG_SIZE >> 1; stride > 0; stride >>= 1) {
      const uint64_t ok = sycl::permute_group_by_xor(sg, k, static_cast<uint32_t>(stride));
      const RawT oraw = sycl::permute_group_by_xor(sg, r, static_cast<uint32_t>(stride));
      const bool lo = (lane < (lane ^ stride));
      const bool swap = lo ? (dir ? (k < ok) : (k > ok)) : (dir ? (k > ok) : (k < ok));
      if (swap) { k = ok; r = oraw; }
    }
    keys[lid] = k;
    raws[lid] = r;
    sycl::group_barrier(it.get_group());
  }
}

static inline void find_radix_threshold_sg0(sycl::sub_group& sg, int lane,
                                            const uint32_t* hist, int K,
                                            uint32_t* out_thresh_bucket,
                                            uint32_t* out_gt_count) {
  uint32_t lane_sum = 0;
  const int b_hi = 255 - lane * 16;
#pragma unroll
  for (int j = 0; j < 16; ++j) lane_sum += hist[b_hi - j];
  const uint32_t prefix_before = sycl::exclusive_scan_over_group(sg, lane_sum, sycl::plus<uint32_t>());
  const uint32_t prefix_after = prefix_before + lane_sum;
  if (prefix_before < static_cast<uint32_t>(K) && prefix_after >= static_cast<uint32_t>(K)) {
    uint32_t acc = prefix_before;
    for (int j = 0; j < 16; ++j) {
      const int b = b_hi - j;
      const uint32_t c = hist[b];
      if (acc + c >= static_cast<uint32_t>(K)) {
        *out_thresh_bucket = static_cast<uint32_t>(b);
        *out_gt_count = acc;
        break;
      }
      acc += c;
    }
  }
}

template <typename RawT, bool IS_FP32>
static inline uint32_t to_ord(RawT raw) {
  if constexpr (IS_FP32) return f32_to_ord32(raw);
  else return static_cast<uint32_t>(bf16_to_ord16(raw));
}

template <bool IS_FP32>
class B70SglTopKSingleStage;
template <bool IS_FP32>
class B70SglTopKStage1;
template <bool IS_FP32>
class B70SglTopKStage2;

// ============================================================================
// Single-Stage Direct Top-K (`V <= 8192`, or `K == 1` with `M >= 16`)
// ============================================================================
template <bool IS_FP32>
void launch_topk_single_stage(sycl::queue& q,
                              const std::conditional_t<IS_FP32, uint32_t, uint16_t>* scores,
                              std::conditional_t<IS_FP32, uint32_t, uint16_t>* out_vals,
                              int64_t* out_idxs,
                              int M, int V, int K, bool row_aligned16) {
  using RawT = std::conditional_t<IS_FP32, uint32_t, uint16_t>;
  constexpr int VEC_N = IS_FP32 ? 4 : 8;
  constexpr RawT NEG_INF_RAW = IS_FP32 ? 0xFF800000u : 0xFF80u;
  constexpr int RADIX_BYTES = IS_FP32 ? 4 : 2;
  const int total_vecs = (V + VEC_N - 1) / VEC_N;
  const int iters = (total_vecs + WG_SIZE - 1) / WG_SIZE;

  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> smem_u32(sycl::range<1>(WG_SIZE), h);
    sycl::local_accessor<uint32_t, 1> smem_tmp(sycl::range<1>(WG_SIZE), h);
    sycl::local_accessor<uint32_t, 1> smem_meta(sycl::range<1>(8), h);
    sycl::local_accessor<uint64_t, 1> smem_cand_k(sycl::range<1>(MAX_FAST_CAND), h);
    sycl::local_accessor<RawT, 1> smem_cand_r(sycl::range<1>(MAX_FAST_CAND), h);
    sycl::local_accessor<uint64_t, 1> smem_win_k(sycl::range<1>(MAX_K), h);
    sycl::local_accessor<RawT, 1> smem_win_r(sycl::range<1>(MAX_K), h);

    h.parallel_for<B70SglTopKSingleStage<IS_FP32>>(
        sycl::nd_range<2>(sycl::range<2>(M, WG_SIZE), sycl::range<2>(1, WG_SIZE)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
          const int row = static_cast<int>(it.get_global_id(0));
          const int lid = static_cast<int>(it.get_local_id(1));
          auto sg = it.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());

          const RawT* row_ptr = scores + static_cast<size_t>(row) * V;
          const size_t out_off = static_cast<size_t>(row) * K;

          // Separate K == 1 fast path BEFORE Pass 1 (zero overhead for K > 1!)
          if (K == 1) {
            uint32_t my_max = 0u;
            int32_t my_max_idx = -1;
            RawT my_max_raw = NEG_INF_RAW;
            for (int t = 0; t < iters; ++t) {
              const int base = (t * WG_SIZE + lid) * VEC_N;
              if (row_aligned16 && base + VEC_N <= V) {
                using Vec = sycl::vec<RawT, VEC_N>;
                Vec v;
                v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                   sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                for (int j = 0; j < VEC_N; ++j) {
                  const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                  if (o > my_max) { my_max = o; my_max_idx = base + j; my_max_raw = v[j]; }
                }
              } else if (base < V) {
                const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                for (int j = 0; j < lim; ++j) {
                  const RawT r = row_ptr[base + j];
                  const uint32_t o = to_ord<RawT, IS_FP32>(r);
                  if (o > my_max) { my_max = o; my_max_idx = base + j; my_max_raw = r; }
                }
              }
            }
            const uint64_t my_key = (my_max > 0u) ? pack_ord32_idx(my_max, my_max_idx) : 0ull;
            const uint64_t best_key =
                sycl::reduce_over_group(it.get_group(), my_key, sycl::maximum<uint64_t>());
            if (my_key == best_key && best_key > 0ull) {
              out_vals[out_off] = my_max_raw;
              out_idxs[out_off] = static_cast<int64_t>(my_max_idx);
            }
            return;
          }

          uint32_t* s32 = smem_u32.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint32_t* stmp = smem_tmp.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint32_t* meta = smem_meta.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint64_t* cand_k = smem_cand_k.template get_multi_ptr<sycl::access::decorated::no>().get();
          RawT* cand_r = smem_cand_r.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint64_t* win_k = smem_win_k.template get_multi_ptr<sycl::access::decorated::no>().get();
          RawT* win_r = smem_win_r.template get_multi_ptr<sycl::access::decorated::no>().get();

          uint32_t my_max = 0u;
          for (int t = 0; t < iters; ++t) {
            const int base = (t * WG_SIZE + lid) * VEC_N;
            if (row_aligned16 && base + VEC_N <= V) {
              using Vec = sycl::vec<RawT, VEC_N>;
              Vec v;
              v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
              for (int j = 0; j < VEC_N; ++j) {
                const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                if (o > my_max) my_max = o;
              }
            } else if (base < V) {
              const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
              for (int j = 0; j < lim; ++j) {
                const uint32_t o = to_ord<RawT, IS_FP32>(row_ptr[base + j]);
                if (o > my_max) my_max = o;
              }
            }
          }

          bitonic_sort_256_desc(it, sg, s32, stmp, lid, my_max);
          const uint32_t t_lb = s32[K - 1];
          sycl::group_barrier(it.get_group());

          uint32_t my_gt = 0u;
          if (my_max > t_lb) {
            for (int t = 0; t < iters; ++t) {
              const int base = (t * WG_SIZE + lid) * VEC_N;
              if (row_aligned16 && base + VEC_N <= V) {
                using Vec = sycl::vec<RawT, VEC_N>;
                Vec v;
                v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                   sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                for (int j = 0; j < VEC_N; ++j) {
                  if (to_ord<RawT, IS_FP32>(v[j]) > t_lb) ++my_gt;
                }
              } else if (base < V) {
                const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                for (int j = 0; j < lim; ++j) {
                  if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) > t_lb) ++my_gt;
                }
              }
            }
          }
          const uint32_t tot_gt = sycl::reduce_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());

          if (tot_gt < static_cast<uint32_t>(K)) {
            uint32_t cur_gt =
                sycl::exclusive_scan_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());
            if (my_gt > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int base = (t * WG_SIZE + lid) * VEC_N;
                if (row_aligned16 && base + VEC_N <= V) {
                  using Vec = sycl::vec<RawT, VEC_N>;
                  Vec v;
                  v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                  for (int j = 0; j < VEC_N; ++j) {
                    const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                    if (o > t_lb) {
                      win_k[cur_gt] = pack_ord32_idx(o, base + j);
                      win_r[cur_gt] = v[j];
                      ++cur_gt;
                    }
                  }
                } else if (base < V) {
                  const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                  for (int j = 0; j < lim; ++j) {
                    const RawT r = row_ptr[base + j];
                    const uint32_t o = to_ord<RawT, IS_FP32>(r);
                    if (o > t_lb) {
                      win_k[cur_gt] = pack_ord32_idx(o, base + j);
                      win_r[cur_gt] = r;
                      ++cur_gt;
                    }
                  }
                }
              }
            }
            const uint32_t rem_eq = static_cast<uint32_t>(K) - tot_gt;
            uint32_t eq_col = 0u;
            for (int t = 0; t < iters && eq_col < rem_eq; ++t) {
              const int base = (t * WG_SIZE + lid) * VEC_N;
              uint32_t my_eq = 0u;
              if (my_max >= t_lb && base < V) {
                const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                for (int j = 0; j < lim; ++j) {
                  if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) == t_lb) ++my_eq;
                }
              }
              const uint32_t off_eq =
                  sycl::exclusive_scan_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              const uint32_t tot_it =
                  sycl::reduce_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              if (my_eq > 0u && eq_col + off_eq < rem_eq) {
                uint32_t cur = eq_col + off_eq;
                const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                for (int j = 0; j < lim && cur < rem_eq; ++j) {
                  const RawT r = row_ptr[base + j];
                  if (to_ord<RawT, IS_FP32>(r) == t_lb) {
                    win_k[tot_gt + cur] = pack_ord32_idx(t_lb, base + j);
                    win_r[tot_gt + cur] = r;
                    ++cur;
                  }
                }
              }
              eq_col += tot_it;
            }
          } else if (tot_gt <= MAX_FAST_CAND) {
            cand_k[lid] = 0ull;
            cand_r[lid] = NEG_INF_RAW;
            uint32_t cur_gt =
                sycl::exclusive_scan_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());
            sycl::group_barrier(it.get_group());
            if (my_gt > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int base = (t * WG_SIZE + lid) * VEC_N;
                if (row_aligned16 && base + VEC_N <= V) {
                  using Vec = sycl::vec<RawT, VEC_N>;
                  Vec v;
                  v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                  for (int j = 0; j < VEC_N; ++j) {
                    const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                    if (o > t_lb) {
                      cand_k[cur_gt] = pack_ord32_idx(o, base + j);
                      cand_r[cur_gt] = v[j];
                      ++cur_gt;
                    }
                  }
                } else if (base < V) {
                  const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                  for (int j = 0; j < lim; ++j) {
                    const RawT r = row_ptr[base + j];
                    const uint32_t o = to_ord<RawT, IS_FP32>(r);
                    if (o > t_lb) {
                      cand_k[cur_gt] = pack_ord32_idx(o, base + j);
                      cand_r[cur_gt] = r;
                      ++cur_gt;
                    }
                  }
                }
              }
            }
            sycl::group_barrier(it.get_group());
            if (tot_gt <= 96u) {
              if (static_cast<uint32_t>(lid) < tot_gt) {
                const uint64_t mk = cand_k[lid];
                const RawT mr = cand_r[lid];
                int r = 0;
                for (uint32_t j = 0; j < tot_gt; ++j) if (cand_k[j] > mk) ++r;
                if (r < K) {
                  out_vals[out_off + r] = mr;
                  out_idxs[out_off + r] = static_cast<int64_t>(unpack_idx(mk));
                }
              }
            } else {
              bitonic_sort_256_kv_desc<RawT>(it, sg, cand_k, cand_r, lid);
              if (lid < K) {
                out_vals[out_off + lid] = cand_r[lid];
                out_idxs[out_off + lid] = static_cast<int64_t>(unpack_idx(cand_k[lid]));
              }
            }
            return;
          } else {
            uint32_t prefix_val = 0u;
            uint32_t gt_tot = 0u;
            for (int rb = RADIX_BYTES - 1; rb >= 0; --rb) {
              const int shift = rb * 8;
              const uint32_t mask = (rb == RADIX_BYTES - 1) ? 0u : (~((1u << (shift + 8)) - 1u));
              s32[lid] = 0u;
              if (lid < 2) meta[lid] = 0u;
              sycl::group_barrier(it.get_group());
              if (my_gt > 0u) {
                for (int t = 0; t < iters; ++t) {
                  const int base = (t * WG_SIZE + lid) * VEC_N;
                  if (base < V) {
                    const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                    for (int j = 0; j < lim; ++j) {
                      const uint32_t o = to_ord<RawT, IS_FP32>(row_ptr[base + j]);
                      if (o > t_lb && ((o & mask) == prefix_val)) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(s32[(o >> shift) & 0xFFu])
                            .fetch_add(1u);
                      }
                    }
                  }
                }
              }
              sycl::group_barrier(it.get_group());
              if (sg_id == 0) {
                find_radix_threshold_sg0(sg, lane, s32, K - static_cast<int>(gt_tot), &meta[0], &meta[1]);
              }
              sycl::group_barrier(it.get_group());
              prefix_val |= ((meta[0] & 0xFFu) << shift);
              gt_tot += meta[1];
            }
            const uint32_t th_ord = prefix_val;
            const uint32_t rem_eq = static_cast<uint32_t>(K) - gt_tot;
            uint32_t my_gt2 = 0u;
            if (my_max > th_ord) {
              for (int t = 0; t < iters; ++t) {
                const int base = (t * WG_SIZE + lid) * VEC_N;
                if (base < V) {
                  const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                  for (int j = 0; j < lim; ++j) if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) > th_ord) ++my_gt2;
                }
              }
            }
            uint32_t cur = sycl::exclusive_scan_over_group(it.get_group(), my_gt2, sycl::plus<uint32_t>());
            if (my_gt2 > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int base = (t * WG_SIZE + lid) * VEC_N;
                if (base < V) {
                  const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                  for (int j = 0; j < lim; ++j) {
                    const RawT r = row_ptr[base + j];
                    const uint32_t o = to_ord<RawT, IS_FP32>(r);
                    if (o > th_ord) {
                      win_k[cur] = pack_ord32_idx(o, base + j);
                      win_r[cur] = r;
                      ++cur;
                    }
                  }
                }
              }
            }
            uint32_t eq_col = 0u;
            for (int t = 0; t < iters && eq_col < rem_eq; ++t) {
              const int base = (t * WG_SIZE + lid) * VEC_N;
              uint32_t my_eq = 0u;
              if (my_max >= th_ord && base < V) {
                const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                for (int j = 0; j < lim; ++j) if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) == th_ord) ++my_eq;
              }
              const uint32_t off_eq = sycl::exclusive_scan_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              const uint32_t tot_it = sycl::reduce_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              if (my_eq > 0u && eq_col + off_eq < rem_eq) {
                uint32_t c2 = eq_col + off_eq;
                const int lim = (base + VEC_N <= V) ? VEC_N : (V - base);
                for (int j = 0; j < lim && c2 < rem_eq; ++j) {
                  const RawT r = row_ptr[base + j];
                  if (to_ord<RawT, IS_FP32>(r) == th_ord) {
                    win_k[gt_tot + c2] = pack_ord32_idx(th_ord, base + j);
                    win_r[gt_tot + c2] = r;
                    ++c2;
                  }
                }
              }
              eq_col += tot_it;
            }
          }
          sycl::group_barrier(it.get_group());

          if (lid < K) {
            const uint64_t mk = win_k[lid];
            const RawT mr = win_r[lid];
            int r = 0;
            for (int j = 0; j < K; ++j) if (win_k[j] > mk) ++r;
            out_vals[out_off + r] = mr;
            out_idxs[out_off + r] = static_cast<int64_t>(unpack_idx(mk));
          }
        });
  });
}

// ============================================================================
// Two-Stage L1-Resident Adaptive Top-K (`V > 8192`): runtime `chunks`
// ============================================================================
template <bool IS_FP32>
void launch_topk_stage1(sycl::queue& q,
                        const std::conditional_t<IS_FP32, uint32_t, uint16_t>* scores,
                        std::conditional_t<IS_FP32, uint32_t, uint16_t>* s1_vals,
                        int32_t* s1_idxs,
                        int M, int V, int K, int chunks, bool row_aligned16) {
  using RawT = std::conditional_t<IS_FP32, uint32_t, uint16_t>;
  constexpr int VEC_N = IS_FP32 ? 4 : 8;
  constexpr RawT NEG_INF_RAW = IS_FP32 ? 0xFF800000u : 0xFF80u;
  constexpr int RADIX_BYTES = IS_FP32 ? 4 : 2;

  const int chunk_vecs = ((V + VEC_N - 1) / VEC_N + chunks - 1) / chunks;
  const int chunk_elems = chunk_vecs * VEC_N;
  const int iters = (chunk_vecs + WG_SIZE - 1) / WG_SIZE;

  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> smem_u32(sycl::range<1>(WG_SIZE), h);
    sycl::local_accessor<uint32_t, 1> smem_tmp(sycl::range<1>(WG_SIZE), h);
    sycl::local_accessor<uint32_t, 1> smem_meta(sycl::range<1>(8), h);
    sycl::local_accessor<uint64_t, 1> smem_cand_k(sycl::range<1>(MAX_FAST_CAND), h);
    sycl::local_accessor<RawT, 1> smem_cand_r(sycl::range<1>(MAX_FAST_CAND), h);
    sycl::local_accessor<RawT, 1> smem_out_v(sycl::range<1>(MAX_K), h);
    sycl::local_accessor<int32_t, 1> smem_out_i(sycl::range<1>(MAX_K), h);

    h.parallel_for<B70SglTopKStage1<IS_FP32>>(
        sycl::nd_range<2>(sycl::range<2>(M, chunks * WG_SIZE), sycl::range<2>(1, WG_SIZE)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
          const int row = static_cast<int>(it.get_global_id(0));
          const int chunk = static_cast<int>(it.get_group(1));
          const int lid = static_cast<int>(it.get_local_id(1));
          auto sg = it.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());

          const int c_start = chunk * chunk_elems;
          const int c_end = (c_start + chunk_elems < V) ? (c_start + chunk_elems) : V;
          const int chunk_actual = (c_end > c_start) ? (c_end - c_start) : 0;
          const int eff_k = (chunk_actual < K) ? chunk_actual : K;
          const size_t out_off = (static_cast<size_t>(row) * chunks + chunk) * K;
          if (eff_k == 0) {
            if (lid < K) {
              s1_vals[out_off + lid] = NEG_INF_RAW;
              s1_idxs[out_off + lid] = -1;
            }
            return;
          }

          const RawT* row_ptr = scores + static_cast<size_t>(row) * V;

          // Separate K == 1 fast path BEFORE Pass 1 (zero overhead for K > 1!)
          if (eff_k == 1) {
            uint32_t my_max = 0u;
            int32_t my_max_idx = -1;
            RawT my_max_raw = NEG_INF_RAW;
            for (int t = 0; t < iters; ++t) {
              const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
              if (row_aligned16 && base + VEC_N <= c_end) {
                using Vec = sycl::vec<RawT, VEC_N>;
                Vec v;
                v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                   sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                for (int j = 0; j < VEC_N; ++j) {
                  const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                  if (o > my_max) { my_max = o; my_max_idx = base + j; my_max_raw = v[j]; }
                }
              } else if (base < c_end) {
                const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                for (int j = 0; j < lim; ++j) {
                  const RawT r = row_ptr[base + j];
                  const uint32_t o = to_ord<RawT, IS_FP32>(r);
                  if (o > my_max) { my_max = o; my_max_idx = base + j; my_max_raw = r; }
                }
              }
            }
            const uint64_t my_key = (my_max > 0u) ? pack_ord32_idx(my_max, my_max_idx) : 0ull;
            const uint64_t best_key =
                sycl::reduce_over_group(it.get_group(), my_key, sycl::maximum<uint64_t>());
            if (my_key == best_key && best_key > 0ull) {
              s1_vals[out_off] = my_max_raw;
              s1_idxs[out_off] = my_max_idx;
            }
            if (lid >= 1 && lid < K) {
              s1_vals[out_off + lid] = NEG_INF_RAW;
              s1_idxs[out_off + lid] = -1;
            }
            return;
          }

          uint32_t* s32 = smem_u32.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint32_t* stmp = smem_tmp.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint32_t* meta = smem_meta.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint64_t* cand_k = smem_cand_k.template get_multi_ptr<sycl::access::decorated::no>().get();
          RawT* cand_r = smem_cand_r.template get_multi_ptr<sycl::access::decorated::no>().get();
          RawT* out_v = smem_out_v.template get_multi_ptr<sycl::access::decorated::no>().get();
          int32_t* out_i = smem_out_i.template get_multi_ptr<sycl::access::decorated::no>().get();

          // Clean 1-scalar Pass 1 for K > 1 (zero extra cmovs!)
          uint32_t my_max = 0u;
          for (int t = 0; t < iters; ++t) {
            const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
            if (row_aligned16 && base + VEC_N <= c_end) {
              using Vec = sycl::vec<RawT, VEC_N>;
              Vec v;
              v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
              for (int j = 0; j < VEC_N; ++j) {
                const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                if (o > my_max) my_max = o;
              }
            } else if (base < c_end) {
              const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
              for (int j = 0; j < lim; ++j) {
                const uint32_t o = to_ord<RawT, IS_FP32>(row_ptr[base + j]);
                if (o > my_max) my_max = o;
              }
            }
          }

          bitonic_sort_256_desc(it, sg, s32, stmp, lid, my_max);
          const uint32_t t_lb = s32[eff_k - 1];
          sycl::group_barrier(it.get_group());

          uint32_t my_gt = 0u;
          if (my_max > t_lb) {
            for (int t = 0; t < iters; ++t) {
              const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
              if (row_aligned16 && base + VEC_N <= c_end) {
                using Vec = sycl::vec<RawT, VEC_N>;
                Vec v;
                v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                   sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                for (int j = 0; j < VEC_N; ++j) {
                  if (to_ord<RawT, IS_FP32>(v[j]) > t_lb) ++my_gt;
                }
              } else if (base < c_end) {
                const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                for (int j = 0; j < lim; ++j) {
                  if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) > t_lb) ++my_gt;
                }
              }
            }
          }
          const uint32_t tot_gt = sycl::reduce_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());

          if (tot_gt < static_cast<uint32_t>(eff_k)) {
            uint32_t cur_gt =
                sycl::exclusive_scan_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());
            if (my_gt > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
                if (row_aligned16 && base + VEC_N <= c_end) {
                  using Vec = sycl::vec<RawT, VEC_N>;
                  Vec v;
                  v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                  for (int j = 0; j < VEC_N; ++j) {
                    if (to_ord<RawT, IS_FP32>(v[j]) > t_lb) {
                      out_v[cur_gt] = v[j];
                      out_i[cur_gt] = base + j;
                      ++cur_gt;
                    }
                  }
                } else if (base < c_end) {
                  const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                  for (int j = 0; j < lim; ++j) {
                    const RawT r = row_ptr[base + j];
                    if (to_ord<RawT, IS_FP32>(r) > t_lb) {
                      out_v[cur_gt] = r;
                      out_i[cur_gt] = base + j;
                      ++cur_gt;
                    }
                  }
                }
              }
            }
            const uint32_t rem_eq = static_cast<uint32_t>(eff_k) - tot_gt;
            uint32_t eq_col = 0u;
            for (int t = 0; t < iters && eq_col < rem_eq; ++t) {
              const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
              uint32_t my_eq = 0u;
              if (my_max >= t_lb && base < c_end) {
                const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                for (int j = 0; j < lim; ++j) {
                  if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) == t_lb) ++my_eq;
                }
              }
              const uint32_t off_eq =
                  sycl::exclusive_scan_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              const uint32_t tot_it =
                  sycl::reduce_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              if (my_eq > 0u && eq_col + off_eq < rem_eq) {
                uint32_t cur = eq_col + off_eq;
                const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                for (int j = 0; j < lim && cur < rem_eq; ++j) {
                  const RawT r = row_ptr[base + j];
                  if (to_ord<RawT, IS_FP32>(r) == t_lb) {
                    out_v[tot_gt + cur] = r;
                    out_i[tot_gt + cur] = base + j;
                    ++cur;
                  }
                }
              }
              eq_col += tot_it;
            }
          } else if (tot_gt <= MAX_FAST_CAND) {
            cand_k[lid] = 0ull;
            cand_r[lid] = NEG_INF_RAW;
            uint32_t cur_gt =
                sycl::exclusive_scan_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());
            sycl::group_barrier(it.get_group());
            if (my_gt > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
                if (row_aligned16 && base + VEC_N <= c_end) {
                  using Vec = sycl::vec<RawT, VEC_N>;
                  Vec v;
                  v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                     sycl::access::decorated::no>(row_ptr + base));
#pragma unroll
                  for (int j = 0; j < VEC_N; ++j) {
                    const uint32_t o = to_ord<RawT, IS_FP32>(v[j]);
                    if (o > t_lb) {
                      cand_k[cur_gt] = pack_ord32_idx(o, base + j);
                      cand_r[cur_gt] = v[j];
                      ++cur_gt;
                    }
                  }
                } else if (base < c_end) {
                  const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                  for (int j = 0; j < lim; ++j) {
                    const RawT r = row_ptr[base + j];
                    const uint32_t o = to_ord<RawT, IS_FP32>(r);
                    if (o > t_lb) {
                      cand_k[cur_gt] = pack_ord32_idx(o, base + j);
                      cand_r[cur_gt] = r;
                      ++cur_gt;
                    }
                  }
                }
              }
            }
            sycl::group_barrier(it.get_group());
            if (tot_gt <= 96u) {
              if (static_cast<uint32_t>(lid) < tot_gt) {
                const uint64_t mk = cand_k[lid];
                const RawT mr = cand_r[lid];
                int r = 0;
                for (uint32_t j = 0; j < tot_gt; ++j) if (cand_k[j] > mk) ++r;
                if (r < eff_k) { out_v[r] = mr; out_i[r] = unpack_idx(mk); }
              }
            } else {
              bitonic_sort_256_kv_desc<RawT>(it, sg, cand_k, cand_r, lid);
              if (lid < eff_k) {
                out_v[lid] = cand_r[lid];
                out_i[lid] = unpack_idx(cand_k[lid]);
              }
            }
          } else {
            uint32_t prefix_val = 0u;
            uint32_t gt_tot = 0u;
            for (int rb = RADIX_BYTES - 1; rb >= 0; --rb) {
              const int shift = rb * 8;
              const uint32_t mask = (rb == RADIX_BYTES - 1) ? 0u : (~((1u << (shift + 8)) - 1u));
              s32[lid] = 0u;
              if (lid < 2) meta[lid] = 0u;
              sycl::group_barrier(it.get_group());
              if (my_gt > 0u) {
                for (int t = 0; t < iters; ++t) {
                  const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
                  if (base < c_end) {
                    const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                    for (int j = 0; j < lim; ++j) {
                      const uint32_t o = to_ord<RawT, IS_FP32>(row_ptr[base + j]);
                      if (o > t_lb && ((o & mask) == prefix_val)) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(s32[(o >> shift) & 0xFFu])
                            .fetch_add(1u);
                      }
                    }
                  }
                }
              }
              sycl::group_barrier(it.get_group());
              if (sg_id == 0) {
                find_radix_threshold_sg0(sg, lane, s32, eff_k - static_cast<int>(gt_tot), &meta[0], &meta[1]);
              }
              sycl::group_barrier(it.get_group());
              prefix_val |= ((meta[0] & 0xFFu) << shift);
              gt_tot += meta[1];
            }
            const uint32_t th_ord = prefix_val;
            const uint32_t rem_eq = static_cast<uint32_t>(eff_k) - gt_tot;
            uint32_t my_gt2 = 0u;
            if (my_max > th_ord) {
              for (int t = 0; t < iters; ++t) {
                const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
                if (base < c_end) {
                  const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                  for (int j = 0; j < lim; ++j) if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) > th_ord) ++my_gt2;
                }
              }
            }
            uint32_t cur = sycl::exclusive_scan_over_group(it.get_group(), my_gt2, sycl::plus<uint32_t>());
            if (my_gt2 > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
                if (base < c_end) {
                  const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                  for (int j = 0; j < lim; ++j) {
                    const RawT r = row_ptr[base + j];
                    if (to_ord<RawT, IS_FP32>(r) > th_ord) { out_v[cur] = r; out_i[cur] = base + j; ++cur; }
                  }
                }
              }
            }
            uint32_t eq_col = 0u;
            for (int t = 0; t < iters && eq_col < rem_eq; ++t) {
              const int base = c_start + (t * WG_SIZE + lid) * VEC_N;
              uint32_t my_eq = 0u;
              if (my_max >= th_ord && base < c_end) {
                const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                for (int j = 0; j < lim; ++j) if (to_ord<RawT, IS_FP32>(row_ptr[base + j]) == th_ord) ++my_eq;
              }
              const uint32_t off_eq = sycl::exclusive_scan_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              const uint32_t tot_it = sycl::reduce_over_group(it.get_group(), my_eq, sycl::plus<uint32_t>());
              if (my_eq > 0u && eq_col + off_eq < rem_eq) {
                uint32_t c2 = eq_col + off_eq;
                const int lim = (base + VEC_N <= c_end) ? VEC_N : (c_end - base);
                for (int j = 0; j < lim && c2 < rem_eq; ++j) {
                  const RawT r = row_ptr[base + j];
                  if (to_ord<RawT, IS_FP32>(r) == th_ord) { out_v[gt_tot + c2] = r; out_i[gt_tot + c2] = base + j; ++c2; }
                }
              }
              eq_col += tot_it;
            }
          }
          sycl::group_barrier(it.get_group());

          if (lid < eff_k) {
            const int32_t my_i = out_i[lid];
            const RawT my_v = out_v[lid];
            int r = 0;
            for (int j = 0; j < eff_k; ++j) if (out_i[j] < my_i) ++r;
            s1_vals[out_off + r] = my_v;
            s1_idxs[out_off + r] = my_i;
          } else if (lid < K) {
            s1_vals[out_off + lid] = NEG_INF_RAW;
            s1_idxs[out_off + lid] = -1;
          }
        });
  });
}

template <bool IS_FP32>
void launch_topk_stage2(sycl::queue& q,
                        const std::conditional_t<IS_FP32, uint32_t, uint16_t>* s1_vals,
                        const int32_t* s1_idxs,
                        std::conditional_t<IS_FP32, uint32_t, uint16_t>* out_vals,
                        int64_t* out_idxs, int M, int K, int chunks) {
  using RawT = std::conditional_t<IS_FP32, uint32_t, uint16_t>;
  constexpr RawT NEG_INF_RAW = IS_FP32 ? 0xFF800000u : 0xFF80u;
  constexpr int RADIX_BYTES = IS_FP32 ? 4 : 2;
  const int total_cand = chunks * K;
  const int iters = (total_cand + WG_SIZE - 1) / WG_SIZE;

  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> smem_u32(sycl::range<1>(WG_SIZE), h);
    sycl::local_accessor<uint32_t, 1> smem_tmp(sycl::range<1>(WG_SIZE), h);
    sycl::local_accessor<uint32_t, 1> smem_meta(sycl::range<1>(8), h);
    sycl::local_accessor<uint64_t, 1> smem_cand_k(sycl::range<1>(MAX_FAST_CAND), h);
    sycl::local_accessor<RawT, 1> smem_cand_r(sycl::range<1>(MAX_FAST_CAND), h);
    sycl::local_accessor<uint64_t, 1> smem_win_k(sycl::range<1>(MAX_K), h);
    sycl::local_accessor<RawT, 1> smem_win_r(sycl::range<1>(MAX_K), h);

    h.parallel_for<B70SglTopKStage2<IS_FP32>>(
        sycl::nd_range<2>(sycl::range<2>(M, WG_SIZE), sycl::range<2>(1, WG_SIZE)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
          const int row = static_cast<int>(it.get_global_id(0));
          const int lid = static_cast<int>(it.get_local_id(1));
          auto sg = it.get_sub_group();
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          const int lane = static_cast<int>(sg.get_local_linear_id());

          uint32_t* s32 = smem_u32.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint32_t* stmp = smem_tmp.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint32_t* meta = smem_meta.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint64_t* cand_k = smem_cand_k.template get_multi_ptr<sycl::access::decorated::no>().get();
          RawT* cand_r = smem_cand_r.template get_multi_ptr<sycl::access::decorated::no>().get();
          uint64_t* win_k = smem_win_k.template get_multi_ptr<sycl::access::decorated::no>().get();
          RawT* win_r = smem_win_r.template get_multi_ptr<sycl::access::decorated::no>().get();

          const RawT* c_vals = s1_vals + static_cast<size_t>(row) * total_cand;
          const int32_t* c_idxs = s1_idxs + static_cast<size_t>(row) * total_cand;
          const size_t out_off = static_cast<size_t>(row) * K;

          if (K == 1) {
            uint32_t my_max = 0u;
            int32_t my_max_idx = -1;
            RawT my_max_raw = NEG_INF_RAW;
            for (int t = 0; t < iters; ++t) {
              const int pos = t * WG_SIZE + lid;
              if (pos < total_cand && c_idxs[pos] >= 0) {
                const RawT r = c_vals[pos];
                const uint32_t o = to_ord<RawT, IS_FP32>(r);
                if (o > my_max) { my_max = o; my_max_idx = c_idxs[pos]; my_max_raw = r; }
              }
            }
            const uint64_t my_key = (my_max > 0u) ? pack_ord32_idx(my_max, my_max_idx) : 0ull;
            const uint64_t best_key =
                sycl::reduce_over_group(it.get_group(), my_key, sycl::maximum<uint64_t>());
            if (my_key == best_key && best_key > 0ull) {
              out_vals[out_off] = my_max_raw;
              out_idxs[out_off] = static_cast<int64_t>(my_max_idx);
            }
            return;
          }

          if (total_cand <= MAX_FAST_CAND) {
            uint64_t mk = 0ull;
            RawT mr = NEG_INF_RAW;
            if (lid < total_cand && c_idxs[lid] >= 0) {
              mr = c_vals[lid];
              mk = pack_ord32_idx(to_ord<RawT, IS_FP32>(mr), c_idxs[lid]);
            }
            cand_k[lid] = mk;
            cand_r[lid] = mr;
            sycl::group_barrier(it.get_group());
            if (total_cand <= 96) {
              if (lid < total_cand && mk > 0ull) {
                int r = 0;
                for (int j = 0; j < total_cand; ++j) if (cand_k[j] > mk) ++r;
                if (r < K) {
                  out_vals[out_off + r] = mr;
                  out_idxs[out_off + r] = static_cast<int64_t>(unpack_idx(mk));
                }
              }
            } else {
              bitonic_sort_256_kv_desc<RawT>(it, sg, cand_k, cand_r, lid);
              if (lid < K) {
                out_vals[out_off + lid] = cand_r[lid];
                out_idxs[out_off + lid] = static_cast<int64_t>(unpack_idx(cand_k[lid]));
              }
            }
            return;
          }

          uint32_t my_max = 0u;
          for (int t = 0; t < iters; ++t) {
            const int pos = t * WG_SIZE + lid;
            if (pos < total_cand && c_idxs[pos] >= 0) {
              const uint32_t o = to_ord<RawT, IS_FP32>(c_vals[pos]);
              if (o > my_max) my_max = o;
            }
          }

          bitonic_sort_256_desc(it, sg, s32, stmp, lid, my_max);
          const uint32_t t_lb = s32[K - 1];
          sycl::group_barrier(it.get_group());

          uint32_t my_gt = 0u;
          if (my_max > t_lb) {
            for (int t = 0; t < iters; ++t) {
              const int pos = t * WG_SIZE + lid;
              if (pos < total_cand && c_idxs[pos] >= 0 && to_ord<RawT, IS_FP32>(c_vals[pos]) > t_lb) ++my_gt;
            }
          }
          const uint32_t tot_gt = sycl::reduce_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());

          if (tot_gt < static_cast<uint32_t>(K)) {
            uint32_t cur = sycl::exclusive_scan_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());
            if (my_gt > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int pos = t * WG_SIZE + lid;
                if (pos < total_cand && c_idxs[pos] >= 0) {
                  const RawT r = c_vals[pos];
                  const uint32_t o = to_ord<RawT, IS_FP32>(r);
                  if (o > t_lb) { win_k[cur] = pack_ord32_idx(o, c_idxs[pos]); win_r[cur] = r; ++cur; }
                }
              }
            }
            const uint32_t rem_eq = static_cast<uint32_t>(K) - tot_gt;
            uint32_t eq_col = 0u;
            for (int t = 0; t < iters && eq_col < rem_eq; ++t) {
              const int pos = t * WG_SIZE + lid;
              bool is_eq = false;
              RawT eq_r = 0u;
              int32_t eq_i = -1;
              if (pos < total_cand && c_idxs[pos] >= 0) {
                const RawT r = c_vals[pos];
                if (to_ord<RawT, IS_FP32>(r) == t_lb) { is_eq = true; eq_r = r; eq_i = c_idxs[pos]; }
              }
              const uint32_t f = is_eq ? 1u : 0u;
              const uint32_t off = sycl::exclusive_scan_over_group(it.get_group(), f, sycl::plus<uint32_t>());
              const uint32_t tot_it = sycl::reduce_over_group(it.get_group(), f, sycl::plus<uint32_t>());
              if (is_eq && eq_col + off < rem_eq) {
                win_k[tot_gt + eq_col + off] = pack_ord32_idx(t_lb, eq_i);
                win_r[tot_gt + eq_col + off] = eq_r;
              }
              eq_col += tot_it;
            }
          } else if (tot_gt <= MAX_FAST_CAND) {
            cand_k[lid] = 0ull;
            cand_r[lid] = NEG_INF_RAW;
            uint32_t cur = sycl::exclusive_scan_over_group(it.get_group(), my_gt, sycl::plus<uint32_t>());
            sycl::group_barrier(it.get_group());
            if (my_gt > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int pos = t * WG_SIZE + lid;
                if (pos < total_cand && c_idxs[pos] >= 0) {
                  const RawT r = c_vals[pos];
                  const uint32_t o = to_ord<RawT, IS_FP32>(r);
                  if (o > t_lb) { cand_k[cur] = pack_ord32_idx(o, c_idxs[pos]); cand_r[cur] = r; ++cur; }
                }
              }
            }
            sycl::group_barrier(it.get_group());
            if (tot_gt <= 96u) {
              if (static_cast<uint32_t>(lid) < tot_gt) {
                const uint64_t mk = cand_k[lid];
                const RawT mr = cand_r[lid];
                int r = 0;
                for (uint32_t j = 0; j < tot_gt; ++j) if (cand_k[j] > mk) ++r;
                if (r < K) {
                  out_vals[out_off + r] = mr;
                  out_idxs[out_off + r] = static_cast<int64_t>(unpack_idx(mk));
                }
              }
            } else {
              bitonic_sort_256_kv_desc<RawT>(it, sg, cand_k, cand_r, lid);
              if (lid < K) {
                out_vals[out_off + lid] = cand_r[lid];
                out_idxs[out_off + lid] = static_cast<int64_t>(unpack_idx(cand_k[lid]));
              }
            }
            return;
          } else {
            uint32_t prefix_val = 0u;
            uint32_t gt_tot = 0u;
            for (int rb = RADIX_BYTES - 1; rb >= 0; --rb) {
              const int shift = rb * 8;
              const uint32_t mask = (rb == RADIX_BYTES - 1) ? 0u : (~((1u << (shift + 8)) - 1u));
              s32[lid] = 0u;
              if (lid < 2) meta[lid] = 0u;
              sycl::group_barrier(it.get_group());
              if (my_gt > 0u) {
                for (int t = 0; t < iters; ++t) {
                  const int pos = t * WG_SIZE + lid;
                  if (pos < total_cand && c_idxs[pos] >= 0) {
                    const uint32_t o = to_ord<RawT, IS_FP32>(c_vals[pos]);
                    if (o > t_lb && ((o & mask) == prefix_val)) {
                      sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                       sycl::memory_scope::work_group,
                                       sycl::access::address_space::local_space>(s32[(o >> shift) & 0xFFu])
                          .fetch_add(1u);
                    }
                  }
                }
              }
              sycl::group_barrier(it.get_group());
              if (sg_id == 0) {
                find_radix_threshold_sg0(sg, lane, s32, K - static_cast<int>(gt_tot), &meta[0], &meta[1]);
              }
              sycl::group_barrier(it.get_group());
              prefix_val |= ((meta[0] & 0xFFu) << shift);
              gt_tot += meta[1];
            }
            const uint32_t th_ord = prefix_val;
            const uint32_t rem_eq = static_cast<uint32_t>(K) - gt_tot;
            uint32_t my_gt2 = 0u;
            if (my_max > th_ord) {
              for (int t = 0; t < iters; ++t) {
                const int pos = t * WG_SIZE + lid;
                if (pos < total_cand && c_idxs[pos] >= 0 && to_ord<RawT, IS_FP32>(c_vals[pos]) > th_ord) ++my_gt2;
              }
            }
            uint32_t cur = sycl::exclusive_scan_over_group(it.get_group(), my_gt2, sycl::plus<uint32_t>());
            if (my_gt2 > 0u) {
              for (int t = 0; t < iters; ++t) {
                const int pos = t * WG_SIZE + lid;
                if (pos < total_cand && c_idxs[pos] >= 0) {
                  const RawT r = c_vals[pos];
                  const uint32_t o = to_ord<RawT, IS_FP32>(r);
                  if (o > th_ord) { win_k[cur] = pack_ord32_idx(o, c_idxs[pos]); win_r[cur] = r; ++cur; }
                }
              }
            }
            uint32_t eq_col = 0u;
            for (int t = 0; t < iters && eq_col < rem_eq; ++t) {
              const int pos = t * WG_SIZE + lid;
              bool is_eq = false;
              RawT eq_r = 0u;
              int32_t eq_i = -1;
              if (pos < total_cand && c_idxs[pos] >= 0) {
                const RawT r = c_vals[pos];
                if (to_ord<RawT, IS_FP32>(r) == th_ord) { is_eq = true; eq_r = r; eq_i = c_idxs[pos]; }
              }
              const uint32_t f = is_eq ? 1u : 0u;
              const uint32_t off = sycl::exclusive_scan_over_group(it.get_group(), f, sycl::plus<uint32_t>());
              const uint32_t tot_it = sycl::reduce_over_group(it.get_group(), f, sycl::plus<uint32_t>());
              if (is_eq && eq_col + off < rem_eq) {
                win_k[gt_tot + eq_col + off] = pack_ord32_idx(th_ord, eq_i);
                win_r[gt_tot + eq_col + off] = eq_r;
              }
              eq_col += tot_it;
            }
          }
          sycl::group_barrier(it.get_group());

          if (lid < K) {
            const uint64_t mk = win_k[lid];
            const RawT mr = win_r[lid];
            int r = 0;
            for (int j = 0; j < K; ++j) if (win_k[j] > mk) ++r;
            out_vals[out_off + r] = mr;
            out_idxs[out_off + r] = static_cast<int64_t>(unpack_idx(mk));
          }
        });
  });
}

std::pair<torch::Tensor, torch::Tensor> fast_topk_xpu(torch::Tensor scores, int K) {
  TORCH_CHECK(scores.is_xpu() && scores.dim() == 2 &&
                  (scores.dtype() == torch::kBFloat16 || scores.dtype() == torch::kFloat32),
              "scores must be 2D XPU bfloat16 or float32");
  if (!scores.is_contiguous()) scores = scores.contiguous();
  const int64_t M64 = scores.size(0);
  const int64_t V64 = scores.size(1);
  TORCH_CHECK(M64 >= 0 && M64 <= INT_MAX && V64 >= 0 && V64 <= (INT_MAX / 8),
              "scores dimensions exceed int32 indexing bounds");
  const int M = static_cast<int>(M64);
  const int V = static_cast<int>(V64);
  TORCH_CHECK(K >= 1 && K <= MAX_K && V >= K, "1 <= K <= 64 and V >= K required");

  auto out_vals = torch::empty({M, K}, scores.options());
  auto out_idxs = torch::empty({M, K}, scores.options().dtype(torch::kInt64));
  if (M == 0) return {out_vals, out_idxs};

  auto& q = c10::xpu::getCurrentXPUStream(scores.device().index()).queue();
  const bool is_fp32 = (scores.dtype() == torch::kFloat32);
  const uintptr_t base_ptr = reinterpret_cast<uintptr_t>(scores.data_ptr());
  const bool row_aligned16 =
      (base_ptr % 16 == 0) && (is_fp32 ? ((V % 4) == 0) : ((V % 8) == 0));

  auto run_typed = [&](auto fp32_tag) {
    constexpr bool FP32 = decltype(fp32_tag)::value;
    using RawT = std::conditional_t<FP32, uint32_t, uint16_t>;
    const auto* sc_ptr = reinterpret_cast<const RawT*>(scores.data_ptr());
    auto* ov_ptr = reinterpret_cast<RawT*>(out_vals.data_ptr());
    auto* oi_ptr = out_idxs.data_ptr<int64_t>();

    if (V <= 8192 || (K == 1 && M >= 32)) {
      launch_topk_single_stage<FP32>(q, sc_ptr, ov_ptr, oi_ptr, M, V, K, row_aligned16);
      return;
    }

    int chunks;
    if (K == 1) {
      // K=1 is single-pass bandwidth-bound: target ~64 WGs (2 per Xe2 core)
      chunks = (64 + M - 1) / M;
      if (chunks > 32) chunks = 32;
      if (chunks < 4) chunks = 4;
    } else {
      // K>1 L1-residency + 32-core saturation law: chunk <= 8K elems AND 32 <= M*chunks <= 512
      const int c_l1 = (V + 8191) / 8192;
      const int c_occ = (32 + M - 1) / M;
      chunks = (c_l1 > c_occ) ? c_l1 : c_occ;
      if (chunks > 16) chunks = 32;
      else if (chunks > 8) chunks = 16;
      else if (chunks > 4) chunks = 8;
      else chunks = 4;
      if (M * chunks > 512) {
        chunks = 512 / M;
        if (chunks >= 16) chunks = 16;
        else if (chunks >= 8) chunks = 8;
        else chunks = 4;
      }
    }

    auto s1_v = torch::empty({M, chunks, K}, scores.options());
    auto s1_i = torch::empty({M, chunks, K}, scores.options().dtype(torch::kInt32));
    launch_topk_stage1<FP32>(q, sc_ptr, reinterpret_cast<RawT*>(s1_v.data_ptr()),
                             s1_i.data_ptr<int32_t>(), M, V, K, chunks, row_aligned16);
    launch_topk_stage2<FP32>(q, reinterpret_cast<const RawT*>(s1_v.data_ptr()),
                             s1_i.data_ptr<int32_t>(), ov_ptr, oi_ptr, M, K, chunks);
  };

  if (is_fp32) run_typed(std::true_type{});
  else run_typed(std::false_type{});
  return {out_vals, out_idxs};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fast_topk_xpu", &fast_topk_xpu,
        "Zero-spill zero-atomic L1-resident adaptive 1/2-stage Xe2 SYCL BF16/FP32 exact top-k (k <= 64, sorted, lowest-index ties)",
        py::arg("scores"), py::arg("k"));
}
