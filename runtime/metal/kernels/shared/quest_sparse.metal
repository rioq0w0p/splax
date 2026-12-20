#include "metal/abi/QuestSparse.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_nvfp4.h"
#include <metal_stdlib>

using namespace metal;

// 64-bit hash of SplashKvPage into a 4-way set index [0, SPLASH_QUEST_CACHE_SETS).
inline uint splash_quest_hash_set(SplashKvPage page) {
  ulong h = page;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return uint(h) & SPLASH_QUEST_CACHE_SET_MASK;
}

inline uint splash_quest_hash_way(SplashKvPage page) {
  ulong h = page ^ (page >> 17);
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return uint(h) & (SPLASH_QUEST_CACHE_WAYS - 1u);
}

// Ordered uint32 key for IEEE 754 float (preserves total order of finite floats).
inline uint splash_quest_float_key(float v) {
  const uint bits = as_type<uint>(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

// Reads one float key value K[token, d] from a page slab for KVHeads=2, HeadDim=128.
template <typename CacheElement>
inline float splash_quest_read_key(SplashKvPageTensors<CacheElement> tensors, uint token, uint d) {
  constexpr uint D = SPLASH_QUEST_HEAD_DIM;
  if constexpr (is_same<CacheElement, SplashKvNvfp4>::value) {
    constexpr uint ScaleBlock = SplashKvFormat<SplashKvNvfp4>::ScaleBlock;
    const uint byte_idx = token * (D / 2) + (d >> 1);
    const uint packed = tensors.keys[byte_idx];
    const uint nibble = (d & 1u) ? (packed >> 4) : (packed & 0xFu);
    const uint scale_byte = tensors.key_scales[token * (D / ScaleBlock) + (d / ScaleBlock)];
    if (scale_byte == SplashNvfp4NanScale)
      return 0.0f;
    const float scaled = splash_nvfp4_scaled_of(scale_byte);
    const float mag = float(as_type<half>(ushort((nibble & 7u) << 9))) * scaled;
    return (nibble & 8u) ? -mag : mag;
  } else if constexpr (is_same<CacheElement, int8_t>::value) {
    return float(tensors.keys[token * D + d]) * tensors.key_scales[token];
  } else {
    return float(tensors.keys[token * D + d]);
  }
}

// Summarizes newly completed 32-token pages [page_begin, page_end) into the
// 4-way set-associative GPU summary cache.
// Grid: (max_build_pages, 1, sequences), Threads: (256, 1, 1).
// Threads 0..127 handle KV head 0; threads 128..255 handle KV head 1.
template <typename CacheElement>
inline void splash_quest_build_impl(device SplashQuestPageSlot *cache, constant SplashQuestBuildParams &params,
                                    constant ulong *page_tables, uint3 group, uint thread_index,
                                    threadgroup float (*sg_max)[4], threadgroup uint &chosen_way) {
  const uint s = group.z;
  if (s >= params.sequences)
    return;
  const uint page = params.sequence[s].page_begin + group.x;
  if (page >= params.sequence[s].page_end)
    return;
  device const SplashKvPage *page_table = reinterpret_cast<device const SplashKvPage *>(page_tables[s]);
  const SplashKvPage page_entry = page_table[page];
  if (page_entry == SPLASH_KV_PAGE_ABSENT)
    return;

  const uint kv_head = thread_index / SPLASH_QUEST_HEAD_DIM;
  const uint d = thread_index % SPLASH_QUEST_HEAD_DIM;
  const uint sg = d / 32;
  const uint lane = d % 32;

  const SplashKvAddressing<SPLASH_QUEST_KV_HEADS, SPLASH_QUEST_HEAD_DIM, CacheElement> addressing(params.kv, kv_head);
  const SplashKvPageTensors<CacheElement> tensors = addressing.page(page_entry);

  float mn = INFINITY;
  float mx = -INFINITY;
  for (uint t = 0; t < SplashKvPageTokens; ++t) {
    const float v = splash_quest_read_key<CacheElement>(tensors, t, d);
    mn = min(mn, v);
    mx = max(mx, v);
  }
  float amax = max(abs(mn), abs(mx));
  amax = simd_max(amax);

  if (lane == 0)
    sg_max[kv_head][sg] = amax;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float head_amax = sg_max[kv_head][0];
  head_amax = max(head_amax, sg_max[kv_head][1]);
  head_amax = max(head_amax, sg_max[kv_head][2]);
  head_amax = max(head_amax, sg_max[kv_head][3]);

  const float scale = max(head_amax * (1.0f / 127.0f), 1e-12f);
  const float inv = 1.0f / scale;
  const int qmin = clamp(int(floor(mn * inv)), -127, 127);
  const int qmax = clamp(int(ceil(mx * inv)), -127, 127);

  // Pick existing way if already cached, else an empty way, else hash_way.
  const ulong layer_base = ulong(params.layer_slot) * SPLASH_QUEST_CACHE_SLOTS;
  const uint set_base = splash_quest_hash_set(page_entry) * SPLASH_QUEST_CACHE_WAYS;
  if (thread_index == 0) {
    uint way = SPLASH_QUEST_CACHE_WAYS;
    uint empty_way = SPLASH_QUEST_CACHE_WAYS;
    for (uint w = 0; w < SPLASH_QUEST_CACHE_WAYS; ++w) {
      const uint64_t t = cache[layer_base + set_base + w].tag;
      if (t == page_entry) {
        way = w;
        break;
      }
      if (t == 0 && empty_way == SPLASH_QUEST_CACHE_WAYS)
        empty_way = w;
    }
    if (way == SPLASH_QUEST_CACHE_WAYS)
      way = (empty_way < SPLASH_QUEST_CACHE_WAYS) ? empty_way : splash_quest_hash_way(page_entry);
    chosen_way = way;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device SplashQuestPageSlot &slot = cache[layer_base + set_base + chosen_way];
  if (d == 0)
    slot.heads[kv_head].scale = scale;
  slot.heads[kv_head].k_min[d] = int8_t(qmin);
  slot.heads[kv_head].k_max[d] = int8_t(qmax);
  threadgroup_barrier(mem_flags::mem_device);
  if (thread_index == 0)
    slot.tag = page_entry;
}

#define QUEST_BUILD_KERNEL(Name, CacheElement)                                                               \
  kernel void Name(device SplashQuestPageSlot *cache [[buffer(0)]],                                          \
                   constant SplashQuestBuildParams &params [[buffer(1)]],                                    \
                   constant ulong *page_tables [[buffer(2)]],                                                \
                   uint3 group [[threadgroup_position_in_grid]],                                             \
                   uint thread_index [[thread_index_in_threadgroup]]) {                                      \
    threadgroup float sg_max[SPLASH_QUEST_KV_HEADS][4];                                                      \
    threadgroup uint chosen_way;                                                                             \
    splash_quest_build_impl<CacheElement>(cache, params, page_tables, group, thread_index, sg_max,           \
                                          chosen_way);                                                       \
  }
QUEST_BUILD_KERNEL(quest_build_summary_nvfp4_kv2_d128, SplashKvNvfp4)
QUEST_BUILD_KERNEL(quest_build_summary_q8_kv2_d128, int8_t)
QUEST_BUILD_KERNEL(quest_build_summary_bf16_kv2_d128, bfloat)
#undef QUEST_BUILD_KERNEL

// Scores middle pages [SPLASH_QUEST_SINK_PAGES, total_pages - tail_pages) for each
// (sequence, kv_head) using exact Quest upper bound over up to 4 unit-normalized
// point query vectors per GQA head.
// Grid: (ceil(max_mid_pages / 4), 2, sequences), Threads: (128, 1, 1).
// Each of the 4 simdgroups (32 lanes) scores 1 page; each lane owns 4 dimensions.
template <typename CacheElement>
inline void splash_quest_score_impl(device const bfloat *queries, device const SplashLaneRows *layout,
                                    device SplashQuestPageSlot *cache, device float *scores,
                                    constant SplashQuestSelectParams &params, constant ulong *page_tables,
                                    uint3 group, uint thread_index, uint lane, uint sg,
                                    threadgroup bfloat (*q_sram)[SPLASH_QUEST_QUERY_GROUP * SPLASH_QUEST_HEAD_DIM]) {
  constexpr uint D = SPLASH_QUEST_HEAD_DIM;
  constexpr uint G = SPLASH_QUEST_QUERY_GROUP;
  (void)thread_index;
  const uint s = group.z;
  const uint kv_head = group.y;
  if (s >= params.sequences || kv_head >= SPLASH_QUEST_KV_HEADS)
    return;
  constant SplashQuestSelectSequence &seq = params.sequence[s];
  if (seq.budget == 0)
    return;

  const uint seq_rows = min(layout[s].rows, seq.row_bound);
  if (seq_rows == 0)
    return;
  const uint total_pages = (seq.committed_tokens + seq_rows + SplashKvPageTokens - 1u) / SplashKvPageTokens;
  if (total_pages <= seq.budget || seq.budget <= SPLASH_QUEST_SINK_PAGES + seq.tail_pages)
    return;
  const uint mid_begin = SPLASH_QUEST_SINK_PAGES;
  const uint mid_end = total_pages - seq.tail_pages;

  // Cooperatively build up to 4 unit-normalized point query vectors per head in SRAM:
  //   Decode: 1 vector when seq_rows == 1, else 4 evenly-spaced rows across the verify tree.
  //   Prefill: last token (row seq_rows - 1) + 3 window means covering the last 128 tokens
  //            ([end-32, end), [end-64, end-32), [end-128, end-64)) so multi-sentence
  //            questions followed by formatting instructions / template tokens are fully covered.
  // Point vectors preserve query sign/direction, and per-head unit L2 normalization
  // prevents high-norm heads from drowning out needle-retrieval heads in the 16-head GQA group.
  const ulong q_base = (ulong(seq.stage_row) + ulong(kv_head) * seq.chunk_stride) * G * D;
  const uint d0 = lane * 4u;
  const uint num_q = (!params.is_prefill && seq_rows == 1u) ? 1u : 4u;
  uint win_begin[4];
  uint win_end[4];
  if (params.is_prefill) {
    win_begin[0] = seq_rows - 1u;
    win_end[0] = seq_rows;
    win_end[1] = seq_rows;
    win_begin[1] = seq_rows > 32u ? (seq_rows - 32u) : 0u;
    win_end[2] = seq_rows > 32u ? (seq_rows - 32u) : seq_rows;
    win_begin[2] = seq_rows > 64u ? (seq_rows - 64u) : 0u;
    win_end[3] = seq_rows > 64u ? (seq_rows - 64u) : seq_rows;
    win_begin[3] = seq_rows > 128u ? (seq_rows - 128u) : 0u;
  } else {
    win_begin[0] = 0u;
    win_end[0] = 1u;
    win_begin[1] = seq_rows / 3u;
    win_end[1] = win_begin[1] + 1u;
    win_begin[2] = (2u * seq_rows) / 3u;
    win_end[2] = win_begin[2] + 1u;
    win_begin[3] = seq_rows - 1u;
    win_end[3] = seq_rows;
  }
  for (uint g = sg; g < G; g += 4u) {
    for (uint qi = 0; qi < num_q; ++qi) {
      const uint rb = win_begin[qi];
      const uint re = win_end[qi];
      float4 qv(0.0f);
      for (uint r = rb; r < re; ++r) {
        qv += float4(*reinterpret_cast<device const bfloat4 *>(
            queries + q_base + (ulong(r) * G + g) * D + d0));
      }
      qv *= (1.0f / float(max(1u, re - rb)));
      const float q_inv = rsqrt(max(simd_sum(dot(qv, qv)), 1e-12f));
      *reinterpret_cast<threadgroup bfloat4 *>(q_sram[qi] + g * D + d0) = bfloat4(qv * q_inv);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint mid_idx = group.x * 4u + sg;
  const uint page = mid_begin + mid_idx;
  if (page >= mid_end)
    return;

  device const SplashKvPage *page_table = reinterpret_cast<device const SplashKvPage *>(page_tables[s]);
  const SplashKvPage page_entry = page_table[page];
  if (page_entry == SPLASH_KV_PAGE_ABSENT) {
    if (lane == 0)
      scores[(ulong(s) * SPLASH_QUEST_KV_HEADS + kv_head) * params.score_stride + mid_idx] = -INFINITY;
    return;
  }

  // Look up [k_min, k_max] in the 4-way set-associative cache.
  const ulong layer_base = ulong(params.layer_slot) * SPLASH_QUEST_CACHE_SLOTS;
  const uint set_base = splash_quest_hash_set(page_entry) * SPLASH_QUEST_CACHE_WAYS;
  uint hit_way = SPLASH_QUEST_CACHE_WAYS;
  for (uint w = 0; w < SPLASH_QUEST_CACHE_WAYS; ++w) {
    if (cache[layer_base + set_base + w].tag == page_entry) {
      hit_way = w;
      break;
    }
  }

  float4 kmin4, kmax4;
  float k_scale = 1.0f;
  if (hit_way < SPLASH_QUEST_CACHE_WAYS) {
    device const SplashQuestHeadSummary &hs = cache[layer_base + set_base + hit_way].heads[kv_head];
    k_scale = hs.scale;
    const char4 cmin = *reinterpret_cast<device const char4 *>(hs.k_min + d0);
    const char4 cmax = *reinterpret_cast<device const char4 *>(hs.k_max + d0);
    kmin4 = float4(cmin);
    kmax4 = float4(cmax);
  } else {
    // Rare cache miss (<0.3% at 256K): compute exact [k_min, k_max] on the fly!
    const SplashKvAddressing<SPLASH_QUEST_KV_HEADS, D, CacheElement> addressing(params.kv, kv_head);
    const SplashKvPageTensors<CacheElement> tensors = addressing.page(page_entry);
    float4 mn(INFINITY), mx(-INFINITY);
    for (uint t = 0; t < SplashKvPageTokens; ++t) {
      const float4 v(splash_quest_read_key<CacheElement>(tensors, t, d0 + 0u),
                     splash_quest_read_key<CacheElement>(tensors, t, d0 + 1u),
                     splash_quest_read_key<CacheElement>(tensors, t, d0 + 2u),
                     splash_quest_read_key<CacheElement>(tensors, t, d0 + 3u));
      mn = min(mn, v);
      mx = max(mx, v);
    }
    kmin4 = mn;
    kmax4 = mx;
    k_scale = 1.0f;
  }

  // Exact Quest point-vector upper bound summed across all 16 unit-normalized GQA heads.
  // Summing across unit-normalized heads prevents a single high-baseline syntax head
  // from drowning out needle-retrieval heads in the 16-head GQA group.
  float total_score = 0.0f;
  for (uint g = 0; g < G; ++g) {
    float head_best = -INFINITY;
    for (uint qi = 0; qi < num_q; ++qi) {
      const float4 qv = float4(*reinterpret_cast<threadgroup const bfloat4 *>(q_sram[qi] + g * D + d0));
      const float4 hi = max(qv * kmin4, qv * kmax4);
      const float sc = simd_sum(hi.x + hi.y + hi.z + hi.w) * k_scale;
      head_best = max(head_best, sc);
    }
    total_score += head_best;
  }
  if (lane == 0)
    scores[(ulong(s) * SPLASH_QUEST_KV_HEADS + kv_head) * params.score_stride + mid_idx] = total_score;
}

#define QUEST_SCORE_KERNEL(Name, CacheElement)                                                               \
  kernel void Name(device const bfloat *queries [[buffer(0)]],                                               \
                   device const SplashLaneRows *layout [[buffer(1)]],                                        \
                   device SplashQuestPageSlot *cache [[buffer(2)]],                                          \
                   device float *scores [[buffer(3)]],                                                       \
                   constant SplashQuestSelectParams &params [[buffer(4)]],                                   \
                   constant ulong *page_tables [[buffer(5)]],                                                \
                   uint3 group [[threadgroup_position_in_grid]],                                             \
                   uint thread_index [[thread_index_in_threadgroup]],                                        \
                   uint lane [[thread_index_in_simdgroup]],                                                  \
                   uint sg [[simdgroup_index_in_threadgroup]]) {                                             \
    threadgroup bfloat q_sram[4][SPLASH_QUEST_QUERY_GROUP * SPLASH_QUEST_HEAD_DIM];                          \
    splash_quest_score_impl<CacheElement>(queries, layout, cache, scores, params, page_tables,               \
                                          group, thread_index, lane, sg, q_sram);                            \
  }
QUEST_SCORE_KERNEL(quest_score_pages_nvfp4_kv2_g16_d128, SplashKvNvfp4)
QUEST_SCORE_KERNEL(quest_score_pages_q8_kv2_g16_d128, int8_t)
QUEST_SCORE_KERNEL(quest_score_pages_bf16_kv2_g16_d128, bfloat)
#undef QUEST_SCORE_KERNEL

// Selects Top-K_mid middle pages via 2-pass 8-bit radix histogram + Sink + Tail
// into selected_pages[(s * 2 + kv_head) * selected_stride + 0..budget-1].
// Grid: (1, 2, sequences), Threads: (256, 1, 1).
kernel void quest_select_topk_kv2(device const float *scores [[buffer(0)]],
                                  device const SplashLaneRows *layout [[buffer(1)]],
                                  device SplashKvPage *selected_pages [[buffer(2)]],
                                  constant SplashQuestSelectParams &params [[buffer(3)]],
                                  constant ulong *page_tables [[buffer(4)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]]) {
  const uint s = group.z;
  const uint kv_head = group.y;
  if (s >= params.sequences || kv_head >= SPLASH_QUEST_KV_HEADS)
    return;
  constant SplashQuestSelectSequence &seq = params.sequence[s];
  if (seq.budget == 0)
    return;

  const uint seq_rows = min(layout[s].rows, seq.row_bound);
  if (seq_rows == 0)
    return;
  const uint total_pages = (seq.committed_tokens + seq_rows + SplashKvPageTokens - 1u) / SplashKvPageTokens;
  if (total_pages <= seq.budget || seq.budget <= SPLASH_QUEST_SINK_PAGES + seq.tail_pages)
    return;

  const uint mid_begin = SPLASH_QUEST_SINK_PAGES;
  const uint mid_end = total_pages - seq.tail_pages;
  const uint mid_count = mid_end - mid_begin;
  const uint k_mid = seq.budget - SPLASH_QUEST_SINK_PAGES - seq.tail_pages;

  device const SplashKvPage *page_table = reinterpret_cast<device const SplashKvPage *>(page_tables[s]);
  device const float *seq_scores = scores + (ulong(s) * SPLASH_QUEST_KV_HEADS + kv_head) * params.score_stride;
  device SplashKvPage *dst =
      selected_pages + (ulong(s) * SPLASH_QUEST_KV_HEADS + kv_head) * params.selected_stride;

  // Write Sink pages [0 .. SPLASH_QUEST_SINK_PAGES - 1]
  if (thread_index < SPLASH_QUEST_SINK_PAGES)
    dst[thread_index] = page_table[thread_index];

  // Write Tail pages [seq.budget - seq.tail_pages .. seq.budget - 1]
  const uint tail_dst = seq.budget - seq.tail_pages;
  const uint tail_src = total_pages - seq.tail_pages;
  for (uint i = thread_index; i < seq.tail_pages; i += 256u)
    dst[tail_dst + i] = page_table[tail_src + i];

  // Pass 1: 256-bin histogram on top 8 bits of ordered float key.
  threadgroup atomic_uint hist[256];
  threadgroup uint radix_state[3]; // [0]: bin1_found, [1]: count_above_bin1, [2]: bin2_found
  threadgroup atomic_uint emit_pos;
  threadgroup atomic_uint tie_pos;

  atomic_store_explicit(&hist[thread_index], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Bidirectional 1-page neighbor propagation: a fact/needle spanning a 32-token
  // page boundary brings along its adjacent page so values split across pages stay intact.
  const auto eff_score = [&](uint i) __attribute__((always_inline)) -> float {
    float best = seq_scores[i];
    if (i > 0u)
      best = max(best, seq_scores[i - 1u] - 1e-4f);
    if (i + 1u < mid_count)
      best = max(best, seq_scores[i + 1u] - 2e-4f);
    return best;
  };

  for (uint i = thread_index; i < mid_count; i += 256u) {
    const uint key = splash_quest_float_key(eff_score(i));
    atomic_fetch_add_explicit(&hist[key >> 24], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_index == 0) {
    uint acc = 0;
    uint b = 255u;
    for (int i = 255; i >= 0; --i) {
      const uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
      if (acc + c >= k_mid) {
        b = uint(i);
        break;
      }
      acc += c;
    }
    radix_state[0] = b;
    radix_state[1] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: 256-bin histogram on bits [23:16] within bin1_found.
  atomic_store_explicit(&hist[thread_index], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint target_b1 = radix_state[0];
  for (uint i = thread_index; i < mid_count; i += 256u) {
    const uint key = splash_quest_float_key(eff_score(i));
    if ((key >> 24) == target_b1)
      atomic_fetch_add_explicit(&hist[(key >> 16) & 0xFFu], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_index == 0) {
    uint acc = radix_state[1];
    uint b = 255u;
    for (int i = 255; i >= 0; --i) {
      const uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
      if (acc + c >= k_mid) {
        b = uint(i);
        break;
      }
      acc += c;
    }
    radix_state[2] = b;
    atomic_store_explicit(&emit_pos, 0u, memory_order_relaxed);
    atomic_store_explicit(&tie_pos, acc, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 3: emit all strictly above thresh16, plus ties up to k_mid.
  const uint thresh16 = (target_b1 << 8) | radix_state[2];
  for (uint i = thread_index; i < mid_count; i += 256u) {
    const uint key16 = splash_quest_float_key(eff_score(i)) >> 16;
    if (key16 > thresh16) {
      const uint pos = atomic_fetch_add_explicit(&emit_pos, 1u, memory_order_relaxed);
      if (pos < k_mid)
        dst[SPLASH_QUEST_SINK_PAGES + pos] = page_table[mid_begin + i];
    } else if (key16 == thresh16) {
      const uint pos = atomic_fetch_add_explicit(&tie_pos, 1u, memory_order_relaxed);
      if (pos < k_mid)
        dst[SPLASH_QUEST_SINK_PAGES + pos] = page_table[mid_begin + i];
    }
  }
}
