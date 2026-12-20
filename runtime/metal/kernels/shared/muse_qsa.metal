#include "metal/abi/KernelABI.h"
#include "metal/abi/MuseQsa.h"
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/rms_inverse.h"
#include <metal_stdlib>

using namespace metal;

// Muse Glimmer 1.5 QSA Indexer kernels (`tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer`,
// `Tamanekokko/shelf` `feat/muse-glimmer`):
//   - n_heads = 4, kv_heads = 1, head_dim = 128, compress_ratio = 4, budget = 2048 (top 512 blocks)
//   - rotary_dim = 64 (32 half-split pairs (i, i + 32)), rope_theta = 10,000,000.0
//   - ONE_PLUS RMSNorm: host pre-adds +1.0f into FP32 norm weights (`1.0f + w[d]`).
//     q_layernorm eps = 1e-5 (Muse Glimmer rms_norm_eps), k_layernorm eps = 1e-6 (QSA key pool eps).
//   - Compressed key pool: 4-way set-associative cache per global layer keyed by SplashKvPage.
//   - Scoring: score(t, b) = sum_{h=0..3} relu(q[t, h] . k_b) / sqrt(128).
//   - Cache miss fallback: if a historical page was evicted from the 4-way cache, its blocks
//     receive score +1e30f so they are safely kept rather than falsely dropped.

namespace {

constant constexpr uint kHeads = MUSE_QSA_HEADS;
constant constexpr uint kDim = MUSE_QSA_HEAD_DIM;
constant constexpr uint kBlock = MUSE_QSA_COMPRESS_RATIO;
constant constexpr uint kPending = MUSE_QSA_PENDING;
constant constexpr uint kPairs = MUSE_QSA_ROPE_PAIRS;
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = MUSE_QSA_PAGE_BLOCKS;
constant constexpr uint kWays = MUSE_QSA_CACHE_WAYS;
constant constexpr float kScoreScale = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
constant constexpr float kMissScore = 1.0e30f;

inline uint muse_qsa_hash_set(SplashKvPage page, uint set_mask) {
  ulong h = page;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return uint(h) & set_mask;
}

inline uint muse_qsa_hash_way(SplashKvPage page) {
  ulong h = page ^ (page >> 17);
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return uint(h) & (kWays - 1u);
}

inline uint muse_qsa_float_key(float v) {
  if (isnan(v)) return 0u;
  const uint bits = as_type<uint>(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

inline float muse_qsa_inv_freq(uint pair, float theta) {
  return pow(theta, -2.0f * float(pair) / float(MUSE_QSA_ROTARY_DIM));
}

inline float muse_qsa_rms_scale(float value, float eps, threadgroup float *scratch, uint lane, uint sg) {
  const float sum = simd_sum(value * value);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = scratch[0] + scratch[1] + scratch[2] + scratch[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return rsqrt(total / float(kDim) + eps);
}

// Partial half-split RoPE on first 64 dims (pairs i and i + 32), dims 64..127 unrotated.
inline bfloat muse_qsa_rotate_partial(float value, uint pos, float theta, threadgroup float *buf, uint tid) {
  buf[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float out = value;
  if (tid < kPairs) {
    const float angle = float(pos) * muse_qsa_inv_freq(tid, theta);
    const float c = cos(angle), s = sin(angle);
    out = value * c - buf[tid + kPairs] * s;
  } else if (tid < 2 * kPairs) {
    const uint pair = tid - kPairs;
    const float angle = float(pos) * muse_qsa_inv_freq(pair, theta);
    const float c = cos(angle), s = sin(angle);
    out = value * c + buf[pair] * s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return bfloat(out);
}

struct MuseQsaClaimResult {
  uint slot;      // 0xffffffffu if all 4 ways in the set are currently in-flight/pinned
  bool exclusive; // true if caller owns state==1 (must transition 1->2); false if shared pin (state>=3, decrement)
};

inline SplashKvPage muse_qsa_load_tag(device MuseQsaPageSlot &slot) {
  return *reinterpret_cast<device coherent(device) const SplashKvPage *>(&slot.tag);
}

inline void muse_qsa_store_tag(device MuseQsaPageSlot &slot, SplashKvPage page_entry) {
  *reinterpret_cast<device coherent(device) SplashKvPage *>(&slot.tag) = page_entry;
}

inline bool muse_qsa_cas_exact(device atomic_uint *ptr, uint expected, uint desired) {
  uint cur = expected;
  while (cur == expected) {
    if (atomic_compare_exchange_weak_explicit(ptr, &cur, desired,
                                              memory_order_relaxed, memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

// Lookup or atomically claim a cache slot for `page_entry` across concurrent threadgroups
// using 32-bit atomic_uint CAS on `state`:
//   0    = empty
//   1    = exclusive in-flight (inserting 0->1, evicting 2->1, or resetting 2->1)
//   2    = published & idle (valid tag & valid_mask, eligible for eviction or pinning)
//   >= 3 = published with (state - 2) active concurrent same-tag writers (eviction blocked)
inline MuseQsaClaimResult muse_qsa_claim_slot(device MuseQsaPageSlot *layer_cache,
                                              uint set_mask,
                                              SplashKvPage page_entry,
                                              bool reset_if_new_page,
                                              threadgroup uint &chosen_slot,
                                              threadgroup uint &chosen_exclusive,
                                              uint tid) {
  if (tid == 0) {
    const uint set_idx = muse_qsa_hash_set(page_entry, set_mask);
    const uint base = set_idx * kWays;
    uint slot = 0xffffffffu;
    bool exclusive = false;

    // 1. Check published ways (state >= 2) matching `page_entry`.
    for (uint w = 0; w < kWays; ++w) {
      device MuseQsaPageSlot &cand = layer_cache[base + w];
      uint st = atomic_load_explicit(&cand.state, memory_order_relaxed);
      if (st < 2u) continue;
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      if (muse_qsa_load_tag(cand) != page_entry) continue;

      if (reset_if_new_page) {
        // Exclusive reset via CAS 2 -> 1 so no concurrent evictor or writer can collide.
        if (muse_qsa_cas_exact(&cand.state, 2u, 1u)) {
          atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
          muse_qsa_store_tag(cand, page_entry);
          atomic_store_explicit(&cand.valid_mask, 0u, memory_order_relaxed);
          slot = base + w;
          exclusive = true;
          break;
        }
      } else {
        // Shared same-tag update: pin via CAS st -> st + 1 (for st >= 2), then re-verify tag
        // so an ABA eviction between initial check and pin cannot corrupt a newly evicted slot.
        while (st >= 2u) {
          if (atomic_compare_exchange_weak_explicit(&cand.state, &st, st + 1u,
                                                    memory_order_relaxed, memory_order_relaxed)) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            if (muse_qsa_load_tag(cand) == page_entry) {
              slot = base + w;
              exclusive = false;
            } else {
              atomic_fetch_sub_explicit(&cand.state, 1u, memory_order_relaxed);
            }
            break;
          }
        }
        if (slot != 0xffffffffu) break;
      }
    }

    // 2. Atomically reserve an empty way (state 0 -> 1) so concurrent pages claim disjoint ways.
    if (slot == 0xffffffffu) {
      for (uint w = 0; w < kWays; ++w) {
        device MuseQsaPageSlot &cand = layer_cache[base + w];
        if (muse_qsa_cas_exact(&cand.state, 0u, 1u)) {
          muse_qsa_store_tag(cand, page_entry);
          atomic_store_explicit(&cand.valid_mask, 0u, memory_order_relaxed);
          slot = base + w;
          exclusive = true;
          break;
        }
      }
    }

    // 3. Set full: atomically evict an idle published way via CAS (state 2 -> 1), probing
    //    from the deterministic victim way so concurrent evictors claim disjoint ways.
    if (slot == 0xffffffffu) {
      const uint victim0 = muse_qsa_hash_way(page_entry);
      for (uint probe = 0; probe < kWays; ++probe) {
        const uint w = (victim0 + probe) & (kWays - 1u);
        device MuseQsaPageSlot &cand = layer_cache[base + w];
        if (muse_qsa_cas_exact(&cand.state, 2u, 1u)) {
          muse_qsa_store_tag(cand, page_entry);
          atomic_store_explicit(&cand.valid_mask, 0u, memory_order_relaxed);
          slot = base + w;
          exclusive = true;
          break;
        }
      }
    }

    chosen_slot = slot;
    chosen_exclusive = exclusive ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return {chosen_slot, chosen_exclusive != 0u};
}

inline void muse_qsa_publish_slot(device MuseQsaPageSlot &slot, uint new_mask, bool exclusive, uint tid) {
  // Flush every thread's key stores to device scope before updating valid_mask and state.
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  threadgroup_barrier(mem_flags::mem_none);
  if (tid == 0) {
    if (new_mask != 0u) {
      atomic_fetch_or_explicit(&slot.valid_mask, new_mask, memory_order_relaxed);
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (exclusive) {
      atomic_store_explicit(&slot.state, 2u, memory_order_relaxed);
    } else {
      atomic_fetch_sub_explicit(&slot.state, 1u, memory_order_relaxed);
    }
  }
}

// Read-only cache lookup for `page_entry`; returns slot index or 0xffffffffu on miss.
inline uint muse_qsa_find_slot(device MuseQsaPageSlot *layer_cache, uint set_mask, SplashKvPage page_entry) {
  if (page_entry == SPLASH_KV_PAGE_ABSENT) return 0xffffffffu;
  const uint set_idx = muse_qsa_hash_set(page_entry, set_mask);
  const uint base = set_idx * kWays;
  for (uint w = 0; w < kWays; ++w) {
    if (atomic_load_explicit(&layer_cache[base + w].state, memory_order_relaxed) == 2u &&
        layer_cache[base + w].tag == page_entry) {
      return base + w;
    }
  }
  return 0xffffffffu;
}

} // namespace

// 1. Project: Q heads (0..3) pass ONE_PLUS RMSNorm (1e-5) + partial RoPE (64 dims, theta=1e7);
//    head 4 casts FP32 raw K to BF16.
// Grid: (max_rows, 5, sequences), Threads: (128, 1, 1).
kernel void muse_qsa_project(device const float *raw_q [[buffer(0)]],
                             device const float *raw_k [[buffer(1)]],
                             device const float *q_norm [[buffer(2)]],
                             device bfloat *qsa_queries [[buffer(3)]],
                             device bfloat *qsa_keys [[buffer(4)]],
                             device const SplashLaneRows *layout [[buffer(5)]],
                             device const SplashTreeRow *tree [[buffer(6)]],
                             constant MuseQsaProjectParams &p [[buffer(7)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[4];
  threadgroup float rot_buf[kDim];
  const uint s = group.z;
  if (s >= p.sequences) return;
  const SplashLaneRows lr = layout[s];
  if (group.x >= lr.rows || ulong(lr.first) + lr.rows > p.rows) return;
  const ulong row = ulong(lr.first) + group.x;
  const uint head = group.y;
  if (head == kHeads) {
    qsa_keys[row * kDim + tid] = bfloat(raw_k[row * kDim + tid]);
    return;
  }
  const float val = raw_q[(row * kHeads + head) * kDim + tid];
  const float scale = muse_qsa_rms_scale(val, SPLASH_RMS_EPSILON_E5, scratch, lane, sg);
  const uint pos = p.is_tree ? (p.first_position[s] + tree[row].depth) : (p.first_position[s] + group.x);
  qsa_queries[(row * kHeads + head) * kDim + tid] =
      muse_qsa_rotate_partial(val * scale * q_norm[tid], pos, p.rope_theta, rot_buf, tid);
}

// 2. Pool prefill: one threadgroup per (page, sequence) pools every 4-token block completed
//    within that page by this chunk and writes into the 4-way cache (race-free per page).
// Grid: (max_pages, 1, sequences), Threads: (128, 1, 1).
kernel void muse_qsa_pool_prefill(device const bfloat *qsa_keys [[buffer(0)]],
                                  device const bfloat *pending [[buffer(1)]],
                                  device const float *k_norm [[buffer(2)]],
                                  device MuseQsaPageSlot *cache [[buffer(3)]],
                                  device const SplashLaneRows *layout [[buffer(4)]],
                                  constant MuseQsaPoolPrefillParams &p [[buffer(5)]],
                                  constant ulong *page_tables [[buffer(6)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[4];
  threadgroup float rot_buf[kDim];
  threadgroup uint chosen_slot;
  threadgroup uint chosen_exclusive;
  const uint s = group.z;
  if (s >= p.sequences) return;
  const uint page = p.page_begin[s] + group.x;
  if (page >= p.page_end[s]) return;
  const SplashLaneRows lr = layout[s];
  if (lr.rows == 0 || ulong(lr.first) + lr.rows > p.rows) return;
  const uint first_pos = p.first_position[s];
  const uint end_pos = first_pos + lr.rows;
  device const SplashKvPage *page_table = splash_lane_buffer<const SplashKvPage>(page_tables, s);
  const SplashKvPage page_entry = page_table[page];
  if (page_entry == SPLASH_KV_PAGE_ABSENT) return;

  const uint page_first_tok = page * kPageTokens;
  const uint set_mask = p.cache_sets - 1u;
  device MuseQsaPageSlot *layer_cache = cache + ulong(p.layer_slot) * p.cache_sets * kWays;
  const bool reset_page = (first_pos <= page_first_tok);
  const MuseQsaClaimResult claim =
      muse_qsa_claim_slot(layer_cache, set_mask, page_entry, reset_page, chosen_slot, chosen_exclusive, tid);
  if (claim.slot == 0xffffffffu) return;
  device MuseQsaPageSlot &slot = layer_cache[claim.slot];
  device coherent(device) ushort *slot_keys = reinterpret_cast<device coherent(device) ushort *>(slot.keys);

  const ulong pending_base = (ulong(p.lane_id[s]) * p.num_global_layers + p.layer_slot) * kPending * kDim;
  uint new_mask = 0u;
  for (uint b_in_page = 0; b_in_page < kPageBlocks; ++b_in_page) {
    const uint blk_first = page_first_tok + b_in_page * kBlock;
    const uint blk_last = blk_first + kBlock - 1u;
    if (blk_last < first_pos || blk_last >= end_pos) continue;
    float sum = 0.0f;
    for (uint t = 0; t < kBlock; ++t) {
      const uint tok = blk_first + t;
      if (tok < first_pos) {
        sum += float(pending[pending_base + ulong(t) * kDim + tid]);
      } else {
        sum += float(qsa_keys[(ulong(lr.first) + (tok - first_pos)) * kDim + tid]);
      }
    }
    const float mean = sum * (1.0f / float(kBlock));
    const float scale = muse_qsa_rms_scale(mean, SPLASH_RMS_EPSILON, scratch, lane, sg);
    const bfloat rotated = muse_qsa_rotate_partial(mean * scale * k_norm[tid], blk_first, p.rope_theta, rot_buf, tid);
    slot_keys[b_in_page * kDim + tid] = as_type<ushort>(rotated);
    new_mask |= (1u << b_in_page);
  }
  muse_qsa_publish_slot(slot, new_mask, claim.exclusive, tid);
}

// 3. Update pending raw keys after a prefill chunk for every sequence.
// Grid: (sequences, 1, 1), Threads: (128, 1, 1).
kernel void muse_qsa_update_pending_prefill(device const bfloat *qsa_keys [[buffer(0)]],
                                            device bfloat *pending [[buffer(1)]],
                                            device const SplashLaneRows *layout [[buffer(2)]],
                                            constant MuseQsaPoolPrefillParams &p [[buffer(3)]],
                                            uint group_x [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  const uint s = group_x;
  if (s >= p.sequences) return;
  const SplashLaneRows lr = layout[s];
  if (lr.rows == 0 || ulong(lr.first) + lr.rows > p.rows) return;
  const uint first_pos = p.first_position[s];
  const uint end_pos = first_pos + lr.rows;
  const uint open = (end_pos / kBlock) * kBlock;
  const ulong pending_base = (ulong(p.lane_id[s]) * p.num_global_layers + p.layer_slot) * kPending * kDim;
  bfloat next_vals[kPending];
  for (uint slot = 0; slot < kPending; ++slot) {
    const uint pos = open + slot;
    if (pos >= end_pos) {
      next_vals[slot] = bfloat(0.0f);
    } else if (pos >= first_pos) {
      next_vals[slot] = qsa_keys[(ulong(lr.first) + (pos - first_pos)) * kDim + tid];
    } else {
      next_vals[slot] = pending[pending_base + ulong(slot) * kDim + tid];
    }
  }
  for (uint slot = 0; slot < kPending; ++slot) {
    pending[pending_base + ulong(slot) * kDim + tid] = next_vals[slot];
  }
}

// 4. Pool decode/verify tree: each tree row completing a 4-token block pools along its path
//    into `block_keys[layer_slot * rows + row]` (not yet committed to cache until acceptance).
// Grid: (lane_cap, lanes, 1), Threads: (128, 1, 1).
kernel void muse_qsa_pool_tree(device const bfloat *qsa_keys [[buffer(0)]],
                               device const bfloat *pending [[buffer(1)]],
                               device const float *k_norm [[buffer(2)]],
                               device const SplashTreeRow *tree [[buffer(3)]],
                               device const SplashLaneRows *layout [[buffer(4)]],
                               device bfloat *block_keys [[buffer(5)]],
                               constant MuseQsaPoolTreeParams &p [[buffer(6)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[4];
  threadgroup float rot_buf[kDim];
  const uint b = group.y;
  if (b >= p.lanes) return;
  const SplashLaneRows lr = layout[b];
  if (group.x >= lr.rows || ulong(lr.first) + lr.rows > p.rows) return;
  const ulong row = ulong(lr.first) + group.x;
  const uint anchor = p.first_position[b];
  const SplashTreeRow tr = tree[row];
  const uint pos = anchor + tr.depth;
  if (pos % kBlock != kBlock - 1u) return;
  const uint blk_first = pos + 1u - kBlock;
  // Walk ancestors bitmask to map each depth in [blk_first .. pos] to its tree row index.
  uint path_rows[kBlock] = {0u, 0u, 0u, 0u};
  for (uint rest = tr.ancestors; rest; rest &= rest - 1u) {
    const uint r_idx = ctz(rest);
    const uint r_pos = anchor + tree[ulong(lr.first) + r_idx].depth;
    if (r_pos >= blk_first && r_pos <= pos) {
      path_rows[r_pos - blk_first] = r_idx;
    }
  }
  const ulong pending_base = (ulong(p.lane_id[b]) * p.num_global_layers + p.layer_slot) * kPending * kDim;
  float sum = 0.0f;
  for (uint t = 0; t < kBlock; ++t) {
    const uint tok = blk_first + t;
    if (tok < anchor) {
      sum += float(pending[pending_base + ulong(t) * kDim + tid]);
    } else {
      sum += float(qsa_keys[(ulong(lr.first) + path_rows[t]) * kDim + tid]);
    }
  }
  const float mean = sum * (1.0f / float(kBlock));
  const float scale = muse_qsa_rms_scale(mean, SPLASH_RMS_EPSILON, scratch, lane, sg);
  block_keys[row * kDim + tid] = muse_qsa_rotate_partial(mean * scale * k_norm[tid], blk_first, p.rope_theta, rot_buf, tid);
}

// 5. Commit accepted decode/verify paths into the 4-way QSA key cache and update pending raw keys.
// Grid: (num_global_layers, lanes, 1), Threads: (128, 1, 1).
kernel void muse_qsa_commit_tree(device const bfloat *all_qsa_keys [[buffer(0)]],
                                 device const bfloat *all_block_keys [[buffer(1)]],
                                 device bfloat *pending [[buffer(2)]],
                                 device MuseQsaPageSlot *cache [[buffer(3)]],
                                 device const uint *paths [[buffer(4)]],
                                 device const SplashLaneRows *layout [[buffer(5)]],
                                 constant MuseQsaCommitParams &p [[buffer(6)]],
                                 constant ulong *page_tables [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint chosen_slot;
  threadgroup uint chosen_exclusive;
  const uint layer_slot = group.x;
  const uint b = group.y;
  if (layer_slot >= p.num_global_layers || b >= p.lanes) return;
  const uint path = paths[b];
  const uint retained = popcount(path);
  if (retained == 0u) return;
  const uint anchor = p.first_position[b];
  const SplashLaneRows lr = layout[b];
  const ulong layer_row_base = ulong(layer_slot) * p.layer_rows + lr.first;
  device const SplashKvPage *page_table = splash_lane_buffer<const SplashKvPage>(page_tables, b);
  device MuseQsaPageSlot *layer_cache = cache + ulong(layer_slot) * p.cache_sets * kWays;
  const uint set_mask = p.cache_sets - 1u;

  // Commit every accepted row along the path that completes a 4-token block.
  uint depth = 0u;
  uint tail_rows[kPending] = {0u, 0u, 0u};
  const uint end_pos = anchor + retained;
  const uint open = (end_pos / kBlock) * kBlock;
  for (uint rest = path; rest; rest &= rest - 1u, ++depth) {
    const uint r_idx = ctz(rest);
    const uint pos = anchor + depth;
    if (pos % kBlock == kBlock - 1u) {
      const uint blk = pos / kBlock;
      const uint page = blk / kPageBlocks;
      const uint b_in_page = blk % kPageBlocks;
      const SplashKvPage page_entry = page_table[page];
      if (page_entry != SPLASH_KV_PAGE_ABSENT) {
        const bool reset_page = (b_in_page == 0u);
        const MuseQsaClaimResult claim =
            muse_qsa_claim_slot(layer_cache, set_mask, page_entry, reset_page, chosen_slot, chosen_exclusive, tid);
        if (claim.slot != 0xffffffffu) {
          device MuseQsaPageSlot &slot = layer_cache[claim.slot];
          device coherent(device) ushort *slot_keys = reinterpret_cast<device coherent(device) ushort *>(slot.keys);
          slot_keys[b_in_page * kDim + tid] = as_type<ushort>(all_block_keys[(layer_row_base + r_idx) * kDim + tid]);
          muse_qsa_publish_slot(slot, 1u << b_in_page, claim.exclusive, tid);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    if (pos >= open && pos < end_pos) {
      tail_rows[pos - open] = r_idx;
    }
  }

  // Update pending raw keys for the open tail block after `end_pos`.
  const ulong pending_base = (ulong(p.lane_id[b]) * p.num_global_layers + layer_slot) * kPending * kDim;
  bfloat next_vals[kPending];
  for (uint slot = 0; slot < kPending; ++slot) {
    const uint pos = open + slot;
    if (pos >= end_pos) {
      next_vals[slot] = bfloat(0.0f);
    } else if (pos >= anchor) {
      next_vals[slot] = all_qsa_keys[(layer_row_base + tail_rows[slot]) * kDim + tid];
    } else {
      next_vals[slot] = pending[pending_base + ulong(slot) * kDim + tid];
    }
  }
  for (uint slot = 0; slot < kPending; ++slot) {
    pending[pending_base + ulong(slot) * kDim + tid] = next_vals[slot];
  }
}

// 6. Score historical complete blocks for one batch of rows:
//    score(row, b) = sum_{h=0..3} relu(q[row, h] . k_b) / sqrt(128).
//    Each threadgroup handles 1 query row and 32 blocks (8 simdgroups x 4 blocks/sg).
// Grid: (block_tiles, batch_rows, sequences), Threads: (256, 1, 1).
kernel void muse_qsa_score(device const bfloat *qsa_queries [[buffer(0)]],
                           device MuseQsaPageSlot *cache [[buffer(1)]],
                           device const bfloat *block_keys [[buffer(2)]],
                           device const SplashTreeRow *tree [[buffer(3)]],
                           device const SplashLaneRows *layout [[buffer(4)]],
                           device float *scores [[buffer(5)]],
                           constant MuseQsaScoreSelectParams &p [[buffer(6)]],
                           constant ulong *page_tables [[buffer(7)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat q_tile[kHeads * kDim];
  threadgroup uint page_slots[MUSE_QSA_SCORE_BLOCKS / kPageBlocks];
  threadgroup uint own_path_rows[MUSE_QSA_SCORE_BLOCKS];
  const uint s = group.z;
  if (s >= p.sequences) return;
  const SplashLaneRows lr = layout[s];
  const uint seq_rows = min(lr.rows, p.row_bound[s]);
  const uint seq_row = p.batch_row_offset + group.y;
  if (seq_row >= seq_rows || group.y >= p.batch_rows || ulong(lr.first) + lr.rows > p.rows) return;

  const uint total_blocks = (p.first_position[s] + seq_rows) / kBlock;
  if (total_blocks <= p.min_blocks) return;

  const ulong row = ulong(lr.first) + seq_row;
  const uint pos = p.is_tree ? (p.first_position[s] + tree[row].depth) : (p.first_position[s] + seq_row);
  const uint complete = (pos + 1u) / kBlock;
  if (complete <= p.top_blocks) return;

  const uint block0 = group.x * MUSE_QSA_SCORE_BLOCKS;
  if (block0 >= complete) return;
  const uint block_end = min(complete, block0 + MUSE_QSA_SCORE_BLOCKS);
  const uint history_blocks = p.is_tree ? (p.first_position[s] / kBlock) : complete;

  // Cooperatively load the row's 4 query heads (512 BF16 = 1 KiB) into threadgroup SRAM.
  device const bfloat *q_row = qsa_queries + row * kHeads * kDim;
  for (uint i = tid; i < kHeads * kDim; i += MUSE_QSA_SCORE_THREADS) {
    q_tile[i] = q_row[i];
  }

  // Resolve the 4 page slots covered by [block0, block0 + 32) once per threadgroup.
  device const SplashKvPage *page_table = splash_lane_buffer<const SplashKvPage>(page_tables, s);
  device MuseQsaPageSlot *layer_cache = cache + ulong(p.layer_slot) * p.cache_sets * kWays;
  const uint set_mask = p.cache_sets - 1u;
  constexpr uint kTilePages = MUSE_QSA_SCORE_BLOCKS / kPageBlocks;
  if (tid < kTilePages) {
    const uint pg = (block0 / kPageBlocks) + tid;
    const uint first_blk_of_pg = pg * kPageBlocks;
    page_slots[tid] = (first_blk_of_pg < history_blocks)
                          ? muse_qsa_find_slot(layer_cache, set_mask, page_table[pg])
                          : 0xffffffffu;
  }
  if (p.is_tree && tid < MUSE_QSA_SCORE_BLOCKS) {
    own_path_rows[tid] = 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // For decode tree rows, map any block completed on this row's own path in [block0, block_end).
  if (p.is_tree && block_end > history_blocks && tid == 0) {
    const uint anchor = p.first_position[s];
    for (uint rest = tree[row].ancestors; rest; rest &= rest - 1u) {
      const uint r_idx = ctz(rest);
      const uint r_pos = anchor + tree[ulong(lr.first) + r_idx].depth;
      if (r_pos % kBlock == kBlock - 1u) {
        const uint blk = r_pos / kBlock;
        if (blk >= block0 && blk < block_end) {
          own_path_rows[blk - block0] = r_idx;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of the 8 simdgroups scores 4 blocks (each of the 32 lanes owns 4 dims of kDim=128).
  const uint d0 = lane * 4u;
  const float4 q0 = float4(q_tile[0 * kDim + d0], q_tile[0 * kDim + d0 + 1],
                           q_tile[0 * kDim + d0 + 2], q_tile[0 * kDim + d0 + 3]);
  const float4 q1 = float4(q_tile[1 * kDim + d0], q_tile[1 * kDim + d0 + 1],
                           q_tile[1 * kDim + d0 + 2], q_tile[1 * kDim + d0 + 3]);
  const float4 q2 = float4(q_tile[2 * kDim + d0], q_tile[2 * kDim + d0 + 1],
                           q_tile[2 * kDim + d0 + 2], q_tile[2 * kDim + d0 + 3]);
  const float4 q3 = float4(q_tile[3 * kDim + d0], q_tile[3 * kDim + d0 + 1],
                           q_tile[3 * kDim + d0 + 2], q_tile[3 * kDim + d0 + 3]);

  const ulong out_row = ulong(p.score_row_base[s] + group.y) * p.score_stride;
  for (uint j = 0; j < 4u; ++j) {
    const uint local_blk = sg * 4u + j;
    const uint blk = block0 + local_blk;
    if (blk >= block_end) break;

    float4 k_vec(0.0f);
    bool valid = false;
    if (blk < history_blocks) {
      const uint pg_rel = local_blk / kPageBlocks;
      const uint b_in_page = blk % kPageBlocks;
      const uint slot_idx = page_slots[pg_rel];
      if (slot_idx != 0xffffffffu &&
          ((atomic_load_explicit(&layer_cache[slot_idx].valid_mask, memory_order_relaxed) >> b_in_page) & 1u)) {
        device const bfloat *kp = reinterpret_cast<device const bfloat *>(
            layer_cache[slot_idx].keys + b_in_page * kDim);
        k_vec = float4(kp[d0], kp[d0 + 1], kp[d0 + 2], kp[d0 + 3]);
        valid = true;
      }
    } else if (p.is_tree) {
      const uint r_idx = own_path_rows[local_blk];
      if (r_idx != 0xffffffffu) {
        device const bfloat *kp = block_keys + (ulong(lr.first) + r_idx) * kDim;
        k_vec = float4(kp[d0], kp[d0 + 1], kp[d0 + 2], kp[d0 + 3]);
        valid = true;
      }
    }

    float final_score = kMissScore;
    if (valid) {
      const float s0 = simd_sum(dot(q0, k_vec));
      const float s1 = simd_sum(dot(q1, k_vec));
      const float s2 = simd_sum(dot(q2, k_vec));
      const float s3 = simd_sum(dot(q3, k_vec));
      final_score = (max(0.0f, s0) + max(0.0f, s1) + max(0.0f, s2) + max(0.0f, s3)) * kScoreScale;
    }
    if (lane == 0) {
      scores[out_row + blk] = final_score;
    }
  }
}

// 7. Exact Top-K radix selection per query row -> writes 4-token block bitmap `mask`
//    (and `row_masks` for decode tree rows).
//    Uses 3-pass 11+11+10-bit radix histogram on ordered IEEE-754 float keys to find the
//    exact top_blocks threshold with deterministic earliest-block tie breaking.
// Grid: (batch_rows, sequences, 1), Threads: (256, 1, 1).
kernel void muse_qsa_select(device const float *scores [[buffer(0)]],
                            device uint *mask [[buffer(1)]],
                            device uint *row_masks [[buffer(2)]],
                            device const SplashTreeRow *tree [[buffer(3)]],
                            device const SplashLaneRows *layout [[buffer(4)]],
                            constant MuseQsaScoreSelectParams &p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[MUSE_QSA_SELECT_BINS];
  threadgroup uint shared_prefix;
  threadgroup uint shared_wanted;
  threadgroup uint shared_done;

  const uint s = group.y;
  if (s >= p.sequences) return;
  const SplashLaneRows lr = layout[s];
  const uint seq_rows = min(lr.rows, p.row_bound[s]);
  const uint seq_row = p.batch_row_offset + group.x;
  if (seq_row >= seq_rows || group.x >= p.batch_rows || ulong(lr.first) + lr.rows > p.rows) return;

  const ulong row = ulong(lr.first) + seq_row;
  const uint pos = p.is_tree ? (p.first_position[s] + tree[row].depth) : (p.first_position[s] + seq_row);
  const uint complete = (pos + 1u) / kBlock;
  const uint tail_block = pos / kBlock;
  const uint total_blocks = (p.first_position[s] + seq_rows) / kBlock;
  const uint words = min((tail_block + 1u + MUSE_QSA_TILE_SLACK + 31u) / 32u, p.mask_words);
  device uint *row_mask_bits = mask + row * p.mask_words;

  // Dense fast path: sequence below dynamic threshold or row within top_blocks budget.
  if (total_blocks <= p.min_blocks || complete <= p.top_blocks) {
    const uint end_bit = tail_block + 1u;
    for (uint w = tid; w < words; w += MUSE_QSA_SELECT_THREADS) {
      const uint first = w * 32u;
      row_mask_bits[w] = first >= end_bit ? 0u : (end_bit - first >= 32u ? ~0u : (1u << (end_bit - first)) - 1u);
    }
    if (p.is_tree && tid == 0) {
      row_masks[row] = tree[row].ancestors;
    }
    return;
  }

  // Clear bitmap words up to words.
  for (uint w = tid; w < words; w += MUSE_QSA_SELECT_THREADS) {
    row_mask_bits[w] = 0u;
  }

  device const float *row_scores = scores + ulong(p.score_row_base[s] + group.x) * p.score_stride;
  if (tid == 0) {
    shared_prefix = 0u;
    shared_wanted = p.top_blocks;
    shared_done = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3-pass descending radix search over 32-bit ordered score keys: 11 bits (31..21), 11 bits (20..10), 10 bits (9..0).
  constexpr uint kShifts[3] = {21u, 10u, 0u};
  constexpr uint kBinCounts[3] = {2048u, 2048u, 1024u};
  constexpr uint kPrefixMasks[3] = {0u, 0xffe00000u, 0xfffffc00u};

  for (uint pass = 0; pass < 3u; ++pass) {
    if (shared_done) break;
    const uint shift = kShifts[pass];
    const uint bins = kBinCounts[pass];
    const uint pmask = kPrefixMasks[pass];
    const uint prefix = shared_prefix;

    for (uint i = tid; i < bins; i += MUSE_QSA_SELECT_THREADS) {
      atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < complete; b += MUSE_QSA_SELECT_THREADS) {
      const uint key = muse_qsa_float_key(row_scores[b]);
      if ((key & pmask) == prefix) {
        const uint bin = (key >> shift) & (bins - 1u);
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      uint rem = shared_wanted;
      uint chosen_bin = 0u;
      for (int bin = int(bins) - 1; bin >= 0; --bin) {
        const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
        if (c >= rem) {
          chosen_bin = uint(bin);
          if (c == rem) {
            // Exact boundary: all items >= chosen_bin satisfy exact top_blocks!
            shared_prefix = prefix | (chosen_bin << shift);
            shared_wanted = rem;
            shared_done = (pass == 2u) ? 1u : 0u;
          } else {
            shared_prefix = prefix | (chosen_bin << shift);
            shared_wanted = rem;
          }
          break;
        }
        rem -= c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Exact threshold key found in `shared_prefix`; `shared_wanted` items at exactly `shared_prefix` are needed.
  const uint thresh = shared_prefix;
  const uint tie_wanted = shared_wanted;
  device atomic_uint *atomic_bits = reinterpret_cast<device atomic_uint *>(row_mask_bits);

  // Set bits for strictly-greater scores, and count ties in block-index order using hist[0] if needed.
  // First mark all strictly greater blocks; then deterministically take the earliest `tie_wanted` tie blocks.
  for (uint b = tid; b < complete; b += MUSE_QSA_SELECT_THREADS) {
    const uint key = muse_qsa_float_key(row_scores[b]);
    if (key > thresh) {
      atomic_fetch_or_explicit(&atomic_bits[b / 32u], 1u << (b % 32u), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Resolve exact tie budget deterministically in ascending block order (lowest block index wins ties).
  // Use a single-thread scan over chunks? Better: 256 threads scan in 256-block waves with simd prefix sum!
  if (tid == 0) shared_wanted = tie_wanted;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint b0 = 0; b0 < complete && shared_wanted > 0u; b0 += MUSE_QSA_SELECT_THREADS) {
    const uint b = b0 + tid;
    const bool is_tie = (b < complete) && (muse_qsa_float_key(row_scores[b]) == thresh);
    // Compute threadgroup-wide prefix rank of `is_tie` across 256 threads (8 simdgroups).
    const uint sg_idx = tid / 32u;
    const uint lane_idx = tid % 32u;
    const uint sg_rank = simd_prefix_exclusive_sum(uint(is_tie));
    const uint sg_total = simd_sum(uint(is_tie));
    if (lane_idx == 0) atomic_store_explicit(&hist[sg_idx], sg_total, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = sg_rank;
    for (uint g = 0; g < sg_idx; ++g) before += atomic_load_explicit(&hist[g], memory_order_relaxed);
    const uint wave_total = before - sg_rank + (sg_idx == 7u ? sg_total : 0u);
    if (is_tie && before < shared_wanted) {
      atomic_fetch_or_explicit(&atomic_bits[b / 32u], 1u << (b % 32u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint total = 0u;
      for (uint g = 0; g < 8u; ++g) total += atomic_load_explicit(&hist[g], memory_order_relaxed);
      shared_wanted = (total >= shared_wanted) ? 0u : (shared_wanted - total);
    }
    (void)wave_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Always include the open tail block (if any) and compute decode tree row_masks.
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    if ((pos + 1u) % kBlock != 0u) {
      row_mask_bits[tail_block / 32u] |= (1u << (tail_block % 32u));
    }
    if (p.is_tree) {
      const uint anchor = p.first_position[s];
      uint rmask = 0u;
      for (uint rest = tree[row].ancestors; rest; rest &= rest - 1u) {
        const uint r_idx = ctz(rest);
        const uint blk = (anchor + tree[ulong(lr.first) + r_idx].depth) / kBlock;
        if ((row_mask_bits[blk / 32u] >> (blk % 32u)) & 1u) {
          rmask |= (1u << r_idx);
        }
      }
      row_masks[row] = rmask;
    }
  }
}

// 8. Invalidate QSA cache slots for freed, cleared, copied, or extent-released KV pages
//    across all global layers so reused page IDs/addresses never return stale block keys.
//    - clear_all == 1: Grid = ((total_slots + 255) / 256, 1, 1), Threads = (256, 1, 1).
//    - clear_all == 0: Grid = (num_global_layers, 1, 1), Threads = (MUSE_QSA_INVALIDATE_BATCH, 1, 1).
kernel void muse_qsa_invalidate(device MuseQsaPageSlot *cache [[buffer(0)]],
                                constant MuseQsaInvalidateParams &p [[buffer(1)]],
                                uint group_x [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint gid [[thread_position_in_grid]]) {
  if (p.clear_all != 0u) {
    const ulong total_slots = ulong(p.num_global_layers) * p.cache_sets * kWays;
    if (ulong(gid) >= total_slots) return;
    cache[gid].tag = SPLASH_KV_PAGE_ABSENT;
    atomic_store_explicit(&cache[gid].valid_mask, 0u, memory_order_relaxed);
    atomic_store_explicit(&cache[gid].state, 0u, memory_order_relaxed);
    return;
  }
  const uint layer_slot = group_x;
  if (layer_slot >= p.num_global_layers || tid >= p.count) return;
  const SplashKvPage page_entry = p.pages[tid];
  if (page_entry == SPLASH_KV_PAGE_ABSENT) return;
  device MuseQsaPageSlot *layer_cache = cache + ulong(layer_slot) * p.cache_sets * kWays;
  const uint set_mask = p.cache_sets - 1u;
  const uint base = muse_qsa_hash_set(page_entry, set_mask) * kWays;
  for (uint w = 0; w < kWays; ++w) {
    if (layer_cache[base + w].tag == page_entry) {
      layer_cache[base + w].tag = SPLASH_KV_PAGE_ABSENT;
      atomic_store_explicit(&layer_cache[base + w].valid_mask, 0u, memory_order_relaxed);
      atomic_store_explicit(&layer_cache[base + w].state, 0u, memory_order_relaxed);
    }
  }
}
