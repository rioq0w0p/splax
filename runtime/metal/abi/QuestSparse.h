#pragma once

// Training-free Quest QK block-sparse attention ABI for Global NoPE layers
// (Muse Glimmer 1.5: 2 KV heads, 16 query heads per KV head, head dim 128).
// Shared by host dispatch code (ops::PagedAttention) and Metal kernels
// (kernels/shared/quest_sparse.metal).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"

#define SPLASH_QUEST_SINK_PAGES 4u
#define SPLASH_QUEST_RECENT_PAGES 64u
#define SPLASH_QUEST_MIN_BUDGET 128u
#define SPLASH_QUEST_MAX_BUDGET 4096u
#define SPLASH_QUEST_HEAD_DIM 128u
#define SPLASH_QUEST_KV_HEADS 2u
#define SPLASH_QUEST_QUERY_GROUP 16u
#define SPLASH_QUEST_CACHE_SETS 8192u
#define SPLASH_QUEST_CACHE_WAYS 4u
#define SPLASH_QUEST_CACHE_SLOTS (SPLASH_QUEST_CACHE_SETS * SPLASH_QUEST_CACHE_WAYS)
#define SPLASH_QUEST_CACHE_SET_MASK (SPLASH_QUEST_CACHE_SETS - 1u)

// Per-(page, KV head) conservative INT8 bounding box [k_min, k_max]:
// k_min[d] = floor(min_t K[t, d] / scale), k_max[d] = ceil(max_t K[t, d] / scale),
// guaranteeing k_min[d] * scale <= K[t, d] <= k_max[d] * scale for every token t
// in the 32-token page.
struct SplashQuestHeadSummary {
  float scale;
  int8_t k_min[SPLASH_QUEST_HEAD_DIM];
  int8_t k_max[SPLASH_QUEST_HEAD_DIM];
};

static_assert(sizeof(SplashQuestHeadSummary) == 260,
              "Quest head summary is 260 bytes on both sides");

struct SplashQuestPageSlot {
  uint64_t tag; // SplashKvPage (0 = empty)
  uint64_t pad0;
  SplashQuestHeadSummary heads[SPLASH_QUEST_KV_HEADS];
  uint32_t pad1[2];
};

static_assert(sizeof(SplashQuestPageSlot) == 544,
              "Quest page slot is 544 bytes on both sides");

struct SplashQuestBuildSequence {
  uint32_t page_begin;
  uint32_t page_end;
};

struct SplashQuestBuildParams {
  uint32_t sequences;
  uint32_t layer_slot;
  SplashKvLayer kv;
  SplashQuestBuildSequence sequence[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SplashQuestBuildParams) == 16 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Quest build params match on both sides");

struct SplashQuestSelectSequence {
  uint32_t committed_tokens;
  uint32_t row_bound;
  uint32_t stage_row;
  uint32_t chunk_stride;
  uint32_t budget;
  uint32_t tail_pages;
};

struct SplashQuestSelectParams {
  uint32_t sequences;
  uint32_t rows;
  uint32_t layer_slot;
  uint32_t score_stride;
  uint32_t selected_stride;
  uint32_t is_prefill;
  SplashKvLayer kv;
  SplashQuestSelectSequence sequence[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(SplashQuestSelectParams) == 32 + 24 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "Quest select params match on both sides");
