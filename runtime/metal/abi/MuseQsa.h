#pragma once

// Native QSA (Qwen Sparse Attention) block-sparse indexer ABI for
// Muse Glimmer 1.5's 13 Global NoPE layers (indices 3, 7, ..., 51),
// targeting `tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer`
// (`model-qsa-indexer.safetensors`) and `Tamanekokko/shelf` (`feat/muse-glimmer`).
// Shared by host code (`model/MuseQsaIndexer.{hpp,mm}`, `model/MuseGlimmerTarget.cpp`)
// and Metal kernels (`metal/kernels/shared/muse_qsa.metal`).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/PagedAttention.h"
#include "metal/abi/VerifyTree.h"

#define MUSE_QSA_HEADS 4u
#define MUSE_QSA_KV_HEADS 1u
#define MUSE_QSA_HEAD_DIM 128u
#define MUSE_QSA_COMPRESS_RATIO SPLASH_ATTENTION_BLOCK_TOKENS
#define MUSE_QSA_BUDGET_TOKENS 2048u
#define MUSE_QSA_TOP_BLOCKS (MUSE_QSA_BUDGET_TOKENS / MUSE_QSA_COMPRESS_RATIO)
#define MUSE_QSA_ROTARY_DIM 64u
#define MUSE_QSA_ROPE_PAIRS (MUSE_QSA_ROTARY_DIM / 2u)
#define MUSE_QSA_ROPE_THETA 10000000.0f
#define MUSE_QSA_PAGE_BLOCKS (SPLASH_TARGET_KV_BLOCK_TOKENS / MUSE_QSA_COMPRESS_RATIO)
#define MUSE_QSA_PENDING (MUSE_QSA_COMPRESS_RATIO - 1u)
#define MUSE_QSA_CACHE_WAYS 4u
#define MUSE_QSA_DEFAULT_MIN_CONTEXT 16384u

// Kernel tile/workgroup parameters.
#define MUSE_QSA_SCORE_THREADS 256u
#define MUSE_QSA_SCORE_BLOCKS 32u
#define MUSE_QSA_SELECT_THREADS 256u
#define MUSE_QSA_SELECT_BINS 2048u
#define MUSE_QSA_SELECT_BATCH_ROWS 64u
// Slack past a row's tail block that attention_block_lists may read within a tile.
#define MUSE_QSA_TILE_SLACK \
  ((SPLASH_ATTENTION_BLOCK_ROW_BITS + MUSE_QSA_COMPRESS_RATIO - 1u) / MUSE_QSA_COMPRESS_RATIO)

static_assert(MUSE_QSA_COMPRESS_RATIO == 4u, "Muse QSA compress ratio must match 4-token attention blocks");
static_assert(MUSE_QSA_TOP_BLOCKS == 512u, "Muse QSA top blocks is 2048 / 4 = 512");
static_assert(MUSE_QSA_PAGE_BLOCKS == 8u, "32-token KV page holds 8 QSA 4-token blocks");

// One 4-way set-associative cache slot holding all 8 compressed QSA block keys
// (BF16 [8][128]) of one 32-token base KV page for one global layer.
// Keyed by SplashKvPage so prefix-cached pages get immediate cache hits.
struct MuseQsaPageSlot {
  uint64_t tag; // SplashKvPage (0 = empty)
#ifdef __METAL_VERSION__
  atomic_uint valid_mask; // bit b in 0..7 set iff block b in this page is populated
  atomic_uint state;      // 0 = empty, 1 = exclusive in-flight, 2 = published idle, >= 3 = published with (state - 2) active writers
#else
  uint32_t valid_mask; // bit b in 0..7 set iff block b in this page is populated
  uint32_t state;      // 0 = empty, 1 = exclusive in-flight, 2 = published idle, >= 3 = published with (state - 2) active writers
#endif
  uint16_t keys[MUSE_QSA_PAGE_BLOCKS * MUSE_QSA_HEAD_DIM];
};

static_assert(sizeof(MuseQsaPageSlot) == 2064, "MuseQsaPageSlot must be 2064 bytes on both sides");

struct MuseQsaProjectParams {
  uint32_t sequences;
  uint32_t rows;
  uint32_t is_tree;
  float rope_theta;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(MuseQsaProjectParams) == 16 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "MuseQsaProjectParams layout must match on both sides");

struct MuseQsaPoolPrefillParams {
  uint32_t sequences;
  uint32_t rows;
  uint32_t layer_slot;
  uint32_t num_global_layers;
  uint32_t cache_sets;
  float rope_theta;
  uint32_t lane_id[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t page_begin[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t page_end[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(MuseQsaPoolPrefillParams) == 24 + 16 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "MuseQsaPoolPrefillParams layout must match on both sides");

struct MuseQsaPoolTreeParams {
  uint32_t lanes;
  uint32_t rows;
  uint32_t layer_slot;
  uint32_t num_global_layers;
  float rope_theta;
  uint32_t pad0;
  uint32_t lane_id[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(MuseQsaPoolTreeParams) == 24 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "MuseQsaPoolTreeParams layout must match on both sides");

struct MuseQsaCommitParams {
  uint32_t lanes;
  uint32_t num_global_layers;
  uint32_t layer_rows;
  uint32_t cache_sets;
  uint32_t lane_id[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(MuseQsaCommitParams) == 16 + 8 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "MuseQsaCommitParams layout must match on both sides");

struct MuseQsaScoreSelectParams {
  uint32_t sequences;
  uint32_t rows;
  uint32_t layer_slot;
  uint32_t cache_sets;
  uint32_t top_blocks;
  uint32_t min_blocks;
  uint32_t mask_words;
  uint32_t score_stride;
  uint32_t batch_row_offset; // row offset within each sequence (for batched scoring)
  uint32_t batch_rows;       // max rows processed in this score/select batch
  uint32_t is_tree;
  uint32_t pad0;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t row_bound[SPLASH_MAXIMUM_BATCH_WIDTH];
  uint32_t score_row_base[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(MuseQsaScoreSelectParams) == 48 + 12 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "MuseQsaScoreSelectParams layout must match on both sides");

#define MUSE_QSA_INVALIDATE_BATCH 256u

struct MuseQsaInvalidateParams {
  uint32_t count;             // number of valid page tags in pages[0..count-1] (<= MUSE_QSA_INVALIDATE_BATCH)
  uint32_t num_global_layers;
  uint32_t cache_sets;
  uint32_t clear_all;         // 1 = clear every slot in the cache
  SplashKvPage pages[MUSE_QSA_INVALIDATE_BATCH];
};

static_assert(sizeof(MuseQsaInvalidateParams) == 16 + 8 * MUSE_QSA_INVALIDATE_BATCH,
              "MuseQsaInvalidateParams layout must match on both sides");
