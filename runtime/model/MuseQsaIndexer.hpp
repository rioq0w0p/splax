#pragma once

// Standalone QSA (Qwen Sparse Attention) indexer weight loader and GPU runtime
// buffers for Muse Glimmer 1.5 (`--qsa-indexer <path.safetensors>`).
//
// Targets `tamanekokoro/Muse-Glimmer-1.5-30B-QSA-Indexer` (`model-qsa-indexer.safetensors`,
// 39 BF16 tensors across the 13 global layers at indices 3, 7, ..., 51):
//   - model.language_model.layers.<L>.self_attn.indexer.index_qk_proj.weight  [640, hidden] BF16
//   - model.language_model.layers.<L>.self_attn.indexer.q_layernorm.weight    [128] BF16 (ONE_PLUS)
//   - model.language_model.layers.<L>.self_attn.indexer.k_layernorm.weight    [128] BF16 (ONE_PLUS)
// Config: n_heads=4, kv_heads=1, head_dim=128, compress_ratio=4, budget=2048,
// rotary_dim=64, rope_theta=10000000.0, with dynamic threshold bypass (--qsa-min-context).

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/MuseQsa.h"
#include "ops/Linear.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace splash::model {

struct MuseQsaLayerWeights final {
  uint32_t layerIndex = 0;
  // Single contiguous BF16 buffer [640, hiddenSize]; query and key segments are
  // zero-copy views of rows [0..511] and [512..639].
  metal::MetalBuffer qkWeight;
  ops::QuantizedSegment querySegment;
  ops::QuantizedSegment keySegment;
  // FP32 ONE_PLUS weights (1.0f + bf16_w[d]), length MUSE_QSA_HEAD_DIM (128).
  metal::MetalBuffer qNormOnePlus;
  metal::MetalBuffer kNormOnePlus;
};

struct MuseQsaWeights final {
  std::vector<MuseQsaLayerWeights> layers;
  uint32_t hiddenSize = 0;
  uint64_t allocatedBytes = 0;

  [[nodiscard]] explicit operator bool() const noexcept { return !layers.empty(); }
};

// Loads the QSA indexer safetensors shard for the global layers (layers where
// !((slidingLayers >> layer) & 1)) of a Muse Glimmer model with `totalLayers`
// layers and hidden width `hiddenSize`. Validates header, shapes, dtypes and
// converts ONE_PLUS norms to FP32 `1.0f + w`.
[[nodiscard]] MuseQsaWeights loadMuseQsaIndexer(const std::filesystem::path &path,
                                                metal::MetalBackend &backend,
                                                uint32_t totalLayers,
                                                uint64_t slidingLayers,
                                                uint32_t hiddenSize);

// Validates that `path` is a well-formed QSA indexer safetensors file matching
// the global layers and hidden width without allocating GPU buffers (used at
// startup / configuration validation).
void validateMuseQsaIndexerFile(const std::filesystem::path &path,
                                uint32_t totalLayers,
                                uint64_t slidingLayers,
                                uint32_t hiddenSize);

struct MuseQsaAllocationSizes final {
  uint32_t globalLayers = 0;
  uint32_t cacheSets = 0;
  uint32_t scoreRows = 0;
  uint32_t scoreStride = 0;
  uint32_t maskWords = 0;
  uint32_t listStride = 0;
  uint32_t maxPrefillLists = 0;
  uint32_t keyLayerRows = 0;
  uint64_t cacheBytes = 0;
  uint64_t pendingBytes = 0;
  uint64_t projQueryBytes = 0;
  uint64_t projKeyBytes = 0;
  uint64_t queriesBytes = 0;
  uint64_t keysBytes = 0;
  uint64_t blockKeysBytes = 0;
  uint64_t scoresBytes = 0;
  uint64_t maskBytes = 0;
  uint64_t rowMasksBytes = 0;
  uint64_t listsBytes = 0;
  uint64_t listCountsBytes = 0;

  [[nodiscard]] uint64_t totalScratchBytes() const noexcept {
    return cacheBytes + pendingBytes + projQueryBytes + projKeyBytes + queriesBytes + keysBytes +
           blockKeysBytes + scoresBytes + maskBytes + rowMasksBytes + listsBytes + listCountsBytes;
  }
};

[[nodiscard]] MuseQsaAllocationSizes museQsaAllocationSizes(uint32_t globalLayers,
                                                            uint32_t lanes,
                                                            uint32_t contextTokens,
                                                            uint32_t maxStepRows,
                                                            uint32_t maxPrefillRows) noexcept;

struct MuseQsaInvalidationQueue final {
  std::mutex mutex;
  std::vector<SplashKvPage> pages;
  bool clearAll = false;
};

struct MuseQsaRuntimeBuffers final {
  MuseQsaAllocationSizes sizes{};
  metal::MetalBuffer cache;      // [globalLayers][cacheSets * 4] MuseQsaPageSlot
  metal::MetalBuffer pending;    // [lanes][globalLayers][3][128] BF16
  metal::MetalBuffer projQuery;  // [maxRows][512] FP32
  metal::MetalBuffer projKey;    // [maxRows][128] FP32
  metal::MetalBuffer queries;    // [maxRows][4][128] BF16
  metal::MetalBuffer keys;       // [globalLayers * keyLayerRows][128] BF16 (decode) or [maxPrefillRows][128]
  metal::MetalBuffer blockKeys;  // [globalLayers * keyLayerRows][128] BF16 (decode tree)
  metal::MetalBuffer scores;     // [scoreRows][scoreStride] FP32
  metal::MetalBuffer mask;       // [maxRows][maskWords] uint32_t
  metal::MetalBuffer rowMasks;   // [maxRows] uint32_t
  metal::MetalBuffer lists;      // [maxLists][listStride] uint32_t
  metal::MetalBuffer listCounts; // [maxLists] uint32_t
  std::shared_ptr<MuseQsaInvalidationQueue> invalidations;

  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(cache); }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;
  void resetCacheAndPending();
  void queuePageInvalidation(SplashKvPage pageEntry) const;
  void queuePageInvalidations(std::span<const SplashKvPage> pageEntries) const;
};

[[nodiscard]] MuseQsaRuntimeBuffers allocateMuseQsaBuffers(metal::MetalBackend &backend,
                                                           const MuseQsaAllocationSizes &sizes);

struct MuseQsaStepSequence final {
  uint32_t laneId = 0;
  uint32_t rowBegin = 0;
  uint32_t rows = 0;
  uint32_t firstPosition = 0;
  uint32_t attentionLists = 0;
};

// Encodes QSA indexing for one global layer in a prefill or decode step.
// Below `minContextTokens` (dynamic threshold bypass), runs ONLY the 128-row
// key projection and block-key pool (skipping 80% of projection + scoring +
// top-K + block lists) and returns an empty vector so attention runs dense.
// At or above `minContextTokens`, runs full QSA project + pool + score +
// top-512 select + block lists and returns per-sequence AttentionBlocks.
[[nodiscard]] std::vector<ops::AttentionBlocks> addMuseQsaStep(
    metal::MetalBackend &backend,
    metal::CommandGraph &graph,
    const ops::Linear &linear,
    const MuseQsaWeights &weights,
    const MuseQsaRuntimeBuffers &buffers,
    uint32_t globalSlot,
    metal::MetalBuffer normalizedInput,
    const ops::LaneTable &basePageTables,
    metal::MetalBuffer laneRows,
    metal::MetalBuffer tree,
    std::span<const MuseQsaStepSequence> sequences,
    uint32_t totalRows,
    uint32_t minContextTokens,
    bool isDecode);

// Commits accepted decode/verify tree paths into the 4-way QSA key cache and
// updates pending open-block keys for every global layer.
void addMuseQsaInvalidate(metal::CommandGraph &graph,
                          const MuseQsaRuntimeBuffers &buffers,
                          std::span<const SplashKvPage> pageEntries,
                          bool clearAll = false);

void flushMuseQsaInvalidations(metal::CommandGraph &graph,
                               const MuseQsaRuntimeBuffers &buffers);

void addMuseQsaCommit(metal::CommandGraph &graph,
                      const MuseQsaRuntimeBuffers &buffers,
                      const ops::LaneTable &basePageTables,
                      metal::MetalBuffer paths,
                      metal::MetalBuffer laneRows,
                      std::span<const uint32_t> laneIds,
                      std::span<const uint32_t> firstPositions);

} // namespace splash::model
