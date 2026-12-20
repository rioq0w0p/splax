// Unit and Metal GPU oracle tests for Muse Glimmer 1.5 QSA Indexer
// (`model/MuseQsaIndexer.{hpp,mm}`, `metal/kernels/shared/muse_qsa.metal`):
//   1. Safetensors validation & loading (HF `model.language_model.layers.<L>.*`
//      and fallback `model.layers.<L>.*`, ONE_PLUS norm pre-biasing, error cases).
//   2. Dynamic threshold bypass (`--qsa-min-context 16384`): returns empty blocks
//      while populating the 4-way pooled-key cache across non-4-aligned chunks
//      (`1501 + 1571 = 3072` tokens), verified against CPU FP32 reference.
//   3. Active QSA scoring + exact top-512 radix selection (`--qsa-min-context 0`):
//      verifies exact popcount (`512` complete, `513` with open tail) and top-512
//      set agreement with CPU FP32 oracle (`sum_h relu(q_h . k_b) / sqrt(128)`).
//   4. Decode speculative verify tree (`muse_qsa_pool_tree`, `muse_qsa_score`,
//      `muse_qsa_select`, `muse_qsa_commit_tree`): verifies block commit to 4-way
//      cache and open-block pending raw key handoff.
//
//   muse-qsa-indexer METALLIB

#include "Bfloat16.hpp"
#include "TestCheckpoint.hpp"
#include "TestFiles.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/KvExtent.h"
#include "metal/abi/MuseQsa.h"
#include "engine/KvPool.hpp"
#include "metal/abi/VerifyTree.h"
#include "model/MuseQsaIndexer.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/PageStorage.hpp"
#include "ops/PagedAttention.hpp"
#include <unordered_map>
#include <unordered_set>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash {
namespace {

constexpr uint32_t kTotalLayers = 8;
constexpr uint64_t kSlidingLayers = 0b0111'0111ULL; // global layers: 3 and 7
constexpr uint32_t kGlobalLayers = 2;
constexpr uint32_t kHidden = 256;
constexpr uint32_t kHeadDim = MUSE_QSA_HEAD_DIM;
constexpr uint32_t kHeads = MUSE_QSA_HEADS;
constexpr uint32_t kProjRows = (kHeads + MUSE_QSA_KV_HEADS) * kHeadDim; // 640
constexpr uint32_t kTotalTokens = 3072; // 768 complete blocks > 512 top_blocks
constexpr uint32_t kChunk1 = 1501;      // intentionally non-4-aligned (leaves 1 pending key)
constexpr uint32_t kChunk2 = kTotalTokens - kChunk1; // 1571

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

uint16_t floatToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  // Round to nearest even.
  const uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

std::vector<uint8_t> packBf16(const std::vector<float> &values) {
  std::vector<uint8_t> out(values.size() * sizeof(uint16_t));
  for (size_t i = 0; i < values.size(); ++i) {
    const uint16_t h = floatToBf16(values[i]);
    std::memcpy(out.data() + i * 2, &h, 2);
  }
  return out;
}

struct SyntheticQsaData final {
  // Per global layer (0 -> layer 3, 1 -> layer 7):
  std::vector<std::vector<float>> qkWeights; // [640 * kHidden] quantized to BF16 values
  std::vector<std::vector<float>> qNormRaw;  // [128] raw BF16 values (before ONE_PLUS)
  std::vector<std::vector<float>> kNormRaw;  // [128] raw BF16 values (before ONE_PLUS)
};

SyntheticQsaData makeSyntheticQsaShard(const std::filesystem::path &path,
                                       const std::string &prefix,
                                       uint32_t seed) {
  SyntheticQsaData data;
  std::mt19937 rng(seed);
  std::normal_distribution<float> distW(0.0f, 1.0f / std::sqrt(float(kHidden)));
  std::normal_distribution<float> distN(0.0f, 0.15f);

  std::vector<test::SyntheticTensor> tensors;
  for (uint32_t layer = 0; layer < kTotalLayers; ++layer) {
    if ((kSlidingLayers >> layer) & 1ULL) continue;
    std::vector<float> qk(kProjRows * kHidden);
    std::vector<float> qn(kHeadDim);
    std::vector<float> kn(kHeadDim);
    for (float &v : qk) v = widenBfloat16(floatToBf16(distW(rng)));
    for (float &v : qn) v = widenBfloat16(floatToBf16(distN(rng)));
    for (float &v : kn) v = widenBfloat16(floatToBf16(distN(rng)));
    const std::string base = prefix + std::to_string(layer) + ".self_attn.indexer.";
    tensors.push_back({base + "index_qk_proj.weight", "BF16", {kProjRows, kHidden}, packBf16(qk)});
    tensors.push_back({base + "q_layernorm.weight", "BF16", {kHeadDim}, packBf16(qn)});
    tensors.push_back({base + "k_layernorm.weight", "BF16", {kHeadDim}, packBf16(kn)});
    data.qkWeights.push_back(std::move(qk));
    data.qNormRaw.push_back(std::move(qn));
    data.kNormRaw.push_back(std::move(kn));
  }
  test::writeSyntheticShard(path, tensors);
  return data;
}

void cpuApplyRmsNormAndPartialRope(std::vector<float> &vec,
                                   const std::vector<float> &rawNorm,
                                   float eps,
                                   uint32_t pos) {
  float sumSq = 0.0f;
  for (uint32_t d = 0; d < kHeadDim; ++d) sumSq += vec[d] * vec[d];
  const float invRms = 1.0f / std::sqrt(sumSq / float(kHeadDim) + eps);
  std::vector<float> normed(kHeadDim);
  for (uint32_t d = 0; d < kHeadDim; ++d) normed[d] = vec[d] * invRms * (1.0f + rawNorm[d]);
  std::vector<float> out = normed;
  for (uint32_t i = 0; i < MUSE_QSA_ROPE_PAIRS; ++i) {
    const float invFreq = std::pow(MUSE_QSA_ROPE_THETA, -2.0f * float(i) / float(MUSE_QSA_ROTARY_DIM));
    const float angle = float(pos) * invFreq;
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    const float x0 = normed[i];
    const float x1 = normed[i + MUSE_QSA_ROPE_PAIRS];
    out[i] = x0 * c - x1 * s;
    out[i + MUSE_QSA_ROPE_PAIRS] = x1 * c + x0 * s;
  }
  vec = std::move(out);
}

void testLoaderAndValidation(metal::MetalBackend &backend) {
  test::TemporaryDirectory dir("muse-qsa-loader-test");

  // 1. Valid HF prefix shard (`model.language_model.layers.<L>.self_attn.indexer.*`).
  const auto hfPath = dir.path() / "hf-qsa.safetensors";
  const SyntheticQsaData hfData = makeSyntheticQsaShard(hfPath, "model.language_model.layers.", 101);
  model::validateMuseQsaIndexerFile(hfPath, kTotalLayers, kSlidingLayers, kHidden);
  const model::MuseQsaWeights weights =
      model::loadMuseQsaIndexer(hfPath, backend, kTotalLayers, kSlidingLayers, kHidden);
  require(static_cast<bool>(weights), "loadMuseQsaIndexer returned empty weights");
  require(weights.layers.size() == kGlobalLayers, "expected 2 global layers");
  require(weights.layers[0].layerIndex == 3 && weights.layers[1].layerIndex == 7, "unexpected global layer indices");
  require(weights.hiddenSize == kHidden, "unexpected hiddenSize");
  // Verify ONE_PLUS norm weights (1.0f + w).
  for (uint32_t slot = 0; slot < kGlobalLayers; ++slot) {
    const auto *qNorm = static_cast<const float *>(weights.layers[slot].qNormOnePlus.contents());
    const auto *kNorm = static_cast<const float *>(weights.layers[slot].kNormOnePlus.contents());
    require(qNorm && kNorm, "norm buffers must be host-readable");
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      require(std::abs(qNorm[d] - (1.0f + hfData.qNormRaw[slot][d])) < 1e-6f, "Q ONE_PLUS norm mismatch");
      require(std::abs(kNorm[d] - (1.0f + hfData.kNormRaw[slot][d])) < 1e-6f, "K ONE_PLUS norm mismatch");
    }
  }

  // 2. Fallback prefix (`model.layers.<L>.self_attn.indexer.*`).
  const auto altPath = dir.path() / "alt-qsa.safetensors";
  (void)makeSyntheticQsaShard(altPath, "model.layers.", 202);
  model::validateMuseQsaIndexerFile(altPath, kTotalLayers, kSlidingLayers, kHidden);

  // 3. Error cases: missing file, wrong shape, wrong dtype, missing layer.
  const auto expectThrows = [](auto &&fn, const char *label) {
    bool threw = false;
    try {
      fn();
    } catch (const std::exception &) {
      threw = true;
    }
    require(threw, std::string("expected validation failure for: ") + label);
  };
  expectThrows([&] { model::validateMuseQsaIndexerFile(dir.path() / "missing.safetensors", kTotalLayers, kSlidingLayers, kHidden); },
               "missing file");
  expectThrows([&] { model::validateMuseQsaIndexerFile(hfPath, kTotalLayers, kSlidingLayers, kHidden * 2); },
               "wrong hiddenSize");
  const auto badShape = dir.path() / "bad-shape.safetensors";
  test::writeSyntheticShard(badShape, {
      {"model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", "BF16", {512, kHidden}},
      {"model.language_model.layers.3.self_attn.indexer.q_layernorm.weight", "BF16", {kHeadDim}},
      {"model.language_model.layers.3.self_attn.indexer.k_layernorm.weight", "BF16", {kHeadDim}},
  });
  expectThrows([&] { model::validateMuseQsaIndexerFile(badShape, kTotalLayers, kSlidingLayers, kHidden); },
               "wrong index_qk_proj rows");
  const auto badDtype = dir.path() / "bad-dtype.safetensors";
  test::writeSyntheticShard(badDtype, {
      {"model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", "F32", {kProjRows, kHidden}},
      {"model.language_model.layers.3.self_attn.indexer.q_layernorm.weight", "BF16", {kHeadDim}},
      {"model.language_model.layers.3.self_attn.indexer.k_layernorm.weight", "BF16", {kHeadDim}},
      {"model.language_model.layers.7.self_attn.indexer.index_qk_proj.weight", "BF16", {kProjRows, kHidden}},
      {"model.language_model.layers.7.self_attn.indexer.q_layernorm.weight", "BF16", {kHeadDim}},
      {"model.language_model.layers.7.self_attn.indexer.k_layernorm.weight", "BF16", {kHeadDim}},
  });
  expectThrows([&] { model::validateMuseQsaIndexerFile(badDtype, kTotalLayers, kSlidingLayers, kHidden); },
               "wrong dtype F32");

  std::printf("PASS: Muse QSA safetensors loader & validator\n");
}

void testGpuOracleAndTreeCommit(metal::MetalBackend &backend) {
  test::TemporaryDirectory dir("muse-qsa-gpu-test");
  const auto shardPath = dir.path() / "qsa.safetensors";
  const SyntheticQsaData synth = makeSyntheticQsaShard(shardPath, "model.language_model.layers.", 303);
  const model::MuseQsaWeights weights =
      model::loadMuseQsaIndexer(shardPath, backend, kTotalLayers, kSlidingLayers, kHidden);
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);

  constexpr uint32_t kContextTokens = 4096;
  constexpr uint32_t kLanes = 1;
  constexpr uint32_t kStepRows = 16;
  constexpr uint32_t kMaxPrefillRows = 2048;
  const model::MuseQsaAllocationSizes sizes =
      model::museQsaAllocationSizes(kGlobalLayers, kLanes, kContextTokens, kStepRows, kMaxPrefillRows);
  model::MuseQsaRuntimeBuffers buffers = model::allocateMuseQsaBuffers(backend, sizes);
  buffers.resetCacheAndPending();

  // Generate kTotalTokens + 5 BF16 normalized hidden states (3072 prefill + 5 decode tree tokens).
  constexpr uint32_t kTreeRows = 5;
  constexpr uint32_t kAllTokens = kTotalTokens + kTreeRows;
  std::mt19937 rng(404);
  std::normal_distribution<float> distX(0.0f, 1.0f);
  std::vector<float> hiddenF32(kAllTokens * kHidden);
  std::vector<uint16_t> hiddenBf16(kAllTokens * kHidden);
  for (size_t i = 0; i < hiddenF32.size(); ++i) {
    hiddenBf16[i] = floatToBf16(distX(rng));
    hiddenF32[i] = widenBfloat16(hiddenBf16[i]);
  }

  // CPU FP32 reference for global slot 0 (layer 3).
  const auto &W = synth.qkWeights[0];
  const auto &qNormRaw = synth.qNormRaw[0];
  const auto &kNormRaw = synth.kNormRaw[0];

  auto cpuRawKey = [&](uint32_t tok) {
    std::vector<float> k(kHeadDim, 0.0f);
    const float *x = hiddenF32.data() + uint64_t{tok} * kHidden;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float *w = W.data() + uint64_t{kHeads * kHeadDim + d} * kHidden;
      float acc = 0.0f;
      for (uint32_t j = 0; j < kHidden; ++j) acc += x[j] * w[j];
      k[d] = acc;
    }
    return k;
  };
  auto cpuQueries = [&](uint32_t tok) {
    std::array<std::vector<float>, kHeads> qs;
    const float *x = hiddenF32.data() + uint64_t{tok} * kHidden;
    for (uint32_t h = 0; h < kHeads; ++h) {
      qs[h].assign(kHeadDim, 0.0f);
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        const float *w = W.data() + uint64_t{h * kHeadDim + d} * kHidden;
        float acc = 0.0f;
        for (uint32_t j = 0; j < kHidden; ++j) acc += x[j] * w[j];
        qs[h][d] = acc;
      }
      cpuApplyRmsNormAndPartialRope(qs[h], qNormRaw, 1e-5f, tok);
    }
    return qs;
  };

  constexpr uint32_t kTotalBlocks = kTotalTokens / MUSE_QSA_COMPRESS_RATIO; // 768
  std::vector<std::vector<float>> cpuRawKeys(kAllTokens);
  for (uint32_t t = 0; t < kAllTokens; ++t) cpuRawKeys[t] = cpuRawKey(t);
  std::vector<std::vector<float>> cpuBlockKeys(kTotalBlocks + 1); // +1 for block 768 from tree
  for (uint32_t b = 0; b <= kTotalBlocks; ++b) {
    std::vector<float> mean(kHeadDim, 0.0f);
    for (uint32_t t = 0; t < MUSE_QSA_COMPRESS_RATIO; ++t) {
      for (uint32_t d = 0; d < kHeadDim; ++d) mean[d] += cpuRawKeys[b * MUSE_QSA_COMPRESS_RATIO + t][d];
    }
    for (float &v : mean) v *= 0.25f;
    cpuApplyRmsNormAndPartialRope(mean, kNormRaw, SPLASH_RMS_EPSILON, b * MUSE_QSA_COMPRESS_RATIO);
    cpuBlockKeys[b] = std::move(mean);
  }

  // Page table with distinct non-zero SplashKvPage tags (1..128).
  constexpr uint32_t kNumPages = 128;
  metal::MetalBuffer pageTableBuf =
      backend.allocateBuffer(kNumPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "qsa-test-pt");
  auto *pt = static_cast<SplashKvPage *>(pageTableBuf.contents());
  for (uint32_t p = 0; p < kNumPages; ++p) pt[p] = SplashKvPage{p + 1000u};
  const std::array<metal::MetalBuffer, 1> ptArr{pageTableBuf};
  const ops::LaneTable basePageTables = ops::laneTable({ptArr});

  metal::MetalBuffer laneRowsBuf =
      backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "qsa-test-lr");
  metal::MetalBuffer inputBuf =
      backend.allocateBuffer(uint64_t{kMaxPrefillRows} * kHidden * sizeof(uint16_t), metal::BufferStorage::Shared,
                             "qsa-test-in");
  buffers.mask = backend.allocateBuffer(sizes.maskBytes, metal::BufferStorage::Shared, "qsa-test-mask-rb");
  buffers.rowMasks =
      backend.allocateBuffer(sizes.rowMasksBytes, metal::BufferStorage::Shared, "qsa-test-rm-rb");

  // Helper to run one prefill chunk on global slot 0.
  auto runPrefillChunk = [&](uint32_t firstPos, uint32_t rows, uint32_t minContextTokens) {
    std::memcpy(inputBuf.contents(), hiddenBf16.data() + uint64_t{firstPos} * kHidden,
                uint64_t{rows} * kHidden * sizeof(uint16_t));
    *static_cast<SplashLaneRows *>(laneRowsBuf.contents()) = SplashLaneRows{.first = 0, .rows = rows};
    metal::CommandGraph graph;
    const std::array<model::MuseQsaStepSequence, 1> seqs{
        model::MuseQsaStepSequence{0, 0, rows, firstPos, kv::attentionLists(rows)}};
    const auto blocks = model::addMuseQsaStep(backend, graph, plans.linear(), weights, buffers, 0, inputBuf,
                                              basePageTables, laneRowsBuf, {}, seqs, rows, minContextTokens, false);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    return blocks;
  };

  // --- Phase A: Dynamic threshold bypass (minContextTokens = 16384) across non-4-aligned chunks 1501 + 1571 ---
  const auto bypass1 = runPrefillChunk(0, kChunk1, MUSE_QSA_DEFAULT_MIN_CONTEXT);
  require(bypass1.empty(), "chunk 1 below 16K threshold must bypass sparse attention");
  const auto bypass2 = runPrefillChunk(kChunk1, kChunk2, MUSE_QSA_DEFAULT_MIN_CONTEXT);
  require(bypass2.empty(), "chunk 2 below 16K threshold must bypass sparse attention");

  // Verify every one of the 768 pooled block keys in the 4-way cache matches CPU FP32 oracle!
  const auto *cacheSlots = static_cast<const MuseQsaPageSlot *>(buffers.cache.contents());
  const uint32_t setMask = sizes.cacheSets - 1u;
  double maxKeyErr = 0.0, sumKeyErr = 0.0;
  uint64_t keyElems = 0;
  for (uint32_t b = 0; b < kTotalBlocks; ++b) {
    const uint32_t pg = b / MUSE_QSA_PAGE_BLOCKS;
    const uint32_t bInPage = b % MUSE_QSA_PAGE_BLOCKS;
    const SplashKvPage tag = pt[pg];
    uint64_t h = tag;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    const uint32_t setIdx = static_cast<uint32_t>(h) & setMask;
    const MuseQsaPageSlot *found = nullptr;
    for (uint32_t w = 0; w < MUSE_QSA_CACHE_WAYS; ++w) {
      const MuseQsaPageSlot &slot = cacheSlots[setIdx * MUSE_QSA_CACHE_WAYS + w];
      if (slot.tag == tag) {
        found = &slot;
        break;
      }
    }
    require(found != nullptr, "cached page missing for block " + std::to_string(b));
    require(((found->valid_mask >> bInPage) & 1u) != 0u,
            "valid_mask bit missing for block " + std::to_string(b));
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float gpuVal = widenBfloat16(found->keys[bInPage * kHeadDim + d]);
      const float refVal = cpuBlockKeys[b][d];
      const double err = std::abs(gpuVal - refVal);
      maxKeyErr = std::max(maxKeyErr, err);
      sumKeyErr += err;
      ++keyElems;
    }
  }
  const double meanKeyErr = sumKeyErr / double(keyElems);
  std::printf("PASS: Muse QSA bypass cache oracle (768 blocks across 1501+1571 split): mean|d|=%.5f max|d|=%.5f\n",
              meanKeyErr, maxKeyErr);
  require(meanKeyErr < 0.01 && maxKeyErr < 0.08, "pooled block keys diverged from CPU FP32 oracle");

  // --- Phase B: Active QSA sparse selection (minContextTokens = 0) on chunk 2 (1501..3071) ---
  buffers.resetCacheAndPending();
  // Chunk 1 has 375 blocks <= 512 top_blocks -> takes dense bypass while populating blocks 0..374 + 1 pending key.
  const auto active1 = runPrefillChunk(0, kChunk1, 0);
  require(active1.empty(), "chunk 1 (375 blocks <= 512) must take dense bypass");
  // Chunk 2 reaches 768 blocks > 512 -> runs full QSA project + pool + score + top-512 select + block lists!
  const auto active2 = runPrefillChunk(kChunk1, kChunk2, 0);
  require(active2.size() == 1 && static_cast<bool>(active2[0].lists), "chunk 2 must produce sparse block lists");

  const auto *maskData = static_cast<const uint32_t *>(buffers.mask.contents());
  auto maskBit = [&](uint32_t row, uint32_t blk) -> bool {
    const uint32_t word = maskData[uint64_t{row} * sizes.maskWords + (blk / 32u)];
    return ((word >> (blk % 32u)) & 1u) != 0u;
  };
  auto rowPopcount = [&](uint32_t row) -> uint32_t {
    uint32_t total = 0;
    for (uint32_t w = 0; w < sizes.maskWords; ++w)
      total += static_cast<uint32_t>(__builtin_popcount(maskData[uint64_t{row} * sizes.maskWords + w]));
    return total;
  };

  // Verify exact popcounts across all 1571 rows of chunk 2!
  for (uint32_t r = 0; r < kChunk2; ++r) {
    const uint32_t pos = kChunk1 + r;
    const uint32_t complete = (pos + 1u) / MUSE_QSA_COMPRESS_RATIO;
    const uint32_t tailBlock = pos / MUSE_QSA_COMPRESS_RATIO;
    const bool hasOpenTail = ((pos + 1u) % MUSE_QSA_COMPRESS_RATIO) != 0u;
    const uint32_t expectedPop =
        (complete <= MUSE_QSA_TOP_BLOCKS) ? (tailBlock + 1u) : (MUSE_QSA_TOP_BLOCKS + (hasOpenTail ? 1u : 0u));
    const uint32_t gotPop = rowPopcount(r);
    require(gotPop == expectedPop,
            "popcount mismatch at pos " + std::to_string(pos) + ": got " + std::to_string(gotPop) +
                ", expected " + std::to_string(expectedPop));
    if (hasOpenTail) {
      require(maskBit(r, tailBlock), "open tail block must always be selected at pos " + std::to_string(pos));
    }
  }

  // Compare GPU top-512 sets against CPU FP32 oracle at sampled rows past 2048.
  double minAgreement = 1.0;
  for (const uint32_t pos : {2051u, 2052u, 2500u, 3070u, 3071u}) {
    const uint32_t r = pos - kChunk1;
    const uint32_t complete = (pos + 1u) / MUSE_QSA_COMPRESS_RATIO;
    const auto qs = cpuQueries(pos);
    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(complete);
    const float invSqrtD = 1.0f / std::sqrt(float(kHeadDim));
    for (uint32_t b = 0; b < complete; ++b) {
      float sum = 0.0f;
      for (uint32_t h = 0; h < kHeads; ++h) {
        float dval = 0.0f;
        for (uint32_t d = 0; d < kHeadDim; ++d) dval += qs[h][d] * cpuBlockKeys[b][d];
        sum += std::max(0.0f, dval);
      }
      scored.emplace_back(sum * invSqrtD, b);
    }
    std::sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
      if (a.first != b.first) return a.first > b.first;
      return a.second < b.second;
    });
    uint32_t overlap = 0;
    for (uint32_t i = 0; i < MUSE_QSA_TOP_BLOCKS; ++i) {
      if (maskBit(r, scored[i].second)) ++overlap;
    }
    const double agree = double(overlap) / double(MUSE_QSA_TOP_BLOCKS);
    minAgreement = std::min(minAgreement, agree);
  }
  std::printf("PASS: Muse QSA top-512 radix select oracle (1571 rows exact popcount, min CPU overlap=%.4f)\n",
              minAgreement);
  require(minAgreement >= 0.98, "GPU top-512 selection diverged from CPU FP32 oracle");

  // --- Phase C: Decode verify tree pool + score + select + addMuseQsaCommit ---
  std::memcpy(inputBuf.contents(), hiddenBf16.data() + uint64_t{kTotalTokens} * kHidden,
              uint64_t{kTreeRows} * kHidden * sizeof(uint16_t));
  *static_cast<SplashLaneRows *>(laneRowsBuf.contents()) = SplashLaneRows{.first = 0, .rows = kTreeRows};
  metal::MetalBuffer treeBuf =
      backend.allocateBuffer(kTreeRows * sizeof(SplashTreeRow), metal::BufferStorage::Shared, "qsa-test-tree");
  auto *treeRows = static_cast<SplashTreeRow *>(treeBuf.contents());
  for (uint32_t i = 0; i < kTreeRows; ++i) {
    treeRows[i] = SplashTreeRow{.ancestors = (1u << (i + 1u)) - 1u,
                                .parent = static_cast<uint16_t>(i ? i - 1u : 0u),
                                .depth = static_cast<uint16_t>(i)};
  }
  metal::MetalBuffer pathsBuf =
      backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared, "qsa-test-paths");
  *static_cast<uint32_t *>(pathsBuf.contents()) = (1u << kTreeRows) - 1u; // accept all 5 rows

  {
    metal::CommandGraph graph;
    const std::array<model::MuseQsaStepSequence, 1> seqs{
        model::MuseQsaStepSequence{0, 0, kTreeRows, kTotalTokens, kv::attentionLists(kTreeRows)}};
    const auto blocks = model::addMuseQsaStep(backend, graph, plans.linear(), weights, buffers, 0, inputBuf,
                                              basePageTables, laneRowsBuf, treeBuf, seqs, kTreeRows, 0, true);
    require(blocks.size() == 1 && static_cast<bool>(blocks[0].rowMasks), "decode tree must produce rowMasks");
    const std::array<uint32_t, 1> laneIds{0};
    const std::array<uint32_t, 1> firstPositions{kTotalTokens};
    model::addMuseQsaCommit(graph, buffers, basePageTables, pathsBuf, laneRowsBuf, laneIds, firstPositions);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }

  // Row 3 is pos 3075 (completes block 768 -> popcount 512), row 4 is pos 3076 (opens block 769 -> popcount 513).
  require(rowPopcount(3) == MUSE_QSA_TOP_BLOCKS, "decode tree row 3 popcount must be 512");
  require(rowPopcount(4) == MUSE_QSA_TOP_BLOCKS + 1u, "decode tree row 4 popcount must be 513");
  const auto *rm = static_cast<const uint32_t *>(buffers.rowMasks.contents());
  require(((rm[4] >> 4u) & 1u) != 0u, "decode tree row 4 must attend to itself (open tail block)");

  // Verify block 768 (page 96, block 0) was committed into the 4-way cache and matches CPU oracle!
  const uint32_t page96 = kTotalBlocks / MUSE_QSA_PAGE_BLOCKS;
  const SplashKvPage tag96 = pt[page96];
  uint64_t h96 = tag96;
  h96 ^= h96 >> 33;
  h96 *= 0xff51afd7ed558ccdULL;
  h96 ^= h96 >> 33;
  const uint32_t set96 = static_cast<uint32_t>(h96) & setMask;
  const MuseQsaPageSlot *slot96 = nullptr;
  for (uint32_t w = 0; w < MUSE_QSA_CACHE_WAYS; ++w) {
    if (cacheSlots[set96 * MUSE_QSA_CACHE_WAYS + w].tag == tag96) {
      slot96 = &cacheSlots[set96 * MUSE_QSA_CACHE_WAYS + w];
      break;
    }
  }
  require(slot96 != nullptr && (slot96->valid_mask & 1u) != 0u, "block 768 was not committed to 4-way cache");
  double commitErr = 0.0;
  for (uint32_t d = 0; d < kHeadDim; ++d) {
    commitErr += std::abs(widenBfloat16(slot96->keys[d]) - cpuBlockKeys[kTotalBlocks][d]);
  }
  commitErr /= double(kHeadDim);
  // Verify pending slot 0 holds row 4's (pos 3076) raw key!
  const auto *pendingData = static_cast<const uint16_t *>(buffers.pending.contents());
  double pendingErr = 0.0;
  for (uint32_t d = 0; d < kHeadDim; ++d) {
    pendingErr += std::abs(widenBfloat16(pendingData[d]) - cpuRawKeys[kTotalTokens + 4][d]);
  }
  pendingErr /= double(kHeadDim);
  std::printf("PASS: Muse QSA decode tree & commit oracle (commit mean|d|=%.5f, pending mean|d|=%.5f)\n",
              commitErr, pendingErr);
  require(commitErr < 0.01 && pendingErr < 0.02, "committed block key or pending raw key diverged from CPU oracle");
}

uint32_t hashQsaSet(SplashKvPage page, uint32_t setMask) {
  uint64_t h = page;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return static_cast<uint32_t>(h) & setMask;
}

uint32_t hashQsaWay(SplashKvPage page) {
  uint64_t h = page ^ (page >> 17);
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return static_cast<uint32_t>(h) & (MUSE_QSA_CACHE_WAYS - 1u);
}

// Compute expected pooled BF16 key for a constant-value input block (all 4 tokens equal `rawVal[d]`
// with ONE_PLUS norm = 1.0 + 0.0 = 1.0, rotated at `blkFirst`).
std::vector<uint16_t> expectedPooledKey(const std::vector<float> &rawVal, uint32_t blkFirst) {
  std::vector<float> v = rawVal;
  const std::vector<float> zeroNorm(kHeadDim, 0.0f);
  cpuApplyRmsNormAndPartialRope(v, zeroNorm, SPLASH_RMS_EPSILON, blkFirst);
  std::vector<uint16_t> out(kHeadDim);
  for (uint32_t d = 0; d < kHeadDim; ++d) out[d] = floatToBf16(v[d]);
  return out;
}

void testSetFullEvictionConcurrency(metal::MetalBackend &backend) {
  const model::MuseQsaAllocationSizes sizes =
      model::museQsaAllocationSizes(kGlobalLayers, 8, 2048, 32, 256);
  model::MuseQsaRuntimeBuffers buffers = model::allocateMuseQsaBuffers(backend, sizes);
  const uint32_t setMask = sizes.cacheSets - 1u;
  constexpr uint32_t kTargetSet = 17u;

  // Find 4 initial pages (P0..P3) hashing to kTargetSet, and 8 evicting pages (E0..E7)
  // hashing to kTargetSet where E0..E3 ALL share the exact same initial victim way (way 0)
  // so concurrent threadgroups contend on the exact same victim slot!
  std::vector<SplashKvPage> initPages;
  std::vector<SplashKvPage> victimZeroPages;
  for (uint64_t candidate = 0x10000ULL; initPages.size() < 4 || victimZeroPages.size() < 8; candidate += 1) {
    if (hashQsaSet(candidate, setMask) != kTargetSet) continue;
    if (initPages.size() < 4) {
      initPages.push_back(candidate);
    } else if (hashQsaWay(candidate) == 0u) {
      victimZeroPages.push_back(candidate);
    }
  }

  metal::MetalBuffer kNormBuf =
      backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "qsa-evict-knorm");
  auto *kn = static_cast<float *>(kNormBuf.contents());
  for (uint32_t d = 0; d < kHeadDim; ++d) kn[d] = 1.0f; // ONE_PLUS = 1.0 + 0.0

  // Give every page tag a distinct, orthogonal-ish pattern across dims so mixing any two
  // pages' keys is immediately detected.
  std::vector<SplashKvPage> allTags;
  allTags.insert(allTags.end(), initPages.begin(), initPages.end());
  allTags.insert(allTags.end(), victimZeroPages.begin(), victimZeroPages.end());
  std::unordered_map<SplashKvPage, std::vector<float>> tagRaw;
  std::unordered_map<SplashKvPage, std::array<std::vector<uint16_t>, MUSE_QSA_PAGE_BLOCKS>> tagExpected;
  for (size_t idx = 0; idx < allTags.size(); ++idx) {
    std::vector<float> raw(kHeadDim, 0.0f);
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const float phase = float(idx + 1) * 0.37f + float(d) * 0.11f;
      raw[d] = widenBfloat16(floatToBf16(std::sin(phase) + 0.25f * float(idx + 1)));
    }
    std::array<std::vector<uint16_t>, MUSE_QSA_PAGE_BLOCKS> blocks{};
    for (uint32_t b = 0; b < MUSE_QSA_PAGE_BLOCKS; ++b) {
      blocks[b] = expectedPooledKey(raw, b * MUSE_QSA_COMPRESS_RATIO);
    }
    tagRaw[allTags[idx]] = std::move(raw);
    tagExpected[allTags[idx]] = std::move(blocks);
  }

  constexpr uint32_t kSeqs = 4;
  constexpr uint32_t kRowsPerSeq = SPLASH_TARGET_KV_BLOCK_TOKENS; // 32 tokens = 1 full page (8 blocks)
  metal::MetalBuffer keysBuf = backend.allocateBuffer(
      uint64_t{kSeqs} * kRowsPerSeq * kHeadDim * sizeof(uint16_t), metal::BufferStorage::Shared, "qsa-evict-keys");
  metal::MetalBuffer laneRowsBuf =
      backend.allocateBuffer(kSeqs * sizeof(SplashLaneRows), metal::BufferStorage::Shared, "qsa-evict-lr");
  std::vector<metal::MetalBuffer> ptBufs;
  for (uint32_t s = 0; s < kSeqs; ++s) {
    ptBufs.push_back(backend.allocateBuffer(sizeof(SplashKvPage), metal::BufferStorage::Shared, "qsa-evict-pt"));
  }

  auto dispatchFourPages = [&](const std::array<SplashKvPage, kSeqs> &tags) {
    auto *kd = static_cast<uint16_t *>(keysBuf.contents());
    auto *lr = static_cast<SplashLaneRows *>(laneRowsBuf.contents());
    MuseQsaPoolPrefillParams params{};
    params.sequences = kSeqs;
    params.rows = kSeqs * kRowsPerSeq;
    params.layer_slot = 0;
    params.num_global_layers = sizes.globalLayers;
    params.cache_sets = sizes.cacheSets;
    params.rope_theta = MUSE_QSA_ROPE_THETA;
    for (uint32_t s = 0; s < kSeqs; ++s) {
      *static_cast<SplashKvPage *>(ptBufs[s].contents()) = tags[s];
      lr[s] = SplashLaneRows{.first = s * kRowsPerSeq, .rows = kRowsPerSeq};
      params.lane_id[s] = s;
      params.first_position[s] = 0;
      params.page_begin[s] = 0;
      params.page_end[s] = 1;
      const auto &raw = tagRaw.at(tags[s]);
      for (uint32_t t = 0; t < kRowsPerSeq; ++t) {
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          kd[(uint64_t{s * kRowsPerSeq + t}) * kHeadDim + d] = floatToBf16(raw[d]);
        }
      }
    }
    const ops::LaneTable table = ops::laneTable({ptBufs});
    metal::CommandGraph graph;
    graph.add("muse_qsa_pool_prefill", {keysBuf, buffers.pending, kNormBuf, buffers.cache, laneRowsBuf},
              params, {1, 1, kSeqs}, {kHeadDim, 1, 1});
    graph.addresses(table);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  };

  const auto *cacheSlots = static_cast<const MuseQsaPageSlot *>(buffers.cache.contents());
  auto verifySetInvariants = [&](const std::string &phase, uint32_t expectedPublished) {
    const uint32_t base = kTargetSet * MUSE_QSA_CACHE_WAYS;
    std::unordered_set<SplashKvPage> seen;
    uint32_t published = 0;
    for (uint32_t w = 0; w < MUSE_QSA_CACHE_WAYS; ++w) {
      const MuseQsaPageSlot &slot = cacheSlots[base + w];
      require(slot.state == 0u || slot.state == 2u,
              phase + ": way " + std::to_string(w) + " left in non-quiescent state " + std::to_string(slot.state));
      if (slot.state == 0u) continue;
      ++published;
      require(tagExpected.count(slot.tag) == 1, phase + ": unknown corrupted tag in way " + std::to_string(w));
      require(seen.insert(slot.tag).second, phase + ": duplicate tag across ways in set");
      require(slot.valid_mask == 0xFFu,
              phase + ": expected full valid_mask 0xFF, got " + std::to_string(slot.valid_mask));
      const auto &expBlocks = tagExpected.at(slot.tag);
      for (uint32_t b = 0; b < MUSE_QSA_PAGE_BLOCKS; ++b) {
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          const float got = widenBfloat16(slot.keys[b * kHeadDim + d]);
          const float exp = widenBfloat16(expBlocks[b][d]);
          require(std::abs(got - exp) < 0.03f,
                  phase + ": corrupted key data in way " + std::to_string(w) + " block " + std::to_string(b));
        }
      }
    }
    require(published == expectedPublished,
            phase + ": expected " + std::to_string(expectedPublished) + " published ways, got " +
                std::to_string(published));
  };

  // Fill all 4 ways of kTargetSet.
  dispatchFourPages({initPages[0], initPages[1], initPages[2], initPages[3]});
  verifySetInvariants("init-fill", 4);

  // Repeatedly launch 4 concurrent evictors that ALL hash to kTargetSet AND ALL pick victim way 0.
  for (uint32_t round = 0; round < 16; ++round) {
    const uint32_t off = (round & 1u) * 4u;
    dispatchFourPages({victimZeroPages[off + 0], victimZeroPages[off + 1],
                       victimZeroPages[off + 2], victimZeroPages[off + 3]});
    verifySetInvariants("evict-round-" + std::to_string(round), 4);
  }
  std::printf("PASS: Muse QSA atomic set-full eviction concurrency (16 rounds x 4 colliding victim-way threadgroups)\n");
}

void testConcurrentValidMaskUpdates(metal::MetalBackend &backend) {
  const model::MuseQsaAllocationSizes sizes =
      model::museQsaAllocationSizes(kGlobalLayers, 8, 2048, 32, 256);
  model::MuseQsaRuntimeBuffers buffers = model::allocateMuseQsaBuffers(backend, sizes);
  const uint32_t setMask = sizes.cacheSets - 1u;
  constexpr SplashKvPage kSharedTag = 0x20000ULL | 5u;

  metal::MetalBuffer kNormBuf =
      backend.allocateBuffer(kHeadDim * sizeof(float), metal::BufferStorage::Shared, "qsa-mask-knorm");
  auto *kn = static_cast<float *>(kNormBuf.contents());
  for (uint32_t d = 0; d < kHeadDim; ++d) kn[d] = 1.0f;

  // Build 8 distinct block patterns (blocks 0..7) for the shared page.
  std::array<std::vector<float>, MUSE_QSA_PAGE_BLOCKS> blockRaw{};
  std::array<std::vector<uint16_t>, MUSE_QSA_PAGE_BLOCKS> blockExp{};
  for (uint32_t b = 0; b < MUSE_QSA_PAGE_BLOCKS; ++b) {
    blockRaw[b].resize(kHeadDim);
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      blockRaw[b][d] = widenBfloat16(floatToBf16(std::cos(float(b + 1) * 0.53f + float(d) * 0.07f)));
    }
    blockExp[b] = expectedPooledKey(blockRaw[b], b * MUSE_QSA_COMPRESS_RATIO);
  }

  constexpr uint32_t kConcurrentSeqs = MUSE_QSA_PAGE_BLOCKS - 1u; // 7 concurrent writers for blocks 1..7
  metal::MetalBuffer keysBuf = backend.allocateBuffer(
      uint64_t{MUSE_QSA_PAGE_BLOCKS} * MUSE_QSA_COMPRESS_RATIO * kHeadDim * sizeof(uint16_t),
      metal::BufferStorage::Shared, "qsa-mask-keys");
  metal::MetalBuffer laneRowsBuf = backend.allocateBuffer(
      kConcurrentSeqs * sizeof(SplashLaneRows), metal::BufferStorage::Shared, "qsa-mask-lr");
  std::vector<metal::MetalBuffer> ptBufs;
  for (uint32_t s = 0; s < kConcurrentSeqs; ++s) {
    ptBufs.push_back(backend.allocateBuffer(sizeof(SplashKvPage), metal::BufferStorage::Shared, "qsa-mask-pt"));
    *static_cast<SplashKvPage *>(ptBufs[s].contents()) = kSharedTag;
  }

  const auto *cacheSlots = static_cast<const MuseQsaPageSlot *>(buffers.cache.contents());
  const uint32_t setIdx = hashQsaSet(kSharedTag, setMask);

  for (uint32_t iter = 0; iter < 32; ++iter) {
    buffers.resetCacheAndPending();
    auto *kd = static_cast<uint16_t *>(keysBuf.contents());
    auto *lr = static_cast<SplashLaneRows *>(laneRowsBuf.contents());

    // Step 1: Publish block 0 (tokens 0..3) so kSharedTag is published (state == 2, valid_mask == 0x01).
    for (uint32_t t = 0; t < MUSE_QSA_COMPRESS_RATIO; ++t) {
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        kd[t * kHeadDim + d] = floatToBf16(blockRaw[0][d]);
      }
    }
    lr[0] = SplashLaneRows{.first = 0, .rows = MUSE_QSA_COMPRESS_RATIO};
    {
      MuseQsaPoolPrefillParams p0{};
      p0.sequences = 1;
      p0.rows = MUSE_QSA_COMPRESS_RATIO;
      p0.layer_slot = 0;
      p0.num_global_layers = sizes.globalLayers;
      p0.cache_sets = sizes.cacheSets;
      p0.rope_theta = MUSE_QSA_ROPE_THETA;
      p0.lane_id[0] = 0;
      p0.first_position[0] = 0;
      p0.page_begin[0] = 0;
      p0.page_end[0] = 1;
      const std::array<metal::MetalBuffer, 1> pt0{ptBufs[0]};
      metal::CommandGraph graph;
      graph.add("muse_qsa_pool_prefill", {keysBuf, buffers.pending, kNormBuf, buffers.cache, laneRowsBuf},
                p0, {1, 1, 1}, {kHeadDim, 1, 1});
      graph.addresses(ops::laneTable({pt0}));
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    }

    // Step 2: Launch 7 concurrent threadgroups in ONE dispatch, all updating kSharedTag's
    // disjoint blocks 1..7 simultaneously via atomic_fetch_or_explicit on valid_mask.
    MuseQsaPoolPrefillParams p1{};
    p1.sequences = kConcurrentSeqs;
    p1.rows = kConcurrentSeqs * MUSE_QSA_COMPRESS_RATIO;
    p1.layer_slot = 0;
    p1.num_global_layers = sizes.globalLayers;
    p1.cache_sets = sizes.cacheSets;
    p1.rope_theta = MUSE_QSA_ROPE_THETA;
    for (uint32_t s = 0; s < kConcurrentSeqs; ++s) {
      const uint32_t blk = s + 1u;
      lr[s] = SplashLaneRows{.first = s * MUSE_QSA_COMPRESS_RATIO, .rows = MUSE_QSA_COMPRESS_RATIO};
      p1.lane_id[s] = s;
      p1.first_position[s] = blk * MUSE_QSA_COMPRESS_RATIO;
      p1.page_begin[s] = 0;
      p1.page_end[s] = 1;
      for (uint32_t t = 0; t < MUSE_QSA_COMPRESS_RATIO; ++t) {
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          kd[(s * MUSE_QSA_COMPRESS_RATIO + t) * kHeadDim + d] = floatToBf16(blockRaw[blk][d]);
        }
      }
    }
    {
      metal::CommandGraph graph;
      graph.add("muse_qsa_pool_prefill", {keysBuf, buffers.pending, kNormBuf, buffers.cache, laneRowsBuf},
                p1, {1, 1, kConcurrentSeqs}, {kHeadDim, 1, 1});
      graph.addresses(ops::laneTable({ptBufs}));
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    }

    // Verify all 8 valid_mask bits are present, state returned cleanly to 2, and all 8 keys match.
    const MuseQsaPageSlot *found = nullptr;
    for (uint32_t w = 0; w < MUSE_QSA_CACHE_WAYS; ++w) {
      const MuseQsaPageSlot &slot = cacheSlots[setIdx * MUSE_QSA_CACHE_WAYS + w];
      if (slot.tag == kSharedTag) {
        found = &slot;
        break;
      }
    }
    require(found != nullptr, "shared page slot disappeared on iter " + std::to_string(iter));
    require(found->state == 2u,
            "shared page slot state did not return to 2 (got " + std::to_string(found->state) + ")");
    require(found->valid_mask == 0xFFu,
            "lost valid_mask bit under concurrent updates (got 0x" + std::to_string(found->valid_mask) +
                " on iter " + std::to_string(iter) + ")");
    for (uint32_t b = 0; b < MUSE_QSA_PAGE_BLOCKS; ++b) {
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        const float got = widenBfloat16(found->keys[b * kHeadDim + d]);
        const float exp = widenBfloat16(blockExp[b][d]);
        require(std::abs(got - exp) < 0.03f, "concurrent update corrupted block " + std::to_string(b));
      }
    }
  }
  std::printf("PASS: Muse QSA concurrent atomic valid_mask updates (32 rounds x 7 concurrent writers -> 0xFF)\n");
}

void testPageIdReuseInvalidation(metal::MetalBackend &backend) {
  test::TemporaryDirectory dir("muse-qsa-reuse");
  const auto shardPath = dir.path() / "qsa_reuse.safetensors";
  makeSyntheticQsaShard(shardPath, "model.language_model.layers.", 99u);
  const model::MuseQsaWeights weights =
      model::loadMuseQsaIndexer(shardPath, backend, kTotalLayers, kSlidingLayers, kHidden);
  const ops::ExecutionPlans plans(backend.capabilities(), ops::Int8Activations::Off);

  // Use a real kv::PageStorage + engine::KvPool to exercise releasePage, clearPage, and releaseExtent!
  kv::Layout kvLayout{};
  kvLayout.attentionLayers = 2;
  kvLayout.kvHeads = 1;
  kvLayout.headDimension = 128;
  kvLayout.format = kv::Format::BFloat16;
  const uint32_t extentPages = kvLayout.extentPagesFor(128 * 1024);
  const metal::AllocationAdmission admit = [](uint64_t, const std::function<void()> &allocate) {
    allocate();
    return metal::AllocationResult{};
  };
  kv::PageStorage storage(backend, admit, kvLayout, extentPages * 2, extentPages);
  engine::KvPool kvPool(storage, extentPages);

  constexpr uint32_t kReuseContext = 2560; // 80 pages (> 512 blocks so QSA scoring is active at minContext=0)
  const model::MuseQsaAllocationSizes sizes =
      model::museQsaAllocationSizes(kGlobalLayers, 2, kReuseContext, 16, kReuseContext);
  model::MuseQsaRuntimeBuffers buffers = model::allocateMuseQsaBuffers(backend, sizes);
  // Make scores Shared so we can inspect cache-miss (+1e30f) vs cache-hit scores directly.
  buffers.scores = backend.allocateBuffer(sizes.scoresBytes, metal::BufferStorage::Shared, "qsa-reuse-scores");

  storage.observePageInvalidation([&](std::span<const SplashKvPage> invalidated) {
    buffers.queuePageInvalidations(invalidated);
  });

  const uint32_t setMask = sizes.cacheSets - 1u;
  const auto *cacheSlots = static_cast<const MuseQsaPageSlot *>(buffers.cache.contents());
  auto findSlot = [&](uint32_t layerSlot, SplashKvPage tag) -> const MuseQsaPageSlot * {
    const uint32_t setIdx = hashQsaSet(tag, setMask);
    const MuseQsaPageSlot *layerCache = cacheSlots + uint64_t{layerSlot} * sizes.cacheSets * MUSE_QSA_CACHE_WAYS;
    for (uint32_t w = 0; w < MUSE_QSA_CACHE_WAYS; ++w) {
      if (layerCache[setIdx * MUSE_QSA_CACHE_WAYS + w].state == 2u &&
          layerCache[setIdx * MUSE_QSA_CACHE_WAYS + w].tag == tag) {
        return &layerCache[setIdx * MUSE_QSA_CACHE_WAYS + w];
      }
    }
    return nullptr;
  };

  // Acquire 68 pages (2176 tokens = 544 blocks > 512 top_blocks) from KvPool.
  constexpr uint32_t kPages = 68;
  constexpr uint32_t kTokens = kPages * SPLASH_TARGET_KV_BLOCK_TOKENS; // 2176
  const engine::KvPageAcquisition acq = kvPool.acquirePages(kPages);
  require(acq.granted() && acq.pages.size() == kPages, "KvPool failed to acquire test pages");

  metal::MetalBuffer ptBuf =
      backend.allocateBuffer(kPages * sizeof(SplashKvPage), metal::BufferStorage::Shared, "qsa-reuse-pt");
  storage.writeEntries(acq.pages, 0, ptBuf);
  const auto *ptEntries = static_cast<const SplashKvPage *>(ptBuf.contents());
  const SplashKvPage targetTag = ptEntries[0];
  const uint32_t targetPageId = acq.pages[0];
  require(targetTag != SPLASH_KV_PAGE_ABSENT, "page 0 entry must be non-absent");

  metal::MetalBuffer laneRowsBuf =
      backend.allocateBuffer(sizeof(SplashLaneRows), metal::BufferStorage::Shared, "qsa-reuse-lr");
  metal::MetalBuffer inputBuf = backend.allocateBuffer(
      uint64_t{kTokens} * kHidden * sizeof(uint16_t), metal::BufferStorage::Shared, "qsa-reuse-in");
  auto *inPtr = static_cast<uint16_t *>(inputBuf.contents());
  for (uint32_t i = 0; i < kTokens * kHidden; ++i) {
    inPtr[i] = floatToBf16(0.25f * std::sin(float(i % 997) * 0.03f));
  }

  const std::array<metal::MetalBuffer, 1> ptArr{ptBuf};
  const ops::LaneTable basePageTables = ops::laneTable({ptArr});

  // 1. Populate both global layers (0 and 1) with Request 1's 2176 tokens.
  *static_cast<SplashLaneRows *>(laneRowsBuf.contents()) = SplashLaneRows{.first = 0, .rows = kTokens};
  {
    metal::CommandGraph graph;
    const std::array<model::MuseQsaStepSequence, 1> seqs{
        model::MuseQsaStepSequence{0, 0, kTokens, 0, kv::attentionLists(kTokens)}};
    for (uint32_t gl = 0; gl < kGlobalLayers; ++gl) {
      static_cast<void>(model::addMuseQsaStep(backend, graph, plans.linear(), weights, buffers, gl, inputBuf,
                                              basePageTables, laneRowsBuf, {}, seqs, kTokens, 0, false));
    }
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  require(findSlot(0, targetTag) != nullptr && findSlot(0, targetTag)->valid_mask == 0xFFu,
          "layer 0 slot for page 0 must be populated after Request 1");
  require(findSlot(1, targetTag) != nullptr && findSlot(1, targetTag)->valid_mask == 0xFFu,
          "layer 1 slot for page 0 must be populated after Request 1");

  // 2. Release page 0 in KvPool -> triggers PageStorage::invalidatePages -> queues targetTag!
  //    Then re-acquire page 0 (same page ID and same SplashKvPage tag!) and simulate an SSD/prefix
  //    restore: score a new query token at pos=kTokens WITHOUT re-prefilling page 0.
  kvPool.releasePage(targetPageId, false);
  const engine::KvPageAcquisition reacq = kvPool.acquirePages(1);
  require(reacq.granted() && reacq.pages.size() == 1, "KvPool failed to re-acquire released page");
  require(reacq.pages[0] == targetPageId, "KvPool must reuse freed page ID for reuse test");

  // Run a 4-token prefill step at firstPosition = kTokens - 4 (page 67, leaving page 0 untouched)
  // so addMuseQsaStep flushes the queued invalidation for targetTag BEFORE scoring page 0!
  *static_cast<SplashLaneRows *>(laneRowsBuf.contents()) = SplashLaneRows{.first = 0, .rows = 4};
  {
    metal::CommandGraph graph;
    const std::array<model::MuseQsaStepSequence, 1> seqs{
        model::MuseQsaStepSequence{0, 0, 4, kTokens - 4, kv::attentionLists(4)}};
    static_cast<void>(model::addMuseQsaStep(backend, graph, plans.linear(), weights, buffers, 0, inputBuf,
                                            basePageTables, laneRowsBuf, {}, seqs, 4, 0, false));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  require(findSlot(0, targetTag) == nullptr, "reused page 0 must be invalidated in global layer 0");
  require(findSlot(1, targetTag) == nullptr, "reused page 0 must be invalidated in global layer 1");
  // Verify muse_qsa_score assigned kMissScore (+1e30f) to all 8 blocks of invalidated page 0,
  // while non-invalidated page 1 (blocks 8..15) still returned finite cached scores!
  const auto *scores = static_cast<const float *>(buffers.scores.contents());
  const float *row3Scores = scores + 3 * sizes.scoreStride;
  for (uint32_t b = 0; b < MUSE_QSA_PAGE_BLOCKS; ++b) {
    require(row3Scores[b] >= 1.0e29f,
            "invalidated reused page block " + std::to_string(b) + " returned stale score " +
                std::to_string(row3Scores[b]));
  }
  for (uint32_t b = MUSE_QSA_PAGE_BLOCKS; b < 2 * MUSE_QSA_PAGE_BLOCKS; ++b) {
    require(row3Scores[b] < 1.0e20f,
            "untouched page 1 block " + std::to_string(b) + " should remain a cache hit");
  }

  // 3. Re-populate ONLY blocks 0..1 (8 tokens) of reused page 0 -> valid_mask must be 0x03 (not 0xFF!).
  *static_cast<SplashLaneRows *>(laneRowsBuf.contents()) = SplashLaneRows{.first = 0, .rows = 8};
  {
    metal::CommandGraph graph;
    const std::array<model::MuseQsaStepSequence, 1> seqs{
        model::MuseQsaStepSequence{0, 0, 8, 0, kv::attentionLists(8)}};
    static_cast<void>(model::addMuseQsaStep(backend, graph, plans.linear(), weights, buffers, 0, inputBuf,
                                            basePageTables, laneRowsBuf, {}, seqs, 8, MUSE_QSA_DEFAULT_MIN_CONTEXT,
                                            false));
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const MuseQsaPageSlot *repop = findSlot(0, targetTag);
  require(repop != nullptr && repop->valid_mask == 0x03u,
          "reused page partial prefill must have valid_mask == 0x03, not stale bits");

  // 4. Test KvPool::clearPage -> PageStorage::clearPages invalidation path.
  kvPool.clearPage(targetPageId);
  {
    metal::CommandGraph graph;
    model::flushMuseQsaInvalidations(graph, buffers);
    require(!graph.dispatches().empty(), "clearPage must queue a GPU invalidation dispatch");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  require(findSlot(0, targetTag) == nullptr, "clearPage must invalidate page slot in QSA cache");

  // 5. Test releaseExtent invalidation path: release all pages so extent becomes reclaimable,
  //    verify page 1 (which was still cached) gets invalidated when the extent is released!
  const SplashKvPage page1Tag = ptEntries[1];
  require(findSlot(0, page1Tag) != nullptr, "page 1 should still be cached before release");
  for (uint32_t p : acq.pages) kvPool.releasePage(p, false);
  // Drain the releasePage invalidations first, then manually re-seed page1Tag to specifically test releaseExtent.
  {
    metal::CommandGraph graph;
    model::flushMuseQsaInvalidations(graph, buffers);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  auto *mutSlots = static_cast<MuseQsaPageSlot *>(buffers.cache.contents());
  mutSlots[hashQsaSet(page1Tag, setMask) * MUSE_QSA_CACHE_WAYS].tag = page1Tag;
  mutSlots[hashQsaSet(page1Tag, setMask) * MUSE_QSA_CACHE_WAYS].valid_mask = 0xFFu;
  mutSlots[hashQsaSet(page1Tag, setMask) * MUSE_QSA_CACHE_WAYS].state = 2u;
  const uint64_t reclaimed = kvPool.reclaimEmptyExtents(false, 4);
  require(reclaimed > 0, "expected empty extent to be reclaimed");
  {
    metal::CommandGraph graph;
    model::flushMuseQsaInvalidations(graph, buffers);
    require(!graph.dispatches().empty(), "releaseExtent must queue GPU invalidation");
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  require(findSlot(0, page1Tag) == nullptr, "releaseExtent must invalidate all slots of released extent");

  // 6. Test clearAll GPU path.
  mutSlots[0].tag = 0x99990000ULL;
  mutSlots[0].valid_mask = 0xFFu;
  mutSlots[0].state = 2u;
  {
    metal::CommandGraph graph;
    model::addMuseQsaInvalidate(graph, buffers, {}, true);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  require(mutSlots[0].state == 0u && mutSlots[0].tag == SPLASH_KV_PAGE_ABSENT && mutSlots[0].valid_mask == 0u,
          "clearAll invalidation must zero every cache slot");

  storage.observePageInvalidation({});
  std::printf("PASS: Muse QSA page ID reuse & invalidation (releasePage, clearPage, releaseExtent, clearAll)\n");
}

} // namespace
} // namespace splash

int main(int argc, char **argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s METALLIB\n", argv[0]);
    return 2;
  }
  try {
    splash::metal::MetalBackend backend(argv[1]);
    splash::testLoaderAndValidation(backend);
    splash::testGpuOracleAndTreeCommit(backend);
    splash::testSetFullEvictionConcurrency(backend);
    splash::testConcurrentValidMaskUpdates(backend);
    splash::testPageIdReuseInvalidation(backend);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
