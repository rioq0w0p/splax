#include "model/MuseQsaIndexer.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "metal/abi/Gguf.h"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

constexpr uint64_t kMaxHeaderBytes = 64ULL << 20;

uint64_t parseInteger(id value) {
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    throw WeightStoreError("QSA indexer safetensors metadata requires an integer");
  const double real = [value doubleValue];
  if (!std::isfinite(real) || real < 0 || real > 9007199254740991.0 || std::floor(real) != real)
    throw WeightStoreError("invalid QSA indexer safetensors integer");
  return [value unsignedLongLongValue];
}

struct ParsedTensor final {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0; // relative to dataOffset
  uint64_t bytes = 0;
};

struct ParsedSafetensors final {
  std::unique_ptr<WeightSource> file;
  std::map<std::string, ParsedTensor, std::less<>> tensors;
};

uint32_t dtypeBytes(const std::string &dtype) {
  if (dtype == "BF16" || dtype == "F16") return 2;
  if (dtype == "F32") return 4;
  throw WeightStoreError("unsupported QSA indexer tensor dtype: " + dtype);
}

ParsedSafetensors openSafetensorsFile(const std::filesystem::path &path) {
  if (path.empty()) throw WeightStoreError("QSA indexer path is empty");
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec)
    throw WeightStoreError("QSA indexer file not found: " + path.string());
  auto file = std::make_unique<WeightSource>(path);
  if (file->bytes() < 8) throw WeightStoreError("truncated QSA indexer safetensors file: " + path.string());

  uint64_t headerBytes = 0;
  readWeightBytes(file->descriptor(), 0, {reinterpret_cast<uint8_t *>(&headerBytes), 8});
  if (!headerBytes || headerBytes > kMaxHeaderBytes || headerBytes > file->bytes() - 8)
    throw WeightStoreError("QSA indexer safetensors header exceeds bounds: " + path.string());
  file->setDataOffset(8 + headerBytes);

  NSMutableData *header = [NSMutableData dataWithLength:static_cast<NSUInteger>(headerBytes)];
  readWeightBytes(file->descriptor(), 8,
                  {static_cast<uint8_t *>(header.mutableBytes), static_cast<size_t>(headerBytes)});
  NSDictionary *index = [NSJSONSerialization JSONObjectWithData:header options:0 error:nil];
  if (![index isKindOfClass:[NSDictionary class]])
    throw WeightStoreError("invalid QSA indexer safetensors JSON header: " + path.string());

  const uint64_t dataBytes = file->bytes() - file->dataOffset();
  ParsedSafetensors parsed;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (id key in index) {
    if (![key isKindOfClass:[NSString class]]) throw WeightStoreError("invalid QSA indexer tensor name");
    if ([key isEqualToString:@"__metadata__"]) continue;
    const std::string name = [key UTF8String];
    id rec = index[key];
    if (![rec isKindOfClass:[NSDictionary class]])
      throw WeightStoreError("invalid QSA indexer tensor entry: " + name);
    id dtypeObj = rec[@"dtype"];
    id shapeObj = rec[@"shape"];
    id offsetsObj = rec[@"data_offsets"];
    if (![dtypeObj isKindOfClass:[NSString class]] || ![shapeObj isKindOfClass:[NSArray class]] ||
        ![offsetsObj isKindOfClass:[NSArray class]] || [offsetsObj count] != 2)
      throw WeightStoreError("malformed QSA indexer tensor descriptor: " + name);

    ParsedTensor t;
    t.dtype = [dtypeObj UTF8String];
    const uint32_t elem = dtypeBytes(t.dtype);
    uint64_t count = 1;
    for (id dim in shapeObj) {
      const uint64_t d = parseInteger(dim);
      if (!checkedMultiply(count, d, count))
        throw WeightStoreError("QSA indexer tensor shape overflow: " + name);
      t.shape.push_back(d);
    }
    const uint64_t begin = parseInteger(offsetsObj[0]);
    const uint64_t end = parseInteger(offsetsObj[1]);
    uint64_t expectedBytes = 0;
    if (!checkedMultiply(count, uint64_t{elem}, expectedBytes) || begin > end || end > dataBytes ||
        end - begin != expectedBytes)
      throw WeightStoreError("QSA indexer tensor data range mismatch: " + name);
    t.offset = begin;
    t.bytes = expectedBytes;
    if (t.bytes) ranges.emplace_back(begin, end);
    if (!parsed.tensors.emplace(name, std::move(t)).second)
      throw WeightStoreError("duplicate QSA indexer tensor: " + name);
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second)
      throw WeightStoreError("overlapping QSA indexer tensor offsets");

  parsed.file = std::move(file);
  return parsed;
}

const ParsedTensor &findLayerTensor(const ParsedSafetensors &parsed, uint32_t layer, std::string_view suffix) {
  const std::string primary =
      "model.language_model.layers." + std::to_string(layer) + ".self_attn.indexer." + std::string(suffix);
  if (const auto it = parsed.tensors.find(primary); it != parsed.tensors.end()) return it->second;
  const std::string fallback =
      "model.layers." + std::to_string(layer) + ".self_attn.indexer." + std::string(suffix);
  if (const auto it = parsed.tensors.find(fallback); it != parsed.tensors.end()) return it->second;
  throw WeightStoreError("missing QSA indexer tensor: " + primary);
}

std::vector<uint32_t> globalLayerIndices(uint32_t totalLayers, uint64_t slidingLayers) {
  std::vector<uint32_t> indices;
  for (uint32_t layer = 0; layer < totalLayers; ++layer) {
    const bool sliding = layer < 64 && ((slidingLayers >> layer) & 1ULL);
    if (!sliding) indices.push_back(layer);
  }
  if (indices.empty()) throw WeightStoreError("model has no global layers for QSA indexer");
  return indices;
}

void validateLayerTensors(const ParsedSafetensors &parsed, uint32_t layer, uint32_t hiddenSize) {
  constexpr uint64_t kQkRows = uint64_t{MUSE_QSA_HEADS + MUSE_QSA_KV_HEADS} * MUSE_QSA_HEAD_DIM; // 640
  const ParsedTensor &qk = findLayerTensor(parsed, layer, "index_qk_proj.weight");
  if (qk.dtype != "BF16" || qk.shape.size() != 2 || qk.shape[0] != kQkRows || qk.shape[1] != hiddenSize)
    throw WeightStoreError("QSA indexer index_qk_proj.weight for layer " + std::to_string(layer) +
                           " must be BF16 [" + std::to_string(kQkRows) + ", " + std::to_string(hiddenSize) + "]");
  for (const std::string_view normName : {"q_layernorm.weight", "k_layernorm.weight"}) {
    const ParsedTensor &norm = findLayerTensor(parsed, layer, normName);
    if ((norm.dtype != "BF16" && norm.dtype != "F32") || norm.shape.size() != 1 ||
        norm.shape[0] != MUSE_QSA_HEAD_DIM)
      throw WeightStoreError("QSA indexer " + std::string(normName) + " for layer " + std::to_string(layer) +
                             " must be BF16/F32 [" + std::to_string(MUSE_QSA_HEAD_DIM) + "]");
  }
}

metal::MetalBuffer loadOnePlusNorm(const WeightSource &file, const ParsedTensor &tensor, metal::MetalBackend &backend,
                                   const std::string &label) {
  std::vector<uint8_t> raw(tensor.bytes);
  readWeightBytes(file.descriptor(), file.dataOffset() + tensor.offset, raw);
  metal::MetalBuffer buf = backend.allocateBuffer(uint64_t{MUSE_QSA_HEAD_DIM} * sizeof(float),
                                                  metal::BufferStorage::Shared, label);
  auto *dst = static_cast<float *>(buf.contents());
  if (tensor.dtype == "BF16") {
    const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
    for (uint32_t d = 0; d < MUSE_QSA_HEAD_DIM; ++d) dst[d] = 1.0f + widenBfloat16(src[d]);
  } else {
    const auto *src = reinterpret_cast<const float *>(raw.data());
    for (uint32_t d = 0; d < MUSE_QSA_HEAD_DIM; ++d) dst[d] = 1.0f + src[d];
  }
  return buf;
}

uint32_t nextPowerOfTwo(uint32_t v) noexcept {
  if (v <= 1u) return 1u;
  return std::bit_ceil(v);
}

} // namespace

void validateMuseQsaIndexerFile(const std::filesystem::path &path,
                                uint32_t totalLayers,
                                uint64_t slidingLayers,
                                uint32_t hiddenSize) {
  const ParsedSafetensors parsed = openSafetensorsFile(path);
  for (const uint32_t layer : globalLayerIndices(totalLayers, slidingLayers)) {
    validateLayerTensors(parsed, layer, hiddenSize);
  }
}

MuseQsaWeights loadMuseQsaIndexer(const std::filesystem::path &path,
                                  metal::MetalBackend &backend,
                                  uint32_t totalLayers,
                                  uint64_t slidingLayers,
                                  uint32_t hiddenSize) {
  const ParsedSafetensors parsed = openSafetensorsFile(path);
  const std::vector<uint32_t> globals = globalLayerIndices(totalLayers, slidingLayers);
  constexpr uint32_t kQueryRows = MUSE_QSA_HEADS * MUSE_QSA_HEAD_DIM;   // 512
  constexpr uint32_t kKeyRows = MUSE_QSA_KV_HEADS * MUSE_QSA_HEAD_DIM;  // 128
  const uint64_t queryBytes = uint64_t{kQueryRows} * hiddenSize * sizeof(uint16_t);
  const uint64_t keyBytes = uint64_t{kKeyRows} * hiddenSize * sizeof(uint16_t);

  MuseQsaWeights result;
  result.hiddenSize = hiddenSize;
  result.layers.reserve(globals.size());

  for (const uint32_t layer : globals) {
    validateLayerTensors(parsed, layer, hiddenSize);
    const ParsedTensor &qk = findLayerTensor(parsed, layer, "index_qk_proj.weight");
    const ParsedTensor &qn = findLayerTensor(parsed, layer, "q_layernorm.weight");
    const ParsedTensor &kn = findLayerTensor(parsed, layer, "k_layernorm.weight");

    MuseQsaLayerWeights lw;
    lw.layerIndex = layer;
    lw.qkWeight = backend.allocateBuffer(qk.bytes, metal::BufferStorage::Shared,
                                         "muse-qsa-qk-L" + std::to_string(layer));
    readWeightBytes(parsed.file->descriptor(), parsed.file->dataOffset() + qk.offset,
                    {static_cast<uint8_t *>(lw.qkWeight.contents()), static_cast<size_t>(qk.bytes)});

    lw.querySegment = ops::QuantizedSegment::rows(
        GGUF_FMT_BF16, kQueryRows, hiddenSize, backend.view(lw.qkWeight, 0, queryBytes));
    lw.keySegment = ops::QuantizedSegment::rows(
        GGUF_FMT_BF16, kKeyRows, hiddenSize, backend.view(lw.qkWeight, queryBytes, keyBytes));
    lw.qNormOnePlus = loadOnePlusNorm(*parsed.file, qn, backend, "muse-qsa-qnorm-L" + std::to_string(layer));
    lw.kNormOnePlus = loadOnePlusNorm(*parsed.file, kn, backend, "muse-qsa-knorm-L" + std::to_string(layer));

    result.allocatedBytes += lw.qkWeight.sizeBytes() + lw.qNormOnePlus.sizeBytes() + lw.kNormOnePlus.sizeBytes();
    result.layers.push_back(std::move(lw));
  }
  return result;
}

MuseQsaAllocationSizes museQsaAllocationSizes(uint32_t globalLayers,
                                              uint32_t lanes,
                                              uint32_t contextTokens,
                                              uint32_t maxStepRows,
                                              uint32_t maxPrefillRows) noexcept {
  if (!globalLayers || !lanes || !contextTokens) return {};
  MuseQsaAllocationSizes s;
  s.globalLayers = globalLayers;
  const uint32_t contextPages = (contextTokens + SPLASH_TARGET_KV_BLOCK_TOKENS - 1u) / SPLASH_TARGET_KV_BLOCK_TOKENS;
  // 4-way cache sized to ~2x contextPages (clamped to [256, 8192] sets -> [1024, 32768] page slots/layer).
  const uint32_t targetSets = std::clamp(nextPowerOfTwo((contextPages + 1u) / 2u), 256u, 8192u);
  s.cacheSets = targetSets;
  const uint32_t maxRows = std::max(maxPrefillRows, maxStepRows);
  const uint32_t maxBlocks = (contextTokens + MUSE_QSA_COMPRESS_RATIO - 1u) / MUSE_QSA_COMPRESS_RATIO +
                             MUSE_QSA_TILE_SLACK + 4u;
  s.scoreRows = MUSE_QSA_SELECT_BATCH_ROWS;
  s.scoreStride = maxBlocks;
  s.maskWords = (maxBlocks + 31u) / 32u;
  s.listStride = kv::attentionListStride(MUSE_QSA_TOP_BLOCKS);
  s.maxPrefillLists = std::max(kv::attentionLists(maxPrefillRows), lanes * kv::attentionLists(SPLASH_TARGET_VERIFY_ROWS));
  s.keyLayerRows = std::max(maxStepRows, 1u);

  const uint64_t prefillKeysRows = maxRows;
  const uint64_t decodeKeysRows = uint64_t{globalLayers} * s.keyLayerRows;
  const uint64_t keyRowsAlloc = std::max(prefillKeysRows, decodeKeysRows);

  s.cacheBytes = uint64_t{globalLayers} * s.cacheSets * MUSE_QSA_CACHE_WAYS * sizeof(MuseQsaPageSlot);
  s.pendingBytes = uint64_t{lanes} * globalLayers * MUSE_QSA_PENDING * MUSE_QSA_HEAD_DIM * sizeof(uint16_t);
  s.projQueryBytes = uint64_t{maxRows} * MUSE_QSA_HEADS * MUSE_QSA_HEAD_DIM * sizeof(float);
  s.projKeyBytes = uint64_t{maxRows} * MUSE_QSA_HEAD_DIM * sizeof(float);
  s.queriesBytes = uint64_t{maxRows} * MUSE_QSA_HEADS * MUSE_QSA_HEAD_DIM * sizeof(uint16_t);
  s.keysBytes = keyRowsAlloc * MUSE_QSA_HEAD_DIM * sizeof(uint16_t);
  s.blockKeysBytes = decodeKeysRows * MUSE_QSA_HEAD_DIM * sizeof(uint16_t);
  s.scoresBytes = uint64_t{s.scoreRows} * s.scoreStride * sizeof(float);
  s.maskBytes = uint64_t{maxRows} * s.maskWords * sizeof(uint32_t);
  s.rowMasksBytes = uint64_t{maxRows} * sizeof(uint32_t);
  s.listsBytes = uint64_t{s.maxPrefillLists} * s.listStride * sizeof(uint32_t);
  s.listCountsBytes = uint64_t{s.maxPrefillLists} * sizeof(uint32_t);
  return s;
}

uint64_t MuseQsaRuntimeBuffers::allocatedBytes() const noexcept {
  if (!cache) return 0;
  uint64_t total = 0;
  for (const metal::MetalBuffer &buf : buffers()) total += buf.sizeBytes();
  return total;
}

std::vector<metal::MetalBuffer> MuseQsaRuntimeBuffers::buffers() const {
  if (!cache) return {};
  return {cache, pending, projQuery, projKey, queries, keys, blockKeys, scores, mask, rowMasks, lists, listCounts};
}

void MuseQsaRuntimeBuffers::resetCacheAndPending() {
  if (cache && cache.contents()) std::memset(cache.contents(), 0, cache.sizeBytes());
  if (pending && pending.contents()) std::memset(pending.contents(), 0, pending.sizeBytes());
  if (invalidations) {
    const std::lock_guard lock(invalidations->mutex);
    invalidations->pages.clear();
    invalidations->clearAll = false;
  }
}

void MuseQsaRuntimeBuffers::queuePageInvalidation(SplashKvPage pageEntry) const {
  if (pageEntry == SPLASH_KV_PAGE_ABSENT) return;
  queuePageInvalidations(std::span<const SplashKvPage>(&pageEntry, 1));
}

void MuseQsaRuntimeBuffers::queuePageInvalidations(std::span<const SplashKvPage> pageEntries) const {
  if (!invalidations || pageEntries.empty()) return;
  const uint64_t slotLimit = uint64_t{sizes.cacheSets} * MUSE_QSA_CACHE_WAYS;
  const std::lock_guard lock(invalidations->mutex);
  if (invalidations->clearAll) return;
  for (const SplashKvPage entry : pageEntries) {
    if (entry != SPLASH_KV_PAGE_ABSENT) invalidations->pages.push_back(entry);
  }
  if (slotLimit > 0 && invalidations->pages.size() >= slotLimit) {
    invalidations->clearAll = true;
    invalidations->pages.clear();
  }
}

void addMuseQsaInvalidate(metal::CommandGraph &graph,
                          const MuseQsaRuntimeBuffers &buffers,
                          std::span<const SplashKvPage> pageEntries,
                          bool clearAll) {
  if (!buffers) return;
  const MuseQsaAllocationSizes &sz = buffers.sizes;
  if (clearAll) {
    MuseQsaInvalidateParams params{};
    params.num_global_layers = sz.globalLayers;
    params.cache_sets = sz.cacheSets;
    params.clear_all = 1u;
    const uint64_t totalSlots = uint64_t{sz.globalLayers} * sz.cacheSets * MUSE_QSA_CACHE_WAYS;
    const uint32_t groups = static_cast<uint32_t>((totalSlots + 255u) / 256u);
    if (groups > 0) {
      graph.add("muse_qsa_invalidate", {buffers.cache}, params, {groups, 1, 1}, {256u, 1, 1});
    }
    return;
  }
  if (pageEntries.empty()) return;
  std::vector<SplashKvPage> unique;
  unique.reserve(pageEntries.size());
  for (const SplashKvPage entry : pageEntries) {
    if (entry != SPLASH_KV_PAGE_ABSENT) unique.push_back(entry);
  }
  if (unique.empty()) return;
  std::sort(unique.begin(), unique.end());
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
  if (unique.size() >= uint64_t{sz.cacheSets} * MUSE_QSA_CACHE_WAYS) {
    addMuseQsaInvalidate(graph, buffers, {}, true);
    return;
  }
  for (size_t offset = 0; offset < unique.size(); offset += MUSE_QSA_INVALIDATE_BATCH) {
    const uint32_t batch = static_cast<uint32_t>(
        std::min<size_t>(MUSE_QSA_INVALIDATE_BATCH, unique.size() - offset));
    MuseQsaInvalidateParams params{};
    params.count = batch;
    params.num_global_layers = sz.globalLayers;
    params.cache_sets = sz.cacheSets;
    params.clear_all = 0u;
    for (uint32_t i = 0; i < batch; ++i) params.pages[i] = unique[offset + i];
    graph.add("muse_qsa_invalidate", {buffers.cache}, params, {sz.globalLayers, 1, 1},
              {MUSE_QSA_INVALIDATE_BATCH, 1, 1});
  }
}

void flushMuseQsaInvalidations(metal::CommandGraph &graph, const MuseQsaRuntimeBuffers &buffers) {
  if (!buffers || !buffers.invalidations) return;
  std::vector<SplashKvPage> pages;
  bool clearAll = false;
  {
    const std::lock_guard lock(buffers.invalidations->mutex);
    clearAll = buffers.invalidations->clearAll;
    buffers.invalidations->clearAll = false;
    pages.swap(buffers.invalidations->pages);
  }
  if (clearAll || !pages.empty()) {
    addMuseQsaInvalidate(graph, buffers, pages, clearAll);
  }
}

MuseQsaRuntimeBuffers allocateMuseQsaBuffers(metal::MetalBackend &backend, const MuseQsaAllocationSizes &sizes) {
  MuseQsaRuntimeBuffers b;
  b.sizes = sizes;
  if (!sizes.cacheBytes) return b;
  b.invalidations = std::make_shared<MuseQsaInvalidationQueue>();
  b.cache = backend.allocateBuffer(sizes.cacheBytes, metal::BufferStorage::Shared, "muse-qsa-cache");
  b.pending = backend.allocateBuffer(sizes.pendingBytes, metal::BufferStorage::Shared, "muse-qsa-pending");
  b.projQuery = backend.allocateBuffer(sizes.projQueryBytes, metal::BufferStorage::Private, "muse-qsa-proj-q");
  b.projKey = backend.allocateBuffer(sizes.projKeyBytes, metal::BufferStorage::Private, "muse-qsa-proj-k");
  b.queries = backend.allocateBuffer(sizes.queriesBytes, metal::BufferStorage::Private, "muse-qsa-queries");
  b.keys = backend.allocateBuffer(sizes.keysBytes, metal::BufferStorage::Private, "muse-qsa-keys");
  b.blockKeys = backend.allocateBuffer(sizes.blockKeysBytes, metal::BufferStorage::Private, "muse-qsa-block-keys");
  b.scores = backend.allocateBuffer(sizes.scoresBytes, metal::BufferStorage::Private, "muse-qsa-scores");
  b.mask = backend.allocateBuffer(sizes.maskBytes, metal::BufferStorage::Private, "muse-qsa-mask");
  b.rowMasks = backend.allocateBuffer(sizes.rowMasksBytes, metal::BufferStorage::Private, "muse-qsa-row-masks");
  b.lists = backend.allocateBuffer(sizes.listsBytes, metal::BufferStorage::Private, "muse-qsa-lists");
  b.listCounts = backend.allocateBuffer(sizes.listCountsBytes, metal::BufferStorage::Private, "muse-qsa-list-counts");
  b.resetCacheAndPending();
  return b;
}

std::vector<ops::AttentionBlocks> addMuseQsaStep(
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
    bool isDecode) {
  if (!weights || !buffers || globalSlot >= weights.layers.size() || sequences.empty() || !totalRows)
    return {};
  flushMuseQsaInvalidations(graph, buffers);
  const MuseQsaLayerWeights &lw = weights.layers[globalSlot];
  const MuseQsaAllocationSizes &sz = buffers.sizes;

  const uint32_t minBlocks = std::max(MUSE_QSA_TOP_BLOCKS, (minContextTokens + MUSE_QSA_COMPRESS_RATIO - 1u) / MUSE_QSA_COMPRESS_RATIO);
  bool anySparse = false;
  uint32_t maxSeqRows = 0;
  for (const MuseQsaStepSequence &seq : sequences) {
    maxSeqRows = std::max(maxSeqRows, seq.rows);
    const uint32_t totalBlocks = (seq.firstPosition + seq.rows) / MUSE_QSA_COMPRESS_RATIO;
    if (totalBlocks > minBlocks) anySparse = true;
  }

  // In decode, keep each global layer's raw keys and pooled block keys at its own layer slice
  // so addMuseQsaCommit can commit all global layers after path acceptance.
  const uint64_t layerRowOffset = isDecode ? uint64_t{globalSlot} * sz.keyLayerRows : 0ULL;
  const uint64_t keyRowBytes = uint64_t{MUSE_QSA_HEAD_DIM} * sizeof(uint16_t);
  const metal::MetalBuffer layerKeys =
      isDecode ? backend.view(buffers.keys, layerRowOffset * keyRowBytes, uint64_t{totalRows} * keyRowBytes)
               : buffers.keys;
  const metal::MetalBuffer layerBlockKeys =
      isDecode ? backend.view(buffers.blockKeys, layerRowOffset * keyRowBytes, uint64_t{totalRows} * keyRowBytes)
               : buffers.blockKeys;

  const metal::MetalBuffer treeBinding = isDecode && tree ? tree : laneRows;

  // 1. Project: dynamic threshold bypass skips Q projection (80% of indexer weight reads) when dense!
  if (!anySparse) {
    ops::addGgufFloat(graph, std::move(normalizedInput), lw.keySegment, layerKeys, totalRows,
                      MUSE_QSA_HEAD_DIM, 0, ops::FloatOutput::BFloat16, linear.floatPlan(totalRows, lw.keySegment));
  } else {
    const std::array<ops::FloatProjection, 2> projections{
        ops::FloatProjection{&lw.querySegment, buffers.projQuery, MUSE_QSA_HEADS * MUSE_QSA_HEAD_DIM, 0,
                             linear.floatPlan(totalRows, lw.querySegment)},
        ops::FloatProjection{&lw.keySegment, buffers.projKey, MUSE_QSA_HEAD_DIM, 0,
                             linear.floatPlan(totalRows, lw.keySegment)},
    };
    ops::addGgufFloat(graph, std::move(normalizedInput), projections, totalRows, ops::FloatOutput::Float32);

    MuseQsaProjectParams projParams{
        .sequences = static_cast<uint32_t>(sequences.size()),
        .rows = totalRows,
        .is_tree = isDecode ? 1u : 0u,
        .rope_theta = MUSE_QSA_ROPE_THETA,
        .first_position = {},
    };
    for (size_t s = 0; s < sequences.size(); ++s) projParams.first_position[s] = sequences[s].firstPosition;
    graph.add("muse_qsa_project",
              {buffers.projQuery, buffers.projKey, lw.qNormOnePlus, buffers.queries, layerKeys, laneRows, treeBinding},
              projParams, {maxSeqRows, MUSE_QSA_HEADS + 1u, sequences.size()}, {MUSE_QSA_HEAD_DIM, 1, 1});
  }

  // 2. Pool newly completed 4-token blocks (prefill -> 4-way cache + pending; decode -> tree blockKeys).
  if (!isDecode) {
    MuseQsaPoolPrefillParams poolParams{
        .sequences = static_cast<uint32_t>(sequences.size()),
        .rows = totalRows,
        .layer_slot = globalSlot,
        .num_global_layers = sz.globalLayers,
        .cache_sets = sz.cacheSets,
        .rope_theta = MUSE_QSA_ROPE_THETA,
        .lane_id = {},
        .first_position = {},
        .page_begin = {},
        .page_end = {},
    };
    uint32_t maxPages = 0;
    for (size_t s = 0; s < sequences.size(); ++s) {
      const uint32_t fp = sequences[s].firstPosition;
      const uint32_t end = fp + sequences[s].rows;
      const uint32_t firstCompleteBlock = fp / MUSE_QSA_COMPRESS_RATIO;
      const uint32_t endCompleteBlock = end / MUSE_QSA_COMPRESS_RATIO;
      const uint32_t pBegin = firstCompleteBlock / MUSE_QSA_PAGE_BLOCKS;
      const uint32_t pEnd = endCompleteBlock > firstCompleteBlock
                                ? ((endCompleteBlock - 1u) / MUSE_QSA_PAGE_BLOCKS + 1u)
                                : pBegin;
      poolParams.lane_id[s] = sequences[s].laneId;
      poolParams.first_position[s] = fp;
      poolParams.page_begin[s] = pBegin;
      poolParams.page_end[s] = pEnd;
      if (pEnd > pBegin) maxPages = std::max(maxPages, pEnd - pBegin);
    }
    if (maxPages > 0) {
      graph.add("muse_qsa_pool_prefill",
                {layerKeys, buffers.pending, lw.kNormOnePlus, buffers.cache, laneRows},
                poolParams, {maxPages, 1, sequences.size()}, {MUSE_QSA_HEAD_DIM, 1, 1});
      graph.addresses(basePageTables);
    }
    graph.add("muse_qsa_update_pending_prefill", {layerKeys, buffers.pending, laneRows},
              poolParams, {sequences.size(), 1, 1}, {MUSE_QSA_HEAD_DIM, 1, 1});
  } else {
    MuseQsaPoolTreeParams poolTreeParams{
        .lanes = static_cast<uint32_t>(sequences.size()),
        .rows = totalRows,
        .layer_slot = globalSlot,
        .num_global_layers = sz.globalLayers,
        .rope_theta = MUSE_QSA_ROPE_THETA,
        .pad0 = 0,
        .lane_id = {},
        .first_position = {},
    };
    for (size_t s = 0; s < sequences.size(); ++s) {
      poolTreeParams.lane_id[s] = sequences[s].laneId;
      poolTreeParams.first_position[s] = sequences[s].firstPosition;
    }
    graph.add("muse_qsa_pool_tree",
              {layerKeys, buffers.pending, lw.kNormOnePlus, treeBinding, laneRows, layerBlockKeys},
              poolTreeParams, {maxSeqRows, sequences.size(), 1}, {MUSE_QSA_HEAD_DIM, 1, 1});
  }

  // Dynamic threshold bypass: below minContextTokens, return empty -> attention runs dense!
  if (!anySparse) return {};

  // 3. Score + exact Top-512 radix select in bounded row batches (fitting buffers.scores).
  const uint32_t seqCount = static_cast<uint32_t>(sequences.size());
  const uint32_t batchCap = std::max(1u, sz.scoreRows / seqCount);
  uint32_t maxCompleteBlocks = 0;
  for (const MuseQsaStepSequence &seq : sequences) {
    maxCompleteBlocks = std::max(maxCompleteBlocks, (seq.firstPosition + seq.rows) / MUSE_QSA_COMPRESS_RATIO);
  }
  const uint32_t blockTiles = (maxCompleteBlocks + MUSE_QSA_SCORE_BLOCKS - 1u) / MUSE_QSA_SCORE_BLOCKS;
  for (uint32_t rowOffset = 0; rowOffset < maxSeqRows; rowOffset += batchCap) {
    const uint32_t batchRows = std::min(batchCap, maxSeqRows - rowOffset);
    MuseQsaScoreSelectParams ssParams{
        .sequences = seqCount,
        .rows = totalRows,
        .layer_slot = globalSlot,
        .cache_sets = sz.cacheSets,
        .top_blocks = MUSE_QSA_TOP_BLOCKS,
        .min_blocks = std::min(minBlocks, sz.listStride - MUSE_QSA_TILE_SLACK - 4u),
        .mask_words = sz.maskWords,
        .score_stride = sz.scoreStride,
        .batch_row_offset = rowOffset,
        .batch_rows = batchRows,
        .is_tree = isDecode ? 1u : 0u,
        .pad0 = 0,
        .first_position = {},
        .row_bound = {},
        .score_row_base = {},
    };
    for (uint32_t s = 0; s < seqCount; ++s) {
      ssParams.first_position[s] = sequences[s].firstPosition;
      ssParams.row_bound[s] = sequences[s].rows;
      ssParams.score_row_base[s] = s * batchRows;
    }
    if (blockTiles > 0) {
      graph.add("muse_qsa_score",
                {buffers.queries, buffers.cache, layerBlockKeys, treeBinding, laneRows, buffers.scores},
                ssParams, {blockTiles, batchRows, seqCount}, {MUSE_QSA_SCORE_THREADS, 1, 1});
      graph.addresses(basePageTables);
    }
    graph.add("muse_qsa_select",
              {buffers.scores, buffers.mask, buffers.rowMasks, treeBinding, laneRows},
              ssParams, {batchRows, seqCount, 1}, {MUSE_QSA_SELECT_THREADS, 1, 1});
  }

  // 4. Build per-tile-part block lists via existing attention_block_lists kernel.
  std::vector<ops::AttentionBlocks> blocks(seqCount);
  std::vector<ops::BlockListRows> listRows;
  listRows.reserve(seqCount);
  uint32_t listOffset = 0;
  for (uint32_t s = 0; s < seqCount; ++s) {
    blocks[s] = {buffers.lists, buffers.listCounts, sz.listStride, listOffset, {}, {},
                 isDecode ? buffers.rowMasks : metal::MetalBuffer{}};
    listRows.push_back({s, sequences[s].rows, sequences[s].firstPosition, listOffset});
    listOffset += sequences[s].attentionLists;
  }
  ops::PagedAttention::addBlockLists(graph, buffers.mask, sz.maskWords, listRows, {laneRows, totalRows},
                                     {buffers.lists, buffers.listCounts, sz.listStride, 0});
  return blocks;
}

void addMuseQsaCommit(metal::CommandGraph &graph,
                      const MuseQsaRuntimeBuffers &buffers,
                      const ops::LaneTable &basePageTables,
                      metal::MetalBuffer paths,
                      metal::MetalBuffer laneRows,
                      std::span<const uint32_t> laneIds,
                      std::span<const uint32_t> firstPositions) {
  if (!buffers || laneIds.empty()) return;
  flushMuseQsaInvalidations(graph, buffers);
  const MuseQsaAllocationSizes &sz = buffers.sizes;
  MuseQsaCommitParams params{
      .lanes = static_cast<uint32_t>(laneIds.size()),
      .num_global_layers = sz.globalLayers,
      .layer_rows = sz.keyLayerRows,
      .cache_sets = sz.cacheSets,
      .lane_id = {},
      .first_position = {},
  };
  for (size_t i = 0; i < laneIds.size(); ++i) {
    params.lane_id[i] = laneIds[i];
    params.first_position[i] = firstPositions[i];
  }
  graph.add("muse_qsa_commit_tree",
            {buffers.keys, buffers.blockKeys, buffers.pending, buffers.cache, std::move(paths), std::move(laneRows)},
            params, {sz.globalLayers, laneIds.size(), 1}, {MUSE_QSA_HEAD_DIM, 1, 1});
  graph.addresses(basePageTables);
}

} // namespace splash::model
