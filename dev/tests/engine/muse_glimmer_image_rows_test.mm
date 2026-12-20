// Muse Glimmer's image rows through its target: an image's rows pass the
// weightless norm its token rows pass (QwenTarget's addPrefillBegin, after a
// chunk's image rows are copied in), once, as the reference implementation
// norms them (MuseGlimmerModel.get_image_features' perception_emb_norm, the
// RMS norm of epsilon 1e-5 its token rows pass too). A small Muse Glimmer
// (MuseGlimmerFixtures' layout: four layers of 2048) whose layers' projections
// are zero passes each layer's input on, so the rows its draft captures at
// each layer it reads are the token rows after that norm: at the prompt's
// text positions its token table's rows normed, at its image's the rows its
// tower's encoder (ops::ImageEncoder) gives the same pixels, normed, and not
// those rows as they are, whose RMS this tower's projector puts past 100. The
// tower is of the release's widths but two blocks and a projector of 128,
// zero blocks over a random position table and projector. Over a prompt in one
// command and in two that split the image.
//
// Every row of the prompt, an image's too, takes its index as its RoPE
// position on each of the three axes the target's rows carry, as the
// reference implementation rotates them (its text model's positions run
// over the whole prompt, images included), not M-RoPE's over the image's
// merged grid, after which the text's positions would fall back by the
// image's tokens past its grid's longer side (34 of this image's 51).
//
//   muse-glimmer-image-rows METALLIB

#include "Bfloat16.hpp"
#include "GgufFixtures.hpp"
#include "MuseGlimmerFixtures.hpp"
#include "TestCheckpoint.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestGguf.hpp"
#include "engine/MemoryGovernor.hpp"
#include "engine/Types.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelSizing.hpp"
#include "model/WeightImages.hpp"
#include "model/QwenState.hpp"
#include "model/Runtime.hpp"
#include "model/RuntimeInstrumentation.hpp"
#include "ops/PageStorage.hpp"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::engine;

namespace {

namespace test_gguf = splash::test::gguf;

// The prompt: text, then the image's 51 tokens (a grid of 34x6 patches: a
// whole window and a cut one), then text; the two-command run splits it
// inside the image.
constexpr uint32_t kPromptRows = 80;
constexpr ImageSpan kImage{.offset = 10, .tokens = 51, .gridHeight = 34, .gridWidth = 6, .digestLo = 7, .digestHi = 11};
constexpr uint32_t kSplitRow = 16;
constexpr double kEpsilon = 1e-5;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

// The value of token `row`'s column `column` in the token table (Q8_0, a
// scale of 1/64): (row * 29 + column * 13) % 255 - 127, over 64.
int8_t tokenCode(uint64_t row, uint64_t column) { return int8_t(int((row * 29 + column * 13) % 255) - 127); }

// Bytes of `count` F32 values, each `value`.
test_gguf::Bytes filled(uint64_t count, float value) {
  test_gguf::Bytes bytes(count * 4);
  for (uint64_t i = 0; i < count; ++i) std::memcpy(bytes.data() + i * 4, &value, 4);
  return bytes;
}

// The tower's mmproj: the release's header but two blocks; zero patch
// embedding and blocks (Q4_1 and Q8_0 of zero blocks), LayerNorms of weight 1
// and bias 0, and a random position table and projector of 128 (BF16 values).
void writeMmproj(const std::filesystem::path &path, const ops::VisionLayout &layout) {
  using gguf_fixtures::ggmlType;
  const uint32_t f32 = ggmlType("F32"), bf16 = ggmlType("BF16"), q41 = ggmlType("Q4_1"), q80 = ggmlType("Q8_0");
  std::vector<test_gguf::Tensor> tensors;
  const auto add = [&](std::string name, std::vector<uint64_t> dims, uint32_t type, test_gguf::Bytes data = {}) {
    uint64_t elements = 1;
    for (uint64_t dim : dims) elements *= dim;
    if (data.empty()) data.resize(elements / model::ggmlTypeTraits(type)->blockElements *
                                  model::ggmlTypeTraits(type)->blockBytes);
    tensors.push_back({std::move(name), std::move(dims), type, std::move(data)});
  };
  // BF16 values of a seeded normal draw of deviation `scale` (each the top
  // half of a float's bits), as an F32 tensor or a BF16 one.
  const auto random = [](uint64_t count, uint32_t seed, float scale, bool narrow) {
    std::mt19937 generator(seed);
    std::normal_distribution<float> normal(0.0F, scale);
    test_gguf::Bytes bytes(count * (narrow ? 2 : 4));
    for (uint64_t i = 0; i < count; ++i) {
      const uint32_t bits = std::bit_cast<uint32_t>(normal(generator)) & 0xFFFF0000u;
      if (narrow) {
        const uint16_t top = uint16_t(bits >> 16);
        std::memcpy(bytes.data() + i * 2, &top, 2);
      } else {
        std::memcpy(bytes.data() + i * 4, &bits, 4);
      }
    }
    return bytes;
  };
  const uint64_t hidden = layout.hiddenSize, ffn = layout.intermediateSize, projector = layout.projectorHiddenSize;
  const auto norm = [&](const std::string &name) {
    add(name + ".weight", {hidden}, f32, filled(hidden, 1.0F));
    add(name + ".bias", {hidden}, f32);
  };
  add("v.patch_embd.weight", {14, 14, 3, hidden}, f32);
  add("v.patch_embd.weight.1", {14, 14, 3, hidden}, f32);
  add("v.position_embd.weight", {hidden, 1024}, f32, random(hidden * 1024, 3, 0.5F, false));
  norm("v.pre_ln");
  for (uint32_t block = 0; block < layout.depth; ++block) {
    const std::string p = "v.blk." + std::to_string(block) + ".";
    norm(p + "ln1");
    norm(p + "ln2");
    for (const char *name : {"attn_q", "attn_k", "attn_out"}) add(p + name + ".weight", {hidden, hidden}, q41);
    add(p + "attn_v.weight", {hidden, hidden}, q80);
    add(p + "ffn_up.weight", {hidden, ffn}, q41);
    add(p + "ffn_down.weight", {ffn, hidden}, q80);
    for (const char *name : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_down"}) add(p + name + ".bias", {hidden}, f32);
    add(p + "ffn_up.bias", {ffn}, f32);
  }
  norm("v.post_ln");
  // Unit rows into each GELU, and the projection's rows of an RMS in the
  // hundreds.
  const uint64_t merged = layout.mergedHiddenSize;
  add("mm.0.weight", {merged, projector}, bf16, random(merged * projector, 5, 1.0F / std::sqrt(float(merged)), true));
  add("mm.1.weight", {projector, projector}, bf16,
      random(projector * projector, 7, 1.0F / std::sqrt(float(projector)), true));
  add("mm.2.weight", {projector, layout.outputHiddenSize}, bf16,
      random(projector * layout.outputHiddenSize, 9, 64.0F, true));
  test_gguf::Key mean{"clip.vision.image_mean", test_gguf::kArray, {}}, deviation{"clip.vision.image_std", test_gguf::kArray, {}};
  for (test_gguf::Key *key : {&mean, &deviation}) {
    test_gguf::append<uint32_t>(key->value, test_gguf::kFloat32);
    test_gguf::append<uint64_t>(key->value, 3);
    for (int channel = 0; channel < 3; ++channel) test_gguf::append<float>(key->value, 0.5F);
  }
  const std::vector<test_gguf::Key> keys{
      test_gguf::stringKey("general.architecture", "clip"),
      test_gguf::stringKey("clip.vision.projector_type", "muse-glimmer-1.5"),
      test_gguf::uint32Key("clip.vision.projection_dim", layout.outputHiddenSize),
      test_gguf::uint32Key("clip.vision.patch_size", layout.patchSize),
      test_gguf::uint32Key("clip.vision.embedding_length", layout.hiddenSize),
      test_gguf::uint32Key("clip.vision.feed_forward_length", layout.intermediateSize),
      test_gguf::uint32Key("clip.vision.block_count", layout.depth),
      test_gguf::uint32Key("clip.vision.attention.head_count", layout.heads),
      test_gguf::uint32Key("clip.vision.spatial_merge_size", layout.spatialMerge),
      test_gguf::uint32Key("clip.vision.image_size", layout.positionGridSide * layout.patchSize * layout.spatialMerge),
      test_gguf::float32Key("clip.vision.attention.layer_norm_epsilon", 1e-5F),
      test_gguf::boolKey("clip.use_gelu", true),
      mean,
      deviation};
  std::filesystem::create_directories(path.parent_path());
  test::writeFile(path, test_gguf::file(keys, tensors));
}

// A model root of the small target (zero but its token table), a draft of
// zero weights reading layers 1 and 3, and the tower; and its descriptor.
model::ModelDescriptor writeModel(const std::filesystem::path &root) {
  const model::MuseGlimmerLayout target = gguf_fixtures::museGlimmerLayout(2048, 1024, 1024);
  std::vector<test_gguf::Tensor> tensors =
      gguf_fixtures::museGlimmerTensors(target, gguf_fixtures::museGlimmerTypes());
  test_gguf::Tensor &table = gguf_fixtures::tensorNamed(tensors, "token_embd.weight");
  require(table.type == gguf_fixtures::kQ8_0, "the token table is not Q8_0");
  const uint64_t blocks = target.hiddenSize / 32;
  for (uint64_t row = 0; row < target.vocabularySize; ++row)
    for (uint64_t block = 0; block < blocks; ++block) {
      uint8_t *out = table.data.data() + (row * blocks + block) * 34;
      const uint16_t scale = 0x2400; // 1/64 in F16
      std::memcpy(out, &scale, 2);
      for (uint64_t i = 0; i < 32; ++i) out[2 + i] = uint8_t(tokenCode(row, block * 32 + i));
    }
  std::filesystem::create_directories(root / "target");
  gguf_fixtures::writeMuseGlimmerGguf(root / "target" / "model.gguf", tensors, target);
  constexpr std::array<uint32_t, 2> draftReads{1, 3};
  const model::DFlashDraftLayout draft = model::draftLayout(target.hiddenSize, target.vocabularySize, 2, 1024,
                                                            target.rotaryTheta, draftReads, {}, target.rmsEpsilon);
  test::writeSyntheticShard(root / "draft" / "model.safetensors", test::draftTensors(draft));
  ops::VisionLayout vision = ops::visionLayout(target.visionTower, target.hiddenSize);
  vision.depth = 2;
  vision.projectorHiddenSize = 128;
  writeMmproj(root / "vision" / "mmproj.gguf", vision);
  model::ModelDescriptor descriptor = model::makeModelDescriptor(
      "muse-glimmer-image-rows", target, draft, vision, model::TargetSource::Gguf, model::VisionSource::Gguf);
  descriptor.sourceIdentity = "synthetic";
  return descriptor;
}

// Each row of `rows` (of `width`) through the weightless RMS norm.
std::vector<double> normed(std::span<const double> rows, uint64_t width) {
  std::vector<double> result(rows.begin(), rows.end());
  for (uint64_t row = 0; row < rows.size() / width; ++row) {
    double squares = 0.0;
    for (uint64_t i = 0; i < width; ++i) squares += rows[row * width + i] * rows[row * width + i];
    const double scale = 1.0 / std::sqrt(squares / width + kEpsilon);
    for (uint64_t i = 0; i < width; ++i) result[row * width + i] *= scale;
  }
  return result;
}

// What a command left: the rows its draft captured (each row's read layers'
// values, in order) and its rows' RoPE positions, three a row.
struct Command final {
  std::vector<float> captured;
  std::vector<uint32_t> positions;
};

// A runtime over the loaded model and the KV and state of one request, which
// runs the prompt in commands of `commands` rows and returns what each left.
class Harness final {
public:
  Harness(metal::MetalBackend &backend, model::LoadedModel &model)
      : backend_(backend), model_(model), operators_(backend.capabilities(), ops::Int8Activations::Off),
        governor_(backend, backend.capabilities().recommendedMaxWorkingSetBytes, 1, 1, queryHostMemory, 0),
        claimId_(governor_.ledger().open({.cls = ClaimClass::Floor})) {
    const kv::Layout layout = model.targetKvLayout(kv::Format::BFloat16);
    const uint32_t extent = layout.maximumExtentPages();
    lanePages_ = (kPromptRows + 2 * kv::kPageTokens - 1) / kv::kPageTokens;
    const uint32_t pageCount = (lanePages_ * layout.blockPages() + extent - 1) / extent * extent;
    for (uint32_t table = 0; table + 1 < layout.blockPages(); ++table) windowOffsets_.push_back((table + 1) * lanePages_);
    pages_ = std::make_unique<kv::PageStorage>(backend, governor_.allocationAdmission(), layout, pageCount, extent);
    {
      const MemoryGovernor::Scope scope(governor_, claimId_);
      for (uint32_t index = 0; index < pageCount / extent; ++index)
        require(static_cast<bool>(pages_->allocateExtent(index)), "could not allocate the KV extents");
    }
    states_ = std::make_unique<model::QwenStateStorage>(backend, governor_.allocationAdmission(),
                                                        model.stateLayout(ops::GdnStateFormat::Float32), nullptr);
    pageTable_.resize(lanePages_);
    std::iota(pageTable_.begin(), pageTable_.end(), 0u);
  }

  std::vector<Command> run(std::span<const uint32_t> prompt, std::span<const uint8_t> pixels,
                           std::span<const uint32_t> commands) {
    model::RuntimeContext context{backend_, model_, *pages_, *states_, operators_};
    model::Runtime executor(context);
    EngineRequest request;
    request.id = ++id_;
    request.prompt.assign(prompt.begin(), prompt.end());
    request.images = {kImage};
    request.imagePixels.assign(pixels.begin(), pixels.end());
    request.maxNewTokens = 1;
    // Mirror Engine::admit -> Engine::allocate: MemoryGovernor::Scope is active
    // ONLY during request activation, never during prefill submission/execution.
    {
      const MemoryGovernor::Scope scope(governor_, claimId_);
      executor.beginColdRequest(request.modelView(), 0);
    }
    std::vector<Command> ran;
    uint32_t offset = 0;
    for (const uint32_t count : commands) {
      const BatchPlan plan{
          .kind = WorkKind::Prefill, .items = {{request.id, count, offset}}, .decodeStage = DecodeStage::Regular};
      ModelBatchItem item = windowed(ModelBatchItem{request.id, offset, count, pageTable_, 1});
      item.inputTokens = prompt.subspan(offset, count);
      const std::vector<ModelStepResult> results = executor.prefill(plan, std::span(&item, 1));
      require(results.size() == 1 && results[0].failure.empty(),
              "a prefill failed: " + (results.empty() ? std::string("no result") : results[0].failure));
      Command &command = ran.emplace_back();
      const std::span<const uint16_t> rows = model::RuntimeInstrumentation::lastCapturedRows(executor, 0);
      command.captured.resize(rows.size());
      std::ranges::transform(rows, command.captured.begin(), widenBfloat16);
      const std::span<const uint32_t> positions = model::RuntimeInstrumentation::lastTargetPositions(executor, 0);
      require(positions.size() >= uint64_t{count} * 3, "a command wrote fewer positions than it ran rows");
      command.positions.assign(positions.begin(), positions.begin() + uint64_t{count} * 3);
      offset += count;
    }
    executor.end(request.id);
    return ran;
  }

  void verifyDynamicGovernorLifecycle(std::span<const uint32_t> prompt, std::span<const uint8_t> pixels) {
    require(model_.visionImages != nullptr, "verifyDynamicGovernorLifecycle requires --vision-dynamic model");
    model::RuntimeContext context{backend_, model_, *pages_, *states_, operators_};
    model::Runtime executor(context);

    const auto findVisionWeightsPool = [&]() -> model::ElasticPool * {
      for (model::ElasticPool *pool : executor.pools()) {
        if (pool && pool->state().name == "vision_weights")
          return pool;
      }
      return nullptr;
    };
    model::ElasticPool *weightsPool = findVisionWeightsPool();
    require(weightsPool != nullptr, "--vision-dynamic must register vision_weights ElasticPool");
    require(weightsPool->state().currentBytes == 0 && weightsPool->state().floorBytes == 0,
            "vision_weights pool must report 0 bytes at idle");

    // 1. Allocating outside a MemoryGovernor::Scope must be caught by the governor guard.
    {
      EngineRequest unguarded;
      unguarded.id = ++id_;
      unguarded.prompt.assign(prompt.begin(), prompt.end());
      unguarded.images = {kImage};
      unguarded.imagePixels.assign(pixels.begin(), pixels.end());
      unguarded.maxNewTokens = 1;
      bool caughtScopeError = false;
      try {
        static_cast<void>(executor.begin(unguarded.modelView()));
      } catch (const std::logic_error &error) {
        caughtScopeError =
            std::string_view(error.what()).find("outside a claim's scope") != std::string_view::npos;
      }
      require(caughtScopeError, "begin() outside MemoryGovernor::Scope must trigger claim-scope guard");
      require(model_.visionImages->released() && model_.visionImages->allocatedBytes() == 0,
              "failed begin() outside claim scope must leave dynamic vision weights released");
    }

    // 2. Cancelling/ending a request before prefill must release vision weights back to 0 bytes.
    {
      EngineRequest cancelled;
      cancelled.id = ++id_;
      cancelled.prompt.assign(prompt.begin(), prompt.end());
      cancelled.images = {kImage};
      cancelled.imagePixels.assign(pixels.begin(), pixels.end());
      cancelled.maxNewTokens = 1;
      {
        const MemoryGovernor::Scope scope(governor_, claimId_);
        executor.beginColdRequest(cancelled.modelView(), 0);
      }
      require(!model_.visionImages->released() &&
                  model_.visionImages->allocatedBytes() == model_.vision.dynamicImageBytes,
              "activate() inside claim scope must restore dynamic vision weights");
      require(weightsPool->state().currentBytes == model_.vision.dynamicImageBytes &&
                  weightsPool->state().floorBytes == model_.vision.dynamicImageBytes,
              "vision_weights pool must report resident floor while image awaits encode");
      executor.end(cancelled.id);
      require(model_.visionImages->released() && model_.visionImages->allocatedBytes() == 0,
              "end() before prefill must immediately release dynamic vision weights to 0 bytes");
      require(weightsPool->state().currentBytes == 0 && weightsPool->state().floorBytes == 0,
              "vision_weights pool must report 0 bytes after end()");
    }

    // 3. Tight MemoryGovernor budget refuses activation cleanly with 0 leaked vision bytes.
    const uint64_t beforeTightBlock = backend_.memoryStats().allocatedBytes;
    {
      std::optional<MemoryGovernor> tightGov;
      const metal::AllocationAdmission tightAdmit =
          [&](uint64_t bytes, const std::function<void()> &allocate) {
            return tightGov->allocationAdmission()(bytes, allocate);
          };
      model::QwenStateStorage tightStates(backend_, tightAdmit,
                                          model_.stateLayout(ops::GdnStateFormat::Float32), nullptr);
      model::RuntimeContext tightCtx{backend_, model_, *pages_, tightStates, operators_};
      model::Runtime tightExec(tightCtx);
      const uint64_t beforeBegin = backend_.memoryStats().allocatedBytes;
      // Leave positive room strictly smaller than dynamicImageBytes so governor refuses EngineBudget.
      const uint64_t tightLimit = beforeBegin + model_.vision.dynamicImageBytes / 2;
      tightGov.emplace(backend_, tightLimit, 1, 1, queryHostMemory, 0);
      const ClaimId tightClaim = tightGov->ledger().open({.cls = ClaimClass::Floor});
      EngineRequest tightReq;
      tightReq.id = ++id_;
      tightReq.prompt.assign(prompt.begin(), prompt.end());
      tightReq.images = {kImage};
      tightReq.imagePixels.assign(pixels.begin(), pixels.end());
      tightReq.maxNewTokens = 1;
      StateAdmission refused;
      {
        const MemoryGovernor::Scope scope(*tightGov, tightClaim);
        refused = tightExec.begin(tightReq.modelView());
      }
      require(!refused.granted() && refused.failure == StateFailure::MemoryPressure &&
                  refused.allocationFailure == metal::AllocationFailure::EngineBudget,
              "tight governor must refuse --vision-dynamic activation with EngineBudget");
      require(model_.visionImages->released() && model_.visionImages->allocatedBytes() == 0,
              "governor-refused activation must leave dynamic vision weights released");
      require(backend_.memoryStats().allocatedBytes == beforeBegin,
              "governor-refused activation must not leak Metal bytes");
    }
    require(backend_.memoryStats().allocatedBytes == beforeTightBlock,
            "tight governor test cleanup leaked Metal bytes");

    // 4. Multi-image multi-chunk prompt: image 1 in chunk 1, image 2 in chunk 2.
    // Vision weights stay resident across chunk 1 and release to 0 immediately after chunk 2,
    // with NO MemoryGovernor::Scope active during either prefill chunk.
    {
      ImageSpan img1 = kImage;
      img1.offset = 3;
      img1.digestLo = 0x101u;
      img1.digestHi = 0x202u;
      ImageSpan img2 = kImage;
      img2.offset = img1.end() + 4;
      img2.digestLo = 0x303u;
      img2.digestHi = 0x404u;
      const uint32_t totalRows = img2.end() + 3;
      const uint32_t chunk1 = img1.end() + 2;
      const uint32_t chunk2 = totalRows - chunk1;
      const uint32_t neededPages = (totalRows + 2 * kv::kPageTokens - 1) / kv::kPageTokens;
      const kv::Layout layout = model_.targetKvLayout(kv::Format::BFloat16);
      const uint32_t extent = layout.maximumExtentPages();
      const uint32_t multiPageCount = (neededPages * layout.blockPages() + extent - 1) / extent * extent;
      kv::PageStorage multiPages(backend_, governor_.allocationAdmission(), layout, multiPageCount, extent);
      {
        const MemoryGovernor::Scope scope(governor_, claimId_);
        for (uint32_t idx = 0; idx < multiPageCount / extent; ++idx)
          require(static_cast<bool>(multiPages.allocateExtent(idx)), "could not allocate multi-image KV extents");
      }
      std::vector<uint32_t> multiTable(neededPages);
      std::iota(multiTable.begin(), multiTable.end(), 0u);
      std::vector<std::vector<uint32_t>> multiWindowTables;
      for (uint32_t t = 0; t + 1 < layout.blockPages(); ++t) {
        std::vector<uint32_t> wt;
        wt.reserve(neededPages);
        for (const uint32_t p : multiTable) wt.push_back(p + (t + 1) * neededPages);
        multiWindowTables.push_back(std::move(wt));
      }

      std::vector<uint32_t> multiPrompt(totalRows, 1u);
      for (uint32_t i = 0; i < totalRows; ++i) multiPrompt[i] = 1u + (i % 7u);
      std::vector<uint8_t> twoPixels;
      twoPixels.reserve(pixels.size() * 2);
      twoPixels.insert(twoPixels.end(), pixels.begin(), pixels.end());
      twoPixels.insert(twoPixels.end(), pixels.begin(), pixels.end());

      model::RuntimeContext multiCtx{backend_, model_, multiPages, *states_, operators_};
      model::Runtime multiExec(multiCtx);
      EngineRequest multiReq;
      multiReq.id = ++id_;
      multiReq.prompt = multiPrompt;
      multiReq.images = {img1, img2};
      multiReq.imagePixels = twoPixels;
      multiReq.maxNewTokens = 1;
      {
        const MemoryGovernor::Scope scope(governor_, claimId_);
        multiExec.beginColdRequest(multiReq.modelView(), 0);
      }
      require(!model_.visionImages->released(), "multi-image activate must restore vision weights");
      // Chunk 1 (outside claim scope): encodes img1, img2 still awaits chunk 2 -> weights stay resident.
      {
        const BatchPlan plan{
            .kind = WorkKind::Prefill, .items = {{multiReq.id, chunk1, 0}}, .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{multiReq.id, 0, chunk1, multiTable, 1};
        item.windowTables = multiWindowTables;
        item.inputTokens = std::span<const uint32_t>(multiPrompt).subspan(0, chunk1);
        const std::vector<ModelStepResult> res = multiExec.prefill(plan, std::span(&item, 1));
        require(res.size() == 1 && res[0].failure.empty(), "multi-image chunk 1 failed");
        require(!model_.visionImages->released(),
                "vision weights must stay resident between multi-chunk images");
      }
      // Chunk 2 (outside claim scope): encodes img2 -> weights release immediately back to 0.
      {
        const BatchPlan plan{
            .kind = WorkKind::Prefill, .items = {{multiReq.id, chunk2, chunk1}}, .decodeStage = DecodeStage::Regular};
        ModelBatchItem item{multiReq.id, chunk1, chunk2, multiTable, 1};
        item.windowTables = multiWindowTables;
        item.inputTokens = std::span<const uint32_t>(multiPrompt).subspan(chunk1, chunk2);
        const std::vector<ModelStepResult> res = multiExec.prefill(plan, std::span(&item, 1));
        require(res.size() == 1 && res[0].failure.empty(), "multi-image chunk 2 failed");
        require(model_.visionImages->released() && model_.visionImages->allocatedBytes() == 0,
                "vision weights must release immediately to 0 bytes after final image chunk");
      }
      multiExec.end(multiReq.id);
    }
  }

private:
  ModelBatchItem windowed(ModelBatchItem item) {
    std::vector<std::vector<uint32_t>> &tables = windowTables_.emplace_back();
    for (const uint32_t offset : windowOffsets_) {
      std::vector<uint32_t> &table = tables.emplace_back();
      for (const uint32_t page : item.pageTable) table.push_back(page + offset);
    }
    item.windowTables = tables;
    return item;
  }

  metal::MetalBackend &backend_;
  model::LoadedModel &model_;
  ops::ExecutionPlans operators_;
  MemoryGovernor governor_;
  ClaimId claimId_;
  std::unique_ptr<kv::PageStorage> pages_;
  std::vector<uint32_t> windowOffsets_;
  std::deque<std::vector<std::vector<uint32_t>>> windowTables_;
  std::unique_ptr<model::QwenStateStorage> states_;
  std::vector<uint32_t> pageTable_;
  uint32_t lanePages_ = 0;
  uint64_t id_ = 0;
};

// The relative error of the row `actual` against the row `expected`, each of
// `width` values.
double rowError(std::span<const float> actual, std::span<const double> expected, uint64_t width) {
  double error = 0.0, norm = 0.0;
  for (uint64_t i = 0; i < width; ++i) {
    error += (actual[i] - expected[i]) * (actual[i] - expected[i]);
    norm += expected[i] * expected[i];
  }
  return std::sqrt(error / norm);
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: muse-glimmer-image-rows METALLIB\n";
    return 2;
  }
  @autoreleasepool {
    try {
      const test::TemporaryDirectory root("splash-muse-glimmer-image-rows");
      const model::ModelDescriptor descriptor = writeModel(root.path());
      require(descriptor.valid(), "the small Muse Glimmer's descriptor is not valid");
      metal::MetalBackend backend(argv[1]);
      model::LoadedModel model = model::loadModel(backend, root.path(), descriptor);
      const uint32_t hidden = descriptor.vision.outputHiddenSize;
      const uint32_t reads = descriptor.draft.targetLayerCount;

      std::vector<uint8_t> pixels(kImage.pixelBytes(descriptor.vision.patchSize));
      for (size_t index = 0; index < pixels.size(); ++index) pixels[index] = uint8_t(index * 7 + 3);
      std::vector<uint32_t> prompt(kPromptRows);
      for (uint32_t index = 0; index < kPromptRows; ++index) prompt[index] = (index * 37 + 5) % 1000;

      // The tower's rows of the image, from its encoder alone.
      const auto encoder = ops::ImageEncoder::make(backend, model.vision.tensors, kImage.gridHeight * kImage.gridWidth);
      metal::MetalBuffer pixelBuffer = backend.allocateBuffer(pixels.size(), metal::BufferStorage::Shared, "pixels");
      std::memcpy(pixelBuffer.contents(), pixels.data(), pixels.size());
      metal::MetalBuffer embeddings =
          backend.allocateBuffer(uint64_t{kImage.tokens} * hidden * 2, metal::BufferStorage::Shared, "embeddings");
      metal::CommandGraph graph;
      encoder->encode(graph, kImage.grid(), pixelBuffer, embeddings);
      static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
      // A grid holds a group of any pool; the encoder takes its tower's
      // alone. The group's pixels and embeddings are whole, so only the pool
      // can refuse it.
      const ops::ImageGrid otherPool{kImage.gridHeight, kImage.gridWidth, 0, 0, 2, 1};
      const metal::MetalBuffer groupPixels = backend.allocateBuffer(
          otherPool.pixelBytes(descriptor.vision.patchSize), metal::BufferStorage::Shared, "group pixels");
      test::rejects(
          [&] {
            metal::CommandGraph other;
            encoder->encode(other, otherPool, groupPixels, embeddings);
          },
          "takes an image or a video's group of two frames",
          "the encoder took a video's group of a pool not its tower's");
      std::vector<double> tower(uint64_t{kImage.tokens} * hidden);
      const auto *words = static_cast<const uint16_t *>(embeddings.contents());
      for (uint64_t i = 0; i < tower.size(); ++i) tower[i] = widenBfloat16(words[i]);
      const std::vector<double> towerNormed = normed(tower, hidden);
      double squares = 0.0;
      for (const double value : tower) squares += value * value;
      const double towerRms = std::sqrt(squares / tower.size());
      require(towerRms > 100.0, "the tower's rows' RMS, " + std::to_string(towerRms) + ", tells no norm from none");

      // The rows each position's draft reads: the norm of its token's table
      // row, or of the tower's row of its image token.
      std::vector<double> expected(uint64_t{kPromptRows} * hidden);
      for (uint32_t row = 0; row < kPromptRows; ++row) {
        const auto out = expected.begin() + uint64_t{row} * hidden;
        if (row >= kImage.offset && row < kImage.end()) {
          std::copy_n(towerNormed.begin() + uint64_t{row - kImage.offset} * hidden, hidden, out);
          continue;
        }
        std::vector<double> table(hidden);
        for (uint32_t column = 0; column < hidden; ++column) table[column] = tokenCode(prompt[row], column) / 64.0;
        const std::vector<double> norm = normed(table, hidden);
        std::copy(norm.begin(), norm.end(), out);
      }

      Harness harness(backend, model);
      int failures = 0;
      std::vector<std::vector<Command>> staticRuns;
      for (const std::vector<uint32_t> &commands :
           {std::vector<uint32_t>{kPromptRows}, std::vector<uint32_t>{kSplitRow, kPromptRows - kSplitRow}}) {
        const std::vector<Command> ran = harness.run(prompt, pixels, commands);
        staticRuns.push_back(ran);
        uint32_t first = 0, misplaced = 0;
        double worst = 0.0, worstRaw = 1e9;
        for (size_t command = 0; command < commands.size(); ++command) {
          const std::vector<float> &captured = ran[command].captured;
          require(captured.size() >= uint64_t{commands[command]} * reads * hidden,
                  "a command captured fewer rows than it ran");
          for (uint32_t row = 0; row < commands[command]; ++row)
            for (uint32_t axis = 0; axis < 3; ++axis)
              misplaced += ran[command].positions[uint64_t{row} * 3 + axis] != first + row;
          for (uint32_t row = 0; row < commands[command]; ++row)
            for (uint32_t slot = 0; slot < reads; ++slot) {
              const uint32_t position = first + row;
              const std::span<const float> got(captured.data() + (uint64_t{row} * reads + slot) * hidden, hidden);
              const double error =
                  rowError(got, std::span(expected).subspan(uint64_t{position} * hidden, hidden), hidden);
              worst = std::max(worst, error);
              if (position >= kImage.offset && position < kImage.end())
                worstRaw = std::min(worstRaw,
                                    rowError(got, std::span(tower).subspan(uint64_t{position - kImage.offset} * hidden,
                                                                           hidden),
                                             hidden));
            }
          first += commands[command];
        }
        const bool pass = worst < 0.01 && worstRaw > 0.5 && !misplaced;
        std::printf("%zu command(s): worst row error against the normed rows %.5f, the nearest image row to the "
                    "tower's own row %.3f, positions not their row's index %u: %s\n",
                    commands.size(), worst, worstRaw, misplaced, pass ? "passed" : "FAILED");
        failures += !pass;
      }
      // Dynamic vision residency (--vision-dynamic): 0 vision bytes at idle, restores on demand
      // for image encoding, matches static vision bit-for-bit, and immediately frees back to 0.
      {
        const model::StreamableWeights staticSized = model::streamableWeights(root.path(), descriptor, {}, false);
        const model::StreamableWeights dynSized = model::streamableWeights(root.path(), descriptor, {}, true);
        const uint64_t beforeDynLoad = backend.memoryStats().allocatedBytes;
        model::LoadedModel dynModel =
            model::loadModel(backend, root.path(), descriptor, model::ModelLoadOptions{.visionDynamic = true});
        const uint64_t afterDynLoad = backend.memoryStats().allocatedBytes;
        require(dynModel.visionImages && dynModel.visionImages->released(),
                "--vision-dynamic must keep vision weights released at idle");
        require(dynModel.vision.actualAllocatedBytes == 0,
                "--vision-dynamic must report 0 resident vision bytes at idle");
        require(dynModel.vision.dynamicImageBytes == model.vision.actualAllocatedBytes &&
                    dynModel.vision.dynamicImageBytes > 0,
                "--vision-dynamic dynamicImageBytes mismatch");
        require(dynSized.loadedBytes + dynModel.vision.dynamicImageBytes == staticSized.loadedBytes,
                "streamableWeights with visionDynamic did not exclude vision tower bytes");
        // Pipeline pre-compilation works while vision weights are released.
        ops::ImageEncoder::preparePipelines(backend, dynModel.vision.tensors);
        require(dynModel.visionImages->released(), "preparePipelines must not restore dynamic vision weights");

        Harness dynHarness(backend, dynModel);
        dynHarness.verifyDynamicGovernorLifecycle(prompt, pixels);
        const std::array<std::vector<uint32_t>, 2> cmdSets{
            std::vector<uint32_t>{kPromptRows}, std::vector<uint32_t>{kSplitRow, kPromptRows - kSplitRow}};
        bool dynExact = true;
        uint64_t afterRun0 = 0, afterRun1 = 0;
        for (size_t idx = 0; idx < cmdSets.size(); ++idx) {
          const std::vector<Command> dynRan = dynHarness.run(prompt, pixels, cmdSets[idx]);
          require(dynModel.visionImages->released(),
                  "--vision-dynamic must release vision weights immediately after image encode");
          (idx == 0 ? afterRun0 : afterRun1) = backend.memoryStats().allocatedBytes;
          require(dynRan.size() == staticRuns[idx].size(), "dynamic vision command count mismatch");
          for (size_t c = 0; c < dynRan.size(); ++c) {
            if (dynRan[c].captured != staticRuns[idx][c].captured ||
                dynRan[c].positions != staticRuns[idx][c].positions)
              dynExact = false;
          }
        }
        const uint64_t dynAllocated = afterDynLoad - beforeDynLoad;
        const uint64_t expectedDynAllocated =
            dynModel.targetActualAllocatedBytes() + dynModel.draft.actualAllocatedBytes;
        const bool zeroVisionAtIdle = dynAllocated == expectedDynAllocated;
        const bool noLeak = afterRun1 == afterRun0;
        const bool dynOk = dynExact && zeroVisionAtIdle && noLeak;
        std::printf("vision-dynamic (%llu KiB freed at idle): bit-exact=%s, zero-vision-at-idle=%s, "
                    "released-after-encode=%s, repeat-run-no-leak=%s: %s\n",
                    static_cast<unsigned long long>(dynModel.vision.dynamicImageBytes / 1024),
                    dynExact ? "yes" : "NO", zeroVisionAtIdle ? "yes" : "NO",
                    dynModel.visionImages->released() ? "yes" : "NO", noLeak ? "yes" : "NO",
                    dynOk ? "passed" : "FAILED");
        failures += !dynOk;
      }
      std::printf(failures ? "muse-glimmer-image-rows: %d failures\n" : "muse-glimmer-image-rows: passed\n", failures);
      return failures ? 1 : 0;
    } catch (const std::exception &error) {
      std::cerr << "muse-glimmer-image-rows: " << error.what() << '\n';
      return 1;
    }
  }
}
