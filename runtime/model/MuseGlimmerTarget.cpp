#include "model/MuseGlimmerTarget.hpp"

#include "ops/AneFfn.hpp"
#include "ops/Normalization.hpp"

#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {

namespace {

struct QuestAllocationSizes final {
  uint64_t cacheBytes = 0;
  uint64_t scoresBytes = 0;
  uint64_t selectedBytes = 0;
  uint32_t scoreStride = 0;
  uint32_t selectedStride = 0;
};

QuestAllocationSizes questAllocationSizes(const QwenTargetGeometry &geometry) noexcept {
  if (geometry.sparseGlobalPages < SPLASH_QUEST_MIN_BUDGET) return {};
  QuestAllocationSizes s;
  const uint64_t globalLayers = geometry.kvLayout.pageSlots();
  s.scoreStride = kv::kMaximumPhysicalTokens / kv::kPageTokens;
  s.selectedStride = geometry.sparseGlobalPages;
  s.cacheBytes = globalLayers * SPLASH_QUEST_CACHE_SLOTS * sizeof(SplashQuestPageSlot);
  s.scoresBytes = uint64_t{geometry.lanes} * SPLASH_QUEST_KV_HEADS * s.scoreStride * sizeof(float);
  s.selectedBytes = uint64_t{geometry.lanes} * SPLASH_QUEST_KV_HEADS * s.selectedStride * sizeof(SplashKvPage);
  return s;
}

} // namespace

QwenTargetScratchBytes qwenTargetScratchBytes(const MuseGlimmerLayout &, const QwenTargetGeometry &geometry,
                                              uint32_t, uint64_t) {
  QwenTargetScratchBytes result;
  if (const QuestAllocationSizes s = questAllocationSizes(geometry); s.cacheBytes) {
    result.decode += s.cacheBytes + s.scoresBytes + s.selectedBytes;
  }
  if (!geometry.qsaIndexerPath.empty()) {
    const uint32_t globalLayers = geometry.kvLayout.pageSlots();
    const MuseQsaAllocationSizes qsa = museQsaAllocationSizes(
        globalLayers, geometry.lanes, geometry.contextTokens(), geometry.stepRows(),
        ExecutionLimits::prefillTokenBudget);
    const uint64_t weightBytes =
        uint64_t{globalLayers} *
        (uint64_t{MUSE_QSA_HEADS + MUSE_QSA_KV_HEADS} * MUSE_QSA_HEAD_DIM * geometry.hiddenSize * sizeof(uint16_t) +
         2ULL * MUSE_QSA_HEAD_DIM * sizeof(float));
    result.decode += qsa.totalScratchBytes() + weightBytes;
  }
  return result;
}

MuseGlimmerTarget::MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  static_assert(MuseGlimmerLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  // Every layer attends, through the shared attention.
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  // Its layers' outputs, which their loop captures, and its stored token
  // rows (addDraftEmbedding).
  requireDraftRows(false, false);
  if (const QuestAllocationSizes s = questAllocationSizes(geometry_); s.cacheBytes) {
    questBuffers_.scoreStride = s.scoreStride;
    questBuffers_.selectedStride = s.selectedStride;
    questBuffers_.cache =
        backend_.allocateBuffer(s.cacheBytes, metal::BufferStorage::Shared, "quest-summary-cache");
    questBuffers_.scores =
        backend_.allocateBuffer(s.scoresBytes, metal::BufferStorage::Private, "quest-page-scores");
    questBuffers_.selectedPages =
        backend_.allocateBuffer(s.selectedBytes, metal::BufferStorage::Private, "quest-selected-pages");
    writeScratchConstants();
  }
  if (!geometry_.qsaIndexerPath.empty()) {
    qsaWeights_ = loadMuseQsaIndexer(geometry_.qsaIndexerPath, backend_, geometry_.layers,
                                     geometry_.kvLayout.windowedLayers, geometry_.hiddenSize);
    const MuseQsaAllocationSizes qsa = museQsaAllocationSizes(
        geometry_.kvLayout.pageSlots(), geometry_.lanes, geometry_.contextTokens(), geometry_.stepRows(),
        ExecutionLimits::prefillTokenBudget);
    qsaBuffers_ = allocateMuseQsaBuffers(backend_, qsa);
  }
}

QwenTargetScratchBytes MuseGlimmerTarget::allocatedScratchBytes() const noexcept {
  uint64_t decode = 0;
  if (questBuffers_) {
    decode += questBuffers_.cache.sizeBytes() + questBuffers_.scores.sizeBytes() +
              questBuffers_.selectedPages.sizeBytes();
  }
  if (qsaBuffers_) {
    decode += qsaBuffers_.allocatedBytes() + qsaWeights_.allocatedBytes;
  }
  return {.decode = decode};
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::scratchBuffers() const {
  std::vector<metal::MetalBuffer> result;
  if (questBuffers_) {
    result.push_back(questBuffers_.cache);
    result.push_back(questBuffers_.scores);
    result.push_back(questBuffers_.selectedPages);
  }
  if (qsaBuffers_) {
    const auto qsaBufs = qsaBuffers_.buffers();
    result.insert(result.end(), qsaBufs.begin(), qsaBufs.end());
  }
  return result;
}

void MuseGlimmerTarget::writeScratchConstants() {
  if (questBuffers_.cache && questBuffers_.cache.contents())
    std::memset(questBuffers_.cache.contents(), 0, questBuffers_.cache.sizeBytes());
  if (qsaBuffers_) qsaBuffers_.resetCacheAndPending();
}

void MuseGlimmerTarget::addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                                       const ops::StepRows &step) const {
  QwenTarget::addStateCommit(graph, buffers, step);
  if (!qsaBuffers_ || buffers.basePageTables.empty()) return;
  addMuseQsaCommit(graph, qsaBuffers_, ops::laneTable({buffers.basePageTables}), buffers.retainedRows,
                   buffers.laneRows, buffers.laneIds, buffers.committedPositions);
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) {
    planAttention(step);
    // A command that begins past the first layer, which the Neural Engine's
    // split never runs, reads the input norm the command before it left in
    // the chunk's normalized rows (addPrefillLayer).
    if (layers.first) step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), on the fp32
// stream in buffers.hidden[0], in place: through the shared post-normed dense
// FFN (addPrefillPostNormedFfn), split with the Neural Engine where the step
// is. The attention's output projection and the FFN's down projection write
// their bf16 rows into buffers.attentionOutput without a residual epilogue,
// and each post norm adds their norm to the stream, in one dispatch with the
// norm the next sublayer reads of it (Normalization::addRmsResidualRms): the
// FFN's, and the next layer's input norm, or a decode step's final norm, where
// the FFN's post norm runs on the GPU, so that a layer's bits do not depend on
// where its command ends. A prompt chunk hands the next layer's input norm on
// as plain rows in its own buffers.normalized, which outlive the other
// chunks' layers between (the scratch of the consumer's tables does not: the
// chunks of a group share it), and the input projection prepares its table;
// a decode step, one alone, hands on its table. A prompt chunk's last
// layer outputs the rows the runtime reads alone (planOutputRows), read row i
// as row i: its input norm and its q/k projection, which stores every row's
// key and value, run on every row; the read rows of the stream are gathered
// into buffers.hidden[1] (addReadResidual), which the layer's output work
// adds to and addPrefillExperts places back.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const MuseGlimmerLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm: the attention's
  // output, then the FFN's down projection's, in the attention output rows.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  std::vector<ops::AttentionBlocks> qsaBlocks;
  if (qsaWeights_ && qsaBuffers_ && !geometry_.kvLayout.windowed(index)) {
    const uint32_t globalSlot = geometry_.kvLayout.slot(index);
    std::vector<MuseQsaStepSequence> qsaSeqs;
    qsaSeqs.reserve(step.sequences.size());
    for (size_t s = 0; s < step.sequences.size(); ++s) {
      const QwenTargetPrefillSequence &seq = step.sequences[s];
      const uint32_t lists = step.qsaAttention ? step.qsaAttention->sequences()[s].lists() : 0u;
      const uint32_t seqRows = step.decode ? seq.chunk.chunk_tokens : seq.rows;
      qsaSeqs.push_back({seq.stateLane, seq.rowBegin, seqRows, static_cast<uint32_t>(seq.chunk.committed_tokens), lists});
    }
    qsaBlocks = addMuseQsaStep(backend_, step.graph, linear, qsaWeights_, qsaBuffers_, globalSlot, b.normalized,
                               step.pageTables.front(), b.laneRows,
                               step.decode ? step.decode->tree : metal::MetalBuffer{}, qsaSeqs, step.rows,
                               geometry_.qsaMinContext, step.decode != nullptr);
  }
  addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}}, qsaBlocks);
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, denseFfnInput(step, layer.ffn()));
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  if (index + 1 < geometry_.layers)
    ffnPostNorm.next = ops::NextNorm{
        weights_.layers[index + 1].inputNorm, b.normalized, b.linearScratch,
        step.decode ? linear.plan(weights_.layers[index + 1].mixer.inputProjection, step.rows).input()
                    : ops::LinearInput::Plain};
  else if (step.decode)
    ffnPostNorm.next = ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                                     linear.headInput(vocabularyProjection(), step.rows)};
  step.normalized = addPrefillPostNormedFfn(step, index, layer.ffn(), ffnInput, output, ffnPostNorm);
}

void MuseGlimmerTarget::addPrefillExperts(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
}

// A decode step's last layer wrote its final norm with its FFN's post norm
// (decode runs on the GPU alone).
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm);
  }
  return step.buffers.hidden[0];
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

} // namespace splash::model
