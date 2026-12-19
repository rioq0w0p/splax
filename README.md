<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

# Splax (Splash 35B-Optimized Fork)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.8.1-informational.svg)](https://github.com/incoai/splash/tree/1.8.1)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#building-from-source)

> **Fork Notice**
>
> This repository is an unofficial modified fork based on [**incoai/splash**](https://github.com/incoai/splash) (`v1.8.1`, commit `2589261f`, Apache License 2.0), adding four custom optimizations and foreground scheduler tuning tailored for 35B-class MoE models (such as Qwen3.6-35B-A3B / Qwen4-35B-A3B) on Apple Silicon. Upstream licenses and third-party attributions are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

### Overview

This fork builds on [**incoai/splash** v1.8.1](https://github.com/incoai/splash/tree/1.8.1) (DFlash 2 speculative decoding, specialized Metal 4 kernels, automatic memory planning) and adds four opt-in optimizations plus foreground decode-gap scheduler tuning, keeping upstream behavior intact by default.

### Benchmarks & Comparison (35B-A3B Class on Apple Silicon)

Comparison against unmodified `llama.cpp` and upstream `incoai/splash` (upstream reference figures from the [official Splash README](https://github.com/incoai/splash) and [Splash Releases](https://github.com/incoai/splash/releases)):

| Engine | Hardware / Model (35B-A3B) | Decode | Prefill (32K) / Cached TTFT | Source |
| --- | --- | ---: | ---: | --- |
| **llama.cpp** (unmodified, Metal) | M5 Pro (20-core) / M3 Max (40-core), UD-Q4_K_M | 66–69 tok/s | — | [Upstream Splash README](https://github.com/incoai/splash#gguf-against-llamacpp) |
| **Splash** (default upstream, GGUF) | M5 Pro (20-core) / M3 Max (40-core), UD-Q4_K_M | 175–209 tok/s | — | [Upstream Splash README](https://github.com/incoai/splash#gguf-against-llamacpp) |
| **Splash** (default upstream, MLX 4-bit) | M5 Pro (16-core), Qwen3.6-35B-A3B | 210 tok/s | **2,011 tok/s** / **123 ms** cached TTFT | [Upstream Splash README](https://github.com/incoai/splash#performance) |
| **Splash** (default upstream, v1.8.2) | M5 Max (36 GB), Qwen4-35B-A3B MLX 4-bit | 256 tok/s avg | Inherits Metal 4 + ANE prefill | [Splash Releases](https://github.com/incoai/splash/releases) |
| **Splax (this fork)** | M5 Max, 35B-A3B + DFlash 2 + 4 optimizations | **205–368 tok/s** (peak **467 tok/s**) | Inherits Metal 4 + ANE prefill + foreground prefill clamping (`SPLASH_FOREGROUND_DECODE_GAP_MS`) | Live M5 Max measurements |

> Note: Rows come from different hardware tiers, quantizations, and prompt mixes and are shown for orientation rather than a single-harness A/B test. Actual throughput depends on GPU core count, unified memory bandwidth, power mode, context length, and acceptance rate.

### Four Custom Optimizations

1. **`SPLASH_DRAFT_VOCAB_FILE` — Compact Draft Vocabulary Head**
   - Packs selected rows of the draft LM head (from a sorted unique little-endian `uint32_t` file whose length is a multiple of `QUANT_TILE_ROWS` = 64) into a compact projection with a GPU `token_map` buffer used directly in `draft_select_top16_sharded`.
   - Dynamically falls back to the full/subset head whenever more than 2 out-of-vocabulary tokens appear in the recent 32-token window (**strictly lossless**).
   - Auto-loads `<model-root>/draft/draft_vocab.u32` if present, or set `SPLASH_DRAFT_VOCAB_FILE=/path/to/file.u32` (`0` / `off` / `none` to disable).

2. **`SPLASH_CROSS_LOOKUP` — Cross-Request Rolling N-gram Lookup Cache**
   - Adds a fixed-memory (~2.5 MiB: 128K-token ring buffer + 64K×4-way hash table) cross-request N-gram cache (`CrossRequestLookup`, 4-gram key, minimum match length 6, `<100 ns` lookup) with independent acceptance rate tracking (`crossLookupAcceptance`).
   - Ingests up to the last 32,768 tokens from completed requests separated by sentinels. Proposals are still verified by the target model (**strictly lossless**).
   - Enable with `SPLASH_CROSS_LOOKUP=1` (optional `SPLASH_CROSS_LOOKUP_STATS=1` for logging).

3. **`SPLASH_FAST_RESTORE` — Fast Weight Image Restore & Batched Residency Commits**
   - Coalesces `MTLResidencySet` commits via `beginResidencyBatch()` / `endResidencyBatch()` during bulk release and restore.
   - Atomically caches layout-converted weight images as content-addressed `.wimg` files (FNV-1a 64-bit keyed) and restores them via parallel `F_NOCACHE` `pread`, automatically falling back to normal conversion on cache miss or I/O error.
   - Enable with `SPLASH_FAST_RESTORE=1`; override directory with `SPLASH_WEIGHT_CACHE_DIR` (default: `$HOME/Library/Caches/Splash/weight-cache`).

4. **`SPLASH_JA_GUARD` — Context-Aware Japanese Output Guard**
   - Implements Splash's `TokenMask` interface (`ConstraintMode.TOKEN_MASK`) to run overlapped with GPU verification with zero C++/Metal changes.
   - Precomputes ~31 KB `uint32` vocabulary bitmasks at startup (<0.2s) to prevent non-CP932 kanji, Chinese-only words, non-Japanese scripts, incomplete bad UTF-8 continuations, and stray English prose bleed in Japanese responses.
   - Automatically relaxes inside `<think>`, `<tool_call>`, code fences, inline code, URLs, LaTeX, parentheses, prompt vocabulary, and explicit foreign/English output requests; composes safely with inner structured-output constraints.
   - Enable with `SPLASH_JA_GUARD=1`.

5. **Supporting Scheduler Tuning (`SPLASH_DECODE_GAP_MS`, `SPLASH_FOREGROUND_DECODE_GAP_MS`)**
   - Allows clamping prefill chunking/passes (`10.0`–`5000.0` ms) to keep interactive foreground decode latency smooth under concurrent prefill load.

### Building from Source

Requirements: Apple Silicon Mac, macOS 26.4+, Xcode 26+ (with Metal 4 toolchain; run `xcodebuild -downloadComponent MetalToolchain` if not installed), Python 3.12–3.14.

```bash
make -j$(sysctl -n hw.ncpu)
make install-environment

SPLASH_CROSS_LOOKUP=1 \
SPLASH_FAST_RESTORE=1 \
SPLASH_JA_GUARD=1 \
./splash serve --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M --port 8000
```

### Upstream Documentation & Licensing

- Upstream repository: [incoai/splash](https://github.com/incoai/splash) (`v1.8.1`)
- Detailed engine/server/API/model documentation (from upstream): [docs/README.md](docs/README.md) · [docs/server.md](docs/server.md) · [docs/api.md](docs/api.md) · [docs/models.md](docs/models.md)
- Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the summary of fork modifications and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for third-party attributions (including MIT-licensed material from llama.cpp, Looped Qwen, HumanEvalPack, and Apache-2.0 material from oMLX). Model weights keep their own licenses.
