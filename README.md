<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

# Splax — Muse Glimmer 1.5-Optimized Fork of Splash for Apple Silicon

[![Version](https://img.shields.io/badge/version-v2.3.0-brightgreen.svg)](https://github.com/rioq0w0p/splax/releases/tag/v2.3.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#building-from-source)

> **Fork Notice**
>
> This repository is an unofficial modified fork based on [**incoai/splash**](https://github.com/incoai/splash) (`v1.9.0`, commit `f3e5792c`, Apache License 2.0), focused on making **Muse Glimmer 1.5 (30B)** as fast and practical as possible on Apple Silicon Macs. Upstream licenses and third-party attributions are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
>
> The earlier 35B fork (based on upstream `v1.8.1`) is available as release [`v1.0.0`](https://github.com/rioq0w0p/splax/releases/tag/v1.0.0).

### Why Splax for Muse Glimmer 1.5 on Mac

Built on [**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0) (Muse Glimmer 1.5 text/image/video/LoRA/thinking-budget support, Neural Engine FFN split, Metal 4 kernels, persistent prefix cache), **Splax `v2.3.0`** adds:

1. **Opt-In Training-Free Quest QK Block-Sparse Attention (`--sparse-global-pages N`)** *(New in v2.3.0)*
   - Targets Muse Glimmer 1.5's 13 Global NoPE layers (`Window == 0`, layers `3, 7, ..., 51`) with an on-GPU 4-way set-associative INT8 `[k_min, k_max]` page summary cache, unit-L2-normalized point-vector GQA scoring, bidirectional 1-page boundary propagation, and 2-pass radix Top-K page selection (Sink + Top-K Middle + Recent/Chunk Tail) across NVFP4, INT8, and BF16 KV caches.
   - Default `0` (exact dense). With `--sparse-global-pages 512`, **124K Prefill speeds up +36.8%** (`140.4 s` → `102.6 s`, `1,211 tok/s`) with **100% exact 124K Needle-in-a-Haystack recall**, and **240K Prefill scales linearly** (`200.6 s`, `1,197 tok/s`, `69.3 tok/s` decode).
2. **Lossless Online PV-Skip for Long-Context Prefill & Decode** *(v2.2.0)*
   - Training-free, zero-extra-memory Metal 4 optimization in both `chunk_attention` (Prefill) and `paged_attention` (Decode / Tree-Verify) across NVFP4, INT8, and BF16 KV caches: skips V-page memory loads, NVFP4 V dequantization, and PV matmuls whenever a 32-token page's total unnormalized weight sum is `< 1e-4` (`1e-5` for INT8) of the running softmax denominator (well below BF16's `7.8e-3` ULP).
   - Sustains **133.3 tok/s** (`6.5 tok/cycle` DFlash-2) at **114K context** on M5 Max (**2.91×** Meta official `muse-inference`'s `45.8 tok/s` at 128K).
3. **Native 4-bit NVFP4 KV Cache for Muse Glimmer 1.5 (`--kv-format nvfp4`)**
   - Full Metal 4 E2M1 + E4M3 (block-16) KV cache across all 52 layers (13 Global NoPE + 39 Sliding-Window `w2047`), covering QKV store, path commit, Prefill (`chunk_attention`), and Decode/Tree-Verify (`paged_attention`) via 8 KiB threadgroup SRAM staging.
   - Cuts KV page memory by **45.5% vs INT8** (`480 KiB` vs `880 KiB` per 32-token page) and **71.9% vs BF16** — fitting a full **1M-token context** on the 13 Global layers in **~3.66 GiB** of KV cache.
4. **Vision & Dense Metal Kernel Optimizations**
   - Vectorized `vision_qkv_prepare` with `bfloat4` and threadgroup-cached RoPE
   - Cooperative tensor stores in `dense_linear` and fast `exp2` in GELU-tanh
   - Base-2 lazy rescale and 16 KiB in-place tile in `dense_attention`
5. **Multimodal HTTP `/v1/judgments` (`images` support)**
   - Exposes `images` on HTTP `/v1/judgments` (`server/scoring.py`, `server/frontend.py`) backed by engine-level `image_spans` / `pixel_provider` for low-latency Vision scoring.
6. **Context-Aware Japanese Output Guard (`SPLASH_JA_GUARD=1`)**
   - Opt-in token-level guard that suppresses unwanted Simplified Chinese / English bleed in Japanese conversations while preserving code blocks and quoted terms.

### Muse Glimmer 1.5 (30B) Benchmarks on Apple M5 Max

#### 1. Splax / Splash vs Meta Official `muse-inference` vs Plain GGUF (No DFlash-2)

Measured on **Apple M5 Max (40-core GPU, 64 GiB)** with `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + 16-row Metal DFlash-2 tree verification, compared against Meta's published M5 Max numbers ([Meta Research Blog](https://research.meta.ai/blog/muse-glimmer-1-5)) and the same GGUF without DFlash-2 (`--plain 1`, representative of standard memory-bandwidth-bound dense 30B Q4_K GGUF / `llama.cpp` execution without DFlash-2).

| Runtime / Configuration | Short-Context Decode | 8K-Context Decode | Peak Memory | Relative to Meta Official |
| :--- | ---: | ---: | ---: | ---: |
| **Splax (`INT4-Q4_K` + DFlash-2, EN coding greedy)** | **146.8–161.3 tok/s** | **142.0 tok/s** (8K summary) | **17.1–17.6 GiB** | **2.64–2.90×** (short) / **2.84×** (8K) |
| **Splax (`INT4-Q4_K` + DFlash-2, structured greedy)** | **184.1 tok/s** | — | **17.1–17.6 GiB** | **3.31×** |
| **Splax (`INT4-Q4_K` + DFlash-2, Meta sampling `T=1.0`)** | **101.8 tok/s** | — | **17.1–17.6 GiB** | **1.83×** |
| **Splax (`INT4-Q4_K` + DFlash-2, prose A/B)** | **82.0 tok/s** | **91.7 tok/s** | **17.1–17.6 GiB** | **1.48×** (short) / **1.83×** (8K) |
| **Splax (`INT4-Q4_K` + DFlash-2, JA tech greedy)** | **57.8–61.6 tok/s** | — | **17.1–17.6 GiB** | **1.04–1.11×** |
| **Meta Official `muse-inference`** (ExecuTorch / Helion, QAD INT4) | 55.6 tok/s (128 tok) | 50.0 tok/s (8K) | ~22.1 GiB (+2.5–3.5 GiB runtime) | 1.00× |
| **Plain GGUF without DFlash-2** (`--plain 1`, `llama.cpp`-class dense Q4_K) | 31.98 tok/s (256 tok) | 31.08 tok/s (8K) | ~17 GiB | 0.58× (short) / 0.62× (8K) |

- **Why the gap is so large**: Dense 30B Q4_K is memory-bandwidth-bound at ~31–32 tok/s when decoding 1 token per pass (`30.74 ms/step`). Splash/Splax's 16-row Metal tree verification (`gguf_matrix_*_m16`) amortizes weight reads across 16 candidate tokens — raising cycle time only +25% (`30.74 ms` → `38.41 ms` including the 5-layer DFlash-2 draft) while accepting **3.1–7.1 tokens/cycle** (**2.6–5.0×** faster than plain GGUF, and **1.5–3.3×** faster than Meta's official `muse-inference`).
- **Upstream reference**: [`incoai/splash` v1.9.0](https://github.com/incoai/splash/tree/1.9.0) reports **142 tok/s** coding decode and **1,181 tok/s** prefill on a 32-core M5 Max.

#### 2. KV Cache Format A/B: `--kv-format int8` vs `--kv-format nvfp4` (M5 Max, `--max-context 128K`)

| Metric / Workload | `--kv-format int8` | `--kv-format nvfp4` | Delta |
| :--- | ---: | ---: | ---: |
| KV Page Size (32 tok, 52 layers) | 880 KiB | **480 KiB** | **-45.5%** |
| 1M Context Global KV (13 layers) | ~6.9 GiB | **~3.66 GiB** | **-47.0%** |
| Short EN Coding (173 in → 256 out, 2-run avg) | 175.6 tok/s (`6.2–7.1` tok/cycle) | **171.6 tok/s** (`6.4–6.7` tok/cycle) | -2.3% |
| 36K Long Context Prefill (36,069 in) | 27.2 s (`1,328` tok/s) | 30.3 s (`1,191` tok/s) | -10.3% |
| 36K Long Context Decode (128 out) | 62.5 tok/s (`2.6` tok/cycle) | **60.1 tok/s** (`2.6` tok/cycle) | -3.8% |
| 69K Needle-in-a-Haystack (`69,349` in) | — | **100% exact recall** (`65.7 s` TTFT, **97.7 tok/s** decode, `4.3` tok/cycle) | Verified |
| 114K Long Context (`114,177` in, `v2.2.0` PV-Skip) | — | `125.5 s` TTFT, **133.3 tok/s** decode (`6.5` tok/cycle) | **2.91×** Meta 128K (`45.8`) |

#### 3. Opt-In Quest QK Block-Sparse Attention A/B (`v2.3.0`, M5 Max, `--kv-format nvfp4`, `reasoning_effort="none"`)

| Workload / Mode | Input Tokens | TTFT | Prefill Speed | Decode Speed | Exact Needle Recall |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 124K Dense (`--sparse-global-pages 0`) | 124,243 | 140.4 s | 885 tok/s | 62.2 tok/s | **100% exact** |
| **124K Quest (`--sparse-global-pages 512`)** | 124,243 | **102.6 s** | **1,211 tok/s (+36.8%)** | **65.2 tok/s** | **100% exact** |
| **240K Quest (`--sparse-global-pages 512`)** | 240,244 | **200.6 s** | **1,197 tok/s (linear)** | **69.3 tok/s** | Opt-in speed mode |

#### 4. Real-World Responsiveness & Agent Tool Calling (`INT4-Q4_K`)

| Workload | Result | Notes |
| :--- | :--- | :--- |
| Interactive chat (`reasoning_effort="none"`) | **112+ tok/s**, **~71 ms TTFT** | Natural Japanese, zero CJK/EN bleed |
| 68-tool agent schema (cached prefix, `reasoning_effort="none"`) | **292–616 ms TTFT** | 4/4 tool-call accuracy, 0/2 false tool calls |
| Structured JSON code review / audit (`reasoning_effort="low"`) | **~1.2 s total** | Strict JSON pass-through |

### Roadmap (Muse Glimmer 1.5 Long-Context & Apple Silicon Tuning)

- [x] **Native 4-bit NVFP4 KV Cache (`--kv-format nvfp4`)** for Muse Glimmer 1.5 *(shipped in `v2.1.0`)*
- [x] **Lossless Online PV-Skip** for long-context Prefill & Decode across NVFP4 / INT8 / BF16 *(shipped in `v2.2.0`)*
- [x] **Opt-In Quest QK Block-Sparse Prefill & Decode (`--sparse-global-pages N`)** for 128K–256K+ contexts *(shipped in `v2.3.0`)*

### Building from Source

Requires Apple Silicon macOS with Xcode Command Line Tools and Python 3.12+:

```bash
git clone https://github.com/rioq0w0p/splax.git
cd splax
make
```

### Quick Start (Muse Glimmer 1.5 30B INT4-Q4_K)

```bash
splash serve meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K \
  --port 18778 --served-model-name muse15 \
  --max-memory 22G --max-context 128K --max-concurrent-requests 2 \
  --kv-format nvfp4 --activations auto --idle-release 30m --persistent-cache
```

### License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)). All core engine credit belongs to [incoai/splash](https://github.com/incoai/splash) and its contributors.
