<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

# Splax — Muse Glimmer 1.5-Optimized Fork of Splash for Apple Silicon

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#building-from-source)

> **Fork Notice**
>
> This repository is an unofficial modified fork based on [**incoai/splash**](https://github.com/incoai/splash) (`v1.9.0`, commit `f3e5792c`, Apache License 2.0), focused on making **Muse Glimmer 1.5 (30B)** as fast and practical as possible on Apple Silicon Macs. Upstream licenses and third-party attributions are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
>
> The earlier `v1.8.1`-based 35B fork is preserved at the [`v1.8.1-splax`](https://github.com/rioq0w0p/splax/tree/v1.8.1-splax) branch and tag.

### Why Splax for Muse Glimmer 1.5 on Mac

Built on [**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0) (Muse Glimmer 1.5 text/image/video/LoRA/thinking-budget support, Neural Engine FFN split, Metal 4 kernels, persistent prefix cache), **Splax `v1.9.0-splax`** adds:

1. **Vision & Dense Metal Kernel Optimizations**
   - Vectorized `vision_qkv_prepare` with `bfloat4` and threadgroup-cached RoPE
   - Cooperative tensor stores in `dense_linear` and fast `exp2` in GELU-tanh
   - Base-2 lazy rescale and 16 KiB in-place tile in `dense_attention`
2. **Multimodal HTTP `/v1/judgments` (`images` support)**
   - Exposes `images` on HTTP `/v1/judgments` (`server/scoring.py`, `server/frontend.py`) backed by engine-level `image_spans` / `pixel_provider` for low-latency Vision scoring.
3. **Context-Aware Japanese Output Guard (`SPLASH_JA_GUARD=1`)**
   - Opt-in token-level guard that suppresses unwanted Simplified Chinese / English bleed in Japanese conversations while preserving code blocks and quoted terms.

### Muse Glimmer 1.5 (30B) Benchmarks on Apple M5 Max (40-core GPU, 64 GiB)

#### 1. Official 4-bit QAD (`INT4-Q4_K`) vs 6-bit PTQ (`UD-Q6_K_XL`)

| Variant | Quantization | Relative Decode Speed | Memory / Swap Impact (64 GiB) | Quality (3-task eval) |
| :--- | :--- | ---: | ---: | :--- |
| **`INT4-Q4_K` (Recommended)** | Official QAD 4-bit | **1.53×** | **0 MB extra swap** | 3/3 parity |
| `UD-Q6_K_XL` | PTQ 6-bit | 1.00× | +2.18 GB swap | 3/3 parity |

#### 2. Real-World Speed & Tool-Calling Responsiveness (`INT4-Q4_K`)

| Workload | Result | Notes |
| :--- | :--- | :--- |
| Interactive chat (`reasoning_effort="none"`) | **112+ tok/s**, **~71 ms TTFT** | Natural Japanese, zero CJK/EN bleed |
| 68-tool agent schema (cached prefix, `reasoning_effort="none"`) | **292–616 ms TTFT** | 4/4 tool-call accuracy, 0/2 false tool calls |
| Structured JSON code review / audit (`reasoning_effort="low"`) | **~1.2 s total** | Strict JSON pass-through |

### Roadmap (Muse Glimmer 1.5 Long-Context & Apple Silicon Tuning)

- **Hybrid KV Cache** (Global layers Q4 / Sliding-Window layers BF16, aligned with Meta QAD design) to dramatically cut long-context KV footprint on 36–64 GiB Macs
- **Training-Free Block-Sparse Prefill** (64K+ opt-in) & **Paged KV Sparse Decode** for 128K–1M contexts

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
  --max-memory 22G --max-context 64K --max-concurrent-requests 2 \
  --kv-format int8 --activations auto --idle-release 30m --persistent-cache
```

### License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)). All core engine credit belongs to [incoai/splash](https://github.com/incoai/splash) and its contributors.
