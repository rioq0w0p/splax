<p align="center">
  <strong>English</strong> | <a href="README.ja.md">日本語</a>
</p>

# Splax (Splash v1.9.0-Based Fork)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#building-from-source)

> **Fork Notice**
>
> This repository is an unofficial modified fork based on [**incoai/splash**](https://github.com/incoai/splash) (`v1.9.0`, commit `f3e5792c`, Apache License 2.0). Upstream licenses and third-party attributions are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
>
> The earlier `v1.8.1`-based 35B-optimized fork (`SPLASH_DRAFT_VOCAB_FILE`, `SPLASH_CROSS_LOOKUP`, `SPLASH_FAST_RESTORE`, `SPLASH_FOREGROUND_DECODE_GAP_MS`) is preserved at the [`v1.8.1-splax`](https://github.com/rioq0w0p/splax/tree/v1.8.1-splax) branch and tag.

### Overview

Built on [**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0) (Muse Glimmer 1.5 with images/video/LoRA/thinking budget, Neural Engine FFN split, DFlash 2 speculative decoding, Metal 4 kernels, persistent prefix cache), **Splax `v1.9.0-splax`** adds:

1. **Vision & Dense Metal Kernel Optimizations**
   - Vectorized `vision_qkv_prepare` with `bfloat4` and threadgroup-cached RoPE
   - Cooperative tensor stores in `dense_linear` and fast `exp2` in GELU-tanh
   - Base-2 lazy rescale and 16 KiB in-place tile in `dense_attention`
2. **Multimodal HTTP `/v1/judgments` (`images` support)**
   - Exposes `images` on HTTP `/v1/judgments` (`server/scoring.py`, `server/frontend.py`) backed by engine-level `image_spans` / `pixel_provider` support for low-latency Vision scoring (e.g., ~448 ms end-to-end UI state judgments).
3. **Context-Aware Japanese Output Guard (`SPLASH_JA_GUARD=1`)**
   - Opt-in (`SPLASH_JA_GUARD=1`) token-level guard that suppresses unwanted Simplified Chinese / English bleed in Japanese conversations while preserving code blocks and explicitly quoted terms.

### Live M5 Max (64 GiB) Benchmarks

Measured on **Apple M5 Max (40-core GPU, 64 GiB Unified Memory)**:

#### 1. Muse Glimmer 1.5 30B: INT4-Q4_K (QAD) vs UD-Q6_K_XL (PTQ)

| Variant | Quantization | Relative Decode Speed | Extra Swap (64 GiB Co-Residency) | Quality (3-task eval) |
| :--- | :--- | ---: | ---: | :--- |
| **`INT4-Q4_K` (Recommended)** | Official QAD 4-bit | **1.53×** | **0 MB** | 3/3 parity |
| `UD-Q6_K_XL` | PTQ 6-bit | 1.00× | +2.18 GB | 3/3 parity |

#### 2. Dual-Model Co-Residency on 64 GiB Unified Memory (0 MB Extra Swap)

Running **Qwen4-35B-A3B** (`--max-memory 30G --max-context 256K --max-concurrent-requests 5 --kv-format nvfp4 --state-format bf16 --decode-gap 150`, `SPLASH_JA_GUARD=1`) and **Muse Glimmer 1.5 30B INT4-Q4_K** (`--max-memory 22G --max-context 64K --max-concurrent-requests 2 --kv-format int8 --activations auto --idle-release 30m --persistent-cache`) simultaneously:

| Workload | Result | Notes |
| :--- | :--- | :--- |
| Alternating Qwen4 ↔ Muse 1.5 | **0% slowdown**, **0 MB extra swap** | Both remain fully resident |
| Simultaneous **Qwen4 5-way + Muse 1.5 1-way** | **~546 tok/s aggregate** | Qwen4: 84–91 tok/s × 5; Muse 1.5: **112.3 tok/s** (70.7 ms TTFT) |
| Muse 1.5 (`reasoning_effort="none"`) w/ 68 real tools | **292–616 ms cached TTFT** | 4/4 tool-call accuracy, 0/2 false tool calls |

### Building from Source

Requires Apple Silicon macOS with Xcode Command Line Tools and Python 3.12+:

```bash
git clone https://github.com/rioq0w0p/splax.git
cd splax
make
```

### Usage Examples

```bash
# Qwen4-35B-A3B (5-way parallel workhorse + Japanese output guard)
SPLASH_JA_GUARD=1 splash serve unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --port 18777 --served-model-name fn \
  --max-memory 30G --max-context 256K --max-concurrent-requests 5 \
  --ple-memory 2G --ple-file-cache on --kv-format nvfp4 \
  --state-format bf16 --decode-gap 150

# Muse Glimmer 1.5 30B INT4-Q4_K (resident conversational / cross-family sidecar)
splash serve meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K \
  --port 18778 --served-model-name muse15 \
  --max-memory 22G --max-context 64K --max-concurrent-requests 2 \
  --kv-format int8 --activations auto --idle-release 30m --persistent-cache
```

### License & Attribution

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)). All core engine credit belongs to [incoai/splash](https://github.com/incoai/splash) and its contributors.
