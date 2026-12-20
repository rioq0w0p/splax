<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

# Splax（Splash v1.9.0 ベース独自フォーク）

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#ソースからのビルド)

> **フォーク表記**
>
> 本リポジトリは [**incoai/splash**](https://github.com/incoai/splash)（`v1.9.0`, commit `f3e5792c`, Apache License 2.0）をベースにした非公式の改変フォークです。上流ライセンスおよびサードパーティ帰属表記は [LICENSE](LICENSE)・[NOTICE](NOTICE)・[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) に保持しています。
>
> 旧 `v1.8.1` ベースの 35B 最適化版（`SPLASH_DRAFT_VOCAB_FILE` / `SPLASH_CROSS_LOOKUP` / `SPLASH_FAST_RESTORE` / `SPLASH_FOREGROUND_DECODE_GAP_MS`）は [`v1.8.1-splax`](https://github.com/rioq0w0p/splax/tree/v1.8.1-splax) ブランチ・タグに残しています。

### 概要

[**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0)（Muse Glimmer 1.5 画像・動画・LoRA・thinking budget 対応、Neural Engine FFN split、DFlash 2 投機デコード、Metal 4 カーネル、永続プレフィックスキャッシュ）に、以下の 3 点を追加しています。

1. **Vision / Dense Metal カーネル最適化**
   - `vision_qkv_prepare` の `bfloat4` ベクトル化＋threadgroup キャッシュ RoPE
   - `dense_linear` の cooperative tensor store＋GELU-tanh の高速 `exp2`
   - `dense_attention` の base-2 lazy rescale＋16 KiB in-place タイル
2. **HTTP `/v1/judgments` のマルチモーダル画像対応（`images` フィールド）**
   - エンジン側の `image_spans` / `pixel_provider` 対応を HTTP `/v1/judgments` に公開（`server/scoring.py` / `server/frontend.py`）。デスクトップ画面の低遅延 Vision 判定（実測 ~448 ms）等に利用可能。
3. **文脈認識型の日本語出力ガード（`SPLASH_JA_GUARD=1`）**
   - オプトイン（`SPLASH_JA_GUARD=1`）で日本語会話中の簡体字・英語混入を抑止しつつ、コードブロックや明示的な引用は保護。

### M5 Max（64 GiB）実測ベンチマーク

測定環境: **Apple M5 Max（40コア GPU / 64 GiB ユニファイドメモリ）**

#### 1. Muse Glimmer 1.5 30B: INT4-Q4_K（QAD）vs UD-Q6_K_XL（PTQ）

| モデル | 量子化 | Decode 速度比 | 追加スワップ（64 GiB 同居時） | 品質（3タスク評価） |
| :--- | :--- | ---: | ---: | :--- |
| **`INT4-Q4_K`（推奨）** | 公式 QAD 4bit | **1.53×** | **0 MB** | 3/3 同等 |
| `UD-Q6_K_XL` | PTQ 6bit | 1.00× | +2.18 GB | 3/3 同等 |

#### 2. 64 GiB ユニファイドメモリでの 2モデル同時常駐（追加スワップ 0 MB）

**Qwen4-35B-A3B**（`--max-memory 30G --max-context 256K --max-concurrent-requests 5 --kv-format nvfp4 --state-format bf16 --decode-gap 150`, `SPLASH_JA_GUARD=1`）と **Muse Glimmer 1.5 30B INT4-Q4_K**（`--max-memory 22G --max-context 64K --max-concurrent-requests 2 --kv-format int8 --activations auto --idle-release 30m --persistent-cache`）を同時常駐させた実測値：

| 負荷パターン | 実測結果 | 備考 |
| :--- | :--- | :--- |
| Qwen4 ↔ Muse 1.5 交互実行 | **速度低下 0%** / **追加スワップ 0 MB** | 両モデル常駐を維持 |
| **Qwen4 5並列 ＋ Muse 1.5 1並列** 同時実行 | **合計 約 546 tok/s** | Qwen4: 84〜91 tok/s × 5、Muse 1.5: **112.3 tok/s**（TTFT 70.7 ms） |
| Muse 1.5（`reasoning_effort="none"`）68ツール定義読み込み時 | **キャッシュヒット TTFT 292〜616 ms** | ツール呼出 4/4 正確、雑談での誤呼出 0/2 |

### ソースからのビルド

Apple Silicon Mac（Xcode Command Line Tools / Python 3.12+）でビルドできます。

```bash
git clone https://github.com/rioq0w0p/splax.git
cd splax
make
```

### 起動例（2モデル同居）

```bash
# Qwen4-35B-A3B（5並列ワークホース・256K・日本語ガード有効）
SPLASH_JA_GUARD=1 splash serve unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --port 18777 --served-model-name fn \
  --max-memory 30G --max-context 256K --max-concurrent-requests 5 \
  --ple-memory 2G --ple-file-cache on --kv-format nvfp4 \
  --state-format bf16 --decode-gap 150

# Muse Glimmer 1.5 30B INT4-Q4_K（会話メイン・異ファミリーレビュー用サイドカー）
splash serve meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K \
  --port 18778 --served-model-name muse15 \
  --max-memory 22G --max-context 64K --max-concurrent-requests 2 \
  --kv-format int8 --activations auto --idle-release 30m --persistent-cache
```

### ライセンス・帰属表記

**Apache License 2.0** の下で公開しています（[LICENSE](LICENSE) / [NOTICE](NOTICE) / [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)）。コアエンジンのクレジットはすべて [incoai/splash](https://github.com/incoai/splash) およびコントリビューターに帰属します。
