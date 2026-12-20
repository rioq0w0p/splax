<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

# Splax — Apple Silicon 向け Muse Glimmer 1.5 最適化エンジン（Splash フォーク）

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#ソースからのビルド)

> **フォーク表記**
>
> 本リポジトリは [**incoai/splash**](https://github.com/incoai/splash)（`v1.9.0`, commit `f3e5792c`, Apache License 2.0）をベースに、**Apple Silicon Mac で Muse Glimmer 1.5（30B）を最速・実用的に動かすこと**に焦点を当てた非公式の改変フォークです。上流ライセンスおよびサードパーティ帰属表記は [LICENSE](LICENSE)・[NOTICE](NOTICE)・[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) に保持しています。
>
> 旧 `v1.8.1` ベースの 35B フォークは [`v1.8.1-splax`](https://github.com/rioq0w0p/splax/tree/v1.8.1-splax) ブランチ・タグに残しています。

### Muse Glimmer 1.5 × Apple Silicon 向けの追加機能

[**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0)（Muse Glimmer 1.5 テキスト・画像・動画・LoRA・thinking budget 対応、Neural Engine FFN split、Metal 4 カーネル、永続プレフィックスキャッシュ）に、以下を追加しています。

1. **Vision / Dense Metal カーネル最適化**
   - `vision_qkv_prepare` の `bfloat4` ベクトル化＋threadgroup キャッシュ RoPE
   - `dense_linear` の cooperative tensor store＋GELU-tanh の高速 `exp2`
   - `dense_attention` の base-2 lazy rescale＋16 KiB in-place タイル
2. **HTTP `/v1/judgments` のマルチモーダル画像対応（`images` フィールド）**
   - エンジン側の `image_spans` / `pixel_provider` 対応を HTTP `/v1/judgments` に公開（`server/scoring.py` / `server/frontend.py`）。低遅延な Vision スコアリングに利用可能。
3. **文脈認識型の日本語出力ガード（`SPLASH_JA_GUARD=1`）**
   - オプトインで日本語会話中の簡体字・英語混入を抑止しつつ、コードブロックや明示的な引用は保護。

### Muse Glimmer 1.5（30B）実測ベンチマーク（M5 Max 40コア GPU / 64 GiB）

#### 1. 公式 4bit QAD（`INT4-Q4_K`）vs 6bit PTQ（`UD-Q6_K_XL`）

| モデル | 量子化 | Decode 速度比 | メモリ・スワップ影響（64 GiB） | 品質（3タスク評価） |
| :--- | :--- | ---: | ---: | :--- |
| **`INT4-Q4_K`（推奨）** | 公式 QAD 4bit | **1.53×** | **追加スワップ 0 MB** | 3/3 同等 |
| `UD-Q6_K_XL` | PTQ 6bit | 1.00× | +2.18 GB スワップ | 3/3 同等 |

#### 2. 実運用での速度・ツール呼出レスポンス（`INT4-Q4_K`）

| ワークロード | 実測結果 | 備考 |
| :--- | :--- | :--- |
| 対話（`reasoning_effort="none"`） | **112+ tok/s** / **TTFT ~71 ms** | 自然な日本語、簡体字・英語混入なし |
| 68 ツール定義読み込み（キャッシュヒット、`none`） | **TTFT 292〜616 ms** | ツール呼出 4/4 正確、雑談での誤呼出 0/2 |
| 厳格 JSON コードレビュー・監査（`low`） | **合計 ~1.2 秒** | 構造化 JSON 出力を一発パース |

### 今後のロードマップ（Muse 1.5 長文・Apple Silicon 最適化）

- **ハイブリッド KV キャッシュ**（Global 層 Q4 / Sliding-Window 層 BF16、Meta QAD 設計準拠）による長文 KV メモリの大幅圧縮
- **Training-Free ブロック疎 Prefill**（64K 以上で任意 ON）および **Paged KV 疎 Decode** による 128K〜1M 域の高速化

### ソースからのビルド

Apple Silicon Mac（Xcode Command Line Tools / Python 3.12+）でビルドできます。

```bash
git clone https://github.com/rioq0w0p/splax.git
cd splax
make
```

### クイックスタート（Muse Glimmer 1.5 30B INT4-Q4_K）

```bash
splash serve meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K \
  --port 18778 --served-model-name muse15 \
  --max-memory 22G --max-context 64K --max-concurrent-requests 2 \
  --kv-format int8 --activations auto --idle-release 30m --persistent-cache
```

### ライセンス・帰属表記

**Apache License 2.0** の下で公開しています（[LICENSE](LICENSE) / [NOTICE](NOTICE) / [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)）。コアエンジンのクレジットはすべて [incoai/splash](https://github.com/incoai/splash) およびコントリビューターに帰属します。
