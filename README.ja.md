<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

# Splax — Apple Silicon 向け Muse Glimmer 1.5 最適化エンジン（Splash フォーク）

[![Version](https://img.shields.io/badge/version-v2.0.0-brightgreen.svg)](https://github.com/rioq0w0p/splax/releases/tag/v2.0.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#ソースからのビルド)

> **フォーク表記**
>
> 本リポジトリは [**incoai/splash**](https://github.com/incoai/splash)（`v1.9.0`, commit `f3e5792c`, Apache License 2.0）をベースに、**Apple Silicon Mac で Muse Glimmer 1.5（30B）を最速・実用的に動かすこと**に焦点を当てた非公式の改変フォークです。上流ライセンスおよびサードパーティ帰属表記は [LICENSE](LICENSE)・[NOTICE](NOTICE)・[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) に保持しています。
>
> 旧 35B 向けフォーク（上流 `v1.8.1` ベース）はリリース [`v1.0.0`](https://github.com/rioq0w0p/splax/releases/tag/v1.0.0) として公開しています。

### Muse Glimmer 1.5 × Apple Silicon 向けの追加機能

[**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0)（Muse Glimmer 1.5 テキスト・画像・動画・LoRA・thinking budget 対応、Neural Engine FFN split、Metal 4 カーネル、永続プレフィックスキャッシュ）に、**Splax `v2.0.0`** では以下を追加しています。

1. **Vision / Dense Metal カーネル最適化**
   - `vision_qkv_prepare` の `bfloat4` ベクトル化＋threadgroup キャッシュ RoPE
   - `dense_linear` の cooperative tensor store＋GELU-tanh の高速 `exp2`
   - `dense_attention` の base-2 lazy rescale＋16 KiB in-place タイル
2. **HTTP `/v1/judgments` のマルチモーダル画像対応（`images` フィールド）**
   - エンジン側の `image_spans` / `pixel_provider` 対応を HTTP `/v1/judgments` に公開（`server/scoring.py` / `server/frontend.py`）。低遅延な Vision スコアリングに利用可能。
3. **文脈認識型の日本語出力ガード（`SPLASH_JA_GUARD=1`）**
   - オプトインで日本語会話中の簡体字・英語混入を抑止しつつ、コードブロックや明示的な引用は保護。

### Muse Glimmer 1.5（30B）実測ベンチマーク（Apple M5 Max）

#### 1. Splax / Splash vs Meta 公式 `muse-inference` vs Plain GGUF（DFlash-2 なし）

**Apple M5 Max（40コア GPU / 64 GiB）** で `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`＋Metal DFlash-2（16-row tree 検証）を実測し、Meta 公式の M5 Max 公称値（[Meta Research Blog](https://research.meta.ai/blog/muse-glimmer-1-5)）および同 GGUF の DFlash-2 オフ実行（`--plain 1`、非投機的な標準 `llama.cpp` 相当の dense 30B Q4_K メモリ帯域律速ベースライン）と比較した結果です。

| ランタイム / 条件 | 短文 Decode | 8K 文脈 Decode | ピークメモリ | Meta 公式比 |
| :--- | ---: | ---: | ---: | ---: |
| **Splax（`INT4-Q4_K` + DFlash-2、英語コード Greedy）** | **146.8–161.3 tok/s** | **142.0 tok/s**（8K 要約） | **17.1–17.6 GiB** | **2.64–2.90×**（短文）/ **2.84×**（8K） |
| **Splax（`INT4-Q4_K` + DFlash-2、構造化出力 Greedy）** | **184.1 tok/s** | — | **17.1–17.6 GiB** | **3.31×** |
| **Splax（`INT4-Q4_K` + DFlash-2、Meta 推奨設定 `T=1.0`）** | **101.8 tok/s** | — | **17.1–17.6 GiB** | **1.83×** |
| **Splax（`INT4-Q4_K` + DFlash-2、散文 A/B）** | **82.0 tok/s** | **91.7 tok/s** | **17.1–17.6 GiB** | **1.48×**（短文）/ **1.83×**（8K） |
| **Splax（`INT4-Q4_K` + DFlash-2、日本語技術解説 Greedy）** | **57.8–61.6 tok/s** | — | **17.1–17.6 GiB** | **1.04–1.11×** |
| **Meta 公式 `muse-inference`**（ExecuTorch / Helion, QAD INT4） | 55.6 tok/s（128 tok） | 50.0 tok/s（8K） | ~22.1 GiB（+2.5–3.5 GiB バッファ） | 1.00× |
| **Plain GGUF（DFlash-2 なし）**（`--plain 1`、`llama.cpp` 相当の標準 Q4_K） | 31.98 tok/s（256 tok） | 31.08 tok/s（8K） | ~17 GiB | 0.58×（短文）/ 0.62×（8K） |

- **なぜここまで差がつくのか**: dense 30B Q4_K は 1 トークンずつの通常デコードだとメモリ帯域律速で ~31–32 tok/s（`30.74 ms/step`）に張り付きます。Splash/Splax の 16-row Metal tree 検証（`gguf_matrix_*_m16`）は重み読み込みを 16 候補で償却するため、5層 DFlash-2 ドラフト込みでも 1 サイクルのコスト増は **+25%**（`30.74 ms` → `38.41 ms`）に抑えつつ **3.1–7.1 tok/cycle** を受理します（Plain GGUF 比 **2.6–5.0×**、Meta 公式比 **1.5–3.3×**）。
- **上流参考値**: [`incoai/splash` v1.9.0](https://github.com/incoai/splash/tree/1.9.0) では 32 コア M5 Max でコード生成 **142 tok/s** / Prefill **1,181 tok/s** を記録しています。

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
