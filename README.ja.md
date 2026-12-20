<p align="center">
  <a href="README.md">English</a> | <strong>日本語</strong>
</p>

# Splax — Apple Silicon 向け Muse Glimmer 1.5 最適化エンジン（Splash フォーク）

[![Version](https://img.shields.io/badge/version-v2.3.0-brightgreen.svg)](https://github.com/rioq0w0p/splax/releases/tag/v2.3.0)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.9.0-informational.svg)](https://github.com/incoai/splash/tree/1.9.0)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#ソースからのビルド)

> **フォーク表記**
>
> 本リポジトリは [**incoai/splash**](https://github.com/incoai/splash)（`v1.9.0`, commit `f3e5792c`, Apache License 2.0）をベースに、**Apple Silicon Mac で Muse Glimmer 1.5（30B）を最速・実用的に動かすこと**に焦点を当てた非公式の改変フォークです。上流ライセンスおよびサードパーティ帰属表記は [LICENSE](LICENSE)・[NOTICE](NOTICE)・[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) に保持しています。
>
> 旧 35B 向けフォーク（上流 `v1.8.1` ベース）はリリース [`v1.0.0`](https://github.com/rioq0w0p/splax/releases/tag/v1.0.0) として公開しています。

### Muse Glimmer 1.5 × Apple Silicon 向けの追加機能

[**incoai/splash** v1.9.0](https://github.com/incoai/splash/tree/1.9.0)（Muse Glimmer 1.5 テキスト・画像・動画・LoRA・thinking budget 対応、Neural Engine FFN split、Metal 4 カーネル、永続プレフィックスキャッシュ）に、**Splax `v2.3.0`** では以下を追加しています。

1. **オプトイン Training-Free Quest QK ブロック疎 Attention（`--sparse-global-pages N`）** *（v2.3.0 新機能）*
   - Muse Glimmer 1.5 の Global NoPE 13 層（`Window == 0`, 層 `3, 7, ..., 51`）を対象に、GPU 常駐 4-way セット連想 INT8 `[k_min, k_max]` ページ要約キャッシュ、ヘッド別 L2 正規化ポイントベクトル評価、前後 1 ページ境界伝播、2 パス基数 Top-K 選択（Sink + Top-K 中間 + 末尾/チャンク）を NVFP4 / INT8 / BF16 全形式に実装。
   - デフォルト `0`（完全 Dense）。`--sparse-global-pages 512` 指定時、**124K Prefill が +36.8% 高速化**（`140.4 秒` → `102.6 秒`、`1,211 tok/s`）しつつ **124K Needle-in-a-Haystack 100% 完全一致** を維持。**240K Prefill も線形スケーリング**（`200.6 秒`、`1,197 tok/s`、Decode `69.3 tok/s`）。
2. **長文 Prefill / Decode 向け ロスレス Online PV-Skip** *（v2.2.0）*
   - Training-Free・追加メモリゼロの Metal 4 最適化を Prefill（`chunk_attention`）と Decode/Tree 検証（`paged_attention`）の双方に実装（NVFP4 / INT8 / BF16 全形式対応）。32 トークンページの非正規化重み合計が実行中の分母の `1e-4` 未満（INT8 は `1e-5` 未満、BF16 精度 `7.8e-3` より 70 倍以上小さい領域）なら、V ページ読み込み・NVFP4 V デクオンタイズ・PV 行列積を丸ごとスキップ。
   - M5 Max で **114K 文脈でも Decode 133.3 tok/s**（DFlash-2 `6.5 tok/cycle`）を維持（Meta 公式 `muse-inference` の 128K 公称 `45.8 tok/s` の **2.91×**）。
3. **Muse Glimmer 1.5 ネイティブ 4-bit NVFP4 KV キャッシュ（`--kv-format nvfp4`）**
   - 全 52 層（Global NoPE 13 層＋Sliding-Window `w2047` 39 層）で Metal 4 E2M1＋E4M3（block-16）KV キャッシュに完全対応。QKV 書き込み・パスコミット・Prefill（`chunk_attention`）・Decode/Tree 検証（`paged_attention`）すべてを 8 KiB threadgroup SRAM ステージングで処理。
   - KV ページ容量を **INT8 比 -45.5%**（32 tok ページあたり `480 KiB` vs `880 KiB`）、**BF16 比 -71.9%** まで圧縮。Global 13 層の **1M トークン文脈が約 3.66 GiB** に収まります。
4. **Vision / Dense Metal カーネル最適化**
   - `vision_qkv_prepare` の `bfloat4` ベクトル化＋threadgroup キャッシュ RoPE
   - `dense_linear` の cooperative tensor store＋GELU-tanh の高速 `exp2`
   - `dense_attention` の base-2 lazy rescale＋16 KiB in-place タイル
5. **HTTP `/v1/judgments` のマルチモーダル画像対応（`images` フィールド）**
   - エンジン側の `image_spans` / `pixel_provider` 対応を HTTP `/v1/judgments` に公開（`server/scoring.py` / `server/frontend.py`）。低遅延な Vision スコアリングに利用可能。
6. **文脈認識型の日本語出力ガード（`SPLASH_JA_GUARD=1`）**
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

#### 2. KV キャッシュ形式 A/B 比較：`--kv-format int8` vs `--kv-format nvfp4`（M5 Max、`--max-context 128K`）

| 指標 / ワークロード | `--kv-format int8` | `--kv-format nvfp4` | 差分 |
| :--- | ---: | ---: | ---: |
| KV ページサイズ（32 tok / 52 層） | 880 KiB | **480 KiB** | **-45.5%** |
| 1M 文脈時の Global KV（13 層） | ~6.9 GiB | **~3.66 GiB** | **-47.0%** |
| 短文 英語コード（173 in → 256 out、2回平均） | 175.6 tok/s（`6.2–7.1` tok/cycle） | **171.6 tok/s**（`6.4–6.7` tok/cycle） | -2.3% |
| 36K 長文 Prefill（36,069 in） | 27.2 秒（`1,328` tok/s） | 30.3 秒（`1,191` tok/s） | -10.3% |
| 36K 長文 Decode（128 out） | 62.5 tok/s（`2.6` tok/cycle） | **60.1 tok/s**（`2.6` tok/cycle） | -3.8% |
| 69K Needle-in-a-Haystack（`69,349` in） | — | **100% 完全正答**（TTFT `65.7 秒`、Decode **97.7 tok/s**、`4.3` tok/cycle） | 検証済み |
| 114K 長文（`114,177` in、`v2.2.0` PV-Skip） | — | TTFT `125.5 秒`、Decode **133.3 tok/s**（`6.5` tok/cycle） | Meta 128K（`45.8`）の **2.91×** |

#### 3. オプトイン Quest QK ブロック疎 Attention A/B 比較（`v2.3.0`、M5 Max、`--kv-format nvfp4`、`reasoning_effort="none"`）

| 条件 / モード | 入力トークン | TTFT | Prefill 速度 | Decode 速度 | Needle 完全正答 |
| :--- | ---: | ---: | ---: | ---: | :---: |
| 124K Dense（`--sparse-global-pages 0`） | 124,243 | 140.4 秒 | 885 tok/s | 62.2 tok/s | **100% 一致** |
| **124K Quest（`--sparse-global-pages 512`）** | 124,243 | **102.6 秒** | **1,211 tok/s (+36.8%)** | **65.2 tok/s** | **100% 一致** |
| **240K Quest（`--sparse-global-pages 512`）** | 240,244 | **200.6 秒** | **1,197 tok/s（線形）** | **69.3 tok/s** | オプトイン高速モード |

#### 4. 実運用での速度・ツール呼出レスポンス（`INT4-Q4_K`）

| ワークロード | 実測結果 | 備考 |
| :--- | :--- | :--- |
| 対話（`reasoning_effort="none"`） | **112+ tok/s** / **TTFT ~71 ms** | 自然な日本語、簡体字・英語混入なし |
| 68 ツール定義読み込み（キャッシュヒット、`none`） | **TTFT 292〜616 ms** | ツール呼出 4/4 正確、雑談での誤呼出 0/2 |
| 厳格 JSON コードレビュー・監査（`low`） | **合計 ~1.2 秒** | 構造化 JSON 出力を一発パース |

### 今後のロードマップ（Muse 1.5 長文・Apple Silicon 最適化）

- [x] **ネイティブ 4-bit NVFP4 KV キャッシュ（`--kv-format nvfp4`）** *（`v2.1.0` で実装済み）*
- [x] **長文 Prefill / Decode 向け ロスレス Online PV-Skip**（NVFP4 / INT8 / BF16 全形式対応） *（`v2.2.0` で実装済み）*
- [x] **オプトイン Quest QK ブロック疎 Prefill / Decode（`--sparse-global-pages N`）**（128K〜256K+ 向け） *（`v2.3.0` で実装済み）*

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
  --max-memory 22G --max-context 128K --max-concurrent-requests 2 \
  --kv-format nvfp4 --activations auto --idle-release 30m --persistent-cache
```

### ライセンス・帰属表記

**Apache License 2.0** の下で公開しています（[LICENSE](LICENSE) / [NOTICE](NOTICE) / [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)）。コアエンジンのクレジットはすべて [incoai/splash](https://github.com/incoai/splash) およびコントリビューターに帰属します。
