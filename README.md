# Splax (Splash 35B-Optimized Fork)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Upstream](https://img.shields.io/badge/upstream-incoai%2Fsplash%20v1.8.1-informational.svg)](https://github.com/incoai/splash/tree/1.8.1)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#build--quick-start)

> **Fork Notice / フォークに関する明記**
>
> **日本語:** 本リポジトリは、[**incoai/splash**](https://github.com/incoai/splash)（Apache License 2.0、ベース: `v1.8.1` / commit `2589261f`）をベースに、Apple Silicon（M5 Max 等）上の 35B 級 MoE モデル（Qwen3.6-35B-A3B / Qwen4-35B-A3B 等）向けに 4 つの独自最適化とスケジューラ調整を追加した非公式の改造フォークです。原著のライセンス・著作権表示・サードパーティ表記は [LICENSE](LICENSE)・[NOTICE](NOTICE)・[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) に保持しています。
>
> **English:** This repository is an unofficial modified fork based on [**incoai/splash**](https://github.com/incoai/splash) (`v1.8.1`, commit `2589261f`, Apache License 2.0), adding four custom optimizations and foreground scheduler tuning tailored for 35B-class MoE models (such as Qwen3.6-35B-A3B / Qwen4-35B-A3B) on Apple Silicon. Upstream licenses and third-party attributions are preserved in [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

---

- [日本語ドキュメント](#日本語)
- [English Documentation](#english)

---

<a id="日本語"></a>
## 日本語

### 概要

本フォークは、`incoai/splash` v1.8.1 の DFlash2 投機デコード・Metal 4 カーネル・自動メモリ管理を活かしつつ、以下の 4 つの独自最適化（すべて環境変数で安全にオン／オフ可能、デフォルト挙動は upstream 互換）およびフォアグラウンド優先スケジューラ調整を追加しています。

### M5 Max 実測ベンチマーク（35B-A3B クラス）

Apple M5 Max 上での 35B-A3B クラスモデル（DFlash2 投機デコード + 本フォーク最適化有効時）の実測デコード速度は以下の通りです。

| 項目 | 実測スループット | 備考 |
| --- | ---: | --- |
| 通常ワークロード（対話・コーディング・日本語出力） | **205〜368 tok/s** | プロンプト種別・投機採択率・コンテキスト長により変動 |
| ピーク時（高採択率・クロスリクエスト一致時） | **最大 467 tok/s** | 構造化コード編集・反復パターンを含むターン等 |

> 実測値はハードウェア構成（GPU コア数・ユニファイドメモリ帯域・電力モード）、量子化形式、コンテキスト長、リクエスト内容に依存します。

### 4 つの独自最適化

#### 1. `SPLASH_DRAFT_VOCAB_FILE` — ドラフト語彙ヘッド圧縮（Compact Draft Head）

- **課題:** DFlash2 ドラフトモデルでは、25万語彙クラスの LM Head 射影と Top-K 選択がドラフト 1 ステップあたりのメモリ帯域・計算時間の大半を占めます。
- **仕組み:**
  - 頻出トークン ID リスト（昇順ソート済み・重複なしの little-endian `uint32_t` 配列、要素数は `QUANT_TILE_ROWS` [= 64] の倍数）を読み込み、ドラフト LM Head の重みを行単位でパックしたコンパクト射影（`compactHead_`）と GPU 上の `token_map` バッファをロード時に構築します。
  - Metal カーネル `draft_select_top16_sharded` に `token_map` 逆引きを組み込み、縮小語彙インデックスを元の語彙 ID に直接復元します。
  - 各ステップで直近 32 トークン（アンカー含む）内の OOV（語彙外）数が 2 以下なら圧縮ヘッドを使用し、それを超えた場合は自動的にフル／サブセットヘッドへフォールバックします（**完全ロスレス**）。
- **設定:**
  - `SPLASH_DRAFT_VOCAB_FILE=/path/to/draft_vocab.u32`: 使用するコンパクト語彙ファイルを明示指定。
  - 未指定時は `<model-root>/draft/draft_vocab.u32` が存在すれば自動適用。
  - `SPLASH_DRAFT_VOCAB_FILE=0`（または `off` / `none` / 空文字）で無効化。

#### 2. `SPLASH_CROSS_LOOKUP` — リクエスト横断ローリング N-gram ルックアップ

- **課題:** 標準の Prompt Lookup は単一リクエスト内の履歴のみを参照するため、マルチターン会話や複数ファイルにまたがるコーディング作業での反復パターンを活かしきれません。
- **仕組み:**
  - 固定メモリ（約 **2.5 MiB**: 128K トークンのリングバッファ 512 KiB + 64K×4-way 連想ハッシュテーブル 2.0 MiB）のリクエスト横断 N-gram キャッシュ（`CrossRequestLookup`）をランタイムに組み込みます。
  - 完了リクエストの末尾最大 32,768 トークンをセンチネル区切りで取り込み、4-gram キー・最小一致長 6 トークンで `<100 ns` の高速照合を行います。
  - リクエスト内ルックアップが空、またはクロスリクエスト一致長が 4 トークン以上長い場合に投機チェーンとして採用し、採択率推定（`crossLookupAcceptance`）も独立して学習します。ターゲットモデルで検証されるため出力分布は完全に保たれます（**完全ロスレス**）。
- **設定:**
  - `SPLASH_CROSS_LOOKUP=1`: 有効化（デフォルト無効）。
  - `SPLASH_CROSS_LOOKUP_STATS=1`: リクエスト完了時にヒット・検証・採択統計をログ出力。

#### 3. `SPLASH_FAST_RESTORE` — 変換済み重みイメージの高速復元 & Residency 一括コミット

- **課題:** アイドル解放（`--idle-release`）からの復帰や再起動時、GGUF/Safetensors から Metal カーネル専用レイアウトへの再変換と、バッファ単位の `MTLResidencySet` コミットが起動／復帰レイテンシを引き上げます。
- **仕組み:**
  - `MetalBackend` / `ResidencySet` に `beginResidencyBatch()` / `endResidencyBatch()` を追加し、重み一括解放・復元時の residency コミットをバッチ集約します。
  - 初回変換後の重みイメージを内容ハッシュ（FNV-1a 64-bit）キーの `.wimg` ファイルとしてアトミック保存（`.tmp.<pid>` → `rename`）し、次回ロード・復元時は `F_NOCACHE` + 並列 `pread` でダイレクト読み込みします。キャッシュ欠損・読込失敗時は自動で通常パスへフォールバックします。
- **設定:**
  - `SPLASH_FAST_RESTORE=1`（または `true` / `on`）: 有効化（デフォルト無効）。
  - `SPLASH_WEIGHT_CACHE_DIR=/path/to/cache`: キャッシュ保存先（未指定時は `$HOME/Library/Caches/Splash/weight-cache`）。

#### 4. `SPLASH_JA_GUARD` — コンテキスト認識型・日本語出力ガード

- **課題:** 35B クラスの多言語 MoE モデルでは、日本語応答中に簡体字・中国語固有表現・他言語文字や不自然な英単語（ルー語的な混入）が紛れ込むことがあります。
- **仕組み:**
  - Splash の `TokenMask` インターフェース（`ConstraintMode.TOKEN_MASK`）を用い、GPU のターゲット検証とオーバーラップして実行するため、C++/Metal 側のオーバーヘッドを追加せずに動作します。
  - サーバ起動時に約 31 KB の `uint32` 語彙ビットマスクを事前計算（<0.2 秒）し、CP932 外の漢字・中国語専用語彙・非日本語スクリプト（ハングル、キリル、アラビア等）および不正な UTF-8 途中バイト列をブロックします。
  - `<think>`・`<tool_call>`・コードブロック（```` ``` ````）・インラインコード（`` ` ``）・URL・LaTeX・括弧内、およびプロンプト内に登場した英単語や技術用語ホワイトリストでは自動的に英語フィルタを緩和します。また、ユーザーが外国語／英語での出力を明示要求した場合も自動検出してガードを解除・緩和します。JSON Schema 等の既存制約（`inner_constraint`）とも安全に合成されます。
- **設定:**
  - `SPLASH_JA_GUARD=1`（または `true` / `yes` / `on`）: 有効化（デフォルト無効）。

#### 補足: フォアグラウンド・デコードギャップ調整

並行プリフィル実行中に対話リクエスト（Foreground）のトークン間レイテンシが伸びるのを抑えるため、スケジューラ用の環境変数を追加しています。

- `SPLASH_DECODE_GAP_MS`（`10.0`〜`5000.0`）: デコードギャップ目標（ms）を上書き。
- `SPLASH_FOREGROUND_DECODE_GAP_MS`（`10.0`〜`5000.0`）: Foreground デコーダが存在する間の上限デコードギャップ（ms）を指定（適用時はプリフィル最小単位の下限も 256 行に引き下げ）。

---

<a id="build--quick-start"></a>
### ビルド・起動手順

#### 動作要件

- Apple Silicon Mac（M3 以降推奨、M5 Max 等）
- macOS 26.4 以降
- Xcode 26 以降（Metal 4 ツールチェーン含む。未導入の場合は `xcodebuild -downloadComponent MetalToolchain` を実行）
- Python 3.12〜3.14

#### 1. ビルドと Python 環境セットアップ

```bash
git clone https://github.com/rioq0w0p/splax.git
cd splax

# Metal カーネル (.metallib) とネイティブエンジン (build/splash) をビルド
make -j$(sysctl -n hw.ncpu)

# Python 仮想環境 (.venv) と依存パッケージを構築
make install-environment
```

#### 2. サーバ起動例（全最適化を有効化）

```bash
SPLASH_CROSS_LOOKUP=1 \
SPLASH_FAST_RESTORE=1 \
SPLASH_JA_GUARD=1 \
SPLASH_DRAFT_VOCAB_FILE=/path/to/draft_vocab.u32 \
SPLASH_FOREGROUND_DECODE_GAP_MS=120 \
./splash serve \
  --model unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M \
  --port 8000
```

> `draft_vocab.u32` を用意していない場合は `SPLASH_DRAFT_VOCAB_FILE` を省略すれば通常のドラフトヘッドで動作します。ローカルモデルを使う場合は `--model-dir` / `--draft-model` を指定してください（詳細は [docs/models.md](docs/models.md) を参照）。

#### 3. コンパクト語彙ファイル（`draft_vocab.u32`）の形式

`SPLASH_DRAFT_VOCAB_FILE` に渡すファイルは以下のバイナリ形式です。

- リトルエンディアン `uint32` 配列（ヘッダなし）
- 厳密に昇順ソート済み・重複なし（`tokens[i-1] < tokens[i] < vocab_size`）
- 要素数は `64`（`QUANT_TILE_ROWS`）の倍数、かつ `0 < count < vocab_size`

Python での生成例（任意の頻出トークン集合 `selected_ids` から作成）:

```python
import numpy as np

ids = sorted(set(selected_ids))
# 64 の倍数に切り詰め（または追加トークンで調整）
ids = ids[: (len(ids) // 64) * 64]
np.asarray(ids, dtype="<u4").tofile("draft_vocab.u32")
```

#### 4. API 利用例

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "投機デコードの仕組みを3行で説明してください。"}]
  }'
```

---

### 環境変数一覧

| 環境変数 | デフォルト | 説明 |
| --- | --- | --- |
| `SPLASH_DRAFT_VOCAB_FILE` | `<model-root>/draft/draft_vocab.u32`（存在時） | コンパクトドラフト語彙 `.u32` のパス。`0`/`off`/`none` で無効化 |
| `SPLASH_CROSS_LOOKUP` | `0`（無効） | `1` でリクエスト横断ローリング N-gram ルックアップを有効化 |
| `SPLASH_CROSS_LOOKUP_STATS` | `0`（無効） | `1` でクロスルックアップのヒット／採択統計をログ出力 |
| `SPLASH_FAST_RESTORE` | `0`（無効） | `1`/`true`/`on` で変換済み重みイメージのキャッシュ保存・並列 `F_NOCACHE` 復元を有効化 |
| `SPLASH_WEIGHT_CACHE_DIR` | `$HOME/Library/Caches/Splash/weight-cache` | `SPLASH_FAST_RESTORE` の `.wimg` キャッシュ保存ディレクトリ |
| `SPLASH_JA_GUARD` | `0`（無効） | `1`/`true`/`yes`/`on` でコンテキスト認識型・日本語出力ガードを有効化 |
| `SPLASH_DECODE_GAP_MS` | エンジン既定値（500 ms） | プリフィル分割時のデコードギャップ目標（`10.0`〜`5000.0` ms） |
| `SPLASH_FOREGROUND_DECODE_GAP_MS` | `0`（無効） | Foreground デコーダ稼働中のデコードギャップ上限（`10.0`〜`5000.0` ms） |

---

<a id="english"></a>
## English

### Overview

This fork builds on [**incoai/splash** v1.8.1](https://github.com/incoai/splash/tree/1.8.1) (DFlash 2 speculative decoding, specialized Metal 4 kernels, automatic memory planning) and adds four opt-in optimizations plus foreground decode-gap scheduler tuning, keeping upstream behavior intact by default.

### Apple M5 Max Benchmark Measurements (35B-A3B Class)

Measured decode throughput on Apple M5 Max with 35B-A3B class models using DFlash 2 speculative decoding and this fork's optimizations enabled:

| Workload | Measured Throughput | Notes |
| --- | ---: | --- |
| Typical workloads (chat, coding, Japanese prose) | **205–368 tok/s** | Varies by prompt, acceptance rate, and context length |
| Peak (high acceptance / cross-request lookup hits) | **up to 467 tok/s** | Repetitive code edits and multi-turn patterns |

> Actual throughput depends on GPU core count, unified memory bandwidth, power mode, weight quantization, context length, and workload characteristics.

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
