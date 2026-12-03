# ct-findings-typed-decision-benchmark（日本語版）

胸部CTレポートの18所見分類で、追加学習したエンコーダー、生成型LLM、型付き判断を比べた研究の
コードです（内部評価：CT-RATEの英日対応150レポート、外部評価：RR-Findingsの日本語243レポート）。

[English README](README.md)

コードと設定だけを含みます（レポート本文・ラベル・予測・モデルの重みは含みません）。データは
各配布元から取得してください。各データのライセンスに従います（MITライセンスはコードだけが対象）。

| データ | 配布元（版） | ライセンス |
|---|---|---|
| CT-RATE | [ibrahimhamamci/CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) `deeca4d8` | CC BY-NC-SA 4.0（先に利用条件への同意が必要） |
| CT-RATE-JPN | [YYama0/CT-RATE-JPN](https://huggingface.co/datasets/YYama0/CT-RATE-JPN) `41d80fdb` | CC BY-NC-SA 4.0 |
| RR-Findings | [YYama0/RR-Findings](https://huggingface.co/datasets/YYama0/RR-Findings) `0911b306` | CC BY 4.0 |

## やりたいこと別のコマンド

コマンドはすべてリポジトリ直下で実行します。出力は`work/`です。[uv](https://docs.astral.sh/uv/)を使います。

**インストールしたい**
```bash
uv sync --locked                 # 予測から表を作るだけ（Python 3.12）
uv sync --locked --group api     # API条件も使う（Jev、Decisions API、Gemini、OpenAI）
uv sync --locked --group train   # エンコーダーとQwen型付き判断も使う（Linux、NVIDIA GPU）
cp .env.example .env             # キー：OPENAI_API_KEY、TYPESAFE_API_KEY、GEMINI_API_KEY、HF_TOKEN
```

**データを取得して分割したい**
```bash
uv run ctfindings prepare        # 取得、SHA-256と件数の照合、分割
```

**エンコーダーを学習したい**（GPU。論文は`--seed 42 123 456`）
```bash
uv run ctfindings train --condition E1 --language ja
uv run ctfindings train --condition E1 --language ja --fraction 10   # 学習データ1/2・1/10・1/100
```

**APIやローカルモデルの条件を実行したい**（まず`--dry-run`で確認。何も送信しません）
```bash
uv run ctfindings predict --condition J1 --language ja --text ja_Checked --set test150 --run 1 --dry-run
uv run ctfindings predict --condition J1 --language ja --text ja_Checked --set test150 --run 1
```
本文：`en`、`ja_MT`、`ja_Revised`、`ja_Checked`、`external`。集合：`dev450`、`test150`、`external`。
条件は[configs/conditions.yaml](configs/conditions.yaml)。論文は一部の条件を繰り返しました（`--run 2`、`--run 3`）。
止まった実行は、完了済みの症例を飛ばして再開します。

**QwenやMedGemmaをローカルで動かしたい**：[README.md](README.md)の`vllm serve`のコマンドで起動し、
`--endpoint http://127.0.0.1:8000`を付けます（vLLM 0.31.0、GPU 2基）。MedGemmaでは
`--language-model-only`と`--reasoning-parser qwen3`を外します（Qwen専用）。

**開発450件で閾値を決めたい**（`--set dev450`の予測の後。JevとDecisions APIは
[configs/frozen_thresholds.yaml](configs/frozen_thresholds.yaml)の値を使います）
```bash
uv run ctfindings thresholds --condition T1 --language en
```

**論文の表を作りたい**
```bash
uv run ctfindings evaluate
uv run ctfindings tables
```

**GLiClass（補足表S15）を実行したい**（bfloat16対応のNVIDIA GPU 1基。専用の環境を使います）
```bash
uv run --locked --project gliclass/modern python gliclass/run_gliclass.py --model modern   # --dry-runで確認
uv run --locked --project gliclass/qwen   python gliclass/run_gliclass.py --model qwen
uv run ctfindings gliclass-table
```

**試験を実行したい**
```bash
uv run pytest
uv run ruff check
```

## 出力と原稿の対応

[README.md](README.md#outputs-and-the-manuscript)の表のとおりです。GLiClassは`work/results/gliclass.csv`
（補足表S15）と`gliclass_differences.csv`（追加学習あり−なしの差、seed 20261128）です。

## 注意

- 著者の保存済み予測でオフライン照合しています（表、閾値、GLiClassのモデル選択）。有料APIの再送・
  GPU学習の再実行はしていません。APIやサンプリングを伴うローカル実行は論文と一致するとは限らず、
  サービスの版が終了する場合もあります。
- 失敗した要求は1回だけ再試行し、回答拒否・無効な出力は陰性として数えます。Gemini Decisionsは
  応答に版があるときだけ記録します。
- GLiClassは論文の実行と同じ版（Python 3.11、Transformers 4.48.2・4.44.1＋LLM2Vec）を
  `gliclass/modern`・`gliclass/qwen`に固定しています。

引用は[CITATION.cff](CITATION.cff)、ライセンスは[MIT](LICENSE)です。
