# ct-findings-typed-decision-benchmark

Code for the study comparing fine-tuned encoders, generative LLMs and typed decisions for
classifying 18 findings in chest CT reports (internal test: 150 paired English/Japanese
CT-RATE reports; external test: 243 Japanese RR-Findings reports).

[日本語版 README](README.ja.md)

Code and settings only: no report text, labels, predictions or model weights. Download the
data yourself; each dataset keeps its own license (the MIT license covers only this code).

| Dataset | Source (revision) | License |
|---|---|---|
| CT-RATE | [ibrahimhamamci/CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) `deeca4d8` | CC BY-NC-SA 4.0 (accept the terms first) |
| CT-RATE-JPN | [YYama0/CT-RATE-JPN](https://huggingface.co/datasets/YYama0/CT-RATE-JPN) `41d80fdb` | CC BY-NC-SA 4.0 |
| RR-Findings | [YYama0/RR-Findings](https://huggingface.co/datasets/YYama0/RR-Findings) `0911b306` | CC BY 4.0 |

## What do you want to do?

Run every command from the repository root. Outputs go to `work/`. Requires
[uv](https://docs.astral.sh/uv/).

**Install**
```bash
uv sync --locked                 # tables from predictions (Python 3.12)
uv sync --locked --group api     # + API conditions (Jev, Decisions API, Gemini, OpenAI)
uv sync --locked --group train   # + encoders and Qwen typed decision (Linux, NVIDIA GPU)
cp .env.example .env             # keys: OPENAI_API_KEY, TYPESAFE_API_KEY, GEMINI_API_KEY, HF_TOKEN
```

**Get the data and the splits**
```bash
uv run ctfindings prepare        # download, check SHA-256 and counts, split
```

**Train an encoder** (GPU; the paper used `--seed 42 123 456`)
```bash
uv run ctfindings train --condition E1 --language ja
uv run ctfindings train --condition E1 --language ja --fraction 10   # 1/2, 1/10 or 1/100 of the data
```

**Run an API or local-model condition** (check with `--dry-run` first; nothing is sent)
```bash
uv run ctfindings predict --condition J1 --language ja --text ja_Checked --set test150 --run 1 --dry-run
uv run ctfindings predict --condition J1 --language ja --text ja_Checked --set test150 --run 1
```
Texts: `en`, `ja_MT`, `ja_Revised`, `ja_Checked`, `external`. Sets: `dev450`, `test150`,
`external`. Conditions: [configs/conditions.yaml](configs/conditions.yaml). The paper repeated
several conditions (`--run 2`, `--run 3`). A stopped run resumes and skips finished cases.

**Serve Qwen or MedGemma locally** (vLLM 0.31.0, two GPUs), then add `--endpoint http://127.0.0.1:8000`
```bash
MODEL=Qwen/Qwen3.8-27B; REV=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
# MedGemma: MODEL=google/medgemma-27b-text-it; REV=5b667cf2ddcf064085bc90952edb35a0edbfb79c
#   and remove --language-model-only and --reasoning-parser qwen3 (Qwen only)
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve $MODEL --revision $REV --tokenizer-revision $REV \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 --tensor-parallel-size 2 \
  --max-model-len 16384 --gpu-memory-utilization 0.9 --max-num-seqs 1 \
  --language-model-only --enforce-eager --generation-config vllm --reasoning-parser qwen3 \
  --logprobs-mode raw_logprobs --max-logprobs 20
```

**Set thresholds from the 450 development cases** (after predicting `--set dev450`; Jev and
the Decisions API use [configs/frozen_thresholds.yaml](configs/frozen_thresholds.yaml))
```bash
uv run ctfindings thresholds --condition T1 --language en
```

**Make the paper tables**
```bash
uv run ctfindings evaluate
uv run ctfindings tables
```

**Run GLiClass (supplementary Table S15)** (one NVIDIA GPU with bfloat16; own environments)
```bash
uv run --locked --project gliclass/modern python gliclass/run_gliclass.py --model modern   # --dry-run to check
uv run --locked --project gliclass/qwen   python gliclass/run_gliclass.py --model qwen
uv run ctfindings gliclass-table
```

**Run the tests**
```bash
uv run pytest
uv run ruff check
```

## Outputs and the manuscript

| Output in `work/` | Manuscript |
|---|---|
| `results/table02_03_internal.csv`, `results/table04_external.csv` | Tables 2–3, S2–S4 |
| `results/table12_comparisons.csv` | Table 4 (15 comparisons; seed 20261110) |
| `results/table06_internal_to_external.csv`, `table07_findings_*.csv` | Fig. 1, Table S5 |
| `results/table08_fixed05_difference.csv`, `table09_calibration.csv` | Tables S6, S7 |
| `results/table10_efficiency.csv`, `table11_*.csv` | Tables S8, S9 |
| `results/table14_threshold_refit*.csv`, `table13_training_fraction.csv` | Tables S10, S11, Fig. 2 |
| `results/gliclass.csv`, `results/gliclass_differences.csv` | Table S15 (seed 20261128) |

File names keep the numbering of the first release.

## Notes

- Checked offline against the authors' stored predictions (tables, thresholds, GLiClass
  model selection), not by new paid API calls or GPU training. API services and sampled
  local runs may differ from the paper, and service versions may be retired.
- A failed request is retried once; refusals and invalid outputs count as negative.
  Gemini Decisions records a response version only when the response gives one.
- GLiClass uses Python 3.11 with the library versions of the paper runs, pinned in
  `gliclass/modern` and `gliclass/qwen` (Transformers 4.48.2 and 4.44.1 with LLM2Vec).

## Citation

See [CITATION.cff](CITATION.cff). License: [MIT](LICENSE).
