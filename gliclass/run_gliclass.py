"""GLiClass for supplementary Table S15 (one CUDA GPU with bfloat16). Run from the repository root
after `ctfindings prepare`, in the environment of the model:

  uv run --project gliclass/modern python gliclass/run_gliclass.py --model modern
  uv run --project gliclass/qwen   python gliclass/run_gliclass.py --model qwen

Add --dry-run to check the inputs without loading a model. Steps (completed steps are skipped
when the command is run again):
  1. without fine-tuning: probabilities for dev450 and test150
  2. fine-tuning for every learning rate x seed; after each epoch dev450 is scored at 0.5 and
     the earliest best epoch is kept (runs/lr<rate>.seed<seed>/)
  3. the learning rate with the highest mean over seeds; test150 with its checkpoints
Output: <work>/gliclass/<model>/{zero,seed<seed>}.{dev450,test150}.jsonl. Then run
`uv run ctfindings gliclass-table` for thresholds, metrics and the table.
"""

import argparse
import gc
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
HEADINGS = ("Findings", "Impressions")  # same input text as the English encoders


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def report_text(case):
    t = case["texts"]["en"]
    return f"{HEADINGS[0]}:\n{t['findings']}\n\n{HEADINGS[1]}:\n{t['impressions']}"


def release():
    """Free GPU memory after a model is discarded (nine runs follow each other)."""
    gc.collect()
    torch = sys.modules.get("torch")  # only loaded when a model was used
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def micro_f1(y, predicted):
    tp = int(((y == 1) & (predicted == 1)).sum())
    wrong = int((y != predicted).sum())
    return 2 * tp / (2 * tp + wrong) if tp or wrong else 0.0


def choose(runs, learning_rates, seeds):
    """Learning rate with the highest mean dev450 micro-F1 over seeds (ties: lower rate)."""
    return max(learning_rates, key=lambda lr: (np.mean([runs[lr, s]["micro_f1"] for s in seeds]),
                                               -lr))


def load(work, config):
    cfg = yaml.safe_load((config / "gliclass.yaml").read_text(encoding="utf-8"))
    labels = [en for en, _ in
              yaml.safe_load((config / "labels.yaml").read_text(encoding="utf-8"))["labels"]]
    cases = read_jsonl(Path(work) / "data/cases.jsonl")
    sets = {"train": [c for c in cases if c["split"] == "train"],
            "dev450": [c for c in cases if "dev450" in c["sets"]],
            "test150": [c for c in cases if "test150" in c["sets"]]}
    return cfg, [label + cfg["label_suffix"] for label in labels], sets


class Model:
    """A pinned GLiClass uni-encoder on one GPU; inputs are never truncated."""

    def __init__(self, kind, spec, label_texts, checkpoint=None):
        import torch
        from gliclass.pipeline import UniEncoderZeroShotClassificationPipeline
        from transformers import AutoTokenizer

        from gliclass import GLiClassModel
        self.torch = torch
        origin = checkpoint or spec["model"]
        options = {} if checkpoint else {"revision": spec["revision"]}
        self.tokenizer = AutoTokenizer.from_pretrained(origin, **options)
        self.model, info = GLiClassModel.from_pretrained(origin, output_loading_info=True,
                                                         **options)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"Checkpoint did not load exactly: {info}")
        encoder = self.model.model.encoder_model
        if kind == "qwen" and type(encoder).__name__ != "Qwen2BiModel":
            raise ValueError("The Qwen model must load as the bidirectional Qwen2BiModel")
        for config in (getattr(encoder, "config", None), self.model.config.encoder_config):
            if getattr(config, "model_type", None) == "modernbert":
                config.reference_compile = False  # eager ModernBERT, as in the paper runs
        self.model.to("cuda").eval()
        self.pipeline = UniEncoderZeroShotClassificationPipeline(
            self.model, self.tokenizer, device="cuda", progress_bar=False,
            classification_type="multi-label", max_length=spec["context"])
        self.label_texts = label_texts
        self.context = min(spec["context"], self.tokenizer.model_max_length,
                           self.model.config.encoder_config.max_position_embeddings)

    def encode(self, rows):
        out = []
        for row in rows:
            text = self.pipeline.prepare_input(report_text(row), self.label_texts)
            tokens = self.tokenizer(text, truncation=False, return_token_type_ids=False)
            if len(tokens["input_ids"]) > self.context:
                raise ValueError(f"Input longer than the context: {row['case_id']}")
            if tokens["input_ids"].count(self.model.config.class_token_index) != 18:
                raise ValueError("All 18 label tokens must be in the input")
            out.append(tokens)
        return out

    def logits(self, tokens):
        batch = {k: v.to("cuda") for k, v in
                 self.tokenizer.pad(tokens, padding=True, return_tensors="pt").items()}
        with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
            logits = self.model(**batch).logits
        if logits.shape[1] != 18 or not self.torch.isfinite(logits).all():
            raise ValueError("Expected finite logits for 18 findings")
        return logits.float()

    def predict(self, rows, encoded=None):
        self.model.eval()
        encoded = encoded or self.encode(rows)
        with self.torch.inference_mode():
            return np.asarray([self.logits([e]).sigmoid()[0].cpu().tolist() for e in encoded])

    def save(self, folder):
        self.model.save_pretrained(folder, safe_serialization=True)
        self.tokenizer.save_pretrained(folder)


def save_predictions(path, rows, probabilities):
    write_jsonl(path, [{"case_id": r["case_id"], "probabilities": [float(v) for v in p]}
                       for r, p in zip(rows, probabilities, strict=True)])


def train_run(kind, spec, cfg, label_texts, training, dev, lr, seed, folder):
    """Fine-tune all parameters with BCE per finding; keep the earliest best epoch (dev450, 0.5)."""
    import torch
    m = Model(kind, spec, label_texts)
    # Seeds are set after loading, as in the paper runs (loading may draw random numbers).
    for set_seed in (random.seed, np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all):
        set_seed(seed)
    m.model.requires_grad_(True)
    m.model.config.problem_type = "multi_label_classification"
    m.model.config.contrastive_loss_coef = 0.0
    optimizer = torch.optim.AdamW(m.model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    encoded, dev_encoded = m.encode(training), m.encode(dev)
    y = torch.tensor([r["labels"] for r in training], dtype=torch.float32, device="cuda")
    y_dev = np.asarray([r["labels"] for r in dev])
    best, curve = {"micro_f1": -1.0}, []
    for epoch in range(1, cfg["max_epochs"] + 1):
        order = list(range(len(training)))
        random.Random(seed + epoch).shuffle(order)
        for start in range(0, len(order), cfg["effective_batch"]):
            step = order[start:start + cfg["effective_batch"]]
            m.model.train()
            optimizer.zero_grad(set_to_none=True)
            for i in step:  # micro-batch of one report; gradients accumulated over the step
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    m.logits([encoded[i]]), y[i:i + 1])
                (loss / len(step)).backward()
            torch.nn.utils.clip_grad_norm_(m.model.parameters(), cfg["max_grad_norm"],
                                           error_if_nonfinite=True)
            optimizer.step()
        p = m.predict(dev, dev_encoded)
        score = micro_f1(y_dev, (p >= 0.5).astype(int))
        curve.append({"epoch": epoch, "dev450_micro_f1": score})
        print(json.dumps({"learning_rate": lr, "seed": seed, **curve[-1]}), flush=True)
        if score > best["micro_f1"]:
            shutil.rmtree(folder / "checkpoint", ignore_errors=True)
            m.save(folder / "checkpoint")
            best = {"epoch": epoch, "micro_f1": score, "probabilities": p.tolist()}
    (folder / "selection.json").write_text(json.dumps(
        {"learning_rate": lr, "seed": seed, "curve": curve, **best}) + "\n", encoding="utf-8")
    del m, optimizer, encoded, y
    release()
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=["modern", "qwen"])
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs")
    parser.add_argument("--dry-run", action="store_true", help="check inputs; load no model")
    args = parser.parse_args(argv)
    cfg, label_texts, sets = load(args.work, args.config)
    spec, out = cfg["models"][args.model], args.work / "gliclass" / args.model
    if args.dry_run:
        print(json.dumps({"model": spec["model"], "revision": spec["revision"],
                          **{k: len(v) for k, v in sets.items()},
                          "runs": len(cfg["learning_rates"]) * len(cfg["seeds"]),
                          "label_example": label_texts[0]}, indent=1))
        return
    if not all((out / f"zero.{name}.jsonl").exists() for name in ("dev450", "test150")):
        m = Model(args.model, spec, label_texts)
        for name in ("dev450", "test150"):
            save_predictions(out / f"zero.{name}.jsonl", sets[name], m.predict(sets[name]))
        del m
        release()
    runs = {}
    for lr in cfg["learning_rates"]:
        for seed in cfg["seeds"]:
            folder = out / "runs" / f"lr{lr:g}.seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            done = folder / "selection.json"
            runs[lr, seed] = (json.loads(done.read_text(encoding="utf-8")) if done.exists() else
                              train_run(args.model, spec, cfg, label_texts, sets["train"],
                                        sets["dev450"], lr, seed, folder))
    chosen = choose(runs, cfg["learning_rates"], cfg["seeds"])
    for seed in cfg["seeds"]:
        save_predictions(out / f"seed{seed}.dev450.jsonl", sets["dev450"],
                         runs[chosen, seed]["probabilities"])
        if not (out / f"seed{seed}.test150.jsonl").exists():
            m = Model(args.model, spec, label_texts,
                      checkpoint=str(out / "runs" / f"lr{chosen:g}.seed{seed}" / "checkpoint"))
            save_predictions(out / f"seed{seed}.test150.jsonl", sets["test150"],
                             m.predict(sets["test150"]))
            del m
            release()
    print(json.dumps({"model": args.model, "learning_rate": chosen,
                      "epochs": {s: runs[chosen, s]["epoch"] for s in cfg["seeds"]}}))


if __name__ == "__main__":
    main()
