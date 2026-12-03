"""Supplementary Table S15: GLiClass without and with fine-tuning (English internal test).

Reads the probabilities written by gliclass/run_gliclass.py, sets per-finding thresholds on
dev450 for every run (thresholds.optimize), and scores test150 at those thresholds and at 0.5.
Writes to <work>/results/ (with the other tables):
  gliclass_runs.csv         every run (zero = without fine-tuning; seed<n> = fine-tuned)
  gliclass.csv              Table S15: fine-tuned mean and range over seeds, zero-shot run
  gliclass_differences.csv  fine-tuned minus not fine-tuned micro-F1, case-level paired
                            bootstrap (mean over seeds in each resample)
"""

from pathlib import Path

import numpy as np

from . import metrics as M
from .data import DataError, cohort, load_yaml, read_jsonl
from .tables import write_csv
from .thresholds import optimize

COLUMNS = ("micro_f1", "macro_f1", "precision", "recall", "exact_match", "auroc_macro", "map",
           "brier", "log_loss", "ece")
THRESHOLDS = ("development", "fixed_0.5")


def probabilities(path, cases):
    if not path.exists():
        raise DataError(f"Missing GLiClass predictions: {path}")
    rows = {r["case_id"]: r["probabilities"] for r in read_jsonl(path)}
    if set(rows) != {c["case_id"] for c in cases}:
        raise DataError(f"Cases differ from the evaluation set: {path}")
    p = np.asarray([rows[c["case_id"]] for c in cases], dtype=float)
    if p.shape != (len(cases), 18) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise DataError(f"Expected 18 probabilities in [0, 1] per case: {path}")
    return p


def table(work, config):
    cfg = load_yaml(Path(config) / "gliclass.yaml")
    dev, test = cohort(work, "dev450"), cohort(work, "test150")
    y_dev, y_test = (np.asarray([c["labels"] for c in s]) for s in (dev, test))
    runs = ["zero", *(f"seed{s}" for s in cfg["seeds"])]
    rows, summary, differences, decided = [], [], [], {}
    for model in cfg["models"]:
        folder = Path(work) / "gliclass" / model
        if not folder.exists():
            continue
        for run in runs:
            thresholds, _ = optimize(y_dev, probabilities(folder / f"{run}.dev450.jsonl", dev))
            p = probabilities(folder / f"{run}.test150.jsonl", test)
            prob, _ = M.probability_metrics(y_test, p)
            for name, t in zip(THRESHOLDS, (thresholds, [0.5] * 18), strict=True):
                decided[model, run, name] = (p >= np.asarray(t)).astype(int)
                overall, _ = M.score(y_test, decided[model, run, name])
                rows.append({"model": model, "run": run, "threshold": name,
                             **{k: {**overall, **prob}[k] for k in COLUMNS}})
        for name in THRESHOLDS:
            tuned = [r for r in rows if r["model"] == model and r["threshold"] == name
                     and r["run"] != "zero"]
            zero = next(r for r in rows if r["model"] == model and r["threshold"] == name
                        and r["run"] == "zero")
            f1 = [r["micro_f1"] for r in tuned]
            summary.append({"model": model, "fine_tuning": "yes", "threshold": name,
                            "runs": len(tuned), **{k: float(np.mean([r[k] for r in tuned]))
                                                   for k in COLUMNS},
                            "micro_f1_min": min(f1), "micro_f1_max": max(f1)})
            summary.append({"model": model, "fine_tuning": "no", "threshold": name, "runs": 1,
                            **{k: zero[k] for k in COLUMNS},
                            "micro_f1_min": zero["micro_f1"], "micro_f1_max": zero["micro_f1"]})
            counts = [M.case_counts(y_test, decided[model, r, name]) for r in runs]
            b = M.paired_bootstrap(counts[1:], counts[:1], cfg["bootstrap"]["repetitions"],
                                   cfg["bootstrap"]["seed"], 0.95, 1)
            differences.append({"model": model, "threshold": name, "difference": b["difference"],
                                "ci95_low": b["ci95_low"], "ci95_high": b["ci95_high"]})
    if not rows:
        raise DataError("No GLiClass predictions; run gliclass/run_gliclass.py first")
    out = Path(work) / "results"
    write_csv(out / "gliclass_runs.csv", rows)
    write_csv(out / "gliclass.csv", summary)
    write_csv(out / "gliclass_differences.csv", differences)
    return {"table": str(out / "gliclass.csv"), "models": sorted({r["model"] for r in rows})}
