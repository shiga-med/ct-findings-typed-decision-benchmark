"""GLiClass steps on synthetic data, without GPU, model download or the gliclass package."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ctfindings import gliclass
from ctfindings.data import DataError, cohort, read_jsonl
from ctfindings.thresholds import micro_f1

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_gliclass", ROOT / "gliclass/run_gliclass.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class FakeModel:
    """Deterministic probabilities instead of a GPU model; records checkpoints used."""
    loaded = []

    def __init__(self, kind, spec, label_texts, checkpoint=None):
        assert len(label_texts) == 18 and label_texts[0].endswith("explicitly negated)")
        FakeModel.loaded.append(checkpoint)

    def predict(self, rows):
        return np.asarray([[(hash(r["case_id"]) % 97 + j) % 100 / 100 for j in range(18)]
                           for r in rows])


def test_selection_rule():
    runs = {(lr, s): {"micro_f1": f} for lr, s, f in
            [(1e-5, 1, 0.5), (1e-5, 2, 0.75), (2e-5, 1, 0.625), (2e-5, 2, 0.625)]}
    assert run.choose(runs, [1e-5, 2e-5], [1, 2]) == 1e-5  # tie on the mean: lower rate
    y = np.array([[1, 0], [1, 1]])
    assert run.micro_f1(y, np.array([[1, 1], [0, 1]])) == micro_f1(y, np.array([[1, 1], [0, 1]]))


def test_input_text_matches_encoders(project):
    from ctfindings.data import report_text
    from ctfindings.encoder import HEADINGS
    _, work = project
    case = cohort(work, "test150")[0]
    assert run.report_text(case) == report_text(case, "en", HEADINGS)


def test_run_resumes_chooses_and_saves(project, monkeypatch, capsys):
    config, work = project
    monkeypatch.setattr(run, "Model", FakeModel)
    monkeypatch.setattr(run, "train_run", lambda *a: pytest.fail("finished runs must be reused"))
    dev = cohort(work, "dev450")
    for lr in (1e-5, 2e-5, 3e-5):
        for seed in (42, 123, 456):
            folder = work / "gliclass/modern/runs" / f"lr{lr:g}.seed{seed}"
            folder.mkdir(parents=True)
            (folder / "selection.json").write_text(json.dumps(
                {"epoch": 2, "micro_f1": 0.9 if lr == 2e-5 else 0.8,
                 "probabilities": [[0.25] * 18 for _ in dev]}))
    run.main(["--model", "modern", "--work", str(work), "--config", str(config)])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["learning_rate"] == 2e-5
    assert [str(c).split("/runs/")[-1] if c else None for c in FakeModel.loaded] == [
        None, "lr2e-05.seed42/checkpoint", "lr2e-05.seed123/checkpoint",
        "lr2e-05.seed456/checkpoint"]
    for name in ("zero.dev450", "zero.test150", "seed42.dev450", "seed456.test150"):
        assert len(read_jsonl(work / "gliclass/modern" / f"{name}.jsonl")) in (4, 6)
    run.main(["--model", "modern", "--work", str(work), "--config", str(config), "--dry-run"])
    assert json.loads(capsys.readouterr().out)["runs"] == 9


def write_predictions(work, rng):
    for name in ("dev450", "test150"):
        cases = cohort(work, name)
        for r in ("zero", "seed42", "seed123", "seed456"):
            p = rng.random((len(cases), 18))
            if r != "zero":  # fine-tuned runs follow the labels
                p = 0.7 * np.asarray([c["labels"] for c in cases]) + 0.3 * p
            path = work / "gliclass/qwen" / f"{r}.{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps({"case_id": c["case_id"],
                                                "probabilities": q.tolist()}) + "\n"
                                    for c, q in zip(cases, p, strict=True)))


def test_table(project):
    config, work = project
    write_predictions(work, np.random.default_rng(0))
    out = gliclass.table(work, config)
    assert out["models"] == ["qwen"]
    rows = {(r["fine_tuning"], r["threshold"]): r for r in
            csv.DictReader(open(work / "results/gliclass.csv"))}
    assert len(rows) == 4 and rows["yes", "fixed_0.5"]["runs"] == "3"
    tuned = rows["yes", "development"]
    assert float(tuned["micro_f1_min"]) <= float(tuned["micro_f1"]) <= float(tuned["micro_f1_max"])
    diff = next(r for r in csv.DictReader(open(work / "results/gliclass_differences.csv"))
                if r["threshold"] == "development")
    assert float(diff["difference"]) == pytest.approx(
        float(tuned["micro_f1"]) - float(rows["no", "development"]["micro_f1"]))
    assert float(diff["ci95_low"]) <= float(diff["difference"]) <= float(diff["ci95_high"])


def test_missing_case_is_rejected(project):
    config, work = project
    write_predictions(work, np.random.default_rng(1))
    path = work / "gliclass/qwen/zero.test150.jsonl"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[1:]))
    with pytest.raises(DataError):
        gliclass.table(work, config)
