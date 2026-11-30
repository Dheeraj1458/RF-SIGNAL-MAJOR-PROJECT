"""Exportable evaluation report (JSON / Markdown) built only from stored results."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import __version__
from app.models import CalibrationRun, Dataset, DataSplit, EvaluationRun, ModelRecord, PredictionRecord


def _j(v: str | None):
    return json.loads(v) if v else None


def build_report(db: Session, rec: ModelRecord) -> dict:
    ds = db.get(Dataset, rec.dataset_id) if rec.dataset_id else None
    sp = db.get(DataSplit, rec.split_id) if rec.split_id else None
    ev = db.scalar(
        select(EvaluationRun).where(EvaluationRun.model_id == rec.id, EvaluationRun.subset == "test")
        .order_by(EvaluationRun.id.desc())
    )
    cal = db.scalar(select(CalibrationRun).where(CalibrationRun.model_id == rec.id).order_by(CalibrationRun.id.desc()))
    levels = dict(
        db.execute(
            select(PredictionRecord.reliability_level, func.count())
            .where(PredictionRecord.model_id == rec.id)
            .group_by(PredictionRecord.reliability_level)
        ).all()
    )
    cal_metrics = _j(cal.metrics) if cal else None
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "app_version": __version__,
        "model": {
            "id": rec.id, "name": rec.name, "architecture": rec.architecture, "status": rec.status,
            "config": _j(rec.config), "summary": _j(rec.summary), "best_epoch": rec.best_epoch,
            "training_seconds": rec.training_seconds,
            "trained_at": rec.trained_at.isoformat() if rec.trained_at else None,
            "input_length": rec.input_length, "num_classes": rec.num_classes,
        },
        "dataset": {"id": ds.id, "name": ds.name, "frames": ds.num_samples, "classes": ds.num_classes,
                    "snr_range_db": [ds.snr_min_db, ds.snr_max_db]} if ds else None,
        "split": {"id": sp.id, "strategy": sp.strategy, "seed": sp.seed,
                  "counts": {"train": sp.train_count, "val": sp.val_count, "test": sp.test_count},
                  "leakage_check_passed": _j(sp.leakage_report).get("passed")} if sp else None,
        "test_evaluation": _j(ev.metrics) if ev else None,
        "training_history": _j(rec.history),
        "calibration": None if cal is None else {
            "id": cal.id,
            "temperature": cal.temperature,
            "thresholds": _j(cal.thresholds),
            "val": {k: {m: cal_metrics["val"][k][m] for m in ("ece", "mce", "brier", "nll", "accuracy", "mean_confidence")}
                    for k in ("before", "after")},
            "test": {k: {m: cal_metrics["test"][k][m] for m in ("ece", "mce", "brier", "nll", "accuracy", "mean_confidence")}
                     for k in ("before", "after")},
            "by_level": cal_metrics["analysis"]["by_level"],
            "by_snr": cal_metrics["analysis"]["by_snr"],
            "mc_dropout": cal_metrics.get("mc_dropout"),
        },
        "prediction_history": {"total": sum(levels.values()), "by_reliability_level": levels},
    }


def _pct(v) -> str:
    return "—" if v is None else f"{100 * v:.2f}%"


def report_markdown(r: dict) -> str:
    m, ev, cal = r["model"], r["test_evaluation"], r["calibration"]
    out = [
        f"# Evaluation report: model #{m['id']} {m['name']}",
        "",
        f"Generated {r['generated_at']} by RF Signal Intelligence v{r['app_version']}. "
        "All figures are read from stored training, evaluation and calibration results.",
        "",
        "## Model",
        "",
        f"- Architecture: `{m['architecture']}`; input {m['input_length']} x 2 (I/Q); {m['num_classes']} classes",
        f"- Status: **{m['status']}**; best epoch {m['best_epoch']}; training time {m['training_seconds']} s",
        f"- Hyper-parameters: `{json.dumps(m['config'])}`",
    ]
    if r["dataset"]:
        d = r["dataset"]
        out.append(f"- Dataset: {d['name']} ({d['frames']} frames, {d['classes']} classes, SNR {d['snr_range_db']} dB)")
    if r["split"]:
        s = r["split"]
        out.append(f"- Split #{s['id']} ({s['strategy']}, seed {s['seed']}): {s['counts']}; "
                   f"leakage check passed: {s['leakage_check_passed']}")
    if ev:
        out += [
            "", "## Test-split performance", "",
            "| Metric | Value |", "|---|---|",
            f"| Accuracy | {_pct(ev['accuracy'])} |",
            f"| Top-3 accuracy | {_pct(ev['top3_accuracy'])} |",
            f"| Macro precision | {_pct(ev['macro']['precision'])} |",
            f"| Macro recall | {_pct(ev['macro']['recall'])} |",
            f"| Macro F1 | {_pct(ev['macro']['f1'])} |",
            f"| Test frames | {ev['num_samples']} |",
            "", "### Per class", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|",
        ]
        out += [f"| {c['class']} | {c['precision']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['support']} |"
                for c in ev["per_class"]]
        out += ["", "### Accuracy by SNR", "", "| SNR (dB) | Frames | Accuracy |", "|---|---|---|"]
        out += [f"| {s['snr_db']} | {s['n']} | {_pct(s['accuracy'])} |" for s in ev["snr_accuracy"]]
        out += ["", "### Confusion matrix (rows = true, columns = predicted)", "",
                "| | " + " | ".join(ev["classes"]) + " |", "|---" * (len(ev["classes"]) + 1) + "|"]
        out += [f"| **{c}** | " + " | ".join(str(v) for v in row) + " |" for c, row in zip(ev["classes"], ev["confusion_matrix"])]
    else:
        out += ["", "## Test-split performance", "", "_No stored evaluation (model not trained)._"]
    if cal:
        out += [
            "", "## Calibration & reliability", "",
            f"Temperature T = {cal['temperature']:.4f} (fitted on validation).", "",
            "| Metric | Val before | Val after | Test before | Test after |", "|---|---|---|---|---|",
        ]
        for k, f in (("ece", _pct), ("mce", _pct), ("brier", lambda v: f"{v:.4f}"), ("nll", lambda v: f"{v:.4f}")):
            out.append(f"| {k.upper()} | {f(cal['val']['before'][k])} | {f(cal['val']['after'][k])} | "
                       f"{f(cal['test']['before'][k])} | {f(cal['test']['after'][k])} |")
        th = cal["thresholds"]
        out += ["", f"Thresholds ({th['selected_on']}): High conf >= {th['confidence_high']:.3f}, "
                    f"Moderate conf >= {th['confidence_moderate']:.3f}, High margin >= {th['margin_high']}, "
                    f"Low if entropy >= {th['entropy_low']}.", "",
                "| Level | Share of test predictions | Test accuracy |", "|---|---|---|"]
        out += [f"| {lv} | {_pct(v['fraction'])} | {_pct(v['accuracy'])} |" for lv, v in cal["by_level"].items()]
    else:
        out += ["", "## Calibration & reliability", "", "_Model not calibrated._"]
    ph = r["prediction_history"]
    out += ["", "## Prediction history", "", f"{ph['total']} predictions recorded: {ph['by_reliability_level']}", ""]
    return "\n".join(out)
