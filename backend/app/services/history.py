"""Prediction history persistence."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable

from sqlalchemy.orm import Session

from app.models import ModelRecord, PredictionRecord

CSV_FIELDS = [
    "id", "created_at", "model_id", "model_name", "source", "dataset_id", "sample_index", "split_subset",
    "filename", "n_samples", "n_windows", "snr_db", "true_class", "predicted_class", "correct",
    "confidence", "calibrated_confidence", "entropy_normalized", "margin", "mutual_information",
    "mc_passes", "reliability_level", "calibration_id", "top3",
]


def record_prediction(
    db: Session,
    model: ModelRecord,
    source: str,
    prediction: dict,
    reliability: dict,
    input_info: dict | None = None,
    **meta: object,
) -> PredictionRecord:
    mc = reliability.get("mc_dropout") or {}
    row = PredictionRecord(
        model_id=model.id,
        model_name=model.name,
        source=source,
        predicted_class=prediction["predicted_class"],
        confidence=float(reliability["raw_confidence"]),
        calibrated_confidence=reliability.get("calibrated_confidence"),
        entropy_normalized=float(reliability["entropy_normalized"]),
        margin=float(reliability["margin"]),
        mutual_information=mc.get("mutual_information"),
        mc_passes=mc.get("passes"),
        reliability_level=reliability["level"],
        calibration_id=reliability.get("calibration_id"),
        top3=json.dumps([{"class": t["class"], "probability": round(float(t["probability"]), 6)}
                         for t in prediction["top_k"][:3]]),
        probabilities=json.dumps([{"class": p["class"], "probability": float(p["probability"])}
                                  for p in prediction.get("probabilities", [])]) or None,
        reliability_detail=json.dumps(reliability),
        input_info=json.dumps(input_info) if input_info else None,
        **{k: v for k, v in meta.items() if hasattr(PredictionRecord, k)},
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def to_csv(rows: Iterable[PredictionRecord]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for r in rows:
        values = {f: getattr(r, f) for f in CSV_FIELDS}
        values["created_at"] = r.created_at.isoformat() if r.created_at else ""
        # Neutralise spreadsheet formula injection in free-text fields.
        for f in ("filename", "model_name"):
            v = values.get(f)
            if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
                values[f] = "'" + v
        w.writerow(values)
    return buf.getvalue()


# --------------------------------------------------------------------------- single-run export
def _loads(v: str | None):
    return json.loads(v) if v else None


def run_to_dict(row: PredictionRecord, model: ModelRecord | None = None) -> dict:
    """Everything stored for ONE run, exactly as recorded at prediction time."""
    rel = _loads(row.reliability_detail) or {}
    summary = _loads(model.summary) if model is not None and model.summary else None
    return {
        "run_id": row.id,
        "run_label": f"RUN-{row.id:06d}",
        "timestamp": row.created_at.isoformat() if row.created_at else None,
        "model": {
            "id": row.model_id,
            "name": row.model_name,
            "status": model.status if model is not None else ("deleted" if row.model_id is None else None),
            "stored_test_evaluation": None if not summary else {
                k: summary.get(k) for k in ("test_accuracy", "test_top3_accuracy", "test_macro_precision",
                                            "test_macro_recall", "test_macro_f1", "test_samples")
            },
        },
        "input": {
            "source": row.source,
            "dataset_id": row.dataset_id,
            "sample_index": row.sample_index,
            "split_subset": row.split_subset,
            "filename": row.filename,
            "n_samples": row.n_samples,
            "n_windows": row.n_windows,
            "snr_db": row.snr_db,
            **({k: v for k, v in (_loads(row.input_info) or {}).items()
                if k not in {"source", "dataset_id", "sample_index", "split_subset", "filename", "n_samples", "n_windows"}}),
        },
        "ground_truth": {"true_class": row.true_class, "correct": row.correct} if row.true_class else None,
        "prediction": {
            "predicted_class": row.predicted_class,
            "raw_confidence": row.confidence,
            "calibrated_confidence": row.calibrated_confidence,
            "top3": _loads(row.top3),
            "probabilities": _loads(row.probabilities),  # None for runs recorded before full storage existed
            "calibrated_probabilities": rel.get("calibrated_probabilities"),
        },
        "reliability": {
            "level": row.reliability_level,
            "warning": rel.get("warning"),
            "calibrated": rel.get("calibrated"),
            "calibration_id": row.calibration_id,
            "temperature": rel.get("temperature"),
            "thresholds": rel.get("thresholds"),
        },
        "uncertainty": {
            "entropy_normalized": row.entropy_normalized,
            "top2_margin": row.margin,
            "mc_dropout": rel.get("mc_dropout"),
        },
    }


def _flatten(prefix: str, value, out: list[tuple[str, object]]) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, list) and value and all(isinstance(x, dict) and "class" in x for x in value):
        for x in value:
            _flatten(f"{prefix}.{x['class']}", {k: v for k, v in x.items() if k != "class"} if len(x) > 2
                     else x.get("probability"), out)
    elif isinstance(value, list):
        out.append((prefix, ";".join(str(v) for v in value)))
    else:
        out.append((prefix, value))


def run_to_csv(row: PredictionRecord, model: ModelRecord | None = None) -> str:
    """One run as a two-column `field,value` CSV (probabilities one row per class)."""
    d = run_to_dict(row, model)
    if d["prediction"]["calibrated_probabilities"] is not None and d["prediction"]["probabilities"]:
        classes = [p["class"] for p in d["prediction"]["probabilities"]]
        d["prediction"]["calibrated_probabilities"] = [
            {"class": c, "probability": p} for c, p in zip(classes, d["prediction"]["calibrated_probabilities"])
        ]
    pairs: list[tuple[str, object]] = []
    _flatten("", d, pairs)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["field", "value"])
    for k, v in pairs:
        if isinstance(v, str) and v[:1] in ("=", "+", "-", "@"):
            v = "'" + v
        w.writerow([k, "" if v is None else v])
    return buf.getvalue()
