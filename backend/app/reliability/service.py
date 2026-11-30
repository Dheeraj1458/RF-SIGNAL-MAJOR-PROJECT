"""Calibration run and helpers shared by the API.

    val split  -> raw probabilities -> fit temperature T (min NLL)
               -> calibrated confidence -> select reliability thresholds
    test split -> raw probabilities (saved at training) -> apply T
               -> before/after calibration metrics + condition-wise analysis
               -> optional Monte-Carlo-dropout analysis on a test subsample

The test split is only used to REPORT; nothing is fitted or tuned on it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.data.store import load_processed, load_split
from app.ml import artifacts
from app.ml.predictor import Predictor, get_predictor
from app.models import CalibrationRun, ModelRecord
from app.reliability.analysis import condition_analysis, mc_analysis
from app.reliability.calibration import T_BOUNDS, apply_temperature, calibration_report, fit_temperature
from app.reliability.thresholds import ThresholdConfig, select_thresholds
from app.reliability.uncertainty import max_probability, mc_statistics


@dataclass
class CalibrationConfig:
    n_bins: int = 15
    thresholds: ThresholdConfig = None  # type: ignore[assignment]
    mc_passes: int = 0  # 0 = skip Monte-Carlo dropout analysis
    mc_samples: int = 2000
    seed: int = 0

    def __post_init__(self) -> None:
        if self.thresholds is None:
            self.thresholds = ThresholdConfig()


def _split_probs(predictor: Predictor, model_id: int, name: str, X, indices: np.ndarray) -> np.ndarray:
    """Raw probabilities for a split, cached next to the model (keyed by the exact indices)."""
    cache = artifacts.model_dir(model_id) / f"{name}_predictions.npz"
    if cache.is_file():
        with np.load(cache) as z:
            if "indices" in z.files and np.array_equal(z["indices"], indices):
                return z["probs"].astype(np.float64)
    probs = np.concatenate(
        [predictor.predict_proba(np.asarray(X[indices[i : i + 4096]])) for i in range(0, indices.size, 4096)]
    )
    np.savez_compressed(cache, probs=probs, indices=indices)
    return probs


def run_calibration(db: Session, rec: ModelRecord, cfg: CalibrationConfig) -> CalibrationRun:
    predictor = get_predictor(rec.id)
    data = load_processed(rec.dataset_id)
    idx = load_split(rec.dataset_id, rec.split_id)
    classes = predictor.classes

    val_raw = _split_probs(predictor, rec.id, "val", data.X, idx["val"])
    y_val = data.labels[idx["val"]].astype(np.int64)
    test_raw = _split_probs(predictor, rec.id, "test", data.X, idx["test"])
    y_test = data.labels[idx["test"]].astype(np.int64)
    snr_test = data.snrs[idx["test"]].astype(np.int64)

    temperature = fit_temperature(val_raw, y_val)
    val_cal = apply_temperature(val_raw, temperature)
    test_cal = apply_temperature(test_raw, temperature)
    thresholds = select_thresholds(max_probability(val_cal), val_cal.argmax(1) == y_val, cfg.thresholds)

    metrics: dict = {
        "temperature": temperature,
        # At a search bound the optimum lies outside [0.05, 20]: e.g. T -> inf means the
        # model's outputs carry (almost) no class information on validation data.
        "temperature_at_bound": bool(min(abs(temperature - b) / b for b in T_BOUNDS) < 1e-3),
        "val": {"before": calibration_report(val_raw, y_val, cfg.n_bins), "after": calibration_report(val_cal, y_val, cfg.n_bins)},
        "test": {"before": calibration_report(test_raw, y_test, cfg.n_bins), "after": calibration_report(test_cal, y_test, cfg.n_bins)},
        "analysis": condition_analysis(test_raw, test_cal, y_test, snr_test, classes, thresholds),
        "mc_dropout": None,
    }

    if cfg.mc_passes >= 2:
        rng = np.random.default_rng(cfg.seed)
        take = np.sort(rng.choice(idx["test"].size, size=min(cfg.mc_samples, idx["test"].size), replace=False))
        frames = np.asarray(data.X[idx["test"][take]])
        stats = mc_statistics(predictor.mc_proba(frames, cfg.mc_passes))
        metrics["mc_dropout"] = {"passes": cfg.mc_passes, **mc_analysis(stats, y_test[take], test_raw[take])}

    run = CalibrationRun(
        model_id=rec.id,
        temperature=temperature,
        config=json.dumps({"n_bins": cfg.n_bins, "mc_passes": cfg.mc_passes, "mc_samples": cfg.mc_samples,
                           "seed": cfg.seed, **cfg.thresholds.to_dict()}),
        thresholds=json.dumps(thresholds),
        metrics=json.dumps(metrics),
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def latest_calibration(db: Session, model_id: int) -> dict | None:
    run = db.scalar(
        select(CalibrationRun).where(CalibrationRun.model_id == model_id).order_by(CalibrationRun.id.desc())
    )
    if run is None:
        return None
    return {"id": run.id, "temperature": run.temperature, "thresholds": json.loads(run.thresholds)}


def mc_for_frames(predictor: Predictor, frames: np.ndarray, passes: int) -> dict:
    """MC-dropout summary for one prediction (frames averaged when segmented)."""
    s = predictor.mc_proba(frames, passes)  # (T, K, C)
    stats = mc_statistics(s.mean(axis=1, keepdims=True))  # average windows within each pass
    return {
        "passes": passes,
        "mean_probs": stats["mean_probs"][0],
        "mutual_information": float(stats["mutual_information"][0]),
        "predictive_entropy": float(stats["predictive_entropy"][0]),
        "predicted_std": float(stats["predicted_std"][0]),
    }
