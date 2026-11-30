"""Condition-wise reliability analysis on labelled predictions (test split)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from app.reliability.assessment import LEVELS, levels_for
from app.reliability.uncertainty import max_probability, normalized_entropy, top2_margin


def _hist(values: np.ndarray, edges: np.ndarray) -> list[int]:
    return np.histogram(values, bins=edges)[0].astype(int).tolist()


def _mean(v: np.ndarray) -> float | None:
    return float(v.mean()) if v.size else None


def _level_breakdown(levels: np.ndarray, correct: np.ndarray) -> dict:
    n = levels.size
    return {
        lv: {
            "count": int((levels == lv).sum()),
            "fraction": float((levels == lv).mean()) if n else 0.0,
            "accuracy": _mean(correct[levels == lv]),
        }
        for lv in LEVELS
    }


def condition_analysis(
    raw_probs: ArrayLike,
    cal_probs: ArrayLike,
    y: ArrayLike,
    snrs: ArrayLike,
    classes: list[str],
    thresholds: dict,
    hist_bins: int = 20,
) -> dict:
    raw = np.asarray(raw_probs, dtype=np.float64)
    cal = np.asarray(cal_probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    snrs = np.asarray(snrs, dtype=np.int64)
    pred = cal.argmax(axis=1)
    correct = (pred == y).astype(np.float64)
    conf_raw, conf_cal = max_probability(raw), max_probability(cal)
    ent = normalized_entropy(cal)
    margin = top2_margin(cal)
    levels = levels_for(cal, thresholds)

    def group(mask: np.ndarray) -> dict:
        return {
            "n": int(mask.sum()),
            "accuracy": _mean(correct[mask]),
            "mean_raw_confidence": _mean(conf_raw[mask]),
            "mean_calibrated_confidence": _mean(conf_cal[mask]),
            "mean_entropy": _mean(ent[mask]),
            "uncertain_fraction": _mean((levels[mask] == "low").astype(float)),
            "levels": _level_breakdown(levels[mask], correct[mask]),
        }

    edges = np.linspace(0, 1, hist_bins + 1)
    ok, bad = correct == 1, correct == 0
    return {
        "n": int(y.size),
        "overall": group(np.ones_like(correct, dtype=bool)),
        "by_level": _level_breakdown(levels, correct),
        "by_snr": [{"snr_db": int(s), **group(snrs == s)} for s in sorted(np.unique(snrs).tolist())],
        "by_class": [{"class": c, **group(y == i)} for i, c in enumerate(classes)],
        "correct_vs_incorrect": {
            name: {
                "n": int(m.sum()),
                "mean_raw_confidence": _mean(conf_raw[m]),
                "mean_calibrated_confidence": _mean(conf_cal[m]),
                "mean_entropy": _mean(ent[m]),
                "mean_margin": _mean(margin[m]),
            }
            for name, m in (("correct", ok), ("incorrect", bad))
        },
        "histograms": {
            "edges": edges.tolist(),
            "raw_confidence": {"correct": _hist(conf_raw[ok], edges), "incorrect": _hist(conf_raw[bad], edges)},
            "calibrated_confidence": {"correct": _hist(conf_cal[ok], edges), "incorrect": _hist(conf_cal[bad], edges)},
            "entropy": {"correct": _hist(ent[ok], edges), "incorrect": _hist(ent[bad], edges)},
        },
    }


def mc_analysis(mc_stats: dict, y: ArrayLike, deterministic_probs: ArrayLike, hist_bins: int = 20) -> dict:
    """Summary of Monte-Carlo-dropout uncertainty on a labelled subsample."""
    y = np.asarray(y, dtype=np.int64)
    mean = mc_stats["mean_probs"]
    mi = mc_stats["mutual_information"]
    correct = mean.argmax(axis=1) == y
    det_correct = np.asarray(deterministic_probs).argmax(axis=1) == y
    top = max(float(mi.max()) if mi.size else 0.0, 1e-6)
    edges = np.linspace(0, top, hist_bins + 1)
    return {
        "n": int(y.size),
        "mc_accuracy": float(correct.mean()),
        "deterministic_accuracy": float(det_correct.mean()),
        "mean_mutual_information": {"correct": _mean(mi[correct]), "incorrect": _mean(mi[~correct])},
        "mean_predicted_std": {"correct": _mean(mc_stats["predicted_std"][correct]),
                               "incorrect": _mean(mc_stats["predicted_std"][~correct])},
        "mutual_information_histogram": {
            "edges": edges.tolist(),
            "correct": _hist(mi[correct], edges),
            "incorrect": _hist(mi[~correct], edges),
        },
    }
