"""Reliability thresholds selected on validation data.

For a target accuracy a*, the confidence threshold t is the LOWEST calibrated
confidence such that validation predictions with confidence >= t are correct at
least a* of the time (largest coverage meeting the target). If no subset of at
least `min_count` predictions reaches a*, the level is reported as unattainable
(threshold > 1, so no prediction is ever assigned to it).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass
class ThresholdConfig:
    """User-configurable inputs. Confidence thresholds themselves are derived from data."""

    target_high_accuracy: float = 0.90
    target_moderate_accuracy: float = 0.60
    margin_high: float = 0.20  # High also requires p1 - p2 >= this
    entropy_low: float = 0.80  # normalised entropy >= this forces Low
    mutual_info_low: float = 0.10  # MC-dropout mutual information (nats) >= this forces Low
    min_count: int = 50

    def to_dict(self) -> dict:
        return asdict(self)


def select_confidence_threshold(conf: ArrayLike, correct: ArrayLike, target: float, min_count: int = 50) -> dict:
    c = np.asarray(conf, dtype=np.float64)
    ok = np.asarray(correct, dtype=np.float64)
    order = np.argsort(-c, kind="stable")
    cum_acc = np.cumsum(ok[order]) / np.arange(1, c.size + 1)
    eligible = np.flatnonzero((cum_acc >= target) & (np.arange(1, c.size + 1) >= min(min_count, c.size)))
    if eligible.size == 0:
        return {"threshold": 1.01, "target_accuracy": target, "attainable": False,
                "val_accuracy": None, "val_coverage": 0.0}
    k = int(eligible[-1])
    t = float(c[order[k]])
    sel = c >= t
    return {
        "threshold": t,
        "target_accuracy": target,
        "attainable": True,
        "val_accuracy": float(ok[sel].mean()),
        "val_coverage": float(sel.mean()),
    }


def select_thresholds(cal_conf: ArrayLike, correct: ArrayLike, cfg: ThresholdConfig) -> dict:
    high = select_confidence_threshold(cal_conf, correct, cfg.target_high_accuracy, cfg.min_count)
    moderate = select_confidence_threshold(cal_conf, correct, cfg.target_moderate_accuracy, cfg.min_count)
    if moderate["threshold"] > high["threshold"]:
        moderate = {**moderate, "threshold": high["threshold"]}
    return {
        "confidence_high": high["threshold"],
        "confidence_moderate": moderate["threshold"],
        "high": high,
        "moderate": moderate,
        "margin_high": cfg.margin_high,
        "entropy_low": cfg.entropy_low,
        "mutual_info_low": cfg.mutual_info_low,
        "selected_on": "validation split (calibrated confidence)",
    }
