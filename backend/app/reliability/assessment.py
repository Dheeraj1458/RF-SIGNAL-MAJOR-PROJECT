"""Reliability level of individual predictions.

Rule (thresholds from `select_thresholds`, i.e. chosen on validation data):

    Low       calibrated confidence < confidence_moderate
              OR normalised entropy >= entropy_low
              OR (MC dropout used) mutual information >= mutual_info_low
    High      calibrated confidence >= confidence_high AND top-2 margin >= margin_high
              (and not Low)
    Moderate  everything else

Without a calibration run there are no validated thresholds, so the level is
"unavailable": raw softmax confidence is NOT treated as probability of correctness.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from app.reliability.calibration import apply_temperature
from app.reliability.uncertainty import max_probability, normalized_entropy, top2_margin

LEVELS = ("high", "moderate", "low")

WARNINGS = {
    "low": "The model is uncertain about this signal. Treat this prediction as unreliable.",
    "moderate": "Moderate reliability: the prediction may be wrong; consider the top-3 alternatives.",
    "high": None,
    "unavailable": "No calibration has been run for this model, so reliability cannot be assessed. "
    "Raw confidence is not a probability of being correct.",
}


def levels_for(
    cal_probs: ArrayLike, thresholds: dict, mutual_info: ArrayLike | None = None
) -> NDArray[np.str_]:
    p = np.asarray(cal_probs, dtype=np.float64)
    p = p[None] if p.ndim == 1 else p
    conf = max_probability(p)
    margin = top2_margin(p)
    ent = normalized_entropy(p)
    low = (conf < thresholds["confidence_moderate"]) | (ent >= thresholds["entropy_low"])
    if mutual_info is not None:
        low |= np.asarray(mutual_info) >= thresholds["mutual_info_low"]
    high = (~low) & (conf >= thresholds["confidence_high"]) & (margin >= thresholds["margin_high"])
    return np.where(low, "low", np.where(high, "high", "moderate"))


def assess(
    raw_probs: ArrayLike,
    calibration: dict | None,
    mc: dict | None = None,
) -> dict:
    """Assessment of ONE prediction. `calibration` = {"temperature", "thresholds", "id"} or None.

    `mc` (optional) = {"passes", "mean_probs" (C,), "mutual_information", "predicted_std", "predictive_entropy"}.
    """
    raw = np.asarray(raw_probs, dtype=np.float64).ravel()
    base = mc["mean_probs"] if mc else raw
    out: dict = {
        "raw_confidence": float(raw.max()),
        "entropy_normalized": float(normalized_entropy(base)[0]),
        "margin": float(top2_margin(base)[0]),
        "calibrated": calibration is not None,
        "calibration_id": calibration.get("id") if calibration else None,
        "temperature": calibration["temperature"] if calibration else None,
        "calibrated_confidence": None,
        "calibrated_probabilities": None,
        "level": "unavailable",
        "warning": WARNINGS["unavailable"],
        "thresholds": calibration["thresholds"] if calibration else None,
        "mc_dropout": None,
    }
    if mc:
        out["mc_dropout"] = {
            "passes": int(mc["passes"]),
            "mutual_information": float(mc["mutual_information"]),
            "predictive_entropy": float(mc["predictive_entropy"]),
            "predicted_class_std": float(mc["predicted_std"]),
        }
    if calibration is None:
        return out
    cal = apply_temperature(base, calibration["temperature"])
    level = str(levels_for(cal, calibration["thresholds"], [mc["mutual_information"]] if mc else None)[0])
    out.update(
        calibrated_confidence=float(cal.max()),
        calibrated_probabilities=[float(v) for v in cal],
        entropy_normalized=float(normalized_entropy(cal)[0]),
        margin=float(top2_margin(cal)[0]),
        level=level,
        warning=WARNINGS[level],
    )
    return out
