"""Probability calibration: temperature scaling and calibration metrics.

Temperature scaling (Guo et al., 2017) rescales logits z by a single scalar T > 0:
p_cal = softmax(z / T). T is fitted by minimising NLL on the VALIDATION split.
T > 1 softens over-confident predictions, T < 1 sharpens under-confident ones.
The argmax (and therefore accuracy) is unchanged.

Only softmax outputs are stored, but log(p) = z - logsumexp(z) differs from the
logits by a per-sample constant, and softmax is shift-invariant, so
softmax(log(p) / T) == softmax(z / T) exactly.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

_EPS = 1e-12
T_BOUNDS = (0.05, 20.0)


def _log_probs(probs: ArrayLike) -> NDArray[np.float64]:
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), _EPS, 1.0))


def apply_temperature(probs: ArrayLike, temperature: float) -> NDArray[np.float64]:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    z = _log_probs(probs) / temperature
    z = z - logsumexp(z, axis=-1, keepdims=True)
    return np.exp(z)


def negative_log_likelihood(probs: ArrayLike, y: ArrayLike) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    return float(-np.mean(np.log(np.clip(p[np.arange(y.size), y], _EPS, 1.0))))


def fit_temperature(probs: ArrayLike, y: ArrayLike) -> float:
    """Temperature minimising NLL of `probs` (validation predictions) w.r.t. labels `y`."""
    logp = _log_probs(probs)
    y = np.asarray(y, dtype=np.int64)
    rows = np.arange(y.size)

    def nll(log_t: float) -> float:
        z = logp / np.exp(log_t)
        z = z - logsumexp(z, axis=1, keepdims=True)
        return float(-np.mean(z[rows, y]))

    res = minimize_scalar(nll, bounds=tuple(np.log(T_BOUNDS)), method="bounded", options={"xatol": 1e-5})
    return float(np.exp(res.x))


def brier_score(probs: ArrayLike, y: ArrayLike) -> float:
    """Multi-class Brier score: mean over samples of sum_k (p_k - 1[y = k])^2. Range [0, 2]."""
    p = np.asarray(probs, dtype=np.float64)
    onehot = np.zeros_like(p)
    onehot[np.arange(p.shape[0]), np.asarray(y, dtype=np.int64)] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def reliability_bins(probs: ArrayLike, y: ArrayLike, n_bins: int = 15) -> list[dict]:
    """Equal-width confidence bins with mean confidence, accuracy and count per bin."""
    p = np.asarray(probs, dtype=np.float64)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == np.asarray(y)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        out.append({
            "lower": float(edges[b]),
            "upper": float(edges[b + 1]),
            "count": n,
            "mean_confidence": float(conf[m].mean()) if n else None,
            "accuracy": float(correct[m].mean()) if n else None,
        })
    return out


def calibration_errors(bins: list[dict]) -> tuple[float, float]:
    """(ECE, MCE) from reliability bins. ECE = sum_b (n_b / N) |acc_b - conf_b|."""
    total = sum(b["count"] for b in bins)
    gaps = [(b["count"], abs(b["accuracy"] - b["mean_confidence"])) for b in bins if b["count"]]
    if not total:
        return 0.0, 0.0
    return float(sum(n * g for n, g in gaps) / total), float(max(g for _, g in gaps))


def calibration_report(probs: ArrayLike, y: ArrayLike, n_bins: int = 15) -> dict:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    bins = reliability_bins(p, y, n_bins)
    ece, mce = calibration_errors(bins)
    return {
        "n": int(y.size),
        "accuracy": float(np.mean(p.argmax(axis=1) == y)),
        "mean_confidence": float(p.max(axis=1).mean()),
        "ece": ece,
        "mce": mce,
        "brier": brier_score(p, y),
        "nll": negative_log_likelihood(p, y),
        "bins": bins,
    }
