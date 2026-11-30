"""Uncertainty measures computed from probability vectors."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

_EPS = 1e-12


def _as2d(probs: ArrayLike) -> NDArray[np.float64]:
    p = np.asarray(probs, dtype=np.float64)
    return p[None] if p.ndim == 1 else p


def entropy(probs: ArrayLike) -> NDArray[np.float64]:
    """Predictive entropy H(p) = -sum_k p_k log p_k (nats), per row."""
    p = _as2d(probs)
    return -np.sum(p * np.log(np.clip(p, _EPS, 1.0)), axis=1)


def normalized_entropy(probs: ArrayLike) -> NDArray[np.float64]:
    """Entropy divided by log(C): 0 = one-hot, 1 = uniform."""
    p = _as2d(probs)
    return entropy(p) / np.log(p.shape[1])


def top2_margin(probs: ArrayLike) -> NDArray[np.float64]:
    """p(1st) - p(2nd): small margin = the model hesitates between two classes."""
    p = np.sort(_as2d(probs), axis=1)
    return p[:, -1] - p[:, -2]


def max_probability(probs: ArrayLike) -> NDArray[np.float64]:
    return _as2d(probs).max(axis=1)


def mc_statistics(mc_probs: ArrayLike) -> dict[str, NDArray[np.float64]]:
    """Statistics over T stochastic forward passes, mc_probs shape (T, N, C).

    mean_probs          E_t[p_t]                       (N, C)
    predictive_entropy  H(E_t[p_t])  total uncertainty (N,)
    expected_entropy    E_t[H(p_t)]  aleatoric part    (N,)
    mutual_information  difference = epistemic part    (N,)  (BALD)
    predicted_std       std over passes of the probability of the mean-predicted class (N,)
    """
    s = np.asarray(mc_probs, dtype=np.float64)
    if s.ndim != 3:
        raise ValueError("mc_probs must have shape (passes, n_samples, n_classes)")
    mean = s.mean(axis=0)
    pred = mean.argmax(axis=1)
    tot = entropy(mean)
    exp_h = np.mean([entropy(s[t]) for t in range(s.shape[0])], axis=0)
    return {
        "mean_probs": mean,
        "predictive_entropy": tot,
        "expected_entropy": exp_h,
        "mutual_information": np.maximum(tot - exp_h, 0.0),
        "predicted_std": s[:, np.arange(s.shape[1]), pred].std(axis=0),
    }
