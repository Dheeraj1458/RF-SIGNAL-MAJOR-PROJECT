"""Signal normalisation.

Per-frame methods (no leakage possible; each frame uses only its own values):
    none         leave samples untouched
    unit_energy  divide by RMS amplitude so that mean(I^2 + Q^2) = 1
    max_abs      divide by the peak complex magnitude so that max|x| = 1

Dataset-level method (must be fitted on the TRAINING split only):
    ChannelStandardizer  per-channel (I, Q) z-score using train mean / std
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Normalization = Literal["none", "unit_energy", "max_abs"]
NORMALIZATIONS: tuple[str, ...] = ("none", "unit_energy", "max_abs")

_EPS = 1e-12


def normalize_batch(frames: ArrayLike, method: str = "unit_energy") -> NDArray[np.float32]:
    """Normalise each frame of a (B, 2, N) batch independently."""
    X = np.asarray(frames, dtype=np.float32)
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"Expected a batch of shape (B, 2, N); got {X.shape}")
    if method == "none":
        return X.copy()
    power = X[:, 0, :] ** 2 + X[:, 1, :] ** 2  # (B, N)
    if method == "unit_energy":
        scale = np.sqrt(np.mean(power, axis=-1))
    elif method == "max_abs":
        scale = np.sqrt(np.max(power, axis=-1))
    else:
        raise ValueError(f"Unknown normalisation '{method}'. Choose one of {NORMALIZATIONS}")
    scale = np.where(scale > _EPS, scale, 1.0).astype(np.float32)
    return X / scale[:, None, None]


def normalize_frame(iq: ArrayLike, method: str = "unit_energy") -> NDArray[np.float32]:
    """Normalise a single (2, N) frame."""
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected an I/Q array of shape (2, N); got {arr.shape}")
    return normalize_batch(arr[None], method)[0]


@dataclass
class ChannelStandardizer:
    """Per-channel z-score. Fit on training frames only, then apply everywhere."""

    mean: NDArray[np.float64] | None = None  # shape (2,)
    std: NDArray[np.float64] | None = None  # shape (2,)
    n_frames: int = 0

    def fit(
        self, frames: ArrayLike, indices: ArrayLike | None = None, chunk_size: int = 20000
    ) -> "ChannelStandardizer":
        """Streaming fit over `frames[indices]` (pass the TRAIN indices).

        Works on memory-mapped arrays without loading them fully.
        """
        X = frames if isinstance(frames, np.ndarray) else np.asarray(frames)
        if X.ndim != 3 or X.shape[1] != 2:
            raise ValueError(f"Expected a batch of shape (B, 2, N); got {X.shape}")
        idx = np.arange(X.shape[0]) if indices is None else np.asarray(indices, dtype=np.int64)
        total = np.zeros(2)
        total_sq = np.zeros(2)
        count = 0
        for start in range(0, idx.size, chunk_size):
            chunk = np.asarray(X[idx[start : start + chunk_size]], dtype=np.float64)
            total += chunk.sum(axis=(0, 2))
            total_sq += (chunk**2).sum(axis=(0, 2))
            count += chunk.shape[0] * chunk.shape[2]
        if count == 0:
            raise ValueError("Cannot fit on an empty set of frames")
        self.mean = total / count
        self.std = np.sqrt(np.maximum(total_sq / count - self.mean**2, 0.0))
        self.n_frames = int(idx.size)
        return self

    def transform(self, frames: ArrayLike) -> NDArray[np.float32]:
        if self.mean is None or self.std is None:
            raise RuntimeError("ChannelStandardizer must be fitted before transform")
        X = np.asarray(frames, dtype=np.float64)
        std = np.where(self.std > _EPS, self.std, 1.0)
        return ((X - self.mean[None, :, None]) / std[None, :, None]).astype(np.float32)

    def to_dict(self) -> dict[str, object]:
        if self.mean is None or self.std is None:
            raise RuntimeError("ChannelStandardizer is not fitted")
        return {
            "method": "channel_standardize",
            "fitted_on": "train",
            "n_frames": self.n_frames,
            "mean": {"I": float(self.mean[0]), "Q": float(self.mean[1])},
            "std": {"I": float(self.std[0]), "Q": float(self.std[1])},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChannelStandardizer":
        return cls(
            mean=np.array([d["mean"]["I"], d["mean"]["Q"]], dtype=np.float64),
            std=np.array([d["std"]["I"], d["std"]["Q"]], dtype=np.float64),
            n_frames=int(d.get("n_frames", 0)),
        )
