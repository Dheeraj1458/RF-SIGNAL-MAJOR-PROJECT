"""I/Q representation helpers.

A complex baseband signal x[n] = I[n] + j*Q[n] carries the amplitude and phase
of an RF signal after it has been mixed down from the carrier frequency fc:

    s(t) = Re{ x(t) * exp(j*2*pi*fc*t) } = I(t)*cos(2*pi*fc*t) - Q(t)*sin(2*pi*fc*t)

I is the component in phase with the carrier (the real part), Q is the
component 90 degrees out of phase (the imaginary part). |x| is the envelope and
angle(x) the instantaneous phase.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _as_iq(iq: ArrayLike) -> NDArray[np.floating]:
    arr = np.asarray(iq)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected an I/Q array of shape (2, N); got {arr.shape}")
    return arr


def to_complex(iq: ArrayLike) -> NDArray[np.complex128]:
    """(2, N) real I/Q array -> length-N complex vector I + jQ."""
    arr = _as_iq(iq).astype(np.float64, copy=False)
    return arr[0] + 1j * arr[1]


def from_complex(x: ArrayLike) -> NDArray[np.float32]:
    """Complex vector -> (2, N) float32 I/Q array."""
    z = np.asarray(x)
    if z.ndim != 1:
        raise ValueError(f"Expected a 1-D complex vector; got shape {z.shape}")
    return np.stack([z.real, z.imag]).astype(np.float32)


def frame_power(frames: ArrayLike) -> NDArray[np.float64]:
    """Mean instantaneous power mean(I^2 + Q^2) of each frame in a (B, 2, N) batch."""
    X = np.asarray(frames)
    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError(f"Expected a batch of shape (B, 2, N); got {X.shape}")
    X = X.astype(np.float64, copy=False)
    return np.mean(X[:, 0, :] ** 2 + X[:, 1, :] ** 2, axis=-1)


def frame_stats(iq: ArrayLike) -> dict[str, float | int]:
    """Descriptive statistics of a single frame. Purely measured, no assumptions."""
    arr = _as_iq(iq).astype(np.float64, copy=False)
    x = arr[0] + 1j * arr[1]
    p = np.abs(x) ** 2
    mean_p = float(np.mean(p))
    peak_p = float(np.max(p))
    papr_db = float(10 * np.log10(peak_p / mean_p)) if mean_p > 0 else float("nan")
    return {
        "length": int(arr.shape[1]),
        "mean_power": mean_p,
        "peak_power": peak_p,
        "rms_amplitude": float(np.sqrt(mean_p)),
        "papr_db": papr_db,
        "i_mean": float(np.mean(arr[0])),
        "q_mean": float(np.mean(arr[1])),
        "i_std": float(np.std(arr[0])),
        "q_std": float(np.std(arr[1])),
    }
