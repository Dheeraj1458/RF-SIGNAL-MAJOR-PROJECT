"""Frequency-domain analysis of complex baseband frames.

RadioML 2016.10a does not publish a sample rate inside the file, so all
frequency axes are NORMALISED: fs = 1, frequencies in cycles/sample in
[-0.5, 0.5). Because the signal is complex, the spectrum is two-sided and
not symmetric: positive and negative frequencies carry different information.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal as sps

_FLOOR = 1e-20


def _complex_vector(x: ArrayLike) -> NDArray[np.complex128]:
    z = np.asarray(x)
    if z.ndim == 2 and z.shape[0] == 2 and not np.iscomplexobj(z):
        z = z[0].astype(np.float64) + 1j * z[1].astype(np.float64)
    if z.ndim != 1:
        raise ValueError(f"Expected a complex vector or (2, N) I/Q array; got shape {z.shape}")
    return z.astype(np.complex128, copy=False)


def power_spectral_density(x: ArrayLike, nperseg: int = 64) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Two-sided Welch PSD. Returns (normalised frequency, power in dB), DC-centred.

    `detrend=False` preserves any DC/carrier component (e.g. AM-DSB's carrier).
    """
    z = _complex_vector(x)
    n = min(int(nperseg), z.size)
    if n < 4:
        raise ValueError("Signal too short for PSD estimation (need >= 4 samples)")
    f, p = sps.welch(
        z, fs=1.0, window="hann", nperseg=n, noverlap=n // 2,
        detrend=False, return_onesided=False, scaling="density",
    )
    f = np.fft.fftshift(f)
    p = np.fft.fftshift(p)
    return f, 10.0 * np.log10(np.maximum(p, _FLOOR))


def spectrogram(
    x: ArrayLike, nperseg: int = 16, noverlap: int | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Two-sided STFT spectrogram. Returns (freqs, times, power_db[freq, time]).

    Times are in samples (fs = 1). Default overlap is 75 % of the window.
    """
    z = _complex_vector(x)
    n = min(int(nperseg), z.size)
    if n < 4:
        raise ValueError("Signal too short for a spectrogram (need >= 4 samples)")
    ov = (n * 3) // 4 if noverlap is None else int(noverlap)
    if not 0 <= ov < n:
        raise ValueError("noverlap must satisfy 0 <= noverlap < nperseg")
    f, t, s = sps.spectrogram(
        z, fs=1.0, window="hann", nperseg=n, noverlap=ov,
        detrend=False, return_onesided=False, scaling="density", mode="psd",
    )
    f = np.fft.fftshift(f)
    s = np.fft.fftshift(s, axes=0)
    return f, t, 10.0 * np.log10(np.maximum(s, _FLOOR))
