"""One-call analysis of an I/Q frame, shaped for the API / dashboard charts."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from app.dsp.iq import frame_stats
from app.dsp.normalization import normalize_frame
from app.dsp.spectral import power_spectral_density, spectrogram


def _clean(values: np.ndarray, digits: int = 6) -> list:
    """Round for compact JSON; -inf/nan can't be serialised, so they become None."""
    arr = np.round(np.asarray(values, dtype=np.float64), digits)
    out = arr.tolist()
    if not np.all(np.isfinite(arr)):
        def fix(v):
            if isinstance(v, list):
                return [fix(x) for x in v]
            return v if np.isfinite(v) else None
        out = fix(out)
    return out


def analyze_frame(
    iq: ArrayLike,
    normalization: str = "none",
    psd_nperseg: int = 64,
    spec_nperseg: int = 16,
) -> dict:
    """Waveform, constellation, PSD, spectrogram and statistics for one (2, N) frame."""
    raw = np.asarray(iq, dtype=np.float32)
    frame = normalize_frame(raw, normalization)
    x = frame[0].astype(np.float64) + 1j * frame[1].astype(np.float64)

    f_psd, p_db = power_spectral_density(x, nperseg=psd_nperseg)
    f_sp, t_sp, s_db = spectrogram(x, nperseg=spec_nperseg)

    return {
        "length": int(frame.shape[1]),
        "normalization": normalization,
        "i": _clean(frame[0]),
        "q": _clean(frame[1]),
        "amplitude": _clean(np.abs(x)),
        "phase": _clean(np.angle(x)),
        "psd": {"freqs": _clean(f_psd), "power_db": _clean(p_db, 3), "nperseg": min(psd_nperseg, frame.shape[1])},
        "spectrogram": {
            "freqs": _clean(f_sp),
            "times": _clean(t_sp, 3),
            "power_db": _clean(s_db, 3),
            "nperseg": min(spec_nperseg, frame.shape[1]),
        },
        # Stats on the raw frame (pre-normalisation) so they reflect the signal itself.
        "stats": {
            k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in frame_stats(raw).items()
        },
    }
