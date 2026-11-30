"""Reusable RF signal-processing utilities (NumPy / SciPy).

All functions work on complex baseband signals. A frame is stored as a real
array of shape (2, N): row 0 is the in-phase component I[n], row 1 the
quadrature component Q[n]; the complex sample is x[n] = I[n] + j*Q[n].

Modules
-------
iq             conversions between (2, N) I/Q arrays and complex vectors, frame statistics
normalization  per-frame normalisation and a train-only channel standardiser
spectral       power spectral density (Welch) and spectrograms (STFT)
analysis       one-call analysis of a frame for the dashboard / API
"""

from app.dsp.analysis import analyze_frame
from app.dsp.iq import frame_power, frame_stats, from_complex, to_complex
from app.dsp.normalization import NORMALIZATIONS, ChannelStandardizer, normalize_batch, normalize_frame
from app.dsp.spectral import power_spectral_density, spectrogram

__all__ = [
    "NORMALIZATIONS",
    "ChannelStandardizer",
    "analyze_frame",
    "frame_power",
    "frame_stats",
    "from_complex",
    "normalize_batch",
    "normalize_frame",
    "power_spectral_density",
    "spectrogram",
    "to_complex",
]
