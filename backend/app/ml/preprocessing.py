"""Model input preprocessing - a single code path for every source of frames.

Training frames, dataset samples and uploaded signals all pass through
`prepare_batch` with the PreprocessingConfig saved next to the trained model,
so inference always sees exactly what the network saw during training.

Pipeline
--------
1. validate shape (B, 2, L) with L == config.frame_length, all values finite
2. per-frame normalisation (default: unit energy, mean(I^2 + Q^2) = 1)
3. transpose to channels-last (B, L, 2): [..., 0] = I, [..., 1] = Q

Per-frame normalisation uses only the frame itself, so it cannot leak
information between splits and it makes uploads independent of absolute
amplitude scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from app.dsp.normalization import NORMALIZATIONS, normalize_batch


class IncompatibleSignalError(ValueError):
    """The signal cannot be fed to the model without violating its input contract."""


@dataclass(frozen=True)
class PreprocessingConfig:
    frame_length: int = 128
    normalization: str = "unit_energy"
    input_layout: str = "channels_last (batch, frame_length, 2): [...,0]=I, [...,1]=Q"

    def __post_init__(self) -> None:
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if self.frame_length < 8:
            raise ValueError("frame_length must be >= 8")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PreprocessingConfig":
        return cls(frame_length=int(d["frame_length"]), normalization=str(d["normalization"]))


def prepare_batch(frames: ArrayLike, config: PreprocessingConfig) -> NDArray[np.float32]:
    """(B, 2, L) I/Q frames -> (B, L, 2) float32 model input."""
    X = np.asarray(frames, dtype=np.float32)
    if X.ndim == 2:
        X = X[None]
    if X.ndim != 3 or X.shape[1] != 2:
        raise IncompatibleSignalError(f"Expected I/Q frames of shape (B, 2, L); got {X.shape}")
    if X.shape[2] != config.frame_length:
        raise IncompatibleSignalError(
            f"Model expects frames of exactly {config.frame_length} complex samples; got {X.shape[2]}"
        )
    if not np.all(np.isfinite(X)):
        raise IncompatibleSignalError("Frames contain NaN or infinite values")
    X = normalize_batch(X, config.normalization)
    return np.ascontiguousarray(X.transpose(0, 2, 1))


def frames_from_signal(
    iq: ArrayLike, config: PreprocessingConfig, segment: bool = False
) -> tuple[NDArray[np.float32], dict]:
    """Turn one (2, N) signal into model frames, refusing incompatible lengths unless asked.

    * N == L                  -> one frame
    * N >  L and segment=True -> floor(N / L) consecutive, non-overlapping frames;
                                 the trailing N mod L samples are discarded (reported)
    * anything else           -> IncompatibleSignalError with an explanation
    """
    arr = np.asarray(iq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise IncompatibleSignalError(f"Expected an I/Q signal of shape (2, N); got {arr.shape}")
    L, n = config.frame_length, arr.shape[1]
    if n == L:
        return arr[None], {"n_samples": n, "n_windows": 1, "discarded_samples": 0, "segmented": False}
    if n < L:
        raise IncompatibleSignalError(
            f"Signal has {n} samples but the model needs frames of exactly {L}. "
            "Shorter signals are not padded because that would change the signal."
        )
    if not segment:
        raise IncompatibleSignalError(
            f"Signal has {n} samples but the model expects exactly {L}. "
            f"Enable segmentation to classify {n // L} consecutive {L}-sample windows "
            f"({n % L} trailing samples would be discarded)."
        )
    k = n // L
    frames = arr[:, : k * L].reshape(2, k, L).transpose(1, 0, 2)
    return np.ascontiguousarray(frames), {
        "n_samples": n,
        "n_windows": k,
        "discarded_samples": n - k * L,
        "segmented": True,
    }
