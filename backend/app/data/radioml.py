"""RadioML 2016.10a loader.

File: RML2016.10a_dict.pkl (DeepSig). It is a Python-2 pickle of a dict:

    {(modulation: str, snr_db: int): ndarray[float32] of shape (n_frames, 2, frame_len)}

where axis 1 holds the I (row 0) and Q (row 1) components. Everything this
module reports (classes, SNR grid, shapes, counts) is read from the file;
nothing is assumed.

Security: pickle can execute arbitrary code. `SafeUnpickler` only permits the
handful of NumPy globals needed to rebuild arrays and rejects everything else.

CLI:  python -m app.data.radioml path/to/RML2016.10a_dict.pkl
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Canonical label order (alphabetical, as in the dataset). Label index = position here.
RADIOML2016_CLASSES: tuple[str, ...] = (
    "8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK",
    "PAM4", "QAM16", "QAM64", "QPSK", "WBFM",
)


class DatasetFormatError(ValueError):
    """The file does not have the RadioML 2016 structure."""


class SafeUnpickler(pickle.Unpickler):
    """Unpickler that only resolves globals required to rebuild NumPy arrays."""

    ALLOWED: frozenset[tuple[str, str]] = frozenset(
        {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer"),
            ("numpy._core.numeric", "_frombuffer"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("_codecs", "encode"),  # used by Python-3 protocol-2 pickles for bytes
        }
    )

    def find_class(self, module: str, name: str):  # noqa: D401
        if (module, name) in self.ALLOWED:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked unsafe pickle global: {module}.{name}")


@dataclass
class RadioMLData:
    X: NDArray[np.float32]  # (N, 2, L)
    labels: NDArray[np.int16]  # (N,) index into `classes`
    snrs: NDArray[np.int16]  # (N,) SNR in dB as stored in the file
    classes: list[str]
    structure: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _decode(v: object) -> object:
    return v.decode("latin1") if isinstance(v, bytes) else v


def read_pickle(path: str | Path) -> object:
    with open(path, "rb") as fh:
        return SafeUnpickler(fh, encoding="latin1").load()


def load_radioml2016(path: str | Path) -> RadioMLData:
    """Load and validate a RadioML 2016.x dict pickle into stacked arrays."""
    path = Path(path)
    try:
        raw = read_pickle(path)
    except pickle.UnpicklingError as exc:
        raise DatasetFormatError(f"Could not unpickle file: {exc}") from exc
    except (EOFError, ValueError) as exc:
        raise DatasetFormatError(f"File is truncated or not a pickle: {exc}") from exc

    if not isinstance(raw, dict) or not raw:
        raise DatasetFormatError(f"Expected a non-empty dict at top level, got {type(raw).__name__}")

    entries: list[tuple[int, int, np.ndarray]] = []
    frame_len: int | None = None
    dtypes: set[str] = set()
    frames_per_key: list[int] = []
    unknown: set[str] = set()

    for key, value in raw.items():
        if not (isinstance(key, tuple) and len(key) == 2):
            raise DatasetFormatError(f"Expected (modulation, snr) tuple keys, found {key!r}")
        mod, snr = _decode(key[0]), key[1]
        if not isinstance(mod, str):
            raise DatasetFormatError(f"Modulation key must be a string, found {mod!r}")
        if not isinstance(snr, (int, np.integer)):
            raise DatasetFormatError(f"SNR key must be an integer, found {snr!r}")
        if mod not in RADIOML2016_CLASSES:
            unknown.add(mod)
            continue
        if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[1] != 2:
            shape = getattr(value, "shape", None)
            raise DatasetFormatError(f"Value for {key!r} must be an array (n, 2, L); got shape {shape}")
        if not np.issubdtype(value.dtype, np.floating):
            raise DatasetFormatError(f"Value for {key!r} has non-float dtype {value.dtype}")
        if frame_len is None:
            frame_len = int(value.shape[2])
        elif value.shape[2] != frame_len:
            raise DatasetFormatError(f"Inconsistent frame length: {value.shape[2]} vs {frame_len}")
        dtypes.add(str(value.dtype))
        frames_per_key.append(int(value.shape[0]))
        entries.append((RADIOML2016_CLASSES.index(mod), int(snr), value))

    if unknown:
        raise DatasetFormatError(
            f"Unknown modulation classes {sorted(unknown)}; expected only {list(RADIOML2016_CLASSES)}"
        )
    if not entries:
        raise DatasetFormatError("No usable entries found")

    entries.sort(key=lambda e: (e[0], e[1]))
    X = np.concatenate([e[2] for e in entries]).astype(np.float32, copy=False)
    labels = np.concatenate([np.full(e[2].shape[0], e[0], dtype=np.int16) for e in entries])
    snrs = np.concatenate([np.full(e[2].shape[0], e[1], dtype=np.int16) for e in entries])

    present = sorted({e[0] for e in entries})
    issues: list[str] = []
    missing = [c for i, c in enumerate(RADIOML2016_CLASSES) if i not in present]
    if missing:
        issues.append(f"Classes absent from file: {missing}")
    nonfinite = int(np.count_nonzero(~np.isfinite(X).all(axis=(1, 2))))
    if nonfinite:
        issues.append(f"{nonfinite} frames contain NaN/Inf values")

    structure = {
        "container": type(raw).__name__,
        "num_keys": len(raw),
        "key_format": "(modulation: str, snr_db: int)",
        "value_type": "numpy.ndarray",
        "value_shape": ["n_frames", 2, frame_len],
        "value_dtypes": sorted(dtypes),
        "axis_1": ["I (in-phase, real part)", "Q (quadrature, imaginary part)"],
        "frames_per_key": {"min": min(frames_per_key), "max": max(frames_per_key)},
        "stacked_shape": list(X.shape),
    }
    return RadioMLData(X=X, labels=labels, snrs=snrs, classes=list(RADIOML2016_CLASSES),
                       structure=structure, warnings=issues)


def inspect_file(path: str | Path) -> dict:
    """Structure + basic counts, for the CLI / documentation."""
    data = load_radioml2016(path)
    snr_values = sorted({int(s) for s in np.unique(data.snrs)})
    return {
        "file": str(path),
        "structure": data.structure,
        "classes_present": [data.classes[i] for i in sorted(set(np.unique(data.labels).tolist()))],
        "snr_values_db": snr_values,
        "total_frames": int(data.X.shape[0]),
        "warnings": data.warnings,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m app.data.radioml <path-to-RML2016.10a_dict.pkl>")
        raise SystemExit(2)
    print(json.dumps(inspect_file(sys.argv[1]), indent=2))
