"""Validation of externally uploaded I/Q signal files.

Accepted formats (see docs/UPLOAD_FORMAT.md):

  .npy  NumPy array saved with np.save (no pickled objects):
          - real  (2, N): row 0 = I, row 1 = Q   (RadioML layout)
          - real  (N, 2): column 0 = I, column 1 = Q
          - complex (N,): x = I + jQ
  .csv  UTF-8 text, exactly two numeric columns per row: I,Q
          - optional single header row (e.g. "I,Q")
          - comma separated, one sample per row

Constraints: 16 <= N <= 8192 samples, all values finite, not all zero,
file size <= 5 MB. Sample rate is not part of the format, so frequency axes
are normalised (cycles/sample).
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MIN_SAMPLES = 16
MAX_SAMPLES = 8192
from app.core.config import get_settings  # noqa: E402

MAX_BYTES = get_settings().max_upload_bytes
EXTENSIONS = (".npy", ".csv")

FORMAT_SPEC = {
    "extensions": list(EXTENSIONS),
    "max_bytes": MAX_BYTES,
    "min_samples": MIN_SAMPLES,
    "max_samples": MAX_SAMPLES,
    "layouts": {
        ".npy": [
            "real float array of shape (2, N): row 0 = I, row 1 = Q",
            "real float array of shape (N, 2): column 0 = I, column 1 = Q",
            "complex array of shape (N,): x = I + jQ",
        ],
        ".csv": ["two numeric columns per row (I,Q), comma-separated, optional single header row"],
    },
    "notes": [
        "Arrays must be saved without pickled objects (np.save with allow_pickle=False compatible).",
        "Values must be finite and not all zero.",
        "No sample rate is assumed; frequency axes are in cycles/sample.",
    ],
}


class SignalFormatError(ValueError):
    """The uploaded file does not satisfy the documented I/Q format."""


@dataclass
class ParsedSignal:
    iq: NDArray[np.float32]  # (2, N)
    layout: str


NPY_MAGIC = b"\x93NUMPY"


def _parse_npy(content: bytes) -> ParsedSignal:
    # Check the real content, not only the extension.
    if not content.startswith(NPY_MAGIC):
        raise SignalFormatError("File content is not a NumPy .npy array (missing NumPy magic header)")
    try:
        arr = np.load(io.BytesIO(content), allow_pickle=False)
    except ValueError as exc:
        raise SignalFormatError(f"Not a valid .npy array (pickled objects are not allowed): {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - any parse failure is a format error
        raise SignalFormatError(f"Could not read .npy file: {exc}") from exc

    if not isinstance(arr, np.ndarray):
        raise SignalFormatError("Expected a single array, not an archive")
    if arr.dtype.kind == "c":
        if arr.ndim != 1:
            raise SignalFormatError(f"Complex arrays must be 1-D (N,); got shape {arr.shape}")
        return ParsedSignal(np.stack([arr.real, arr.imag]).astype(np.float32), "complex (N,)")
    if arr.dtype.kind not in "fiu":
        raise SignalFormatError(f"Unsupported dtype {arr.dtype}; use float or complex values")
    if arr.ndim != 2:
        raise SignalFormatError(f"Real arrays must be 2-D, (2, N) or (N, 2); got shape {arr.shape}")
    if arr.shape[0] == 2:
        return ParsedSignal(arr.astype(np.float32), "real (2, N)")
    if arr.shape[1] == 2:
        return ParsedSignal(arr.T.astype(np.float32), "real (N, 2)")
    raise SignalFormatError(f"One axis must have length 2 (I and Q); got shape {arr.shape}")


def _parse_csv(content: bytes) -> ParsedSignal:
    if b"\x00" in content or content.startswith(NPY_MAGIC):
        raise SignalFormatError("File content is binary, not CSV text")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SignalFormatError("CSV must be UTF-8 text") from exc

    rows: list[tuple[float, float]] = []
    for line_no, row in enumerate(csv.reader(io.StringIO(text)), start=1):
        if not row or all(not c.strip() for c in row):
            continue
        if len(row) != 2:
            raise SignalFormatError(f"Line {line_no}: expected 2 columns (I,Q), found {len(row)}")
        try:
            rows.append((float(row[0]), float(row[1])))
        except ValueError:
            if not rows and line_no == 1:
                continue  # header row
            raise SignalFormatError(f"Line {line_no}: non-numeric value {row!r}") from None
    if not rows:
        raise SignalFormatError("CSV contains no numeric rows")
    return ParsedSignal(np.asarray(rows, dtype=np.float64).T.astype(np.float32), "csv I,Q columns")


def parse_signal_file(filename: str, content: bytes) -> ParsedSignal:
    name = (filename or "").lower()
    ext = next((e for e in EXTENSIONS if name.endswith(e)), None)
    if ext is None:
        raise SignalFormatError(f"Unsupported file type; use one of {', '.join(EXTENSIONS)}")
    if len(content) == 0:
        raise SignalFormatError("File is empty")
    if len(content) > MAX_BYTES:
        raise SignalFormatError(f"File exceeds {MAX_BYTES // (1024 * 1024)} MB limit")

    parsed = _parse_npy(content) if ext == ".npy" else _parse_csv(content)
    n = parsed.iq.shape[1]
    if not MIN_SAMPLES <= n <= MAX_SAMPLES:
        raise SignalFormatError(f"Signal has {n} samples; must be between {MIN_SAMPLES} and {MAX_SAMPLES}")
    if not np.all(np.isfinite(parsed.iq)):
        raise SignalFormatError("Signal contains NaN or infinite values")
    if not np.any(parsed.iq):
        raise SignalFormatError("Signal is all zeros")
    return parsed
