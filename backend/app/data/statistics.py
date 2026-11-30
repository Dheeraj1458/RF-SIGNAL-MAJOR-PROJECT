"""Dataset statistics. Every value is computed from the loaded arrays."""

from __future__ import annotations

import numpy as np

from app.data.radioml import RadioMLData
from app.data.splits import frame_hashes
from app.dsp.iq import frame_power


def compute_statistics(data: RadioMLData, chunk_size: int = 20000) -> dict:
    X, labels, snrs, classes = data.X, data.labels, data.snrs, data.classes
    n, _, length = X.shape
    snr_values = sorted(int(s) for s in np.unique(snrs))
    snr_pos = {s: i for i, s in enumerate(snr_values)}
    n_cls, n_snr = len(classes), len(snr_values)

    counts = np.zeros((n_cls, n_snr), dtype=np.int64)
    power_sum = np.zeros((n_cls, n_snr), dtype=np.float64)
    ch_sum = np.zeros(2)
    ch_sq = np.zeros(2)

    snr_idx_all = np.array([snr_pos[int(s)] for s in snrs], dtype=np.int64) if n else np.zeros(0, np.int64)
    for start in range(0, n, chunk_size):
        sl = slice(start, start + chunk_size)
        chunk = np.asarray(X[sl], dtype=np.float64)
        p = frame_power(chunk)
        np.add.at(counts, (labels[sl], snr_idx_all[sl]), 1)
        np.add.at(power_sum, (labels[sl], snr_idx_all[sl]), p)
        ch_sum += chunk.sum(axis=(0, 2))
        ch_sq += (chunk**2).sum(axis=(0, 2))

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_power = np.where(counts > 0, power_sum / np.maximum(counts, 1), np.nan)
    ch_mean = ch_sum / (n * length)
    ch_std = np.sqrt(np.maximum(ch_sq / (n * length) - ch_mean**2, 0))

    diffs = np.diff(snr_values)
    snr_step = int(diffs[0]) if len(diffs) and np.all(diffs == diffs[0]) else None

    hashes = frame_hashes(X)
    duplicate_frames = n - len(set(hashes))

    def mat(a: np.ndarray, digits: int | None = None) -> list[list]:
        return [[None if not np.isfinite(v) else (round(float(v), digits) if digits else int(v)) for v in row] for row in a]

    return {
        "structure": data.structure,
        "warnings": data.warnings,
        "num_frames": int(n),
        "frame_length": int(length),
        "classes": classes,
        "class_counts": {c: int(counts[i].sum()) for i, c in enumerate(classes)},
        "snr_values_db": snr_values,
        "snr_step_db": snr_step,
        "snr_counts": {str(s): int(counts[:, j].sum()) for j, s in enumerate(snr_values)},
        "counts_matrix": mat(counts),  # [class][snr]
        "mean_power_matrix": mat(mean_power, 8),  # mean(I^2+Q^2) per [class][snr]
        "channel_stats": {
            "I": {"mean": float(ch_mean[0]), "std": float(ch_std[0])},
            "Q": {"mean": float(ch_mean[1]), "std": float(ch_std[1])},
        },
        "exact_duplicate_frames": int(duplicate_frames),
        # Facts that the file itself does NOT contain - reported explicitly, never guessed.
        "not_in_file": ["sample rate", "carrier frequency", "samples per symbol", "channel model parameters"],
    }
