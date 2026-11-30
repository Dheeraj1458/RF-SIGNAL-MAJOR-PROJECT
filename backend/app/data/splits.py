"""Train / validation / test splitting without data leakage.

Guarantees
----------
* Every frame lands in exactly one split (index sets are disjoint and cover the data).
* Splits are stratified per (modulation, SNR) group, so every class at every SNR
  appears in train, val and test in the requested proportions.
* Splits are deterministic for a given seed and are persisted to disk, so the
  test set is fixed before any model ever sees data.
* Dataset-level normalisation statistics are fitted on the TRAIN split only.
* `leakage_report` hashes frame contents to detect identical frames that occur
  in more than one split (exact duplicates only; it cannot detect partially
  overlapping frames cut from the same underlying stream).

Strategies
----------
stratified_random      shuffle each (mod, SNR) group with the seed, then cut.
stratified_contiguous  cut each group in stored order without shuffling. This
                       keeps neighbouring frames together, which helps IF the
                       file stores frames in generation order - the dataset does
                       not document this, so treat it as a precaution, not a guarantee.
"""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

SPLIT_STRATEGIES: tuple[str, ...] = ("stratified_random", "stratified_contiguous")
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def validate_ratios(train: float, val: float, test: float) -> tuple[float, float, float]:
    ratios = (float(train), float(val), float(test))
    if any(r <= 0 for r in ratios):
        raise ValueError("All split ratios must be > 0")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0 (got {sum(ratios):.4f})")
    return ratios


def make_splits(
    labels: NDArray[np.integer],
    snrs: NDArray[np.integer],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    strategy: str = "stratified_random",
) -> dict[str, NDArray[np.int64]]:
    if strategy not in SPLIT_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose one of {SPLIT_STRATEGIES}")
    r_train, r_val, _ = validate_ratios(*ratios)
    labels = np.asarray(labels)
    snrs = np.asarray(snrs)
    if labels.shape != snrs.shape or labels.ndim != 1:
        raise ValueError("labels and snrs must be 1-D arrays of equal length")

    rng = np.random.default_rng(seed)
    keys = np.stack([labels.astype(np.int64), snrs.astype(np.int64)], axis=1)
    _, group_of = np.unique(keys, axis=0, return_inverse=True)
    group_of = group_of.ravel()
    order = np.argsort(group_of, kind="stable")
    boundaries = np.flatnonzero(np.diff(group_of[order])) + 1

    parts: dict[str, list[np.ndarray]] = {name: [] for name in SPLIT_NAMES}
    for idx in np.split(order, boundaries):
        if strategy == "stratified_random":
            idx = rng.permutation(idx)
        n = idx.size
        n_train = int(round(n * r_train))
        n_val = int(round(n * r_val))
        if n >= 3:  # keep every split non-empty for each group when possible
            n_train = min(max(n_train, 1), n - 2)
            n_val = min(max(n_val, 1), n - n_train - 1)
        parts["train"].append(idx[:n_train])
        parts["val"].append(idx[n_train : n_train + n_val])
        parts["test"].append(idx[n_train + n_val :])

    return {name: np.sort(np.concatenate(parts[name])).astype(np.int64) for name in SPLIT_NAMES}


def frame_hashes(X: NDArray, digest_size: int = 16) -> list[bytes]:
    """Content hash of every frame (works on memory-mapped arrays)."""
    return [hashlib.blake2b(np.ascontiguousarray(X[i]).tobytes(), digest_size=digest_size).digest()
            for i in range(X.shape[0])]


def leakage_report(X: NDArray, splits: dict[str, NDArray[np.int64]]) -> dict:
    train, val, test = (set(splits[n].tolist()) for n in SPLIT_NAMES)
    index_overlap = {
        "train_val": len(train & val),
        "train_test": len(train & test),
        "val_test": len(val & test),
    }
    hashes = frame_hashes(X)
    h = {name: {hashes[i] for i in splits[name]} for name in SPLIT_NAMES}
    duplicates = {
        "val_in_train": sum(1 for i in splits["val"] if hashes[i] in h["train"]),
        "test_in_train": sum(1 for i in splits["test"] if hashes[i] in h["train"]),
        "test_in_val": sum(1 for i in splits["test"] if hashes[i] in h["val"]),
    }
    covered = len(train) + len(val) + len(test)
    return {
        "index_overlap": index_overlap,
        "duplicate_frames_across_splits": duplicates,
        "covers_all_frames": covered == X.shape[0],
        "passed": all(v == 0 for v in index_overlap.values())
        and all(v == 0 for v in duplicates.values())
        and covered == X.shape[0],
    }
