"""Processed-dataset cache and safe path handling.

After ingestion a dataset is stored as:

    storage/processed/dataset_<id>/
        X.npy        float32 (N, 2, L)  - opened with mmap, never fully loaded per request
        labels.npy   int16   (N,)
        snrs.npy     int16   (N,)
        meta.json    {"classes": [...]}
        splits/split_<sid>.npz   train / val / test index arrays
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from app.core.config import get_settings


def resolve_dataset_file(file_path: str) -> Path:
    """Resolve a user-supplied dataset path; it must live inside DATASET_DIR."""
    base = get_settings().dataset_dir.resolve()
    candidate = Path(file_path)
    resolved = (candidate if candidate.is_absolute() else base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("Dataset files must be inside the storage/datasets directory")
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {resolved.name} (place it in backend/storage/datasets)")
    return resolved


def processed_dir(dataset_id: int) -> Path:
    return get_settings().processed_dir / f"dataset_{dataset_id}"


def save_processed(dataset_id: int, X: NDArray, labels: NDArray, snrs: NDArray, classes: list[str]) -> Path:
    out = processed_dir(dataset_id)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    np.save(out / "labels.npy", labels)
    np.save(out / "snrs.npy", snrs)
    (out / "meta.json").write_text(json.dumps({"classes": classes}), encoding="utf-8")
    _open.cache_clear()
    return out


@dataclass(frozen=True)
class ProcessedDataset:
    X: NDArray[np.float32]
    labels: NDArray[np.int16]
    snrs: NDArray[np.int16]
    classes: list[str]


@lru_cache(maxsize=4)
def _open(directory: str, _mtime: float) -> ProcessedDataset:
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return ProcessedDataset(
        X=np.load(d / "X.npy", mmap_mode="r"),
        labels=np.load(d / "labels.npy"),
        snrs=np.load(d / "snrs.npy"),
        classes=list(meta["classes"]),
    )


def load_processed(dataset_id: int) -> ProcessedDataset:
    d = processed_dir(dataset_id)
    meta = d / "meta.json"
    if not meta.is_file():
        raise FileNotFoundError("Dataset has not been ingested")
    return _open(str(d), meta.stat().st_mtime)


def split_path(dataset_id: int, split_id: int) -> Path:
    return processed_dir(dataset_id) / "splits" / f"split_{split_id}.npz"


def save_split(dataset_id: int, split_id: int, splits: dict[str, NDArray]) -> Path:
    p = split_path(dataset_id, split_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **splits)
    return p


def load_split(dataset_id: int, split_id: int) -> dict[str, NDArray[np.int64]]:
    with np.load(split_path(dataset_id, split_id)) as z:
        return {k: z[k] for k in z.files}


def remove_processed(dataset_id: int) -> None:
    _open.cache_clear()  # release mmaps (required on Windows before deleting)
    shutil.rmtree(processed_dir(dataset_id), ignore_errors=True)
