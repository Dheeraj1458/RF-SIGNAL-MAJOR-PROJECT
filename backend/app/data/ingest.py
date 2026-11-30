"""Ingestion job: load the raw file, compute statistics, cache arrays, update SQLite."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from app.data.radioml import load_radioml2016
from app.data.statistics import compute_statistics
from app.data.store import resolve_dataset_file, save_processed
from app.db.session import SessionLocal
from app.models import Dataset

log = logging.getLogger(__name__)

SUPPORTED_INGEST_FORMATS = ("pkl",)


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def run_ingestion(dataset_id: int) -> None:
    """Executed as a background task. Never raises; failures are stored on the record."""
    with SessionLocal() as db:
        ds = db.get(Dataset, dataset_id)
        if ds is None:
            return
        try:
            if ds.file_format not in SUPPORTED_INGEST_FORMATS:
                raise ValueError("Ingestion currently supports RadioML 2016.10a pickle files (.pkl)")
            if not ds.file_path:
                raise ValueError("Dataset has no file_path")
            path = resolve_dataset_file(ds.file_path)

            data = load_radioml2016(path)
            stats = compute_statistics(data)
            stats["file"] = {"name": path.name, "size_bytes": path.stat().st_size, "sha256": sha256_of(path)}
            out = save_processed(ds.id, data.X, data.labels, data.snrs, data.classes)

            ds.num_samples = stats["num_frames"]
            ds.num_classes = sum(1 for v in stats["class_counts"].values() if v > 0)
            ds.sample_length = stats["frame_length"]
            ds.snr_min_db = float(min(stats["snr_values_db"]))
            ds.snr_max_db = float(max(stats["snr_values_db"]))
            ds.statistics = json.dumps(stats)
            ds.processed_path = str(out)
            ds.ingested_at = datetime.now(timezone.utc)
            ds.error_message = None
            ds.status = "ready"
        except Exception as exc:  # noqa: BLE001 - report every failure to the user
            log.exception("Ingestion of dataset %s failed", dataset_id)
            ds.status = "error"
            ds.error_message = str(exc)[:2000]
        db.commit()
