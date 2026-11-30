"""One-shot dataset setup for a fresh installation (no server needed).

    1. download + extract RadioML 2016.10A   (scripts.download_radioml)
    2. register + ingest it into SQLite       (same code as the API)
    3. create a stratified, leakage-checked train/val/test split
    4. export held-out test frames as upload-ready samples (scripts.prepare_samples)

Usage (from backend/):
    python -m scripts.setup_dataset
    python -m scripts.setup_dataset --archive C:\\Downloads\\RML2016.10a.tar.bz2
    python -m scripts.setup_dataset --skip-download          # .pkl already in DATASET_DIR
"""

from __future__ import annotations

import argparse
import json

from sqlalchemy import select

from app.core.config import get_settings
from app.data.ingest import run_ingestion
from app.data.splits import leakage_report, make_splits
from app.data.store import load_processed, save_split
from app.db.init_db import init_db
from app.db.session import SessionLocal
from app.dsp.normalization import ChannelStandardizer
from app.models import Dataset, DataSplit
from scripts import download_radioml, prepare_samples

DATASET_NAME = "RadioML 2016.10a"


def ensure_dataset(file_name: str) -> int:
    with SessionLocal() as db:
        ds = db.scalar(select(Dataset).where(Dataset.file_path == file_name))
        if ds is None:
            ds = Dataset(name=DATASET_NAME, file_path=file_name, file_format="pkl",
                         source="DeepSig RadioML 2016.10A (CC BY-NC-SA 4.0)")
            db.add(ds)
            db.commit()
        if ds.status != "ready":
            ds.status = "ingesting"
            db.commit()
            print("Ingesting (validating every entry, computing statistics, caching arrays)...")
            run_ingestion(ds.id)
            db.refresh(ds)
            if ds.status != "ready":
                raise SystemExit(f"Ingestion failed: {ds.error_message}")
        print(f"Dataset #{ds.id}: {ds.num_samples} frames, {ds.num_classes} classes, SNR {ds.snr_min_db}..{ds.snr_max_db} dB")
        return ds.id


def ensure_split(dataset_id: int, seed: int) -> int:
    with SessionLocal() as db:
        existing = db.scalar(select(DataSplit).where(DataSplit.dataset_id == dataset_id, DataSplit.seed == seed,
                                                     DataSplit.strategy == "stratified_random"))
        if existing is not None:
            print(f"Using existing split #{existing.id}")
            return existing.id
        p = load_processed(dataset_id)
        splits = make_splits(p.labels, p.snrs, (0.7, 0.15, 0.15), seed, "stratified_random")
        report = leakage_report(p.X, splits)
        st = ChannelStandardizer().fit(p.X, indices=splits["train"])
        sp = DataSplit(dataset_id=dataset_id, name=f"stratified_random · seed {seed}", strategy="stratified_random",
                       seed=seed, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                       train_count=int(splits["train"].size), val_count=int(splits["val"].size),
                       test_count=int(splits["test"].size), leakage_report=json.dumps(report),
                       normalization_stats=json.dumps(st.to_dict()), file_path="")
        db.add(sp)
        db.flush()
        sp.file_path = str(save_split(dataset_id, sp.id, splits))
        db.commit()
        print(f"Split #{sp.id}: {sp.train_count}/{sp.val_count}/{sp.test_count}, leakage check passed: {report['passed']}")
        return sp.id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Download, ingest, split and export samples")
    ap.add_argument("--archive", default=None, help="existing RML2016.10a.tar.bz2")
    ap.add_argument("--url", default=None, help="download URL (e.g. the link DeepSig e-mails you)")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-cell", type=int, default=2)
    a = ap.parse_args(argv)

    init_db()
    if not a.skip_download:
        dl_args = ["--no-verify"]
        if a.archive:
            dl_args += ["--archive", a.archive]
        if a.url:
            dl_args += ["--url", a.url]
        if download_radioml.main(dl_args) != 0:
            return 1
    if not (get_settings().dataset_dir / download_radioml.MEMBER_NAME).is_file():
        raise SystemExit(f"{download_radioml.MEMBER_NAME} not found in {get_settings().dataset_dir}")

    dataset_id = ensure_dataset(download_radioml.MEMBER_NAME)
    split_id = ensure_split(dataset_id, a.seed)
    rows = prepare_samples.export_samples(dataset_id, get_settings().samples_dir, split_id, None, a.per_cell)
    print(f"Exported {len(rows)} test frames to {get_settings().samples_dir}")
    print(f"Next: train with  python -m app.ml.train_cli --dataset-id {dataset_id} --split-id {split_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
