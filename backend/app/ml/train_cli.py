"""Train from the command line (recommended for long runs; same code path as the API).

    python -m app.ml.train_cli --dataset-id 1 --split-id 1 --epochs 40

The resulting model appears in the dashboard like one trained from the UI.
"""

from __future__ import annotations

import argparse
import json
import logging

from app.db.init_db import init_db
from app.db.session import SessionLocal
from app.ml.runtime import require_tf
from app.ml.training import TrainConfig, create_model_record, run_training
from app.models import Dataset, DataSplit, ModelRecord


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the 1D-CNN modulation classifier")
    parser.add_argument("--dataset-id", type=int, required=True)
    parser.add_argument("--split-id", type=int, required=True)
    parser.add_argument("--name", default=None)
    d = TrainConfig()
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--learning-rate", type=float, default=d.learning_rate)
    parser.add_argument("--patience", type=int, default=d.patience)
    parser.add_argument("--dropout", type=float, default=d.dropout)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--normalization", default=d.normalization, choices=["none", "unit_energy", "max_abs"])
    a = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    require_tf()
    init_db()
    cfg = TrainConfig(a.epochs, a.batch_size, a.learning_rate, a.patience, a.dropout, a.seed, a.normalization)
    with SessionLocal() as db:
        ds = db.get(Dataset, a.dataset_id)
        sp = db.get(DataSplit, a.split_id)
        if ds is None or ds.status != "ready":
            raise SystemExit("Dataset not found or not ingested")
        if sp is None or sp.dataset_id != ds.id:
            raise SystemExit("Split not found for this dataset")
        rec = create_model_record(db, ds.id, sp.id, a.name or f"CNN1D · split {sp.id}", cfg)
        model_id = rec.id

    print(f"Training model #{model_id} ...")
    run_training(model_id)
    with SessionLocal() as db:
        rec = db.get(ModelRecord, model_id)
        print(f"status: {rec.status}")
        if rec.summary:
            print(json.dumps(json.loads(rec.summary), indent=2))
        if rec.error_message:
            print(f"error: {rec.error_message}")


if __name__ == "__main__":
    main()
