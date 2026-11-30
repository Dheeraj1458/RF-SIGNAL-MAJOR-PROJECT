"""Create tables, sync new columns and seed default (configuration-only) settings."""

import json

from sqlalchemy import select, update

from app import models  # noqa: F401  - registers ORM models on Base.metadata
from app.core.config import get_settings
from app.data.radioml import RADIOML2016_CLASSES
from app.db.base import Base
from app.db.migrate import add_missing_columns
from app.db.session import SessionLocal, engine
from app.models.dataset import Dataset
from app.models.model_record import ModelRecord
from app.models.pipeline_run import PipelineRun
from app.models.setting import AppSetting

# Core dataset requirements: RadioML 2016.10a and the model input contract. Not user-editable.
CORE_SETTINGS: dict[str, object] = {
    "modulation_classes": list(RADIOML2016_CLASSES),
    "sample_length": 128,
}

# Configuration defaults only - no results or metrics are seeded.
DEFAULT_SETTINGS: dict[str, object] = {
    **CORE_SETTINGS,
    # dataset & split
    "split_strategy": "stratified_random",
    "split_seed": 42,
    "train_ratio": 0.70,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    # model training
    "epochs": 40,
    "batch_size": 256,
    "learning_rate": 0.001,
    "patience": 8,
    "dropout": 0.5,
    "normalization": "unit_energy",
    "train_seed": 42,
    # pipeline: calibration & reliability
    "calibration_bins": 15,
    "target_high_accuracy": 0.90,
    "target_moderate_accuracy": 0.60,
    "calibration_mc_passes": 30,
    "calibration_mc_samples": 2000,
    "export_samples_per_cell": 2,
    # execution options (Signal Analyzer)
    "mc_dropout_passes": 30,
    "segment_long_signals": False,
    "analysis_normalization": "none",
    "max_parallel_runs": 2,
    # legacy
    "confidence_threshold": 0.7,
}


def init_db() -> None:
    settings = get_settings()
    for d in (settings.dataset_dir, settings.model_dir, settings.processed_dir, settings.samples_dir, settings.upload_dir):
        d.mkdir(parents=True, exist_ok=True)

    Base.metadata.create_all(bind=engine)
    add_missing_columns(engine)

    with SessionLocal() as db:
        existing = set(db.scalars(select(AppSetting.key)).all())
        for key, value in DEFAULT_SETTINGS.items():
            if key not in existing:
                db.add(AppSetting(key=key, value=json.dumps(value)))
        # An ingestion cannot survive a restart; don't leave records stuck in "ingesting".
        db.execute(
            update(Dataset)
            .where(Dataset.status.in_(["ingesting", "generating"]))
            .values(status="error", error_message="Ingestion interrupted by server restart; run it again.")
        )
        db.execute(
            update(PipelineRun)
            .where(PipelineRun.status.in_(["queued", "running"]))
            .values(status="failed", error_message="Pipeline interrupted by server restart; run it again.")
        )
        db.execute(
            update(ModelRecord)
            .where(ModelRecord.status.in_(["queued", "training"]))
            .values(status="failed", error_message="Training interrupted by server restart; the model was not trained.")
        )
        db.commit()


if __name__ == "__main__":
    init_db()
    print("Database initialised.")
