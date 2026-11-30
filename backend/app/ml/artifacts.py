"""On-disk layout of a trained model.

storage/models/model_<id>/
    checkpoint_best.keras   best weights during training (ModelCheckpoint, monitor = val_loss)
    model.keras             final model (= best checkpoint), used for inference
    labels.json             {"classes": [...], "index_to_label": {"0": "8PSK", ...}}
    preprocessing.json      PreprocessingConfig used for training -> reused at inference
    training_config.json    hyper-parameters, dataset/split ids
    history.json            per-epoch loss / accuracy / val_loss / val_accuracy / lr
    history.csv             same, written live by CSVLogger
    test_predictions.npz    test-set probabilities, labels, SNRs (for Stage 4 calibration)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from app.core.config import get_settings
from app.ml.preprocessing import PreprocessingConfig

MODEL_FILE = "model.keras"
CHECKPOINT_FILE = "checkpoint_best.keras"


def model_dir(model_id: int) -> Path:
    return get_settings().model_dir / f"model_{model_id}"


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_label_mapping(directory: Path, classes: list[str]) -> None:
    write_json(directory / "labels.json", {"classes": classes, "index_to_label": {str(i): c for i, c in enumerate(classes)}})


def load_label_mapping(directory: Path) -> list[str]:
    data = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    return list(data["classes"])


def save_preprocessing(directory: Path, cfg: PreprocessingConfig) -> None:
    write_json(directory / "preprocessing.json", cfg.to_dict())


def load_preprocessing(directory: Path) -> PreprocessingConfig:
    return PreprocessingConfig.from_dict(json.loads((directory / "preprocessing.json").read_text(encoding="utf-8")))


def is_complete(directory: Path) -> bool:
    return all((directory / f).is_file() for f in (MODEL_FILE, "labels.json", "preprocessing.json"))


def remove(model_id: int) -> None:
    shutil.rmtree(model_dir(model_id), ignore_errors=True)
