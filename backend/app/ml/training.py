"""Training job for the 1D-CNN classifier.

Data flow
---------
processed dataset (mmap)  --split indices-->  train / val / test frames
        |  prepare_batch (same preprocessing as inference)
        v
model.fit(train, validation=val)
    ModelCheckpoint(val_loss, best only)  ->  checkpoint_best.keras
    EarlyStopping(val_loss, restore best) / ReduceLROnPlateau
    CSVLogger, ProgressCallback (writes epoch metrics to SQLite, honours cancel)
        v
best model -> model.keras + labels.json + preprocessing.json + history.json
        v
predict(test) -> evaluate_predictions -> evaluation_runs (SQLite) + test_predictions.npz

The test split is used exactly once, after training, for evaluation.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from app.data.store import load_processed, load_split
from app.db.session import SessionLocal
from app.ml import artifacts
from app.ml.evaluation import evaluate_predictions
from app.ml.model import ARCHITECTURE, build_cnn1d
from app.ml.preprocessing import PreprocessingConfig, prepare_batch
from app.ml.runtime import require_tf
from app.models import DataSplit, EvaluationRun, ModelRecord

log = logging.getLogger(__name__)

_cancel_events: dict[int, threading.Event] = {}


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 256
    learning_rate: float = 1e-3
    patience: int = 8
    dropout: float = 0.5
    seed: int = 42
    normalization: str = "unit_energy"

    @classmethod
    def from_json(cls, s: str | None) -> "TrainConfig":
        return cls(**json.loads(s)) if s else cls()


def request_cancel(model_id: int) -> bool:
    ev = _cancel_events.get(model_id)
    if ev is None:
        return False
    ev.set()
    return True


def is_running(model_id: int) -> bool:
    return model_id in _cancel_events


def any_running() -> bool:
    return bool(_cancel_events)


def _update(model_id: int, **fields) -> None:
    with SessionLocal() as db:
        rec = db.get(ModelRecord, model_id)
        if rec is None:
            return
        for k, v in fields.items():
            setattr(rec, k, json.dumps(v) if k in {"progress", "history", "summary"} and v is not None else v)
        db.commit()


def _make_progress_callback(keras, model_id: int, epochs: int, cancel: threading.Event):
    class ProgressCallback(keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.history: dict[str, list[float]] = {}
            self.t0 = time.perf_counter()

        def on_train_batch_end(self, batch, logs=None):
            if cancel.is_set():
                self.model.stop_training = True

        def on_epoch_end(self, epoch, logs=None):
            logs = dict(logs or {})
            if "learning_rate" not in logs:
                try:
                    logs["learning_rate"] = float(np.asarray(self.model.optimizer.learning_rate))
                except (TypeError, ValueError):
                    pass
            for k, v in logs.items():
                self.history.setdefault(k, []).append(float(v))
            _update(
                model_id,
                progress={
                    "phase": "training",
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "elapsed_seconds": round(time.perf_counter() - self.t0, 1),
                },
                history=self.history,
            )

    return ProgressCallback()


def run_training(model_id: int) -> None:
    """Background job. Never raises: the outcome is recorded on the ModelRecord."""
    cancel = threading.Event()
    _cancel_events[model_id] = cancel
    t_start = time.perf_counter()
    try:
        with SessionLocal() as db:
            rec = db.get(ModelRecord, model_id)
            if rec is None:
                return
            cfg = TrainConfig.from_json(rec.config)
            split = db.get(DataSplit, rec.split_id) if rec.split_id else None
            if split is None or rec.dataset_id is None:
                raise ValueError("Model has no valid dataset split")
            dataset_id, split_id = rec.dataset_id, split.id
            rec.status = "training"
            rec.error_message = None
            rec.progress = json.dumps({"phase": "loading data", "epoch": 0, "epochs": cfg.epochs})
            db.commit()

        tf = require_tf()
        keras = tf.keras
        keras.utils.set_random_seed(cfg.seed)

        data = load_processed(dataset_id)
        idx = load_split(dataset_id, split_id)
        pre = PreprocessingConfig(frame_length=int(data.X.shape[2]), normalization=cfg.normalization)
        x_train = prepare_batch(data.X[idx["train"]], pre)
        y_train = data.labels[idx["train"]].astype(np.int64)
        x_val = prepare_batch(data.X[idx["val"]], pre)
        y_val = data.labels[idx["val"]].astype(np.int64)

        out = artifacts.model_dir(model_id)
        out.mkdir(parents=True, exist_ok=True)
        artifacts.write_json(out / "training_config.json", {**asdict(cfg), "dataset_id": dataset_id, "split_id": split_id})

        model = build_cnn1d(pre.frame_length, len(data.classes), dropout=cfg.dropout)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        progress_cb = _make_progress_callback(keras, model_id, cfg.epochs, cancel)
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                str(out / artifacts.CHECKPOINT_FILE), monitor="val_loss", save_best_only=True, verbose=0
            ),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg.patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, cfg.patience // 2)),
            keras.callbacks.CSVLogger(str(out / "history.csv")),
            progress_cb,
        ]
        model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=cfg.epochs, batch_size=cfg.batch_size, shuffle=True, verbose=0,
            callbacks=callbacks,
        )
        history = progress_cb.history

        if cancel.is_set():
            _update(model_id, status="cancelled", history=history,
                    progress={"phase": "cancelled", "epoch": len(history.get("loss", [])), "epochs": cfg.epochs},
                    error_message="Training was cancelled before completion; the model is not marked as trained.")
            return
        if not (out / artifacts.CHECKPOINT_FILE).is_file():
            raise RuntimeError("No checkpoint was written (validation loss never improved / was not finite)")

        _update(model_id, progress={"phase": "evaluating on test split", "epoch": len(history["loss"]), "epochs": cfg.epochs})
        best = keras.models.load_model(str(out / artifacts.CHECKPOINT_FILE))
        best.save(str(out / artifacts.MODEL_FILE))
        artifacts.save_label_mapping(out, data.classes)
        artifacts.save_preprocessing(out, pre)
        artifacts.write_json(out / "history.json", history)

        x_test = prepare_batch(data.X[idx["test"]], pre)
        y_test = data.labels[idx["test"]].astype(np.int64)
        snr_test = data.snrs[idx["test"]].astype(np.int64)
        probs = best.predict(x_test, batch_size=1024, verbose=0)
        np.savez_compressed(out / "test_predictions.npz", probs=probs, y_true=y_test, snrs=snr_test, indices=idx["test"])
        metrics = evaluate_predictions(y_test, probs, snr_test, data.classes)

        val_loss = history.get("val_loss", [])
        best_epoch = int(np.argmin(val_loss)) + 1 if val_loss else None
        summary = {
            "test_accuracy": metrics["accuracy"],
            "test_top3_accuracy": metrics["top3_accuracy"],
            "test_macro_precision": metrics["macro"]["precision"],
            "test_macro_recall": metrics["macro"]["recall"],
            "test_macro_f1": metrics["macro"]["f1"],
            "best_val_loss": float(min(val_loss)) if val_loss else None,
            "best_val_accuracy": float(history["val_accuracy"][best_epoch - 1]) if best_epoch else None,
            "epochs_run": len(history["loss"]),
            "test_samples": metrics["num_samples"],
        }
        with SessionLocal() as db:
            db.add(EvaluationRun(model_id=model_id, split_id=split_id, subset="test", metrics=json.dumps(metrics)))
            rec = db.get(ModelRecord, model_id)
            rec.status = "trained"
            rec.file_path = str(out / artifacts.MODEL_FILE)
            rec.history = json.dumps(history)
            rec.summary = json.dumps(summary)
            rec.input_length = pre.frame_length
            rec.num_classes = len(data.classes)
            rec.best_epoch = best_epoch
            rec.training_seconds = round(time.perf_counter() - t_start, 1)
            rec.trained_at = datetime.now(timezone.utc)
            rec.progress = json.dumps({"phase": "done", "epoch": len(history["loss"]), "epochs": cfg.epochs})
            db.commit()
    except Exception as exc:  # noqa: BLE001
        log.exception("Training of model %s failed", model_id)
        _update(model_id, status="failed", error_message=f"{type(exc).__name__}: {exc}"[:2000],
                progress={"phase": "failed"})
    finally:
        _cancel_events.pop(model_id, None)


def create_model_record(db, dataset_id: int, split_id: int, name: str, cfg: TrainConfig) -> ModelRecord:
    rec = ModelRecord(
        name=name,
        architecture=ARCHITECTURE,
        status="queued",
        dataset_id=dataset_id,
        split_id=split_id,
        config=json.dumps(asdict(cfg)),
        progress=json.dumps({"phase": "queued", "epoch": 0, "epochs": cfg.epochs}),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec
