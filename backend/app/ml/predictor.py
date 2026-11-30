"""Reusable prediction functions.

    predictor = get_predictor(model_id)
    probs = predictor.predict_proba(frames)        # (K, n_classes), frames (K, 2, L)
    result = format_prediction(probs[0], predictor.classes, top_k=3)
"""

from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from app.ml import artifacts
from app.ml.preprocessing import PreprocessingConfig, prepare_batch
from app.ml.runtime import require_tf


def format_prediction(probs: ArrayLike, classes: list[str], top_k: int = 3) -> dict:
    """Predicted class, its probability, the top-k list and the full distribution."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    if p.size != len(classes):
        raise ValueError("probability vector length does not match the number of classes")
    order = np.argsort(-p)
    k = min(top_k, p.size)
    return {
        "predicted_class": classes[int(order[0])],
        "predicted_index": int(order[0]),
        "confidence": float(p[order[0]]),
        "top_k": [{"rank": r + 1, "class": classes[int(i)], "probability": float(p[i])} for r, i in enumerate(order[:k])],
        "probabilities": [{"class": c, "probability": float(p[i])} for i, c in enumerate(classes)],
    }


class Predictor:
    def __init__(self, directory: Path):
        if not artifacts.is_complete(directory):
            raise FileNotFoundError(f"Model artifacts missing in {directory}")
        tf = require_tf()
        self.directory = directory
        self.model = tf.keras.models.load_model(directory / artifacts.MODEL_FILE, compile=False)
        self.classes = artifacts.load_label_mapping(directory)
        self.preprocessing: PreprocessingConfig = artifacts.load_preprocessing(directory)
        self._lock = threading.Lock()

    def predict_proba(self, frames: ArrayLike, batch_size: int = 512) -> NDArray[np.float64]:
        x = prepare_batch(frames, self.preprocessing)
        with self._lock:
            probs = self.model.predict(x, batch_size=batch_size, verbose=0)
        return np.asarray(probs, dtype=np.float64)

    @property
    def mc_model(self):
        """Clone of the model with dropout active at inference (built on first use)."""
        if getattr(self, "_mc_model", None) is None:
            from app.reliability.mc_dropout import build_mc_model

            with self._lock:
                self._mc_model = build_mc_model(self.model)
        return self._mc_model

    def mc_proba(self, frames: ArrayLike, passes: int, batch_size: int = 1024) -> NDArray[np.float64]:
        """(passes, K, C) Monte-Carlo-dropout probabilities for raw (K, 2, L) frames."""
        from app.reliability.mc_dropout import mc_predict

        x = prepare_batch(frames, self.preprocessing)
        mc = self.mc_model
        with self._lock:
            return mc_predict(mc, x, passes, batch_size)

    def predict(self, frames: ArrayLike, top_k: int = 3) -> list[dict]:
        return [format_prediction(p, self.classes, top_k) for p in self.predict_proba(frames)]


@lru_cache(maxsize=2)
def _cached(directory: str, _mtime: float) -> Predictor:
    return Predictor(Path(directory))


def get_predictor(model_id: int) -> Predictor:
    d = artifacts.model_dir(model_id)
    f = d / artifacts.MODEL_FILE
    if not f.is_file():
        raise FileNotFoundError("Trained model file not found")
    return _cached(str(d), f.stat().st_mtime)


def clear_cache() -> None:
    _cached.cache_clear()
