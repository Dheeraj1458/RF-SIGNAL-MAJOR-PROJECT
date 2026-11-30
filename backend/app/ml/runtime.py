"""Lazy TensorFlow access."""

from __future__ import annotations

import importlib.util
import platform
from functools import lru_cache
from importlib import metadata
from types import ModuleType


class MLUnavailableError(RuntimeError):
    """TensorFlow is not installed in this Python environment."""


def tensorflow_available() -> bool:
    return importlib.util.find_spec("tensorflow") is not None


def tensorflow_version() -> str | None:
    for dist in ("tensorflow", "tensorflow-cpu", "tensorflow-intel"):
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return None


def unavailable_reason() -> str:
    return (
        f"TensorFlow is not installed in this Python {platform.python_version()} environment. "
        "TensorFlow supports Python 3.10-3.12: create a venv with Python 3.12 and run "
        "`pip install -r requirements-ml.txt`."
    )


@lru_cache(maxsize=1)
def require_tf() -> ModuleType:
    """Import TensorFlow on first use, or raise MLUnavailableError."""
    if not tensorflow_available():
        raise MLUnavailableError(unavailable_reason())
    import os

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    return tf


def runtime_info() -> dict:
    return {
        "tensorflow_available": tensorflow_available(),
        "tensorflow_version": tensorflow_version(),
        "python_version": platform.python_version(),
        "reason": None if tensorflow_available() else unavailable_reason(),
    }
