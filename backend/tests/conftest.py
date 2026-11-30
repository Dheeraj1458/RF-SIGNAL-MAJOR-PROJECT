import os
import pickle
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

# Point the app at throwaway storage before any app module is imported.
_tmp = Path(tempfile.mkdtemp(prefix="rfsi-test-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_tmp / 'test.db').as_posix()}"
os.environ["DATASET_DIR"] = str(_tmp / "datasets")
os.environ["MODEL_DIR"] = str(_tmp / "models")
os.environ["PROCESSED_DIR"] = str(_tmp / "processed")
os.environ["SAMPLES_DIR"] = str(_tmp / "samples")
os.environ["UPLOAD_DIR"] = str(_tmp / "uploads")
os.environ["RATE_LIMIT_ENABLED"] = "false"  # enabled explicitly in test_security.py
os.environ.pop("API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from app.data.radioml import RADIOML2016_CLASSES  # noqa: E402
from app.main import app  # noqa: E402

FIXTURE_SNRS = (-2, 0, 2)
FIXTURE_FRAMES = 20
FIXTURE_LEN = 128


def write_radioml_fixture(path: Path, seed: int = 0) -> dict:
    """TEST-ONLY file with the RadioML 2016.10a *structure* (random noise, not real signals).

    It exists purely to exercise the loader/pipeline without the 600 MB real file.
    """
    rng = np.random.default_rng(seed)
    data = {
        (mod, snr): rng.standard_normal((FIXTURE_FRAMES, 2, FIXTURE_LEN)).astype(np.float32)
        for mod in RADIOML2016_CLASSES
        for snr in FIXTURE_SNRS
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(data, fh, protocol=2)
    return data


@pytest.fixture(scope="session")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def fixture_pickle() -> Path:
    path = Path(os.environ["DATASET_DIR"]) / "RML2016.10a_fixture.pkl"
    write_radioml_fixture(path)
    return path
