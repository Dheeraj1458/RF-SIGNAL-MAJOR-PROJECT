"""Dataset upload validation and project settings (no TensorFlow needed)."""

import io
import tarfile

import pytest

from app.core.config import get_settings


def test_upload_spec(client):
    spec = client.get("/api/datasets/upload-spec").json()
    assert spec["extensions"] == [".tar.bz2", ".pkl"] and spec["accept"] == ".tar.bz2,.pkl"


@pytest.mark.parametrize("name", ["data.npy", "data.csv", "evil.exe", "x.pkl.exe", "archive.zip", "a.tar.gz"])
def test_upload_rejects_unsupported_formats(client, name):
    r = client.post("/api/datasets/upload", params={"filename": name}, content=b"\x80\x02whatever")
    assert r.status_code == 415, r.text


def test_upload_rejects_fake_content(client):
    r = client.post("/api/datasets/upload", params={"filename": "fake.pkl"}, content=b"PK\x03\x04 not a pickle")
    assert r.status_code == 422 and "pickle" in r.json()["detail"]
    r = client.post("/api/datasets/upload", params={"filename": "fake.tar.bz2"}, content=b"\x80\x02 pickle not bz2")
    assert r.status_code == 422 and "bzip2" in r.json()["detail"]
    assert client.post("/api/datasets/upload", params={"filename": "empty.pkl"}, content=b"").status_code == 422


def test_upload_size_limit(client):
    s = get_settings()
    saved = s.max_dataset_upload_bytes
    object.__setattr__(s, "max_dataset_upload_bytes", 2 * 1024 * 1024)
    try:
        r = client.post("/api/datasets/upload", params={"filename": "big.pkl"}, content=b"\x80" + b"0" * (3 * 1024 * 1024))
        assert r.status_code == 413
    finally:
        object.__setattr__(s, "max_dataset_upload_bytes", saved)
    leftovers = [p.name for p in s.dataset_dir.iterdir() if p.name.endswith(".part")]
    assert leftovers == []


def test_upload_pkl_registers_dataset_with_safe_unique_name(client, fixture_pickle):
    data = fixture_pickle.read_bytes()
    a = client.post("/api/datasets/upload", params={"filename": "../../evil name.pkl"}, content=data)
    assert a.status_code == 201, a.text
    b = client.post("/api/datasets/upload", params={"filename": "../../evil name.pkl"}, content=data).json()
    da = a.json()
    assert da["file_path"] == "evil_name.pkl" and b["file_path"] == "evil_name_1.pkl"
    assert da["status"] == "registered" and da["name"] != b["name"]
    assert (get_settings().dataset_dir / "evil_name.pkl").read_bytes() == data


def test_upload_archive_extracts_member(client, fixture_pickle):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        payload = fixture_pickle.read_bytes()
        info = tarfile.TarInfo("RML2016.10a/RML2016.10a_dict.pkl")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    r = client.post("/api/datasets/upload", params={"filename": "RML2016.10a.tar.bz2"}, content=buf.getvalue())
    assert r.status_code == 201, r.text
    assert r.json()["file_path"].startswith("RML2016.10a_dict") and r.json()["file_path"].endswith(".pkl")
    bad = io.BytesIO()
    with tarfile.open(fileobj=bad, mode="w:bz2") as tar:
        info = tarfile.TarInfo("readme.txt")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"hi"))
    r = client.post("/api/datasets/upload", params={"filename": "other.tar.bz2"}, content=bad.getvalue())
    assert r.status_code == 422


def test_settings_core_requirements_are_read_only(client):
    s = client.get("/api/settings").json()
    assert len(s["modulation_classes"]) == 11 and s["sample_length"] == 128
    assert client.put("/api/settings", json={"sample_length": 256}).status_code == 422
    assert client.put("/api/settings", json={"modulation_classes": ["X"]}).status_code == 422
    for key in ("epochs", "learning_rate", "split_strategy", "calibration_mc_passes", "export_samples_per_cell",
                "segment_long_signals", "analysis_normalization"):
        assert key in s


def test_settings_combined_validation(client):
    assert client.put("/api/settings", json={"train_ratio": 0.8}).status_code == 422  # sum != 1
    ok = client.put("/api/settings", json={"train_ratio": 0.8, "val_ratio": 0.1, "test_ratio": 0.1})
    assert ok.status_code == 200 and ok.json()["train_ratio"] == 0.8
    assert client.put("/api/settings", json={"target_moderate_accuracy": 0.95}).status_code == 422
    assert client.put("/api/settings", json={"calibration_mc_passes": 200, "calibration_mc_samples": 50000}).status_code == 422
    assert client.put("/api/settings", json={"epochs": 0}).status_code == 422
    defaults = client.get("/api/settings/defaults").json()
    assert client.post("/api/settings/reset").json() == defaults


def test_pipeline_preflight(client):
    from app.ml.runtime import tensorflow_available

    r = client.post("/api/pipeline/runs", json={"dataset_id": 999999})
    assert r.status_code == (404 if tensorflow_available() else 503)
    assert client.get("/api/pipeline/runs/999999").status_code == 404
    assert client.get("/api/pipeline/runs/999999/events").status_code == 404
    assert client.get("/api/pipeline/runs/abc").status_code == 422
    assert len(client.get("/api/pipeline/stages").json()) == 7
