"""Stage-5 endpoints, prediction-history DB operations and frontend/backend contract (no TensorFlow)."""

import re
from pathlib import Path

import pytest

from app.data.radioml import RADIOML2016_CLASSES

FRONTEND_API = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib" / "api.ts"


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["database"] is True and "tensorflow" in body


def test_modulation_classes(client):
    classes = client.get("/api/modulation-classes").json()
    assert [c["name"] for c in classes] == list(RADIOML2016_CLASSES)
    assert len(classes) == 11 and {c["type"] for c in classes} == {"digital", "analog"}


def test_analyze_signal_alias(client):
    rows = "\n".join(f"{(i % 7) / 7},{(i % 5) / 5}" for i in range(128))
    r = client.post("/api/analyze-signal", files={"file": ("s.csv", rows.encode(), "text/csv")})
    assert r.status_code == 200 and r.json()["analysis"]["length"] == 128
    bad = client.post("/api/analyze-signal", files={"file": ("s.csv", b"1,2,3\n", "text/csv")})
    assert bad.status_code == 422


def test_demo_endpoints_without_trained_model(client):
    """Before any training, metrics endpoints must say so - not return made-up values."""
    for path in ("/api/model-metrics?model_id=999999", "/api/reliability-metrics?model_id=999999",
                 "/api/snr-analysis?model_id=999999"):
        assert client.get(path).status_code == 404
    assert client.post("/api/predict", json={"model_id": 999999, "index": 0}).status_code == 404
    assert client.post("/api/predict", content=b"x", headers={"Content-Type": "text/plain"}).status_code == 415
    assert client.post("/api/predict", json=[1, 2]).status_code == 422


def test_prediction_history_db_operations(client):
    from app.db.session import SessionLocal
    from app.models import ModelRecord
    from app.services.history import record_prediction

    with SessionLocal() as db:
        m = ModelRecord(name="history-test", architecture="test", status="untrained")
        db.add(m)
        db.commit()
        pred = {"predicted_class": "QPSK", "top_k": [{"class": "QPSK", "probability": 0.5},
                                                     {"class": "8PSK", "probability": 0.3},
                                                     {"class": "BPSK", "probability": 0.2}]}
        rel = {"raw_confidence": 0.5, "calibrated_confidence": None, "entropy_normalized": 0.4,
               "margin": 0.2, "level": "unavailable", "calibration_id": None, "mc_dropout": None}
        a = record_prediction(db, m, "upload", pred, rel, filename="a.npy", n_samples=128, n_windows=1)
        record_prediction(db, m, "dataset", pred, rel, dataset_id=1, sample_index=5, snr_db=10,
                          true_class="QPSK", correct=True)
        mid, aid = m.id, a.id

    page = client.get("/api/predictions", params={"model_id": mid}).json()
    assert page["total"] == 2 and page["items"][0]["top3"][0]["class"] == "QPSK"
    assert "i" not in page["items"][0] and "q" not in page["items"][0]  # no signal arrays stored/returned
    s = client.get("/api/predictions/summary", params={"model_id": mid}).json()
    assert s["labelled"] == 1 and s["labelled_correct"] == 1
    csv = client.get("/api/predictions/export.csv", params={"model_id": mid})
    assert csv.headers["content-type"].startswith("text/csv") and csv.text.count("\n") == 3
    assert client.delete(f"/api/predictions/{aid}").status_code == 204
    assert client.delete("/api/predictions", params={"model_id": mid}).json() == {"deleted": 1}
    assert client.get("/api/predictions", params={"model_id": mid}).json()["total"] == 0


def test_report_for_untrained_model_is_honest(client):
    from app.db.session import SessionLocal
    from app.models import ModelRecord

    with SessionLocal() as db:
        m = ModelRecord(name="report-test", architecture="test", status="failed")
        db.add(m)
        db.commit()
        mid = m.id
    md = client.get(f"/api/models/{mid}/report").text
    assert "No stored evaluation" in md and "Model not calibrated" in md
    js = client.get(f"/api/models/{mid}/report", params={"format": "json"}).json()
    assert js["test_evaluation"] is None and js["calibration"] is None


def _frontend_paths() -> set[str]:
    src = FRONTEND_API.read_text(encoding="utf-8")
    raw = re.findall(r'request<[^>]*>\(\s*[`"]([^`"]+)[`"]', src)
    paths = set()
    for p in raw:
        p = p.split("${query(")[0].split("?")[0]  # drop query-string suffixes
        paths.add(re.sub(r"\$\{[^}]+\}", "{p}", p).rstrip("/"))
    return paths


@pytest.mark.skipif(not FRONTEND_API.is_file(), reason="frontend sources not present")
def test_every_frontend_api_call_exists_in_backend(client):
    """Frontend-backend integration contract: each path in lib/api.ts must be a real route."""
    backend = [re.sub(r"\{[^}]+\}", "{p}", p.removeprefix("/api")) for p in client.app.openapi()["paths"]]
    used = _frontend_paths()
    assert len(used) >= 25
    missing = sorted(u for u in used if u not in backend)
    assert not missing, f"frontend calls unknown endpoints: {missing}"
