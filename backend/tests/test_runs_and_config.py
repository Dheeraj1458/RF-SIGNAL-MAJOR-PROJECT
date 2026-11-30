"""Run history (persistence, search/filter/sort/paging, single-run downloads) and configuration."""

import csv
import io
import json

import pytest

from app.core.config import Settings


@pytest.fixture(scope="module")
def runs(client):
    """Six runs with known values, inserted through the real recording function."""
    from app.db.session import SessionLocal
    from app.models import ModelRecord
    from app.services.history import record_prediction

    classes = ["8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK", "PAM4", "QAM16", "QAM64", "QPSK", "WBFM"]
    specs = [  # (predicted, confidence, level, source, snr)
        ("QPSK", 0.91, "high", "dataset", 18),
        ("QPSK", 0.48, "low", "dataset", -10),
        ("BPSK", 0.75, "moderate", "upload", None),
        ("QAM16", 0.66, "moderate", "dataset", 0),
        ("WBFM", 0.30, "low", "upload", None),
        ("8PSK", 0.83, "unavailable", "dataset", 10),
    ]
    ids = []
    with SessionLocal() as db:
        m = ModelRecord(name="runs-test-model", architecture="test", status="untrained")
        db.add(m)
        db.commit()
        for i, (cls, conf, level, source, snr) in enumerate(specs):
            probs = [{"class": c, "probability": (conf if c == cls else (1 - conf) / 10)} for c in classes]
            top = sorted(probs, key=lambda p: -p["probability"])[:3]
            pred = {"predicted_class": cls, "top_k": [{"rank": k + 1, **t} for k, t in enumerate(top)], "probabilities": probs}
            rel = {"raw_confidence": conf, "calibrated_confidence": None if level == "unavailable" else conf - 0.05,
                   "entropy_normalized": 1 - conf, "margin": conf / 2, "level": level, "calibration_id": None,
                   "warning": "The model is uncertain about this signal." if level == "low" else None, "mc_dropout": None,
                   "calibrated_probabilities": None}
            meta = ({"dataset_id": 1, "sample_index": 100 + i, "snr_db": snr, "true_class": cls, "correct": True}
                    if source == "dataset" else {"filename": f"capture_{i}.npy"})
            row = record_prediction(db, m, source, pred, rel, input_info={"layout": "real (2, N)", "n_samples": 128},
                                    n_samples=128, n_windows=1, **meta)
            ids.append(row.id)
        model_id = m.id
    return {"ids": ids, "model_id": model_id}


def _page(client, **params):
    r = client.get("/api/predictions", params=params)
    assert r.status_code == 200, r.text
    return r.json()


def test_run_detail_and_missing_ids(client, runs):
    rid = runs["ids"][0]
    d = client.get(f"/api/predictions/{rid}").json()
    assert d["run_id"] == rid and d["run_label"] == f"RUN-{rid:06d}"
    assert d["prediction"]["predicted_class"] == "QPSK" and len(d["prediction"]["probabilities"]) == 11
    assert len(d["prediction"]["top3"]) == 3 and d["reliability"]["level"] == "high"
    assert d["input"]["snr_db"] == 18 and d["uncertainty"]["entropy_normalized"] == pytest.approx(0.09)
    assert client.get("/api/predictions/999999999").status_code == 404
    for bad in ("abc", "0", "-1", "1.5", "99999999999999999999999"):
        assert client.get(f"/api/predictions/{bad}").status_code == 422, bad
        assert client.get(f"/api/predictions/{bad}/download").status_code == 422, bad
    assert client.get("/api/predictions/999999999/download").status_code == 404


def test_single_run_json_download_contains_only_that_run(client, runs):
    rid = runs["ids"][2]
    r = client.get(f"/api/predictions/{rid}/download", params={"format": "json"})
    assert r.status_code == 200 and f'run_{rid:06d}.json' in r.headers["content-disposition"]
    body = r.json()
    assert body["run_id"] == rid and body["input"]["filename"] == "capture_2.npy"
    text = json.dumps(body)
    for other in runs["ids"]:
        if other != rid:
            assert f'"run_id": {other}' not in text


def test_single_run_csv_download(client, runs):
    rid = runs["ids"][1]
    r = client.get(f"/api/predictions/{rid}/download", params={"format": "csv"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    rows = dict(list(csv.reader(io.StringIO(r.text)))[1:])
    assert rows["run_id"] == str(rid) and rows["prediction.predicted_class"] == "QPSK"
    assert rows["reliability.level"] == "low" and "uncertain" in rows["reliability.warning"]
    assert rows["input.snr_db"] == "-10"
    assert sum(1 for k in rows if k.startswith("prediction.probabilities.")) == 11
    assert client.get(f"/api/predictions/{rid}/download", params={"format": "xml"}).status_code == 422


def test_search_filter_sort_paginate(client, runs):
    mid = runs["model_id"]
    assert _page(client, model_id=mid)["total"] == 6
    assert _page(client, model_id=mid, modulation="QPSK")["total"] == 2
    assert _page(client, model_id=mid, level="moderate")["total"] == 2
    assert _page(client, model_id=mid, modulation="QPSK", level="low")["total"] == 1
    assert _page(client, model_id=mid, source="upload")["total"] == 2
    assert _page(client, model_id=mid, q="capture_4")["items"][0]["predicted_class"] == "WBFM"
    assert _page(client, model_id=mid, q="qam16")["total"] == 1  # case-insensitive
    assert _page(client, model_id=mid, q=f"RUN-{runs['ids'][3]:06d}")["items"][0]["id"] == runs["ids"][3]
    assert _page(client, model_id=mid, q="100%_")["total"] == 0  # LIKE wildcards are escaped
    conf_desc = [i["confidence"] for i in _page(client, model_id=mid, sort="confidence", order="desc")["items"]]
    assert conf_desc == sorted(conf_desc, reverse=True)
    conf_asc = [i["confidence"] for i in _page(client, model_id=mid, sort="confidence", order="asc")["items"]]
    assert conf_asc == sorted(conf_asc)
    newest = _page(client, model_id=mid, sort="date", order="desc")["items"][0]["id"]
    assert newest == max(runs["ids"])
    p1 = _page(client, model_id=mid, limit=4, offset=0)
    p2 = _page(client, model_id=mid, limit=4, offset=4)
    assert p1["total"] == p2["total"] == 6 and len(p1["items"]) == 4 and len(p2["items"]) == 2
    assert not {i["id"] for i in p1["items"]} & {i["id"] for i in p2["items"]}
    assert client.get("/api/predictions", params={"sort": "bogus"}).status_code == 422
    assert client.get("/api/predictions", params={"level": "bogus"}).status_code == 422


def test_history_persists_across_restart(runs):
    """A fresh engine/session on the same SQLite file (= application restart) sees the runs."""
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import Session

    from app.core.config import get_settings
    from app.models import PredictionRecord

    engine = create_engine(get_settings().database_url)
    try:
        with Session(engine) as s:
            found = set(s.scalars(select(PredictionRecord.id).where(PredictionRecord.id.in_(runs["ids"]))))
        assert found == set(runs["ids"])
    finally:
        engine.dispose()


def test_env_file_loading(tmp_path, monkeypatch):
    # Real environment variables take precedence over .env; clear the ones conftest sets.
    for key in ("UPLOAD_DIR", "SAMPLES_DIR", "RATE_LIMIT_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "APP_ENV=development\nHOST=0.0.0.0\nPORT=9100\nMAX_UPLOAD_BYTES=2097152\nUPLOAD_DIR=./tmp_up\n"
        "CORS_ORIGINS=http://a.test:3000, http://b.test\nCORS_ALLOW_LOCALHOST_ANY_PORT=false\n"
        "RATE_LIMIT_INFERENCE_PER_MINUTE=7\nAPI_KEY=\n",
        encoding="utf-8",
    )
    s = Settings(_env_file=env)
    assert (s.host, s.port, s.max_upload_bytes) == ("0.0.0.0", 9100, 2 * 1024 * 1024)
    assert s.upload_body_limit == 3 * 1024 * 1024 and s.upload_dir.name == "tmp_up" and s.upload_dir.is_absolute()
    assert s.cors_origins == ["http://a.test:3000", "http://b.test"] and s.cors_origin_regex is None
    assert s.rate_limit_inference_per_minute == 7 and s.api_key is None


def test_repo_env_example_loads():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / ".env.example"
    s = Settings(_env_file=example)
    assert s.port == 8000 and s.max_upload_bytes == 5 * 1024 * 1024 and s.cors_origin_regex is not None


@pytest.mark.parametrize("origin, allowed", [
    ("http://localhost:5173", True),
    ("http://localhost:3000", True),       # any localhost port in development
    ("http://127.0.0.1:4173", True),
    ("http://localhost.evil.com", False),
    ("https://evil.example", False),
    ("http://192.168.1.20:5173", False),   # LAN origins must be listed in CORS_ORIGINS
])
def test_cors_localhost_ports_in_development(client, origin, allowed):
    r = client.options("/api/health", headers={"Origin": origin, "Access-Control-Request-Method": "GET"})
    assert (r.headers.get("access-control-allow-origin") == origin) is allowed


def test_production_disables_any_port_cors():
    s = Settings(app_env="production", api_key="x" * 32, cors_allow_localhost_any_port=True)
    assert s.cors_origin_regex is None


def test_upload_limit_comes_from_settings():
    from app.core.config import get_settings
    from app.data import uploads

    assert uploads.MAX_BYTES == get_settings().max_upload_bytes == uploads.FORMAT_SPEC["max_bytes"]
