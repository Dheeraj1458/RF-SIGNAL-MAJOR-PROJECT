"""Live analysis pipeline (Server-Sent Events)."""

import io
import json

import numpy as np
import pytest


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name:
            events.append((name, data))
    return events


def test_stage_list(client):
    stages = client.get("/api/analysis/stages").json()
    assert [s["label"] for s in stages] == [
        "Upload & Validation", "Signal Preprocessing", "Signal Visualization", "Modulation Classification",
        "Confidence & Uncertainty Analysis", "Reliability Evaluation", "Result Generation & Storage",
    ]


def test_preflight_errors_are_plain_json(client):
    assert client.post("/api/analysis/run", data={"model_id": "999999", "index": "0"}).status_code == 404
    both = client.post("/api/analysis/run", data={"index": "0"},
                       files={"file": ("x.csv", b"1,2\n" * 128, "text/csv")})
    assert both.status_code == 422
    assert client.post("/api/analysis/run", data={}).status_code == 422


# ------------------------------------------------------------------ needs a trained model
@pytest.fixture(scope="module")
def model(client, fixture_pickle):
    pytest.importorskip("tensorflow")
    ds = client.post("/api/datasets", json={"name": "pipeline fixture", "file_path": fixture_pickle.name})
    ds = ds.json() if ds.status_code == 201 else next(d for d in client.get("/api/datasets").json()
                                                       if d["file_path"] == fixture_pickle.name)
    if ds["status"] != "ready":
        client.post(f"/api/datasets/{ds['id']}/ingest")
    sp = client.post(f"/api/datasets/{ds['id']}/splits", json={"seed": 5}).json()
    m = client.post("/api/models/train", json={"dataset_id": ds["id"], "split_id": sp["id"], "epochs": 1, "batch_size": 64}).json()
    m = client.get(f"/api/models/{m['id']}").json()
    assert m["status"] == "trained", m["error_message"]
    return {"model": m, "dataset_id": ds["id"]}


def _npy(arr) -> bytes:
    b = io.BytesIO()
    np.save(b, arr)
    return b.getvalue()


def test_full_upload_run_streams_all_stages(client, model):
    r = client.post("/api/analysis/run", data={"model_id": str(model["model"]["id"])},
                    files={"file": ("sig.npy", _npy(np.random.default_rng(0).standard_normal((2, 128))), "application/octet-stream")})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    ev = parse_sse(r.text)
    assert ev[0][0] == "start" and ev[0][1]["total"] == 7
    stage_ev = [d for n, d in ev if n == "stage"]
    assert [(d["index"], d["status"]) for d in stage_ev] == [(i, s) for i in range(7) for s in ("processing", "completed")]
    progress = [d["progress"] for d in stage_ev]
    assert progress == sorted(progress) and max(progress) < 100       # never 100 before completion
    name, done = ev[-1]
    assert name == "complete" and done["progress"] == 100
    res = done["result"]
    assert len(res["prediction"]["probabilities"]) == 11 and len(res["prediction"]["top_k"]) == 3
    assert res["reliability"]["level"] in {"high", "moderate", "low", "unavailable"}
    assert len(res["analysis"]["i"]) == 128 and res["analysis"]["spectrogram"]["power_db"]
    run = client.get(f"/api/predictions/{res['run_id']}").json()            # persisted in history
    assert run["prediction"]["predicted_class"] == res["prediction"]["predicted_class"]
    assert run["input"]["pipeline"] == "analysis/run"


def test_dataset_sample_run_has_snr_and_truth(client, model):
    r = client.post("/api/analysis/run", data={"model_id": str(model["model"]["id"]), "index": "5"})
    name, done = parse_sse(r.text)[-1]
    assert name == "complete"
    res = done["result"]
    assert res["signal"]["snr_db"] in (-2, 0, 2) and res["ground_truth"]["true_class"]


def test_invalid_upload_fails_at_stage_one(client, model):
    r = client.post("/api/analysis/run", data={"model_id": str(model["model"]["id"])},
                    files={"file": ("bad.csv", b"1,2,3\n", "text/csv")})
    ev = parse_sse(r.text)
    assert [n for n, _ in ev] == ["start", "stage", "stage", "error"]
    assert ev[2][1]["status"] == "failed" and ev[2][1]["index"] == 0
    assert "2 columns" in ev[-1][1]["message"]
    assert not any(n == "complete" for n, _ in ev)


def test_wrong_length_fails_at_preprocessing(client, model):
    r = client.post("/api/analysis/run", data={"model_id": str(model["model"]["id"])},
                    files={"file": ("long.npy", _npy(np.ones((2, 300))), "application/octet-stream")})
    ev = parse_sse(r.text)
    failed = [d for n, d in ev if n == "stage" and d["status"] == "failed"]
    assert failed[0]["key"] == "preprocessing" and "segmentation" in failed[0]["error"]
    ok = client.post("/api/analysis/run", data={"model_id": str(model["model"]["id"]), "segment": "true"},
                     files={"file": ("long.npy", _npy(np.ones((2, 300)) * 0.1), "application/octet-stream")})
    assert parse_sse(ok.text)[-1][0] == "complete"
