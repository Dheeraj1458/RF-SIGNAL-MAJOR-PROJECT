"""Full dataset pipeline: upload -> Run Pipeline -> results in every tab (needs TensorFlow).

The fixture is noise with the RadioML structure, so metrics are chance-level; the tests
check that each stage really ran and its results were stored, never the accuracy.
"""

import json

import pytest


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        if name:
            out.append((name, data))
    return out


@pytest.fixture(scope="module")
def completed_run(client, fixture_pickle):
    pytest.importorskip("tensorflow")
    ds = client.post("/api/datasets/upload", params={"filename": "pipeline_input.pkl"},
                     content=fixture_pickle.read_bytes()).json()
    r = client.post("/api/pipeline/runs", json={
        "dataset_id": ds["id"],
        "overrides": {"epochs": 2, "batch_size": 64, "calibration_mc_passes": 4, "calibration_mc_samples": 30,
                      "export_samples_per_cell": 1},
    })
    assert r.status_code == 202, r.text
    run = client.get(f"/api/pipeline/runs/{r.json()['id']}").json()  # background task already executed
    return ds, run


def test_all_seven_stages_completed(completed_run):
    _, run = completed_run
    assert run["status"] == "completed", run["error_message"]
    assert run["progress"] == 100
    assert [s["status"] for s in run["stages"]] == ["completed"] * 7
    assert [s["key"] for s in run["stages"]] == ["upload", "ingestion", "split", "training", "evaluation",
                                                  "calibration", "results"]
    assert all(s["duration_ms"] >= 0 for s in run["stages"])
    assert run["config"]["epochs"] == 2


def test_results_reach_every_tab(client, completed_run):
    ds, run = completed_run
    s = run["summary"]
    assert client.get(f"/api/datasets/{ds['id']}").json()["status"] == "ready"           # Dataset Explorer
    assert client.get(f"/api/datasets/{ds['id']}/statistics").json()["num_frames"] == 660
    split = next(x for x in client.get(f"/api/datasets/{ds['id']}/splits").json() if x["id"] == s["split_id"])
    assert split["leakage_report"]["passed"]
    model = client.get(f"/api/models/{s['model_id']}").json()                               # Model Evaluation
    assert model["status"] == "trained" and model["split_id"] == s["split_id"]
    ev = client.get(f"/api/models/{s['model_id']}/evaluation").json()
    assert ev["metrics"]["accuracy"] == pytest.approx(s["test_accuracy"])
    cal = client.get(f"/api/reliability/models/{s['model_id']}/calibration").json()        # Reliability Analyzer
    assert cal["id"] == s["calibration_id"] and cal["metrics"]["mc_dropout"]["passes"] == 4
    assert s["samples_exported"] == 33  # 11 classes x 3 SNRs x 1 real test frame
    snr = client.get("/api/snr-analysis", params={"model_id": s["model_id"]}).json()       # Overview
    assert len(snr["snr"]) == 3


def test_event_stream_of_finished_run(client, completed_run):
    _, run = completed_run
    ev = _events(client.get(f"/api/pipeline/runs/{run['id']}/events").text)
    assert ev[0][0] == "snapshot" and ev[0][1]["status"] == "completed"
    assert ev[-1] == ("end", {"status": "completed"})


def test_invalid_dataset_fails_at_ingestion(client):
    pytest.importorskip("tensorflow")
    import pickle

    bad = pickle.dumps({("OOK", 0): [1, 2, 3]}, protocol=2)  # valid pickle, not RadioML
    ds = client.post("/api/datasets/upload", params={"filename": "not_radioml.pkl"}, content=bad).json()
    r = client.post("/api/pipeline/runs", json={"dataset_id": ds["id"]})
    run = client.get(f"/api/pipeline/runs/{r.json()['id']}").json()
    assert run["status"] == "failed" and run["progress"] < 100
    st = {s["key"]: s["status"] for s in run["stages"]}
    assert st["upload"] == "completed" and st["ingestion"] == "failed" and st["split"] == "pending"
    assert "Unknown modulation" in run["error_message"] or "Expected" in run["error_message"]
