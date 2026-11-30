"""End-to-end training + prediction through the API. Skipped when TensorFlow is absent.

The fixture data is random noise, so the model can't learn anything meaningful.
These tests check the pipeline (training, checkpointing, artifacts, evaluation
storage, prediction endpoints), never accuracy.
"""

import io

import numpy as np
import pytest

pytest.importorskip("tensorflow")


@pytest.fixture(scope="module")
def trained(client, fixture_pickle):
    ds = client.post("/api/datasets", json={"name": "ML fixture", "file_path": fixture_pickle.name}).json()
    client.post(f"/api/datasets/{ds['id']}/ingest")
    sp = client.post(f"/api/datasets/{ds['id']}/splits", json={"seed": 0}).json()
    res = client.post(
        "/api/models/train",
        json={"dataset_id": ds["id"], "split_id": sp["id"], "epochs": 2, "batch_size": 64, "patience": 2},
    )
    assert res.status_code == 202, res.text
    model = client.get(f"/api/models/{res.json()['id']}").json()  # background task already ran
    return ds, sp, model


def test_training_completes_and_stores_results(trained):
    from app.ml import artifacts

    _, _, model = trained
    assert model["status"] == "trained", model["error_message"]
    assert len(model["history"]["loss"]) == 2 and "val_accuracy" in model["history"]
    assert model["summary"]["epochs_run"] == 2 and model["input_length"] == 128
    d = artifacts.model_dir(model["id"])
    for f in ("model.keras", "checkpoint_best.keras", "labels.json", "preprocessing.json", "history.json", "test_predictions.npz"):
        assert (d / f).is_file(), f


def test_evaluation_endpoint(client, trained):
    _, sp, model = trained
    ev = client.get(f"/api/models/{model['id']}/evaluation").json()
    m = ev["metrics"]
    assert ev["subset"] == "test" and m["num_samples"] == sp["test_count"]
    assert len(m["confusion_matrix"]) == 11 and sum(map(sum, m["confusion_matrix"])) == sp["test_count"]
    assert m["accuracy"] == pytest.approx(model["summary"]["test_accuracy"])


def test_predict_sample(client, trained):
    ds, sp, model = trained
    test_idx = client.get(
        f"/api/datasets/{ds['id']}/samples", params={"split_id": sp["id"], "subset": "test", "limit": 1}
    ).json()["items"][0]["index"]
    r = client.post(f"/api/models/{model['id']}/predict/sample", json={"index": test_idx}).json()
    assert r["split_subset"] == "test" and r["warning"] is None
    p = r["prediction"]
    assert len(p["top_k"]) == 3 and len(p["probabilities"]) == 11
    assert sum(x["probability"] for x in p["probabilities"]) == pytest.approx(1.0, abs=1e-4)
    assert p["top_k"][0]["class"] == p["predicted_class"]


def test_predict_upload_compatibility(client, trained):
    _, _, model = trained
    url = f"/api/models/{model['id']}/predict/upload"

    def npy(arr):
        b = io.BytesIO()
        np.save(b, arr)
        return b.getvalue()

    ok = client.post(url, files={"file": ("f.npy", npy(np.random.randn(2, 128)), "application/octet-stream")})
    assert ok.status_code == 200, ok.text
    assert ok.json()["n_windows"] == 1

    long = npy(np.random.randn(2, 300))
    refused = client.post(url, files={"file": ("f.npy", long, "application/octet-stream")})
    assert refused.status_code == 422 and "segmentation" in refused.json()["detail"]
    seg = client.post(url, files={"file": ("f.npy", long, "application/octet-stream")}, data={"segment": "true"}).json()
    assert seg["n_windows"] == 2 and seg["discarded_samples"] == 44 and len(seg["windows"]) == 2

    short = client.post(url, files={"file": ("f.npy", npy(np.random.randn(2, 64)), "application/octet-stream")})
    assert short.status_code == 422


# ------------------------------------------------------------------ Stage 4: reliability
def test_prediction_without_calibration_is_unavailable(client, trained):
    _, _, model = trained
    r = client.post(f"/api/models/{model['id']}/predict/sample", json={"index": 0}).json()
    assert r["reliability"]["level"] == "unavailable" and r["reliability"]["calibrated"] is False


def test_calibration_run(client, trained):
    _, sp, model = trained
    assert client.get(f"/api/reliability/models/{model['id']}/calibration").status_code == 404
    res = client.post(
        f"/api/reliability/models/{model['id']}/calibrate",
        json={"mc_passes": 5, "mc_samples": 40, "min_count": 5},
    )
    assert res.status_code == 201, res.text
    cal = res.json()
    m = cal["metrics"]
    assert cal["temperature"] > 0
    assert m["val"]["before"]["n"] == sp["val_count"] and m["test"]["after"]["n"] == sp["test_count"]
    # temperature scaling never changes the argmax -> accuracy identical
    assert m["test"]["before"]["accuracy"] == m["test"]["after"]["accuracy"]
    assert m["val"]["after"]["nll"] <= m["val"]["before"]["nll"] + 1e-9  # fitted to minimise val NLL
    assert sum(v["count"] for v in m["analysis"]["by_level"].values()) == sp["test_count"]
    assert m["mc_dropout"]["n"] == 40 and m["mc_dropout"]["passes"] == 5
    assert cal["thresholds"]["selected_on"].startswith("validation")


def test_prediction_with_calibration_and_mc(client, trained):
    _, _, model = trained
    r = client.post(f"/api/models/{model['id']}/predict/sample", json={"index": 1, "mc_passes": 8}).json()
    rel = r["reliability"]
    assert rel["calibrated"] and rel["level"] in {"high", "moderate", "low"}
    assert abs(sum(rel["calibrated_probabilities"]) - 1) < 1e-6
    assert rel["mc_dropout"]["passes"] == 8 and rel["mc_dropout"]["predicted_class_std"] > 0  # dropout active
    assert client.post(f"/api/models/{model['id']}/predict/sample", json={"index": 1, "mc_passes": 1}).status_code == 422


def test_mc_model_keeps_batchnorm_in_inference_mode(trained):
    import numpy as np

    from app.ml.predictor import get_predictor
    from app.ml.preprocessing import prepare_batch

    _, _, model = trained
    p = get_predictor(model["id"])
    x = prepare_batch(np.random.default_rng(0).standard_normal((4, 2, 128)), p.preprocessing)
    bn_model = p.mc_model.get_layer("bn1")
    ref = p.model.get_layer("bn1")
    for a, b in zip(bn_model.get_weights(), ref.get_weights()):
        np.testing.assert_array_equal(a, b)
    p.mc_model.predict(x, verbose=0)  # running stats must not move
    for a, b in zip(bn_model.get_weights(), ref.get_weights()):
        np.testing.assert_array_equal(a, b)


def test_assess_endpoint(client, trained):
    _, _, model = trained
    probs = [1 / 11] * 11
    r = client.post(f"/api/reliability/models/{model['id']}/assess", json={"probabilities": probs}).json()
    assert r["level"] == "low"
    bad = client.post(f"/api/reliability/models/{model['id']}/assess", json={"probabilities": [0.5, 0.6]})
    assert bad.status_code == 422


# ------------------------------------------------------------------ Stage 5: demo endpoints + history
def test_demo_predict_json_and_multipart(client, trained):
    import io

    import numpy as np

    _, _, model = trained
    before = client.get("/api/predictions", params={"model_id": model["id"]}).json()["total"]
    r = client.post("/api/predict", json={"model_id": model["id"], "index": 3})
    assert r.status_code == 200 and r.json()["source"] == "dataset" and r.json()["history_id"]
    buf = io.BytesIO()
    np.save(buf, np.random.default_rng(0).standard_normal((2, 128)))
    u = client.post("/api/predict", files={"file": ("../evil<>.npy", buf.getvalue(), "application/octet-stream")},
                    data={"model_id": str(model["id"])})
    assert u.status_code == 200, u.text
    assert u.json()["filename"] == "evil__.npy"  # sanitised, path stripped
    assert len(u.json()["prediction"]["probabilities"]) == 11
    hist = client.get("/api/predictions", params={"model_id": model["id"]}).json()
    assert hist["total"] == before + 2
    latest = hist["items"][0]
    assert latest["source"] == "upload" and latest["reliability_level"] in {"high", "moderate", "low", "unavailable"}
    assert 0 <= latest["confidence"] <= 1 and latest["n_samples"] == 128


def test_demo_metrics_endpoints(client, trained):
    _, sp, model = trained
    mm = client.get("/api/model-metrics", params={"model_id": model["id"]}).json()
    assert mm["available"] and mm["test_evaluation"]["num_samples"] == sp["test_count"]
    rm = client.get("/api/reliability-metrics", params={"model_id": model["id"]}).json()
    assert rm["calibrated"] is True and rm["calibration"]["temperature"] > 0  # calibrated in test_calibration_run
    snr = client.get("/api/snr-analysis", params={"model_id": model["id"]}).json()
    assert [s["snr_db"] for s in snr["snr"]] == [-2, 0, 2]
    assert all("mean_calibrated_confidence" in s for s in snr["snr"])
    assert client.get("/api/model-metrics").status_code == 200  # default = latest trained


def test_report_export(client, trained):
    _, _, model = trained
    md = client.get(f"/api/models/{model['id']}/report")
    assert md.status_code == 200 and "attachment" in md.headers["content-disposition"]
    assert "## Test-split performance" in md.text and "Temperature T =" in md.text
    js = client.get(f"/api/models/{model['id']}/report", params={"format": "json"}).json()
    assert js["test_evaluation"]["accuracy"] == pytest.approx(model["summary"]["test_accuracy"])
    assert js["prediction_history"]["total"] >= 1


# ------------------------------------------------------------------ prepared samples -> run download
def test_prepared_sample_upload_and_run_download(client, trained, tmp_path):
    import csv as _csv
    import io as _io

    from scripts.prepare_samples import export_samples

    ds, sp, model = trained
    rows = export_samples(ds["id"], tmp_path, split_id=sp["id"], per_cell=1)
    assert {r["true_class"] for r in rows} and all(r["source_subset"].startswith("test") for r in rows)
    sample = rows[0]
    r = client.post(
        "/api/predict",
        files={"file": (sample["file_npy"], (tmp_path / sample["file_npy"]).read_bytes(), "application/octet-stream")},
        data={"model_id": str(model["id"])},
    )
    assert r.status_code == 200, r.text
    run_id = r.json()["history_id"]
    detail = client.get(f"/api/predictions/{run_id}").json()
    assert detail["prediction"]["predicted_class"] == r.json()["prediction"]["predicted_class"]
    assert len(detail["prediction"]["probabilities"]) == 11
    assert detail["reliability"]["calibrated"] is True and len(detail["prediction"]["calibrated_probabilities"]) == 11
    assert detail["input"]["filename"] == sample["file_npy"] and detail["input"]["layout"] == "real (2, N)"
    assert detail["model"]["stored_test_evaluation"]["test_accuracy"] == pytest.approx(model["summary"]["test_accuracy"])
    js = client.get(f"/api/predictions/{run_id}/download").json()
    assert js == detail
    rows_csv = dict(list(_csv.reader(_io.StringIO(client.get(f"/api/predictions/{run_id}/download",
                                                              params={"format": "csv"}).text)))[1:])
    assert rows_csv["run_id"] == str(run_id)
    assert sum(1 for k in rows_csv if k.startswith("prediction.calibrated_probabilities.")) == 11
