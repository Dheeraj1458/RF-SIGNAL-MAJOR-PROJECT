import io

import numpy as np


def test_full_dataset_pipeline(client, fixture_pickle):
    files = client.get("/api/datasets/files").json()
    assert any(f["name"] == fixture_pickle.name and not f["registered"] for f in files)

    # Paths outside DATASET_DIR are refused
    bad = client.post("/api/datasets", json={"name": "escape", "file_path": "../../etc/passwd"})
    assert bad.status_code == 400

    ds = client.post("/api/datasets", json={"name": "RML fixture", "file_path": fixture_pickle.name}).json()
    assert ds["file_format"] == "pkl" and ds["status"] == "registered"
    assert client.get(f"/api/datasets/{ds['id']}/statistics").status_code == 409

    # TestClient runs background tasks before returning
    res = client.post(f"/api/datasets/{ds['id']}/ingest")
    assert res.status_code == 202
    ds = client.get(f"/api/datasets/{ds['id']}").json()
    assert ds["status"] == "ready", ds["error_message"]
    assert ds["num_samples"] == 660 and ds["num_classes"] == 11 and ds["sample_length"] == 128
    assert ds["snr_min_db"] == -2 and ds["snr_max_db"] == 2

    stats = client.get(f"/api/datasets/{ds['id']}/statistics").json()
    assert stats["class_counts"]["QPSK"] == 60 and len(stats["file"]["sha256"]) == 64

    # Sample selection
    sel = client.get(f"/api/datasets/{ds['id']}/samples", params={"modulation": "QPSK", "snr_db": 0}).json()
    assert sel["total"] == 20 and all(i["modulation"] == "QPSK" and i["snr_db"] == 0 for i in sel["items"])
    idx = sel["items"][0]["index"]
    a = client.get(f"/api/datasets/{ds['id']}/samples/{idx}", params={"normalization": "unit_energy"}).json()
    assert a["modulation"] == "QPSK" and len(a["analysis"]["i"]) == 128
    assert client.get(f"/api/datasets/{ds['id']}/samples/99999").status_code == 404

    # Splits
    assert client.post(f"/api/datasets/{ds['id']}/splits", json={"train_ratio": 0.8, "val_ratio": 0.2, "test_ratio": 0.2}).status_code == 422
    sp = client.post(f"/api/datasets/{ds['id']}/splits", json={"seed": 3}).json()
    assert sp["train_count"] + sp["val_count"] + sp["test_count"] == 660
    assert sp["leakage_report"]["passed"] is True
    assert sp["normalization_stats"]["fitted_on"] == "train"
    test_sel = client.get(
        f"/api/datasets/{ds['id']}/samples", params={"split_id": sp["id"], "subset": "test", "limit": 500}
    ).json()
    assert test_sel["total"] == sp["test_count"]

    # Deleting removes the record and the processed cache; raw file stays
    assert client.delete(f"/api/datasets/{ds['id']}").status_code == 204
    assert fixture_pickle.exists()
    assert client.get(f"/api/datasets/{ds['id']}/splits").status_code == 404


def test_ingest_reports_errors(client, tmp_path):
    from app.core.config import get_settings

    bad = get_settings().dataset_dir / "broken.pkl"
    bad.write_bytes(b"not a pickle")
    ds = client.post("/api/datasets", json={"name": "broken", "file_path": "broken.pkl"}).json()
    client.post(f"/api/datasets/{ds['id']}/ingest")
    ds = client.get(f"/api/datasets/{ds['id']}").json()
    assert ds["status"] == "error" and ds["error_message"]


def test_upload_endpoints(client):
    spec = client.get("/api/signals/format").json()
    assert ".npy" in spec["extensions"] and spec["min_samples"] == 16

    buf = io.BytesIO()
    np.save(buf, np.exp(2j * np.pi * 0.1 * np.arange(256)))
    res = client.post(
        "/api/signals/analyze",
        files={"file": ("tone.npy", buf.getvalue(), "application/octet-stream")},
        data={"normalization": "max_abs"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["layout"] == "complex (N,)" and body["analysis"]["length"] == 256

    bad = client.post("/api/signals/analyze", files={"file": ("x.csv", b"a,b,c\n", "text/csv")})
    assert bad.status_code == 422 and "2 columns" in bad.json()["detail"]


def test_evaluations_empty(client):
    assert client.get("/api/evaluations").json() == []
