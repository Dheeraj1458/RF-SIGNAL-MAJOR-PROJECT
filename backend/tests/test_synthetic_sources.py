"""Synthetic RF generator, dataset generation/combination and the input-signal library."""

import numpy as np
import pytest

from app.data.radioml import RADIOML2016_CLASSES, load_radioml2016
from app.data.synthetic import ChannelConfig, GeneratorConfig, generate_dataset, generate_frames, modulate

CLEAN = ChannelConfig(timing_offset=False, multipath=False, cfo_max=0.0, phase_offset=False)


@pytest.mark.parametrize("cls", RADIOML2016_CLASSES)
def test_every_class_generates_valid_frames(cls):
    f = generate_frames(cls, 50, 10, np.random.default_rng(0), GeneratorConfig())
    assert f.shape == (50, 2, 128) and f.dtype == np.float32 and np.all(np.isfinite(f))


def _spectrum(x):
    return np.fft.fftshift(np.abs(np.fft.fft(x, axis=1)) ** 2, axes=1).mean(0)


def test_modulation_physics():
    rng = np.random.default_rng(1)
    for cls in ("CPFSK", "GFSK", "WBFM"):  # constant-envelope modulations
        assert np.abs(modulate(cls, 100, 128, rng)).std() < 1e-6
    for cls in ("BPSK", "PAM4", "AM-DSB"):  # real-valued before the channel
        assert np.abs(modulate(cls, 100, 128, rng).imag).max() < 1e-9
    assert np.abs(modulate("QAM16", 200, 128, rng)).std() > 0.2  # amplitude carries information
    ssb = _spectrum(modulate("AM-SSB", 300, 128, rng))
    assert ssb[65:].sum() > 10 * ssb[:64].sum()  # upper sideband only
    dsb = _spectrum(modulate("AM-DSB", 300, 128, rng))
    assert dsb[64] / dsb.sum() > 0.5  # carrier present


@pytest.mark.parametrize("snr", [-10, 0, 20])
def test_noise_level_matches_requested_snr(snr):
    f = generate_frames("QPSK", 3000, snr, np.random.default_rng(2), GeneratorConfig())
    total = np.mean(f[:, 0] ** 2 + f[:, 1] ** 2)
    assert total == pytest.approx(1 + 10 ** (-snr / 10), rel=0.03)


def test_dataset_is_reproducible_and_radioml_format(tmp_path):
    cfg = GeneratorConfig(frames_per_cell=5, snrs=[0, 10], seed=3)
    a, b = generate_dataset(cfg), generate_dataset(cfg)
    assert set(a) == {(c, s) for c in RADIOML2016_CLASSES for s in (0, 10)}
    assert all(np.array_equal(a[k], b[k]) for k in a)
    from app.data.synthetic import write_radioml_pickle

    d = load_radioml2016(write_radioml_pickle(a, tmp_path / "x.pkl"))
    assert d.X.shape == (110, 2, 128) and not d.warnings


def test_generate_ingest_combine_api(client):
    body = {"frames_per_cell": 10, "snr_min": 0, "snr_max": 4, "snr_step": 2, "seed": 5}
    a = client.post("/api/datasets/generate", json=body)
    assert a.status_code == 202 and a.json()["status"] == "generating"
    a = client.get(f"/api/datasets/{a.json()['id']}").json()  # background job already ran in TestClient
    assert a["status"] == "registered" and a["file_path"] == f"synthetic_{a['id']}.pkl"
    b = client.get(f"/api/datasets/{client.post('/api/datasets/generate', json={**body, 'seed': 6}).json()['id']}").json()

    assert client.post("/api/datasets/combine", json={"dataset_ids": [a["id"], b["id"]]}).status_code == 409  # not ingested
    for d in (a, b):
        client.post(f"/api/datasets/{d['id']}/ingest")
        assert client.get(f"/api/datasets/{d['id']}").json()["num_samples"] == 11 * 3 * 10
    c = client.post("/api/datasets/combine", json={"dataset_ids": [a["id"], b["id"]], "name": "combo"}).json()
    c = client.get(f"/api/datasets/{c['id']}").json()
    assert c["status"] == "registered" and c["name"] == "combo"
    client.post(f"/api/datasets/{c['id']}/ingest")
    stats = client.get(f"/api/datasets/{c['id']}/statistics").json()
    assert stats["num_frames"] == 660 and stats["class_counts"]["QPSK"] == 60 and stats["exact_duplicate_frames"] == 0

    assert client.post("/api/datasets/generate", json={**body, "snr_max": -5}).status_code == 422
    assert client.post("/api/datasets/generate", json={**body, "frames_per_cell": 2000, "snr_min": -30, "snr_max": 40, "snr_step": 1}).status_code == 422
    assert client.post("/api/datasets/combine", json={"dataset_ids": [a["id"]]}).status_code == 422


def test_input_library(client):
    r = client.post("/api/samples/generate", json={"per_cell": 1, "snrs": [0, 10], "classes": ["BPSK", "WBFM"], "seed": 9})
    assert r.status_code == 201 and r.json()["count"] == 4
    group = r.json()["group"]
    lib = {g["group"]: g for g in client.get("/api/samples").json()}
    assert lib[group]["source"] == "signal generator" and {f["true_class"] for f in lib[group]["files"]} == {"BPSK", "WBFM"}
    f = lib[group]["files"][0]
    content = client.get(f"/api/samples/{group}/{f['file']}").content
    from app.data.uploads import parse_signal_file

    assert parse_signal_file(f["file"], content).iq.shape == (2, 128)
    assert client.get(f"/api/samples/{group}/..%5C..%5Cetc.npy").status_code in (400, 404)
    assert client.get(f"/api/samples/../{f['file']}").status_code in (400, 404)
    assert client.get(f"/api/samples/{group}/manifest.csv").status_code == 200  # csv allowed, inside the group
    assert client.post("/api/samples/generate", json={"classes": ["OOK"]}).status_code == 422


def test_analysis_requires_selected_model(client):
    r = client.post("/api/analysis/run", files={"file": ("x.csv", b"1,2\n" * 128, "text/csv")})
    assert r.status_code == 422
