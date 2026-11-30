"""Dataset download/extraction/setup scripts and test-sample compatibility (offline)."""

import csv
import io
import shutil
import tarfile

import numpy as np
import pytest

from scripts import download_radioml


def _tar_bz2(path, members: dict[str, bytes]):
    with tarfile.open(path, "w:bz2") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_extract_only_expected_member_and_no_traversal(tmp_path):
    arch = tmp_path / "a.tar.bz2"
    out = tmp_path / "out"
    out.mkdir()
    _tar_bz2(arch, {
        "../evil.pkl": b"x",
        "/abs/evil2.pkl": b"x",
        "RML2016.10a/RML2016.10a_dict.pkl": b"PAYLOAD",
        "RML2016.10a/other.txt": b"y",
    })
    target = download_radioml.extract_member(arch, out)
    assert target == out / "RML2016.10a_dict.pkl" and target.read_bytes() == b"PAYLOAD"
    assert sorted(p.name for p in out.iterdir()) == ["RML2016.10a_dict.pkl"]
    assert not (tmp_path / "evil.pkl").exists()


def test_extract_missing_member(tmp_path):
    arch = tmp_path / "a.tar.bz2"
    _tar_bz2(arch, {"readme.txt": b"no dataset"})
    with pytest.raises(FileNotFoundError):
        download_radioml.extract_member(arch, tmp_path)


def test_download_detects_registration_page(tmp_path, monkeypatch):
    class FakeResp(io.BytesIO):
        headers = {"Content-Type": "text/html; charset=utf-8", "Content-Length": "20"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(download_radioml.urllib.request, "urlopen", lambda *a, **k: FakeResp(b"<html>form</html>"))
    with pytest.raises(download_radioml.GatedDownloadError, match="download form"):
        download_radioml.download("https://example.test/x.tar.bz2", tmp_path / "x.tar.bz2")
    assert not (tmp_path / "x.tar.bz2").exists()


def test_download_rejects_non_http(tmp_path):
    with pytest.raises(ValueError):
        download_radioml.download("file:///etc/passwd", tmp_path / "x")


def test_sha256_mismatch_refuses_extraction(tmp_path):
    arch = tmp_path / "a.tar.bz2"
    _tar_bz2(arch, {"RML2016.10a_dict.pkl": b"x"})
    rc = download_radioml.main(["--archive", str(arch), "--dest", str(tmp_path / "d"), "--sha256", "00" * 32, "--no-verify"])
    assert rc == 2 and not (tmp_path / "d" / "RML2016.10a_dict.pkl").exists()


def test_setup_dataset_and_sample_compatibility(client, fixture_pickle, tmp_path):
    """Full fresh-install flow on the test fixture: archive -> extract -> ingest -> split -> samples."""
    from app.core.config import get_settings
    from app.data.uploads import parse_signal_file
    from app.ml.preprocessing import PreprocessingConfig, frames_from_signal, prepare_batch
    from scripts import setup_dataset

    settings = get_settings()
    arch = tmp_path / "RML2016.10a.tar.bz2"
    _tar_bz2(arch, {"RML2016.10a_dict.pkl": fixture_pickle.read_bytes()})
    shutil.rmtree(settings.samples_dir, ignore_errors=True)

    assert setup_dataset.main(["--archive", str(arch), "--per-cell", "1"]) == 0
    manifest = list(csv.DictReader(open(settings.samples_dir / "manifest.csv", encoding="utf-8")))
    # fixture SNRs are -2/0/2 -> lowest, middle, highest = all three; 11 classes x 3 SNRs x 1 frame
    assert len(manifest) == 33
    assert {r["true_class"] for r in manifest} == set(download_radioml.MEMBER_NAME and
                                                     ["8PSK", "AM-DSB", "AM-SSB", "BPSK", "CPFSK", "GFSK",
                                                      "PAM4", "QAM16", "QAM64", "QPSK", "WBFM"])
    assert {r["snr_db"] for r in manifest} == {"-2", "0", "2"}
    assert all(r["source_subset"].startswith("test") for r in manifest)

    from app.data.store import load_processed
    from app.db.session import SessionLocal
    from app.models import Dataset

    with SessionLocal() as db:
        ds = db.query(Dataset).filter(Dataset.file_path == "RML2016.10a_dict.pkl").one()
    data = load_processed(ds.id)
    cfg = PreprocessingConfig()
    for r in manifest:
        for name in (r["file_npy"], r["file_csv"]):
            parsed = parse_signal_file(name, (settings.samples_dir / name).read_bytes())  # API validator
            frames, info = frames_from_signal(parsed.iq, cfg)                          # model contract
            assert info["n_windows"] == 1 and prepare_batch(frames, cfg).shape == (1, 128, 2)
            # exact copy of the real dataset frame (csv to 8 significant digits)
            np.testing.assert_allclose(parsed.iq, data.X[int(r["dataset_index"])], rtol=1e-6, atol=1e-9)
            assert data.classes[int(data.labels[int(r["dataset_index"])])] == r["true_class"]

    # idempotent: a second run reuses the dataset and split
    assert setup_dataset.main(["--skip-download", "--per-cell", "1"]) == 0
