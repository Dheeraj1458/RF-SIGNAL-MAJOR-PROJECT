import io
import os
import pickle

import numpy as np
import pytest

from app.data.radioml import RADIOML2016_CLASSES, DatasetFormatError, load_radioml2016
from app.data.splits import leakage_report, make_splits
from app.data.statistics import compute_statistics
from app.data.uploads import SignalFormatError, parse_signal_file
from app.dsp import (
    ChannelStandardizer,
    analyze_frame,
    from_complex,
    normalize_batch,
    power_spectral_density,
    spectrogram,
    to_complex,
)
from tests.conftest import FIXTURE_FRAMES, FIXTURE_LEN, FIXTURE_SNRS


# ------------------------------------------------------------------ loader
def test_loader_structure(fixture_pickle):
    d = load_radioml2016(fixture_pickle)
    n = len(RADIOML2016_CLASSES) * len(FIXTURE_SNRS) * FIXTURE_FRAMES
    assert d.X.shape == (n, 2, FIXTURE_LEN) and d.X.dtype == np.float32
    assert d.labels.shape == d.snrs.shape == (n,)
    assert d.classes == list(RADIOML2016_CLASSES)
    assert d.structure["num_keys"] == 33 and d.structure["frames_per_key"] == {"min": 20, "max": 20}
    # Sorted by (class, snr) and each label/SNR matches the source key
    raw = pickle.load(open(fixture_pickle, "rb"))
    first = raw[("8PSK", -2)]
    np.testing.assert_array_equal(d.X[:FIXTURE_FRAMES], first)
    assert set(d.snrs[:FIXTURE_FRAMES]) == {-2} and set(d.labels[:FIXTURE_FRAMES]) == {0}


def test_safe_unpickler_blocks_code_execution(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    p = tmp_path / "evil.pkl"
    p.write_bytes(pickle.dumps(Evil(), protocol=2))
    with pytest.raises(DatasetFormatError, match="Blocked unsafe pickle global"):
        load_radioml2016(p)


def test_loader_rejects_unknown_class(tmp_path):
    p = tmp_path / "bad.pkl"
    p.write_bytes(pickle.dumps({("OOK", 0): np.zeros((2, 2, 8), np.float32)}, protocol=2))
    with pytest.raises(DatasetFormatError, match="Unknown modulation"):
        load_radioml2016(p)


def test_loader_rejects_bad_shape(tmp_path):
    p = tmp_path / "bad.pkl"
    p.write_bytes(pickle.dumps({("BPSK", 0): np.zeros((2, 3, 8), np.float32)}, protocol=2))
    with pytest.raises(DatasetFormatError, match=r"\(n, 2, L\)"):
        load_radioml2016(p)


def test_statistics_counts(fixture_pickle):
    s = compute_statistics(load_radioml2016(fixture_pickle))
    assert s["num_frames"] == 660 and s["frame_length"] == 128
    assert s["snr_values_db"] == [-2, 0, 2] and s["snr_step_db"] == 2
    assert all(v == 60 for v in s["class_counts"].values())
    assert all(v == 220 for v in s["snr_counts"].values())
    assert np.array(s["counts_matrix"]).sum() == 660
    assert s["exact_duplicate_frames"] == 0
    assert "sample rate" in s["not_in_file"]


# ------------------------------------------------------------------ splits
def _labels_snrs():
    labels = np.repeat(np.arange(11), 60).astype(np.int16)
    snrs = np.tile(np.repeat([-2, 0, 2], 20), 11).astype(np.int16)
    return labels, snrs


@pytest.mark.parametrize("strategy", ["stratified_random", "stratified_contiguous"])
def test_splits_disjoint_and_stratified(strategy):
    labels, snrs = _labels_snrs()
    s = make_splits(labels, snrs, (0.7, 0.15, 0.15), seed=1, strategy=strategy)
    all_idx = np.concatenate([s["train"], s["val"], s["test"]])
    assert np.unique(all_idx).size == all_idx.size == labels.size
    for name, expected in (("train", 14), ("val", 3), ("test", 3)):
        for c in range(11):
            for snr in (-2, 0, 2):
                sel = s[name]
                assert np.sum((labels[sel] == c) & (snrs[sel] == snr)) == expected


def test_splits_reproducible():
    labels, snrs = _labels_snrs()
    a = make_splits(labels, snrs, seed=7)
    b = make_splits(labels, snrs, seed=7)
    c = make_splits(labels, snrs, seed=8)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["test"], c["test"])


def test_split_ratio_validation():
    labels, snrs = _labels_snrs()
    with pytest.raises(ValueError):
        make_splits(labels, snrs, (0.5, 0.2, 0.2))


def test_leakage_report_detects_duplicates(fixture_pickle):
    d = load_radioml2016(fixture_pickle)
    s = make_splits(d.labels, d.snrs, seed=0)
    assert leakage_report(d.X, s)["passed"] is True
    X = d.X.copy()
    X[s["test"][0]] = X[s["train"][0]]  # plant an identical frame across splits
    r = leakage_report(X, s)
    assert r["passed"] is False and r["duplicate_frames_across_splits"]["test_in_train"] == 1


# ------------------------------------------------------------------ dsp
def test_complex_roundtrip():
    iq = np.array([[1, 0, -1], [0, 1, 0]], np.float32)
    z = to_complex(iq)
    np.testing.assert_allclose(z, [1, 1j, -1])
    np.testing.assert_array_equal(from_complex(z), iq)


def test_normalizations():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((5, 2, 64)).astype(np.float32) * 3
    ue = normalize_batch(X, "unit_energy")
    np.testing.assert_allclose(np.mean(ue[:, 0] ** 2 + ue[:, 1] ** 2, axis=-1), 1.0, rtol=1e-5)
    ma = normalize_batch(X, "max_abs")
    np.testing.assert_allclose(np.max(np.sqrt(ma[:, 0] ** 2 + ma[:, 1] ** 2), axis=-1), 1.0, rtol=1e-5)
    with pytest.raises(ValueError):
        normalize_batch(X, "bogus")


def test_standardizer_uses_only_given_indices():
    X = np.zeros((10, 2, 4), np.float32)
    X[:5] = 1.0  # "train"
    X[5:] = 100.0  # "test" - must not influence the fit
    st = ChannelStandardizer().fit(X, indices=np.arange(5))
    np.testing.assert_allclose(st.mean, [1.0, 1.0])
    assert st.to_dict()["n_frames"] == 5


def test_psd_is_two_sided():
    n = np.arange(1024)
    _, pos = power_spectral_density(np.exp(2j * np.pi * 0.125 * n))
    f, neg = power_spectral_density(np.exp(-2j * np.pi * 0.125 * n))
    assert abs(f[np.argmax(pos)] - 0.125) < 0.02
    assert abs(f[np.argmax(neg)] + 0.125) < 0.02


def test_spectrogram_shape():
    f, t, s = spectrogram(np.ones(128, complex), nperseg=16)
    assert s.shape == (f.size, t.size) and f.size == 16
    assert np.all(np.diff(f) > 0)  # fftshifted, ascending


def test_analyze_frame_payload():
    rng = np.random.default_rng(0)
    out = analyze_frame(rng.standard_normal((2, 128)), normalization="unit_energy")
    assert len(out["i"]) == len(out["q"]) == 128
    assert len(out["spectrogram"]["power_db"]) == len(out["spectrogram"]["freqs"])
    assert out["stats"]["length"] == 128


# ------------------------------------------------------------------ uploads
def _npy(arr) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


@pytest.mark.parametrize(
    "arr, layout",
    [
        (np.ones((2, 64), np.float32), "real (2, N)"),
        (np.ones((64, 2), np.float64), "real (N, 2)"),
        (np.exp(1j * np.arange(64)), "complex (N,)"),
    ],
)
def test_upload_npy_layouts(arr, layout):
    p = parse_signal_file("x.npy", _npy(arr))
    assert p.iq.shape == (2, 64) and p.layout == layout


def test_upload_csv_with_header():
    text = "I,Q\n" + "\n".join(f"{i * 0.1},{-i * 0.1}" for i in range(1, 33))
    p = parse_signal_file("sig.csv", text.encode())
    assert p.iq.shape == (2, 32)
    assert p.iq[1, 0] == pytest.approx(-0.1)


@pytest.mark.parametrize(
    "name, content, msg",
    [
        ("x.txt", b"1,2", "Unsupported file type"),
        ("x.csv", b"1,2,3\n", "expected 2 columns"),
        ("x.csv", "\n".join("1,2" for _ in range(8)).encode(), "between 16"),
        ("x.csv", ("1,nan\n" * 20).encode(), "NaN"),
        ("x.csv", ("0,0\n" * 20).encode(), "all zeros"),
        ("x.npy", _npy(np.ones((3, 64))), "length 2"),
        ("x.npy", _npy(np.array([{"a": 1}], dtype=object)), "pickled objects"),
    ],
)
def test_upload_rejections(name, content, msg):
    with pytest.raises(SignalFormatError, match=msg):
        parse_signal_file(name, content)
