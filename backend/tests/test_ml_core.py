"""ML pieces that do not need TensorFlow: preprocessing, metrics, prediction formatting."""

import numpy as np
import pytest

from app.ml.evaluation import evaluate_predictions, top_k_accuracy
from app.ml.predictor import format_prediction
from app.ml.preprocessing import IncompatibleSignalError, PreprocessingConfig, frames_from_signal, prepare_batch

CLASSES = ["A", "B", "C", "D"]


def test_prepare_batch_layout_and_normalisation():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 2, 128)).astype(np.float32) * 5
    out = prepare_batch(X, PreprocessingConfig(128, "unit_energy"))
    assert out.shape == (3, 128, 2) and out.dtype == np.float32
    np.testing.assert_allclose(np.mean(out[..., 0] ** 2 + out[..., 1] ** 2, axis=1), 1.0, rtol=1e-5)
    # channel 0 is I, channel 1 is Q (scaled versions of the input rows)
    scale = X[0, 0, 0] / out[0, 0, 0]
    np.testing.assert_allclose(out[0, :, 1] * scale, X[0, 1], rtol=1e-4)


def test_same_preprocessing_for_dataset_and_upload_paths():
    rng = np.random.default_rng(1)
    frame = rng.standard_normal((2, 128)).astype(np.float32)
    cfg = PreprocessingConfig()
    via_dataset = prepare_batch(frame[None], cfg)
    frames, _ = frames_from_signal(frame, cfg)
    np.testing.assert_array_equal(prepare_batch(frames, cfg), via_dataset)


def test_prepare_batch_rejects_wrong_length_and_nan():
    cfg = PreprocessingConfig(128)
    with pytest.raises(IncompatibleSignalError, match="exactly 128"):
        prepare_batch(np.ones((1, 2, 64)), cfg)
    bad = np.ones((1, 2, 128))
    bad[0, 0, 3] = np.nan
    with pytest.raises(IncompatibleSignalError, match="NaN"):
        prepare_batch(bad, cfg)


def test_frames_from_signal_rules():
    cfg = PreprocessingConfig(128)
    with pytest.raises(IncompatibleSignalError, match="not padded"):
        frames_from_signal(np.ones((2, 100)), cfg)
    with pytest.raises(IncompatibleSignalError, match="Enable segmentation"):
        frames_from_signal(np.ones((2, 300)), cfg)
    sig = np.arange(600, dtype=np.float32).reshape(2, 300)
    frames, info = frames_from_signal(sig, cfg, segment=True)
    assert frames.shape == (2, 2, 128) and info["discarded_samples"] == 44
    np.testing.assert_array_equal(frames[1, 0], sig[0, 128:256])


def test_format_prediction_topk_and_distribution():
    p = np.array([0.1, 0.6, 0.05, 0.25])
    r = format_prediction(p, CLASSES, top_k=3)
    assert r["predicted_class"] == "B" and r["confidence"] == pytest.approx(0.6)
    assert [t["class"] for t in r["top_k"]] == ["B", "D", "A"]
    assert [x["class"] for x in r["probabilities"]] == CLASSES
    assert sum(x["probability"] for x in r["probabilities"]) == pytest.approx(1.0)


def test_evaluate_predictions_matches_hand_computation():
    y = np.array([0, 0, 1, 1, 2, 3])
    pred = np.array([0, 1, 1, 1, 2, 2])
    probs = np.eye(4)[pred] * 0.7 + 0.075
    snrs = np.array([0, 10, 0, 10, 0, 10])
    m = evaluate_predictions(y, probs, snrs, CLASSES)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["confusion_matrix"][0] == [1, 1, 0, 0] and m["confusion_matrix"][3] == [0, 0, 1, 0]
    per = {c["class"]: c for c in m["per_class"]}
    assert per["B"]["precision"] == pytest.approx(2 / 3) and per["B"]["recall"] == 1.0
    assert per["D"]["recall"] == 0.0 and per["D"]["support"] == 1
    snr = {s["snr_db"]: s["accuracy"] for s in m["snr_accuracy"]}
    assert snr[0] == 1.0 and snr[10] == pytest.approx(1 / 3)
    assert m["macro"]["f1"] == pytest.approx(np.mean([c["f1"] for c in m["per_class"]]))
    assert "macro avg" in m["classification_report"]


def test_top_k_accuracy():
    probs = np.array([[0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]])
    assert top_k_accuracy(np.array([2, 0]), probs, k=3) == 0.5
