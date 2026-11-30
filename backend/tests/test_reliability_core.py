"""Reliability maths with known answers. No TensorFlow needed."""

import numpy as np
import pytest
from scipy.special import softmax

from app.reliability.analysis import condition_analysis
from app.reliability.assessment import assess, levels_for
from app.reliability.calibration import (
    apply_temperature,
    brier_score,
    calibration_report,
    fit_temperature,
    reliability_bins,
)
from app.reliability.thresholds import ThresholdConfig, select_confidence_threshold, select_thresholds
from app.reliability.uncertainty import entropy, mc_statistics, normalized_entropy, top2_margin


def _synthetic(n=20000, c=5, true_t=1.0, seed=0):
    """Labels drawn FROM softmax(z): probabilities at temperature 1 are perfectly calibrated."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.0, (n, c))
    p_true = softmax(z, axis=1)
    y = np.array([rng.choice(c, p=row) for row in p_true])
    # what an over-confident model would output: logits sharpened by 1/true_t
    return softmax(z / true_t, axis=1), y


def test_entropy_margin_extremes():
    uniform = np.full(4, 0.25)
    onehot = np.array([1.0, 0, 0, 0])
    assert normalized_entropy(uniform)[0] == pytest.approx(1.0)
    assert normalized_entropy(onehot)[0] == pytest.approx(0.0, abs=1e-9)
    assert entropy(uniform)[0] == pytest.approx(np.log(4))
    assert top2_margin([0.5, 0.3, 0.2])[0] == pytest.approx(0.2)


def test_temperature_recovers_overconfidence():
    probs, y = _synthetic(true_t=0.5)  # outputs twice as sharp as reality
    t = fit_temperature(probs, y)
    assert t == pytest.approx(2.0, rel=0.1)
    before = calibration_report(probs, y)
    after = calibration_report(apply_temperature(probs, t), y)
    assert after["ece"] < before["ece"] and after["nll"] < before["nll"]
    assert after["accuracy"] == before["accuracy"]  # argmax unchanged


def test_calibrated_data_has_small_ece_and_t_near_one():
    probs, y = _synthetic(true_t=1.0)
    assert fit_temperature(probs, y) == pytest.approx(1.0, abs=0.08)
    assert calibration_report(probs, y)["ece"] < 0.02


def test_apply_temperature_one_is_identity():
    p = softmax(np.random.default_rng(1).normal(size=(10, 4)), axis=1)
    np.testing.assert_allclose(apply_temperature(p, 1.0), p, atol=1e-9)


def test_brier_known_values():
    assert brier_score([[1, 0, 0]], [0]) == 0.0
    assert brier_score([[0, 1, 0]], [0]) == 2.0
    assert brier_score([[0.5, 0.5, 0]], [0]) == pytest.approx(0.5)


def test_reliability_bins_partition():
    probs, y = _synthetic(n=3000)
    bins = reliability_bins(probs, y, 10)
    assert sum(b["count"] for b in bins) == 3000 and len(bins) == 10


def test_threshold_selection_meets_target():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0, 1, 5000)
    correct = rng.uniform(0, 1, 5000) < conf  # P(correct) == confidence
    r = select_confidence_threshold(conf, correct, 0.9)
    assert r["attainable"] and r["val_accuracy"] >= 0.9
    assert 0.7 < r["threshold"] < 0.9  # mean of U(t,1) = 0.9 -> t ~ 0.8
    assert not select_confidence_threshold(conf * 0.1, np.zeros(5000, bool), 0.5)["attainable"]


def test_levels_rules():
    th = {"confidence_high": 0.9, "confidence_moderate": 0.5, "margin_high": 0.2, "entropy_low": 0.95, "mutual_info_low": 0.1}
    p = np.array([
        [0.95, 0.03, 0.02],  # high
        [0.60, 0.30, 0.10],  # moderate
        [0.40, 0.35, 0.25],  # low (confidence)
    ])
    assert levels_for(p, th).tolist() == ["high", "moderate", "low"]
    assert levels_for(p[:1], th, mutual_info=[0.5]).tolist() == ["low"]  # epistemic override


def test_assess_without_calibration_is_unavailable():
    r = assess([0.9, 0.05, 0.05], None)
    assert r["level"] == "unavailable" and r["calibrated_confidence"] is None
    assert "not a probability of being correct" in r["warning"]


def test_assess_with_calibration_low_warning():
    cal = {"id": 1, "temperature": 1.0, "thresholds": select_thresholds(
        np.linspace(0, 1, 1000), np.linspace(0, 1, 1000) > 0.3, ThresholdConfig())}
    r = assess([0.48, 0.30, 0.22], cal)
    assert r["level"] == "low" and "uncertain" in r["warning"]


def test_mc_statistics():
    same = np.tile(np.array([[[0.7, 0.2, 0.1]]]), (5, 1, 1))
    assert mc_statistics(same)["mutual_information"][0] == pytest.approx(0.0, abs=1e-9)
    disagree = np.array([[[0.9, 0.1, 0.0]], [[0.1, 0.9, 0.0]]])
    s = mc_statistics(disagree)
    assert s["mutual_information"][0] > 0.2 and s["predicted_std"][0] > 0.3


def test_condition_analysis_groups():
    probs, y = _synthetic(n=2000, c=4)
    snrs = np.repeat([0, 10], 1000)
    th = select_thresholds(probs.max(1), probs.argmax(1) == y, ThresholdConfig())
    a = condition_analysis(probs, probs, y, snrs, list("ABCD"), th)
    assert [g["snr_db"] for g in a["by_snr"]] == [0, 10]
    assert sum(g["n"] for g in a["by_class"]) == 2000
    assert sum(v["count"] for v in a["by_level"].values()) == 2000
    h = a["histograms"]["calibrated_confidence"]
    assert sum(h["correct"]) + sum(h["incorrect"]) == 2000


def test_uninformative_model_drives_temperature_to_bound():
    """Noise-level model: uniform labels, peaked outputs -> optimal T is the upper search bound."""
    from app.reliability.calibration import T_BOUNDS

    rng = np.random.default_rng(3)
    probs = softmax(rng.normal(0, 3, (5000, 4)), axis=1)
    y = rng.integers(0, 4, 5000)
    assert fit_temperature(probs, y) == pytest.approx(T_BOUNDS[1], rel=1e-3)
