# Stage 4: Reliability & uncertainty analyzer

## Four separate quantities

| Quantity | Definition | Needs labels? |
|----------|------------|---------------|
| **Confidence** | top-class probability, raw (softmax) or calibrated | no |
| **Uncertainty** | spread of the distribution: entropy, top-2 margin, MC-dropout mutual information | no |
| **Calibration** | agreement between confidence and observed accuracy: ECE, MCE, Brier, NLL, reliability diagram | yes |
| **Correctness** | prediction == true label | yes |

Raw softmax confidence is **never** treated as the probability of being correct. Without a calibration run, every prediction reports `level: "unavailable"` together with that warning.

## Uncertainty measures (`app/reliability/uncertainty.py`)

| Measure | Formula | Meaning |
|---------|---------|---------|
| Entropy | H(p) = −Σ p<sub>k</sub> log p<sub>k</sub> | total uncertainty (nats) |
| Normalised entropy | H(p) / log C | 0 = one-hot, 1 = uniform |
| Top-2 margin | p<sub>(1)</sub> − p<sub>(2)</sub> | hesitation between two classes |
| MC predictive entropy | H(E<sub>t</sub>[p<sub>t</sub>]) | total, over T dropout passes |
| MC expected entropy | E<sub>t</sub>[H(p<sub>t</sub>)] | aleatoric part |
| Mutual information | difference of the two (BALD) | epistemic (model) uncertainty |

**Monte-Carlo dropout** (`mc_dropout.py`):
- The model is cloned with its `Dropout` layer replaced by an always-on variant.
- `BatchNormalization` stays in inference mode. Calling the model with `training=True` instead would also switch BatchNorm to batch statistics, and the outputs would be wrong.
- MC dropout is optional per prediction (`mc_passes`), and in the calibration run (applied to a test subsample).

## Calibration (`app/reliability/calibration.py`)

**Temperature scaling:**
- p<sub>cal</sub> = softmax(z / T), with z = log p. This is exact, because softmax is shift-invariant.
- T is fitted by minimising NLL on the **validation** split.
- It changes confidence but never the predicted class.

**Metrics:**
- **ECE** = Σ<sub>b</sub> (n<sub>b</sub>/N)·|acc<sub>b</sub> − conf<sub>b</sub>| over equal-width bins. **MCE** is the largest per-bin gap.
- **Brier** = mean Σ<sub>k</sub> (p<sub>k</sub> − 1[y=k])², range 0–2.
- **NLL** is also reported.
- Each metric is reported before and after calibration, on both validation and test.

## Reliability levels (`thresholds.py`, `assessment.py`)

Thresholds are selected on the **validation** split from calibrated confidence. For a target accuracy a*, the threshold is the lowest confidence t such that validation predictions with confidence ≥ t are correct at least a* of the time. That gives the largest coverage that meets the target. If no subset of at least `min_count` predictions reaches a*, the level is reported as *not attainable*.

```
Low       conf_cal < t_moderate  OR  norm. entropy >= entropy_low  OR  MC mutual info >= mutual_info_low
High      conf_cal >= t_high  AND  top-2 margin >= margin_high   (and not Low)
Moderate  otherwise
```

| Setting | Default | How it's set |
|---------|---------|--------------|
| `target_high_accuracy` | 0.90 | configurable |
| `target_moderate_accuracy` | 0.60 | configurable |
| `margin_high` | 0.20 | configurable |
| `entropy_low` | 0.80 | configurable |
| `mutual_info_low` | 0.10 | configurable |
| `t_high`, `t_moderate` | n/a | **derived from validation data** |

Low predictions carry the warning *"The model is uncertain about this signal."* The test-split accuracy of each level is reported, so you can check whether the levels mean what they claim.

## Condition-wise analysis (`analysis.py`, test split)

The analysis reports:
- per SNR level and per true class:
  - accuracy
  - mean raw confidence and mean calibrated confidence
  - mean entropy
  - share of Low predictions
  - accuracy within each level
- correct vs incorrect predictions: mean confidence, entropy and margin
- histograms of confidence (raw and calibrated) and of entropy, split into correct and incorrect predictions
- if MC dropout is enabled: mutual-information histograms, and MC vs deterministic accuracy

## API

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/reliability/models/{id}/calibrate` | Fit T and thresholds on val; analyse test. Body: `n_bins`, the targets, margin/entropy/MI cut-offs, `min_count`, `mc_passes`, `mc_samples` |
| GET | `/api/reliability/models/{id}/calibration` | Latest calibration run (404 if none) |
| GET | `/api/reliability/models/{id}/calibrations` | All runs |
| POST | `/api/reliability/models/{id}/assess` | Assess any probability vector `{probabilities}` |
| POST | `/api/models/{id}/predict/sample` · `/predict/upload` | Each prediction now includes `reliability`; optional `mc_passes` |

Validation and test probabilities are cached in `storage/models/model_<id>/{val,test}_predictions.npz`, keyed by the exact split indices. Calibration runs are stored in the `calibration_runs` table, and the most recent run is applied to new predictions.
