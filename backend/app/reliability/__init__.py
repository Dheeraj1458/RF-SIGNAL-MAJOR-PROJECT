"""Prediction reliability and uncertainty analysis (Stage 4).

Three distinct quantities are kept separate throughout:

* confidence   - the model's (raw or calibrated) top-class probability
* calibration  - how well confidence matches observed accuracy (ECE, Brier, diagrams)
* correctness  - whether a prediction actually matched the true label (needs labels)

Modules
-------
uncertainty  entropy, top-2 margin, Monte-Carlo-dropout statistics (pure NumPy)
calibration  temperature scaling, ECE / MCE, Brier, NLL, reliability-diagram bins
thresholds   validation-based selection of reliability thresholds
assessment   High / Moderate / Low reliability for a single prediction
analysis     condition-wise reliability (SNR, class, correct vs incorrect, histograms)
mc_dropout   Keras model wrapper keeping dropout active at inference (TensorFlow)
service      calibration run: val predictions -> fit T -> thresholds -> test analysis
"""
