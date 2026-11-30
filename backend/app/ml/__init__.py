"""Deep-learning modulation classification (TensorFlow/Keras).

TensorFlow is imported lazily (see `runtime.py`), so the API keeps working in
Python environments where TensorFlow is not installed; ML endpoints then
answer 503 with an explanation instead of failing at import time.

Modules
-------
runtime        TensorFlow availability checks / lazy import
preprocessing  the ONE preprocessing path shared by training, dataset-sample
               inference and uploaded-signal inference
model          1D-CNN architecture
training       training job (checkpointing, early stopping, progress, cancel)
evaluation     accuracy / precision / recall / F1 / confusion matrix / SNR-wise accuracy
artifacts      on-disk layout of a trained model (weights, label map, preprocessing)
predictor      reusable prediction functions (probabilities, top-k)
train_cli      command-line training: python -m app.ml.train_cli --help
"""
