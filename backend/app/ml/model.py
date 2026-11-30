"""1D convolutional network for I/Q modulation classification.

Input  : (batch, L, 2) - L complex samples, channels = (I, Q)
Output : (batch, n_classes) softmax probabilities

Architecture (L = 128):
    4 x [Conv1D -> BatchNorm -> ReLU -> MaxPool(2)]   filters 64, 64, 128, 128; kernels 7, 5, 5, 3
    GlobalAveragePooling1D
    Dense(128, ReLU) -> Dropout(p) -> Dense(n_classes, softmax)

Convolutions along time learn local phase/amplitude transition patterns that
distinguish modulations; treating I and Q as two input channels lets the very
first layer combine them, i.e. operate on the complex sample. The dropout
layer is kept so Monte-Carlo dropout can be used for uncertainty (Stage 4).
"""

from __future__ import annotations

from app.ml.runtime import require_tf

ARCHITECTURE = "cnn1d_v1"


def build_cnn1d(frame_length: int = 128, n_classes: int = 11, dropout: float = 0.5, l2: float = 1e-4):
    tf = require_tf()
    keras = tf.keras
    layers = keras.layers
    reg = keras.regularizers.l2(l2)

    inputs = keras.Input(shape=(frame_length, 2), name="iq")
    x = inputs
    for i, (filters, kernel) in enumerate(((64, 7), (64, 5), (128, 5), (128, 3)), start=1):
        x = layers.Conv1D(filters, kernel, padding="same", use_bias=False, kernel_regularizer=reg, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling1D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling1D(name="gap")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg, name="dense")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name=ARCHITECTURE)
