"""Monte-Carlo dropout for a trained Keras model.

`Model.predict` runs every layer in inference mode, so dropout is off. Calling
the model with training=True would turn dropout on but ALSO switch
BatchNormalization to batch statistics, which corrupts the outputs. Instead the
model is cloned with every Dropout layer replaced by an `AlwaysOnDropout` that
ignores the `training` flag; BatchNorm stays in inference mode. Weights are
copied unchanged (dropout layers have none).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from app.ml.runtime import require_tf


def build_mc_model(model):
    tf = require_tf()
    keras = tf.keras

    class AlwaysOnDropout(keras.layers.Dropout):
        def call(self, inputs, training=None):
            return super().call(inputs, training=True)

    def clone_fn(layer):
        if isinstance(layer, keras.layers.Dropout):
            return AlwaysOnDropout.from_config(layer.get_config())
        return layer.__class__.from_config(layer.get_config())

    mc = keras.models.clone_model(model, clone_function=clone_fn)
    mc.set_weights(model.get_weights())
    return mc


def mc_predict(mc_model, x: NDArray[np.float32], passes: int, batch_size: int = 1024) -> NDArray[np.float64]:
    """(passes, N, C) probabilities from `passes` stochastic forward passes over preprocessed `x`."""
    if passes < 2:
        raise ValueError("Monte-Carlo dropout needs at least 2 passes")
    return np.stack([np.asarray(mc_model.predict(x, batch_size=batch_size, verbose=0), dtype=np.float64)
                     for _ in range(passes)])
