"""
keras_xor.py

Trains a small Keras Sequential model to learn the XOR truth table.
Part of the Neural Network from Scratch project.

Architecture

    Input (2) → Dense(16, relu) → Dense(1, sigmoid)

Usage

    from src.keras_xor import build_model, train_model, evaluate_model

    model = build_model()
    history = train_model(model, epochs=1000)
    evaluate_model(model)
"""

from __future__ import annotations

import numpy as np

# Keras / TensorFlow imports are deferred inside functions so that the module
# can still be imported on machines without TensorFlow installed.


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

XOR_X = np.array(
    [[0, 0],
     [0, 1],
     [1, 0],
     [1, 1]],
    dtype="float32",
)

XOR_Y = np.array([[0], [1], [1], [0]], dtype="float32")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(hidden_units: int = 16):
    """
    Build a two-layer Keras model for binary classification.

    Parameters
    ----------
    hidden_units : int
        Number of neurons in the hidden Dense layer.

    Returns
    -------
    model : keras.Sequential
    """
    from keras.models import Sequential  # type: ignore[import]
    from keras.layers import Dense, Input  # type: ignore[import]

    model = Sequential(
        [
            Input(shape=(2,)),
            Dense(hidden_units, activation="relu"),
            Dense(1, activation="sigmoid"),
        ],
        name="xor_model",
    )
    model.compile(
        loss="mean_squared_error",
        optimizer="adam",
        metrics=["binary_accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(model, epochs: int = 1000, verbose: int = 0):
    """
    Train the model on the XOR data.

    Parameters
    ----------
    model : keras.Sequential
    epochs : int
    verbose : int  – Keras verbosity (0 = silent, 1 = progress bar)

    Returns
    -------
    history : keras.callbacks.History
    """
    history = model.fit(
        XOR_X,
        XOR_Y,
        epochs=epochs,
        verbose=verbose,
    )
    return history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_model(model) -> None:
    """
    Print accuracy and predictions on the XOR training set.

    Parameters
    ----------
    model : keras.Sequential
    """
    score = model.evaluate(XOR_X, XOR_Y, verbose=0)
    metric_name = model.metrics_names[1]
    print(f"\n{metric_name}: {score[1] * 100:.2f}%")

    preds = model.predict(XOR_X, verbose=0)
    print("\nPredictions (rounded):")
    for x_row, y_true, y_pred in zip(XOR_X, XOR_Y, preds):
        print(
            f"  Input {x_row.astype(int).tolist()}  "
            f"→  prob={y_pred[0]:.4f}  "
            f"pred={round(float(y_pred[0]))}  "
            f"true={int(y_true[0])}"
        )
