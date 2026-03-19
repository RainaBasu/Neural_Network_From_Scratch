"""
activation_functions.py

Common neural-network activation functions and a helper for plotting them.
Part of the Neural Network from Scratch project.

Functions

    sigmoid(z)
    sign_function(z)
    step_function(z)
    relu(z)
    leaky_relu(z, alpha=0.01)
    tanh(z)
    plot_activations(save_path=None)
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Activation functions
# ---------------------------------------------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    """σ(z) = 1 / (1 + e^-z)  – maps ℝ → (0, 1)."""
    return 1.0 / (1.0 + np.exp(-z))


def sign_function(z: np.ndarray) -> np.ndarray:
    """Returns -1, 0, or +1 depending on the sign of z."""
    return np.sign(z)


def step_function(z: np.ndarray) -> np.ndarray:
    """Heaviside step: 1 if z ≥ 0, else 0."""
    return np.where(z >= 0, 1.0, 0.0)


def relu(z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit: max(0, z)."""
    return np.maximum(0.0, z)


def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    """Leaky ReLU: z if z > 0, else alpha * z."""
    return np.where(z > 0, z, z * alpha)


def tanh(z: np.ndarray) -> np.ndarray:
    """Hyperbolic tangent: maps ℝ → (-1, 1)."""
    return np.tanh(z)


# ---------------------------------------------------------------------------
# Plotting utility
# ---------------------------------------------------------------------------

def plot_activations(save_path: str | None = None) -> None:
    """
    Plot all six activation functions in a 2×3 grid.

    Parameters
    ----------
    save_path : str | None
        If given, save the figure to this path instead of showing it.
    """
    z = np.linspace(-10, 10, 400)

    functions = [
        (sigmoid(z),           "Sigmoid",     "blue"),
        (tanh(z),              "Tanh",        "green"),
        (relu(z),              "ReLU",        "red"),
        (leaky_relu(z),        "Leaky ReLU",  "orange"),
        (sign_function(z),     "Sign",        "purple"),
        (step_function(z),     "Step",        "brown"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle("Activation Functions", fontsize=16, fontweight="bold")

    for ax, (values, name, colour) in zip(axes.flatten(), functions):
        ax.plot(z, values, color=colour, linewidth=2, label=name)
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.axvline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("z")
        ax.set_ylabel("f(z)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {save_path}")
    else:
        plt.show()
