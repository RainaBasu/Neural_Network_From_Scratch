"""
visualizer.py

Visualisation tools for the Neural Network from Scratch project.

Visualisations available

  plot_loss_curve         – training loss vs epoch
  plot_decision_boundary  – 2-D classification boundary (requires 2 inputs)
  plot_network_diagram    – architecture diagram showing layers & weights
  plot_weight_heatmaps    – W1 and W2 as colour-coded heatmaps
  plot_activation_maps    – hidden-layer activation values for every sample
  plot_prediction_bars    – predicted probabilities vs ground-truth labels
  plot_all                – one call to render every visualisation

Usage

    from src.visualizer import Visualizer
    from src.neural_network import NeuralNetwork
    import numpy as np

    X = np.array([[0,0,1,1],[0,1,0,1]])   # AND inputs  (2, 4)
    Y = np.array([[0,0,0,1]])              # AND labels  (1, 4)

    nn = NeuralNetwork(2, 2, 1, seed=0)
    losses = nn.train(X, Y, epochs=50_000, learning_rate=0.01)

    viz = Visualizer(nn, X, Y, losses=losses, title="AND Gate")
    viz.plot_all()                         # show everything
    viz.plot_all(save_dir="plots/and2")    # or save to a folder
"""

from __future__ import annotations

import os
import math
import textwrap
from typing import Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

_BLUE   = "#4C72B0"
_RED    = "#DD4444"
_GREEN  = "#2CA02C"
_ORANGE = "#FF7F0E"
_PURPLE = "#9467BD"
_GREY   = "#7F7F7F"
_BG     = "#F8F9FA"

_DECISION_CMAP = LinearSegmentedColormap.from_list(
    "decision", [_RED + "88", "#FFFFFF", _BLUE + "88"], N=256
)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class Visualizer:
    """
    Attach to a trained NeuralNetwork and call plot methods.

    Parameters
    ----------
    nn : NeuralNetwork
        A trained NeuralNetwork instance.
    X : ndarray, shape (input_features, m)
        Input data (columns = samples).
    Y : ndarray, shape (1, m)
        Ground-truth binary labels.
    losses : ndarray | None
        Loss values recorded during training (one per epoch).
    title : str
        Short description used in figure titles (e.g. "AND Gate").
    """

    def __init__(
        self,
        nn,
        X: np.ndarray,
        Y: np.ndarray,
        losses: np.ndarray | None = None,
        title: str = "Neural Network",
    ) -> None:
        self.nn     = nn
        self.X      = X          # (features, samples)
        self.Y      = Y          # (1, samples)
        self.losses = losses
        self.title  = title

        # Pre-compute predictions and hidden activations once
        self._A2, self._A1 = self._forward_all()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _forward_all(self) -> tuple[np.ndarray, np.ndarray]:
        """Return output activations A2 and hidden activations A1."""
        p = self.nn.params
        Z1 = p["W1"] @ self.X + p["b1"]
        A1 = 1.0 / (1.0 + np.exp(-Z1))
        Z2 = p["W2"] @ A1 + p["b2"]
        A2 = 1.0 / (1.0 + np.exp(-Z2))
        return A2, A1

    def _save_or_show(self, fig: plt.Figure, save_dir: str | None, filename: str) -> None:
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, filename)
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"  Saved → {path}")
            plt.close(fig)
        else:
            plt.show()
            plt.close(fig)

    # ------------------------------------------------------------------
    # 1. Loss curve
    # ------------------------------------------------------------------

    def plot_loss_curve(self, save_dir: str | None = None) -> None:
        """Plot training loss vs epoch."""
        if self.losses is None:
            print("No loss history available – skipping loss curve.")
            return

        fig, ax = plt.subplots(figsize=(8, 4), facecolor=_BG)
        ax.set_facecolor(_BG)

        epochs = np.arange(1, len(self.losses) + 1)
        ax.plot(epochs, self.losses, color=_BLUE, linewidth=1.8, label="Training loss")
        ax.fill_between(epochs, self.losses, alpha=0.12, color=_BLUE)

        # Mark the final loss
        ax.scatter(epochs[-1], self.losses[-1], color=_RED, zorder=5, s=60)
        ax.annotate(
            f"  Final: {self.losses[-1]:.5f}",
            xy=(epochs[-1], self.losses[-1]),
            fontsize=9, color=_RED,
        )

        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel("Loss (binary cross-entropy)", fontsize=11)
        ax.set_title(f"{self.title} – Training Loss", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        self._save_or_show(fig, save_dir, "loss_curve.png")

    # ------------------------------------------------------------------
    # 2. Decision boundary  (2-D inputs only)
    # ------------------------------------------------------------------

    def plot_decision_boundary(self, save_dir: str | None = None) -> None:
        """Plot the learned decision boundary over a 2-D input grid."""
        if self.X.shape[0] != 2:
            print("Decision boundary requires exactly 2 input features – skipping.")
            return

        x_min, x_max = self.X[0].min() - 0.3, self.X[0].max() + 0.3
        y_min, y_max = self.X[1].min() - 0.3, self.X[1].max() + 0.3

        grid_res = 300
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, grid_res),
            np.linspace(y_min, y_max, grid_res),
        )
        grid = np.c_[xx.ravel(), yy.ravel()].T   # (2, grid_res²)

        p = self.nn.params
        Z1 = p["W1"] @ grid + p["b1"]
        A1 = 1.0 / (1.0 + np.exp(-Z1))
        Z2 = p["W2"] @ A1 + p["b2"]
        probs = (1.0 / (1.0 + np.exp(-Z2))).reshape(grid_res, grid_res)

        fig, ax = plt.subplots(figsize=(6, 5), facecolor=_BG)
        ax.set_facecolor(_BG)

        contour = ax.contourf(xx, yy, probs, levels=50, cmap=_DECISION_CMAP, alpha=0.85)
        ax.contour(xx, yy, probs, levels=[0.5], colors="black",
                   linewidths=1.5, linestyles="--")

        cbar = fig.colorbar(contour, ax=ax, pad=0.02)
        cbar.set_label("Output probability", fontsize=9)

        # Scatter the actual data points
        labels = self.Y.flatten()
        for cls, colour, marker, lbl in [
            (0, _RED,  "o", "Class 0"),
            (1, _BLUE, "s", "Class 1"),
        ]:
            idx = labels == cls
            ax.scatter(
                self.X[0, idx], self.X[1, idx],
                c=colour, marker=marker, s=120, edgecolors="white",
                linewidth=1.2, zorder=5, label=lbl,
            )

        ax.set_xlabel("Feature 1", fontsize=11)
        ax.set_ylabel("Feature 2", fontsize=11)
        ax.set_title(f"{self.title} – Decision Boundary", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        fig.tight_layout()

        self._save_or_show(fig, save_dir, "decision_boundary.png")

    # ------------------------------------------------------------------
    # 3. Network architecture diagram
    # ------------------------------------------------------------------

    def plot_network_diagram(self, save_dir: str | None = None) -> None:
        """Draw the neural network as a node-and-edge diagram."""
        p      = self.nn.params
        n_in   = p["W1"].shape[1]
        n_hid  = p["W1"].shape[0]
        n_out  = p["W2"].shape[0]

        layers = [n_in, n_hid, n_out]
        layer_labels = ["Input", "Hidden\n(sigmoid)", "Output\n(sigmoid)"]
        node_colours = [_GREEN, _BLUE, _ORANGE]

        fig, ax = plt.subplots(figsize=(10, max(4, max(layers) * 1.1)), facecolor=_BG)
        ax.set_facecolor(_BG)
        ax.axis("off")

        x_positions = np.linspace(0.15, 0.85, len(layers))
        node_positions: list[list[tuple[float, float]]] = []

        # ── Draw edges first (so nodes are drawn on top) ──────────────
        W_matrices = [p["W1"], p["W2"]]
        for li in range(len(layers) - 1):
            src_nodes = node_positions[li] if li < len(node_positions) else []
            n_src, n_dst = layers[li], layers[li + 1]
            W = W_matrices[li]
            w_abs_max = np.abs(W).max() + 1e-8

            y_src = np.linspace(0.15, 0.85, n_src)
            y_dst = np.linspace(0.15, 0.85, n_dst)

            for si, ys in enumerate(y_src):
                for di, yd in enumerate(y_dst):
                    w = W[di, si]
                    alpha = 0.15 + 0.65 * abs(w) / w_abs_max
                    colour = _BLUE if w >= 0 else _RED
                    ax.plot(
                        [x_positions[li], x_positions[li + 1]],
                        [ys, yd],
                        color=colour, alpha=alpha,
                        linewidth=0.8 + 1.5 * abs(w) / w_abs_max,
                    )

        # ── Draw nodes ────────────────────────────────────────────────
        for li, (n, xp, colour) in enumerate(zip(layers, x_positions, node_colours)):
            ys = np.linspace(0.15, 0.85, n)
            positions = []
            for idx, yp in enumerate(ys):
                circle = plt.Circle(
                    (xp, yp), 0.035,
                    color=colour, zorder=4,
                    transform=ax.transAxes,
                )
                ax.add_patch(circle)
                node_lbl = (
                    f"x{idx+1}" if li == 0
                    else f"h{idx+1}" if li == 1
                    else "ŷ"
                )
                ax.text(
                    xp, yp, node_lbl,
                    ha="center", va="center", fontsize=8,
                    fontweight="bold", color="white", zorder=5,
                    transform=ax.transAxes,
                )
                positions.append((xp, yp))
            node_positions.append(positions)

            # Layer label
            ax.text(
                xp, 0.04, layer_labels[li],
                ha="center", va="center", fontsize=10,
                fontweight="bold", color=colour,
                transform=ax.transAxes,
            )
            ax.text(
                xp, 0.96, f"{n} neuron{'s' if n > 1 else ''}",
                ha="center", va="center", fontsize=8,
                color=_GREY, transform=ax.transAxes,
            )

        # Legend for edge colours
        pos_patch = mpatches.Patch(color=_BLUE,  label="Positive weight")
        neg_patch = mpatches.Patch(color=_RED,   label="Negative weight")
        ax.legend(handles=[pos_patch, neg_patch], loc="upper right",
                  fontsize=9, framealpha=0.8)

        ax.set_title(
            f"{self.title} – Network Architecture  "
            f"({n_in}→{n_hid}→{n_out})",
            fontsize=13, fontweight="bold", pad=12,
        )
        fig.tight_layout()
        self._save_or_show(fig, save_dir, "network_diagram.png")

    # ------------------------------------------------------------------
    # 4. Weight heatmaps
    # ------------------------------------------------------------------

    def plot_weight_heatmaps(self, save_dir: str | None = None) -> None:
        """Show W1 and W2 weight matrices as colour-coded heatmaps."""
        p   = self.nn.params
        W1  = p["W1"]
        W2  = p["W2"]
        b1  = p["b1"].flatten()
        b2  = p["b2"].flatten()

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), facecolor=_BG)
        fig.suptitle(f"{self.title} – Weight Heatmaps", fontsize=13, fontweight="bold")

        for ax, W, b, layer_name, xlabel, ylabel in [
            (axes[0], W1, b1,
             "Layer 1 (W1)",
             [f"Input {i+1}" for i in range(W1.shape[1])],
             [f"Hidden {j+1}" for j in range(W1.shape[0])]),
            (axes[1], W2, b2,
             "Layer 2 (W2)",
             [f"Hidden {i+1}" for i in range(W2.shape[1])],
             ["Output"]),
        ]:
            ax.set_facecolor(_BG)
            vmax = max(np.abs(W).max(), 1e-4)
            im = ax.imshow(W, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            fig.colorbar(im, ax=ax, shrink=0.8, label="Weight value")

            ax.set_xticks(range(W.shape[1]))
            ax.set_xticklabels(xlabel, fontsize=9)
            ax.set_yticks(range(W.shape[0]))
            ax.set_yticklabels(ylabel, fontsize=9)
            ax.set_title(layer_name, fontsize=11, fontweight="bold")

            # Annotate each cell with its value
            for row in range(W.shape[0]):
                for col in range(W.shape[1]):
                    ax.text(
                        col, row, f"{W[row, col]:.2f}",
                        ha="center", va="center", fontsize=8,
                        color="black" if abs(W[row, col]) < vmax * 0.6 else "white",
                    )

            # Bias bar below
            ax.set_xlabel(
                "  ".join(f"b={bv:.2f}" for bv in b),
                fontsize=8, color=_PURPLE, labelpad=6,
            )

        fig.tight_layout()
        self._save_or_show(fig, save_dir, "weight_heatmaps.png")

    # ------------------------------------------------------------------
    # 5. Hidden-layer activation maps
    # ------------------------------------------------------------------

    def plot_activation_maps(self, save_dir: str | None = None) -> None:
        """
        Show the hidden-layer activation value for every neuron × sample
        as a heatmap, alongside the final output probabilities.
        """
        A1   = self._A1    # (hidden, samples)
        A2   = self._A2    # (1, samples)
        m    = self.X.shape[1]
        n_h  = A1.shape[0]

        fig, axes = plt.subplots(
            1, 2,
            figsize=(max(8, m * 1.4), max(4, n_h * 0.9 + 1.5)),
            facecolor=_BG,
            gridspec_kw={"width_ratios": [n_h, 1]},
        )
        fig.suptitle(
            f"{self.title} – Activation Maps", fontsize=13, fontweight="bold"
        )

        sample_labels = [f"S{i+1}" for i in range(m)]

        # ── Hidden activations ────────────────────────────────────────
        ax1 = axes[0]
        ax1.set_facecolor(_BG)
        im1 = ax1.imshow(A1, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        fig.colorbar(im1, ax=ax1, shrink=0.8, label="Activation (0–1)")

        ax1.set_xticks(range(m))
        ax1.set_xticklabels(sample_labels, fontsize=9)
        ax1.set_yticks(range(n_h))
        ax1.set_yticklabels([f"Hidden {j+1}" for j in range(n_h)], fontsize=9)
        ax1.set_xlabel("Sample", fontsize=10)
        ax1.set_title("Hidden Layer Activations (A1)", fontsize=11, fontweight="bold")

        for r in range(n_h):
            for c in range(m):
                ax1.text(
                    c, r, f"{A1[r, c]:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if A1[r, c] > 0.55 else "black",
                )

        # ── Output probabilities ──────────────────────────────────────
        ax2 = axes[1]
        ax2.set_facecolor(_BG)
        out = A2.T                  # (samples, 1)
        im2 = ax2.imshow(out, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        fig.colorbar(im2, ax=ax2, shrink=0.8, label="Probability")

        ax2.set_xticks([0])
        ax2.set_xticklabels(["Output (A2)"], fontsize=9)
        ax2.set_yticks(range(m))
        ax2.set_yticklabels(
            [f"{sample_labels[i]}  (y={int(self.Y.flatten()[i])})" for i in range(m)],
            fontsize=9,
        )
        ax2.set_title("Output", fontsize=11, fontweight="bold")

        for r in range(m):
            ax2.text(
                0, r, f"{A2.flatten()[r]:.3f}",
                ha="center", va="center", fontsize=8,
                color="white" if A2.flatten()[r] > 0.6 else "black",
            )

        fig.tight_layout()
        self._save_or_show(fig, save_dir, "activation_maps.png")

    # ------------------------------------------------------------------
    # 6. Prediction confidence bar chart
    # ------------------------------------------------------------------

    def plot_prediction_bars(self, save_dir: str | None = None) -> None:
        """
        Bar chart showing predicted probability vs ground-truth for each sample.
        Green bars = correct prediction, red bars = wrong prediction.
        """
        A2     = self._A2.flatten()
        labels = self.Y.flatten()
        preds  = (A2 > 0.5).astype(int)
        m      = len(A2)

        colours = [_GREEN if preds[i] == labels[i] else _RED for i in range(m)]
        sample_labels = [f"S{i+1}\n(y={int(labels[i])})" for i in range(m)]

        fig, ax = plt.subplots(figsize=(max(6, m * 1.5), 4.5), facecolor=_BG)
        ax.set_facecolor(_BG)

        bars = ax.bar(sample_labels, A2, color=colours, edgecolor="white",
                      linewidth=1.2, width=0.55, zorder=3)

        # Probability value on top of each bar
        for bar, prob in zip(bars, A2):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{prob:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        # Decision threshold line
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1.2,
                   label="Decision threshold (0.5)", zorder=4)

        ax.set_ylim(0, 1.15)
        ax.set_xlabel("Sample  (y = ground-truth label)", fontsize=10)
        ax.set_ylabel("Output Probability", fontsize=10)
        ax.set_title(f"{self.title} – Prediction Confidence", fontsize=13, fontweight="bold")

        correct_patch = mpatches.Patch(color=_GREEN, label="Correct")
        wrong_patch   = mpatches.Patch(color=_RED,   label="Wrong")
        ax.legend(handles=[correct_patch, wrong_patch,
                            plt.Line2D([0], [0], color="black",
                                       linestyle="--", label="Threshold 0.5")],
                  fontsize=9)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        fig.tight_layout()

        self._save_or_show(fig, save_dir, "prediction_bars.png")

    # ------------------------------------------------------------------
    # 7. Summary dashboard  (all panels in one figure)
    # ------------------------------------------------------------------

    def plot_dashboard(self, save_dir: str | None = None) -> None:
        """
        Render a single-figure summary dashboard with up to 5 panels.
        Panels: loss curve, weight heatmaps, activation map,
                prediction bars, and (if 2-D) decision boundary.
        """
        is_2d    = self.X.shape[0] == 2
        has_loss = self.losses is not None
        n_cols   = 2
        n_rows   = 3 if is_2d else 2

        fig = plt.figure(
            figsize=(14, n_rows * 4.2),
            facecolor=_BG,
        )
        fig.suptitle(
            f"Neural Network Dashboard  ·  {self.title}",
            fontsize=15, fontweight="bold", y=1.01,
        )
        gs = GridSpec(n_rows, n_cols, figure=fig, hspace=0.45, wspace=0.35)

        p   = self.nn.params
        A1  = self._A1
        A2  = self._A2
        m   = self.X.shape[1]
        n_h = A1.shape[0]

        # ── Panel 1: Loss curve ───────────────────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.set_facecolor(_BG)
        if has_loss:
            ep = np.arange(1, len(self.losses) + 1)
            ax1.plot(ep, self.losses, color=_BLUE, linewidth=1.6)
            ax1.fill_between(ep, self.losses, alpha=0.12, color=_BLUE)
            ax1.scatter(ep[-1], self.losses[-1], color=_RED, zorder=5, s=50)
            ax1.annotate(
                f" {self.losses[-1]:.5f}",
                xy=(ep[-1], self.losses[-1]), fontsize=8, color=_RED,
            )
            ax1.set_xlabel("Epoch", fontsize=9)
            ax1.set_ylabel("Loss", fontsize=9)
        ax1.set_title("Training Loss", fontsize=10, fontweight="bold")
        ax1.grid(True, alpha=0.3)

        # ── Panel 2: Prediction bars ──────────────────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.set_facecolor(_BG)
        probs  = A2.flatten()
        labels = self.Y.flatten()
        preds  = (probs > 0.5).astype(int)
        colours = [_GREEN if preds[i] == labels[i] else _RED for i in range(m)]
        s_lbs   = [f"S{i+1}\n(y={int(labels[i])})" for i in range(m)]
        ax2.bar(s_lbs, probs, color=colours, edgecolor="white",
                linewidth=1.0, width=0.55, zorder=3)
        for idx, prob in enumerate(probs):
            ax2.text(idx, prob + 0.03, f"{prob:.2f}",
                     ha="center", fontsize=8, fontweight="bold")
        ax2.axhline(0.5, color="black", linestyle="--", linewidth=1.1)
        ax2.set_ylim(0, 1.2)
        ax2.set_ylabel("Probability", fontsize=9)
        ax2.set_title("Prediction Confidence", fontsize=10, fontweight="bold")
        ax2.grid(axis="y", alpha=0.3)

        # ── Panel 3: W1 heatmap ───────────────────────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.set_facecolor(_BG)
        W1   = p["W1"]
        vmax = max(np.abs(W1).max(), 1e-4)
        im3  = ax3.imshow(W1, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        fig.colorbar(im3, ax=ax3, shrink=0.7)
        ax3.set_xticks(range(W1.shape[1]))
        ax3.set_xticklabels([f"In {i+1}" for i in range(W1.shape[1])], fontsize=8)
        ax3.set_yticks(range(W1.shape[0]))
        ax3.set_yticklabels([f"H{j+1}" for j in range(W1.shape[0])], fontsize=8)
        for r in range(W1.shape[0]):
            for c in range(W1.shape[1]):
                ax3.text(c, r, f"{W1[r,c]:.2f}", ha="center", va="center",
                         fontsize=8,
                         color="white" if abs(W1[r,c]) > vmax*0.6 else "black")
        ax3.set_title("W1 Weights", fontsize=10, fontweight="bold")

        # ── Panel 4: Activation map ───────────────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.set_facecolor(_BG)
        im4 = ax4.imshow(A1, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        fig.colorbar(im4, ax=ax4, shrink=0.7)
        ax4.set_xticks(range(m))
        ax4.set_xticklabels([f"S{i+1}" for i in range(m)], fontsize=8)
        ax4.set_yticks(range(n_h))
        ax4.set_yticklabels([f"H{j+1}" for j in range(n_h)], fontsize=8)
        for r in range(n_h):
            for c in range(m):
                ax4.text(c, r, f"{A1[r,c]:.2f}", ha="center", va="center",
                         fontsize=8,
                         color="white" if A1[r,c] > 0.55 else "black")
        ax4.set_title("Hidden Activations (A1)", fontsize=10, fontweight="bold")

        # ── Panel 5 (optional): Decision boundary ─────────────────────
        if is_2d:
            ax5 = fig.add_subplot(gs[2, :])
            ax5.set_facecolor(_BG)

            x0_min, x0_max = self.X[0].min() - 0.3, self.X[0].max() + 0.3
            x1_min, x1_max = self.X[1].min() - 0.3, self.X[1].max() + 0.3
            res = 250
            xx, yy = np.meshgrid(
                np.linspace(x0_min, x0_max, res),
                np.linspace(x1_min, x1_max, res),
            )
            grid = np.c_[xx.ravel(), yy.ravel()].T
            Z1g  = p["W1"] @ grid + p["b1"]
            A1g  = 1.0 / (1.0 + np.exp(-Z1g))
            Z2g  = p["W2"] @ A1g + p["b2"]
            prob_grid = (1.0 / (1.0 + np.exp(-Z2g))).reshape(res, res)

            cf = ax5.contourf(xx, yy, prob_grid, levels=40,
                              cmap=_DECISION_CMAP, alpha=0.8)
            ax5.contour(xx, yy, prob_grid, levels=[0.5],
                        colors="black", linewidths=1.5, linestyles="--")
            fig.colorbar(cf, ax=ax5, pad=0.01, label="Probability")

            for cls, col, mkr, lbl in [(0, _RED, "o", "Class 0"),
                                        (1, _BLUE, "s", "Class 1")]:
                idx = labels == cls
                ax5.scatter(self.X[0, idx], self.X[1, idx],
                            c=col, marker=mkr, s=130, edgecolors="white",
                            linewidth=1.2, zorder=5, label=lbl)

            ax5.set_xlabel("Feature 1", fontsize=9)
            ax5.set_ylabel("Feature 2", fontsize=9)
            ax5.set_title("Decision Boundary", fontsize=10, fontweight="bold")
            ax5.legend(fontsize=9)

        self._save_or_show(fig, save_dir, "dashboard.png")

    # ------------------------------------------------------------------
    # 7. Convenience – run all
    # ------------------------------------------------------------------

    def plot_all(self, save_dir: str | None = None) -> None:
        """
        Render every available visualisation.

        Parameters
        ----------
        save_dir : str | None
            If given, save all figures as PNG files to this directory.
            If None, each figure is shown interactively.
        """
        print(f"\n{'─'*50}")
        print(f"  Visualizer  ·  {self.title}")
        print(f"{'─'*50}")

        steps = [
            ("Loss curve",           self.plot_loss_curve),
            ("Decision boundary",    self.plot_decision_boundary),
            ("Network diagram",      self.plot_network_diagram),
            ("Weight heatmaps",      self.plot_weight_heatmaps),
            ("Activation maps",      self.plot_activation_maps),
            ("Prediction bars",      self.plot_prediction_bars),
            ("Dashboard",            self.plot_dashboard),
        ]

        for name, fn in steps:
            print(f"  → {name}")
            fn(save_dir=save_dir)

        print(f"{'─'*50}\n")
