"""
main.py
-------
Entry point for Neural Network from Scratch.
Demos:-

1. 2-input AND gate  – NumPy neural network + full visualiser
2. 3-input AND gate  – NumPy neural network + visualiser
3. Activation function plots
4. XOR gate          – Keras model  (skipped if TensorFlow is not installed)
5. Visualizer showcase – every plot type, one by one

Run

    python main.py                    # all demos
    python main.py --demo and2        # only 2-input AND
    python main.py --demo and3        # only 3-input AND
    python main.py --demo activations
    python main.py --demo xor
    python main.py --demo visualizer  # visualizer showcase on AND-2
    python main.py --save-plots       # save all figures to plots/
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Neural Network from Scratch demos")
    p.add_argument(
        "--demo",
        choices=["and2", "and3", "activations", "xor", "visualizer", "all"],
        default="all",
        help="Which demo to run (default: all)",
    )
    p.add_argument(
        "--save-plots",
        action="store_true",
        help="Save figures to plots/ directory instead of displaying them",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Demo 1 – 2-input AND gate
# ---------------------------------------------------------------------------

def demo_and2(save_plots: bool) -> None:
    from src.neural_network import NeuralNetwork
    from src.visualizer import Visualizer

    print("=" * 60)
    print("DEMO 1 – 2-input AND gate (NumPy NN)")
    print("=" * 60)

    X = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]])
    Y = np.array([[0, 0, 0, 1]])

    print(f"\nInput X:\n{X}")
    print(f"Labels Y: {Y.flatten()}")

    nn = NeuralNetwork(input_features=2, hidden_neurons=2, output_features=1, seed=42)
    print("\nTraining for 100 000 epochs ...")
    losses = nn.train(X, Y, epochs=100_000, learning_rate=0.01, verbose=True)

    preds = nn.predict(X)
    print(f"\nPredictions : {preds.flatten()}")
    print(f"Ground truth: {Y.flatten()}")

    save_dir = os.path.join("plots", "and2") if save_plots else None
    viz = Visualizer(nn, X, Y, losses=losses, title="AND-2 Gate")
    viz.plot_all(save_dir=save_dir)


# ---------------------------------------------------------------------------
# Demo 2 – 3-input AND gate
# ---------------------------------------------------------------------------

def demo_and3(save_plots: bool) -> None:
    from src.neural_network import NeuralNetwork
    from src.visualizer import Visualizer

    print("=" * 60)
    print("DEMO 2 – 3-input AND gate (NumPy NN)")
    print("=" * 60)

    X = np.array([
        [0, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 1, 1, 0, 0, 1, 1],
        [0, 1, 0, 1, 0, 1, 0, 1],
    ])
    Y = np.array([[0, 0, 0, 0, 0, 0, 0, 1]])

    print(f"\nInput X (3x8):\n{X}")
    print(f"Labels Y: {Y.flatten()}")

    nn = NeuralNetwork(input_features=3, hidden_neurons=2, output_features=1, seed=42)
    print("\nTraining for 100 000 epochs ...")
    losses = nn.train(X, Y, epochs=100_000, learning_rate=0.01, verbose=True)

    X_test = np.array([
        [1, 0, 0, 0, 1, 1, 1, 1],
        [1, 0, 1, 1, 0, 0, 1, 1],
        [1, 1, 0, 1, 0, 1, 0, 1],
    ])
    _, _, A2 = nn.forward(X_test, np.zeros((1, 8)))
    preds = (A2 > 0.5).astype(float)
    print(f"\nTest predictions (rounded): {preds.flatten()}")
    print(f"Raw probabilities         : {A2.flatten().round(4)}")

    save_dir = os.path.join("plots", "and3") if save_plots else None
    viz = Visualizer(nn, X, Y, losses=losses, title="AND-3 Gate")
    viz.plot_all(save_dir=save_dir)


# ---------------------------------------------------------------------------
# Demo 3 – Activation functions
# ---------------------------------------------------------------------------

def demo_activations(save_plots: bool) -> None:
    from src.activation_functions import plot_activations

    print("=" * 60)
    print("DEMO 3 – Activation Functions")
    print("=" * 60)

    save_path = os.path.join("plots", "activations.png") if save_plots else None
    plot_activations(save_path=save_path)


# ---------------------------------------------------------------------------
# Demo 4 – XOR with Keras
# ---------------------------------------------------------------------------

def demo_xor(save_plots: bool) -> None:
    print("=" * 60)
    print("DEMO 4 – XOR gate (Keras)")
    print("=" * 60)

    try:
        from src.keras_xor import build_model, train_model, evaluate_model
    except ImportError:
        print("  TensorFlow / Keras not found - skipping XOR demo.")
        print("  Install it with:  pip install tensorflow")
        return

    model = build_model(hidden_units=16)
    model.summary()

    print("\nTraining for 1 000 epochs ...")
    history = train_model(model, epochs=1000, verbose=0)
    print("Training complete.")
    evaluate_model(model)

    losses_arr = np.array(history.history["loss"])
    plt.figure(figsize=(8, 4))
    plt.plot(losses_arr, color="#4C72B0", linewidth=1.8)
    plt.fill_between(range(len(losses_arr)), losses_arr, alpha=0.12, color="#4C72B0")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title("XOR Training Loss (Keras)")
    plt.grid(True, alpha=0.3); plt.tight_layout()

    if save_plots:
        os.makedirs("plots", exist_ok=True)
        plt.savefig(os.path.join("plots", "xor_loss.png"), dpi=150, bbox_inches="tight")
        print(f"  Saved -> plots/xor_loss.png")
    else:
        plt.show()
    plt.close()


# ---------------------------------------------------------------------------
# Demo 5 – Visualizer showcase
# ---------------------------------------------------------------------------

def demo_visualizer(save_plots: bool) -> None:
    """
    Dedicated visualizer walkthrough: trains AND-2 then renders every
    individual Visualizer panel one at a time.
    """
    from src.neural_network import NeuralNetwork
    from src.visualizer import Visualizer

    print("=" * 60)
    print("DEMO 5 – Visualizer Showcase (AND-2 Gate)")
    print("=" * 60)

    X = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]])
    Y = np.array([[0, 0, 0, 1]])

    nn = NeuralNetwork(input_features=2, hidden_neurons=2, output_features=1, seed=42)
    print("\nTraining ...")
    losses = nn.train(X, Y, epochs=100_000, learning_rate=0.01, verbose=False)
    print("Training complete.\n")

    save_dir = os.path.join("plots", "visualizer") if save_plots else None
    viz = Visualizer(nn, X, Y, losses=losses, title="AND-2 Gate")

    print("1. Loss curve")
    viz.plot_loss_curve(save_dir=save_dir)

    print("2. Decision boundary")
    viz.plot_decision_boundary(save_dir=save_dir)

    print("3. Network architecture diagram")
    viz.plot_network_diagram(save_dir=save_dir)

    print("4. Weight heatmaps")
    viz.plot_weight_heatmaps(save_dir=save_dir)

    print("5. Hidden-layer activation maps")
    viz.plot_activation_maps(save_dir=save_dir)

    print("6. Prediction confidence bars")
    viz.plot_prediction_bars(save_dir=save_dir)

    print("7. Full dashboard (all panels in one figure)")
    viz.plot_dashboard(save_dir=save_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.save_plots:
        os.makedirs("plots", exist_ok=True)

    run_all = args.demo == "all"

    if run_all or args.demo == "and2":
        demo_and2(args.save_plots)
        print()

    if run_all or args.demo == "and3":
        demo_and3(args.save_plots)
        print()

    if run_all or args.demo == "activations":
        demo_activations(args.save_plots)
        print()

    if run_all or args.demo == "xor":
        demo_xor(args.save_plots)
        print()

    if run_all or args.demo == "visualizer":
        demo_visualizer(args.save_plots)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
