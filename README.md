# Neural Network from Scratch

A clean, well-structured implementation of neural networks built from the ground up using NumPy, plus a Keras example.

---

## What's Inside

| Demo | Description |
|------|-------------|
| **AND-2** | 2-input AND gate learned by a from-scratch NumPy neural network |
| **AND-3** | 3-input AND gate — same network, extended to 3 features |
| **Activations** | Plots of Sigmoid, Tanh, ReLU, Leaky ReLU, Sign and Step functions |
| **XOR (Keras)** | XOR gate solved with a `keras.Sequential` model |
| **Visualizer** | Standalone showcase of every visualisation panel |

---

## Project Structure

```
neural_network_from_scratch/
├── main.py                        # Entry point – run all demos or pick one
├── requirements.txt
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── neural_network.py          # From-scratch 2-layer NN (NumPy only)
│   ├── activation_functions.py    # Sigmoid, Tanh, ReLU, Leaky ReLU, Sign, Step
│   ├── visualizer.py              # All visualisation tools
│   └── keras_xor.py               # Keras Sequential model for XOR
└── notebooks/
    └── neural_network_from_scratch.ipynb
```

---

## Quick Start

```bash
# 1. Clone / download the project
git clone <your-repo-url>
cd neural_network_from_scratch

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run all demos
python main.py

# 5. Run a specific demo
python main.py --demo and2
python main.py --demo and3
python main.py --demo activations
python main.py --demo xor
python main.py --demo visualizer   # visualizer showcase only

# 6. Save plots to plots/ instead of displaying them
python main.py --save-plots
```

> **Note:** The XOR Keras demo requires TensorFlow (`tensorflow>=2.13`).  
> The NumPy demos and activation plots work without it.

---

## Module Reference

### `src.visualizer`

```python
from src.visualizer import Visualizer

viz = Visualizer(nn, X, Y, losses=losses, title="AND-2 Gate")

viz.plot_loss_curve()          # training loss vs epoch
viz.plot_decision_boundary()   # 2-D classification boundary
viz.plot_network_diagram()     # architecture with colour-coded weights
viz.plot_weight_heatmaps()     # W1 and W2 as heatmaps with cell values
viz.plot_activation_maps()     # hidden activations + output probs per sample
viz.plot_prediction_bars()     # predicted probability vs ground-truth per sample
viz.plot_dashboard()           # all panels in one figure

viz.plot_all()                 # shortcut – run every plot
viz.plot_all(save_dir="plots") # or save every plot as PNG
```

| Method | What it shows |
|--------|--------------|
| `plot_loss_curve` | Loss decreasing over training epochs |
| `plot_decision_boundary` | Learned classification region (2-D inputs only) |
| `plot_network_diagram` | Nodes + edges with weight thickness/colour |
| `plot_weight_heatmaps` | W1 and W2 matrices as red–blue heatmaps |
| `plot_activation_maps` | Hidden layer activations and output probabilities |
| `plot_prediction_bars` | Per-sample confidence bars (green = correct) |
| `plot_dashboard` | All of the above in one compact figure |

---

### `src.neural_network`

```python
from src.neural_network import NeuralNetwork

nn = NeuralNetwork(input_features=2, hidden_neurons=2, output_features=1, seed=42)
losses = nn.train(X, Y, epochs=100_000, learning_rate=0.01, verbose=True)
predictions = nn.predict(X)
```

| Method | Description |
|--------|-------------|
| `forward(X, Y)` | Forward pass, returns `(cost, cache, A2)` |
| `backward(X, Y, cache)` | Back-prop, returns gradient dict |
| `update(gradients, lr)` | In-place weight update |
| `train(X, Y, epochs, lr)` | Full training loop, returns loss array |
| `predict(X)` | Binary predictions (0 or 1) |

---

### `src.activation_functions`

```python
from src.activation_functions import sigmoid, relu, leaky_relu, tanh, plot_activations

plot_activations()                          # display
plot_activations(save_path="my_plot.png")   # save to file
```

Available functions: `sigmoid`, `sign_function`, `step_function`, `relu`, `leaky_relu`, `tanh`.

---

### `src.keras_xor`

```python
from src.keras_xor import build_model, train_model, evaluate_model

model   = build_model(hidden_units=16)
history = train_model(model, epochs=1000)
evaluate_model(model)
```

---

## Concepts Covered

- **Forward propagation** – weighted sums and sigmoid activations
- **Binary cross-entropy loss**
- **Backpropagation** – chain rule, gradient calculation
- **Gradient descent** – weight update rule
- **Activation functions** – their shapes and use cases
- **Keras Sequential API** – building and training a model in a few lines

---


