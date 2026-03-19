"""
neural_network.py

A minimal, from-scratch two-layer neural network built with NumPy.
Part of the Neural Network from Scratch project.

Supports:
  - Arbitrary input / hidden / output dimensions
  - Sigmoid activations throughout
  - Binary cross-entropy loss
  - Gradient-descent weight updates

Typical usage

    from src.neural_network import NeuralNetwork
    import numpy as np

    X = np.array([[0,0],[0,1],[1,0],[1,1]]).T   # shape (2, 4)
    Y = np.array([[0,0,0,1]])                    # AND labels, shape (1, 4)

    nn = NeuralNetwork(input_features=2, hidden_neurons=2, output_features=1)
    losses = nn.train(X, Y, epochs=100_000, learning_rate=0.01)
    predictions = nn.predict(X)
"""

import numpy as np


# ---------------------------------------------------------------------------
# Activation
# ---------------------------------------------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    """Element-wise sigmoid: σ(z) = 1 / (1 + e^-z)."""
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Neural Network
# ---------------------------------------------------------------------------

class NeuralNetwork:
    """
    A single-hidden-layer neural network trained with gradient descent.

    Parameters
    ----------
    input_features : int
        Number of input features.
    hidden_neurons : int
        Number of neurons in the hidden layer.
    output_features : int
        Number of output neurons.
    seed : int | None
        Random seed for reproducibility (None = no seed).
    """

    def __init__(
        self,
        input_features: int,
        hidden_neurons: int,
        output_features: int,
        seed: int | None = None,
    ) -> None:
        if seed is not None:
            np.random.seed(seed)

        self.params: dict[str, np.ndarray] = {
            "W1": np.random.randn(hidden_neurons, input_features),
            "b1": np.zeros((hidden_neurons, 1)),
            "W2": np.random.randn(output_features, hidden_neurons),
            "b2": np.zeros((output_features, 1)),
        }

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self, X: np.ndarray, Y: np.ndarray
    ) -> tuple[float, tuple, np.ndarray]:
        """
        Run a forward pass and compute binary cross-entropy loss.

        Parameters
        ----------
        X : ndarray, shape (input_features, m)
        Y : ndarray, shape (output_features, m)

        Returns
        -------
        cost : float
        cache : tuple  – intermediate values needed for back-prop
        A2 : ndarray   – output activations
        """
        m = X.shape[1]
        W1, b1 = self.params["W1"], self.params["b1"]
        W2, b2 = self.params["W2"], self.params["b2"]

        Z1 = np.dot(W1, X) + b1
        A1 = sigmoid(Z1)
        Z2 = np.dot(W2, A1) + b2
        A2 = sigmoid(Z2)

        cache = (Z1, A1, W1, b1, Z2, A2, W2, b2)

        # Binary cross-entropy
        log_probs = np.multiply(np.log(A2), Y) + np.multiply(np.log(1 - A2), (1 - Y))
        cost = float(-np.sum(log_probs) / m)

        return cost, cache, A2

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(
        self, X: np.ndarray, Y: np.ndarray, cache: tuple
    ) -> dict[str, np.ndarray]:
        """
        Compute gradients via back-propagation.

        Parameters
        ----------
        X : ndarray, shape (input_features, m)
        Y : ndarray, shape (output_features, m)
        cache : tuple  – output of forward()

        Returns
        -------
        gradients : dict  – keys dW1, db1, dW2, db2
        """
        m = X.shape[1]
        Z1, A1, W1, b1, Z2, A2, W2, b2 = cache

        dZ2 = A2 - Y
        dW2 = np.dot(dZ2, A1.T) / m
        db2 = np.sum(dZ2, axis=1, keepdims=True)

        dA1 = np.dot(W2.T, dZ2)
        dZ1 = np.multiply(dA1, A1 * (1 - A1))
        dW1 = np.dot(dZ1, X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m

        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

    # ------------------------------------------------------------------
    # Parameter update
    # ------------------------------------------------------------------

    def update(
        self, gradients: dict[str, np.ndarray], learning_rate: float
    ) -> None:
        """Gradient-descent parameter update (in-place)."""
        for key in ("W1", "b1", "W2", "b2"):
            self.params[key] -= learning_rate * gradients[f"d{key}"]

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epochs: int = 100_000,
        learning_rate: float = 0.01,
        verbose: bool = False,
        log_every: int = 10_000,
    ) -> np.ndarray:
        """
        Train the network.

        Parameters
        ----------
        X : ndarray, shape (input_features, m)
        Y : ndarray, shape (output_features, m)
        epochs : int
        learning_rate : float
        verbose : bool   – print loss at each log_every step
        log_every : int  – print interval when verbose=True

        Returns
        -------
        losses : ndarray, shape (epochs,)
        """
        losses = np.zeros(epochs)

        for i in range(epochs):
            cost, cache, _ = self.forward(X, Y)
            gradients = self.backward(X, Y, cache)
            self.update(gradients, learning_rate)
            losses[i] = cost

            if verbose and (i + 1) % log_every == 0:
                print(f"  Epoch {i + 1:>7}/{epochs}  |  loss = {cost:.6f}")

        return losses

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Run inference and return binary predictions.

        Parameters
        ----------
        X : ndarray, shape (input_features, m)

        Returns
        -------
        predictions : ndarray of 0/1, shape (output_features, m)
        """
        _, _, A2 = self.forward(X, np.zeros((self.params["W2"].shape[0], X.shape[1])))
        return (A2 > threshold).astype(float)
