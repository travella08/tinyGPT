import random

from chessgpt.engine import Value


class Neuron:
    """tanh(w . x + b)"""

    def __init__(self, nin):
        """
        Args:
            nin: number of inputs

        Weights self.w and bias self.b are drawn uniformly from [-1, 1].
        """
        raise NotImplementedError

    def __call__(self, x):
        """
        Args:
            x: list of nin numbers or Values

        Returns:
            one Value
        """
        raise NotImplementedError

    def parameters(self):
        """All trainable Values: weights, then bias."""
        raise NotImplementedError


class Layer:
    """nout independent neurons that all see the same input."""

    def __init__(self, nin, nout):
        raise NotImplementedError

    def __call__(self, x):
        """Returns a list of nout Values, or a single Value when nout is 1."""
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError


class MLP:
    """Layers applied one after another. MLP(3, [4, 4, 1]) has 3 inputs and 1 output."""

    def __init__(self, nin, nouts):
        raise NotImplementedError

    def __call__(self, x):
        raise NotImplementedError

    def parameters(self):
        raise NotImplementedError


def train(model, xs, ys, lr=0.05, epochs=100):
    """
    Full-batch gradient descent on the summed squared error.

    Args:
        model: an MLP with one output
        xs: list of input lists
        ys: list of target numbers
        lr: learning rate
        epochs: number of steps

    Returns:
        list of the loss (plain floats) at each step
    """
    raise NotImplementedError
