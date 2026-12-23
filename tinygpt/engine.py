import math


class Value:
    """
    A single number that remembers how it was computed.

    Attributes:
        data: the number itself
        grad: d(output)/d(this value), filled in by output.backward()
        _prev: the Values this one was computed from
        _backward: function that passes this node's grad on to the nodes in _prev
    """

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        """self + other, where other is a Value or a plain number."""
        raise NotImplementedError

    def __mul__(self, other):
        """self * other, where other is a Value or a plain number."""
        raise NotImplementedError

    def __pow__(self, k):
        """self ** k, where k is a plain int or float (not a Value)."""
        raise NotImplementedError

    def exp(self):
        """e ** self"""
        raise NotImplementedError

    def tanh(self):
        """tanh(self)"""
        raise NotImplementedError

    def backward(self):
        """Backpropagate from self, filling in .grad for every Value it depends on."""
        raise NotImplementedError

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return -self + other

    def __rtruediv__(self, other):
        return self**-1 * other
