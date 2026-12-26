import math

import pytest

from chessgpt.engine import Value


def check(f, *xs, h=1e-6):
    """Compare backward() with a centered finite difference for every input."""
    vals = [Value(x) for x in xs]
    f(*vals).backward()
    for i, v in enumerate(vals):
        up = [Value(x + h * (i == j)) for j, x in enumerate(xs)]
        down = [Value(x - h * (i == j)) for j, x in enumerate(xs)]
        expected = (f(*up).data - f(*down).data) / (2 * h)
        assert v.grad == pytest.approx(expected, rel=1e-4, abs=1e-6), f"input {i}"


def test_add_forward():
    assert (Value(2.0) + Value(-3.0)).data == -1.0
    assert (Value(2.0) + 1).data == 3.0


def test_mul_forward():
    assert (Value(2.0) * Value(-3.0)).data == -6.0
    assert (Value(2.0) * 4).data == 8.0


def test_other_ops_forward():
    assert (Value(3.0) ** 2).data == 9.0
    assert Value(1.0).exp().data == pytest.approx(math.e)
    assert Value(0.5).tanh().data == pytest.approx(math.tanh(0.5))


def test_add_backward():
    check(lambda a, b: a + b, 2.0, -3.0)


def test_mul_backward():
    check(lambda a, b: a * b, 2.0, -3.0)


def test_pow_backward():
    check(lambda a: a**3, 2.0)
    check(lambda a: a**-1, 2.0)


def test_exp_backward():
    check(lambda a: a.exp(), 0.7)


def test_tanh_backward():
    check(lambda a: a.tanh(), 0.7)


def test_same_value_used_twice():
    check(lambda a: a + a, 3.0)
    check(lambda a: a * a, 3.0)


def test_shared_node_deep_in_graph():
    def f(a, b):
        c = a * b
        d = c + a
        return (c * d + d.tanh()) * c

    check(f, 0.5, -0.8)


def test_neuron_expression():
    check(lambda x1, x2, w1, w2, b: (x1 * w1 + x2 * w2 + b).tanh(), 2.0, 0.5, -0.3, 1.0, 0.4)


def test_tanh_matches_exp_version():
    a, b = Value(0.6), Value(0.6)
    y1 = a.tanh()
    e = (2 * b).exp()
    y2 = (e - 1) / (e + 1)
    y1.backward()
    y2.backward()
    assert y1.data == pytest.approx(y2.data)
    assert a.grad == pytest.approx(b.grad)
