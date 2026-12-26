import random

from chessgpt.engine import Value
from chessgpt.nn import MLP, Layer, Neuron, train


def test_neuron():
    n = Neuron(3)
    assert len(n.parameters()) == 4
    assert all(-1 <= p.data <= 1 for p in n.parameters())
    out = n([1.0, 2.0, 3.0])
    assert isinstance(out, Value) and -1 < out.data < 1


def test_layer():
    assert len(Layer(3, 4)([1.0, 2.0, 3.0])) == 4
    assert isinstance(Layer(3, 1)([1.0, 2.0, 3.0]), Value)
    assert len(Layer(3, 4).parameters()) == 16


def test_mlp_parameter_count():
    # (3+1)*4 + (4+1)*4 + (4+1)*1
    assert len(MLP(3, [4, 4, 1]).parameters()) == 41


def test_every_parameter_gets_a_gradient():
    random.seed(0)
    m = MLP(3, [4, 4, 1])
    m([1.0, -2.0, 0.5]).backward()
    assert all(p.grad != 0 for p in m.parameters())


def test_training_fits_four_points():
    random.seed(1337)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    model = MLP(3, [4, 4, 1])
    losses = train(model, xs, ys, lr=0.05, epochs=200)
    assert len(losses) == 200
    assert losses[-1] < 0.05
    assert all((model(x).data > 0) == (y > 0) for x, y in zip(xs, ys))
