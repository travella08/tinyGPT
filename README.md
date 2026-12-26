# chess-gpt

A transformer built from scratch that learns chess purely from the text of games.

The model reads moves like `e4 e5 Nf3` and predicts what comes next. It is never told the rules and has no board or search. The main question is how much of chess it picks up anyway, measured by how often the moves it plays are legal.

**Status:** in progress. The autograd engine and MLP come first, then the transformer, then training on [Lichess games](https://database.lichess.org/).

## Layout

```
chessgpt/
  engine.py    scalar autograd: Value and backpropagation
  nn.py        Neuron, Layer, MLP and a gradient descent loop
tests/         gradients checked against finite differences
```

## Setup

```bash
pip install -e ".[dev]"
pytest
```

## Credits

The autograd engine follows the design of Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd).
