# tiny-gpt

A GPT written and trained from scratch, starting from a scalar autograd engine.

**Status:** in progress. The autograd engine and MLP come first, then the transformer.

## Layout

```
tinygpt/
  engine.py    scalar autograd: Value and backpropagation
  nn.py        Neuron, Layer, MLP and a gradient descent loop
tests/         gradients checked against finite differences
```

## Setup

```bash
pip install -e ".[dev]"
pytest
```
