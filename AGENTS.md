# Working in firstgrad

A tiny neural network library, built from scratch to learn how models learn

## Run the tests

You need Python 3.10 or newer. There is nothing to install.

```bash
python3 -m unittest discover -s tests -t .
```

The tests take about a minute, because the network is built from scratch. Every test should pass before you start and after you finish.

## Where things are

- `firstgrad/`: the code (the package)
- `tests/`: the tests
- `examples/`: worked examples

## Before you commit

- Make sure the tests pass.
- Put changes people will notice in `CHANGELOG.md`.
- No dependencies: the library stays plain Python.
- A number in the README comes from a run you can repeat. A result that showed no benefit still goes in.
