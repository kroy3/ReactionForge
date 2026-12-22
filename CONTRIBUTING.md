# Contributing to ReactionForge

Bug reports and pull requests are welcome. For a new model component or a change to training, open an issue first.

## Setup

You need Python 3.10 or newer. This is the CPU setup the automated tests use:

```bash
git clone https://github.com/kroy3/ReactionForge.git
cd ReactionForge
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric rdkit pandas numpy scikit-learn tqdm matplotlib seaborn pytest
python -m pytest tests -q
```

## Where things are

Edit the code in `src/`, `scripts/` and `tests/`. The Python files in the main folder and in `models/` are older copies that the scripts and tests don't use.

The [user guide](docs/USER_GUIDE.md) lists what is and isn't implemented.

## Reporting a bug

Include the command you ran, the full error, your Python, PyTorch and PyTorch Geometric versions, and a few example rows if it involves your data.

## Pull requests

- Keep each one to a single change, and say why it's needed.
- Add or update tests in `tests/` for new behavior.
- If results could change, give the numbers before and after, with the command, data split and seed.
- Never report a placeholder value as a result. Unfinished code should raise an error.
- If you change the docs, build them: `pip install -r docs/requirements.txt`, then `sphinx-build -W -b html docs docs/_build/html`.

## Where to start

- Remove the older copies of the code from the main folder and `models/`.
- Run the benchmark on splits 1 to 9. The README reports split 0 only.
- Make `scripts/train.py` read the YAML files in `configs/`.
- Implement the search in `scripts/hyperopt.py`.

By contributing, you agree that your work is released under the project's [MIT license](LICENSE).
