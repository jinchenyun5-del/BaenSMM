# Baen-SMM

Reference implementation of the **Bounded Asymmetric Elastic Net Support Matrix
Machine (Baen-SMM)**, a matrix classifier for noisy binary classification.

Baen-SMM replaces the hinge loss of the support matrix machine (SMM) with the
bounded asymmetric elastic net (Baen) loss. The loss is bounded, so the
influence of an individual training sample (including a mislabeled one) on the
decision function is capped, while its asymmetry keeps the model sensitive to
the minority class. The resulting non-convex problem is solved by a
concave-convex procedure (CCCP), whose convex subproblems are handled by ADMM;
the nuclear-norm subproblem has a closed-form singular-value-thresholding
solution.

## Installation

```bash
pip install -r requirements.txt
```

or, to install the package itself:

```bash
pip install -e .
```

Dependencies: `numpy`, `scipy`, `scikit-learn`, `osqp` (the quadratic
subproblems are solved with OSQP).

## Quick start

```bash
python examples/demo_synthetic.py
```

The script draws a small synthetic data set from two matrix-normal
distributions, trains the classifier on clean labels and on labels with 15%
flipped, and reports the test accuracy of both models:

```
Training on clean labels ...
  test accuracy: 84.50%
Training on labels with 15% flipped ...
  test accuracy: 75.25%

Accuracy drop caused by label noise: 9.25 percentage points
```

The hyperparameters in the example are fixed for brevity rather than tuned; a
grid search over `gamma`, `c`, `lambda_`, `tau` and `theta` usually improves the
result. The example is meant to show the API, not to reproduce the numbers of
the paper.

## Usage

```python
import numpy as np
from baensmm import BaenSMM

# X: (n_samples, p, q) array of matrix samples
# y: (n_samples,) array with labels in {-1, +1}
X_train, y_train = ..., ...
X_test, y_test = ..., ...

clf = BaenSMM(gamma=1.0, c=1.0, lambda_=5.0, tau=0.5, theta=0.5,
              cccp_epochs=100, admm_epochs=50, random_seed=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)     # labels in {-1, +1}
scores = clf.decision(X_test)    # tr(W^T X) + b
acc = clf.score(X_test, y_test)
```

### Parameters

| Parameter | Meaning |
|---|---|
| `gamma` | weight of the nuclear-norm regularizer |
| `c` | penalty of the loss term |
| `eta` | scale parameter of the Baen loss |
| `lambda_` | saturation parameter of the Baen loss |
| `tau` | asymmetry parameter of the pinball part, `0 < tau <= 1` |
| `theta` | convexity/concavity mixing parameter, `theta` in `[0, 1]` |
| `rho` | ADMM penalty parameter |
| `cccp_epochs` | maximum number of CCCP iterations |
| `admm_epochs` | maximum number of ADMM iterations per CCCP step |
| `epsilon` | convergence tolerance |
| `random_seed` | seed of the initialization |

`theta = 0` reduces the loss to the bounded quadratic (BQ) loss, while
`theta = 1` gives the asymmetric elastic net form.

### Fitted attributes

| Attribute | Meaning |
|---|---|
| `W` | coefficient matrix, shape `(p, q)` |
| `b` | intercept |
| `cccp_iters` | number of CCCP iterations performed |
| `admm_iterslist` | ADMM iterations used in each CCCP step |
| `X`, `y` | training data kept for reference |

`get_all_iters()` returns the two iteration counts as a dictionary.

## Repository structure

```
.
├── baensmm/
│   ├── __init__.py
│   └── model.py          # BaenSMM implementation
├── examples/
│   └── demo_synthetic.py # runnable synthetic example
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Notes

- Labels must be encoded as `-1` and `+1`; `0` is treated as `-1`.
- Every sample is a matrix, so `X` is a three-dimensional array of shape
  `(n_samples, p, q)`; no vectorization is needed.
- The intercept `b` is not regularized, which is standard for SMM-type models.
- The runtime is dominated by the `cccp_epochs * admm_epochs` iterations; for
  quick experiments reduce both numbers.

## Citation

If you use this code, please cite the corresponding paper:

```bibtex
@article{baensmm,
  title  = {Bounded Asymmetric Elastic Net Support Matrix Machine for
            Fault Diagnosis with Label Noise},
  author = {TODO},
  year   = {TODO},
  note   = {Manuscript}
}
```

## License

TODO: add a license file before publishing.
