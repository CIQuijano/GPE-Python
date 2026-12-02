# GPE-Python

Weighted Galerkin spectral methods for the one-dimensional Gross–Pitaevskii equation with quartic potential.

The code follows the algorithm of Chapter 3 of the master's thesis
*Weighted Galerkin spectral methods for the Gross–Pitaevskii equation with quartic potential*
(César Quijano, Cinvestav; advisor: Dr. Sergii Torba).

**Status:** work in progress. The linear problem ($g = 0$) with the Hermite weight is implemented.

## Files

Numbered in the order in which they were written.

| File | Contents |
|---|---|
| `s01_quadrature.py` | Gauss rules from recurrence coefficients |
| `s02_polynomials.py` | Orthonormal polynomials and their derivatives |
| `s03_weights.py` | Weight functions |
| `s04_recurrences.py` | Lanczos algorithm and certified recurrence coefficients |
| `s05_galerkin.py` | Galerkin matrix |
| `s06_linear.py` | Eigenstates of the linear problem |

## Setup

Requires Python 3.13, NumPy and SciPy. On Windows (PowerShell):

```
git clone https://github.com/CIQuijano/GPE-Python.git
cd GPE-Python
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy scipy
```

## Usage

```
python s06_linear.py
```