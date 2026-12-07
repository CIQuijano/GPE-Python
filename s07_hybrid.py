"""Hybrid weight: Rayleigh-Ritz core matched to a WKB tail.
"""

import numpy as np
from scipy.linalg import eigh
from s02_polynomials import evaluate

def hermite_functions(x, n):
    """Table h[i, k] = h_k(x_i) = w(x_i) p_k(x_i), k = 0, ..., n - 1."""
    x = np.asarray(x, dtype=float)
    k = np.arange(n)
    alpha = np.zeros(n)                                     # Hermite weight: alpha_k = 0
    beta = k / 2.0                                          # beta_k = k/2
    beta[0] = np.sqrt(np.pi)                                # beta_0 = total mass
    P, _ = evaluate(alpha, beta, x, n)                      # P[i, k] = p_k(x_i)
    return P * np.exp(-x**2 / 2)[:, None]                   # h_k = w p_k

def core(kappa, a0, a2, a4, M):
    """Rayleigh-Ritz ground state of -kappa d^2/dx^2 + V on span{h_0, h_2, ..., h_{2M-2}}.

    H = H_0 + a0 + (a2 - kappa) x^2 + a4 x^4,  H_0 h_n = 2 kappa (n + 1/2) h_n.
    Returns E_core and the coefficients c_m of w_core = sum_m c_m h_{2m}.
    """
    K = 2 * M + 2                                           # extra rows keep X^4 exact on the even block
    n = np.arange(K)
    X = np.diag(np.sqrt((n[1:]) / 2.0), 1)                  # x h_n = sqrt((n+1)/2) h_{n+1} + sqrt(n/2) h_{n-1}
    X = X + X.T
    X2 = X @ X                                              # matrix of x^2
    X4 = X2 @ X2                                            # matrix of x^4

    H = np.diag(2 * kappa * (n + 0.5)) + a0 * np.eye(K) + (a2 - kappa) * X2 + a4 * X4
    even = np.arange(0, 2 * M, 2)                           # indices 0, 2, ..., 2M - 2
    H_even = H[np.ix_(even, even)]                          # keep the even rows and columns

    energies, vectors = eigh(H_even)
    c = vectors[:, 0]                                       # lowest eigenvector
    if c[0] < 0:
        c = -c                                              # sign fixed by c_0 > 0
    return energies[0], c

if __name__ == "__main__":
    # Double well V = x^4 - 5x^2 (kappa = 1): E_core must decrease to E_0 from above.
    E0 = -3.4101427612398295                                # Fernandez and Garcia (2014)

    for M in (5, 15, 30):
        E_core, c = core(1.0, 0.0, -5.0, 1.0, M)
        print(f"M = {M:2d}: E_core - E_0 = {E_core - E0:.1e}")         # Expected: positive, decreasing.