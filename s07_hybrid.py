"""Hybrid weight: Rayleigh-Ritz core matched to a WKB tail.
"""

import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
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

def tail(kappa, V, dV, E, x_match, x_outer):
    """Decaying solution of -kappa phi'' + V phi = E phi on [x_match, x_outer].

    Integrated inward from x_outer, where the WKB form gives
    phi = 1,  phi'/phi = -p - V'/(4 kappa p^2),  p = sqrt((V - E)/kappa).
    Returns a function x -> (phi(x), phi'(x)).
    """
    p = np.sqrt((V(x_outer) - E) / kappa)                   # local momentum at x_outer
    start = [1.0, -p - dV(x_outer) / (4 * kappa * p**2)]    # WKB initial condition

    def rhs(x, y):
        return [y[1], (V(x) - E) / kappa * y[0]]            # phi' = y1,  phi'' = (V - E) phi / kappa

    solution = solve_ivp(rhs, (x_outer, x_match), start, method="DOP853",
                         rtol=1e-13, atol=1e-300, dense_output=True)   # inward: x decreases
    return solution.sol

if __name__ == "__main__":
    # Double well V = x^4 - 5x^2 (kappa = 1).
    def V(x):
        return x**4 - 5 * x**2

    def dV(x):
        return 4 * x**3 - 10 * x

    E0 = -3.4101427612398295                                # Fernandez and Garcia (2014)

    # Check 1: E_core must decrease to E_0 from above.
    for M in (5, 15, 30):
        E_core, c = core(1.0, 0.0, -5.0, 1.0, M)
        print(f"M = {M:2d}: E_core - E_0 = {E_core - E0:.1e}")         # Expected: positive, decreasing.

    # Check 2: inward integration forgets the starting point.
    x_match = 3.5
    phi_7 = tail(1.0, V, dV, E_core, x_match, 7.0)
    phi_8 = tail(1.0, V, dV, E_core, x_match, 8.0)
    log_7 = phi_7(x_match)[1] / phi_7(x_match)[0]           # phi'/phi at x_match, start at 7
    log_8 = phi_8(x_match)[1] / phi_8(x_match)[0]           # phi'/phi at x_match, start at 8
    print(f"phi'/phi at x_match: {log_7:.15f}, {log_8:.15f}")             # Expected: equal.