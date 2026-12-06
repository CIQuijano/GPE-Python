"""Galerkin matrix of the weighted method.
"""

import numpy as np

from s02_polynomials import evaluate
from s01_quadrature import gauss_rule

def hamiltonian(alpha, beta, N, Nq, kappa, E_w, residual): 
    """Galerkin matrix H (N x N), computed with the Gauss rule of Nq nodes.

    H_kl = E_w delta_kl + kappa Q_G[p_k' p_l'] + Q_G[(V - V_w) p_k p_l],
    where residual(x) = V(x) - V_w(x).
    """
    x, sigma = gauss_rule(alpha[:Nq], beta[:Nq])                # rule Q_G: nodes x_i, weights sigma_i 
    P, dP = evaluate(alpha, beta, x, N)                         # P[i, k] = p_k(x_i), dP[i, k] = p_k'(x_i)

    kinetic = dP.T @ (sigma[:, None] * dP)                      # Q_G[p_k' p_l']
    potential = P.T @ ((sigma * residual(x))[:, None] * P)      # Q_G[(V - V_w) p_k p_l]

    H = E_w * np.eye(N) + kappa * kinetic + potential 
    return 0.5 * (H + H.T)                                      # remove rounding asymmetry


if __name__ == "__main__":
    # Exact recurrence coefficients of w^2 = exp(-x^2).
    N = 4
    Nq = N + 2

    k = np.arange(Nq)
    alpha = np.zeros(Nq)                                    # alpha_k = 0 (even weight)
    beta = k / 2.0                                          # beta_k = k/2 
    beta[0] = np.sqrt(np.pi)                                # beta_0 = total mass

    np.set_printoptions(precision=3, suppress=True)

    # Check 1: harmonic oscillator, V - V_w = 0.
    def zero(x):
        return np.zeros_like(x)                             # one zero per node

    # Check 2: double well V = x^4 - 5x^2, residual x^4 - 6x^2.
    def double_well_residual(x):
        return x**4 - 6 * x**2
    
    print(hamiltonian(alpha, beta, N, Nq, 1.0, 1.0, zero))                      # Expected: diag(1, 3, 5, 7).
    print(hamiltonian(alpha, beta, N, Nq, 1.0, 1.0, double_well_residual))      # Expected H_00 = 1 + 3/4 - 6/2 = -1.25.