"""Galerkin matrix of the weighted method.
"""

import numpy as np

from s02_polynomials import evaluate
from s01_quadrature import gauss_rule

def hamiltonian(alpha, beta, N, Nq, kappa, E_w, residual): 
    """Computed Galerkin matrix
        H~_kl = E_w delta_kl + kappa Q_G[p_k' p_l'] + Q_G[(V - V_w) p_k p_l].

    alpha, beta : recurrence coefficients of the measure w^2 dx (at least Nq of each).
    N           : basis size (p_0, ..., p_{N-1}).
    Nq          : number of Gauss nodes of the rule Q_G.
    kappa, E_w  : kinetic coefficient and auxiliary energy of the weight.
    residual    : function x -> V(x) - V_w(x).
    """
    x, sigma = gauss_rule(alpha[:Nq], beta[:Nq])                # rule Q_G: nodes x_i, weights sigma_i 
    P, dP = evaluate(alpha, beta, x, N)                         # P[i, k] = p_k(x_i), dP[i, k] = p_k'(x_i)

    kinetic = dP.T @ (sigma[:, None] * dP)                      # Q_G[p_k' p_l']
    potential = P.T @ ((sigma * residual(x))[:, None] * P)      # Q_G[(V - V_w) p_k p_l]

    H = E_w * np.eye(N) + kappa * kinetic + potential 
    return 0.5 * (H + H.T)                                      # remove rounding asymmetry