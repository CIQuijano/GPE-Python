"""Eigenstates of the linear problem (g=0).
"""

import numpy as np
from scipy.linalg import eigh

from s03_weights import hermite_weight
from s04_recurrences import recurrence_coefficients
from s05_galerkin import hamiltonian


def linear_states(H, M):
    """Lowest M eigenpairs of H.

    Column j of vectors holds the coefficients c_k of psi_N = w sum_k c_k p_k
    """
    energies, vectors = eigh(H)                 # ascending eigenvalues, orthonormal columns
    return energies[:M], vectors[:, :M]         # keep the lowest M         


if __name__ == "__main__":
    # Harmonic oscillator V = kappa x^2: exact energies kappa (2n + 1)
    kappa = 1.0
    N = 20
    Nq = N + 2

    def V(x):
        return kappa * x**2

    def w2(x):
        return w(x)**2

    def residual(x):
        return V(x) - V_w(x)
    
    w, V_w, E_w = hermite_weight(kappa)                                         # stage 1: weight
    alpha, beta, certified = recurrence_coefficients(w2, Nq, 12.0, 400)         # stage 2: recurrences
    H = hamiltonian(alpha, beta, N, Nq, kappa, E_w, residual)                   # stages 3-4: Gauss rule, matrix
    energies, vectors = linear_states(H, 4)                                     # stage 5: eigenvalues

    exact = kappa * (2 * np.arange(4) + 1)

    print(f"recurrences certified to {certified:.1e}")                          # Expected: ~1e-14
    print("computed:", energies)                                                
    print("exact:   ", exact)                                                   # Expected: [1. 3. 5. 7.]
    print(f"largest error: {np.max(np.abs(energies - exact)):.1e}")             # Expected: ~1e-14.