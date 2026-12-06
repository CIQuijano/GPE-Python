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

def solve_linear(V, kappa, weight, N, Nq, M, L, nd):
    """Lowest M wigenpairs of -kappa d^2/dx^2 + V with the given weight.

    weight = (w, V_w, E_w). Return energies, vectors and the certification of the recurrence coefficients.
    """
    w, V_w, E_w = weight

    def w2(x):
        return w(x)**2

    def residual(x):
        return V(x) - V_w(x)

    alpha, beta, certified = recurrence_coefficients(w2, Nq, L, nd)             # stage 2: recurrences 
    H = hamiltonian(alpha, beta, N, Nq, kappa, E_w, residual)                   # stages 3-4: Gauss rule, matrix
    energies, vectors = linear_states(H, M)                                     # stage 5: eigenvalues
    return energies, vectors, certified

if __name__ == "__main__":
    kappa = 1.0
    weight = hermite_weight(kappa)                                              # stage 1: weight

    # Check 1: harmonic oscillator V = kappa^2, exact energies kappa (2n + 1). 
    def harmonic(x):
        return kappa * x**2

    # Check 2: double well V = x^4 - 5x^2, reference of Fernandez and Garcia (2004)
    def double_well(x):
        return x**4 - 5 * x**2    

    reference = np.array([-3.4101427612398295, -3.2506753622892360,
                          0.6389195637838381, 2.5812162706174515])

    energies_1, _, certified_1 = solve_linear(harmonic, kappa, weight, 20, 22, 4, 16.0, 600)
    energies_2, _, certified_2 = solve_linear(double_well, kappa, weight, 50, 52, 4, 16.0, 600)

    exact = kappa * (2 * np.arange(4) + 1)
    error_1 = np.max(np.abs(energies_1 - exact))
    error_2 = np.abs(energies_2 - reference) / np.abs(reference)

    print(f"harmonic:    certified {certified_1:.1e}, error {error_1:.1e}")    # Expected: ~1e-14.
    print(f"double well: certified {certified_2:.1e}")                         # Expected: ~1e-14.
    print("relative errors:", error_2)                                         # Expected: ~1e-9 to 1e-8 (N = 50).