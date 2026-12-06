"""Eigenstates of the linear problem (g=0).
"""

import numpy as np
from scipy.linalg import eigh

from s03_weights import hermite_weight, convenient_weight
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

    # Double well V = x^4 - 5x^2 (kappa = 1), reference of Fernandez and Garcia (2014).
    def double_well(x):
        return x**4 - 5 * x**2

    reference = np.array([-3.4101427612398295, -3.2506753622892360,
                          0.6389195637838381, 2.5812162706174515])

    hermite = hermite_weight(kappa)                         # inside the class: Nq = N + 2 is exact
    convenient = convenient_weight(kappa, a4=1.0)           # outside the class: Nq found by testing

    energies_h, _, certified_h = solve_linear(double_well, kappa, hermite, 50, 52, 4, 16.0, 600)
    energies_c1, _, certified_c1 = solve_linear(double_well, kappa, convenient, 20, 22, 4, 8.0, 400)
    energies_c2, _, certified_c2 = solve_linear(double_well, kappa, convenient, 20, 40, 4, 8.0, 400)

    print("hermite,    N = 50, Nq = 52:", np.abs(energies_h - reference) / np.abs(reference))
    print("convenient, N = 20, Nq = 22:", np.abs(energies_c1 - reference) / np.abs(reference))
    print("convenient, N = 20, Nq = 40:", np.abs(energies_c2 - reference) / np.abs(reference))
    print(f"certified: {certified_h:.1e}, {certified_c1:.1e}, {certified_c2:.1e}")     # Expected: ~1e-14.