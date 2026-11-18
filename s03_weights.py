"""Stage 1 of the algorithm: the weight w, with its auxiliary potential V_w and energy E_w."""

import numpy as np 

def hermite_weight(kappa):
    """Hermite weight w(x) = exp(-x^2/2), the ground state of -kappa d^2/dx^2 + kappa x^2. 
    Returns (w, V_w, W_w): the functions w(x) and V_w(x) = kappa x^2, and the number E_w = kappa.
    """
    def w(x):
        return np.exp(-x**2 / 2)

    def V_w(x):
        return kappa * x**2

    E_w = kappa
    return w, V_w, E_w



