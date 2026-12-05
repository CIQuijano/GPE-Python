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


if __name__ == "__main__":
    kappa = 2.0
    w, V_w, E_w = hermite_weight(kappa)

    x = np.array([0.0, 1.0, 2.5])
    h = 1e-4

    second_derivative = (w(x + h) - 2 * w(x) + w(x - h)) / h**2
    left_side = -kappa * second_derivative + V_w(x) * w(x)

    print("E_w:", E_w)
    print("H_w w / w:", left_side / w(x))


