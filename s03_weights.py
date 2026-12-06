"""Stage 1 of the algorithm: the weight w, with its auxiliary potential V_w and energy E_w."""

import numpy as np 
from scipy.special import erf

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

def convenient_weight(kappa, a4, b=1.0):
    """Convenient weight w = exp(-Phi/2), Phi = b x^2 exp(-a^2 x^2) + gamma x^3 erf(a x).

    b is the parameter beta of the thesis (renamed: beta is used for the recurrence).
    V_w = E_w - (kappa/2) Phi'' + (kappa/4) Phi'^2, with E_w = 0.
    """
    gamma = (2.0 / 3.0) * np.sqrt(a4 / kappa)               # cubic decay of the ground state
    a = 2 * gamma / (np.sqrt(np.pi) * b)                    # cancels the x^4 term of Phi at 0
    c = 2 * a / np.sqrt(np.pi)                              # erf'(a x) = c exp(-a^2 x^2)

    def Phi(x):
        return b * x**2 * np.exp(-a**2 * x**2) + gamma * x**3 * erf(a * x)

    def dPhi(x):
        g = np.exp(-a**2 * x**2)
        return (b * 2 * x * (1 - a**2 * x**2) * g
                + gamma * (3 * x**2 * erf(a * x) + c * x**3 * g))

    def d2Phi(x):
        g = np.exp(-a**2 * x**2)
        return (b * (2 - 10 * a**2 * x**2 + 4 * a**4 * x**4) * g
                + gamma * (6 * x * erf(a * x) + 6 * c * x**2 * g - 2 * a**2 * c * x**4 * g))

    def w(x):
        return np.exp(-Phi(x) / 2)

    def V_w(x):
        return -0.5 * kappa * d2Phi(x) + 0.25 * kappa * dPhi(x)**2

    E_w = 0.0                                               # free: it cancels in H
    return w, V_w, E_w

if __name__ == "__main__":
    # Check: -kappa w'' + V_w w = E_w w, with w'' by finite differences.
    kappa = 2.0
    x = np.array([0.0, 1.0, 2.5])
    h = 1e-4

    for name, weight in (("hermite", hermite_weight(kappa)),
                         ("convenient", convenient_weight(kappa, a4=1.0))):
        
        w, V_w, E_w = weight
        second_derivative = (w(x + h) - 2 * w(x) + w(x - h)) / h**2
        left_side = -kappa * second_derivative + V_w(x) * w(x)
        print(name, "E_w:", E_w, "\n H_w w / w:", left_side / w(x))           # Expected: E_w at every x.

    # Check: V_w ~ a_4 x^4 for the convenient weight.
    w, V_w, E_w = convenient_weight(kappa, a4=1.0)
    x_far = np.array([5.0, 10.0, 20.0])
    print("V_w / (a_4 x^4):", V_w(x_far) / x_far**4)                        # Expected: tends to 1.


