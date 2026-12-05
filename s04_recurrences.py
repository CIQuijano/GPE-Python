"""Stage 2 of the algorithm: recurrence coefficients of a measure density(x)dx

discretize : replaces the continuous measure by a discrete one (Gauss-Legendre on [-L, L]).
lanczos    : Lanczos algorithm on the discrete measure (Algorithm 2 of the thesis).  
"""
import numpy as np

from s01_quadrature import legendre_rule

def discretize(density, L, nd): 
    """Discrete measure sum_i nu_i delta_{zeta_i} approximating density(x) dx on [-L, L].
    
    Returns (zeta, nu): Gauss-Legendre nodes and the masses nu_i = g_i * density(zeta_i).
    """
    zeta, g = legendre_rule(nd, -L, L)
    return zeta, g * density(zeta)

def lanczos(zeta, nu, K): 
    """Recurrence coefficients alpha_0,...,alpha_{K-1}, beta_0,...,beta_{K-1} of the discrete
    measure  sum_i nu_i delta_{zeta_i}, by the Lanczos algorithm with 
    A = diag(zeta) and h_0 = sqrt(nu / beta_0).
    """
    alpha  = np.zeros(K)
    beta = np.zeros(K)
    beta[0] = np.sum(nu)                    # beta_0 = total mass
    h_prev = np.zeros_like(zeta)            # h_{-1} = 0
    h = np.sqrt(nu / beta[0])               # h_0, unit vector
    gamma = 1.0                             # gamma_0 (multiplies h_{-1} = 0)
    for i in range(K):
        alpha[i] = h @ (zeta * h)           # alpha_i = h_i^T A h_i 
        if i == K - 1:
            break
        h_new = (zeta - alpha[i]) * h - gamma * h_prev      # (A - alpha_i I) h_i - gamma_i h_{i-1}
        gamma = np.linalg.norm(h_new)                       # gamma_{i+1} = sqrt(beta_{i+1})
        if gamma == 0:
            return alpha[:i + 1], beta[:i + 1]
        beta[i + 1] = gamma**2
        h_prev = h
        h = h_new / gamma                        # h_{i+1}
    return alpha, beta

def recurrence_coefficients(density, K, L, nd):
    """Certified recurrence coefficients of the measure density(x) dx.

    The measure is discretized on [-L, L] with nd Gauss-Legendre points,
    and the Lanczos algorithm gives K coefficients. The computation is
    repeated on a wider and finer grid (1.25 L, 1.25 nd). The largest
    difference between the two results estimates the error.

    Returns alpha, beta and the error estimate.
    """
    zeta, nu = discretize(density, L, nd)
    alpha, beta = lanczos(zeta, nu, K)
    zeta_fine, nu_fine = discretize(density, 1.25 * L, int(1.25 * nd))
    alpha_fine, beta_fine = lanczos(zeta_fine, nu_fine, K)
    error_alpha = np.max(np.abs(alpha - alpha_fine))                    # Absolute difference 
    error_beta = np.max(np.abs(beta - beta_fine) / beta_fine)           # relative difference 
    return alpha, beta, max(error_alpha, error_beta)

if __name__ == "__main__":
    # Check with the Hermite weight, whose coefficients are known exactly:
    #   w^2 = exp(-x^2):    beta_0 = sqrt(pi),    beta_k = k/2
    #   w^4 = exp(-2 x^2):  beta_0 = sqrt(pi/2),  beta_k = k/4
    from s03_weights import hermite_weight

    w, V_w, E_w = hermite_weight(kappa=1.0)

    def w2(x):
        return w(x)**2

    def w4(x):
        return w(x)**4

    K = 40
    nd = 400
    k = np.arange(K)

    exact_w2 = k / 2.0
    exact_w2[0] = np.sqrt(np.pi)
    exact_w4 = k / 4.0
    exact_w4[0] = np.sqrt(np.pi / 2)

    # L = 12 is wide enough. L = 8 cuts off part of w^2 that the
    # high-degree polynomials still see; the certification must detect it.
    for L in (12.0, 8.0):
        alpha, beta, certified = recurrence_coefficients(w2, K, L, nd)
        true_error = np.max(np.abs(beta - exact_w2) / exact_w2)
        print(f"L = {L}, w^2: certified {certified:.1e}, true {true_error:.1e}")

        alpha, beta, certified = recurrence_coefficients(w4, K, L, nd)
        true_error = np.max(np.abs(beta - exact_w4) / exact_w4)
        print(f"L = {L}, w^4: certified {certified:.1e}, true {true_error:.1e}")

