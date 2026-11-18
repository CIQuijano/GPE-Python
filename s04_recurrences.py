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

if __name__ == "__main__":
    # Check with the Hermite weight: w^2 = exp(-x^2) has beta_k = k/2, beta_0 = sqrt(pi);
    # w^4 = exp(-2 x^2) has beta_k = k/4, beta_0 = sqrt(pi/2).
    from s03_weights import hermite_weight

    w, V_w, E_w = hermite_weight(1.0)
    K, L, nd = 40, 12.0, 400
    k = np.arange(K)

    alpha, beta = lanczos(*discretize(lambda x: w(x)**2, L, nd), K)
    exact = k / 2.0
    exact[0] = np.sqrt(np.pi)
    print(f"w^2: max |alpha| = {np.max(np.abs(alpha)):.1e}, max|beta - exact| = {np.max(np.abs(beta - exact)):.1e}")

    alpha, beta = lanczos(*discretize(lambda x: w(x)**4, L, nd), K)
    exact = k / 4.0
    exact[0] = np.sqrt(np.pi / 2)

    alpha, beta = lanczos(*discretize(lambda x: w(x)**4, L, nd), K)
    exact = k / 4.0
    exact[0] = np.sqrt(np.pi / 2)
    print(f"w^4: max|alpha| = {np.max(np.abs(alpha)):.1e}, max |beta - exact| = {np.max(np.abs(beta - exact)):.1e}")





