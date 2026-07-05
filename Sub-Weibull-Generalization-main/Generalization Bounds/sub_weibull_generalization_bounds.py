import math
import random

# ============================================================
# 0) LaTeX-row printing helpers
# ============================================================

def fmt_eps_frac(eps: float) -> str:
    k = round(1.0 / eps)
    if abs(eps - 1.0 / k) < 1e-12:
        return f"1/{k}"
    return f"{eps:.6g}"

def print_latex_row(label: str, values, fmt):
    cells = [label] + [fmt(v) for v in values]
    print(" & ".join(cells) + r" \\")

# ============================================================
# 1) Model: Weibull survival  P(Z>t)=exp(-t^theta), t>=0
#    psi_theta(x)=exp(x^theta)-1
# ============================================================

def weibull_survival_sample(theta: float) -> float:
    """Inverse-CDF sampling for F(t)=1-exp(-t^theta)."""
    if theta <= 0:
        raise ValueError("theta must be > 0")
    u = random.random()
    while u == 0.0:
        u = random.random()
    return (-math.log(u)) ** (1.0 / theta)

def mc_E_norm(theta: float, n: int, seed: int = 2026) -> float:
    """Monte Carlo estimate of E|| (Z1,Z2) ||_2."""
    random.seed(seed)
    s = 0.0
    for _ in range(n):
        z1 = weibull_survival_sample(theta)
        z2 = weibull_survival_sample(theta)
        s += math.hypot(z1, z2)
    return s / n

# ============================================================
# 2) Method (ii): CM via Theorem Dudley (upper bound)
#
# Theorem Dudley:
#   E sup_{t in T} X_t <= 6 * C * K_theta * ∫_0^∞ [log N(T,d,eps)]^{1/theta} d eps
#
# For circle T=[0,2pi), arc-length metric d(φ1,φ2)=|φ1-φ2|,
# covering number:
#   N(T,d,eps) = ceil(pi/eps),  eps in (0,pi], and N=1 for eps>=pi.
#
# Integral becomes:
#   I_theta = ∫_0^pi [log ceil(pi/eps)]^{1/theta} d eps
#          = pi * Σ_{k=2}^∞ (log k)^{1/theta}/(k(k-1)).
#
# Process increment constant from your derivation:
#   ||X_{φ1}-X_{φ2}||_{psi_theta} <= C_proc * |φ1-φ2|
#   C_proc = sqrt(2) * D_theta * ||Z||_{psi_theta}.
#
# With psi_theta(x)=exp(x^theta)-1 and Z having survival exp(-t^theta),
# one gets exactly:  ||Z||_{psi_theta} = 2^{1/theta}.
# Here user fixes D_theta = 1.
#
# K_theta per your theorem:
#   x_theta = ((1-theta)/theta)^{1/theta}
#   K_theta = sup_{x>=2} [ log(1 + psi_theta(x_theta) + x) / log x ]^{1/theta}
# Since 1 + psi_theta(u) = exp(u^theta), and x_theta^theta=(1-theta)/theta,
# this becomes
#   K_theta = sup_{x>=2} [ log( x + exp((1-theta)/theta) ) / log x ]^{1/theta}.
# ============================================================

def psi_norm_Z(theta: float) -> float:
    """Exact: ||Z||_{psi_theta} = 2^{1/theta}."""
    return 2.0 ** (1.0 / theta)

def compute_K_theta(theta: float, x_max: float = 1e10, n_grid: int = 4000) -> float:
    """Numerical sup over x>=2 for K_theta (log-spaced grid)."""
    if not (0.0 < theta < 1.0):
        raise ValueError("Theorem Dudley assumes 0<theta<1.")
    c = math.exp((1.0 - theta) / theta)  # exp((1-theta)/theta)

    lo, hi = math.log(2.0), math.log(x_max)
    best = 0.0
    for i in range(n_grid):
        t = lo + (hi - lo) * (i / (n_grid - 1))
        x = math.exp(t)
        ratio = math.log(x + c) / math.log(x)
        val = ratio ** (1.0 / theta)
        if val > best:
            best = val
    return best

def dudley_circle_series(theta: float, tol: float = 1e-12, k_max: int = 5_000_000) -> float:
    """
    S(theta)=Σ_{k=2}^∞ (log k)^{1/theta}/(k(k-1))
    Truncate when term < tol (after a burn-in).
    """
    if theta <= 0:
        raise ValueError("theta must be > 0")
    s = 0.0
    for k in range(2, k_max + 1):
        term = (math.log(k) ** (1.0 / theta)) / (k * (k - 1))
        s += term
        if k > 2000 and term < tol:
            break
    return s

def compute_CM_dudley(theta: float, D_theta: float = 1.0, series_tol: float = 1e-12) -> float:
    """Compute CM upper bound via Theorem Dudley specialized to the circle."""
    if not (0.0 < theta < 1.0):
        raise ValueError("Theorem Dudley used here assumes 0<theta<1.")
    C_proc = math.sqrt(2.0) * D_theta * psi_norm_Z(theta)
    Kt = compute_K_theta(theta)
    series = dudley_circle_series(theta, tol=series_tol)
    integral = math.pi * series
    return 6.0 * C_proc * Kt * integral

# ============================================================
# 3) Method (iii): R\'enyi CMI via Theorem chaining (Rényi refinement)
#
# We use closed form (alpha=2):
#   I2([W]_k;S) = log(1 + (N-1)*eps^2), N=2^{k-1}.
#
# Then use the Rényi refinement (i) ("key1" in your statement):
#   E[X_W] <= C*e(T)*Σ_{k>=1} 2^{-(k-2)} [ 2^{1/theta} (I2 + C_{2,theta})^{1/theta} + 2 ].
#
# Here e(T)=pi (circle), and we use the same C_proc as above with D_theta=1.
# We keep C_{2,theta} as a parameter (default 0.0) because it depends on your Lemma constants.
# ============================================================

def compute_Renyi_CMI(theta: float,
                      eps: float,
                      D_theta: float = 1.0,
                      C2theta: float = 0.0,
                      Kmax: int = 60) -> float:
    eT = math.pi
    C_proc = math.sqrt(2.0) * D_theta * psi_norm_Z(theta)

    total = 0.0
    for k in range(1, Kmax + 1):
        N = 2 ** (k - 1)
        I2 = math.log(1.0 + (N - 1) * (eps ** 2))
        weight = 2.0 ** (-(k - 2))
        term = (2.0 ** (1.0 / theta)) * ((I2 + C2theta) ** (1.0 / theta)) + 2.0
        total += weight * term

    return C_proc * eT * total

# ============================================================
# 4) Method (iv): Exact positive (report positive value)
#   E|X_W| = eps * E|| (Z1,Z2) ||_2
# We estimate E||Z||_2 by Monte Carlo.
# ============================================================

def compute_exact_positive(theta: float, eps: float, E_norm: float) -> float:
    return eps * E_norm

# ============================================================
# 5) Main: output LaTeX-style table rows
# ============================================================

if __name__ == "__main__":
    theta = 0.5
    D_theta = 1.0  # user-fixed
    eps_list = [1/20, 1/30, 1/40, 1/50, 1/100, 1/200, 1/400]

    # (i) MI is infinite (theory)
    mi_vals = [r"$\infty$"] * len(eps_list)

    # (ii) CM via Theorem Dudley (computed)
    CM_val = compute_CM_dudley(theta, D_theta=D_theta, series_tol=1e-12)
    cm_vals = [CM_val] * len(eps_list)

    # (iii) R\'enyi CMI via Theorem chaining (computed)
    # Set C2theta according to your Lemma if you have an explicit value; keep 0.0 otherwise.
    C2theta = 0.0
    renyi_vals = [compute_Renyi_CMI(theta, eps, D_theta=D_theta, C2theta=C2theta, Kmax=60)
                  for eps in eps_list]

    # (iv) Exact positive (computed by MC)
    n_mc = 400000
    seed = 2026
    E_norm = mc_E_norm(theta, n=n_mc, seed=seed)
    exact_vals = [compute_exact_positive(theta, eps, E_norm) for eps in eps_list]

    # ---- Print rows in the requested LaTeX table style ----
    print_latex_row(r"\(\varepsilon\)", eps_list, fmt=lambda e: f"${fmt_eps_frac(e)}$")
    print(r"\hline")
    print_latex_row("MI", mi_vals, fmt=lambda s: s)
    print_latex_row("CM", cm_vals, fmt=lambda v: f"{v:.2f}")
    print_latex_row(r"R\'enyi CMI", renyi_vals, fmt=lambda v: f"{v:.2f}")
    print_latex_row(r"$\E[X_W]$", exact_vals, fmt=lambda v: f"{v:.3f}")

    # Diagnostics (comment out if you don't want extra lines)
    print("\n% Diagnostics:")
    print(f"% theta={theta}, D_theta={D_theta}")
    print(f"% CM(Dudley)={CM_val:.10f}")
    print(f"% MC estimate E||Z||_2 ≈ {E_norm:.10f}  (n={n_mc})")
    print(f"% K_theta (numeric sup) ≈ {compute_K_theta(theta):.10f}")
    print(f"% series S(theta)=Σ (log k)^(1/theta)/(k(k-1)) ≈ {dudley_circle_series(theta):.10f}")