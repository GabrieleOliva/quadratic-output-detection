"""
Verification of the gain-free characterization of the undetectable set, and of
the principal angles of the stealthy subspace quoted in the paper.

Four checks are performed.

  1. The Sherman-Morrison-Woodbury identity behind the gain-independence lemma,
         C*(I-F)^{-1} = (I + Xi)^{-1} C*(I-A)^{-1},   Xi = C*(I-A)^{-1} A K,
     is verified numerically for the frozen filter at two operating points.  It
     implies ker(C*(I-F)^{-1} B_d) = ker(C*(I-A)^{-1} B_d), so the undetectable
     set does not depend on the filter gain.

  2. The factorization behind the collocation result,
         C*(x*) = Lambda(x*) C*(0),
         Lambda = diag(1 + (g_j' x*)/alpha_j),
     is checked exactly, and the largest principal angle between the null
     spaces of C*(0) and C*(x*) is reported.

  3. The signature of a persistent additive output bias.  Substituting the
     factorization of check 1 into the bias-rejection corollary gives the
     compact form mu_b = (I + Xi)^{-1} b, which is nonzero for every b != 0:
     an output bias is not absorbed by the estimator.  Both forms are evaluated
     and compared.

  4. The largest principal angle between the stealthy subspaces
         U(x*) = ker(C*(x*) (I-A)^{-1} B_d)
     at rest and under preload is reported, for collocated and for
     non-collocated channels.  This is the quantity that the paper cites when
     comparing the two sensing layouts, and by the lemma of check 1 it may be
     computed from the steady-state map alone, with no reference to the gain.

The static preload is scaled so that the largest gauge slope reaches 0.10,
about four times the peak slope of the 100 N/m event of the main study and
inside the moderate-rotation range assumed by the sensing model.

Prints its results; writes no files.  Runtime is a few seconds.
"""
import numpy as np
from cable_model import DEFAULT, build_model, make_gauge, steady_filter

# --------------------------- plant, as in the main study -------------------
MODEL = build_model(DEFAULT)
L, N, dt = DEFAULT.length, DEFAULT.nodes, DEFAULT.time_step
dx = MODEL["dx"]
rho, tension, damping = (
    DEFAULT.mass_density,
    DEFAULT.tension,
    DEFAULT.distributed_damping,
)
K_stiff, Ac, Bc = MODEL["K"], MODEL["Ac"], MODEL["Bc"]   # nominal T_eff = T + EA u_bar'^2
Ad, Bd = MODEL["Ad"], MODEL["Bd"]
I2N = np.eye(2*N)
ImA_inv = np.linalg.solve(I2N - Ad, I2N)

m, k_eps = DEFAULT.channels, DEFAULT.transduction
spacing = N // m
ch_idx = [j*spacing for j in range(m)]
Sigma_w = MODEL["Sigma_w"]
R0 = MODEL["R"]


def make_G(indices):
    """Gauge-length slope operator for channels starting at the given nodes."""
    return make_gauge(indices, nodes=N, length=L)


def C_star(Gc, ELLc, xstar):
    """Output matrix linearized at the operating point xstar."""
    s = Gc @ xstar[:N]
    return np.hstack([k_eps*(ELLc + np.diag(s) @ Gc), np.zeros((m, N))])


def riccati(Cc, Rc):
    """Steady-state gain and innovation covariance from the stabilizing DARE."""
    Pp, Kc, Sc = steady_filter(MODEL, Cc, Rc)
    return Kc, Sc


def kernel_basis(X, tol=1e-9):
    """Orthonormal basis of the null space of X, from its SVD."""
    _, s, Vt = np.linalg.svd(X)
    r = int(np.sum(s > tol*s.max()))
    return Vt[r:].T


def max_principal_angle(B1, B2):
    """Largest principal angle, in degrees, between two subspaces."""
    Q1, _ = np.linalg.qr(B1)
    Q2, _ = np.linalg.qr(B2)
    sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return np.degrees(np.arccos(np.clip(sv.min(), -1.0, 1.0)))


# --------------------------- operating points ------------------------------
G = make_G(ch_idx)
ALPHA = MODEL["ALPHA"]
ELL_col = MODEL["ELL"]                              # diag(alpha) @ G
# Non-collocated sensing: fibre at 0.5 m from the neutral axis (stress level),
# whose linear row picks up the bending strain r u'' (cable_model).
from cable_model import fibre_offset_sensitivity
ELL_non = fibre_offset_sensitivity(MODEL, 0.5)

shape = np.sin(np.pi*(np.arange(N) + 1)/(N + 1))
x_unit = ImA_inv @ (Bd @ shape)
TARGET_SLOPE = 0.10
x_star = (TARGET_SLOPE/np.abs(G @ x_unit[:N]).max())*x_unit

C0 = C_star(G, ELL_col, np.zeros(2*N))
C1 = C_star(G, ELL_col, x_star)
C0n = C_star(G, ELL_non, np.zeros(2*N))
C1n = C_star(G, ELL_non, x_star)

print("preload calibrated to a maximum gauge slope of %.3f"
      % np.abs(G @ x_star[:N]).max())

# --------------------------- 1. the Woodbury identity ----------------------
print("\nGAIN-INDEPENDENCE IDENTITY")
print("   C*(I-F)^-1 = (I+Xi)^-1 C*(I-A)^-1,  Xi = C*(I-A)^-1 A K")
for tag, Cc in (("at rest", C0), ("under preload", C1)):
    Kc, _ = riccati(Cc, R0)
    Fc = Ad @ (I2N - Kc @ Cc)
    Xi = Cc @ ImA_inv @ Ad @ Kc
    lhs = Cc @ np.linalg.solve(I2N - Fc, I2N)
    rhs = np.linalg.solve(np.eye(m) + Xi, Cc @ ImA_inv)
    rel = np.linalg.norm(lhs - rhs)/np.linalg.norm(lhs)
    print("   %-14s relative residual = %.3e" % (tag, rel))

print("   consequence: ker of the two maps must coincide")
for tag, Cc in (("at rest", C0), ("under preload", C1)):
    Kc, _ = riccati(Cc, R0)
    Fc = Ad @ (I2N - Kc @ Cc)
    closed = Cc @ np.linalg.solve(I2N - Fc, Bd)
    steady = Cc @ ImA_inv @ Bd
    print("   %-14s angle(ker closed-loop, ker steady-state) = %.3e deg"
          % (tag, max_principal_angle(kernel_basis(closed),
                                      kernel_basis(steady))))

# --------------------------- 2. the collocation factorization --------------
print("\nCOLLOCATION FACTORIZATION")
Lam = 1.0 + (G @ x_star[:N]) / ALPHA
print("   C*(x*) = Lambda C*(0) holds exactly:", np.allclose(C1, np.diag(Lam) @ C0))
print("   relative gains 1 + g_j'x*/alpha_j in [%.3f, %.3f]"
      % (Lam.min(), Lam.max()))
print("   collocated     angle(ker C*(0), ker C*(x*)) = %.3e deg"
      % max_principal_angle(kernel_basis(C0), kernel_basis(C1)))
print("   non-collocated angle(ker C*(0), ker C*(x*)) = %.3f deg"
      % max_principal_angle(kernel_basis(C0n), kernel_basis(C1n)))


# --------------------------- 3. an output bias is not absorbed -------------
print("\nSIGNATURE OF A PERSISTENT OUTPUT BIAS")
K0, S0 = riccati(C0, R0)
F0 = Ad @ (I2N - K0 @ C0)
Xi0 = C0 @ ImA_inv @ Ad @ K0
b = np.ones(m)                                     # common-mode bias
mu_bracket = (np.eye(m) - C0 @ np.linalg.solve(I2N - F0, Ad @ K0)) @ b
mu_compact = np.linalg.solve(np.eye(m) + Xi0, b)
print("   b = 1_m")
print("   ||mu_b||, bracketed form  = %.6e" % np.linalg.norm(mu_bracket))
print("   ||mu_b||, (I+Xi)^-1 b     = %.6e" % np.linalg.norm(mu_compact))
print("   the two forms agree:", np.allclose(mu_bracket, mu_compact))
print("   median |mu_b| / sqrt(S_jj) = %.2f  (innovation standard deviations)"
      % np.median(np.abs(mu_bracket)/np.sqrt(np.diag(S0))))
print("   => nonzero, so the bias leaves an innovation mean and must be removed")

# --------------------------- 4. the stealthy subspace ----------------------
print("\nSTEALTHY SUBSPACE  U(x*) = ker( C*(x*) (I-A)^-1 B_d )")
for tag, Ca, Cb in (("collocated", C0, C1), ("non-collocated", C0n, C1n)):
    Ua = kernel_basis(Ca @ ImA_inv @ Bd)
    Ub = kernel_basis(Cb @ ImA_inv @ Bd)
    fmt = "%.3e deg" if tag == "collocated" else "%.3f deg"
    print(("   %-15s dim %d, angle(U(0), U(x*)) = " + fmt)
          % (tag, Ua.shape[1], max_principal_angle(Ua, Ub)))
