"""State dimensions of the augmented-state filters that are not simulated
(quoted in the settings of the numerical study).

Quadratic Kalman filter (Monfort, Renne and Roussellet, 2015): the state is
stacked with its second-order products, [x; vech(x x')], of size n(n+3)/2
(n + n^2 with vec instead of vech).

Immersion (Berkane, Theodosis, Hamel and Dimarogonas, 2023): the state is
extended by the smallest set of quadratic forms that contains the output forms
and is invariant under the dynamics, i.e. the observability space of the
pair (vech(Q_j), A (x) A) on the space of quadratic forms.  For the discrete
model, x[k+1]' X x[k+1] = x[k]' A'XA x[k] + noise terms, so the space is the
Krylov space of the output forms Q_j = [g_j; 0][g_j; 0]' under X -> A'XA.

In modal coordinates x = V z the operator multiplies the coefficient of
z_a z_b by lambda_a lambda_b, so the dimension is the sum, over the distinct
products lambda_a lambda_b, of the rank of the output coefficients on that
product.  The count is cross-checked by an orthogonalized Krylov iteration on
small versions of the same cable model.

Berkane et al. work in continuous time, where the operator is X -> Ac'X + X Ac
with eigenvalues s_a + s_b.  The nominal plant is the exact discretization
A_d = expm(Ac dt), whose eigenvalue products exp((s_a + s_b) dt) coincide
exactly where the sums do, so the discrete and the continuous counts are the
same: with uniform damping the two modal coordinates of every mode give
s_a + s_b = -c_d/rho (also with the variable effective tension T_eff, since
the stiffness K is symmetric), so these 40 products share one eigenvalue and
the ten output forms reach only 10 directions of them.  Forward Euler, printed
as a diagnostic, separates them by O(dt^2).

Prints its results; writes no files.  Runtime is a few seconds.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cable_model as cm  # noqa: E402


def output_forms(model):
    gauge = model["G"]
    nodes = gauge.shape[1]
    rows = np.hstack([gauge, np.zeros_like(gauge)])
    return [np.outer(r, r) for r in rows], 2 * nodes


def modal_dimension(A, forms, n, tol=1e-10, rank_tol=1e-9):
    """Dimension of the smallest A'(.)A-invariant space containing the forms."""
    lam, V = np.linalg.eig(A)
    iu = np.triu_indices(n)
    prod = (lam[:, None] * lam[None, :])[iu]
    coeff = np.array([(V.T @ Q @ V)[iu] for Q in forms])
    scale = np.abs(coeff).max()
    used = np.zeros(prod.size, dtype=bool)
    dim = 0
    for i in range(prod.size):
        if used[i]:
            continue
        same = (~used) & (np.abs(prod - prod[i]) <= tol)
        used |= same
        # rank tolerance relative to the largest coefficient.  With the
        # effective tension T_eff = T + EA u_bar'^2 the highest modes of the
        # grid lie above the cutoff of the low-tension midspan and are confined
        # near the ends, so their coefficients on the gauges decay
        # exponentially (down to rounding); the count is then mildly
        # tolerance dependent, and main() prints it for three tolerances.
        dim += np.linalg.matrix_rank(coeff[:, same], tol=rank_tol * scale)
    gaps = np.abs(prod[:, None] - prod[None, :])
    np.fill_diagonal(gaps, np.inf)
    weakest = np.abs(coeff).max(axis=0).min() / scale
    return dim, float(gaps.min()), float(weakest)


def krylov_dimension(A, forms, n, tol=1e-8):
    """Same count by an orthogonalized Krylov iteration (small models only)."""
    iu = np.triu_indices(n)
    weight = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))

    def vech(X):
        return X[iu] * weight

    def unvech(v):
        X = np.zeros((n, n))
        X[iu] = v / weight
        return X + np.triu(X, 1).T

    basis, queue = [], [vech(Q) for Q in forms]
    while queue:
        v = queue.pop(0)
        size = np.linalg.norm(v)
        for _ in range(2):
            for b in basis:
                v = v - (b @ v) * b
        if np.linalg.norm(v) > tol * size:
            v = v / np.linalg.norm(v)
            basis.append(v)
            X = unvech(v)
            queue.append(vech(A.T @ X @ A))
    return len(basis)


def main():
    model = cm.build_model()
    forms, n = output_forms(model)
    nodes, channels = n // 2, len(forms)
    full = n * (n + 1) // 2
    print("BENCHMARK: n = %d states, %d displacements, m = %d channels" % (n, nodes, channels))
    print("   second-order products of the state      n(n+1)/2 = %d" % full)
    print("   quadratic Kalman filter, vech form       n(n+3)/2 = %d  (vec form n+n^2 = %d)"
          % (n + full, n + n * n))
    used = np.abs(np.array([Q[:nodes, :nodes][np.triu_indices(nodes)] for Q in forms])).max(axis=0)
    print("   products of the displacements            N(N+1)/2 = %d; the %d output forms use %d of them"
          % (nodes * (nodes + 1) // 2, channels, np.count_nonzero(used)))
    dim, gap, weakest = modal_dimension(model["Ad"], forms, n)
    print("   immersion: invariant space of the output forms = %d of %d "
          "(smallest gap between eigenvalue products %.1e, weakest coefficient %.1e)"
          % (dim, full, gap, weakest))
    print("   immersion state dimension                n + %d = %d  (nominal model, exact discretization)"
          % (dim, n + dim))
    print("   sensitivity to the rank tolerance (relative to the largest coefficient): "
          + ", ".join("%g: %d" % (rt, modal_dimension(model["Ad"], forms, n, rank_tol=rt)[0])
                      for rt in (1e-12, 1e-10, 1e-9, 1e-6)))
    edim = modal_dimension(np.eye(n) + model["config"].time_step * model["Ac"], forms, n)[0]
    print("   diagnostic: forward-Euler discretization of the same model, invariant space %d, "
          "state dimension n + %d = %d" % (edim, edim, n + edim))
    cdim = modal_dimension(expm(model["Ac"] * model["config"].time_step), forms, n)[0]
    print("   immersion, continuous-time model (Berkane et al.): invariant space %d, "
          "state dimension n + %d = %d" % (cdim, cdim, n + cdim))

    print("CROSS-CHECK on small versions of the cable model (dt = 0.1 s)")
    for small_nodes, small_channels in ((4, 2), (5, 2), (8, 4), (10, 2)):
        cfg = replace(cm.DEFAULT, nodes=small_nodes, channels=small_channels,
                      length=cm.DEFAULT.length * (small_nodes + 1) / (cm.DEFAULT.nodes + 1),
                      time_step=0.1)
        small = cm.build_model(cfg)
        small_forms, small_n = output_forms(small)
        print("   n = %2d, m = %d: n(n+1)/2 = %3d, modal count %3d, Krylov count %3d"
              % (small_n, small_channels, small_n * (small_n + 1) // 2,
                 modal_dimension(small["Ad"], small_forms, small_n)[0],
                 krylov_dimension(small["Ad"], small_forms, small_n)))


if __name__ == "__main__":
    main()
