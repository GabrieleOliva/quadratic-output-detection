"""Exactness of the semidefinite relaxation of the attacker problem.

Random instances of max d'Vd subject to d'Wd <= eta, ||d||^2 <= D0 are solved
in the lifted form with cvxpy; the script reports the largest numerical rank of
the optimal Sigma and the gap to the deterministic attack recovered from its
leading eigenvector.  This is the classical rank bound for homogeneous
quadratic programs with two constraints (Ye and Zhang, 2003), recorded here as
a numerical check of the exactness of the relaxation stated in the attacker
section of the paper.

Prints its results; writes no files.  Requires cvxpy with the SCS solver (the
only script that does).
"""
import numpy as np
import cvxpy as cp


def sdp(V, W, eta, D0):
    nd = V.shape[0]
    Sig = cp.Variable((nd, nd), symmetric=True)
    cons = [Sig >> 0, cp.trace(W @ Sig) <= eta, cp.trace(Sig) <= D0]
    pr = cp.Problem(cp.Maximize(cp.trace(V @ Sig)), cons)
    pr.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
    return pr.value, Sig.value


rng = np.random.default_rng(7)
max_rank, worst_gap, ntr = 0, 0.0, 150
for _ in range(ntr):
    nd = int(rng.integers(2, 7))
    Ar = rng.standard_normal((nd, nd)); V = Ar @ Ar.T
    kk = int(rng.integers(1, nd+1))
    Br = rng.standard_normal((kk, nd)); Wm = Br.T @ Br
    et, d0 = float(rng.uniform(0.1, 3.0)), float(rng.uniform(0.1, 3.0))
    val, Sg = sdp(V, Wm, et, d0)
    if Sg is None or val is None or val < 1e-8:
        continue
    ev = np.linalg.eigvalsh(Sg)
    r = int(np.sum(ev > 1e-6*max(ev.max(), 1e-12)))
    max_rank = max(max_rank, r)
    # deterministic attack recovered from the leading eigenvector
    lam, U = np.linalg.eigh(Sg)
    d = U[:, -1]
    wq, vq = d @ Wm @ d, d @ V @ d
    a2 = min(d0, et/wq) if wq > 1e-12 else d0
    worst_gap = max(worst_gap, (val - a2*vq)/val)
print("SDP TIGHTNESS over %d random instances: max rank of the optimal "
      "Sigma = %d | worst relative gap to the deterministic attack recovered "
      "from its leading eigenvector = %.2e" % (ntr, max_rank, worst_gap))

