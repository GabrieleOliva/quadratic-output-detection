"""Running-filter example in which the curvature bias is decisive.

Two states, x1 fast and x2 slow, one channel

    x+ = diag(a1, a2) x + w,   y = x1 + (q/2) x2^2 + omega,

so the curvature acts along x2, a direction the linear part of the channel does
not see (the non-aligned case discussed after the proposition on when the
correction is needed).  The filter updates x2 only through the linearized term
q*x2_hat, which vanishes quickly in the proposed filter, so the prediction
error of x2 is close to the open-loop Gaussian error and the Gaussian
hypothesis of the one-step moment result holds approximately; beta = q P22 / 2
is large against sqrt(S), and the centred quadratic part is strongly
correlated in time.

Monitors compared on event-free data (single-window false alarms, alpha=0.005):
  raw      first-order EKF, uncentred innovation, Sigma_M = S/M
  ekf1     first-order EKF, beta subtracted in the test, Sigma_M = S/M
  ekf2     second-order prediction, Sigma_M = S/M
  ekf2+    second-order prediction, Sigma_M from the autocovariances of the
           centred innovation, as in the remark on the windowed test: linear
           part white with variance S; quadratic part psi with autocovariance
           (q^2 P22^2/2) a2^(2r), passed through the filter by which the gain
           feeds it back, g_0 = 1, g_i = -a1 K1 f^(i-1), f = a1 (1 - K1)
  ekf2q    same filter, Sigma_M from the quadratic part alone (g_i = 0 for
           i >= 1): an overestimate of the above, kept for comparison only
and a persistent step on x1 of amplitude d is used for detection power.

This is the non-aligned example of the innovation section of the paper.
Standard errors are computed across chains (windows of one chain overlap).
Outputs ../data/nonaligned_example.csv (its table of single-window false-alarm
rates) and, from test_only_mean, ../data/nonaligned_mean.csv (the mean -0.178
and the 14% quoted in the example).
"""
import csv
from pathlib import Path

import numpy as np
try:
    from scipy.linalg import solve_discrete_are
    from scipy.stats import chi2, ncx2
except ImportError:            # numpy-only equivalents of the three functions used
    import math
    from statistics import NormalDist
    from types import SimpleNamespace

    def solve_discrete_are(a, b, q, r):
        X = q.copy()
        for _ in range(5000):
            G = a.T @ X @ b
            X = a.T @ X @ a - G @ np.linalg.solve(r + b.T @ X @ b, G.T) + q
        return X

    chi2 = SimpleNamespace(ppf=lambda p, df: NormalDist().inv_cdf(0.5 + 0.5 * p)**2)       # df = 1
    ncx2 = SimpleNamespace(sf=lambda x, df, nc: 0.5 * math.erfc((math.sqrt(x) - math.sqrt(nc)) / math.sqrt(2))
                           + 0.5 * math.erfc((math.sqrt(x) + math.sqrt(nc)) / math.sqrt(2)))  # df = 1

import sys
DATA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data"
A1, A2, SW, R = 0.5, 0.95, 1.0, 1.0
CHAINS, STEPS, BURN = 20000, 3000, 400
WINDOWS = (1, 10, 50, 200)
ALPHA = 0.005


def frozen(q):
    A = np.diag([A1, A2]); C = np.array([[1.0, 0.0]])
    P = solve_discrete_are(A.T, C.T, SW * np.eye(2), np.array([[R]]))
    S = (C @ P @ C.T)[0, 0] + R
    K = (P @ C.T / S)[:, 0]
    Xi = (C @ np.linalg.solve(np.eye(2) - A, A @ K[:, None]))[0, 0]
    beta = 0.5 * q * P[1, 1]
    gq = 0.5 * q**2 * P[1, 1]**2          # variance of the centred quadratic part
    return P, S, K, Xi, beta, gq


def window_cov_quadratic_only(S, gq, M):
    """Window covariance from the quadratic part alone (no feedback through the
    gain): Upsilon(0) = S + gq, Upsilon(r) = gq a2^(2r).  Overestimates window_cov."""
    r = np.arange(1, M)
    return (M * (S + gq) + 2 * np.sum((M - r) * gq * A2**(2 * r))) / M**2


def autocov(S, gq, K1, rmax, L=80):
    """Autocovariances Upsilon(0..rmax) of the centred innovation on the
    frozen-gain recursion.  The innovation is a white part of variance S plus
    sum_i g_i psi_{k-i}, with Cov(psi_k, psi_{k-r}) = gq a2^(2|r|), g_0 = 1 and
    g_i = -a1 K1 f^(i-1), f = a1 (1 - K1): the quadratic part and its feedback
    through the gain (L terms; f^L is negligible)."""
    g = np.concatenate(([1.0], -A1 * K1 * (A1 * (1 - K1))**np.arange(L)))
    i = np.arange(g.size)
    gg = g[:, None] * g[None, :]
    ups = np.array([gq * np.sum(gg * A2**(2.0 * np.abs(r - i[:, None] + i[None, :])))
                    for r in range(rmax + 1)])
    ups[0] += S
    return ups


def window_cov(S, gq, M, K1):
    """Window covariance of the remark on the windowed test,
    Sigma_M = M^-2 sum_{|r|<M} (M - |r|) Upsilon(r)."""
    ups = autocov(S, gq, K1, M - 1)
    r = np.arange(1, M)
    return (M * ups[0] + 2 * np.sum((M - r) * ups[1:])) / M**2


def run(q, method, d=0.0, seed=5):
    rng = np.random.default_rng(seed)
    P_s, S_s, K_s, Xi, beta_s, gq = frozen(q)
    x = rng.standard_normal((CHAINS, 2)) * np.sqrt(SW / (1 - np.array([A1, A2])**2))
    xh = x + rng.standard_normal((CHAINS, 2)) @ np.linalg.cholesky(P_s).T
    Pp = np.broadcast_to(P_s, (CHAINS, 2, 2)).copy()
    Wmax = max(WINDOWS)
    ring = np.zeros((CHAINS, Wmax)); sums = {M: np.zeros(CHAINS) for M in WINDOWS}
    exc = {M: np.zeros(CHAINS) for M in WINDOWS}; looks = 0
    gam = chi2.ppf(1 - ALPHA, 1)
    if method == "ekf2+":
        full = {M: window_cov(S_s, gq, M, K_s[0]) for M in WINDOWS}
    elif method == "ekf2q":
        full = {M: window_cov_quadratic_only(S_s, gq, M) for M in WINDOWS}
    for k in range(STEPS):
        y = x[:, 0] + 0.5 * q * x[:, 1]**2 + rng.standard_normal(CHAINS) * np.sqrt(R)
        H = np.stack([np.ones(CHAINS), q * xh[:, 1]], axis=1)
        beta = 0.5 * q * Pp[:, 1, 1]
        e = y - (xh[:, 0] + 0.5 * q * xh[:, 1]**2)
        PH = np.einsum("rij,rj->ri", Pp, H)
        S = np.einsum("ri,ri->r", H, PH) + R
        K = PH / S[:, None]
        et = e if method == "raw" else e - beta
        upd = e - beta if method.startswith("ekf2") else e
        xf = xh + K * upd[:, None]
        Pf = Pp - np.einsum("ri,rj->rij", K, PH)
        sl = k % Wmax
        old = ring[:, sl].copy(); ring[:, sl] = et
        for M in WINDOWS:
            sums[M] += et - ((ring[:, (k - M) % Wmax] if M < Wmax else old) if k >= M else 0.0)
        if k >= BURN:
            for M in WINDOWS:
                var = full[M] if method in ("ekf2+", "ekf2q") else S / M
                exc[M] += (sums[M] / M)**2 / var > gam
            looks += 1
        x = x * np.array([A1, A2]) + rng.standard_normal((CHAINS, 2)) * np.sqrt(SW)
        x[:, 0] += d
        xh = xf * np.array([A1, A2])
        Pp = np.einsum("i,rij,j->rij", np.array([A1, A2]), Pf, np.array([A1, A2])) + SW * np.eye(2)[None]
    # rate, and its standard error across the independent chains
    return {M: (float(exc[M].sum()) / (looks * CHAINS),
                float(np.std(exc[M] / looks, ddof=1) / np.sqrt(CHAINS))) for M in WINDOWS}


def test_only_mean(q=0.1, seed=11):
    """Mean of the test innovation of the 'test only' monitor (first-order filter,
    beta subtracted in the test) against eq:closedloop-bias, and the false-alarm
    rate that this mean alone would give with white innovations.
    Output ../data/nonaligned_mean.csv."""
    rng = np.random.default_rng(seed)
    P_s, S_s, K_s, Xi, beta_s, gq = frozen(q)
    a = np.array([A1, A2])
    x = rng.standard_normal((CHAINS, 2)) * np.sqrt(SW / (1 - a**2))
    xh = x + rng.standard_normal((CHAINS, 2)) @ np.linalg.cholesky(P_s).T
    Pp = np.broadcast_to(P_s, (CHAINS, 2, 2)).copy()
    acc, n = 0.0, 0
    for k in range(STEPS):
        y = x[:, 0] + 0.5 * q * x[:, 1]**2 + rng.standard_normal(CHAINS) * np.sqrt(R)
        H = np.stack([np.ones(CHAINS), q * xh[:, 1]], axis=1)
        beta = 0.5 * q * Pp[:, 1, 1]
        e = y - (xh[:, 0] + 0.5 * q * xh[:, 1]**2)
        PH = np.einsum("rij,rj->ri", Pp, H)
        S = np.einsum("ri,ri->r", H, PH) + R
        K = PH / S[:, None]
        if k >= BURN:
            acc += float(np.mean(e - beta)); n += 1
        xf = xh + K * e[:, None]
        Pf = Pp - np.einsum("ri,rj->rij", K, PH)
        x = x * a + rng.standard_normal((CHAINS, 2)) * np.sqrt(SW)
        xh = xf * a
        Pp = np.einsum("i,rij,j->rij", a, Pf, a) + SW * np.eye(2)[None]
    pred = (1.0 / (1.0 + Xi) - 1.0) * beta_s
    rows = []
    for M in WINDOWS:
        fa_mean_only = ncx2.sf(chi2.ppf(1 - ALPHA, 1), 1, M * pred**2 / S_s)
        rows.append(dict(q=q, M=M, mean_sim=acc / n, mean_pred=pred, fa_mean_only=fa_mean_only))
        print(f"q={q} M={M:3d} test-only mean {acc / n:.4f} (eq:closedloop-bias {pred:.4f}); "
              f"false-alarm rate from the mean alone {fa_mean_only:.4f}")
    with open(DATA / "nonaligned_mean.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


def main():
    rows = []
    for q in (0.05, 0.1):
        P_s, S_s, K_s, Xi, beta_s, gq = frozen(q)
        res = {m: run(q, m) for m in ("raw", "ekf1", "ekf2", "ekf2+", "ekf2q")}
        for M in WINDOWS:
            sur = ncx2.sf(chi2.ppf(1 - ALPHA, 1), 1, M * (beta_s / (1 + Xi))**2 / S_s)
            row = dict(q=q, M=M, beta_ratio=beta_s / np.sqrt(S_s), Xi=Xi,
                       theta=np.sqrt(gq / S_s), fa_raw=res["raw"][M][0], pred_raw=sur,
                       fa_ekf1=res["ekf1"][M][0], fa_ekf2=res["ekf2"][M][0],
                       fa_ekf2_full=res["ekf2+"][M][0],
                       se_raw=res["raw"][M][1], se_ekf1=res["ekf1"][M][1], se_ekf2=res["ekf2"][M][1],
                       se_ekf2_full=res["ekf2+"][M][1],
                       fa_ekf2_quadonly=res["ekf2q"][M][0], se_ekf2_quadonly=res["ekf2q"][M][1],
                       M_SigmaM_full=M * window_cov(S_s, gq, M, K_s[0]),
                       M_SigmaM_quadonly=M * window_cov_quadratic_only(S_s, gq, M))
            rows.append(row)
            print(f"q={q} M={M:3d} beta/sqrtS={row['beta_ratio']:.3f} Xi={Xi:.2f} theta={row['theta']:.2f} | "
                  f"raw {row['fa_raw']:.4f} (pred {sur:.4f})  ekf1 {row['fa_ekf1']:.4f}  "
                  f"ekf2(S/M) {row['fa_ekf2']:.4f}  ekf2(full) {row['fa_ekf2_full']:.5f} "
                  f"+- {row['se_ekf2_full']:.5f}  [quadratic part alone {row['fa_ekf2_quadonly']:.4f}]", flush=True)
    with open(DATA / "nonaligned_example.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    test_only_mean()


if __name__ == "__main__":
    main()
