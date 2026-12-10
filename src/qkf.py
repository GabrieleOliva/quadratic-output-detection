"""Quadratic Kalman filter (QKF) of Monfort, Renne and Roussellet (2015).

Reference: A. Monfort, J.-P. Renne, G. Roussellet, "A Quadratic Kalman
Filter", Journal of Econometrics 187 (2015) 43-56.

The cable model of the paper (``engine.Bench``) is

    x[k+1] = A x[k] + eps[k],        eps[k] = B_d w[k] ~ N(0, Q),  Q = B_d S_w B_d^T,
    y_j[k] = kappa * (ell_j^T u + 0.5 * q_s * (g_j^T u)^2) + omega_j[k],

with u = x[:N] the displacements.  The QKF works on the augmented state

    Z = [x ; vech(x x^T)]                       (n + n(n+1)/2 = n(n+3)/2 entries)

in which the measurement is linear,  y = Btil Z + omega,  and the transition is

    Z[k+1] = mu + Phi Z[k] + xi[k+1],
    mu  = [0 ; vech(Q)],     Phi = blockdiag(A, Phi_v),   Phi_v vech(X) = vech(A X A^T),
    xi  = [eps ; vech(u eps^T + eps u^T + eps eps^T - Q)],   u = A x[k].

The noise xi is a martingale difference whose conditional covariance
Sig(Z[k]) is affine in Z[k] (closed form, Gaussian eps):

    Var(eps)                         = Q
    Cov(eps_a, xi_(ij))              = ubar_i Q_aj + Q_ai ubar_j
    Cov(xi_(ij), xi_(kl))            = U_ik Q_jl + U_il Q_jk + U_jk Q_il + U_jl Q_ik
                                       + Q_ik Q_jl + Q_il Q_jk

with ubar = A x and U = A (x x^T) A^T, i.e. linear in the first and second
block of Z.  As in Monfort et al. (Sec. 3, Algorithm), the prediction step
uses Sig evaluated at the latest estimate Z[k|k]; because Sig is affine in Z
this is the conditional expectation E[Sig(Z[k]) | Y_k] whenever Z[k|k] is the
conditional mean.  The filter is the Kalman recursion on (Z, Phi, Btil) with
this state-dependent noise covariance:

    Z[k+1|k] = mu + Phi Z[k|k]
    P[k+1|k] = Phi P[k|k] Phi^T + Sig(Z[k|k])
    e[k]     = y[k] - Btil Z[k|k-1],     S[k] = Btil P[k|k-1] Btil^T + R
    K[k]     = P[k|k-1] Btil^T S[k]^-1,  Z[k|k] = Z[k|k-1] + K e,  P[k|k] = P - K S K^T

Optional projection (``project=True``, default): after each update the
implied conditional covariance C = mat(Z_v) - x_hat x_hat^T is projected on
the PSD cone (eigenvalue clipping) and Z_v is reset to vech(C_+ + x_hat
x_hat^T).  This keeps Sig(Z[k|k]) positive semidefinite, which in turn keeps
P[k+1|k] PSD.  The number of projections is counted.

``simulate_qkf`` mirrors ``engine.simulate`` exactly in its random draws
(common random numbers: the same seed gives the same plant and measurement
noise as the monitors of engine.py; the fingerprints fp_x, fp_v allow the check),
in the windowed test (T_k = M ebar^T S[k]^-1 ebar with S[k] the QKF's own
innovation covariance, M the window length) and in the bookkeeping of first crossings,
interval maxima and run-wise NEES.
"""
import numpy as np
from scipy.stats import chi2

import engine as eg


def vech_indices(n):
    """Row/column indices (i >= j, column-major) of the vech ordering."""
    I, J = [], []
    for j in range(n):
        for i in range(j, n):
            I.append(i)
            J.append(j)
    return np.array(I), np.array(J)


class QKF:
    """Augmented-state model of a ``engine.Bench`` (zero preload)."""

    def __init__(self, bench, project=True):
        self.b = bench
        self.project_flag = project
        n, N, m = bench.n, bench.N, bench.m
        self.n, self.N, self.m = n, N, m
        I, J = vech_indices(n)
        self.I, self.J = I, J
        nv = I.size
        self.nv = nv
        self.nz = n + nv
        A = bench.A
        # Phi_v: vech(A X A^T) for symmetric X, as a matrix on vech(X)
        Phi_v = np.zeros((nv, nv))
        for q in range(nv):
            a, c = I[q], J[q]
            if a == c:
                col = A[I, a] * A[J, a]
            else:
                col = A[I, a] * A[J, c] + A[I, c] * A[J, a]
            Phi_v[:, q] = col
        self.Phi_v = Phi_v
        Phi = np.zeros((self.nz, self.nz))
        Phi[:n, :n] = A
        Phi[n:, n:] = Phi_v
        self.Phi = Phi
        Q = bench.Qx
        self.Q = Q
        self.mu = np.concatenate([np.zeros(n), Q[I, J]])
        # measurement: y = Btil Z + omega
        Bt = np.zeros((m, self.nz))
        Bt[:, :N] = bench.kap * bench.ell
        disp = (I < N) & (J < N)
        for j in range(m):
            g = bench.G[j]
            w = np.where(I == J, 1.0, 2.0) * g[np.minimum(I, N - 1)] * g[np.minimum(J, N - 1)]
            w = np.where(disp, w, 0.0)
            Bt[j, n:] = 0.5 * bench.kap * bench.qs * w
        self.Bt = Bt
        self.R = bench.R
        # constant parts of the noise covariance (gathers of Q)
        self.Q_II = Q[np.ix_(I, I)]
        self.Q_IJ = Q[np.ix_(I, J)]
        self.Q_JI = Q[np.ix_(J, I)]
        self.Q_JJ = Q[np.ix_(J, J)]
        self.QQ = self.Q_II * self.Q_JJ + self.Q_IJ * self.Q_JI
        self.n_proj = 0          # runs x steps in which the projection was active
        self.n_upd = 0

    # ------------------------------------------------------------------
    def to_sym(self, zv):
        """Batch vech -> symmetric matrices, (r, nv) -> (r, n, n)."""
        r = zv.shape[0]
        X = np.zeros((r, self.n, self.n))
        X[:, self.I, self.J] = zv
        X[:, self.J, self.I] = zv
        return X

    def moment_cov(self, ubar, U, Q=None):
        """Covariance of [eps ; vech(u eps^T + eps u^T + eps eps^T)], batch.

        ``ubar`` (r, n) = E u, ``U`` (r, n, n) = E u u^T, u independent of
        eps ~ N(0, Q).  With Q = P, ubar = x_hat and U = x_hat x_hat^T it is the
        covariance of Z = [x; vech(x x^T)] for x ~ N(x_hat, P).
        """
        I, J, n = self.I, self.J, self.n
        r = ubar.shape[0]
        if Q is None:
            Q = self.Q
            Q_II, Q_IJ, Q_JI, Q_JJ, QQ = self.Q_II, self.Q_IJ, self.Q_JI, self.Q_JJ, self.QQ
        else:
            Q_II, Q_IJ = Q[np.ix_(I, I)], Q[np.ix_(I, J)]
            Q_JI, Q_JJ = Q[np.ix_(J, I)], Q[np.ix_(J, J)]
            QQ = Q_II * Q_JJ + Q_IJ * Q_JI
        S = np.empty((r, self.nz, self.nz))
        S[:, :n, :n] = Q
        C1 = ubar[:, None, I] * Q[None, :, J] + Q[None, :, I] * ubar[:, None, J]
        S[:, :n, n:] = C1
        S[:, n:, :n] = C1.transpose(0, 2, 1)
        U_II = U[:, I][:, :, I]
        U_IJ = U[:, I][:, :, J]
        U_JI = U[:, J][:, :, I]
        U_JJ = U[:, J][:, :, J]
        S[:, n:, n:] = (U_II * Q_JJ[None] + U_IJ * Q_JI[None] + U_JI * Q_IJ[None]
                        + U_JJ * Q_II[None] + QQ[None])
        return S

    def init_from_gaussian(self, xhat, P):
        """Z[0|0] and P^Z[0|0] for x ~ N(xhat, P) (exact Gaussian moments)."""
        r = xhat.shape[0]
        Mhat = xhat[:, :, None] * xhat[:, None, :] + P[None]
        Z = np.concatenate([xhat, Mhat[:, self.I, self.J]], axis=1)
        U = xhat[:, :, None] * xhat[:, None, :]
        Pz = self.moment_cov(xhat, U, Q=P)
        return Z, Pz

    def predict(self, Z, Pz):
        n = self.n
        A = self.b.A
        xhat = Z[:, :n]
        Mhat = self.to_sym(Z[:, n:])
        ubar = xhat @ A.T
        U = A[None] @ Mhat @ A.T[None]
        Zp = self.mu[None] + Z @ self.Phi.T
        Pp = self.Phi[None] @ Pz @ self.Phi.T[None] + self.moment_cov(ubar, U)
        Pp = 0.5 * (Pp + Pp.transpose(0, 2, 1))
        return Zp, Pp

    def update(self, Zp, Pp, y):
        Bt = self.Bt
        e = y - Zp @ Bt.T
        PBt = Pp @ Bt.T                                   # (r, nz, m)
        S = Bt[None] @ PBt + self.R[None]                 # (r, m, m)
        Sinv = np.linalg.inv(S)
        K = PBt @ Sinv                                    # (r, nz, m)
        Z = Zp + np.einsum("rij,rj->ri", K, e)
        P = Pp - K @ PBt.transpose(0, 2, 1)
        P = 0.5 * (P + P.transpose(0, 2, 1))
        if self.project_flag:
            Z = self.project(Z)
        return Z, P, e, S, Sinv

    def project(self, Z):
        n = self.n
        xhat = Z[:, :n]
        C = self.to_sym(Z[:, n:]) - xhat[:, :, None] * xhat[:, None, :]
        ok = np.all(np.isfinite(C), axis=(1, 2))
        if not np.all(ok):                   # diverged runs: leave them alone
            C = np.where(ok[:, None, None], C, 0.0)
        w, V = np.linalg.eigh(C)
        bad = (w[:, 0] < 0.0) & ok
        self.n_upd += int(ok.sum())
        if np.any(bad):
            self.n_proj += int(bad.sum())
            Cp = (V[bad] * np.clip(w[bad], 0.0, None)[:, None, :]) @ V[bad].transpose(0, 2, 1)
            Mp = Cp + xhat[bad][:, :, None] * xhat[bad][:, None, :]
            Z = Z.copy()
            Z[bad, n:] = Mp[:, self.I, self.J]
        return Z

    def implied_cov(self, Z):
        xhat = Z[:, :self.n]
        return self.to_sym(Z[:, self.n:]) - xhat[:, :, None] * xhat[:, None, :]


def simulate_qkf(bench, scen, runs, seed, windows=(50,), track=False, project=True,
                 nees_from=150, psd_every=0, history=False):
    """QKF counterpart of ``engine.simulate`` (same random draws and outputs).

    ``psd_every`` > 0 records, every that many steps, the smallest eigenvalue
    of the correlation-normalized P^Z[k|k-1] for every run.
    """
    if scen.preload is not None and np.any(scen.preload != 0):
        raise NotImplementedError("zero preload only")
    rng = np.random.default_rng(seed)
    truth = bench
    n, N, m, dt = bench.n, bench.N, bench.m, bench.dt
    A, Bd = bench.A, bench.Bd
    qk = QKF(bench, project=project)
    k_on, k_off = int(round(scen.t_on / dt)), int(round(scen.t_off / dt))
    f_pre = np.zeros(N)
    # same initialization draws as engine.simulate (nonlinear monitors at rest)
    C_star = bench.C_at(np.zeros(n))
    Pp_s, K_s, S_s, F_s = bench.steady(C_star)
    P_post = (np.eye(n) - K_s @ C_star) @ Pp_s
    P_post = 0.5 * (P_post + P_post.T)
    L_ol, L_post = eg._psd_sqrt(truth.P_ol), eg._psd_sqrt(P_post)
    x = rng.standard_normal((runs, n)) @ L_ol.T
    xf = x - rng.standard_normal((runs, n)) @ L_post.T
    Z, Pz = qk.init_from_gaussian(xf, P_post)
    x = x @ A.T + (Bd @ f_pre)[None] + (rng.standard_normal((runs, N)) @ truth.Lw.T) @ Bd.T
    Zp, Pp = qk.predict(Z, Pz)

    Wmax = max(windows)
    k_pre = k_on - Wmax if scen.pre_start is None else int(round(scen.pre_start / dt))
    ring = np.zeros((runs, Wmax, m))
    sums = {M: np.zeros((runs, m)) for M in windows}
    gam_I = chi2.ppf(1 - 0.05 / (k_off - k_on), m)
    first = {M: np.full(runs, np.nan) for M in windows}
    max_ev = {M: np.full(runs, -np.inf) for M in windows}
    pre_max = {M: np.full(runs, -np.inf) for M in windows}
    fp_x = np.zeros(runs)
    fp_v = np.zeros(runs)
    if track:
        tr_e = np.zeros((scen.steps, m))          # mean centred innovation / sqrt(S_jj)
        tr_T = np.zeros(scen.steps)
        tr_nees = np.zeros(scen.steps)
        tr_S = np.zeros((scen.steps, m))
        nees_acc = np.zeros(runs)
        nees_cnt = 0
    psd_min = []
    if history:
        hi_e = np.zeros((scen.steps, m))
        hi_T = np.zeros(scen.steps)

    for k in range(scen.steps):
        v = rng.standard_normal((runs, m)) * truth.r_sd[None]
        fp_v += v.sum(axis=1)
        y = truth.h(x) + v
        fin = np.all(np.isfinite(Pp), axis=(1, 2)) & np.all(np.isfinite(Zp), axis=1)
        if psd_every and k % psd_every == 0:
            with np.errstate(all="ignore"):
                d = np.sqrt(np.einsum("rii->ri", Pp[fin]))
                Cn = Pp[fin] / (d[:, :, None] * d[:, None, :])
                ok = np.all(np.isfinite(Cn), axis=(1, 2))
                psd_min.append(np.linalg.eigvalsh(Cn[ok])[:, 0] if ok.any() else np.array([np.nan]))
        if track:
            err = x - Zp[:, :n]
            Pxx = np.where(fin[:, None, None], Pp[:, :n, :n], np.eye(n)[None])
            with np.errstate(all="ignore"):
                nees_r = np.einsum("ri,ri->r", err, np.linalg.solve(Pxx, err[..., None])[..., 0])
            nees_r = np.where(fin, nees_r, np.inf)
        Zf, Pf, e, S, Sinv = qk.update(Zp, Pp, y)
        et = e
        # ---------------- windowed statistics (as engine.simulate) ----------
        slot = k % Wmax
        old = ring[:, slot, :].copy()
        ring[:, slot, :] = et
        T = {}
        for M in windows:
            if k >= M:
                sums[M] += et - ring[:, (k - M) % Wmax, :] if M < Wmax else et - old
            else:
                sums[M] += et
            if k >= M - 1:
                eb = sums[M] / M
                T[M] = M * np.einsum("ri,rij,rj->r", eb, Sinv, eb)
            else:
                T[M] = np.zeros(runs)
            if k_on <= k < k_off:
                max_ev[M] = np.maximum(max_ev[M], T[M])
                hit = np.isnan(first[M]) & (T[M] > gam_I)
                first[M][hit] = (k - k_on) * dt
            elif k_pre <= k < k_on:
                pre_max[M] = np.maximum(pre_max[M], T[M])
        if track:
            tr_e[k] = et.mean(axis=0)              # raw mean, as engine.simulate
            tr_S[k] = np.einsum("rjj->rj", S).mean(axis=0)
            tr_T[k] = T[windows[-1]].mean() if windows[-1] in T else 0.0
            tr_nees[k] = nees_r.mean()
            if k >= nees_from:
                nees_acc += nees_r
                nees_cnt += 1
        if history:
            hi_e[k] = et[0]
            hi_T[k] = T[windows[-1]][0]
        # ---------------- time update ----------------
        force = (rng.standard_normal((runs, N)) @ truth.Lw.T) + f_pre[None]
        if scen.pattern is not None and k_on <= k < k_off:
            force = force + scen.amp * scen.pattern[None]
        x = x @ A.T + force @ Bd.T
        Zp, Pp = qk.predict(Zf, Pf)
    fp_x += x.sum(axis=1)
    out = {"first": first, "max_ev": max_ev, "pre_max": pre_max, "gamma_I": gam_I,
           "fp_x": fp_x, "fp_v": fp_v, "n_proj": qk.n_proj, "n_upd": qk.n_upd}
    if track:
        out.update(tr_e=tr_e, tr_T=tr_T, tr_nees=tr_nees, tr_S=tr_S,
                   nees_run=nees_acc / max(nees_cnt, 1))
    if psd_every:
        out["psd_min"] = np.concatenate(psd_min)
    if history:
        out.update(hi_e=hi_e, hi_T=hi_T)
    return out
