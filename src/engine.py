"""Batched Monte Carlo engine for the cable benchmark (shared module).

Every quantity is vectorized over independent runs, so that hundreds of
realizations are simulated together.  Five monitors are available:

  ekf2  extended Kalman filter with the second-order measurement prediction
        h(x_hat) + beta; the same centred innovation feeds the update and the
        test (the monitor proposed in the paper);
  ekf1  first-order EKF updated with the raw innovation, beta subtracted only in
        the test;
  lkf   linear-output Kalman filter of the authors' earlier conference paper
        (Fioravanti et al., MED 2026): the output is modelled as C0 x with C0
        the zero-load linearization, steady-state gain; under a known preload
        it is granted the exact static output offset h(x*) - C0 x*;
  lkf_star  linear-output Kalman filter linearized at the KNOWN operating point
        x*: output matrix C* = H(x*), its own steady DARE gain and innovation
        covariance S*, and the exact static offset h(x*) - C* x*.  At rest
        (x* = 0) it coincides with lkf;
  ukf   unscented Kalman filter (alpha=1, beta=2, kappa=0), whose predicted
        measurement equals h(x_hat) + beta for quadratic outputs.

Localization (ekf2, ekf1, lkf, lkf_star) uses fault signatures propagated
through the running filter, in the manner of Willsky and Jones: for every dictionary
element p, nu_{k+1}(p) = A (I - K[k] H_k) nu_k(p) + B_d d_p and
mu_k(p) = H_k nu_k(p), restarted at the onset estimate.  The onset estimate is
the first crossing of a pre-alarm level after a quiet period, so the
dictionary uses the filter's own linearization and needs neither the load nor
the event duration.

The optional ``truth`` bench of ``simulate`` generates the whole plant
(dynamics, process noise, stationary initial state) and the measurements, so
that plant-model mismatch can be simulated.  The random draws do not depend on
the monitor, so that monitors run with the same seed see the same plant and
measurement noise (common random numbers); the returned fingerprints ``fp_x``
and ``fp_v`` allow this to be checked.  With ``track`` the NEES is also
returned run by run (``nees_run``), for the linear filters with their frozen
prediction covariance.  ``Monitor.thresholds`` records first crossings at
further thresholds, and ``Scenario.pre_start`` sets the start of the pre-event
interval over which ``pre_max`` is taken.

This module writes no files; the scripts that call it (main_study.py,
mc_campaign.py, long_event_mc.py, ...) store its results.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov
from scipy.stats import chi2

import cable_model as cm


def _psd_sqrt(P):
    w, V = np.linalg.eigh(0.5 * (P + P.T))
    return V * np.sqrt(np.clip(w, 0.0, None))


class Bench:
    """Plant, sensing layout and frozen filter quantities."""

    def __init__(self, config=cm.DEFAULT, ell=None, channel_indices=None,
                 measurement_variance=None, quad_scale=1.0, **overrides):
        from dataclasses import replace
        if measurement_variance is not None:
            config = replace(config, measurement_variance=measurement_variance)
        if overrides:
            config = replace(config, **overrides)
        self.qs = float(quad_scale)
        self.cfg = config
        self.model = cm.build_model(config, channel_indices)
        mdl = self.model
        self.A, self.Bd = mdl["Ad"], mdl["Bd"]
        self.n = self.A.shape[0]
        self.N = self.n // 2
        self.G = mdl["G"]
        self.m = self.G.shape[0]
        self.ell = mdl["ELL"] if ell is None else ell
        self.kap = config.transduction
        self.Sw = mdl["Sigma_w"]
        self.R = mdl["R"]
        self.Qx = self.Bd @ self.Sw @ self.Bd.T
        self.dt = config.time_step
        self.dx = mdl["dx"]
        self.xgrid = (np.arange(self.N) + 1) * self.dx
        self.Lw = np.linalg.cholesky(self.Sw)
        self.r_sd = np.sqrt(np.diag(self.R))
        self.P_ol = solve_discrete_lyapunov(self.A, self.Qx)
        self.ImA_inv = np.linalg.inv(np.eye(self.n) - self.A)

    def set_dynamics(self, A=None, Bd=None, Sw=None):
        """Replace plant matrices (model-mismatch truth) and refresh derived ones."""
        if A is not None:
            self.A = np.asarray(A, dtype=float)
        if Bd is not None:
            self.Bd = np.asarray(Bd, dtype=float)
        if Sw is not None:
            self.Sw = np.asarray(Sw, dtype=float)
        self.Qx = self.Bd @ self.Sw @ self.Bd.T
        self.Lw = np.linalg.cholesky(self.Sw)
        self.P_ol = solve_discrete_lyapunov(self.A, self.Qx)
        self.ImA_inv = np.linalg.inv(np.eye(self.n) - self.A)
        return self

    # --- output map -------------------------------------------------------
    def h(self, X):
        U = X[..., :self.N]
        s = U @ self.G.T
        return self.kap * (U @ self.ell.T + 0.5 * self.qs * s * s)

    def H(self, X):
        X = np.atleast_2d(X)
        s = X[:, :self.N] @ self.G.T
        out = np.zeros((X.shape[0], self.m, self.n))
        out[:, :, :self.N] = self.kap * (self.ell[None] + self.qs * s[:, :, None] * self.G[None])
        return out

    def C_at(self, x):
        return self.H(x[None])[0]

    def beta(self, Pp):
        Puu = Pp[:, :self.N, :self.N]
        return 0.5 * self.kap * self.qs * np.einsum("ja,rab,jb->rj", self.G, Puu, self.G)

    # --- frozen filter ----------------------------------------------------
    def steady(self, C):
        P = solve_discrete_are(self.A.T, C.T, self.Qx, self.R)
        S = C @ P @ C.T + self.R
        K = np.linalg.solve(S, C @ P).T
        F = self.A @ (np.eye(self.n) - K @ C)
        return P, K, S, F

    def equilibrium(self, force):
        return self.ImA_inv @ (self.Bd @ force)


def point_pattern(bench, position):
    """Unit force-density pattern of a point-like load at ``position`` [m].

    Barycentric interpolation between the two neighbouring nodes, so that a
    load between nodes is represented exactly as in the interpolated
    dictionary.
    """
    x = bench.xgrid
    f = np.zeros(bench.N)
    if position <= x[0]:
        f[0] = 1.0
    elif position >= x[-1]:
        f[-1] = 1.0
    else:
        up = int(np.searchsorted(x, position))
        lo = up - 1
        w = (position - x[lo]) / (x[up] - x[lo])
        f[lo], f[up] = 1.0 - w, w
    return f


def dictionary(bench, per_cell=2):
    """Interpolated point-load dictionary: nodes plus ``per_cell-1`` points per cell."""
    x = bench.xgrid
    pos = np.linspace(x[0], x[-1], per_cell * (bench.N - 1) + 1)
    return pos, np.stack([point_pattern(bench, p) for p in pos], axis=1)


@dataclass
class Scenario:
    steps: int
    t_on: float = 3.0
    t_off: float = 8.0
    pattern: np.ndarray = None          # unit force-density pattern (N,)
    amp: float = 0.0                    # N/m
    preload: np.ndarray = None          # known static force density (N,)
    position: float = None              # true load position for localization [m]
    pre_start: float = None             # start of the pre-event interval [s]
                                        # (default: the last max(windows) samples)


@dataclass
class Monitor:
    method: str
    windows: tuple = (5, 15, 50, 150)
    primary: int = 50
    gamma_alarm: float = None           # alarm threshold for localization episodes
    gamma_pre: float = None             # pre-alarm level for the onset estimate
    dict_pos: np.ndarray = None
    dict_pat: np.ndarray = None
    track: bool = False
    drift: np.ndarray = None            # constant additive output bias (m,)
    raw: bool = False                   # also compute the uncentred statistic
    project: np.ndarray = None          # nuisance directions B (m, p) for the projected test
    history: bool = False               # record run 0 step by step (illustrative run)
    thresholds: tuple = ()              # further thresholds for first crossings
    nees_from: int = 150                # first step of the run-wise NEES average


def simulate(bench, scen, mon, runs, seed, truth=None):
    """Simulate ``runs`` independent realizations; return a result dict.

    ``truth`` is an optional second Bench that generates the plant (dynamics,
    process noise, stationary initial state) and the measurements (model
    mismatch); by default the monitor's own model is the truth.  ``seed`` is
    anything accepted by ``numpy.random.default_rng``.  The sequence of random
    draws does not depend on the monitor (common random numbers).
    """
    rng = np.random.default_rng(seed)
    truth = bench if truth is None else truth
    n, N, m, dt = bench.n, bench.N, bench.m, bench.dt
    A, Bd, R = bench.A, bench.Bd, bench.R
    At, Bdt = truth.A, truth.Bd                      # plant
    method = mon.method
    linear = method in ("lkf", "lkf_star")
    k_on, k_off = int(round(scen.t_on / dt)), int(round(scen.t_off / dt))
    f_pre = np.zeros(N) if scen.preload is None else scen.preload
    x_star = bench.equilibrium(f_pre)                # monitor's operating point
    xt_star = truth.equilibrium(f_pre)               # plant's operating point
    C_star = bench.C_at(x_star)
    C0 = bench.C_at(np.zeros(n))

    # frozen quantities for initialization (and for the linear-output filters)
    if linear:
        C_lin = C0 if method == "lkf" else C_star
        offset_lin = bench.h(x_star[None])[0] - C_lin @ x_star
        Pp_s, K_s, S_s, F_s = bench.steady(C_lin)
        P_post = (np.eye(n) - K_s @ C_lin) @ Pp_s
    else:
        Pp_s, K_s, S_s, F_s = bench.steady(C_star)
        P_post = (np.eye(n) - K_s @ C_star) @ Pp_s
    L_ol, L_post = _psd_sqrt(truth.P_ol), _psd_sqrt(P_post)

    x = xt_star[None] + rng.standard_normal((runs, n)) @ L_ol.T
    xf = x - rng.standard_normal((runs, n)) @ L_post.T      # posterior estimate
    P = np.broadcast_to(P_post, (runs, n, n)).copy()
    # one-step prediction
    xp = xf @ A.T + (Bd @ f_pre)[None]
    x = x @ At.T + (Bdt @ f_pre)[None] + (rng.standard_normal((runs, N)) @ truth.Lw.T) @ Bdt.T
    Pp = A @ P @ A.T + bench.Qx if not linear else None

    Wmax = max(mon.windows)
    k_pre = k_on - Wmax if scen.pre_start is None else int(round(scen.pre_start / dt))
    ring = np.zeros((runs, Wmax, m))
    sums = {M: np.zeros((runs, m)) for M in mon.windows}
    gam_I = chi2.ppf(1 - 0.05 / (k_off - k_on), m)
    first = {M: np.full(runs, np.nan) for M in mon.windows}
    max_ev = {M: np.full(runs, -np.inf) for M in mon.windows}
    pre_max = {M: np.full(runs, -np.inf) for M in mon.windows}
    thr = np.asarray(mon.thresholds, dtype=float)
    first_thr = {M: np.full((runs, thr.size), np.nan) for M in mon.windows}
    fp_x = np.zeros(runs)
    fp_v = np.zeros(runs)

    extra = {}
    if mon.raw:
        raw_ring = np.zeros((runs, mon.primary, m)); raw_sum = np.zeros((runs, m))
        extra["raw"] = dict(first=np.full(runs, np.nan), max_ev=np.full(runs, -np.inf))
    if mon.project is not None:
        Wh = np.linalg.cholesky(np.linalg.inv(S_s)).T      # S^{-1} = Wh' Wh
        Bt = Wh @ mon.project
        Pi = np.eye(m) - Bt @ np.linalg.pinv(Bt)
        dof = m - np.linalg.matrix_rank(mon.project)
        extra["proj"] = dict(first=np.full(runs, np.nan), max_ev=np.full(runs, -np.inf),
                             pre_max=np.full(runs, -np.inf),
                             gamma=chi2.ppf(1 - 0.05 / (k_off - k_on), dof), dof=dof)
    loc = mon.dict_pat is not None
    if loc:
        nd = mon.dict_pat.shape[1]
        BdD = Bd @ mon.dict_pat                         # (n, nd)
        nu = np.zeros((runs, n, nd))
        Mp = mon.primary
        mu_ring = np.zeros((runs, Mp, m, nd))
        mu_sum = np.zeros((runs, m, nd))
        active = np.zeros(runs, dtype=bool)
        quiet = np.full(runs, Mp, dtype=int)
        loc_err = [[] for _ in range(runs)]
        last_est = np.full(runs, np.nan)
    if mon.history:
        hi_T = np.zeros(scen.steps); hi_u = np.zeros((scen.steps, N))
        hi_xhat = np.full(scen.steps, np.nan); hi_e = np.zeros((scen.steps, m))
    if mon.track:
        tr_e = np.zeros((scen.steps, m))
        tr_T = np.zeros(scen.steps)
        tr_nees = np.zeros(scen.steps)
        nees_acc = np.zeros(runs)
        nees_cnt = 0
        if linear:
            Pp_s_inv = np.linalg.inv(Pp_s)

    if method == "ukf":
        nsig = 2 * n + 1
        Wm = np.full(nsig, 1.0 / (2 * n)); Wm[0] = 0.0
        Wc = Wm.copy(); Wc[0] = 2.0
    eye_n = np.eye(n)

    for k in range(scen.steps):
        v = rng.standard_normal((runs, m)) * truth.r_sd[None]
        fp_v += v.sum(axis=1)
        y = truth.h(x) + v
        if mon.drift is not None:
            y = y + mon.drift[None]
        # ---------------- measurement update ----------------
        if method in ("ekf1", "ekf2"):
            Hk = bench.H(xp)
            hp = bench.h(xp)
            beta = bench.beta(Pp)
            e = y - hp
            PHt = Pp @ Hk.transpose(0, 2, 1)
            S = Hk @ PHt + R[None]
            K = np.linalg.solve(S, PHt.transpose(0, 2, 1)).transpose(0, 2, 1)
            et = e - beta
            upd = et if method == "ekf2" else e
            xf = xp + np.einsum("rij,rj->ri", K, upd)
            IKH = eye_n[None] - K @ Hk
            P = IKH @ Pp @ IKH.transpose(0, 2, 1) + K @ R[None] @ K.transpose(0, 2, 1)
            P = 0.5 * (P + P.transpose(0, 2, 1))
            Sinv = np.linalg.inv(S)
        elif linear:
            e = y - (xp @ C_lin.T + offset_lin[None])
            et = e
            xf = xp + e @ K_s.T
            Sinv = np.broadcast_to(np.linalg.inv(S_s), (runs, m, m))
            Hk = np.broadcast_to(C_lin, (runs, m, n))
            K = np.broadcast_to(K_s, (runs, n, m))
        elif method == "ukf":
            Ls = np.linalg.cholesky(Pp + 1e-30 * eye_n[None])
            sq = np.sqrt(n) * Ls
            X = np.concatenate([xp[:, None, :],
                                xp[:, None, :] + sq.transpose(0, 2, 1),
                                xp[:, None, :] - sq.transpose(0, 2, 1)], axis=1)
            Y = bench.h(X)                                  # (runs, nsig, m)
            yhat = np.einsum("s,rsj->rj", Wm, Y)
            dY = Y - yhat[:, None, :]
            dX = X - xp[:, None, :]
            S = np.einsum("s,rsi,rsj->rij", Wc, dY, dY) + R[None]
            Pxy = np.einsum("s,rsi,rsj->rij", Wc, dX, dY)
            K = np.linalg.solve(S, Pxy.transpose(0, 2, 1)).transpose(0, 2, 1)
            e = y - yhat
            et = e
            xf = xp + np.einsum("rij,rj->ri", K, e)
            P = Pp - K @ S @ K.transpose(0, 2, 1)
            P = 0.5 * (P + P.transpose(0, 2, 1))
            Sinv = np.linalg.inv(S)
        else:
            raise ValueError(f"unknown monitor {method!r}")
        # ---------------- windowed statistics ----------------
        slot = k % Wmax
        old = ring[:, slot, :].copy()
        ring[:, slot, :] = et
        T = {}
        for M in mon.windows:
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
                if thr.size:
                    ft = first_thr[M]
                    hit = np.isnan(ft) & (T[M][:, None] > thr[None])
                    ft[hit] = (k - k_on) * dt
            elif k_pre <= k < k_on:
                pre_max[M] = np.maximum(pre_max[M], T[M])
        if mon.raw:
            sl = k % mon.primary
            raw_sum += e - raw_ring[:, sl]
            raw_ring[:, sl] = e
            if k >= mon.primary - 1:
                eb = raw_sum / mon.primary
                Tr = mon.primary * np.einsum("ri,rij,rj->r", eb, Sinv, eb)
                if k_on <= k < k_off:
                    d = extra["raw"]
                    d["max_ev"] = np.maximum(d["max_ev"], Tr)
                    hit = np.isnan(d["first"]) & (Tr > gam_I)
                    d["first"][hit] = (k - k_on) * dt
        if mon.project is not None and k >= mon.primary - 1 and k_pre <= k < k_off:
            z = (sums[mon.primary] / mon.primary) @ Wh.T @ Pi.T
            Tq = mon.primary * np.einsum("ri,ri->r", z, z)
            d = extra["proj"]
            if k >= k_on:
                d["max_ev"] = np.maximum(d["max_ev"], Tq)
                hit = np.isnan(d["first"]) & (Tq > d["gamma"])
                d["first"][hit] = (k - k_on) * dt
            else:
                d["pre_max"] = np.maximum(d["pre_max"], Tq)
        # ---------------- localization ----------------
        if loc:
            Tp = T[Mp]
            start = (~active) & (Tp > mon.gamma_pre)
            nu[start] = 0.0
            mu_ring[start] = 0.0
            mu_sum[start] = 0.0
            active |= start
            quiet = np.where(Tp > mon.gamma_pre, 0, quiet + 1)
            stop = active & (quiet >= Mp)
            active &= ~stop
            mu = Hk @ nu                                     # (runs, m, nd)
            sl = k % Mp
            mu_sum += mu - mu_ring[:, sl]
            mu_ring[:, sl] = mu
            if k_on <= k < k_off:
                # signatures restarted at this very step are still zero: skip
                alarm = active & (Tp > mon.gamma_alarm) & (np.abs(mu_sum).reshape(runs, -1).max(axis=1) > 0)
                if np.any(alarm):
                    idx = np.flatnonzero(alarm)
                    mb = mu_sum[idx] / Mp
                    eb = sums[Mp][idx] / Mp
                    Si = Sinv[idx]
                    num = np.einsum("rjp,rjk,rk->rp", mb, Si, eb) ** 2
                    den = np.einsum("rjp,rjk,rkp->rp", mb, Si, mb)
                    best = np.argmax(num / np.maximum(den, 1e-300), axis=1)
                    est = mon.dict_pos[best]
                    for r, v_ in zip(idx, est):
                        loc_err[r].append(abs(v_ - scen.position))
                    last_est[idx] = est
                    if mon.history and idx[0] == 0:
                        hi_xhat[k] = est[0]
            Fk = A[None] @ (eye_n[None] - K @ Hk)
            nu = np.where(active[:, None, None], Fk @ nu + BdD[None], 0.0)
        if mon.history:
            hi_T[k] = T[mon.primary][0]; hi_u[k] = x[0, :N]; hi_e[k] = et[0]
        if mon.track:
            tr_e[k] = et.mean(axis=0)
            tr_T[k] = T[mon.primary].mean()
            err = x - xp
            if linear:
                nees_r = np.einsum("ri,ij,rj->r", err, Pp_s_inv, err)
            else:
                nees_r = np.einsum("ri,ri->r", err, np.linalg.solve(Pp, err[..., None])[..., 0])
            tr_nees[k] = np.mean(nees_r)
            if k >= mon.nees_from:
                nees_acc += nees_r
                nees_cnt += 1
        # ---------------- time update ----------------
        force = (rng.standard_normal((runs, N)) @ truth.Lw.T) + f_pre[None]
        if scen.pattern is not None and k_on <= k < k_off:
            force = force + scen.amp * scen.pattern[None]
        x_next = x @ At.T + force @ Bdt.T
        xp = xf @ A.T + (Bd @ f_pre)[None]
        if not linear:
            Pp = A[None] @ P @ A.T[None] + bench.Qx[None]
        x = x_next
    fp_x += x.sum(axis=1)

    out = {"first": first, "max_ev": max_ev, "pre_max": pre_max,
           "gamma_I": gam_I, "extra": extra, "fp_x": fp_x, "fp_v": fp_v}
    if thr.size:
        out["first_thr"] = first_thr
        out["thresholds"] = thr
    if loc:
        med = np.array([np.median(v) if v else np.nan for v in loc_err])
        q90 = np.array([np.quantile(v, 0.9) if v else np.nan for v in loc_err])
        cell = np.array([np.mean(np.array(v) <= bench.dx + 1e-9) if v else np.nan
                         for v in loc_err])
        out.update(loc_med=med, loc_q90=q90, loc_cell=cell, loc_last=last_est,
                   loc_n=np.array([len(v) for v in loc_err]))
    if mon.track:
        out.update(tr_e=tr_e, tr_T=tr_T, tr_nees=tr_nees,
                   nees_run=nees_acc / max(nees_cnt, 1))
    if mon.history:
        out.update(hi_T=hi_T, hi_u=hi_u, hi_xhat=hi_xhat, hi_e=hi_e)
    return out
