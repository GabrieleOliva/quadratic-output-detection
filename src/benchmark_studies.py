"""Sensitivity of the cable benchmark to its modelling choices, and the
white-innovation false-alarm reference.

All studies except D9 are deterministic frozen-gain computations; D9 simulates
seeded white Gaussian innovations (no cable simulation).  The study labels
D1-D10 are those printed in the log.

  D1  axial stiffness around the nominal plant: under the local axial
      closure of the benchmark (axial displacement along the span axis
      restrained) the linear part EA u_bar' u' of the tension increment gives
      the effective tension T_eff = T + EA u_bar'(xi)^2, i.e. the stiffness
      operator K = D_m' diag(T_eff at cell midpoints) D_m of the nominal model
      (cable_model.py, EA = 1e7 N).  For EA in {0, 1e7 (nominal), 3e7, 1e8,
      2.7e8} N, exact (zero-order-hold) discretization: static response at
      node 14 relative to the nominal and to EA = 0, slow open-loop and
      closed-loop time constants, forward-Euler limit (diagnostic),
      five-second detectability at node 14, five-second gauge slope, strain
      and quadratic/linear ratio at the channel nearest a 100 N/m load
      (bench_stiffening.csv)
  D2  tension sweep around the nominal plant, matched model: T in {1e4, ...,
      1.6e5} N with EA = 1e7 N, exact discretization; time constants,
      detectability at node 14, Spearman correlation of the detectability map
      with the nominal one, static deflection, five-second strain, route-bend
      reaction 2 alpha_max T / L, Euler limit as a diagnostic
      (bench_tension.csv)
  D3  tangential closure: linear row (2 alpha_max / L) x gauge-mean
      displacement instead of alpha_j g_j; |cos| with the gauge row,
      detectability maps (bench_tangential_map.csv), five-second linear
      reading, the frozen-gain filter quantities of the noise-level study
      (gain, state share of S, bias ratio, M*, ||Xi||, theta, closed-loop time
      constant; see deterministic_studies.d1), largest principal angle of the
      stealthy subspace under the sinusoidal preload, against the span-axis
      (collocated) case (bench_tangential.csv)
  D4  dynamic mesh convergence with the exact discretization, N = 40, 81, 163
      (and N = 327 as an extra check, about one minute), channels on the same
      physical intervals, point force 2439 N at 341.46 m, process noise of
      constant intensity per unit length (and the per-node variant)
      (bench_mesh_dynamic.csv); static patch study extended to N = 320 and to
      a patch centred at 400 m, with the relative L2 error of the
      piecewise-linear interpolant against the continuum solution
      (bench_mesh_static.csv; this part alone: study name d4_static)
  D5  damping sweep around the nominal plant with the exact discretization,
      forward Euler at dt = 0.02 s as a diagnostic (NaN where it is unstable)
      (bench_damping.csv)
  D6  time-step study: forward Euler at dt, dt/2, dt/4 against the exact
      (ZOH) nominal plant at dt, R per sample fixed and R scaled as 0.02/dt;
      rows where forward Euler is unstable are reported as such
      (bench_timestep.csv)
  D7  process-noise scaling Sigma_w in {2, 20, 200}; stationary rms nodal
      displacement, gauge slope and linear strain for Sigma_w = 20 and the
      equivalent continuous intensities (bench_sigma_w.csv)
  D8  sinusoidal preload facts for maximum channel gauge slope 0.01 to 0.10,
      both signs: force density, midspan offset, strains, axial force
      increments, channel gains, change of the detectability at node 14
      (bench_preload.csv)
  D9  false-alarm reference with white innovations N(0, I_10) at 50 Hz:
      interval false-alarm probability over 250 looks, exact 5 % threshold,
      up-crossing rates per hour (long stream), 300-s interval with 15000
      looks (bench_false_alarm.csv, bench_false_alarm_upcross.csv).  Runs in
      MC_WORKERS worker processes (default 12), each with one BLAS thread;
      the result does not depend on the number of workers.
  D10 numbers quoted in the text: span-mean strain and largest adjacent-cell
      strain jump at 5 s, armour stiffness of the assumed 12 kg/m cable,
      five-second response relative to the static one (bench_misc.csv)

Conventions as in deterministic_studies.py: NODE = 13 is the 0-based index
of node 14 of the paper (341.46 m); D(5 s) = M mu' S^-1 mu with mu the
window mean (M = 50) of the frozen-gain signature at 5 s, per (N/m)^2 of
force density at the node; D_ss uses the steady signature with the same
factor M.  "Strain" is the incremental membrane strain alpha s + s^2/2 (no
transduction factor); "reading" includes kappa.

The class Plant takes the stiffness operator and the discretization from
cable_model.py (stiffness_operator, discretize) and adds mesh-independent
gauges and the tangential closure; its defaults are the nominal plant
(EA = 1e7 N, exact discretization), with which it coincides with
cable_model.build_model (checked in "baseline", as is the constant-tension
forward-Euler model of the submitted version, EA = 0, scheme "euler").

Usage:  python src/benchmark_studies.py            all studies, CSV files and log
        python src/benchmark_studies.py d3 d4      selected studies: their CSV files
                                                   are written, the log is not
        (study names: baseline, d1, ..., d10, and d4_static for the static part
        of d4 only)

Outputs (in ../data/): bench_stiffening.csv, bench_tension.csv,
bench_tangential.csv, bench_tangential_map.csv, bench_mesh_dynamic.csv,
bench_mesh_static.csv, bench_damping.csv, bench_timestep.csv,
bench_sigma_w.csv, bench_preload.csv, bench_false_alarm.csv,
bench_false_alarm_upcross.csv, bench_misc.csv, and the log
bench_studies.log (full run only).  Runtime about 5 minutes, most of it in D4
and D9.
"""
import csv
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov
from scipy.stats import beta as beta_dist
from scipy.stats import binom, chi2, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"

import cable_model as cm          # noqa: E402

BASE = cm.DEFAULT
M_WIN = 50
NODE = 13
K5 = 250                          # five seconds at dt = 0.02
CH_IDX = np.array([j * 4 for j in range(10)])
GAMMA_I = float(chi2.ppf(1 - 0.05 / 250, 10))
SEED = 20261115


def write(name, rows):
    with open(DATA / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def tau(rho, dt):
    return -dt / np.log(rho)


def rho_of(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def kernel_basis(X, tol=1e-10):
    _, s, Vt = np.linalg.svd(X)
    r = int(np.sum(s > tol * s.max()))
    return Vt[r:].T


def max_angle(K1, K2):
    Q1, _ = np.linalg.qr(K1)
    Q2, _ = np.linalg.qr(K2)
    sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(sv.min(), -1.0, 1.0))))


# ------------------------------------------------------------------ model
class Plant:
    """Plant, sensing layout and noise of one configuration.

    gauges: list of (a, b) 0-based node indices; channel j reads the mean slope
    (u_b - u_a) / ((b - a) dxi) of the physical interval [xi_a, xi_b].
    closure: "span" (linear row alpha_j g_j, the paper) or "tan" (linear row
    (2 alpha_max / L) times the gauge-mean displacement).
    """

    def __init__(self, nodes=40, length=1000.0, rho=15.0, tension=4.0e4, damping=50.0,
                 EA=BASE.axial_stiffness, dt=0.02, scheme=BASE.discretization, sw=20.0, R=1.0e-12,
                 kappa=0.78, alpha_max=0.10, gauges=None, closure="span"):
        N = nodes
        n = 2 * N
        dx = length / (N + 1)
        self.N, self.n, self.dx, self.dt, self.L = N, n, dx, dt, length
        self.rho, self.T, self.c, self.EA = rho, tension, damping, EA
        self.kap, self.alpha_max, self.scheme = kappa, alpha_max, scheme
        self.xgrid = (np.arange(N) + 1) * dx
        # first differences of the N+1 cells, u_0 = u_{N+1} = 0
        self.Dm = cm.difference_matrix(N, dx)
        xm = (np.arange(N + 1) + 0.5) * dx
        self.ref_cell_slope = alpha_max * (1.0 - 2.0 * xm / length)
        # stiffness and discretization from cable_model (one code path):
        # rho u_tt = -K u - c u_t + f, K = D_m' diag(T_eff) D_m
        self.cfg = replace(BASE, nodes=N, length=length, mass_density=rho, tension=tension,
                           distributed_damping=damping, axial_stiffness=EA, time_step=dt,
                           discretization=scheme, reference_slope_max=alpha_max)
        self.K, self.Teff, D2 = cm.stiffness_operator(self.cfg)
        if EA == 0.0:
            stiff = (tension / rho) * D2                    # as cable_model
        else:
            stiff = -self.K / rho
        self.Ac = np.block([[np.zeros((N, N)), np.eye(N)],
                            [stiff, -(damping / rho) * np.eye(N)]])
        self.Bc = np.block([[np.zeros((N, N))], [np.eye(N) / rho]])
        self.A, self.Bd = cm.discretize(self.Ac, self.Bc, dt, scheme)
        if gauges is None:
            gauges = [(int(i), int(i) + 1) for i in CH_IDX]
        self.gauges = gauges
        m = len(gauges)
        self.m = m
        G = np.zeros((m, N))
        for j, (a, b) in enumerate(gauges):
            G[j, a] -= 1.0 / ((b - a) * dx)
            G[j, b] += 1.0 / ((b - a) * dx)
        self.G = G
        self.ubar = alpha_max * self.xgrid * (1.0 - self.xgrid / length)
        self.ALPHA = G @ self.ubar
        if closure == "span":
            self.ELL = np.diag(self.ALPHA) @ G
        elif closure == "tan":
            ell = np.zeros((m, N))
            for j, (a, b) in enumerate(gauges):        # trapezoidal gauge mean
                w = np.ones(b - a + 1)
                w[0] = w[-1] = 0.5
                ell[j, a:b + 1] = w / (b - a)
            self.ELL = (2.0 * alpha_max / length) * ell
        else:
            raise ValueError(closure)
        self.closure = closure
        self.Sw = sw * np.eye(N)
        self.R = R * np.eye(m)
        self.Qx = self.Bd @ self.Sw @ self.Bd.T
        self.ImA = np.eye(n) - self.A
        self._frozen = None

    # output map
    def C_at(self, x=None):
        if x is None:
            x = np.zeros(self.n)
        s = self.G @ x[:self.N]
        return np.hstack([self.kap * (self.ELL + np.diag(s) @ self.G),
                          np.zeros((self.m, self.N))])

    def frozen(self, C=None, R=None):
        if C is None and R is None and self._frozen is not None:
            return self._frozen
        Cc = self.C_at() if C is None else C
        Rc = self.R if R is None else R
        P = solve_discrete_are(self.A.T, Cc.T, self.Qx, Rc)
        S = Cc @ P @ Cc.T + Rc
        K = np.linalg.solve(S, Cc @ P).T
        F = self.A @ (np.eye(self.n) - K @ Cc)
        out = (Cc, P, S, K, F)
        if C is None and R is None:
            self._frozen = out
        return out

    # deterministic responses
    def static(self, f):
        return np.linalg.solve(self.ImA, self.Bd @ f)

    def response(self, f, k):
        """State after k steps of the constant force density f from rest."""
        return (np.eye(self.n) - np.linalg.matrix_power(self.A, k)) @ self.static(f)

    # frozen-gain signatures
    def window_sig(self, C, F, k_end, M):
        """Mean over the window closing at k_end of C (I - F^i)(I - F)^-1 B_d."""
        ImF_Bd = np.linalg.solve(np.eye(self.n) - F, self.Bd)
        k0 = max(1, k_end - M + 1)
        Fi = np.linalg.matrix_power(F, k0)
        acc = np.zeros((self.n, self.n))
        cnt = 0
        for _ in range(k0, k_end + 1):
            acc += Fi
            Fi = F @ Fi
            cnt += 1
        return C @ (ImF_Bd - acc @ ImF_Bd / cnt)

    def steady_sig(self, C, F):
        return C @ np.linalg.solve(np.eye(self.n) - F, self.Bd)

    def D5_map(self, C=None, k_end=K5, M=M_WIN, R=None):
        C, P, S, K, F = self.frozen(C, R)
        mu = self.window_sig(C, F, k_end, M)
        return M * np.einsum("jp,jk,kp->p", mu, np.linalg.inv(S), mu)

    def Dss_map(self, C=None, M=M_WIN):
        C, P, S, K, F = self.frozen(C)
        mu = self.steady_sig(C, F)
        return M * np.einsum("jp,jk,kp->p", mu, np.linalg.inv(S), mu)

    def tau_cl(self, C=None, R=None):
        return tau(rho_of(self.frozen(C, R)[4]), self.dt)

    def tau_ol(self):
        return tau(rho_of(self.A), self.dt)

    def tau_ol_cont(self):
        lam = np.linalg.eigvals(self.Ac)
        return float(-1.0 / lam.real.max())

    def euler_limit(self):
        return cm.forward_euler_stability_limit(self.Ac)

    def cell_strain(self, u):
        """Incremental strain alpha s + s^2/2 on all N+1 cells (span-axis closure)."""
        s = self.Dm @ u
        return self.ref_cell_slope * s + 0.5 * s**2, s


def nearest_channel(p, node=NODE):
    starts = np.array([a for a, _ in p.gauges])
    return int(np.argmin(np.abs(p.xgrid[starts] - p.xgrid[node])))


def unit(N, i, val=1.0):
    e = np.zeros(N)
    e[i] = val
    return e


def table4(p, C=None):
    """Frozen-gain filter quantities of the noise-level study
    (deterministic_studies.d1) for one output matrix."""
    C, P, S, K, F = p.frozen(C)
    Gs = np.hstack([p.G, np.zeros_like(p.G)])
    v = np.einsum("ja,ab,jb->j", Gs, P, Gs)
    beta = 0.5 * p.kap * v
    sS = np.sqrt(np.diag(S))
    Xi = C @ np.linalg.solve(p.ImA, p.A @ K)
    return dict(normK=np.linalg.norm(K, 2),
                state_share=np.trace(C @ P @ C.T) / np.trace(S),
                beta_ratio_med=np.median(beta / sS), beta_ratio_max=np.max(beta / sS),
                Mstar=1.0 / (beta @ np.linalg.solve(S, beta)),
                normXi=np.linalg.norm(Xi, 2),
                theta_max=np.max((p.kap * v / np.sqrt(2)) / sS),
                tau_cl=tau(rho_of(F), p.dt))


def preload_state(p, slope, sign=1.0):
    """Sinusoidal preload (mc_campaign.preload_shape): force density and state."""
    shape = np.sin(np.pi * (np.arange(p.N) + 1) / (p.N + 1))
    xu = p.static(shape)
    f = sign * (slope / np.abs(p.G @ xu[:p.N]).max()) * shape
    return f, p.static(f)


# ---------------------------------------------------------------- baseline
def baseline():
    """Nominal plant (EA = 1e7 N, exact discretization) and its identity with
    cable_model.build_model; the constant-tension forward-Euler model of the
    submitted version (EA = 0) is printed for reference."""
    pn, p0 = Plant(), Plant(EA=0.0, scheme="euler")
    out = {}
    for tag, p in (("nominal", pn), ("EA0-Euler", p0)):
        out[tag] = dict(D5=p.D5_map()[NODE], tau_cl=p.tau_cl(), tau_ol=p.tau_ol(),
                        tau_ol_cont=p.tau_ol_cont(), static=p.static(unit(p.N, NODE))[NODE],
                        euler_limit=p.euler_limit())
    # identity with cable_model
    err = {}
    for tag, p, cfg in (("nominal", pn, BASE),
                        ("EA0-Euler", p0, replace(BASE, axial_stiffness=0.0, discretization="euler"))):
        mdl = cm.build_model(cfg)
        err[tag] = max(np.abs(p.A - mdl["Ad"]).max(), np.abs(p.Bd - mdl["Bd"]).max(),
                       np.abs(p.ELL - mdl["ELL"]).max(), np.abs(p.G - mdl["G"]).max())
    print("BASELINE CHECK: nominal plant T_eff = T + EA u_bar'^2, EA = %.0e N, %s discretization, "
          "dt = %g s" % (pn.EA, pn.scheme, pn.dt))
    for tag in err:
        print("   %-10s max |difference| from cable_model.build_model (A, B_d, ELL, G): %.1e"
              % (tag, err[tag]))
    for tag, r in out.items():
        print("   %-10s D(5 s) node 14 = %.4f, tau_cl = %.3f s, tau_ol = %.3f s (continuous %.3f s), "
              "static u14/f14 = %.4f m^2/N, Euler limit %.4f s"
              % (tag, r["D5"], r["tau_cl"], r["tau_ol"], r["tau_ol_cont"], r["static"], r["euler_limit"]))
    if max(err.values()) > 1e-15:
        raise RuntimeError("Plant differs from cable_model.build_model")
    return out


# ---------------------------------------------------------------------- D1
STIFFENING_EA = (0.0, 1.0e7, 3.0e7, 1.0e8, 2.7e8)      # nominal EA = 1e7 N


def d1():
    rows = []
    for EA in STIFFENING_EA:
        p = Plant(EA=EA, scheme="zoh")
        lim = p.euler_limit()
        st = p.static(unit(p.N, NODE))
        jn = nearest_channel(p)
        f = 100.0 * unit(p.N, NODE)
        x5 = p.response(f, K5)
        xs = p.static(f)
        s5, ss = (p.G @ x5[:p.N])[jn], (p.G @ xs[:p.N])[jn]
        a = p.ALPHA[jn]
        D5 = p.D5_map()
        rows.append(dict(
            EA=EA, scheme=p.scheme, nominal=bool(EA == BASE.axial_stiffness),
            Teff_min=p.Teff.min(), Teff_max=p.Teff.max(),
            static_u14_per_f14=st[NODE], static_rel_EA0=np.nan, static_rel_nominal=np.nan,
            tau_open=p.tau_ol(), tau_open_continuous=p.tau_ol_cont(), euler_limit=lim,
            dt_over_euler_limit=p.dt / lim, tau_closed=p.tau_cl(), D5_node14=D5[NODE],
            D5_rel_EA0=np.nan, D5_rel_nominal=np.nan, nearest_channel=jn + 1, alpha_nearest=a,
            slope5_nearest=s5, strain5_nearest=a * s5 + 0.5 * s5**2,
            quad_over_lin5_nearest=abs(s5) / (2 * abs(a)),
            slope_static_nearest=ss, strain_static_nearest=a * ss + 0.5 * ss**2,
            u14_5s_100=x5[NODE], u14_static_100=xs[NODE]))
    r0 = next(r for r in rows if r["EA"] == 0.0)
    rn = next(r for r in rows if r["nominal"])
    for r in rows:
        r["static_rel_EA0"] = r["static_u14_per_f14"] / r0["static_u14_per_f14"]
        r["static_rel_nominal"] = r["static_u14_per_f14"] / rn["static_u14_per_f14"]
        r["D5_rel_EA0"] = r["D5_node14"] / r0["D5_node14"]
        r["D5_rel_nominal"] = r["D5_node14"] / rn["D5_node14"]
    write("bench_stiffening.csv", rows)
    print("D1 axial-stiffness sweep around the nominal EA = %.0e N (span-axis closure, "
          "T_eff = T + EA u_bar'^2, exact discretization); 5-s quantities for 100 N/m at "
          "node 14, nearest channel %d" % (BASE.axial_stiffness, rows[0]["nearest_channel"]))
    for r in rows:
        print("   EA %.1e%s T_eff [%.3g, %.3g] N | static u14/f14 %.4g (x%.3g of nominal, x%.3g of EA=0) | "
              "tau_ol %.4g s (cont %.4g) | Euler limit %.4g s (dt/limit %.3g) | tau_cl %.4g s | "
              "D5 %.4g (x%.3g of nominal) | slope5 %.4g strain5 %.4g quad/lin5 %.3g | static slope %.4g "
              "strain %.4g | u14 5 s %.4g m, static %.4g m"
              % (r["EA"], " (nominal)" if r["nominal"] else "", r["Teff_min"], r["Teff_max"],
                 r["static_u14_per_f14"], r["static_rel_nominal"], r["static_rel_EA0"], r["tau_open"],
                 r["tau_open_continuous"], r["euler_limit"], r["dt_over_euler_limit"], r["tau_closed"],
                 r["D5_node14"], r["D5_rel_nominal"], r["slope5_nearest"], r["strain5_nearest"],
                 r["quad_over_lin5_nearest"], r["slope_static_nearest"], r["strain_static_nearest"],
                 r["u14_5s_100"], r["u14_static_100"]))


# ---------------------------------------------------------------------- D2
def d2():
    rows = []
    nominal = Plant().D5_map()
    for T in (1e4, 2e4, 4e4, 8e4, 1.6e5):
        p = Plant(tension=T)                         # nominal EA and exact discretization
        lim = p.euler_limit()
        scheme = p.scheme
        D5 = p.D5_map()
        D5z = D5[NODE]
        jn = nearest_channel(p)
        f = 100.0 * unit(p.N, NODE)
        s5 = (p.G @ p.response(f, K5)[:p.N])[jn]
        a = p.ALPHA[jn]
        rows.append(dict(T=T, scheme=scheme, tau_open=p.tau_ol(), tau_open_continuous=p.tau_ol_cont(),
                         tau_closed=p.tau_cl(), D5_node14=D5[NODE], D5_node14_zoh=D5z,
                         spearman_D5_vs_nominal=spearmanr(D5, nominal).statistic,
                         static_u14_100=100.0 * p.static(unit(p.N, NODE))[NODE],
                         slope5_nearest=s5, strain5_nearest=a * s5 + 0.5 * s5**2,
                         bend_reaction=2 * p.alpha_max * T / p.L, euler_limit=lim,
                         dt_over_euler_limit=p.dt / lim))
    write("bench_tension.csv", rows)
    print("D2 tension sweep around the nominal plant (matched model, EA = %.0e N, exact discretization; Euler limit as a diagnostic)" % BASE.axial_stiffness)
    for r in rows:
        print("   T %.2e %-5s tau_ol %.4g s (cont %.4g) tau_cl %.4g s | D5 %.4g (ZOH %.4g), Spearman vs nominal "
              "%.4f | static u14 at 100 N/m %.4g m | 5-s slope %.4g strain %.4g | bend reaction %.3g N/m | "
              "Euler limit %.4g s"
              % (r["T"], r["scheme"], r["tau_open"], r["tau_open_continuous"], r["tau_closed"],
                 r["D5_node14"], r["D5_node14_zoh"], r["spearman_D5_vs_nominal"], r["static_u14_100"],
                 r["slope5_nearest"], r["strain5_nearest"], r["bend_reaction"], r["euler_limit"]))


# ---------------------------------------------------------------------- D3
def d3():
    ps, pt = Plant(closure="span"), Plant(closure="tan")
    jn = nearest_channel(ps)
    cosv = np.abs(np.einsum("ja,ja->j", pt.ELL, pt.G)) / (
        np.linalg.norm(pt.ELL, axis=1) * np.linalg.norm(pt.G, axis=1))
    maps = {}
    Gol = np.linalg.solve(ps.ImA, ps.Bd)[:ps.N]
    J = np.sum(Gol**2, axis=0)                     # steady squared-displacement impact
    for tag, p in (("span", ps), ("tan", pt)):
        maps[tag] = (p.D5_map(), p.Dss_map())
    with open(DATA / "bench_tangential_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x", "D5_span", "D5_tan", "Dss_span", "Dss_tan", "J_over_D_span", "J_over_D_tan"])
        for i in range(ps.N):
            w.writerow(["%.4f" % ps.xgrid[i]] + ["%.6e" % v for v in (
                maps["span"][0][i], maps["tan"][0][i], maps["span"][1][i], maps["tan"][1][i],
                J[i] / maps["span"][1][i], J[i] / maps["tan"][1][i])])
    f = 100.0 * unit(ps.N, NODE)
    x5 = ps.response(f, K5)
    lin = {tag: (p.ELL @ x5[:p.N])[jn] for tag, p in (("span", ps), ("tan", pt))}
    quad5 = 0.5 * (ps.G @ x5[:ps.N])[jn] ** 2
    t4 = {tag: table4(p) for tag, p in (("span", ps), ("tan", pt))}
    # stealthy subspace under the sinusoidal preload
    Gam = np.linalg.solve(ps.ImA, ps.Bd)
    angles = {}
    for tag, p in (("span", ps), ("tan", pt)):
        U0 = kernel_basis(p.C_at() @ Gam)
        for slope in (0.05, 0.10):
            for sign in (1.0, -1.0):
                _, xs = preload_state(p, slope, sign)
                Ux = kernel_basis(p.C_at(xs) @ Gam)
                angles[(tag, slope, sign)] = (90.0 if Ux.shape[1] != U0.shape[1]
                                              else max_angle(U0, Ux))
    rows = []

    def add(q, span, tan):
        rows.append(dict(quantity=q, span_axis=span, tangential=tan))
    add("max_abs_cos_linear_row_vs_gauge", 1.0, float(cosv.max()))
    add("D5_node14", maps["span"][0][NODE], maps["tan"][0][NODE])
    add("Dss_node14", maps["span"][1][NODE], maps["tan"][1][NODE])
    for k, name in ((0, "D5"), (1, "Dss")):
        add(f"{name}_min_over_nodes", maps["span"][k].min(), maps["tan"][k].min())
        add(f"{name}_median_over_nodes", np.median(maps["span"][k]), np.median(maps["tan"][k]))
        add(f"{name}_max_over_nodes", maps["span"][k].max(), maps["tan"][k].max())
        add(f"{name}_argmin_x", ps.xgrid[np.argmin(maps["span"][k])], ps.xgrid[np.argmin(maps["tan"][k])])
    add("spearman_D5_vs_span_map", 1.0, spearmanr(maps["tan"][0], maps["span"][0]).statistic)
    add("spearman_Dss_vs_span_map", 1.0, spearmanr(maps["tan"][1], maps["span"][1]).statistic)
    jd_s, jd_t = J / maps["span"][1], J / maps["tan"][1]
    add("J_over_Dss_peak_x", ps.xgrid[np.argmax(jd_s)], ps.xgrid[np.argmax(jd_t)])
    add("J_over_Dss_peak_over_median", jd_s.max() / np.median(jd_s), jd_t.max() / np.median(jd_t))
    add("linear_strain5_nearest_100Nm", lin["span"], lin["tan"])
    add("linear_reading5_nearest_100Nm", BASE.transduction * lin["span"], BASE.transduction * lin["tan"])
    add("quadratic_strain5_nearest_100Nm", quad5, quad5)
    for key in ("normK", "state_share", "tau_cl", "normXi", "beta_ratio_med", "beta_ratio_max",
                "Mstar", "theta_max"):
        add(key, t4["span"][key], t4["tan"][key])
    for slope in (0.05, 0.10):
        for sign in (1.0, -1.0):
            add("stealth_angle_deg_slope%.2f_sign%+d" % (slope, sign),
                angles[("span", slope, sign)], angles[("tan", slope, sign)])
    write("bench_tangential.csv", rows)
    print("D3 tangential closure vs span-axis closure (nearest channel %d)" % (jn + 1))
    print("   |cos(ell_j^tan, g_j)| per channel: " + ", ".join("%.1e" % c for c in cosv))
    for r in rows:
        print("   %-40s span %.5g   tangential %.5g" % (r["quantity"], r["span_axis"], r["tangential"]))


# ---------------------------------------------------------------------- D4
PATCH_WIDTH, PATCH_DENSITY = 25.0, 100.0


def exact_patch(x, left, right, config=BASE, q=PATCH_DENSITY):
    """Continuum solution of -(T_eff u')' = q on [left, right], u(0) = u(L) = 0,
    T_eff = T + EA u_bar'^2 of ``config`` (cable_model.continuum_static_displacement)."""
    return cm.continuum_static_displacement(config, left, right, q)(x)


def interpolant_l2_rel_error(fx, fu, exact, breaks, length):
    """Relative L2 error ||u_h - u|| / ||u|| over [0, length].

    u_h is the piecewise-linear interpolant of the nodal values fu at the nodes
    fx (ends included) and u = exact(x) the continuum solution.  Between
    consecutive nodes and the patch edges ``breaks`` the continuum solution is
    smooth (a polynomial of degree at most two when EA = 0, in which case the
    rule is exact up to rounding), and the five-point Gauss-Legendre rule is
    applied on each such interval.  The same function is used by
    validation_studies.py.
    """
    edges = np.unique(np.concatenate((fx, [b for b in breaks if 0.0 < b < length])))
    g, w = np.polynomial.legendre.leggauss(5)
    a, b = edges[:-1], edges[1:]
    half = 0.5 * (b - a)[:, None]
    x = half * g[None, :] + 0.5 * (a + b)[:, None]
    wx = half * w[None, :]
    uh = np.interp(x, fx, fu)
    ue = np.vectorize(exact)(x)
    return float(np.sqrt(np.sum(wx * (uh - ue) ** 2) / np.sum(wx * ue ** 2)))


def static_patch(nodes, centre):
    """validation_studies.static_metrics for a patch centred at ``centre``.

    l2_rel_error is the true relative L2 error of the piecewise-linear
    interpolant of the nodal solution against the continuum solution
    (interpolant_l2_rel_error).
    """
    L = BASE.length
    cfg = replace(BASE, nodes=nodes)
    dx = L / (nodes + 1)
    xg = (np.arange(nodes) + 1) * dx
    left, right = centre - 0.5 * PATCH_WIDTH, centre + 0.5 * PATCH_WIDTH
    cl, cr = np.maximum(0.0, xg - 0.5 * dx), np.minimum(L, xg + 0.5 * dx)
    dens = PATCH_DENSITY * np.maximum(0.0, np.minimum(cr, right) - np.maximum(cl, left)) / dx
    assert np.isclose(dens.sum() * dx, PATCH_DENSITY * PATCH_WIDTH)
    K = cm.stiffness_operator(cfg)[0]               # nominal T_eff = T + EA u_bar'^2
    u = np.linalg.solve(K, dens)
    fx = np.concatenate(([0.0], xg, [L]))
    fu = np.concatenate(([0.0], u, [0.0]))
    exact = cm.continuum_static_displacement(cfg, left, right, PATCH_DENSITY)
    ex = exact(xg)
    ex_c = exact(centre)
    ex_mid = exact(0.5 * L)
    l2_rel = interpolant_l2_rel_error(fx, fu, exact, (left, right), L)
    return dict(nodes=nodes, dx=dx, patch_centre=centre,
                centre_value=float(np.interp(centre, fx, fu)), centre_exact=ex_c,
                centre_rel_error=abs(np.interp(centre, fx, fu) - ex_c) / ex_c,
                midspan_rel_error=abs(np.interp(0.5 * L, fx, fu) - ex_mid) / ex_mid,
                l2_rel_error=l2_rel,
                max_nodal_rel_error=np.abs(u - ex).max() / np.abs(ex).max(),
                max_nodal_abs_error=np.abs(u - ex).max())


def d4():
    rows = []
    dx40 = BASE.length / 41
    for k in (1, 2, 4, 8):                     # N = 327 (k = 8) is an extra check, per-length noise only
        N = 41 * k - 1
        gauges = [(int((i + 1) * k - 1), int((i + 2) * k - 1)) for i in CH_IDX]
        node = 14 * k - 1
        for noise in (("per_length", "per_node") if k < 8 else ("per_length",)):
            sw = 20.0 * k if noise == "per_length" else 20.0
            p = Plant(nodes=N, scheme="zoh", sw=sw, gauges=gauges)
            assert np.isclose(p.xgrid[node], 14 * dx40)
            # force density of a 24.39 N resultant (1 N/m on the N = 40 cell)
            pat = unit(N, node, dx40 / p.dx)
            C, P, S, K, F = p.frozen()
            mu = p.window_sig(C, F, K5, M_WIN) @ pat
            D5 = M_WIN * mu @ np.linalg.solve(S, mu)
            mus = p.steady_sig(C, F) @ pat
            Dss = M_WIN * mus @ np.linalg.solve(S, mus)
            jn = nearest_channel(p, node)
            f = 100.0 * pat                                  # 2439 N point force
            x5, xs = p.response(f, K5), p.static(f)
            rows.append(dict(nodes=N, dx=p.dx, noise=noise, Sigma_w=sw, scheme="zoh",
                             load_node=node + 1, gauge_nodes="%d-%d" % (gauges[jn][0] + 1, gauges[jn][1] + 1),
                             alpha_nearest=p.ALPHA[jn],
                             D5_node14=D5, Dss_node14=Dss, tau_closed=p.tau_cl(), tau_open=p.tau_ol(),
                             slope5_nearest=(p.G @ x5[:N])[jn], slope_static_nearest=(p.G @ xs[:N])[jn],
                             u_load_5s=x5[node], u_load_static=xs[node],
                             euler_limit=p.euler_limit()))
    write("bench_mesh_dynamic.csv", rows)
    print("D4 dynamic mesh convergence (nominal plant, ZOH, dt = 0.02 s; 2439 N at 341.46 m; D per 24.39 N resultant)")
    for r in rows:
        print("   N %3d %-10s Sigma_w %5.0f | D5 %.4g Dss %.4g | tau_cl %.4g s tau_ol %.4g s | slope5 %.5g "
              "(static %.5g) | u_load 5 s %.4g m static %.4g m | Euler limit %.3g s"
              % (r["nodes"], r["noise"], r["Sigma_w"], r["D5_node14"], r["Dss_node14"], r["tau_closed"],
                 r["tau_open"], r["slope5_nearest"], r["slope_static_nearest"], r["u_load_5s"],
                 r["u_load_static"], r["euler_limit"]))
    for noise in ("per_length", "per_node"):
        for key in ("D5_node14", "Dss_node14", "tau_closed", "slope5_nearest"):
            v = [r[key] for r in rows if r["noise"] == noise]
            ratio = (v[-2] - v[-3]) / (v[-1] - v[-2])
            seq = " / ".join("%.5g" % x for x in v)
            Ns = "/".join(str(r["nodes"]) for r in rows if r["noise"] == noise)
            if ratio > 1.0:
                extrap = v[-1] + (v[-1] - v[-2]) / (ratio - 1.0)
                print("   %-10s %-15s N=%s: %s; last successive-difference ratio %.2f, extrapolated %.5g "
                      "(N=40 is %+.1f%% of it)" % (noise, key, Ns, seq, ratio, extrap, 100 * (v[0] / extrap - 1)))
            else:
                print("   %-10s %-15s N=%s: %s; does not converge (ratio %.2f)" % (noise, key, Ns, seq, ratio))
    d4_static()


def d4_static():
    """Static patch study of D4 (bench_mesh_static.csv); runs in a second, so it
    can be rerun alone: python src/benchmark_studies.py d4_static"""
    srows = [static_patch(N, c) for c in (500.0, 400.0) for N in (20, 40, 80, 160, 320)]
    write("bench_mesh_static.csv", srows)
    print("   static 25-m patch, 100 N/m (cell-overlap load, continuum reference of -(T_eff u')' = q)")
    for r in srows:
        print("   centre %.0f m N %3d: centre value %.5g m (exact %.5g) rel err %.3e | midspan rel err %.3e | "
              "L2 rel err %.3e | max nodal err %.3e of max (%.3e m)"
              % (r["patch_centre"], r["nodes"], r["centre_value"], r["centre_exact"], r["centre_rel_error"],
                 r["midspan_rel_error"], r["l2_rel_error"], r["max_nodal_rel_error"],
                 r["max_nodal_abs_error"]))


# ---------------------------------------------------------------------- D5
def d5():
    rows = []
    kappa1 = float(np.linalg.eigvalsh(Plant().K).min())   # first eigenvalue of K [N/m^2]
    for c in (5.0, 10.0, 25.0, 50.0, 100.0, 200.0):
        pz, pe = Plant(damping=c), Plant(damping=c, scheme="euler")
        lim = pe.euler_limit()
        stable = bool(rho_of(pe.A) < 1)
        try:
            if not stable:
                raise FloatingPointError("Euler plant unstable")
            tce, D5e, note = pe.tau_cl(), pe.D5_map()[NODE], ""
        except Exception as exc:                        # unstable plant or no stabilizing DARE solution
            tce, D5e, note = np.nan, np.nan, type(exc).__name__
        rows.append(dict(c=c, overdamped_wavelength_m=4 * np.pi * np.sqrt(BASE.mass_density * BASE.tension) / c,
                         tau_open_zoh=pz.tau_ol(),
                         tau_open_euler=pe.tau_ol() if stable else np.nan,
                         tau_estimate=c / kappa1,
                         tau_estimate_constant_T=c * BASE.length**2 / (np.pi**2 * BASE.tension),
                         tau_closed_zoh=pz.tau_cl(), tau_closed_euler=tce,
                         D5_zoh=pz.D5_map()[NODE], D5_euler=D5e, euler_limit=lim,
                         dt_over_euler_limit=pe.dt / lim, euler_plant_stable=stable,
                         euler_note=note))
    write("bench_damping.csv", rows)
    print("D5 damping around the nominal plant (exact ZOH; forward Euler at dt = 0.02 s as a diagnostic); "
          "tau estimate c/kappa_1 with kappa_1 the first eigenvalue of K (cL^2/pi^2T at EA = 0); "
          "overdamped wavelength 4 pi sqrt(rho T)/c with the midspan tension T")
    for r in rows:
        print("   c %5.0f overdamped above %.0f m | tau_ol ZOH %.4g s (Euler %.4g, c/kappa_1 %.4g) | tau_cl ZOH %.4g "
              "Euler %.4g s | D5 ZOH %.4g Euler %.4g | Euler limit %.4g s, dt/limit %.3g, Euler plant stable %s %s"
              % (r["c"], r["overdamped_wavelength_m"], r["tau_open_zoh"], r["tau_open_euler"],
                 r["tau_estimate"], r["tau_closed_zoh"], r["tau_closed_euler"], r["D5_zoh"], r["D5_euler"],
                 r["euler_limit"], r["dt_over_euler_limit"], r["euler_plant_stable"], r["euler_note"]))


# ---------------------------------------------------------------------- D6
def d6():
    rows = []
    for variant in ("R per sample fixed", "R scaled 0.02/dt"):
        for label, dt, scheme in (("Euler dt", 0.02, "euler"), ("Euler dt/2", 0.01, "euler"),
                                  ("Euler dt/4", 0.005, "euler"), ("ZOH exact dt", 0.02, "zoh")):
            Rv = 1e-12 * (0.02 / dt if variant.startswith("R scaled") else 1.0)
            p = Plant(dt=dt, scheme=scheme, sw=20.0 * 0.02 / dt, R=Rv)
            Msec = int(round(1.0 / dt))
            lim = p.euler_limit()
            stable = bool(rho_of(p.A) < 1)
            row = dict(variant=variant, scheme=label, dt=dt, Sigma_w=20.0 * 0.02 / dt, R=Rv,
                       euler_limit=lim, dt_over_euler_limit=dt / lim, plant_stable=stable,
                       tau_open=np.nan, tau_open_continuous=p.tau_ol_cont(), tau_closed=np.nan,
                       static_peak_disp=np.nan, D5_1s_window=np.nan, note="")
            if stable:
                row.update(tau_open=p.tau_ol(), tau_closed=p.tau_cl(),
                           static_peak_disp=np.abs(p.static(unit(p.N, NODE))[:p.N]).max(),
                           D5_1s_window=p.D5_map(k_end=int(round(5.0 / dt)), M=Msec)[NODE])
            else:
                row["note"] = "forward Euler unstable (dt above the Euler limit)"
            rows.append(row)
    write("bench_timestep.csv", rows)
    print("D6 time step: forward Euler at dt, dt/2, dt/4 against the exact (ZOH) nominal plant "
          "(Sigma_w scaled 0.02/dt; one-second window)")
    for r in rows:
        print("   %-19s %-13s R %.2e | Euler limit %.4f s (dt/limit %.3g) | tau_ol %.4f s (cont %.4f) tau_cl %.4f s"
              " | static peak %.5f | D5 %.5g %s"
              % (r["variant"], r["scheme"], r["R"], r["euler_limit"], r["dt_over_euler_limit"], r["tau_open"],
                 r["tau_open_continuous"], r["tau_closed"], r["static_peak_disp"], r["D5_1s_window"], r["note"]))


# ---------------------------------------------------------------------- D7
def d7():
    """Rows "summary" (one per Sigma_w) and "channel" (Sigma_w = 20, one per channel)."""
    rows = []
    stat = {}
    for sw in (2.0, 20.0, 200.0):
        p = Plant(sw=sw)
        C, P, S, K, F = p.frozen()
        Pol = solve_discrete_lyapunov(p.A, p.Qx)[:p.N, :p.N]
        rms_u = np.sqrt(np.diag(Pol))
        i0 = p.N // 2 - 1                                # nodes 20, 21 straddle 500 m
        wgt = (p.xgrid[i0 + 1] - 500.0) / p.dx
        var_mid = (wgt**2 * Pol[i0, i0] + 2 * wgt * (1 - wgt) * Pol[i0, i0 + 1]
                   + (1 - wgt) ** 2 * Pol[i0 + 1, i0 + 1])
        rms_s = np.sqrt(np.einsum("ja,ab,jb->j", p.G, Pol, p.G))
        rms_lin = np.abs(p.ALPHA) * rms_s
        stat[sw] = (rms_u, var_mid, rms_s, rms_lin, p)
        rows.append(dict(row="summary", Sigma_w=sw, channel=0, D5_node14=p.D5_map()[NODE],
                         tau_closed=p.tau_cl(), state_share=np.trace(C @ P @ C.T) / np.trace(S),
                         normK=np.linalg.norm(K, 2), intensity_per_node=sw * p.dt,
                         intensity_per_metre=sw * p.dt * p.dx, rms_u_max=rms_u.max(),
                         rms_u_midspan=np.sqrt(var_mid), rms_slope=rms_s.max(),
                         rms_linear_microstrain_min=1e6 * rms_lin.min(),
                         rms_linear_microstrain_max=1e6 * rms_lin.max()))
    rms_u, var_mid, rms_s, rms_lin, p = stat[20.0]
    for j in range(p.m):
        rows.append(dict(row="channel", Sigma_w=20.0, channel=j + 1, D5_node14=np.nan, tau_closed=np.nan,
                         state_share=np.nan, normK=np.nan, intensity_per_node=np.nan,
                         intensity_per_metre=np.nan, rms_u_max=np.nan, rms_u_midspan=np.nan,
                         rms_slope=rms_s[j], rms_linear_microstrain_min=1e6 * rms_lin[j],
                         rms_linear_microstrain_max=1e6 * rms_lin[j]))
    write("bench_sigma_w.csv", rows)
    print("D7 process-noise scaling (nominal plant, exact discretization, R = 1e-12)")
    for r in rows[:3]:
        print("   Sigma_w %5.0f: D5 %.4g, tau_cl %.4g s, state share of S %.4f, ||K|| %.4g; equivalent intensity "
              "%.3g N^2 s/m^2 per node, %.3g N^2 s/m per metre; stationary rms u max %.4g m, at 500 m %.4g m, "
              "gauge slope %.4g, linear strain [%.3g, %.3g] microstrain"
              % (r["Sigma_w"], r["D5_node14"], r["tau_closed"], r["state_share"], r["normK"],
                 r["intensity_per_node"], r["intensity_per_metre"], r["rms_u_max"], r["rms_u_midspan"],
                 r["rms_slope"], r["rms_linear_microstrain_min"], r["rms_linear_microstrain_max"]))
    print("   Sigma_w = 20: stationary rms displacement max %.4g m (node %d), at 500 m %.4g m; rms gauge slope "
          "in [%.4e, %.4e]; rms linear strain in [%.3g, %.3g] microstrain"
          % (rms_u.max(), np.argmax(rms_u) + 1, np.sqrt(var_mid), rms_s.min(), rms_s.max(),
             1e6 * rms_lin.min(), 1e6 * rms_lin.max()))
    print("   per channel (|alpha_j|, slope rms, linear microstrain rms): "
          + "; ".join("%d: %.4f, %.3e, %.3g" % (j + 1, abs(p.ALPHA[j]), rms_s[j], 1e6 * rms_lin[j])
                      for j in range(p.m)))


# ---------------------------------------------------------------------- D8
def d8():
    p = Plant()
    D5_0, Dss_0 = p.D5_map()[NODE], p.Dss_map()[NODE]
    rows = []
    for slope in (0.01, 0.02, 0.025, 0.05, 0.10):
        for sign in (1.0, -1.0):
            f, xs = preload_state(p, slope, sign)
            u = xs[:p.N]
            fu = np.concatenate(([0.0], u, [0.0]))
            fx = np.concatenate(([0.0], p.xgrid, [p.L]))
            eps_all, s_all = p.cell_strain(u)
            g = p.G @ u
            eps_ch = p.ALPHA * g + 0.5 * g**2
            lam = 1 + g / p.ALPHA
            Cs = p.C_at(xs)
            D5 = p.D5_map(C=Cs)[NODE]
            Dss = p.Dss_map(C=Cs)[NODE]
            ia = int(np.argmax(np.abs(eps_all)))
            rows.append(dict(slope=slope, sign=sign, peak_force_density=np.abs(f).max(),
                             midspan_offset=float(np.interp(500.0, fx, fu)), max_abs_u=np.abs(u).max(),
                             max_slope_all_cells=np.abs(s_all).max(),
                             max_strain_channels=eps_ch[np.argmax(np.abs(eps_ch))],
                             max_strain_all_cells=eps_all[ia], cell_of_max=ia + 1,
                             dN_kN_EA1e7=1e7 * abs(eps_all[ia]) / 1e3,
                             dN_kN_EA1e8=1e8 * abs(eps_all[ia]) / 1e3,
                             min_gain=lam.min(), max_gain=lam.max(),
                             Dss_rel_change=Dss / Dss_0 - 1.0, D5_rel_change=D5 / D5_0 - 1.0))
    write("bench_preload.csv", rows)
    print("D8 sinusoidal preload (scaled so that the largest channel gauge slope equals s)")
    for r in rows:
        print("   s %.3f sign %+d: peak force %.4g N/m, midspan offset %.4g m, max slope all cells %.4g | "
              "largest strain channels %.4g, all cells %.4g (cell %d) -> dN %.3g kN (EA 1e7), %.3g kN (EA 1e8) | "
              "gains [%.3f, %.3f] | Dss %+.3e, D5 %+.3e relative to rest"
              % (r["slope"], r["sign"], r["peak_force_density"], r["midspan_offset"], r["max_slope_all_cells"],
                 r["max_strain_channels"], r["max_strain_all_cells"], r["cell_of_max"], r["dN_kN_EA1e7"],
                 r["dN_kN_EA1e8"], r["min_gain"], r["max_gain"], r["Dss_rel_change"], r["D5_rel_change"]))


# ---------------------------------------------------------------------- D9
FA_DIM, FA_RATE = 10, 50
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


@contextmanager
def single_thread_workers():
    """Start worker processes with one BLAS thread each.

    Spawned workers inherit the environment when they start and read these
    variables when they import numpy, so one thread per worker avoids
    oversubscribing the cores.  The main process, whose numpy is already
    loaded, is not affected, and the previous values are restored on exit.
    The workers only draw random numbers, form sums and count crossings, so
    the thread count does not change any result.
    """
    saved = {var: os.environ.get(var) for var in BLAS_THREAD_VARS}
    os.environ.update({var: "1" for var in BLAS_THREAD_VARS})
    try:
        yield
    finally:
        for var, value in saved.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value


def _fa_worker(task):
    """Maximum of T_k = M ||window mean||^2 over the last ``looks`` windows of
    independent intervals of i.i.d. N(0, I) innovations (one value per interval
    and per window length)."""
    seed, n_int, looks, Ms, chunk = task
    rng = np.random.default_rng(seed)
    Mmax = max(Ms)
    Ltot = Mmax - 1 + looks
    out = np.empty((len(Ms), n_int))
    done = 0
    while done < n_int:
        c = min(chunk, n_int - done)
        X = rng.standard_normal((c, Ltot, FA_DIM))
        cs = np.zeros((c, Ltot + 1, FA_DIM))
        np.cumsum(X, axis=1, out=cs[:, 1:])
        e0 = Ltot - looks + 1                       # cs index of the first window end
        for a, M in enumerate(Ms):
            ws = cs[:, e0:] - cs[:, e0 - M:Ltot + 1 - M]
            out[a, done:done + c] = np.einsum("ckj,ckj->ck", ws, ws).max(axis=1) / M
        done += c
    return out


def _upcross_worker(task):
    """Up-crossing and exceedance counts of T_k on a level grid, one long stream."""
    seed, n_samples, Ms, grid, block = task
    rng = np.random.default_rng(seed)
    Mmax = max(Ms)
    G = grid.size
    up = np.zeros((len(Ms), G), dtype=np.int64)
    exc = np.zeros((len(Ms), G), dtype=np.int64)
    tail = rng.standard_normal((Mmax - 1, FA_DIM))           # warm-up
    last = [None] * len(Ms)
    done = 0
    while done < n_samples:
        b = min(block, n_samples - done)
        Xe = np.concatenate([tail, rng.standard_normal((b, FA_DIM))])
        cs = np.zeros((Xe.shape[0] + 1, FA_DIM))
        np.cumsum(Xe, axis=0, out=cs[1:])
        for a, M in enumerate(Ms):
            ws = cs[Mmax:] - cs[Mmax - M:Mmax - M + b]
            T = np.einsum("kj,kj->k", ws, ws) / M
            idx = np.searchsorted(grid, T, side="left")       # grid points below T
            exc[a] += np.cumsum(np.bincount(idx, minlength=G + 1)[::-1])[::-1][1:]
            Tf = T if last[a] is None else np.concatenate(([last[a]], T))
            lo, hi = Tf[:-1], Tf[1:]
            sel = (hi > lo) & (hi > grid[0])
            i0 = np.searchsorted(grid, lo[sel], side="left")
            i1 = np.searchsorted(grid, hi[sel], side="left")
            diff = np.bincount(i0, minlength=G + 1) - np.bincount(i1, minlength=G + 1)
            up[a] += np.cumsum(diff)[:G]
            last[a] = T[-1]
        tail = Xe[-(Mmax - 1):]
        done += b
    return up, exc


def _cp(k, n, conf=0.95):
    a = 1 - conf
    lo = beta_dist.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def d9(workers=None):
    from multiprocessing import get_context
    # worker processes: MC_WORKERS, as in mc_campaign.py; the tasks and their
    # seeds are fixed, so the result does not depend on the number of workers
    workers = workers or int(os.environ.get("MC_WORKERS", "12"))
    ss = np.random.SeedSequence(SEED)
    s_a, s_c, s_d = ss.spawn(3)
    Ms = (50, 150, 750)
    rows = []
    t0 = time.time()
    with single_thread_workers(), get_context("spawn").Pool(workers) as pool:
        # (a), (b): 5-s interval, 250 looks
        n_tasks, per = 80, 5000                            # 4e5 intervals
        tasks = [(sd, per, 250, Ms, 200) for sd in s_a.spawn(n_tasks)]
        maxT = np.concatenate(pool.map(_fa_worker, tasks), axis=1)
        n_int = maxT.shape[1]
        print("D9 false-alarm reference, white N(0, I_10) innovations at 50 Hz, seed %d" % SEED)
        print("   (a, b) %d independent 5-s intervals, 250 looks each (%.0f s)" % (n_int, time.time() - t0))
        for a, M in enumerate(Ms):
            k = int(np.sum(maxT[a] > GAMMA_I))
            lo, hi = _cp(k, n_int)
            srt = np.sort(maxT[a])
            q = float(np.quantile(maxT[a], 0.95))
            r_lo, r_hi = int(binom.ppf(0.025, n_int, 0.95)), int(binom.ppf(0.975, n_int, 0.95))
            rows.append(dict(part="a", M=M, looks=250, interval_s=5, gamma=GAMMA_I, quantity="P_FA_interval",
                             value=k / n_int, ci_lo=lo, ci_hi=hi, n=n_int, method="independent intervals"))
            rows.append(dict(part="b", M=M, looks=250, interval_s=5, gamma=q, quantity="gamma_for_5pct",
                             value=q, ci_lo=srt[r_lo - 1], ci_hi=srt[r_hi - 1], n=n_int,
                             method="0.95 quantile of the interval maximum; order-statistic CI"))
            print("   M %3d: P_FA over 250 looks at gamma %.2f = %.4f [%.4f, %.4f]; threshold for 5%% = %.2f "
                  "[%.2f, %.2f] (single-look chi2 quantile 0.95: %.2f)"
                  % (M, GAMMA_I, k / n_int, lo, hi, q, srt[r_lo - 1], srt[r_hi - 1], chi2.ppf(0.95, 10)))
        # (d): 300-s interval, 15000 looks, gamma = 44.0
        t1 = time.time()
        n_tasks, per = 112, 1000                           # 1.12e5 intervals
        tasks = [(sd, per, 15000, Ms, 10) for sd in s_d.spawn(n_tasks)]
        maxT = np.concatenate(pool.map(_fa_worker, tasks), axis=1)
        n_int = maxT.shape[1]
        print("   (d) %d independent 300-s intervals, 15000 looks each (%.0f s)" % (n_int, time.time() - t1))
        for a, M in enumerate(Ms):
            for g in (44.0, GAMMA_I):
                k = int(np.sum(maxT[a] > g))
                lo, hi = _cp(k, n_int)
                rows.append(dict(part="d", M=M, looks=15000, interval_s=300, gamma=g, quantity="P_FA_interval",
                                 value=k / n_int, ci_lo=lo, ci_hi=hi, n=n_int, method="independent intervals"))
                print("   M %3d: P_FA over 15000 looks at gamma %.2f = %.4f [%.4f, %.4f] (Bonferroni bound %.4f)"
                      % (M, g, k / n_int, lo, hi, min(1.0, 15000 * chi2.sf(g, 10))))
            q = float(np.quantile(maxT[a], 0.95))
            srt = np.sort(maxT[a])
            r_lo, r_hi = int(binom.ppf(0.025, n_int, 0.95)), int(binom.ppf(0.975, n_int, 0.95))
            rows.append(dict(part="d", M=M, looks=15000, interval_s=300, gamma=q, quantity="gamma_for_5pct",
                             value=q, ci_lo=srt[r_lo - 1], ci_hi=srt[r_hi - 1], n=n_int,
                             method="0.95 quantile of the interval maximum; order-statistic CI"))
            print("   M %3d: 300-s threshold for 5%% = %.2f [%.2f, %.2f]" % (M, q, srt[r_lo - 1], srt[r_hi - 1]))
        # (c): up-crossings on a long stream
        t2 = time.time()
        grid = np.union1d(np.round(np.arange(20.0, 70.0001, 0.05), 2), [GAMMA_I, 44.0])
        n_tasks, hours_per = 84, 24.0                      # 2016 h
        n_samp = int(hours_per * 3600 * FA_RATE)
        tasks = [(sd, n_samp, Ms, grid, 30000) for sd in s_c.spawn(n_tasks)]
        res = pool.map(_upcross_worker, tasks)
    up = sum(r[0] for r in res)
    exc = sum(r[1] for r in res)
    hours = n_tasks * hours_per
    looks = n_tasks * n_samp
    print("   (c) %.0f h of stream (%d looks), %d independent segments, level grid step 0.05 (%.0f s)"
          % (hours, looks, n_tasks, time.time() - t2))
    urows = []
    for g_i, g in enumerate(grid):
        d = dict(gamma=g, chi2_sf=chi2.sf(g, 10))
        for a, M in enumerate(Ms):
            d[f"upcross_per_h_M{M}"] = up[a, g_i] / hours
            d[f"exceed_frac_M{M}"] = exc[a, g_i] / looks
        urows.append(d)
    write("bench_false_alarm_upcross.csv", urows)
    target = 1.0 / 24.0
    for a, M in enumerate(Ms):
        gi = int(np.flatnonzero(np.isclose(grid, GAMMA_I))[0])
        rate = up[a, gi] / hours
        lo, hi = [v / hours for v in _poisson_ci(up[a, gi])]
        rows.append(dict(part="c", M=M, looks=looks, interval_s=hours * 3600, gamma=GAMMA_I,
                         quantity="upcross_per_hour", value=rate, ci_lo=lo, ci_hi=hi, n=int(up[a, gi]),
                         method="count of T_{k-1} <= gamma < T_k over %.0f h" % hours))
        print("   M %3d: up-crossings of %.2f per hour %.3f [%.3f, %.3f] (%d events); exceedance fraction "
              "%.3e (chi2 tail %.3e), mean exceedance cluster %.2f looks"
              % (M, GAMMA_I, rate, lo, hi, up[a, gi], exc[a, gi] / looks, chi2.sf(GAMMA_I, 10),
                 exc[a, gi] / max(up[a, gi], 1)))
        # empirical level: last grid level with rate >= 1/24 h
        rates = up[a] / hours
        ok = np.flatnonzero(rates >= target)
        g_emp = float(grid[ok[-1]]) if ok.size else np.nan
        # smooth tail fit: log nu = c0 + c1 log g - g/2 on levels with >= 30 events
        sel = (up[a] >= 30) & (grid >= 25.0)
        g_fit = np.nan
        if sel.sum() > 5:
            X = np.column_stack([np.ones(sel.sum()), np.log(grid[sel])])
            y = np.log(rates[sel]) + grid[sel] / 2
            w = np.sqrt(up[a][sel])
            coef = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
            gg = np.linspace(20, 90, 70001)
            nu = np.exp(coef[0] + coef[1] * np.log(gg) - gg / 2)
            g_fit = float(gg[np.flatnonzero(nu >= target)[-1]])
        n_at = int(up[a, np.flatnonzero(grid >= g_emp)[0]]) if np.isfinite(g_emp) else 0
        # levels whose count is compatible (two-sided Poisson 95 %) with the target rate
        lam = hours * target
        c_lo, c_hi = chi2.ppf(0.025, 2 * lam) / 2, chi2.ppf(0.975, 2 * lam + 2) / 2
        comp = np.flatnonzero((up[a] >= c_lo) & (up[a] <= c_hi))
        g_lo, g_hi = (float(grid[comp].min()), float(grid[comp].max())) if comp.size else (np.nan, np.nan)
        rows.append(dict(part="c", M=M, looks=looks, interval_s=hours * 3600, gamma=g_emp,
                         quantity="gamma_one_upcross_per_24h_empirical", value=g_emp, ci_lo=g_lo,
                         ci_hi=g_hi, n=n_at, method="largest grid level with >= %.1f up-crossings in %.0f h; "
                         "CI = levels with counts compatible with that mean" % (lam, hours)))
        rows.append(dict(part="c", M=M, looks=looks, interval_s=hours * 3600, gamma=g_fit,
                         quantity="gamma_one_upcross_per_24h_fit", value=g_fit, ci_lo=np.nan, ci_hi=np.nan,
                         n=int(sel.sum()), method="weighted fit log nu = c0 + c1 log gamma - gamma/2 "
                         "on levels with >= 30 events"))
        r44 = up[a, int(np.flatnonzero(np.isclose(grid, 44.0))[0])]
        print("   M %3d: gamma for one up-crossing per 24 h: %.2f (empirical, %d events in %.0f h; compatible "
              "levels %.2f-%.2f), %.2f (tail fit); up-crossings of 44.0: %.3f per hour (%d events)"
              % (M, g_emp, n_at, hours, g_lo, g_hi, g_fit, r44 / hours, r44))
    write("bench_false_alarm.csv", rows)
    print("   D9 total %.0f s" % (time.time() - t0))


def _poisson_ci(k, conf=0.95):
    a = 1 - conf
    lo = chi2.ppf(a / 2, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(1 - a / 2, 2 * k + 2) / 2
    return lo, hi


# ---------------------------------------------------------------------- D10
def d10():
    p = Plant()
    jn = nearest_channel(p)
    f = 100.0 * unit(p.N, NODE)
    x5, xs = p.response(f, K5), p.static(f)
    eps5, s5 = p.cell_strain(x5[:p.N])
    epss, sss = p.cell_strain(xs[:p.N])
    # peak over the event (deterministic, step by step, as deterministic_studies.d5)
    x = np.zeros(p.n)
    peak_mean, peak_jump = 0.0, 0.0
    for _ in range(K5):
        x = p.A @ x + p.Bd @ f
        e, _ = p.cell_strain(x[:p.N])
        peak_mean = max(peak_mean, abs(e.mean()))
        peak_jump = max(peak_jump, np.abs(np.diff(e)).max())
    lin_mean = np.mean(p.ref_cell_slope * s5)
    quad_mean = np.mean(0.5 * s5**2)
    jump5 = np.abs(np.diff(eps5))
    ij = int(np.argmax(jump5))
    steel = 12 * np.pi * 0.0038**2 / 4 + 16 * np.pi * 0.0044**2 / 4
    EA_ref = 200e9 * steel
    EA_12 = EA_ref * BASE.structural_mass / 3.4
    a = p.ALPHA[jn]
    g5, gs = (p.G @ x5[:p.N])[jn], (p.G @ xs[:p.N])[jn]
    rows = [
        ("span_mean_strain_5s", eps5.mean()),
        ("span_mean_strain_5s_linear_part", lin_mean),
        ("span_mean_strain_5s_quadratic_part", quad_mean),
        ("span_mean_strain_peak_over_event", peak_mean),
        ("max_adjacent_cell_strain_jump_5s", jump5.max()),
        ("max_jump_between_cells_1based", ij + 1),
        ("max_adjacent_cell_strain_gradient_5s_per_m", jump5.max() / p.dx),
        ("max_adjacent_cell_strain_jump_peak_over_event", peak_jump),
        ("max_abs_cell_strain_5s", np.abs(eps5).max()),
        ("armour_steel_area_mm2", steel * 1e6),
        ("EA_reference_cable_3.4kgm_N", EA_ref),
        ("EA_assumed_12kgm_cable_N", EA_12),
        ("u14_5s_over_static", x5[NODE] / xs[NODE]),
        ("u_norm_5s_over_static", np.linalg.norm(x5[:p.N]) / np.linalg.norm(xs[:p.N])),
        ("u14_5s_m", x5[NODE]),
        ("u14_static_m", xs[NODE]),
        ("slope_nearest_5s", g5),
        ("slope_nearest_static", gs),
        ("slope_nearest_5s_over_static", g5 / gs),
        ("strain_nearest_5s", a * g5 + 0.5 * g5**2),
        ("strain_nearest_static", a * gs + 0.5 * gs**2),
        ("strain_nearest_5s_over_static", (a * g5 + 0.5 * g5**2) / (a * gs + 0.5 * gs**2)),
        ("max_abs_slope_5s_all_cells", np.abs(s5).max()),
    ]
    write("bench_misc.csv", [dict(quantity=k, value=v) for k, v in rows])
    print("D10 numbers for the text (nominal plant, 100 N/m at node 14, nearest channel %d)" % (jn + 1))
    for k, v in rows:
        print("   %-48s %.5g" % (k, v))


# ------------------------------------------------------------------- main
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


if __name__ == "__main__":
    # a full run tees stdout to the log; a partial run (study names as
    # arguments, e.g. "d3 d4") writes the CSV files of those studies but no log
    which = sys.argv[1:] or ["baseline", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d10", "d9"]
    log = None if sys.argv[1:] else open(DATA / "bench_studies.log", "w")
    if log is not None:
        sys.stdout = Tee(sys.__stdout__, log)
    T0 = time.time()
    for name in which:
        t = time.time()
        globals()[name]()
        print("[%s done in %.1f s]" % (name, time.time() - t))
    print("total runtime %.1f s" % (time.time() - T0))
    if log is not None:
        sys.stdout = sys.__stdout__
        log.close()
