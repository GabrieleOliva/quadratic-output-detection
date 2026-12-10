"""Deterministic frozen-gain studies of the detector, the localizer and the
attacker on the cable benchmark (no random draws).  The study labels D1-D10
are those printed on the console.

  D1  noise level: gain, share of S due to the state, bias ratio and its bound
      (proposition on when the curvature correction is needed), window scale
      M*, ||Xi||, theta, closed-loop time constant (noise-level table of the
      settings, det_noise.csv); smallest singular value of I + Xi,
      ||(I + Xi)^-1|| and the whitened distance of the first-order filter's
      error from -beta (remark on the first-order filter, printed only); slope
      fluctuation against the smallest reference slope under the curvature
      scales of the calibration grid (printed only)
  D2  time discretization: forward Euler at dt, dt/2, dt/4 against the exact
      zero-order-hold discretization of the nominal plant; slow open-loop and
      closed-loop time constants and the five-second detectability, NaN where
      forward Euler is unstable (det_discretization.csv;
      the same values, with a second variant, are in bench_timestep.csv of
      benchmark_studies.py)
  D3  damping sweep around the nominal plant (exact discretization):
      overdamped wavelength (midspan tension T), slow time constants and their
      estimate c/kappa_1 (kappa_1 the first eigenvalue of the stiffness K;
      c L^2/(pi^2 T) at EA = 0), detectability, forward-Euler limit as a
      diagnostic (det_damping.csv; see also bench_damping.csv)
  D4  identifiability of the 79-position dictionary: pairwise angles of the
      whitened signatures, five-second window and steady state
      (det_identifiability.csv)
  D5  weight, friction, Coulomb threshold, axial slip length and the strain
      gradient the frictional restraint can support (axial-closure table,
      det_friction.csv); mass assumption, axial resistance of a buried cable
      and armour stiffness of the reference cable (physical consistency of the
      benchmark, printed only)
  D6  operating range: preload slope at which a channel gain vanishes, for the
      sinusoidal preload and for a point load, in both directions
      (det_operating_range.csv), and the smallest gain during the five-second
      event (printed only)
  D7  near-collocation bound (fibre-offset sensing): actual largest principal
      angle between U(x*) and U(0) against the bound, for both preload
      directions (det_collocation_bound.csv)
  D8  finite-horizon attacker and placement certificate of four layouts
      (det_certificate.csv), gain dependence of the finite-horizon blind set
      (det_gain_dependence.csv), sensitivity to the blindness tolerance
  D9  quadratic part of the innovation signature during the 100 N/m event,
      against the quadratic part of the reading (det_signature_quadratic.csv)
  D10 stealth beyond first order: output shift of a first-order-stealthy
      direction, collocated and fibre-offset sensing, as a function of
      amplitude, and the attenuation ||L_b q|| / ||q|| (det_stealth_quadric.csv)

NODE = 13 is a 0-based index: the load acts at node 14 of the paper
(xi_i = i * dxi), 341 m.

Outputs (in ../data/): det_noise.csv, det_discretization.csv,
det_damping.csv, det_identifiability.csv, det_friction.csv,
det_operating_range.csv, det_collocation_bound.csv, det_certificate.csv,
det_gain_dependence.csv, det_signature_quadratic.csv, det_stealth_quadric.csv.
Runtime a few seconds.
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import expm, solve_discrete_are, solve_discrete_lyapunov
from scipy.stats import chi2, ncx2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"

import cable_model as cm          # noqa: E402
import engine as eg               # noqa: E402

M_WIN = 50
NODE = 13
LAYOUTS = [
    ("uniform (baseline)", np.array([j * 4 for j in range(10)])),
    ("uniform, right-covered", np.rint(np.linspace(0, 38, 10)).astype(int)),
    ("midspan-dense", np.array([0, 6, 12, 15, 18, 20, 22, 25, 30, 36])),
    ("left-clustered", np.arange(0, 10)),
]


def write(name, rows):
    with open(DATA / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def frozen(b, C=None, R=None):
    C = b.C_at(np.zeros(b.n)) if C is None else C
    R = b.R if R is None else R
    P = solve_discrete_are(b.A.T, C.T, b.Qx, R)
    S = C @ P @ C.T + R
    K = np.linalg.solve(S, C @ P).T
    F = b.A @ (np.eye(b.n) - K @ C)
    return C, P, S, K, F


def window_signature(C, F, Bd, k_end, M):
    """Mean over the window closing at k_end of C (I - F^i)(I-F)^-1 Bd."""
    n = F.shape[0]
    ImF = np.linalg.inv(np.eye(n) - F)
    Fi = np.linalg.matrix_power(F, max(1, k_end - M + 1))
    acc = np.zeros((C.shape[0], Bd.shape[1]))
    cnt = 0
    for i in range(max(1, k_end - M + 1), k_end + 1):
        acc += C @ (np.eye(n) - Fi) @ ImF @ Bd
        Fi = F @ Fi
        cnt += 1
    return acc / cnt


def tau(rho, dt):
    return -dt / np.log(rho)


# ---------------------------------------------------------------------- D1
def d1():
    rows, closed = [], []
    for R in (1e-5, 1e-10, 1e-12):
        b = eg.Bench(measurement_variance=R)
        C, P, S, K, F = frozen(b)
        Gs = np.hstack([b.G, np.zeros_like(b.G)])
        v = np.einsum("ja,ab,jb->j", Gs, P, Gs)
        beta = 0.5 * b.kap * v
        sS = np.sqrt(np.diag(S))
        Xi = C @ np.linalg.solve(np.eye(b.n) - b.A, b.A @ K)
        theta = (b.kap * v / np.sqrt(2)) / sS
        # closed-loop bias of the first-order filter: its test error
        # ((I+Xi)^-1 - I) beta is close to -beta when
        # ||(I+Xi)^-1|| = 1/sigma_min(I+Xi) is small
        IXi = np.linalg.inv(np.eye(b.m) + Xi)
        Lc = np.linalg.cholesky(S)
        closed.append((np.linalg.svd(np.eye(b.m) + Xi, compute_uv=False).min(),
                       np.linalg.norm(IXi, 2),
                       np.linalg.norm(np.linalg.solve(Lc, IXi @ beta))
                       / np.linalg.norm(np.linalg.solve(Lc, beta))))
        rows.append(dict(
            R=R, sigma=np.sqrt(R), normK=np.linalg.norm(K, 2),
            state_share=np.trace(C @ P @ C.T) / np.trace(S),
            beta_ratio_med=np.median(beta / sS), beta_ratio_max=np.max(beta / sS),
            bound_med=np.median(np.sqrt(v) / (2 * np.abs(b.model["ALPHA"]))),
            Mstar=1.0 / (beta @ np.linalg.solve(S, beta)),
            normXi=np.linalg.norm(Xi, 2), theta_max=theta.max(),
            rhoF=max(abs(np.linalg.eigvals(F))),
            tau_cl=tau(max(abs(np.linalg.eigvals(F))), b.dt),
            slope_err_rms=np.sqrt(np.median(v))))
    write("det_noise.csv", rows)
    print("D1 noise level")
    for r in rows:
        print("   sigma=%.0e ||K||=%.3g share=%.3f beta/sqrtS med %.2e max %.2e bound %.2e "
              "M*=%.3g ||Xi||=%.3g theta_max=%.2e tau_cl=%.1f s"
              % (r["sigma"], r["normK"], r["state_share"], r["beta_ratio_med"],
                 r["beta_ratio_max"], r["bound_med"], r["Mstar"], r["normXi"],
                 r["theta_max"], r["tau_cl"]))
    for r, (smin, ninv, dist) in zip(rows, closed):
        print("   sigma=%.0e: sigma_min(I+Xi) = %.3g, ||(I+Xi)^-1|| = %.3g; first-order filter error"
              " ((I+Xi)^-1 - I) beta differs from -beta by %.3f of ||beta|| in whitened norm"
              % (r["sigma"], smin, ninv, dist))
    # injective branch under the curvature scale q_s of the calibration grid
    # (stationary gauge-slope fluctuation of the plant)
    b = eg.Bench()
    alpha = b.model["ALPHA"]
    sd = np.sqrt(np.einsum("ja,ab,jb->j", b.G, b.P_ol[:b.N, :b.N], b.G))
    j = int(np.argmin(np.abs(alpha)))
    for qs in (1.0, 3.0, 10.0, 30.0):
        print("   curvature x%-2g: standard deviation of the scaled gauge slope / |alpha_j| "
              "at the channel nearest midspan (|alpha_j| = %.4f) = %.2f"
              % (qs, abs(alpha[j]), qs * sd[j] / abs(alpha[j])))


# ---------------------------------------------------------------------- D2
def d2():
    base = cm.DEFAULT
    rows = []
    b0 = eg.Bench()
    lam = np.linalg.eigvals(b0.model["Ac"])
    slow = lam[np.argmax(lam.real)]
    limit = cm.forward_euler_stability_limit(b0.model["Ac"])
    for label, dt, scheme in (("Euler dt", 0.02, "euler"), ("Euler dt/2", 0.01, "euler"),
                              ("Euler dt/4", 0.005, "euler"), ("ZOH exact dt", 0.02, "zoh")):
        cfg = replace(base, time_step=dt, discretization=scheme,
                      process_density_variance=base.process_density_variance * 0.02 / dt)
        b = eg.Bench(cfg) if scheme == "zoh" or dt < limit else None
        row = dict(scheme=label, dt=dt, tau_open=np.nan, tau_open_continuous=-1.0 / slow.real,
                   tau_closed=np.nan, static_peak_disp=np.nan, detect_5s_1s_window=np.nan,
                   euler_limit=limit, stable=b is not None)
        if b is not None:
            rhoA = max(abs(np.linalg.eigvals(b.A)))
            C, P, S, K, F = frozen(b)
            rhoF = max(abs(np.linalg.eigvals(F)))
            static = np.linalg.solve(np.eye(b.n) - b.A, b.Bd @ eg.point_pattern(b, b.xgrid[NODE]))
            Msec = int(round(1.0 / dt))                      # one-second window
            mu = window_signature(C, F, b.Bd, int(round(5.0 / dt)), Msec)[:, NODE]
            row.update(tau_open=tau(rhoA, dt), tau_closed=tau(rhoF, dt),
                       static_peak_disp=np.abs(static[:b.N]).max(),
                       detect_5s_1s_window=Msec * mu @ np.linalg.solve(S, mu))
        rows.append(row)
    write("det_discretization.csv", rows)
    print("D2 time discretization of the nominal plant (Sigma_w scaled with 1/dt, R per sample fixed; "
          "forward-Euler limit %.4f s)" % limit)
    for r in rows:
        print("   %-14s tau_open %.2f s (continuous %.2f s) tau_closed %.2f s static peak %.4f m "
              "D(5 s, 1-s window) %.4g%s" % (r["scheme"], r["tau_open"], r["tau_open_continuous"],
                                              r["tau_closed"], r["static_peak_disp"],
                                              r["detect_5s_1s_window"],
                                              "" if r["stable"] else "  (forward Euler unstable)"))


# ---------------------------------------------------------------------- D3
def d3():
    rows = []
    for c in (10.0, 25.0, 50.0, 100.0, 200.0):
        b = eg.Bench(distributed_damping=c)
        rhoA = max(abs(np.linalg.eigvals(b.A)))
        C, P, S, K, F = frozen(b)
        rhoF = max(abs(np.linalg.eigvals(F)))
        mu = window_signature(C, F, b.Bd, 250, M_WIN)[:, NODE]
        D5 = M_WIN * mu @ np.linalg.solve(S, mu)
        gam = chi2.ppf(1 - 0.05 / 250, 10)
        lam_c = 4 * np.pi * np.sqrt(b.cfg.mass_density * b.cfg.tension) / c
        kappa1 = float(np.linalg.eigvalsh(b.model["K"]).min())
        rows.append(dict(c=c, overdamped_wavelength_m=lam_c, tau_open=tau(rhoA, b.dt),
                         tau_estimate=c / kappa1,
                         tau_estimate_constant_T=c * b.cfg.length**2 / (np.pi**2 * b.cfg.tension),
                         tau_closed=tau(rhoF, b.dt), D5_M50=D5,
                         pd_window_10Nm=ncx2.sf(gam, 10, D5 * 100.0),
                         euler_limit=cm.forward_euler_stability_limit(b.model["Ac"])))
    write("det_damping.csv", rows)
    print("D3 damping sweep (nominal plant, exact discretization; Euler limit as a diagnostic)")
    for r in rows:
        print("   c=%5.0f overdamped above %.0f m | tau_open %.1f s (c/kappa_1 %.1f) tau_closed %.1f s"
              " | D5 %.3g, last-window P_D at 10 N/m %.2f | Euler limit %.3f s"
              % (r["c"], r["overdamped_wavelength_m"], r["tau_open"], r["tau_estimate"],
                 r["tau_closed"], r["D5_M50"], r["pd_window_10Nm"], r["euler_limit"]))


# ---------------------------------------------------------------------- D4
def d4():
    b = eg.Bench()
    C, P, S, K, F = frozen(b)
    pos, D = eg.dictionary(b)
    Wh = np.linalg.cholesky(np.linalg.inv(S)).T
    out = []
    for label, sig in (("five-second window", window_signature(C, F, b.Bd, 250, M_WIN) @ D),
                       ("steady state", C @ np.linalg.solve(np.eye(b.n) - F, b.Bd) @ D)):
        Z = Wh @ sig
        Zn = Z / np.linalg.norm(Z, axis=0)
        cosm = np.abs(Zn.T @ Zn)
        np.fill_diagonal(cosm, 0.0)
        ang = np.degrees(np.arccos(np.clip(cosm.max(axis=1), -1, 1)))
        out.append((label, ang))
        print("D4 %s: smallest angle to another ray %.3f deg (at %.0f m); median %.2f deg; "
              "rays below 1 deg: %d of %d" % (label, ang.min(), pos[np.argmin(ang)],
                                              np.median(ang), np.sum(ang < 1.0), ang.size))
    write("det_identifiability.csv", [dict(position=p, angle_5s=a5, angle_ss=ass)
                                       for p, a5, ass in zip(pos, out[0][1], out[1][1])])


# ---------------------------------------------------------------------- D5
def d5():
    w = cm.submerged_weight()
    rows = []
    # deterministic response to the 100 N/m five-second event and to 200 N/m;
    # the plant is built for each EA, since the effective tension T + EA ubar'^2
    # stiffens the cable and changes the response
    for amp in (100.0, 200.0):
        for EA in (1e7, 1e8):
            b = eg.Bench(axial_stiffness=EA)
            f = amp * eg.point_pattern(b, b.xgrid[NODE])
            x = np.zeros(b.n)
            peak_inc, peak_mean, peak_grad = 0.0, 0.0, 0.0
            ref = np.diff(np.concatenate([[0.0], b.model["reference_displacement"], [0.0]])) / b.dx
            for k in range(250):
                x = b.A @ x + b.Bd @ f
                s_all = np.diff(np.concatenate([[0.0], x[:b.N], [0.0]])) / b.dx
                inc = ref * s_all + 0.5 * s_all**2
                peak_inc = max(peak_inc, np.abs(inc).max())
                peak_mean = max(peak_mean, abs(np.mean(inc)))
                peak_grad = max(peak_grad, np.abs(np.diff(inc)).max() / b.dx)
            for mu_ax in (0.4, 0.6):
                rows.append(dict(amp=amp, EA=EA, mu_axial=mu_ax, weight=w,
                                 peak_strain_inc=peak_inc, mean_strain_inc=peak_mean,
                                 dN_peak_kN=EA * peak_inc / 1e3,
                                 slip_length_m=EA * peak_inc / (mu_ax * w),
                                 max_gradient=peak_grad,
                                 supportable_gradient=mu_ax * w / EA))
    write("det_friction.csv", rows)
    print("D5 weight and friction: submerged weight %.1f N/m (structural %.0f kg/m, added %.0f kg/m); "
          "route-bend reaction 8 N/m needs mu = %.3f; Coulomb lateral threshold %.0f-%.0f N/m for mu 0.2-0.8"
          % (w, cm.DEFAULT.structural_mass, cm.DEFAULT.added_mass, 8.0 / w, 0.2 * w, 0.8 * w))
    for r in rows:
        print("   amp %3.0f EA %.0e mu_ax %.1f: peak strain inc %.2e (mean %.2e), dN %.0f kN, slip length %.0f m,"
              " strain gradient %.2e /m vs supportable %.2e /m"
              % (r["amp"], r["EA"], r["mu_axial"], r["peak_strain_inc"], r["mean_strain_inc"],
                 r["dN_peak_kN"], r["slip_length_m"], r["max_gradient"], r["supportable_gradient"]))
    # physical consistency of the benchmark: mass assumption and axial
    # resistance of a buried cable, pi*D*gamma'*z*(1+k0)/2*mu_ax (pipeline
    # guidelines, ALA 2001), against EA
    # times the largest strain gradient of the 100 N/m event under the local
    # closure; armour of the reference cable (Hexatronic DAH datasheet:
    # 3.4 kg/m, 32 mm, steel wires 12 x 3.8 mm + 16 x 4.4 mm)
    diameter, gamma_soil, depth, mu_soil = 0.06, 9.0e3, 1.0, 0.5
    area = np.pi * diameter**2 / 4.0
    print("   mass: structural %.0f kg/m on D = %.0f cm is %.2f t/m^3 (reference cable 3.4 kg/m, 32 mm: "
          "%.2f t/m^3); displaced seawater %.2f kg/m"
          % (cm.DEFAULT.structural_mass, 100 * diameter, cm.DEFAULT.structural_mass / area / 1e3,
             3.4 / (np.pi * 0.032**2 / 4.0) / 1e3, cm.DEFAULT.water_density * area))
    resistance = [np.pi * diameter * gamma_soil * depth * 0.5 * (1.0 + k0) * mu_soil for k0 in (0.5, 1.0)]
    print("   buried cable, z = %.0f m, gamma' = %.0f kN/m^3, mu_ax = %.1f, k0 = 0.5-1: axial resistance "
          "%.0f-%.0f N/m; the local closure needs EA x %.2e /m = %.0f N/m (EA 1e7), EA x %.2e /m = %.0f N/m (EA 1e8)"
          % (depth, gamma_soil / 1e3, mu_soil, resistance[0], resistance[1], rows[0]["max_gradient"],
             1e7 * rows[0]["max_gradient"], rows[2]["max_gradient"], 1e8 * rows[2]["max_gradient"]))
    steel = 12 * np.pi * 0.0038**2 / 4 + 16 * np.pi * 0.0044**2 / 4
    print("   armour of the reference cable: steel %.0f mm^2, EA ~ %.1e N at 200 GPa (helix neglected);"
          " scaled to %.0f kg/m at the same density, %.1e N"
          % (steel * 1e6, 200e9 * steel, cm.DEFAULT.structural_mass,
             200e9 * steel * cm.DEFAULT.structural_mass / 3.4))


# ---------------------------------------------------------------------- D6
def d6():
    b = eg.Bench()
    alpha = b.model["ALPHA"]
    shape = np.sin(np.pi * (np.arange(b.N) + 1) / (b.N + 1))
    xu = b.equilibrium(shape)
    su = np.abs(b.G @ xu[:b.N]).max()
    gs = b.G @ xu[:b.N] / su                       # gauge slopes per unit max slope
    rows = []
    for sign in (1.0, -1.0):
        ratio = sign * gs / alpha                  # g'x*/alpha per unit preload slope
        neg = ratio < 0
        smax = (1.0 / np.max(-ratio[neg])) if np.any(neg) else np.inf
        rows.append(dict(load="sinusoidal preload", direction=sign, cancelling_slope=smax,
                         first_channel=int(np.argmax(-ratio)) if np.any(neg) else -1,
                         min_gain=float("nan")))
    for amp in (100.0, 200.0):
        xs = b.equilibrium(amp * eg.point_pattern(b, b.xgrid[NODE]))
        for sign in (1.0, -1.0):
            lam = 1 + sign * (b.G @ xs[:b.N]) / alpha
            rows.append(dict(load=f"steady point load {amp:.0f} N/m", direction=sign,
                             cancelling_slope=float(np.abs(b.G @ xs[:b.N]).max()),
                             first_channel=int(np.argmin(lam)), min_gain=float(lam.min())))
    write("det_operating_range.csv", rows)
    print("D6 operating range")
    for r in rows:
        print("   ", r)
    # operating range of assumption (A2): smallest channel gain during the
    # five-second event, deterministic response, both load directions
    for amp in (100.0, 200.0):
        f = amp * eg.point_pattern(b, b.xgrid[NODE])
        x = np.zeros(b.n)
        low = {1.0: np.inf, -1.0: np.inf}
        for _ in range(250):
            x = b.A @ x + b.Bd @ f
            for sign in low:
                low[sign] = min(low[sign], float(np.min(1 + sign * (b.G @ x[:b.N]) / alpha)))
        print("    five-second event %.0f N/m: smallest channel gain %.3f (load direction +1), "
              "%.3f (direction -1)" % (amp, low[1.0], low[-1.0]))


# ---------------------------------------------------------------------- D7
def kernel_basis(X, tol=1e-10):
    _, s, Vt = np.linalg.svd(X)
    r = int(np.sum(s > tol * s.max()))
    return Vt[r:].T


def max_angle(K1, K2):
    Q1, _ = np.linalg.qr(K1)
    Q2, _ = np.linalg.qr(K2)
    sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(sv.min(), -1.0, 1.0))))


def d7():
    """Near-collocation bound of the paper, both preload directions.

    sin(theta) <= kappa ||Lambda^-1 (I - Lambda) Delta Gamma|| / sigma_m(G0)
               <= eps' * rho_tilde,
    eps' = kappa ||Delta Gamma|| / sigma_m(G0),
    rho_tilde = max_j |g_j' x*| / |alpha_j + g_j' x*|.
    """
    b = eg.Bench()
    alpha = b.model["ALPHA"]
    Gam = np.linalg.solve(np.eye(b.n) - b.A, b.Bd)          # (I-A)^-1 B_d
    shape = np.sin(np.pi * (np.arange(b.N) + 1) / (b.N + 1))
    xu = b.equilibrium(shape)
    su = np.abs(b.G @ xu[:b.N]).max()
    curv = cm.curvature_rows(b.model)
    rows = []
    for r_off in (0.0, 0.01, 0.02, 0.05, 0.1, 0.5):
        Delta = np.hstack([r_off * curv, np.zeros_like(curv)])
        bn = eg.Bench(ell=b.model["ELL"] + r_off * curv)
        G0 = bn.C_at(np.zeros(b.n)) @ Gam
        U0 = kernel_basis(G0)
        smin = np.linalg.svd(G0, compute_uv=False)[b.m - 1]
        eps_p = b.kap * np.linalg.norm(Delta @ Gam, 2) / smin
        for sign in (1.0, -1.0):
            for slope in (0.025, 0.05, 0.10):
                xs = sign * (slope / su) * xu
                gx = b.G @ xs[:b.N]
                lam = 1 + gx / alpha
                Gx = bn.C_at(xs) @ Gam
                Ux = kernel_basis(Gx)
                ang = 90.0 if Ux.shape[1] != U0.shape[1] else max_angle(U0, Ux)
                E1 = b.kap * np.diag((1 - lam) / lam) @ Delta @ Gam
                sin_b = np.linalg.norm(E1, 2) / smin
                rho_t = float(np.max(np.abs(gx) / np.abs(alpha + gx)))
                rows.append(dict(offset_m=r_off, eps_prime=eps_p, direction=sign, slope=slope,
                                 min_gain=float(np.min(np.abs(lam))), rho_tilde=rho_t,
                                 angle_deg=ang,
                                 bound_deg=float(np.degrees(np.arcsin(min(sin_b, 1.0)))),
                                 bound_sin=sin_b, bound2_sin=eps_p * rho_t))
    write("det_collocation_bound.csv", rows)
    print("D7 near-collocation: largest principal angle vs bound (both preload directions)")
    for r in rows:
        print("   r=%.3f eps'=%.3f dir %+d slope %.3f min|lam| %.3f rho~ %.3f | angle %.4g deg  bound %.4g deg"
              " (sin %.3g, eps'*rho~ %.3g)"
              % (r["offset_m"], r["eps_prime"], r["direction"], r["slope"], r["min_gain"], r["rho_tilde"],
                 r["angle_deg"], r["bound_deg"], r["bound_sin"], r["bound2_sin"]))


# ---------------------------------------------------------------------- D8
def d8():
    rows, lemma_rows = [], []
    horizons = (5.0, 15.0, 30.0, 60.0, 120.0, 180.0, 240.0, np.inf)
    eta_scale = 0.25
    tol_list = (1e-3, 2e-3, 5e-3)
    for h in horizons:
        res = []
        for name, idx in LAYOUTS:
            b = eg.Bench(channel_indices=idx)
            C, P, S, K, F = frozen(b)
            if np.isinf(h):
                sig = C @ np.linalg.solve(np.eye(b.n) - F, b.Bd)
                disp = np.linalg.solve(np.eye(b.n) - b.A, b.Bd)[:b.N]
            else:
                k = int(round(h / b.dt))
                sig = window_signature(C, F, b.Bd, k, M_WIN)
                disp = ((np.eye(b.n) - np.linalg.matrix_power(b.A, k))
                        @ np.linalg.solve(np.eye(b.n) - b.A, b.Bd))[:b.N]
            Dp = M_WIN * np.einsum("jp,jk,kp->p", sig, np.linalg.inv(S), sig)
            J = np.sum(disp**2, axis=0)
            res.append((name, Dp, J))
        eta = eta_scale * np.median(res[0][1])
        base = None
        for name, Dp, J in res:
            rel = Dp / Dp.max()
            row = dict(horizon=h, placement=name)
            for tol in tol_list:
                det = rel > tol
                row[f"Psi_tol{tol:g}"] = (J[~det].max() / J.max()) if (~det).any() else 0.0
                row[f"blind_rays_tol{tol:g}"] = int((~det).sum())
            det = rel > tol_list[0]
            Phi = (J[det] / Dp[det]).max()
            Theta = np.max(J * np.minimum(eta / np.maximum(Dp, 1e-300), 1.0))
            if base is None:
                base = (Phi, Theta)
            row.update(Phi_rel=Phi / base[0], Theta_rel=Theta / base[1], minD_rel=rel.min(),
                       worst_x=float(eg.Bench().xgrid[int(np.argmax(J / Dp))]))
            rows.append(row)
    write("det_certificate.csv", rows)
    print("D8 certificate (dictionary form) by horizon")
    for r in rows:
        print("   h=%5s %-24s Phi %.3f Theta %.3f minD %.2e worst x %.0f | Psi tol 1e-3/2e-3/5e-3: %.3f/%.3f/%.3f"
              % (r["horizon"], r["placement"], r["Phi_rel"], r["Theta_rel"], r["minD_rel"], r["worst_x"],
                 r["Psi_tol0.001"], r["Psi_tol0.002"], r["Psi_tol0.005"]))
    # gain dependence of the blind set at finite horizon (the gain-free
    # characterization holds only at steady state)
    b = eg.Bench()
    C = b.C_at(np.zeros(b.n))
    _, _, _, _, F1 = frozen(b, C, b.R)
    _, _, _, _, F2 = frozen(b, C, 1e4 * b.R)
    for h in (5.0, 30.0, np.inf):
        if np.isinf(h):
            g1 = C @ np.linalg.solve(np.eye(b.n) - F1, b.Bd)
            g2 = C @ np.linalg.solve(np.eye(b.n) - F2, b.Bd)
        else:
            k = int(round(h / b.dt))
            g1 = window_signature(C, F1, b.Bd, k, M_WIN)
            g2 = window_signature(C, F2, b.Bd, k, M_WIN)
        ang = max_angle(kernel_basis(g1), kernel_basis(g2))
        lemma_rows.append(dict(horizon=h, angle_deg=ang))
        print("   blind set with gain at R vs 1e4 R, horizon %s: largest principal angle %.3g deg" % (h, ang))
    write("det_gain_dependence.csv", lemma_rows)


# ---------------------------------------------------------------------- D9
def d9():
    b = eg.Bench()
    C, P, S, K, F = frozen(b)
    rows = []
    jn = int(np.argmin(np.abs(b.xgrid[b.model["channel_indices"]] - b.xgrid[NODE])))
    for amp in (100.0, 200.0):
        f = amp * eg.point_pattern(b, b.xgrid[NODE])
        x = np.zeros(b.n); nu = np.zeros(b.n)
        worst_read, worst_norm, worst_near = 0.0, 0.0, 0.0
        for k in range(250):
            x = b.A @ x + b.Bd @ f
            nu = F @ nu + b.Bd @ f
            s = b.G @ x[:b.N]
            sn = b.G @ nu[:b.N]
            worst_read = max(worst_read, 0.5 * s[jn]**2 / max(abs(b.model["ALPHA"][jn] * s[jn]), 1e-300))
            H = b.C_at(x)
            lin_inn = H @ nu
            quad_inn = 0.5 * b.kap * sn**2
            worst_norm = max(worst_norm, np.linalg.norm(quad_inn) / max(np.linalg.norm(lin_inn), 1e-300))
            worst_near = max(worst_near, abs(quad_inn[jn]) / max(abs(lin_inn[jn]), 1e-300))
        rows.append(dict(amp=amp, reading_quad_over_lin_nearest=worst_read,
                         innov_quad_over_lin_norm=worst_norm,
                         innov_quad_over_lin_nearest=worst_near,
                         peak_slope=float(np.abs(b.G @ x[:b.N]).max()),
                         peak_err_slope=float(np.abs(b.G @ nu[:b.N]).max())))
    write("det_signature_quadratic.csv", rows)
    print("D9 quadratic part: reading vs innovation signature")
    for r in rows:
        print("   amp %.0f: nearest channel reading quad/lin %.2f, innovation quad/lin %.2e (norm over channels %.2e),"
              " peak slope %.3f, peak error-mean slope %.2e"
              % (r["amp"], r["reading_quad_over_lin_nearest"], r["innov_quad_over_lin_nearest"],
                 r["innov_quad_over_lin_norm"], r["peak_slope"], r["peak_err_slope"]))


# ---------------------------------------------------------------------- D10
def d10():
    """Stealth beyond first order (the second-order stealth result of the paper).

    For d in ker W the steady prediction-error mean is Gamma d, the estimate
    does not move to first order, and the second-order steady mean innovation of
    a d is (a^2/2) L_b q(Gamma d), L_b = I - C (I-F)^-1 A K = (I + Xi)^-1.
    Reported: the gauge-slope image of Gamma d (zero under collocation), the
    per-sample noncentrality coefficient, and the amplitude at which a window of
    M samples accumulates unit noncentrality.
    """
    rows, shrink = [], []
    for r_off in (0.0, 0.02, 0.5):
        b = eg.Bench(ell=cm.fibre_offset_sensitivity(cm.build_model(), r_off))
        C, P, S, K, F = frozen(b)
        Gam = np.linalg.solve(np.eye(b.n) - b.A, b.Bd)
        U = kernel_basis(C @ Gam)
        V = Gam[:b.N].T @ Gam[:b.N]
        w, Z = np.linalg.eigh(U.T @ V @ U)
        d = U @ Z[:, -1]
        nub = np.linalg.solve(np.eye(b.n) - F, b.Bd @ d)
        Lb = np.eye(b.m) - C @ np.linalg.solve(np.eye(b.n) - F, b.A @ K)
        q = b.kap * (b.G @ nub[:b.N])**2
        coef = 0.25 * (Lb @ q) @ np.linalg.solve(S, Lb @ q)
        coef_open = 0.25 * q @ np.linalg.solve(S, q)
        amp = (1.0 / (M_WIN * coef))**0.25 if coef > 0 else np.inf
        shrink.append(float(np.linalg.norm(Lb @ q) / np.linalg.norm(q)))
        rows.append(dict(offset_m=r_off,
                         slope_image=float(np.linalg.norm(b.G @ (Gam @ d)[:b.N]) / np.linalg.norm((Gam @ d)[:b.N])),
                         nubar_minus_Gamma_d=float(np.linalg.norm(nub - Gam @ d) / np.linalg.norm(nub)),
                         noncentrality_per_a4=coef, without_feedback_per_a4=coef_open,
                         amplitude_unit_noncentrality=amp))
    write("det_stealth_quadric.csv", rows)
    print("D10 stealth beyond first order (most damaging first-order stealthy direction, unit norm)")
    for r in rows:
        print("   offset %.2f m: ||G Gamma d||/||Gamma d|| %.1e, ||nubar - Gamma d|| rel %.1e, per-sample noncentrality"
              " %.3e a^4 (without the filter feedback %.3e a^4) -> unit noncentrality over M=%d at %.3g N/m"
              % (r["offset_m"], r["slope_image"], r["nubar_minus_Gamma_d"], r["noncentrality_per_a4"],
                 r["without_feedback_per_a4"], M_WIN, r["amplitude_unit_noncentrality"]))
    print("   ||L_b q|| / ||q|| (filter attenuation of the second-order shift; q ~ 0 under collocation): "
          + ", ".join("%.3f at %.2f m" % (s, r["offset_m"]) for s, r in zip(shrink, rows)))


if __name__ == "__main__":
    which = sys.argv[1:] or ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10"]
    for name in which:
        globals()[name]()
