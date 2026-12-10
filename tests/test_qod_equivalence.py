"""Equivalence of the qod library with the paper scripts on the cable benchmark.

The paper scripts in src/ are run unchanged (their output folder is redirected
to a temporary directory, so data/ is never touched) and their results are
compared with the same quantities computed through the public API of qod.
Set QOD_VERBOSE=1 to print the largest relative difference of every check.
"""
import contextlib
import csv
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "src" / "engine.py").is_file():
    # e.g. an unpacked sdist, which ships the library but not the paper scripts
    raise unittest.SkipTest("the paper scripts in src/ are not available")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import qod                                   # noqa: E402
from qod.benchmarks import CableBenchmark     # noqa: E402

import cable_model as cm                     # noqa: E402
import engine as eg                          # noqa: E402

DIFFS = {}
TMP = None
NODE, M_WIN = 13, 50


def rel(a, b):
    """Largest absolute difference relative to the largest entry of the reference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = max(float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b))) / scale


def check(case, name, a, b, tol):
    d = rel(a, b)
    DIFFS[name] = max(d, DIFFS.get(name, 0.0))
    case.assertLessEqual(d, tol, f"{name}: relative difference {d:.3e} > {tol:.0e}")


def read_csv(name):
    with open(TMP / name, newline="") as fh:
        return list(csv.DictReader(fh))


def setUpModule():
    """Run the deterministic paper scripts once, writing into a temporary folder."""
    global TMP, ds, ms
    TMP = Path(tempfile.mkdtemp(prefix="qod_equiv_"))
    import deterministic_studies as ds
    import main_study as ms
    ds.DATA = TMP
    ms.DATA = TMP
    with contextlib.redirect_stdout(io.StringIO()):
        ms.main()
        for f in ("d1", "d4", "d6", "d7", "d8", "d10"):
            getattr(ds, f)()


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)
    if os.environ.get("QOD_VERBOSE", "0") not in ("", "0"):
        print("\nlargest relative differences, qod vs paper scripts:")
        for k, v in DIFFS.items():
            print(f"  {k:48s} {v:.2e}")


def engine_record(bench, steps, seed, t_on, t_off, pattern=None, amp=0.0, preload=None,
                  drift=None):
    """Plant and measurements of engine.simulate for runs=1, same random draws.

    Replicates the draw order of engine.simulate (stationary initial state,
    initial filter error, first process noise, then per step measurement noise
    and process noise; common random numbers make it independent of the
    monitor).  Returns the filter's first prediction and covariance and the
    measurement record.
    """
    rng = np.random.default_rng(seed)
    n, N, m, dt = bench.n, bench.N, bench.m, bench.dt
    A, Bd = bench.A, bench.Bd
    k_on, k_off = int(round(t_on / dt)), int(round(t_off / dt))
    f_pre = np.zeros(N) if preload is None else preload
    x_star = bench.equilibrium(f_pre)
    Pp_s, K_s, S_s, F_s = bench.steady(bench.C_at(x_star))
    P_post = (np.eye(n) - K_s @ bench.C_at(x_star)) @ Pp_s
    x = x_star[None] + rng.standard_normal((1, n)) @ eg._psd_sqrt(bench.P_ol).T
    xf = x - rng.standard_normal((1, n)) @ eg._psd_sqrt(P_post).T
    xp = xf @ A.T + (Bd @ f_pre)[None]
    x = x @ A.T + (Bd @ f_pre)[None] + (rng.standard_normal((1, N)) @ bench.Lw.T) @ Bd.T
    Pp = A @ np.broadcast_to(P_post, (1, n, n)) @ A.T + bench.Qx
    Y = np.zeros((steps, m))
    for k in range(steps):
        v = rng.standard_normal((1, m)) * bench.r_sd[None]
        Y[k] = (bench.h(x) + v)[0] + (0.0 if drift is None else drift)
        force = rng.standard_normal((1, N)) @ bench.Lw.T + f_pre[None]
        if pattern is not None and k_on <= k < k_off:
            force = force + amp * pattern[None]
        x = x @ A.T + force @ Bd.T
    return xp[0], Pp[0], Y


class CableModelEquivalence(unittest.TestCase):
    def test_matrices_are_identical(self):
        for kw in ({}, dict(discretization="euler"), dict(axial_stiffness=0.0),
                   dict(measurement_variance=1e-10)):
            lib = CableBenchmark(**kw)
            cfg = cm.CableConfig(**kw)
            mdl = cm.build_model(cfg)
            for a, b in ((lib.A, mdl["Ad"]), (lib.Bd, mdl["Bd"]), (lib.Ac, mdl["Ac"]),
                         (lib.gauge, mdl["G"]), (lib.alpha, mdl["ALPHA"]), (lib.ell, mdl["ELL"]),
                         (lib.xgrid, mdl["xgrid"]), (lib.Sigma_w, mdl["Sigma_w"]),
                         (lib.R, mdl["R"])):
                np.testing.assert_array_equal(a, b)
            bench = eg.Bench(cfg)
            np.testing.assert_array_equal(lib.system.C, bench.C_at(np.zeros(bench.n)))
            np.testing.assert_array_equal(lib.system.process_covariance, bench.Qx)
        DIFFS["A, B_d, G, alpha, ell, C, Sigma_w, R (4 variants)"] = 0.0

    def test_layouts_and_fibre_offset(self):
        for idx in (np.array([0, 6, 12, 15, 18, 20, 22, 25, 30, 36]), np.arange(10)):
            np.testing.assert_array_equal(CableBenchmark(channel_indices=idx).system.C,
                                          eg.Bench(channel_indices=idx).C_at(np.zeros(80)))
        mdl = cm.build_model()
        for r in (0.02, 0.5):
            np.testing.assert_array_equal(CableBenchmark(fibre_offset=r).ell,
                                          cm.fibre_offset_sensitivity(mdl, r))

    def test_output_map_jacobian_beta(self):
        rng = np.random.default_rng(0)
        for qs in (1.0, 3.0):
            lib, bench = CableBenchmark(quad_scale=qs), eg.Bench(quad_scale=qs)
            X = 0.5 * rng.standard_normal((6, lib.n))
            L = rng.standard_normal((lib.n, lib.n)) * 1e-2
            P = np.stack([L @ L.T] * 6)
            check(self, "h(x)", lib.system.h(X), bench.h(X), 1e-14)
            check(self, "Jacobian H(x)", lib.system.jacobian(X), bench.H(X), 1e-14)
            check(self, "beta = 1/2 tr(Q_j P)", lib.system.beta(P), bench.beta(P), 1e-13)

    def test_patterns_and_dictionary(self):
        lib, bench = CableBenchmark(), eg.Bench()
        for p in (0.0, 341.4, 350.0, 999.0):
            np.testing.assert_array_equal(lib.point_pattern(p), eg.point_pattern(bench, p))
        pos, D = lib.dictionary()
        pos2, D2 = eg.dictionary(bench)
        np.testing.assert_array_equal(pos, pos2)
        np.testing.assert_array_equal(D, D2)


class FrozenFilterEquivalence(unittest.TestCase):
    def test_steady_state(self):
        for R in (1e-5, 1e-10, 1e-12):
            lib, bench = CableBenchmark(measurement_variance=R), eg.Bench(measurement_variance=R)
            ss = qod.steady_state(lib.system)
            C, P, S, K, F = ds.frozen(bench)
            for name, a, b in (("P_bar", ss.P, P), ("K", ss.K, K), ("S", ss.S, S), ("F", ss.F, F)):
                check(self, f"steady state {name}", a, b, 1e-12)
        Pc, Kc, Sc = cm.steady_filter(cm.build_model(), ss.C)
        check(self, "steady state P_bar", ss.P, Pc, 1e-12)
        # at an operating point
        lib, bench = CableBenchmark(), eg.Bench()
        f = lib.sinusoidal_preload(0.05)
        xs = lib.equilibrium(f)
        ss = qod.steady_state(lib.system, xs)
        P, K, S, F = bench.steady(bench.C_at(bench.equilibrium(f)))
        # C*(x*) is formed as C + kappa s G here and as kappa (ell + s G) in engine.py: a
        # one-ulp difference that the ill-conditioned DARE (R = 1e-12) amplifies to ~1e-8
        check(self, "steady state under preload (K, S)", np.r_[ss.K.ravel(), ss.S.ravel()],
              np.r_[K.ravel(), S.ravel()], 1e-7)

    def test_centring_diagnostics_d1(self):
        rows = read_csv("det_noise.csv")
        for row in rows:
            lib = CableBenchmark(measurement_variance=float(row["R"]))
            ss = qod.steady_state(lib.system)
            dg = qod.centring_diagnostics(ss)
            check(self, "beta/sqrt(S) median (D1)", np.median(dg["beta_ratio"]),
                  float(row["beta_ratio_med"]), 1e-12)
            check(self, "beta/sqrt(S) max (D1)", dg["beta_ratio"].max(),
                  float(row["beta_ratio_max"]), 1e-12)
            check(self, "theta_max, eq. (14) (D1)", dg["theta_max"], float(row["theta_max"]), 1e-12)
            check(self, "M* (D1)", dg["M_star"], float(row["Mstar"]), 1e-10)
            check(self, "||Xi|| (D1)", dg["Xi_norm"], float(row["normXi"]), 1e-10)
            check(self, "rho(F) (D1)", ss.closed_loop_radius, float(row["rhoF"]), 1e-14)


class SignatureEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = CableBenchmark()
        cls.ss = qod.steady_state(cls.lib.system)

    def test_detectability_maps(self):
        rows = np.loadtxt(TMP / "detectability.csv", delimiter=",", skiprows=1)
        D5 = qod.detectability(qod.window_signature_matrix(self.ss, 250, M_WIN), self.ss.S)
        Dss = qod.detectability(qod.signature_matrix(self.ss), self.ss.S)
        check(self, "5-s detectability map (main_study)", D5 / D5.max(), rows[:, 1], 1e-11)
        check(self, "steady detectability D(p), Prop. 4", Dss / Dss.max(), rows[:, 2], 1e-11)
        v = np.loadtxt(TMP / "vulnerability.csv", delimiter=",", skiprows=1)
        J = np.diag(qod.attack_matrices(self.ss, self.lib.displacement_selector)[1])
        check(self, "steady damage J(d_p)", J / J.max(), v[:, 2], 1e-11)
        check(self, "damage/detectability ratio J/D", (J / Dss) / (J / Dss).max(), v[:, 3], 1e-11)

    def test_identifiability_angles_d4(self):
        rows = read_csv("det_identifiability.csv")
        pos, D = self.lib.dictionary()
        a5 = qod.signature_angles(qod.window_signature_matrix(self.ss, 250, M_WIN, D), self.ss.S)
        ass = qod.signature_angles(qod.signature_matrix(self.ss, D), self.ss.S)
        check(self, "whitened-signature angles, 5 s (D4)", a5,
              [float(r["angle_5s"]) for r in rows], 1e-7)
        check(self, "whitened-signature angles, steady (D4)", ass,
              [float(r["angle_ss"]) for r in rows], 1e-7)

    def test_thresholds(self):
        self.assertEqual(qod.bonferroni_threshold(10, 250, 0.05),
                         cm.bonferroni_chi_square_threshold(10, 250, 0.05))
        self.assertEqual(qod.bonferroni_threshold(10, 250, 0.05), chi2.ppf(1 - 0.05 / 250, 10))


class RunningFilterEquivalence(unittest.TestCase):
    """Seeded runs of engine.simulate against ExtendedKalmanFilter + test + localizer."""

    def _library_run(self, lib, xp, Pp, Y, *, second_order=True, preload=None, loc=None):
        ekf = qod.ExtendedKalmanFilter(lib.system, xp, Pp, second_order=second_order,
                                       known_input=preload)
        test = qod.WindowedChiSquare(lib.m, M_WIN)
        T, E, est = np.zeros(len(Y)), np.zeros_like(Y), np.full(len(Y), np.nan)
        for k, y in enumerate(Y):
            st = ekf.step(y)
            T[k] = test.update(st.innovation, st.S)
            E[k] = st.innovation
            if loc is not None:
                e = loc.update(st, T[k], test.mean)
                est[k] = np.nan if e is None else e
        return T, E, est

    def test_illustrative_event_detection_and_localization(self):
        """main_study's run: 100 N/m at node 14 for 5 s, seed 3 (detection.csv, localization.csv)."""
        lib, bench = CableBenchmark(), eg.Bench()
        x0 = lib.xgrid[NODE]
        gam, pre = chi2.ppf(1 - 0.05 / 250, 10), chi2.ppf(0.90, 10)
        xp, Pp, Y = engine_record(bench, 750, 3, 5.0, 10.0, lib.point_pattern(x0), 100.0)
        pos, D = lib.dictionary()
        loc = qod.GLRLocalizer(lib.system, D, M_WIN, gam, pre, labels=pos)
        T, E, est = self._library_run(lib, xp, Pp, Y, loc=loc)
        det = np.loadtxt(TMP / "detection.csv", delimiter=",", skiprows=1)
        check(self, "statistic T_k, seeded event run (750 steps)", T, det[:, 1], 1e-9)
        locs = np.loadtxt(TMP / "localization.csv", delimiter=",", skiprows=1)
        k_loc = np.rint(locs[:, 0] / lib.dt).astype(int)
        np.testing.assert_array_equal(est[k_loc], locs[:, 1])
        t = np.arange(750) * lib.dt
        ev = (t >= 5.0) & (t < 10.0)
        lib_steps = np.flatnonzero(ev & ~np.isnan(est))
        np.testing.assert_array_equal(lib_steps, k_loc)
        DIFFS["GLR estimates, seeded event run"] = 0.0
        self.assertLess(np.median(np.abs(locs[:, 1] - x0)), lib.dx)

    def test_first_order_filter_and_innovations(self):
        lib, bench = CableBenchmark(), eg.Bench()
        scen = eg.Scenario(steps=300, t_on=2.0, t_off=5.0,
                           pattern=lib.point_pattern(lib.xgrid[NODE]), amp=50.0)
        for method, so in (("ekf2", True), ("ekf1", False)):
            r = eg.simulate(bench, scen, eg.Monitor(method, windows=(M_WIN,), primary=M_WIN,
                                                    history=True), runs=1, seed=11)
            xp, Pp, Y = engine_record(bench, 300, 11, 2.0, 5.0, scen.pattern, 50.0)
            T, E, _ = self._library_run(lib, xp, Pp, Y, second_order=so)
            check(self, f"centred innovation, {method} run", E, r["hi_e"], 1e-9)
            check(self, f"statistic T_k, {method} run", T, r["hi_T"], 1e-9)

    def test_known_preload(self):
        lib, bench = CableBenchmark(), eg.Bench()
        f = lib.sinusoidal_preload(0.05)
        scen = eg.Scenario(steps=200, t_on=1.5, t_off=3.0, preload=f,
                           pattern=lib.point_pattern(lib.xgrid[NODE]), amp=50.0)
        r = eg.simulate(bench, scen, eg.Monitor("ekf2", windows=(M_WIN,), primary=M_WIN,
                                                history=True), runs=1, seed=5)
        xp, Pp, Y = engine_record(bench, 200, 5, 1.5, 3.0, scen.pattern, 50.0, preload=f)
        T, E, _ = self._library_run(lib, xp, Pp, Y, preload=f)
        check(self, "centred innovation, run under preload", E, r["hi_e"], 1e-8)

    def test_bias_rejection_statistic(self):
        """Projected statistic of Corollary 1 against engine's (scenario H of the campaign)."""
        lib, bench = CableBenchmark(), eg.Bench()
        ss = qod.steady_state(lib.system)
        C0 = bench.C_at(np.zeros(bench.n))
        _, Kb, _, Fb = bench.steady(C0)
        L_b = np.eye(bench.m) - C0 @ np.linalg.solve(np.eye(bench.n) - Fb, bench.A @ Kb)
        check(self, "bias gain L_b = (I + Xi)^-1, Cor. 1", ss.bias_gain, L_b, 1e-12)
        check(self, "bias gain L_b = (I + Xi)^-1, Cor. 1",
              np.linalg.inv(np.eye(lib.m) + ss.Xi), L_b, 1e-10)
        drift = 2e-6 * np.ones(lib.m)
        scen = eg.Scenario(steps=300, t_on=3.0, t_off=5.0,
                           pattern=lib.point_pattern(lib.xgrid[NODE]), amp=50.0)
        mon = eg.Monitor("ekf2", windows=(M_WIN,), primary=M_WIN, drift=drift,
                         project=(L_b @ np.ones(lib.m))[:, None])
        r = eg.simulate(bench, scen, mon, runs=1, seed=21)
        xp, Pp, Y = engine_record(bench, 300, 21, 3.0, 5.0, scen.pattern, 50.0, drift=drift)
        br = qod.BiasRejection(ss, np.ones((lib.m, 1)))
        ekf = qod.ExtendedKalmanFilter(lib.system, xp, Pp)
        test = qod.WindowedChiSquare(lib.m, M_WIN)
        Tq = np.zeros(300)
        for k, y in enumerate(Y):
            st = ekf.step(y)
            test.update(st.innovation, st.S)
            Tq[k] = br.statistic(test.mean, M_WIN)
        pr = r["extra"]["proj"]
        check(self, "projected statistic max over event (Cor. 1)", Tq[150:250].max(),
              pr["max_ev"][0], 1e-9)
        check(self, "projected statistic max before event (Cor. 1)", Tq[100:150].max(),
              pr["pre_max"][0], 1e-9)
        self.assertEqual(br.dof, 9)
        self.assertEqual(br.threshold(0.05 / 100), pr["gamma"])


class BlindSpotEquivalence(unittest.TestCase):
    def test_blind_subspace_and_operating_point(self):
        import geometry_studies as gs
        base, lib0 = eg.Bench(), CableBenchmark()
        xs = lib0.equilibrium(lib0.sinusoidal_preload(0.10))
        Gam = np.linalg.solve(np.eye(base.n) - base.A, base.Bd)
        for r_off in (0.0, 0.02, 0.5):
            lib = CableBenchmark(fibre_offset=r_off)
            b = eg.Bench(ell=cm.fibre_offset_sensitivity(base.model, r_off))
            U0, Ux = qod.undetectable_subspace(lib.system), qod.undetectable_subspace(lib.system, xs)
            K0, Kx = gs.kernel(b.C_at(np.zeros(b.n)) @ Gam), gs.kernel(b.C_at(xs) @ Gam)
            self.assertEqual(U0.shape[1], 30)
            self.assertEqual(U0.shape[1], K0.shape[1])
            # arccos-based angles (as in src/) resolve about 1e-6 degrees
            self.assertLess(qod.largest_principal_angle(U0, K0), 1e-5)
            check(self, "blind-subspace angle at rest vs preload (geometry_studies)",
                  qod.largest_principal_angle(U0, Ux) + 1.0, gs.angle(K0, Kx) + 1.0, 1e-5)
        ss = qod.steady_state(lib0.system, xs)
        self.assertLess(qod.gain_free_residual(ss), 1e-9)
        lam = qod.channel_gains(lib0.system, lib0.alpha, xs)
        np.testing.assert_allclose(lib0.system.linearize(xs),
                                   np.diag(lam) @ lib0.system.linearize(None), rtol=1e-12,
                                   atol=1e-15)

    def test_near_collocation_bound_d7(self):
        rows = read_csv("det_collocation_bound.csv")
        b0 = CableBenchmark()
        shape_state = b0.equilibrium(np.sin(np.pi * (np.arange(b0.N) + 1) / (b0.N + 1)))
        su = np.abs(b0.gauge @ shape_state[:b0.N]).max()
        for row in rows:
            r_off, sign, slope = float(row["offset_m"]), float(row["direction"]), float(row["slope"])
            lib = CableBenchmark(fibre_offset=r_off)
            xs = sign * (slope / su) * shape_state
            nb = qod.near_collocation_bound(lib.system, lib.alpha, xs)
            check(self, "eps' (Prop. 6, D7)", nb.eps_prime, float(row["eps_prime"]), 1e-10)
            check(self, "rho~ (Prop. 6, D7)", nb.rho_tilde, float(row["rho_tilde"]), 1e-12)
            check(self, "min channel gain (Prop. 6, D7)", nb.min_gain, float(row["min_gain"]), 1e-12)
            check(self, "sin bound, eq. (23) (D7)", nb.bound_sin, float(row["bound_sin"]), 1e-10)
            check(self, "eps' rho~ bound, eq. (23) (D7)", nb.coarse_bound_sin,
                  float(row["bound2_sin"]), 1e-10)
            check(self, "actual principal angle (D7)", nb.angle_deg + 1.0,
                  float(row["angle_deg"]) + 1.0, 1e-5)
            self.assertLessEqual(nb.angle_deg, nb.bound_deg + 1e-5)   # Prop. 6 holds

    def test_operating_range_d6(self):
        rows = [r for r in read_csv("det_operating_range.csv") if r["load"].startswith("steady")]
        lib = CableBenchmark()
        for row in rows:
            amp = float(row["load"].split()[3])
            xs = lib.equilibrium(amp * lib.point_pattern(lib.xgrid[NODE]))
            lam = qod.channel_gains(lib.system, lib.alpha, float(row["direction"]) * xs)
            check(self, "channel gains lambda_j (Prop. 5, D6)", lam.min(), float(row["min_gain"]),
                  1e-12)


class AttackerEquivalence(unittest.TestCase):
    def test_certificate_d8(self):
        rows = read_csv("det_certificate.csv")
        layouts = dict(ds.LAYOUTS)
        S_u = CableBenchmark().displacement_selector
        cache = {}
        for name, idx in layouts.items():
            lib = CableBenchmark(channel_indices=idx)
            cache[name] = qod.steady_state(lib.system)
        horizons = sorted({float(r["horizon"]) for r in rows})
        for h in horizons:
            maps = {}
            for name in layouts:
                ss = cache[name]
                if np.isinf(h):
                    W, V = qod.attack_matrices(ss, S_u)
                    W = M_WIN * W
                else:
                    W, V = qod.attack_matrices(ss, S_u, int(round(h / 0.02)), M_WIN)
                maps[name] = (np.diag(W), np.diag(V))
            eta = 0.25 * np.median(maps[ds.LAYOUTS[0][0]][0])
            base = qod.dictionary_certificate(*maps[ds.LAYOUTS[0][0]], eta, 1.0, 1e-3)
            for row in (r for r in rows if float(r["horizon"]) == h):
                r_p, J = maps[row["placement"]]
                c = qod.dictionary_certificate(r_p, J, eta, 1.0, 1e-3)
                check(self, "Phi_D relative (Remark 6, D8)", c.Phi / base.Phi,
                      float(row["Phi_rel"]), 1e-9)
                check(self, "J*_D relative (Remark 6, D8)", c.J_star / base.J_star,
                      float(row["Theta_rel"]), 1e-9)
                check(self, "min detectability (D8)", (r_p / r_p.max()).min(),
                      float(row["minD_rel"]), 1e-7)
                for tol in (1e-3, 2e-3, 5e-3):
                    ct = qod.dictionary_certificate(r_p, J, eta, 1.0, tol)
                    check(self, "Psi_D (Remark 6, D8)", ct.Psi / J.max() + 1.0,
                          float(row[f"Psi_tol{tol:g}"]) + 1.0, 1e-9)
                    self.assertEqual(ct.blind, int(row[f"blind_rays_tol{tol:g}"]))

    def test_gain_dependence_d8(self):
        rows = read_csv("det_gain_dependence.csv")
        lib = CableBenchmark()
        s1 = qod.steady_state(lib.system)
        s2 = qod.steady_state(lib.system, R=1e4 * lib.R)
        for row in rows:
            h = float(row["horizon"])
            if np.isinf(h):
                g1, g2 = qod.signature_matrix(s1), qod.signature_matrix(s2)
            else:
                k = int(round(h / lib.dt))
                g1 = qod.window_signature_matrix(s1, k, M_WIN)
                g2 = qod.window_signature_matrix(s2, k, M_WIN)
            ang = qod.largest_principal_angle(qod.kernel_basis(g1), qod.kernel_basis(g2))
            check(self, "gain dependence of the blind set (Sec. 6.3, D8)", ang + 1.0,
                  float(row["angle_deg"]) + 1.0, 1e-5)

    def test_second_order_stealth_d10(self):
        rows = read_csv("det_stealth_quadric.csv")
        for row in rows:
            r_off = float(row["offset_m"])
            lib = CableBenchmark(fibre_offset=r_off)
            ss = qod.steady_state(lib.system)
            Gam = qod.steady_map(lib.system)
            U = qod.undetectable_subspace(lib.system)
            V = Gam[:lib.N].T @ Gam[:lib.N]
            w, Z = np.linalg.eigh(U.T @ V @ U)
            d = U @ Z[:, -1]
            check(self, "second-order noncentrality, eq. (28) (D10)",
                  qod.second_order_noncentrality(ss, d) + 1e-30,
                  float(row["noncentrality_per_a4"]) + 1e-30, 1e-9)
            # the same direction from the attacker API (Theorem 1, eta = 0)
            W, V2 = qod.attack_matrices(ss, lib.displacement_selector)
            val, d2 = qod.perfect_stealth(V2, W, 1.0)
            check(self, "perfect-stealth damage lambda_max(Pi V Pi), Thm. 1", val, w[-1], 1e-8)
            self.assertGreater(abs(d2 @ d), 1 - 1e-6)


if __name__ == "__main__":
    unittest.main()
