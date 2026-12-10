"""Unit tests of the qod library on small systems (no paper scripts involved)."""
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import qod                                   # noqa: E402
from qod.benchmarks import CableBenchmark     # noqa: E402


def example1(q=0.1):
    """Example 1 of the paper: x+ = diag(0.5, 0.95) x + w, y = x1 + q/2 x2^2 + omega."""
    return qod.QuadraticOutputSystem(np.diag([0.5, 0.95]), np.eye(2)[:, :1], [[1.0, 0.0]],
                                     [np.diag([0.0, q])], Sigma_w=np.eye(2), R=[[1.0]],
                                     B=np.eye(2))


class ModelTests(unittest.TestCase):
    def test_validation_errors(self):
        A, Bd, C = np.eye(2) * 0.5, np.eye(2), np.eye(2)
        ok = dict(Sigma_w=np.eye(2), R=np.eye(2))
        with self.assertRaisesRegex(ValueError, "square"):
            qod.QuadraticOutputSystem(np.ones((2, 3)), Bd, C, G=C, **ok)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            qod.QuadraticOutputSystem(A, Bd, C, **ok)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            qod.QuadraticOutputSystem(A, Bd, C, [np.array([[0, 1], [0, 0]])] * 2, **ok)
        with self.assertRaisesRegex(ValueError, "positive definite"):
            qod.QuadraticOutputSystem(A, Bd, C, G=C, Sigma_w=np.eye(2), R=np.zeros((2, 2)))
        with self.assertRaisesRegex(ValueError, "semidefinite"):
            qod.QuadraticOutputSystem(A, Bd, C, G=C, Sigma_w=-np.eye(2), R=np.eye(2))
        with self.assertRaisesRegex(ValueError, "dimension 1 must be 2"):
            qod.QuadraticOutputSystem(A, Bd, np.ones((2, 3)), G=C, **ok)
        with self.assertRaisesRegex(ValueError, "m=2 matrices"):
            qod.QuadraticOutputSystem(A, Bd, C, [np.eye(2)], **ok)

    def test_rank_one_matches_general_form(self):
        rng = np.random.default_rng(1)
        n, m = 4, 3
        A = 0.3 * rng.standard_normal((n, n))
        Bd, C, G = rng.standard_normal((n, 2)), rng.standard_normal((m, n)), rng.standard_normal((m, n))
        kap = np.array([0.5, -1.0, 2.0])
        kw = dict(Sigma_w=np.eye(2), R=np.eye(m))
        s1 = qod.QuadraticOutputSystem(A, Bd, C, G=G, kappa=kap, **kw)
        s2 = qod.QuadraticOutputSystem(A, Bd, C, [k * np.outer(g, g) for k, g in zip(kap, G)], **kw)
        X = rng.standard_normal((5, n))
        L = rng.standard_normal((n, n))
        np.testing.assert_allclose(s1.h(X), s2.h(X), rtol=1e-12)
        np.testing.assert_allclose(s1.jacobian(X), s2.jacobian(X), rtol=1e-12)
        np.testing.assert_allclose(s1.beta(L @ L.T), s2.beta(L @ L.T), rtol=1e-12)
        # Jacobian by finite differences
        x, eps = X[0], 1e-6
        fd = np.stack([(s2.h(x + eps * e) - s2.h(x - eps * e)) / (2 * eps) for e in np.eye(n)], 1)
        np.testing.assert_allclose(s2.jacobian(x), fd, rtol=1e-6, atol=1e-8)

    def test_assumption_checks(self):
        s = example1()
        self.assertTrue(s.check_assumptions().ok)
        bad = qod.QuadraticOutputSystem(np.diag([1.2, 0.5]), np.eye(2), [[0.0, 1.0]],
                                        G=[[0.0, 1.0]], Sigma_w=np.eye(2), R=[[1.0]])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rep = bad.check_assumptions()
        self.assertFalse(rep.schur or rep.detectable)
        self.assertGreaterEqual(len(w), 2)
        with self.assertRaises(RuntimeError):
            qod.steady_state(bad)

    def test_simulate_is_reproducible(self):
        s = example1()
        X1, Y1 = qod.simulate(s, 50, np.random.default_rng(4), disturbance=lambda k: [1.0])
        X2, Y2 = qod.simulate(s, 50, np.random.default_rng(4), disturbance=np.ones((50, 1)))
        np.testing.assert_array_equal(Y1, Y2)
        self.assertEqual(X1.shape, (50, 2))
        self.assertEqual(Y1.shape, (50, 1))


class PaperExampleTests(unittest.TestCase):
    def test_example1_numbers(self):
        """Example 1: Xi = 0.53, beta/sqrt(S) = 0.35, theta = 0.50 and test-only mean -0.178 at q = 0.1."""
        dg = qod.centring_diagnostics(qod.steady_state(example1(0.1)))
        ss = qod.steady_state(example1(0.1))
        self.assertAlmostEqual(ss.Xi[0, 0], 0.53, places=2)
        self.assertAlmostEqual(dg["beta_ratio"][0], 0.35, places=2)
        self.assertAlmostEqual(dg["theta"][0], 0.50, places=2)
        self.assertAlmostEqual(dg["first_order_bias"][0], -0.178, places=3)
        if not (ROOT / "src" / "nonaligned_example.py").is_file():
            self.skipTest("paper scripts in src/ not available")
        sys.path.insert(0, str(ROOT / "src"))
        import nonaligned_example as ne
        P, S, K, Xi, beta, gq = ne.frozen(0.1)
        np.testing.assert_allclose(ss.P, P, rtol=1e-13)
        np.testing.assert_allclose(ss.K[:, 0], K, rtol=1e-13)
        np.testing.assert_allclose([ss.S[0, 0], ss.Xi[0, 0], dg["beta"][0]], [S, Xi, beta],
                                   rtol=1e-13)

    def test_scalar_verification_example(self):
        """Verification of Proposition 2: a = 0.95, Xi = 11.5; theta 0.034/0.069/0.137."""
        for q, th in ((0.05, 0.034), (0.1, 0.069), (0.2, 0.137)):
            s = qod.QuadraticOutputSystem([[0.95]], [[1.0]], [[1.0]], G=[[1.0]], kappa=q,
                                          Sigma_w=[[1.0]], R=[[1.0]])
            ss = qod.steady_state(s)
            self.assertAlmostEqual(ss.Xi[0, 0], 11.5, places=1)
            self.assertAlmostEqual(qod.centring_diagnostics(ss)["theta_max"], th, places=3)


class DetectionTests(unittest.TestCase):
    def test_window_statistic_matches_direct_formula(self):
        rng = np.random.default_rng(2)
        m, M = 3, 7
        L = rng.standard_normal((m, m))
        S = L @ L.T + np.eye(m)
        E = rng.standard_normal((30, m))
        test = qod.WindowedChiSquare(m, M, threshold=5.0)
        for k, e in enumerate(E):
            T = test.update(e, S)
            if k < M - 1:
                self.assertEqual(T, 0.0)
            else:
                eb = E[k - M + 1:k + 1].mean(axis=0)
                self.assertAlmostEqual(T, M * eb @ np.linalg.solve(S, eb), places=10)
        self.assertEqual(test.alarm, T > 5.0)

    def test_signature_limits_and_noncentrality(self):
        ss = qod.steady_state(example1())
        G = qod.signature_matrix(ss)
        np.testing.assert_allclose(qod.transient_signature_matrix(ss, 2000), G, rtol=1e-12)
        np.testing.assert_allclose(qod.window_signature_matrix(ss, 3000, 10), G, rtol=1e-12)
        delta = qod.noncentrality(G[:, 0], ss.S, 50)
        self.assertAlmostEqual(delta, 50 * qod.detectability(G, ss.S)[0])
        gam = qod.chi2_threshold(1, 0.005)
        self.assertGreater(qod.detection_probability(delta, 1, gam), 0.005)
        self.assertAlmostEqual(float(qod.detection_probability(0.0, 1, gam)), 0.005)

    def test_bias_rejection_is_invariant(self):
        b = CableBenchmark()
        ss = qod.steady_state(b.system)
        br = qod.BiasRejection(ss, np.ones(b.m))
        e = np.random.default_rng(0).standard_normal(b.m) * 1e-6
        T0 = br.statistic(e, 50)
        T1 = br.statistic(e + 3e-5 * br.directions[:, 0], 50)
        self.assertAlmostEqual(T0, T1, delta=1e-9 * T0)
        self.assertEqual(br.dof, b.m - 1)


class LocalizationTests(unittest.TestCase):
    def test_glr_scores_pick_the_true_element(self):
        b = CableBenchmark()
        ss = qod.steady_state(b.system)
        pos, D = b.dictionary()
        mu = qod.signature_matrix(ss, D)
        ang = qod.signature_angles(mu, ss.S)
        for p in (10, 26, 40, 60):                     # rays under the channels
            scores = qod.glr_scores(3.0 * mu[:, p], mu, ss.S, 50)
            self.assertEqual(int(np.argmax(scores)), p)
            self.assertGreater(ang[p], 0.1)
        # beyond the last gauge (x > 900 m) the rays are blind: not identifiable
        self.assertLess(ang[-1], 1e-3)

    def test_monitor_detects_step_on_example1(self):
        s = example1(0.02)
        rng = np.random.default_rng(7)
        _, Y = qod.simulate(s, 600, rng, disturbance=lambda k: [1.0 if k >= 300 else 0.0])
        gam = qod.bonferroni_threshold(1, 600, 0.05)
        res = qod.run_monitor(s, Y, window=50, threshold=gam)
        self.assertGreater(np.mean(res.statistic[400:] > gam), 0.9)
        self.assertLess(np.mean(res.statistic[50:300] > gam), 0.05)


class AttackerTests(unittest.TestCase):
    @staticmethod
    def brute_force(V, W, eta, fbar, n=2_000_001):
        """Exact reduction of (26) in two dimensions: max over unit u of min(fbar^2, eta/u'Wu) u'Vu."""
        th = np.linspace(0, np.pi, n)
        U = np.stack([np.cos(th), np.sin(th)])
        w = np.einsum("in,ij,jn->n", U, W, U)
        v = np.einsum("in,ij,jn->n", U, V, U)
        a2 = np.minimum(fbar**2, eta / np.maximum(w, 1e-300))
        return float(np.max(a2 * v))

    def test_optimal_attack_matches_brute_force(self):
        rng = np.random.default_rng(3)
        for _ in range(40):
            Ar, Br = rng.standard_normal((2, 2)), rng.standard_normal((int(rng.integers(1, 3)), 2))
            V, W = Ar @ Ar.T, Br.T @ Br
            eta, fbar = rng.uniform(0.1, 3), rng.uniform(0.1, 3)
            sol = qod.optimal_attack(V, W, eta, fbar)
            self.assertLessEqual(sol.d @ W @ sol.d, eta * (1 + 1e-9))
            self.assertLessEqual(sol.d @ sol.d, fbar**2 * (1 + 1e-9))
            self.assertLessEqual(sol.upper_bound - sol.value, 1e-7 * max(sol.value, 1e-12))
            bf = self.brute_force(V, W, eta, fbar)       # grid: a lower bound
            self.assertLessEqual(bf, sol.upper_bound * (1 + 1e-9))
            self.assertAlmostEqual(sol.value, bf, delta=1e-5 * sol.value)

    def test_higher_dimension_dual_gap(self):
        rng = np.random.default_rng(4)
        for _ in range(30):
            nd = int(rng.integers(3, 8))
            Ar, Br = rng.standard_normal((nd, nd)), rng.standard_normal((int(rng.integers(1, nd)), nd))
            sol = qod.optimal_attack(Ar @ Ar.T, Br.T @ Br, rng.uniform(0.1, 3), rng.uniform(0.1, 3))
            # relative duality gap; 1e-6 leaves room for differences between BLAS builds
            self.assertLessEqual(sol.upper_bound - sol.value, 1e-6 * sol.value)

    def test_theorem1_ratio_and_perfect_stealth(self):
        V = np.diag([1.0, 2.0, 0.0])
        W = np.diag([1.0, 0.5, 0.0])                   # ker W = ker V = e3
        r, d = qod.damage_to_detection_ratio(V, W)
        self.assertAlmostEqual(r, 4.0)
        self.assertAlmostEqual(abs(d[1]), 1.0)
        self.assertEqual(qod.perfect_stealth(V, W, 2.0)[0], 0.0)
        V2 = np.diag([1.0, 2.0, 3.0])                  # e3 undetectable and damaging
        self.assertEqual(qod.damage_to_detection_ratio(V2, W)[0], float("inf"))
        self.assertAlmostEqual(qod.perfect_stealth(V2, W, 2.0)[0], 12.0)
        cert = qod.placement_certificate(V, W, 0.5, 1.0)
        self.assertEqual((cert.Psi, cert.blind), (0.0, 1))
        self.assertLessEqual(cert.J_star, min(cert.Phi * 0.5, 1.0 * 2.0) + 1e-12)

    def test_cable_certificate_remark6(self):
        """Remark 6: on the cable Gamma_u is injective and n_d > m, so Psi > 0 and Phi = inf."""
        b = CableBenchmark()
        ss = qod.steady_state(b.system)
        W, V = qod.attack_matrices(ss, b.displacement_selector)
        cert = qod.placement_certificate(V, W, eta=float(np.median(np.diag(W))), fbar=1.0)
        self.assertEqual(cert.Phi, float("inf"))
        self.assertGreater(cert.Psi, 0.0)
        self.assertEqual(cert.blind, b.N - b.m)
        self.assertGreaterEqual(cert.J_star, cert.Psi * (1 - 1e-9))

    def test_sdp_relaxation_if_available(self):
        try:
            import cvxpy as cp
        except ImportError:
            self.skipTest("cvxpy not installed (optional extra [sdp])")
        rng = np.random.default_rng(7)
        for _ in range(10):
            nd = int(rng.integers(2, 6))
            Ar, Br = rng.standard_normal((nd, nd)), rng.standard_normal((int(rng.integers(1, nd + 1)), nd))
            V, W, eta, f2 = Ar @ Ar.T, Br.T @ Br, rng.uniform(0.1, 3), rng.uniform(0.1, 3)
            X = cp.Variable((nd, nd), symmetric=True)
            pr = cp.Problem(cp.Maximize(cp.trace(V @ X)),
                            [X >> 0, cp.trace(W @ X) <= eta, cp.trace(X) <= f2])
            pr.solve(solver=cp.SCS, eps=1e-9, max_iters=200000)
            sol = qod.optimal_attack(V, W, eta, np.sqrt(f2))
            self.assertAlmostEqual(sol.value, pr.value, delta=1e-4 * pr.value)


class BlindSpotTests(unittest.TestCase):
    def test_collocation_invariance(self):
        """Proposition 5: under collocation the blind subspace does not move with x*."""
        b = CableBenchmark()
        xs = b.equilibrium(b.sinusoidal_preload(0.05))
        self.assertFalse(np.any(qod.collocation_defect(b.system, b.alpha)))
        nb = qod.near_collocation_bound(b.system, b.alpha, xs)
        self.assertEqual(nb.bound_sin, 0.0)
        self.assertLess(nb.angle_deg, 1e-5)
        with self.assertRaises(ValueError):
            qod.channel_gains(example1(), [1.0], np.zeros(2))


class WindowSignatureShortHorizonTests(unittest.TestCase):
    """B1: windows that close fewer than M samples after the onset."""

    def test_short_horizon_matches_noise_free_recursion(self):
        ss = qod.steady_state(example1(0.1))
        C, F, Bd = ss.C, ss.F, ss.system.Bd
        M, pre, d = 20, 30, np.array([0.7])
        test = qod.WindowedChiSquare(1, M)
        nu = np.zeros(2)                                 # prediction-error mean
        for j in range(pre + 3 * M):
            k = j - pre                                  # samples since the onset
            test.update(C @ nu, ss.S)
            if k >= 1:
                np.testing.assert_allclose(test.mean, qod.window_signature_matrix(ss, k, M) @ d,
                                           rtol=1e-12, atol=1e-15)
            if k >= 0:                                   # step enters x[k] -> x[k+1]
                nu = F @ nu + Bd @ d
        # short horizon is a fraction of the full-window value, not the k-sample mean
        G5 = qod.window_signature_matrix(ss, 5, M)
        mean5 = np.mean([qod.transient_signature_matrix(ss, i) for i in range(1, 6)], axis=0)
        np.testing.assert_allclose(G5, mean5 * 5 / M, rtol=1e-12)
        W, _ = qod.attack_matrices(ss, np.eye(2), horizon=5, window=M)
        np.testing.assert_allclose(W, M * G5.T @ np.linalg.solve(ss.S, G5), rtol=1e-12)
        with self.assertRaisesRegex(ValueError, "k_end"):
            qod.window_signature_matrix(ss, 0, M)

    def test_short_horizon_monte_carlo_noncentrality(self):
        """Mean of T_k for a window closing k_end < M samples after a step (Monte Carlo)."""
        s = example1(0.0)                                # linear channel: exact chi-square
        ss = qod.steady_state(s)
        M, k_end, onset, d = 20, 8, 150, np.array([1.5])
        lam = float(qod.noncentrality(qod.window_signature_matrix(ss, k_end, M) @ d, ss.S, M))
        rng = np.random.default_rng(3)
        dist = lambda k: d if k >= onset else 0.0 * d   # noqa: E731  enters x[onset+1]
        T = np.array([qod.run_monitor(s, qod.simulate(s, onset + k_end + 1, rng,
                                                      disturbance=dist)[1],
                                      window=M, threshold=None, steady=ss).statistic[-1]
                      for _ in range(1500)])
        self.assertGreater(lam, 1.0)
        self.assertAlmostEqual(T.mean(), 1.0 + lam, delta=4 * T.std() / np.sqrt(T.size))
        # dividing by k_end instead of M would predict a much larger mean
        lam_wrong = lam * (M / k_end) ** 2
        self.assertGreater(1.0 + lam_wrong - T.mean(), 10 * T.std() / np.sqrt(T.size))


class RobustnessTests(unittest.TestCase):
    def test_nan_measurements_raise(self):
        s = example1(0.02)
        _, Y = qod.simulate(s, 100, 0)
        Y[37, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "row 37"):
            qod.run_monitor(s, Y, window=10, threshold=5.0)
        ekf = qod.ExtendedKalmanFilter(s, np.zeros(2), qod.steady_state(s).P)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ekf.step([np.inf])
        with self.assertRaisesRegex(ValueError, "shape"):
            qod.run_monitor(s, np.zeros((10, 2)), window=5, threshold=5.0)

    def test_argument_validation(self):
        s = example1()
        ss = qod.steady_state(s)
        with self.assertRaisesRegex(ValueError, "window"):
            qod.WindowedChiSquare(1, 2.5)
        with self.assertRaisesRegex(ValueError, "window"):
            qod.run_monitor(s, np.zeros(10), window=0, threshold=1.0)
        with self.assertRaisesRegex(ValueError, "x_star"):
            qod.steady_state(s, [1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "Sigma_w"):
            qod.QuadraticOutputSystem(np.eye(2) * 0.5, np.ones((2, 1)), [[1.0, 0.0]],
                                      G=[[0.0, 1.0]], Sigma_w=np.eye(2), R=[[1.0]])
        with self.assertRaisesRegex(ValueError, "kappa"):
            qod.QuadraticOutputSystem(np.eye(2) * 0.5, np.eye(2), np.eye(2), G=np.eye(2),
                                      kappa=[1.0, 2.0, 3.0], Sigma_w=np.eye(2), R=np.eye(2))
        with self.assertRaisesRegex(ValueError, "real"):
            qod.steady_state(s, [1j, 0.0])
        with self.assertRaisesRegex(ValueError, "labels"):
            qod.GLRLocalizer(s, np.eye(1), 10, 5.0, 2.0, labels=["a", "b"])
        with self.assertRaisesRegex(ValueError, "zero"):
            qod.dictionary_certificate([0.0, 0.0], [1.0, 2.0], 1.0)
        with self.assertRaisesRegex(ValueError, "length 1"):
            qod.second_order_noncentrality(ss, [1.0, 2.0])
        # 1-D shortcuts: one disturbance column, one output row, a 1-D record
        s1 = qod.QuadraticOutputSystem(np.diag([0.5, 0.95]), [1.0, 0.0], [1.0, 0.0],
                                       [np.diag([0.0, 0.1])], Sigma_w=np.eye(2), R=1.0,
                                       B=np.eye(2))
        np.testing.assert_array_equal(s1.Bd, example1().Bd)
        r = qod.run_monitor(s1, np.zeros(20), window=5, threshold=None)
        self.assertIsNone(r.first_alarm)
        self.assertEqual(r.alarms.size, 0)

    def test_integrator_errors(self):
        s = qod.QuadraticOutputSystem([[1.0, 0.1], [0.0, 0.5]], np.eye(2), np.eye(2),
                                      G=np.zeros((2, 2)), Sigma_w=np.eye(2), R=np.eye(2))
        ss = qod.steady_state(s)                          # the filter itself exists
        with self.assertRaisesRegex(ValueError, r"Xi = .* needs I - A invertible"):
            ss.Xi
        dg = qod.centring_diagnostics(ss)
        self.assertTrue(np.all(np.isnan(dg["first_order_bias"])))
        with self.assertRaisesRegex(ValueError, "Schur"):
            s.equilibrium([1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "I - A invertible"):
            qod.gain_free_residual(ss)
        with self.assertWarnsRegex(UserWarning, "Schur"):
            rep = s.check_assumptions()
        self.assertTrue(rep.ok_filter)
        self.assertFalse(rep.ok)

    def test_signature_angles_with_a_blind_element(self):
        ss = qod.steady_state(example1())
        S = np.eye(2)
        sig = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.1, 1.0]])
        with self.assertWarnsRegex(UserWarning, r"\[1\]"):
            ang = qod.signature_angles(sig, S)
        self.assertTrue(np.isnan(ang[1]))
        self.assertFalse(np.any(np.isnan(ang[[0, 2, 3]])))
        self.assertAlmostEqual(ang[0], np.degrees(np.arctan(0.1)), places=10)
        del ss

    def test_simulate_seed_and_constant_disturbance(self):
        s = example1(0.02)
        X1, Y1 = qod.simulate(s, 50, 11, disturbance=[0.5])
        X2, Y2 = qod.simulate(s, 50, np.random.default_rng(11),
                              disturbance=lambda k: [0.5])
        np.testing.assert_array_equal(Y1, Y2)
        X3, _ = qod.simulate(s, 50, 11, disturbance=np.full((50, 1), 0.5))
        np.testing.assert_array_equal(X1, X3)
        with self.assertRaisesRegex(ValueError, "disturbance"):
            qod.simulate(s, 50, 11, disturbance=np.zeros((49, 1)))

    def test_store_states_and_localizer_reset(self):
        s = example1(0.02)
        _, Y = qod.simulate(s, 300, 5, disturbance=lambda k: [2.0 if k >= 150 else 0.0])
        loc = qod.GLRLocalizer(s, np.eye(1), 30, 8.0, 3.0, labels=["d"])
        r1 = qod.run_monitor(s, Y, window=30, threshold=8.0, localizer=loc, store_states=True)
        self.assertEqual(r1.x_hat.shape, (300, 2))
        self.assertEqual(r1.S.shape, (300, 1, 1))
        np.testing.assert_allclose(r1.statistic[29:],
                                   30 * r1.e_bar[29:, 0] ** 2 / r1.S[29:, 0, 0], rtol=1e-12)
        self.assertIn("d", r1.estimates)
        r2 = qod.run_monitor(s, Y, window=30, threshold=8.0, localizer=loc)
        self.assertEqual(r1.estimates, r2.estimates)      # reset between records
        self.assertIsNone(r2.x_hat)
        with self.assertWarnsRegex(UserWarning, "longer than the record"):
            qod.run_monitor(s, Y[:10], window=30, threshold=8.0)

    def test_calibrate_threshold(self):
        s = example1(0.02)
        M, steps = 25, 200
        thr, mx = qod.calibrate_threshold(s, window=M, alpha=0.1, runs=200, steps=steps, rng=1,
                                          return_maxima=True)
        self.assertEqual(mx.size, 200)
        self.assertAlmostEqual(np.mean(mx > thr), 0.1, delta=0.011)
        # same records given explicitly reproduce the threshold
        gen = np.random.default_rng(1)
        recs = [qod.simulate(s, steps, gen)[1] for _ in range(200)]
        self.assertEqual(qod.calibrate_threshold(s, window=M, alpha=0.1, records=recs), thr)
        # fresh event-free records: false-alarm rate near alpha
        gen = np.random.default_rng(99)
        fa = [qod.run_monitor(s, qod.simulate(s, steps, gen)[1], window=M,
                              threshold=thr).first_alarm is not None for _ in range(300)]
        self.assertAlmostEqual(np.mean(fa), 0.1, delta=0.06)
        with self.assertRaisesRegex(ValueError, "runs and steps"):
            qod.calibrate_threshold(s, window=M)


if __name__ == "__main__":
    unittest.main()
