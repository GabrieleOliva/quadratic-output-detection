"""Fast structural tests for the shared cable benchmark."""

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataclasses import replace  # noqa: E402

from scipy.linalg import expm  # noqa: E402

from cable_model import (  # noqa: E402
    DEFAULT,
    continuum_static_displacement,
    bonferroni_chi_square_threshold,
    build_model,
    forward_euler_stability_limit,
    output_matrix,
    point_force_to_density,
    spectral_radius,
    steady_filter,
)


class CableModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(DEFAULT)

    def test_dimensions_and_force_density_convention(self):
        n = DEFAULT.nodes
        m = DEFAULT.channels
        self.assertEqual(self.model["Ad"].shape, (2 * n, 2 * n))
        self.assertEqual(self.model["Bd"].shape, (2 * n, n))
        self.assertEqual(self.model["G"].shape, (m, n))
        force = 9_756.09756097561
        density = point_force_to_density(force, self.model["dx"])
        self.assertAlmostEqual(density, 400.0)
        self.assertEqual(self.model["ALPHA"].shape, (m,))
        self.assertTrue(
            np.allclose(
                self.model["ELL"],
                np.diag(self.model["ALPHA"]) @ self.model["G"],
            )
        )
        self.assertLessEqual(
            np.max(np.abs(self.model["ALPHA"])),
            DEFAULT.reference_slope_max,
        )

    def test_repeated_monitoring_threshold_is_more_conservative(self):
        single = bonferroni_chi_square_threshold(10, 1, 0.05)
        repeated = bonferroni_chi_square_threshold(10, 250, 0.05)
        self.assertGreater(repeated, single)

    def test_nominal_plant_is_exact_discretization_of_stiffened_cable(self):
        # nominal: T_eff = T + EA b^2 at the cell midpoints, exact ZOH
        self.assertEqual(DEFAULT.discretization, "zoh")
        self.assertEqual(DEFAULT.axial_stiffness, 1.0e7)
        n, dx, cfg = DEFAULT.nodes, self.model["dx"], DEFAULT
        mid = (np.arange(n + 1) + 0.5) * dx
        t_eff = cfg.tension + cfg.axial_stiffness * (
            cfg.reference_slope_max * (1.0 - 2.0 * mid / cfg.length)) ** 2
        dm = (np.eye(n + 1, n) - np.eye(n + 1, n, -1)) / dx
        stiffness = dm.T @ np.diag(t_eff) @ dm
        self.assertTrue(np.allclose(self.model["K"], stiffness, rtol=1e-13, atol=0.0))
        self.assertTrue(np.allclose(self.model["T_eff"], t_eff))
        self.assertTrue(np.allclose(self.model["Ac"][n:, :n], -stiffness / cfg.mass_density))
        block = np.zeros((3 * n, 3 * n))
        block[:2 * n, :2 * n] = self.model["Ac"]
        block[:2 * n, 2 * n:] = self.model["Bc"]
        exact = expm(block * cfg.time_step)
        self.assertTrue(np.allclose(self.model["Ad"], exact[:2 * n, :2 * n], rtol=0, atol=1e-14))
        self.assertTrue(np.allclose(self.model["Bd"], exact[:2 * n, 2 * n:], rtol=0, atol=1e-16))
        self.assertLess(spectral_radius(self.model["Ad"]), 1.0)
        # Euler stability limit of the nominal continuous model: diagnostic only
        limit = forward_euler_stability_limit(self.model["Ac"])
        self.assertGreater(limit, 0.0)

    def test_constant_tension_euler_reproduces_submitted_model(self):
        cfg = replace(DEFAULT, axial_stiffness=0.0, discretization="euler")
        model = build_model(cfg)
        # the model of the submitted version, formed as it was formed there
        n = cfg.nodes
        dx = cfg.length / (n + 1)
        d2 = (np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1)
              + np.diag(np.ones(n - 1), -1)) / dx**2
        ac = np.block([[np.zeros((n, n)), np.eye(n)],
                       [(cfg.tension / cfg.mass_density) * d2,
                        -(cfg.distributed_damping / cfg.mass_density) * np.eye(n)]])
        bc = np.block([[np.zeros((n, n))], [np.eye(n) / cfg.mass_density]])
        self.assertTrue(np.array_equal(model["D2"], d2))
        self.assertTrue(np.array_equal(model["Ac"], ac))
        self.assertTrue(np.array_equal(model["Ad"], np.eye(2 * n) + cfg.time_step * ac))
        self.assertTrue(np.array_equal(model["Bd"], cfg.time_step * bc))
        self.assertTrue(np.array_equal(model["K"], -cfg.tension * d2))
        # forward-Euler limit of the submitted model (0.186 s)
        limit = forward_euler_stability_limit(model["Ac"])
        self.assertAlmostEqual(limit, 0.18617438558729948)
        self.assertLess(spectral_radius(model["Ad"]), 1.0)

    def test_static_continuum_solution(self):
        # -(T_eff u')' = q, patch of 25 m at 100 N/m centred at 400 m
        left, right, q = 387.5, 412.5, 100.0
        # EA = 0: the piecewise-quadratic constant-tension solution
        flat = continuum_static_displacement(replace(DEFAULT, axial_stiffness=0.0), left, right, q)
        T, L, W = DEFAULT.tension, DEFAULT.length, right - left
        r0 = q * W * (L - 0.5 * (left + right)) / L
        for x in (100.0, 395.0, 700.0):
            ref = (r0 * x - 0.5 * q * min(max(x - left, 0), W) ** 2
                   - q * W * max(x - right, 0)) / T
            self.assertAlmostEqual(flat(x) / ref, 1.0, places=12)
        # nominal EA: against a fine mesh of the stiffened operator
        cfg = replace(DEFAULT, nodes=819)
        model = build_model(cfg)
        x = model["xgrid"]
        cl, cr = np.maximum(0, x - 0.5 * model["dx"]), x + 0.5 * model["dx"]
        dens = q * np.maximum(0, np.minimum(cr, right) - np.maximum(cl, left)) / model["dx"]
        u = np.linalg.solve(model["K"], dens)
        exact = continuum_static_displacement(cfg, left, right, q)
        self.assertLess(np.max(np.abs(u - exact(x))) / np.max(np.abs(u)), 1e-4)
        self.assertAlmostEqual(exact(0.0), 0.0, places=14)
        self.assertAlmostEqual(exact(L), 0.0, places=14)

    def test_dare_solution_and_closed_loop(self):
        output = output_matrix(self.model)
        prediction, gain, innovation = steady_filter(self.model, output)
        self.assertTrue(np.allclose(prediction, prediction.T))
        self.assertGreater(np.min(np.linalg.eigvalsh(prediction)), -1.0e-10)
        self.assertGreater(np.min(np.linalg.eigvalsh(innovation)), 0.0)
        closed_loop = self.model["Ad"] @ (
            np.eye(2 * DEFAULT.nodes) - gain @ output
        )
        self.assertLess(spectral_radius(closed_loop), 1.0)

    def test_precurved_collocation_only_rescales_rows(self):
        n = DEFAULT.nodes
        state = np.zeros(2 * n)
        state[:n] = np.sin(np.pi * (np.arange(n) + 1) / (n + 1))
        rest = output_matrix(self.model)
        loaded = output_matrix(self.model, operating_state=state)
        row_scale = 1.0 + (self.model["G"] @ state[:n]) / self.model["ALPHA"]
        self.assertTrue(np.allclose(loaded, np.diag(row_scale) @ rest))

    def test_same_direction_increment_has_nonnegative_geometric_strain(self):
        reference = self.model["reference_displacement"]
        dynamic = 0.25 * reference
        slopes = self.model["G"] @ dynamic
        incremental_strain = self.model["ELL"] @ dynamic + 0.5 * slopes**2
        self.assertTrue(np.all(incremental_strain >= 0.0))


if __name__ == "__main__":
    unittest.main()
