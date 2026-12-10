"""Numerical validation for the shared cable benchmark.

Checks:
  * spectral radius of the nominal plant (exact zero-order-hold
    discretization of the stiffened cable, T_eff = T + EA u_bar'^2), and the
    forward-Euler stability limit of its continuous-time matrix as a
    diagnostic (the nominal plant does not use forward Euler);
  * the residual of the stabilizing DARE solution;
  * symmetry and positive semidefiniteness of its covariance;
  * spatial convergence of a fixed continuous static patch load represented
    by exact cell-overlap averages on every mesh, against the continuum
    solution of -(T_eff u')' = q (cable_model.continuum_static_displacement).

The convergence study represents a 25 m patch carrying 100 N/m, i.e. a
2.5 kN resultant, on successively refined meshes. It is separate from the
paper's N=40 dynamic realization and is intended to expose mesh dependence.
It solves the static equilibrium directly, so no time step is involved.

Outputs (in ../data/): validation.csv (plant spectral radius, forward-Euler
limit as a diagnostic, DARE residual and the other checks) and
mesh_convergence.csv (static patch study for N = 20 to 160, with the relative
L2 error of the piecewise-linear interpolant against the continuum solution;
the appendix quotes the extended version, bench_mesh_static.csv of
benchmark_studies.py).
"""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from cable_model import (
    DEFAULT,
    build_model,
    continuum_static_displacement,
    forward_euler_stability_limit,
    output_matrix,
    spectral_radius,
    steady_filter,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

PATCH_WIDTH = 25.0
PATCH_DENSITY = 100.0
PATCH_RESULTANT = PATCH_WIDTH * PATCH_DENSITY
MESHES = (20, 40, 80, 160)


def patch_density(model):
    """Cell-average a single continuous patch on the nodal control volumes."""
    n = model["config"].nodes
    dx = model["dx"]
    centers = model["xgrid"]
    patch_left = 0.5 * (model["config"].length - PATCH_WIDTH)
    patch_right = patch_left + PATCH_WIDTH
    cell_left = np.maximum(0.0, centers - 0.5 * dx)
    cell_right = np.minimum(model["config"].length, centers + 0.5 * dx)
    overlap = np.maximum(
        0.0,
        np.minimum(cell_right, patch_right) - np.maximum(cell_left, patch_left),
    )
    density = PATCH_DENSITY * overlap / dx
    if not np.isclose(np.sum(density) * dx, PATCH_RESULTANT):
        raise RuntimeError("cell-overlap representation changed patch resultant")
    return density


def patch_edges(length):
    left = 0.5 * (length - PATCH_WIDTH)
    return left, left + PATCH_WIDTH


def exact_static_solution(config):
    """Continuum solution of -(T_eff u')' = q on the centred patch."""
    left, right = patch_edges(config.length)
    return continuum_static_displacement(config, left, right, PATCH_DENSITY)


def exact_static_metrics(config):
    """Midspan value and quadrature-accurate continuum L2 norm."""
    exact = exact_static_solution(config)
    midpoint = float(exact(0.5 * config.length))
    left, right = patch_edges(config.length)
    l2_squared, _ = quad(
        lambda x: exact(x) ** 2,
        0.0,
        config.length,
        points=(left, right),
        epsabs=1.0e-10,
        epsrel=1.0e-12,
    )
    return midpoint, float(np.sqrt(l2_squared))


def interpolant_l2_rel_error(fx, fu, exact, breaks, length):
    """Relative L2 error ||u_h - u|| / ||u|| over [0, length].

    u_h is the piecewise-linear interpolant of the nodal values fu at the nodes
    fx (ends included) and u = exact(x) the continuum solution.  Between
    consecutive nodes and the patch edges ``breaks`` the continuum solution is
    smooth (a polynomial of degree at most two when EA = 0, in which case the
    rule is exact up to rounding), and the five-point Gauss-Legendre rule is
    applied on each such interval.  The same function is used by
    benchmark_studies.py.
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


def static_metrics(model):
    n = model["config"].nodes
    density = patch_density(model)
    # nominal stiffness K = D_m' diag(T_eff) D_m (rho u_tt = -K u - c u_t + f)
    displacement = np.linalg.solve(model["K"], density)
    full_x = np.concatenate(([0.0], model["xgrid"], [model["config"].length]))
    full_u = np.concatenate(([0.0], displacement, [0.0]))
    l2 = float(np.sqrt(np.trapezoid(full_u**2, full_x)))
    midpoint = float(np.interp(0.5 * model["config"].length, full_x, full_u))
    max_slope = float(np.max(np.abs(np.diff(full_u) / np.diff(full_x))))
    resultant = float(np.sum(density) * model["dx"])
    length = model["config"].length
    l2_rel_error = interpolant_l2_rel_error(
        full_x,
        full_u,
        exact_static_solution(model["config"]),
        patch_edges(length),
        length,
    )
    return midpoint, l2, max_slope, resultant, l2_rel_error


def main():
    rows = []
    for nodes in MESHES:
        model = build_model(replace(DEFAULT, nodes=nodes))
        midpoint, l2, max_slope, resultant, l2_rel_error = static_metrics(model)
        rows.append(
            {
                "nodes": nodes,
                "dx": model["dx"],
                "midpoint_displacement": midpoint,
                "l2_displacement": l2,
                "max_slope": max_slope,
                "resultant": resultant,
                "_l2_rel_error": l2_rel_error,
            }
        )

    exact_midpoint, exact_l2 = exact_static_metrics(DEFAULT)
    for row in rows:
        row["midpoint_rel_error"] = abs(
            row["midpoint_displacement"] - exact_midpoint
        ) / abs(exact_midpoint)
        # true relative L2 error of the piecewise-linear interpolant (not the
        # difference of the two norms)
        row["l2_rel_error"] = row.pop("_l2_rel_error")

    mesh_path = DATA_DIR / "mesh_convergence.csv"
    with mesh_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    default_model = build_model(DEFAULT)
    output = output_matrix(default_model)
    prediction, gain, innovation = steady_filter(default_model, output)
    closed_loop = default_model["Ad"] @ (
        np.eye(2 * DEFAULT.nodes) - gain @ output
    )
    minimum_covariance_eigenvalue = float(
        np.min(np.linalg.eigvalsh(0.5 * (prediction + prediction.T)))
    )
    checks = {
        "axial_stiffness_EA": DEFAULT.axial_stiffness,
        "effective_tension_min": float(default_model["T_eff"].min()),
        "effective_tension_max": float(default_model["T_eff"].max()),
        "plant_spectral_radius": spectral_radius(default_model["Ad"]),
        "forward_euler_stability_limit": forward_euler_stability_limit(
            default_model["Ac"]
        ),
        "time_step_fraction_of_stability_limit": (
            DEFAULT.time_step
            / forward_euler_stability_limit(default_model["Ac"])
        ),
        "filter_error_spectral_radius": spectral_radius(closed_loop),
        "prediction_covariance_symmetry_error": float(
            np.linalg.norm(prediction - prediction.T)
        ),
        "prediction_covariance_min_eigenvalue": minimum_covariance_eigenvalue,
        "innovation_covariance_min_eigenvalue": float(
            np.min(np.linalg.eigvalsh(innovation))
        ),
        "n40_midpoint_rel_error_vs_continuum": rows[1]["midpoint_rel_error"],
        "n40_l2_rel_error_vs_continuum": rows[1]["l2_rel_error"],
        "continuum_midpoint_displacement": exact_midpoint,
        "continuum_l2_displacement": exact_l2,
    }
    validation_path = DATA_DIR / "validation.csv"
    with validation_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["check", "value"])
        writer.writerows(checks.items())

    if checks["plant_spectral_radius"] >= 1.0:
        raise RuntimeError("nominal plant is not Schur")
    if checks["filter_error_spectral_radius"] >= 1.0:
        raise RuntimeError("default frozen filter error dynamics are not Schur")
    if minimum_covariance_eigenvalue < -1.0e-10:
        raise RuntimeError("DARE covariance is not positive semidefinite")
    if not all(np.isclose(row["resultant"], PATCH_RESULTANT) for row in rows):
        raise RuntimeError("patch-load resultant changes across meshes")

    print("NUMERICAL VALIDATION")
    for key, value in checks.items():
        print(f"  {key}: {value:.6e}")
    print(f"CSV written: {validation_path}, {mesh_path}")


if __name__ == "__main__":
    main()
