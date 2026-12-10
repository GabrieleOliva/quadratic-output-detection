"""Model variants for the mismatch and tangential-closure Monte Carlo scenarios
(shared module, used by mc_campaign.py; writes no files).

These helpers build plants and output maps that differ from the nominal
benchmark of ``cable_model.py`` without modifying it:

* ``tangential_ell``: the linear output row of the tangential closure,
  ell_j^tan = (2 alpha_max / L) (e_i + e_{i+1}) / 2, replacing alpha_j g_j
  (the quadratic part 0.5 (g_j u)^2 and the factor kappa are unchanged);
* ``mismatch_truth``: the truth Bench of scenario I (plant different from the
  monitor's nominal model).  Every truth plant is built by cable_model with
  the nominal structure (T_eff = T + EA ubar'^2 at the cell midpoints, exact
  zero-order-hold discretization) and one parameter changed.
"""
import numpy as np

import cable_model as cm
import engine as eg


def tangential_ell(bench):
    """Linear output rows of the tangential closure, shape (m, N)."""
    cfg = bench.cfg
    ell = np.zeros((bench.m, bench.N))
    coef = 2.0 * cfg.reference_slope_max / cfg.length
    for j, i in enumerate(bench.model["channel_indices"]):
        ell[j, i] = 0.5 * coef
        ell[j, i + 1] = 0.5 * coef
    return ell


def mismatch_truth(kind, factor):
    """Truth Bench of the plant-mismatch scenario I.

    kind: "Sw" (process-noise covariance scaled), "cd" (damping scaled),
    or "T" (pretension scaled; T_eff = factor T + EA ubar'^2).
    """
    d = cm.DEFAULT
    if kind == "Sw":
        return eg.Bench(process_density_variance=d.process_density_variance * factor)
    if kind == "cd":
        return eg.Bench(distributed_damping=d.distributed_damping * factor)
    if kind == "T":
        return eg.Bench(tension=d.tension * factor)
    raise ValueError(kind)
