"""A sustained interaction, and how the detection geometry changes with horizon.

The main study exercises the detector on a five-second event.  At the
benchmark noise level the closed-loop time constant is about 5.8 s, so the
five-second transient is only partly developed.  A real anchor drag keeps the
cable loaded for minutes.
This study adds that regime without disturbing the main benchmark.  It does
three things:

  1. sweeps the observation horizon and reports how the finite-horizon
     detectability map, and the placement ordering it induces, converge to their
     asymptotic counterparts.  This locates the horizon at which the
     steady-state geometry of the attacker and placement section becomes the
     operative one;

  2. runs the full nonlinear EKF on a sustained, weak event -- a load more than
     an order of magnitude below the five-second benchmark, applied for several
     minutes -- and reports detection together with the peak displacement,
     showing that the long-duration regime is reached at a *smaller*
     deflection than the short benchmark requires;

  3. complements the single realization of item 2 with a
     Monte Carlo of the full running filter, ``long_event_mc.py``: 1000 event
     runs and 1000 event-free runs, detection probability and delays within the
     300-s event, distribution of the pre-event maximum, and false-alarm
     probabilities over 60 s and 300 s, for M = 50 and M = 750, at the
     Bonferroni threshold and at the exact thresholds for white innovations.

Outputs ../data/horizon_sweep.csv, ../data/long_event.csv,
../data/long_event_trace.csv (trace of the single realization, not quoted) and,
from the Monte Carlo, ../data/long_event_mc.csv (archive
../data/mc/long_event_mc.npz, reused if present).  Runtime about 8 minutes on
13 cores (MC_WORKERS), almost all of it in the Monte Carlo.
"""
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")          # one BLAS thread per process


import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from cable_model import (
    DEFAULT,
    bonferroni_chi_square_threshold,
    build_model,
    make_gauge,
    output_matrix,
    steady_filter,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

WINDOW = 50                # the window of the five-second benchmark (1 s)
MATCHED_WINDOW = 750       # 15 s, matched to the sustained regime
HORIZONS_S = (1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 150.0, 180.0,
              240.0)
BLIND = 1.0e-3

LONG_DENSITY = 3.0         # N/m, near the detection limit of the one-second window
LONG_ONSET_S = 60.0
LONG_DURATION_S = 300.0    # about 50 closed-loop time constants (5.8 s)
LONG_TAIL_S = 60.0
LONG_NODE = 13             # node index of the main study (node 14 of the paper, 341 m)
SEED = 7


def geometry(model, identity, channel_indices=None):
    """Closed-loop maps for one placement."""
    nodes = DEFAULT.nodes
    if channel_indices is None:
        output = output_matrix(model)
    else:
        gauge = make_gauge(
            np.asarray(channel_indices), nodes=nodes, length=DEFAULT.length
        )
        slopes = gauge @ model["reference_displacement"]
        if np.any(np.isclose(slopes, 0.0, atol=1.0e-12)):
            raise RuntimeError("candidate placement has a zero-slope gauge")
        output = np.hstack(
            [
                DEFAULT.transduction * (np.diag(slopes) @ gauge),
                np.zeros((gauge.shape[0], nodes)),
            ]
        )
    _, gain, innovation = steady_filter(model, output)
    closed_loop = model["Ad"] @ (identity - gain @ output)
    resolvent = np.linalg.solve(identity - closed_loop, identity)
    return output, closed_loop, resolvent, np.linalg.inv(innovation)


def detectability(output, closed_loop, resolvent, innovation_inverse,
                  input_matrix, identity, seconds):
    """Per-ray detectability over the window closing at ``seconds``."""
    steps = int(round(seconds / DEFAULT.time_step))
    signature = np.zeros((output.shape[0], DEFAULT.nodes))
    for step in range(max(1, steps - WINDOW + 1), steps + 1):
        signature += (
            output
            @ (identity - np.linalg.matrix_power(closed_loop, step))
            @ resolvent
            @ input_matrix
        )
    signature /= min(WINDOW, steps)
    return np.einsum("jp,jk,kp->p", signature, innovation_inverse, signature)


def phi_certificate(detect, damage):
    relative = detect / detect.max()
    ratio = damage / np.maximum(detect, 1.0e-300)
    mask = relative > BLIND
    return ratio[mask].max() if mask.any() else np.inf


def damage_at(model, identity, seconds=None):
    """Squared nodal displacement under a unit constant load on each node:
    after ``seconds`` (the finite-horizon damage V_k), or at steady state."""
    nodes = DEFAULT.nodes
    reach = np.linalg.solve(identity - model["Ad"], model["Bd"])
    if seconds is not None:
        steps = int(round(seconds / DEFAULT.time_step))
        reach = (identity - np.linalg.matrix_power(model["Ad"], steps)) @ reach
    return np.sum(reach[:nodes, :] ** 2, axis=0)


def horizon_sweep(model, identity):
    nodes = DEFAULT.nodes
    input_matrix = model["Bd"]
    damage = damage_at(model, identity)

    spacing = nodes // DEFAULT.channels
    placements = [
        np.array([j * spacing for j in range(DEFAULT.channels)]),
        np.rint(np.linspace(0, nodes - 2, DEFAULT.channels)).astype(int),
        np.array([0, 6, 12, 15, 18, 20, 22, 25, 30, 36]),
        np.arange(0, DEFAULT.channels),
    ]
    geoms = [geometry(model, identity, idx) for idx in placements]

    asymptotic = []
    for output, closed_loop, resolvent, innovation_inverse in geoms:
        signature = output @ resolvent @ input_matrix
        asymptotic.append(
            np.einsum("jp,jk,kp->p", signature, innovation_inverse, signature)
        )
    phi_asymptotic = [phi_certificate(d, damage) for d in asymptotic]

    rows = []
    for seconds in HORIZONS_S:
        finite = [
            detectability(*g, input_matrix, identity, seconds) for g in geoms
        ]
        ray_rho = float(spearmanr(finite[0], asymptotic[0]).statistic)
        # finite-horizon certificate: detectability W_k AND damage V_k at the
        # same step, as in the finite-horizon attacker and in D8
        damage_k = damage_at(model, identity, seconds)
        phi_finite = [phi_certificate(d, damage_k) for d in finite]
        layout_rho = float(spearmanr(phi_finite, phi_asymptotic).statistic)
        fraction = float(
            np.linalg.norm(finite[0]) / np.linalg.norm(asymptotic[0])
        )
        rows.append(
            {
                "horizon_s": seconds,
                "ray_rank_corr_vs_asymptotic": ray_rho,
                "layout_rank_corr_vs_asymptotic": layout_rho,
                "detectability_fraction": fraction,
            }
        )
    return rows


def long_event(model, identity, window):
    """Full nonlinear EKF on a sustained, weak interaction.

    ``window`` is the detector window M.  The windowed noncentrality grows
    linearly in M, so a window chosen for a five-second event is far too short
    for an interaction lasting minutes: the comparison between the two is what
    the manuscript reports.
    """
    nodes, channels = DEFAULT.nodes, DEFAULT.channels
    step = DEFAULT.time_step
    gauge, ell = model["G"], model["ELL"]
    discrete, input_matrix = model["Ad"], model["Bd"]
    process, noise = model["Sigma_w"], model["R"]
    scale = DEFAULT.transduction

    output, _, _, _ = geometry(model, identity)
    prediction, _, _ = steady_filter(model, output)

    def reading(state):
        slope = gauge @ state[:nodes]
        return scale * (ell @ state[:nodes] + 0.5 * slope ** 2)

    def jacobian(state):
        slope = gauge @ state[:nodes]
        return np.hstack(
            [scale * (ell + np.diag(slope) @ gauge), np.zeros((channels, nodes))]
        )

    total_s = LONG_ONSET_S + LONG_DURATION_S + LONG_TAIL_S
    steps = int(round(total_s / step))
    looks = int(round(LONG_DURATION_S / step))
    threshold = bonferroni_chi_square_threshold(channels, looks, 0.05)

    rng = np.random.default_rng(SEED)
    truth = np.zeros(2 * nodes)
    estimate = np.zeros(2 * nodes)
    covariance = prediction.copy()
    buffer = np.zeros((channels, window))

    statistic = np.zeros(steps)
    peak_displacement = 0.0
    peak_slope = 0.0
    alarm_step = -1
    for k in range(steps):
        now = k * step
        force = rng.multivariate_normal(np.zeros(nodes), process)
        if LONG_ONSET_S <= now < LONG_ONSET_S + LONG_DURATION_S:
            force[LONG_NODE] += LONG_DENSITY
        truth = discrete @ truth + input_matrix @ force
        measurement = reading(truth) + rng.multivariate_normal(
            np.zeros(channels), noise
        )
        peak_displacement = max(peak_displacement, np.abs(truth[:nodes]).max())
        peak_slope = max(peak_slope, np.abs(gauge @ truth[:nodes]).max())

        predicted = discrete @ estimate
        predicted_cov = (
            discrete @ covariance @ discrete.T
            + input_matrix @ process @ input_matrix.T
        )
        jac = jacobian(predicted)
        bias = 0.5 * scale * np.sum(
            (gauge @ predicted_cov[:nodes, :nodes]) * gauge, axis=1
        )
        innovation = measurement - reading(predicted)
        innovation_cov = jac @ predicted_cov @ jac.T + noise
        gain = np.linalg.solve(innovation_cov, jac @ predicted_cov).T
        estimate = predicted + gain @ (innovation - bias)   # second-order prediction
        gap = np.eye(2 * nodes) - gain @ jac
        covariance = gap @ predicted_cov @ gap.T + gain @ noise @ gain.T
        covariance = 0.5 * (covariance + covariance.T)

        buffer[:, k % window] = innovation - bias
        mean = buffer.mean(axis=1)
        statistic[k] = window * mean @ np.linalg.solve(innovation_cov, mean)
        if (
            alarm_step < 0
            and now >= LONG_ONSET_S
            and statistic[k] > threshold
        ):
            alarm_step = k

    onset = int(round(LONG_ONSET_S / step))
    end = int(round((LONG_ONSET_S + LONG_DURATION_S) / step))

    # Trace of the realization (long_event_trace.csv), one point per 0.5 s.
    # Each point is the *maximum* over its bin, not a decimated sample: plain
    # decimation drops the peaks that trigger the alarm and would place the
    # first threshold crossing later than the detector actually reports it.
    stride = int(round(0.5 / step))
    trace = [
        (k * step, float(statistic[k:k + stride].max()))
        for k in range(0, steps, stride)
    ]

    return trace, {
        "density_N_per_m": LONG_DENSITY,
        "duration_s": LONG_DURATION_S,
        "threshold": threshold,
        "max_statistic_during_event": float(statistic[onset:end].max()),
        "median_statistic_during_event": float(
            np.median(statistic[onset:end])
        ),
        "detection_delay_s": (alarm_step - onset) * step if alarm_step >= 0
        else float("nan"),
        "peak_displacement_m": peak_displacement,
        "peak_gauge_slope": peak_slope,
        "max_statistic_before_event": float(statistic[window:onset].max()),
    }


def main():
    model = build_model(DEFAULT)
    identity = np.eye(2 * DEFAULT.nodes)

    rows = horizon_sweep(model, identity)
    path = DATA_DIR / "horizon_sweep.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("%.4g" % v) for k, v in row.items()})

    print("HORIZON SWEEP (rank correlation against the asymptotic geometry)")
    print("   %8s %14s %16s %12s"
          % ("horizon", "rays", "layouts", "|D|/|D_ss|"))
    for row in rows:
        print("   %6.0f s %14.3f %16.3f %12.3f"
              % (row["horizon_s"], row["ray_rank_corr_vs_asymptotic"],
                 row["layout_rank_corr_vs_asymptotic"],
                 row["detectability_fraction"]))

    traces, summaries = {}, {}
    for tag, window in (("short", WINDOW), ("matched", MATCHED_WINDOW)):
        traces[tag], summaries[tag] = long_event(model, identity, window)

    path2 = DATA_DIR / "long_event.csv"
    with path2.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["quantity", "window_short", "window_matched"])
        for key in summaries["short"]:
            writer.writerow([key, "%.6g" % summaries["short"][key],
                             "%.6g" % summaries["matched"][key]])
        writer.writerow(["window_samples", WINDOW, MATCHED_WINDOW])
        writer.writerow(["window_seconds", "%.2f" % (WINDOW * DEFAULT.time_step),
                         "%.2f" % (MATCHED_WINDOW * DEFAULT.time_step)])

    path3 = DATA_DIR / "long_event_trace.csv"
    with path3.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t", "T_short", "T_matched"])
        for (when, short), (_, matched) in zip(traces["short"], traces["matched"]):
            writer.writerow(["%.2f" % when, "%.4f" % short, "%.4f" % matched])

    print("\nSUSTAINED EVENT: %.0f N/m for %.0f s at node %d"
          % (LONG_DENSITY, LONG_DURATION_S, LONG_NODE))
    print("   %-34s %14s %14s" % ("", "M=%d (%.1f s)" % (WINDOW, WINDOW * DEFAULT.time_step),
                                  "M=%d (%.0f s)" % (MATCHED_WINDOW, MATCHED_WINDOW * DEFAULT.time_step)))
    for key, fmt in (("threshold", "%14.2f"),
                     ("max_statistic_before_event", "%14.2f"),
                     ("median_statistic_during_event", "%14.2f"),
                     ("max_statistic_during_event", "%14.1f"),
                     ("detection_delay_s", "%14.2f"),
                     ("peak_displacement_m", "%14.2f"),
                     ("peak_gauge_slope", "%14.4f")):
        print(("   %-34s " + fmt + fmt)
              % (key, summaries["short"][key], summaries["matched"][key]))
    print("CSV written: %s, %s, %s" % (path, path2, path3))

    import long_event_mc
    long_event_mc.main()


if __name__ == "__main__":
    main()
