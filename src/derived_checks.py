"""Numbers quoted in the text and in the response letter that no other script
writes to a data file.  Every value is computed here from the model code of
this folder (cable_model, engine, benchmark_studies, deterministic_studies)
and from the Monte Carlo archives of mc_campaign.py.

  C1  tangential closure (detection-geometry section, paragraph on the
      tangential closure): axial restraint that the closure requires along
      the deterministic 100 N/m five-second event at node 14, for EA = 1e7 N.
      The measure is the one used for the local closure in
      deterministic_studies.d5 and benchmark_studies.d10: EA times the largest
      difference of the incremental strain between adjacent cells, divided by
      the cell width.  Maximum over the event, time of the maximum, value at
      the end of the event, and their ratios to the axial friction
      mu_ax * w_s, mu_ax = 0.4 and 0.6 (physical-consistency section).
  C2  window sweep at 5 N/m (detection section): detection probability and
      median delay, missed events counted as later than five seconds, when
      every window is given the threshold that its own event-free runs cross
      in 5% of the intervals.  The 600 event runs of the Monte Carlo case
      A_ekf2_5 are simulated again with the same seed, recording the first
      crossings of these thresholds; the replica is compared with the archive.
  C3  bias projection (model-mismatch section): fraction of the five-second
      detectability removed by the projection that rejects the common-mode
      bias direction L_b 1_m, for a point load at each of the 40 nodes
      (frozen gain at rest, window of 50 samples closing at 5 s).
  C4  plant-parameter mismatch (model-mismatch section): event-free mean of
      the windowed statistic T_k (M = 50) over the monitored five seconds, for
      the nominal plant and the eight mismatched plants of scenario I, from the
      event-free archives written by mc_campaign.py (1000 runs each).
  C5  axial stiffness (appendix on the benchmark): Spearman correlation
      between the five-second detectability map of the plant with
      T_eff = T + EA u_bar'^2 and that of the nominal plant (EA = 1e7 N),
      exact discretization, EA in {0, 3e7, 1e8, 2.7e8} N.
  C6  non-collocated layout of the submitted version (response letter): the
      linear part of every channel read two nodes away from its gauge,
      ell_j = alpha_j g_{j+2}.  Non-collocation parameter eps' of the
      near-collocation bound and largest principal angle between the stealthy
      subspaces at rest and under the sinusoidal preload of gauge slope 0.10.

NODE = 13 is the 0-based index of node 14 of the paper (341 m).

Usage:  python src/derived_checks.py
Output (in ../data/): derived_checks.csv, columns quantity, value, unit,
description.  Only C2 simulates (600 runs, with the seed of its Monte Carlo case); C4
reads the Monte Carlo archives; the rest is deterministic.  Runtime about half a
minute.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"

import cable_model as cm              # noqa: E402
import engine as eg                   # noqa: E402
import benchmark_studies as bs        # noqa: E402
import deterministic_studies as ds    # noqa: E402
import mc_campaign as mc              # noqa: E402
import mc_summary as ms               # noqa: E402

NODE = bs.NODE
EVENT_AMP = 100.0                     # N/m, reference event
EA_CLOSURE = 1.0e7                    # N
MU_AXIAL = (0.4, 0.6)                 # axial friction coefficients, as deterministic_studies.d5
STIFFENING_EA = tuple(ea for ea in bs.STIFFENING_EA if ea != cm.DEFAULT.axial_stiffness)
MATCHED_RATE = 0.05                   # event-free crossing rate of the matched thresholds
SWEEP_CASE = "A_ekf2_5"               # Monte Carlo case of the window sweep
LONG_T_ON, LONG_T_OFF = 63.0, 68.0    # monitored interval of scenarios H and I (mc_campaign.run_task)
PRELOAD_SLOPE = 0.10                  # preload of the submitted operating-point figure

ROWS = []


def add(quantity, value, unit, description):
    ROWS.append(dict(quantity=quantity, value=value, unit=unit, description=description))


def write(name):
    with open(DATA / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "value", "unit", "description"])
        w.writeheader()
        w.writerows(ROWS)


# ---------------------------------------------------------------------- C1
def tangential_cell_strain(p, u):
    """Incremental strain of the tangential closure on all N+1 cells:
    (2 alpha_max / L) times the cell-mean displacement, plus s^2/2
    (the counterpart of Plant.cell_strain for the span-axis closure)."""
    s = p.Dm @ u
    cell_mean = 0.5 * p.dx * np.abs(p.Dm)
    return (2.0 * p.alpha_max / p.L) * (cell_mean @ u) + 0.5 * s**2, cell_mean


def restraint_history(p, strain_of, amp=EVENT_AMP, node=NODE, steps=bs.K5):
    """Largest strain difference between adjacent cells divided by the cell
    width [1/m], step by step along the deterministic event (as
    deterministic_studies.d5)."""
    f = amp * bs.unit(p.N, node)
    x = np.zeros(p.n)
    grad = np.zeros(steps)
    for k in range(steps):
        x = p.A @ x + p.Bd @ f
        grad[k] = np.abs(np.diff(strain_of(x[:p.N]))).max() / p.dx
    return grad


def tangential_restraint():
    p = bs.Plant()
    # the cell rows coincide with the linear rows of the tangential closure
    # on the gauge cells
    _, cell_mean = tangential_cell_strain(p, np.zeros(p.N))
    rows_tan = (2.0 * p.alpha_max / p.L) * cell_mean[bs.CH_IDX + 1]
    assert np.allclose(rows_tan, bs.Plant(closure="tan").ELL)
    g_tan = restraint_history(p, lambda u: tangential_cell_strain(p, u)[0])
    g_loc = restraint_history(p, lambda u: p.cell_strain(u)[0])
    k_max = int(np.argmax(g_tan))
    need_max, need_end = EA_CLOSURE * g_tan[k_max], EA_CLOSURE * g_tan[-1]
    w = cm.submerged_weight()
    event = "deterministic %g N/m event of %g s at node %d, EA = %g N" % (
        EVENT_AMP, bs.K5 * p.dt, NODE + 1, EA_CLOSURE)
    add("tangential_restraint_max", need_max, "N/m",
        "tangential closure: largest required axial restraint over the event (EA x largest "
        "adjacent-cell strain difference / cell width); " + event)
    add("tangential_restraint_time_of_max", (k_max + 1) * p.dt, "s",
        "time after the onset at which the required restraint is largest")
    add("tangential_restraint_end_of_event", need_end, "N/m",
        "tangential closure: required axial restraint at the end of the event (5 s)")
    for mu in MU_AXIAL:
        add("axial_friction_mu%g" % mu, mu * w, "N/m",
            "axial friction mu_ax x submerged weight %.2f N/m, mu_ax = %g" % (w, mu))
    for mu in MU_AXIAL[::-1]:
        add("tangential_restraint_max_over_friction_mu%g" % mu, need_max / (mu * w), "-",
            "largest required restraint over the axial friction, mu_ax = %g" % mu)
    for mu in MU_AXIAL[::-1]:
        add("tangential_restraint_end_over_friction_mu%g" % mu, need_end / (mu * w), "-",
            "required restraint at the end of the event over the axial friction, mu_ax = %g" % mu)
    add("local_restraint_max", EA_CLOSURE * g_loc.max(), "N/m",
        "same measure under the local (span-axis) closure, largest over the event (at %.2f s); "
        "det_friction.csv gives the same strain gradient" % ((np.argmax(g_loc) + 1) * p.dt))
    print("C1 tangential closure, %s: required restraint max %.1f N/m at %.2f s, end of event %.1f N/m; "
          "axial friction %.1f-%.1f N/m, ratio %.2f-%.2f (max), %.2f-%.2f (end); local closure %.0f N/m"
          % (event, need_max, (k_max + 1) * p.dt, need_end, MU_AXIAL[0] * w, MU_AXIAL[1] * w,
             need_max / (MU_AXIAL[1] * w), need_max / (MU_AXIAL[0] * w),
             need_end / (MU_AXIAL[1] * w), need_end / (MU_AXIAL[0] * w), EA_CLOSURE * g_loc.max()))


# ---------------------------------------------------------------------- C2
def same(a, b):
    return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))


def window_sweep_matched():
    task = next(t for t in mc.tasks() if t["tag"] == SWEEP_CASE)
    null_tag = ms.null_tag_for(SWEEP_CASE)
    de, dn = ms.load(SWEEP_CASE), ms.load(null_tag)
    windows = mc.WINDOWS
    # threshold crossed by a fraction MATCHED_RATE of the event-free interval
    # maxima of each window (as matched_threshold in mc_summary.null_summary)
    thr = {M: float(np.quantile(dn[f"maxev_{M}"], 1.0 - MATCHED_RATE)) for M in windows}
    levels = tuple(sorted(thr.values()))
    # replica of this case (mc_campaign.run_task, scenario A) with
    # first crossings at the matched thresholds; the localization is switched
    # off, which changes neither the random draws nor the statistic
    bench = eg.Bench()
    x13 = bench.xgrid[mc.NODE]
    scen = eg.Scenario(steps=mc.STEPS, t_on=3.0, t_off=8.0, pattern=eg.point_pattern(bench, x13),
                       amp=task["amp"], position=x13)
    mon = eg.Monitor(task["method"], windows=windows, primary=mc.PRIMARY,
                     gamma_alarm=mc.GAMMA_I, gamma_pre=mc.GAMMA_PRE, thresholds=levels)
    seed0 = mc.seed_of(task)
    parts = [eg.simulate(bench, scen, mon, min(mc.CHUNK, task["runs"] - c), seed=[seed0, c])
             for c in range(0, task["runs"], mc.CHUNK)]

    def cat(get):
        return np.concatenate([get(p) for p in parts])

    replica = (seed0 == int(de["seed"])
               and same(cat(lambda p: p["fp_x"]), de["fp_x"])
               and same(cat(lambda p: p["fp_v"]), de["fp_v"])
               and all(same(cat(lambda p: p["first"][M]), de[f"first_{M}"]) for M in windows)
               and all(same(cat(lambda p: p["max_ev"][M]), de[f"maxev_{M}"]) for M in windows))
    runs = task["runs"]
    src = ("%d runs of %s simulated again with its seed %d (chunks of %d, stream [seed, first run]); "
           "threshold from the %d event-free runs of %s (seed %d)"
           % (runs, SWEEP_CASE, seed0, mc.CHUNK, dn[f"maxev_{mc.PRIMARY}"].size, null_tag,
              int(dn["seed"])))
    add("window_sweep_replica_equals_archive", int(replica), "boolean",
        "1 if the replica reproduces the archive of %s exactly (seed, noise fingerprints, first "
        "crossings of gamma_I and interval maxima of every window)" % SWEEP_CASE)
    pd, delay = {}, {}
    for M in windows:
        first = cat(lambda p: p["first_thr"][M])[:, levels.index(thr[M])]
        # the first crossing of the matched threshold is consistent with the archived maximum
        assert same(~np.isnan(first), de[f"maxev_{M}"] > thr[M])
        pd[M] = float(np.mean(~np.isnan(first)))
        q50 = np.quantile(np.where(np.isnan(first), np.inf, first), 0.5, method="inverted_cdf")
        delay[M] = float(q50)
        add("window_sweep_matched_threshold_M%d" % M, thr[M], "-",
            "threshold crossed in %g%% of the event-free intervals, window M = %d" % (
                100 * MATCHED_RATE, M))
        add("window_sweep_pd_matched_M%d" % M, pd[M], "-",
            "detection probability at %g N/m at the matched threshold, window M = %d; %s" % (
                task["amp"], M, src))
        add("window_sweep_delay_median_matched_M%d" % M, delay[M] if np.isfinite(q50) else np.nan, "s",
            "median delay at the matched threshold with missed events counted as later than five "
            "seconds, window M = %d (nan: later than five seconds); %s" % (M, src))
    above = [M for M in windows if pd[M] > 0.95]
    fastest = min(windows, key=lambda M: delay[M])
    unique = sum(delay[M] == delay[fastest] for M in windows) == 1
    add("window_sweep_matched_shortest_window_pd_above_0.95", min(above) if above else np.nan, "samples",
        "shortest window with detection probability above 0.95 at the matched thresholds")
    add("window_sweep_matched_window_shortest_median_delay", fastest, "samples",
        "window with the shortest median delay at the matched thresholds, missed events counted "
        "as later than five seconds")
    add("window_sweep_matched_M%d_shortest_with_pd_above_0.95" % mc.PRIMARY,
        int(bool(above) and min(above) == mc.PRIMARY), "boolean",
        "1 if M = %d is the shortest window with detection probability above 0.95 at the "
        "matched thresholds" % mc.PRIMARY)
    add("window_sweep_matched_M%d_shortest_median_delay" % mc.PRIMARY,
        int(fastest == mc.PRIMARY and unique), "boolean",
        "1 if M = %d alone has the shortest median delay at the matched thresholds, missed events "
        "counted as later than five seconds" % mc.PRIMARY)
    print("C2 window sweep at %g N/m, thresholds matched to a %g%% event-free rate (%s); "
          "replica equals archive: %s" % (task["amp"], 100 * MATCHED_RATE, src, replica))
    for M in windows:
        print("   M %3d threshold %.2f  P_D %.3f  median delay %s s"
              % (M, thr[M], pd[M], "%.2f" % delay[M] if np.isfinite(delay[M]) else ">5"))
    print("   shortest window with P_D > 0.95: M = %s; shortest median delay: M = %d"
          % (min(above) if above else "none", fastest))


# ---------------------------------------------------------------------- C3
def bias_projection_cost():
    p = bs.Plant()
    C, P, S, K, F = p.frozen()
    M = bs.M_WIN
    # direction removed by the projected statistic and its whitening, as in
    # mc_campaign.run_task (scenario H) and engine.simulate
    L_b = np.eye(p.m) - C @ np.linalg.solve(np.eye(p.n) - F, p.A @ K)
    b_dir = L_b @ np.ones(p.m)
    Wh = np.linalg.cholesky(np.linalg.inv(S)).T
    bt = (Wh @ b_dir)[:, None]
    Pi = np.eye(p.m) - bt @ np.linalg.pinv(bt)
    z = Wh @ p.window_sig(C, F, bs.K5, M)                # whitened window-mean signatures
    D = M * np.sum(z**2, axis=0)
    Dp = M * np.sum((Pi @ z)**2, axis=0)
    assert np.allclose(D, p.D5_map())
    loss = 1.0 - Dp / D
    worst = int(np.argmax(loss))
    what = ("fraction of the five-second detectability removed by the projection that rejects "
            "L_b 1_m (frozen gain at rest, M = %d, window closing at %g s)" % (M, bs.K5 * p.dt))
    for tag, i in (("node%d" % (NODE + 1), NODE), ("worst_node", worst)):
        add("bias_projection_D5_%s" % tag, D[i], "(N/m)^-2",
            "five-second detectability, load at node %d (%.1f m)" % (i + 1, p.xgrid[i]))
        add("bias_projection_D5_projected_%s" % tag, Dp[i], "(N/m)^-2",
            "five-second detectability after the projection, load at node %d (%.1f m)" % (
                i + 1, p.xgrid[i]))
    add("bias_projection_loss_node%d" % (NODE + 1), loss[NODE], "-",
        what + ", load at node %d (%.1f m)" % (NODE + 1, p.xgrid[NODE]))
    add("bias_projection_loss_max", loss[worst], "-", what + ", largest over the %d nodes" % p.N)
    add("bias_projection_worst_node", worst + 1, "node", "node at which the removed fraction is largest")
    add("bias_projection_worst_position", p.xgrid[worst], "m",
        "position at which the removed fraction is largest")
    for i in range(p.N):
        add("bias_projection_loss_at_node_%02d" % (i + 1), loss[i], "-",
            "removed fraction, load at node %d (%.1f m)" % (i + 1, p.xgrid[i]))
    print("C3 bias projection: detectability at node %d (%.0f m) %.4f -> %.4f (removed %.1f%%); "
          "worst node %d (%.0f m) %.4f -> %.4f (removed %.1f%%)"
          % (NODE + 1, p.xgrid[NODE], D[NODE], Dp[NODE], 100 * loss[NODE],
             worst + 1, p.xgrid[worst], D[worst], Dp[worst], 100 * loss[worst]))
    print("   removed fraction by node [%]: " + " ".join("%.0f" % (100 * v) for v in loss))


# ---------------------------------------------------------------------- C4
def mismatch_mean_statistic():
    dt = cm.DEFAULT.time_step
    k_on, k_off = int(round(LONG_T_ON / dt)), int(round(LONG_T_OFF / dt))
    cases = [("nominal", "H_ekf2_b0")] + [
        (mc.mismatch_tag(kind, f), "I_ekf2_" + mc.mismatch_tag(kind, f)) for kind, f in mc.MISMATCH]
    mean_T, runs = {}, {}
    for name, base in cases:
        d = ms.load(base + "_null")
        assert int(d["steps"]) > k_off and ms.meta(d, "amp") == 0.0
        mean_T[name] = float(np.mean(d["tr_T"][k_on:k_off]))
        runs[name] = d[f"maxev_{mc.PRIMARY}"].size
        add("mismatch_mean_T_%s" % name, mean_T[name], "-",
            "event-free mean of T_k (M = %d) over the monitored interval %g-%g s, %s plant, monitor "
            "at the nominal model; archive %s_null, %d runs, seed %d"
            % (mc.PRIMARY, LONG_T_ON, LONG_T_OFF, name, base, runs[name], int(d["seed"])))
    mismatched = [name for name, _ in cases[1:]]
    lo = min(mismatched, key=mean_T.get)
    hi = max(mismatched, key=mean_T.get)
    for tag, name in (("min", lo), ("max", hi)):
        add("mismatch_mean_T_%s" % tag, mean_T[name], "-",
            "%s of the event-free mean of T_k over the %d mismatched plants of scenario I "
            "(attained at %s; %d event-free runs per plant, seeds of mc_campaign.py); "
            "the matched value is m = %d"
            % ("smallest" if tag == "min" else "largest", len(mismatched), name, runs[name],
               eg.Bench().m))
    print("C4 event-free mean of T_k (M = %d, %g-%g s): " % (mc.PRIMARY, LONG_T_ON, LONG_T_OFF)
          + ", ".join("%s %.2f" % (name, mean_T[name]) for name, _ in cases))
    print("   over the mismatched plants: %.2f (%s) to %.2f (%s)" % (mean_T[lo], lo, mean_T[hi], hi))


# ---------------------------------------------------------------------- C5
def stiffening_rank_correlation():
    nominal = bs.Plant().D5_map()          # nominal EA, exact discretization
    out = []
    for EA in STIFFENING_EA:
        D5 = bs.Plant(EA=EA, scheme="zoh").D5_map()
        rho = float(spearmanr(D5, nominal).statistic)
        out.append((EA, rho))
        add("stiffening_spearman_D5_EA%g" % EA, rho, "-",
            "Spearman correlation over the %d nodes between the five-second detectability map of "
            "the plant with T_eff = T + EA u_bar'^2, EA = %g N, and the nominal map (EA = %g N), exact "
            "discretization" % (nominal.size, EA, cm.DEFAULT.axial_stiffness))
    print("C5 axial stiffness, Spearman correlation of the five-second detectability map with the nominal "
          "one: " + ", ".join("EA %g: %.3f" % r for r in out))


# ---------------------------------------------------------------------- C6
def submitted_noncollocation():
    b = eg.Bench()
    alpha, idx = b.model["ALPHA"], b.model["channel_indices"]
    # linear part read two nodes away from the gauge (the layout
    # "noncollocated" of superseded/linear_baseline_study.py)
    shifted = cm.make_gauge([min(i + 2, b.N - 2) for i in idx])
    ell = np.diag(alpha) @ shifted
    delta = ell - b.model["ELL"]
    Delta = np.hstack([delta, np.zeros_like(delta)])
    Gam = np.linalg.solve(np.eye(b.n) - b.A, b.Bd)
    bn = eg.Bench(ell=ell)
    # eps' and the angle as in deterministic_studies.d7
    G0 = bn.C_at(np.zeros(b.n)) @ Gam
    smin = np.linalg.svd(G0, compute_uv=False)[b.m - 1]
    eps_p = b.kap * np.linalg.norm(Delta @ Gam, 2) / smin
    xs = b.equilibrium(mc.preload_shape(b, PRELOAD_SLOPE))
    U0, Ux = ds.kernel_basis(G0), ds.kernel_basis(bn.C_at(xs) @ Gam)
    angle = 90.0 if Ux.shape[1] != U0.shape[1] else ds.max_angle(U0, Ux)
    layout = "layout of the submitted version, ell_j = alpha_j g_{j+2}"
    add("submitted_noncollocation_eps_prime", eps_p, "-",
        "eps' = kappa ||Delta Gamma|| / sigma_m(G_0) of the near-collocation bound; " + layout)
    add("submitted_noncollocation_rotation", angle, "deg",
        "largest principal angle between the stealthy subspaces at rest and under the sinusoidal "
        "preload of maximum gauge slope %+.2f; %s" % (PRELOAD_SLOPE, layout))
    print("C6 %s: eps' = %.2f, stealthy subspace rotated by %.1f deg under the preload of slope %+.2f"
          % (layout, eps_p, angle, PRELOAD_SLOPE))


def main():
    t0 = time.time()
    for study in (tangential_restraint, window_sweep_matched, bias_projection_cost,
                  mismatch_mean_statistic, stiffening_rank_correlation, submitted_noncollocation):
        t = time.time()
        study()
        print("[%s done in %.1f s]" % (study.__name__, time.time() - t))
    write("derived_checks.csv")
    print("CSV written: derived_checks.csv (%d rows); total runtime %.1f s" % (len(ROWS), time.time() - t0))


if __name__ == "__main__":
    main()
