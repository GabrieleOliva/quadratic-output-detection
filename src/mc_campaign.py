"""Monte Carlo campaign on the cable benchmark: 290 cases (scenario x monitor x
setting x load amplitude), 1000 event-free or 600 event runs each.

Runs every case in parallel worker processes (MC_WORKERS, default 12, one BLAS
thread each) and stores one compressed archive per case in ../data/mc/
(<tag>.npz); the console output is the campaign log.  It writes no CSV file:
``mc_summary.py`` turns the archives into the CSV tables read by the paper.
Cases whose archive already exists are skipped, so an interrupted campaign can
be resumed; delete the archives to recompute them.  Tag prefixes given on the
command line select a subset, e.g. ``python src/mc_campaign.py A_ C_ekf2``.
Runtime about 25-40 minutes on 13 cores.

Seeds are fixed per case, so the archives are reproducible and do not depend on
the number of workers.  Common random numbers: the seed of a task is derived from
its tag with the monitor field removed, so that every monitor of the same
scenario, amplitude and setting (preload, offset, mismatch, ...) sees the same
plant and measurement noise sequences; event-free and event cases, different
amplitudes and different scenarios keep different seeds.  Every chunk of
``CHUNK`` runs uses the stream ``default_rng([seed, first_run])``.

Scenarios
  A  at rest, collocated, point load at node index 13 (0-based; node 14 of the
     paper, 341 m): four monitors,
     null runs and an amplitude grid (detection, ROC, delay, localization,
     window sweep, surrogate overlay);
  B  off-dictionary and distributed loads (localization);
  C  known static preload (operating point), maximum gauge slope
     0.01, 0.02, 0.05, 0.10 with the sign that increases the channel gains and
     0.025, 0.05 with the opposite sign (tag "s-0.05"): five monitors, the
     linear-output filters lkf (C0) and lkf_star (C* = H(x*)) both given the
     exact static output offset (see engine.py);
  D  fibre-offset (non-collocated) sensing, at rest and under preload;
  E  pessimistic measurement noise (10 microstrain class);
  F  calibration grid over measurement noise and curvature scale (event-free;
     proposed monitor, first-order EKF and linear-output filter at rest);
  G  reference-slope mismatch (alpha_max of the plant differs from the model);
  H  common-mode output bias, unprojected and projected statistic;
  I  plant-model mismatch: process-noise covariance, damping and pretension
     of the plant scaled (T_eff = T + EA ubar'^2 with the nominal EA); proposed
     monitor with the nominal model, 60 s burn-in as in H;
  J  tangential closure: plant and monitors use the linear row
     (2 alpha_max/L)(e_i + e_{i+1})/2 instead of alpha_j g_j; at rest and
     under the static preload of slope 0.05.
"""
import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import sys
import time
from pathlib import Path
from multiprocessing import get_context

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE.parent / "data" / "mc"
OUT.mkdir(parents=True, exist_ok=True)

NULL_RUNS = 1000
EVENT_RUNS = 600
CHUNK = 200
STEPS = 420                       # 8.4 s: windows fill by 3 s, event 3-8 s
WINDOWS = (5, 15, 25, 50, 100, 150)
PRIMARY = 50
NODE = 13
GAMMA_I = float(chi2.ppf(1 - 0.05 / 250, 10))
GAMMA_PRE = float(chi2.ppf(0.90, 10))
LOW_AMPS = (2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 20.0)
HIGH_AMPS = (50.0, 100.0, 200.0)
PRELOAD_POS = (0.01, 0.02, 0.05, 0.10)      # sign that increases the channel gains
PRELOAD_NEG = (0.025, 0.05)                 # opposite sign
PRELOAD_FULL = (0.05, 0.10)                 # full amplitude grid, every monitor
PRELOAD_MONITORS = ("ekf2", "ekf1", "lkf", "ukf", "lkf_star")
MISMATCH = (("Sw", 0.8), ("Sw", 1.2), ("Sw", 1.5), ("cd", 0.5), ("cd", 2.0),
            ("T", 0.9), ("T", 1.1), ("T", 1.5))
TANGENTIAL_AMPS = (2.5, 5.0, 7.5, 10.0, 20.0, 50.0, 100.0)


def preload_shape(bench, slope, sign=1.0):
    shape = np.sin(np.pi * (np.arange(bench.N) + 1) / (bench.N + 1))
    xu = bench.equilibrium(shape)
    return sign * (slope / np.abs(bench.G @ xu[:bench.N]).max()) * shape


def slope_tag(sl, sign=1.0):
    return f"s{sl:g}" if sign > 0 else f"s-{sl:g}"


def mismatch_tag(kind, f):
    return f"{kind}{f:g}"


def seed_key(task):
    """Tag with the monitor field removed: shared by all monitors of a case."""
    return task["tag"].replace(f"_{task['method']}_", "_", 1)


def seed_of(task):
    return int.from_bytes(seed_key(task).encode(), "little") % (2**31 - 1)


def tasks():
    T = []
    # A: at rest, four monitors (lkf_star coincides with lkf at rest: two
    # cases only, as a check)
    for meth in ("ekf2", "ekf1", "lkf", "ukf"):
        T.append(dict(tag=f"A_{meth}_null", sc="A", method=meth, amp=0.0, runs=NULL_RUNS,
                      track=True))
        for a in LOW_AMPS + HIGH_AMPS:
            T.append(dict(tag=f"A_{meth}_{a:g}", sc="A", method=meth, amp=a, runs=EVENT_RUNS,
                          track=(meth == "ekf2" and a in (10.0, 100.0))))
    T.append(dict(tag="A_lkf_star_null", sc="A", method="lkf_star", amp=0.0, runs=NULL_RUNS,
                  track=True))
    T.append(dict(tag="A_lkf_star_5", sc="A", method="lkf_star", amp=5.0, runs=EVENT_RUNS))
    # B: off-dictionary and distributed loads
    for meth in ("ekf2", "lkf"):
        for pat in ("quarter", "mid", "spread3", "spread5"):
            for a in (50.0, 100.0):
                T.append(dict(tag=f"B_{meth}_{pat}_{a:g}", sc="B", method=meth, amp=a,
                              pattern=pat, runs=EVENT_RUNS))
    # C: preload, both signs
    for sign, slopes in ((1.0, PRELOAD_POS), (-1.0, PRELOAD_NEG)):
        for sl in slopes:
            st = slope_tag(sl, sign)
            for meth in PRELOAD_MONITORS:
                T.append(dict(tag=f"C_{meth}_{st}_null", sc="C", method=meth, amp=0.0,
                              slope=sl, sign=sign, runs=NULL_RUNS, track=True))
                full = sign > 0 and sl in PRELOAD_FULL
                amps = (5.0, 10.0, 20.0, 100.0) if full else (
                    (5.0,) if meth in ("ekf2", "lkf", "lkf_star") else ())
                for a in amps:
                    T.append(dict(tag=f"C_{meth}_{st}_{a:g}", sc="C", method=meth, amp=a,
                                  slope=sl, sign=sign, runs=EVENT_RUNS))
    # D: fibre offset (lkf_star under preload)
    for meth in ("ekf2", "lkf", "lkf_star"):
        for off in (0.02, 0.5):
            for sl in (0.0, 0.10):
                if meth == "lkf_star" and sl == 0.0:
                    continue
                T.append(dict(tag=f"D_{meth}_r{off:g}_s{sl:g}_null", sc="D", method=meth,
                              amp=0.0, offset=off, slope=sl, runs=NULL_RUNS, track=True))
                T.append(dict(tag=f"D_{meth}_r{off:g}_s{sl:g}_100", sc="D", method=meth,
                              amp=100.0, offset=off, slope=sl, runs=EVENT_RUNS))
    # E: pessimistic noise
    for meth in ("ekf2", "lkf"):
        T.append(dict(tag=f"E_{meth}_null", sc="E", method=meth, amp=0.0, runs=NULL_RUNS,
                      track=True))
        for a in (5.0, 10.0, 20.0, 100.0):
            T.append(dict(tag=f"E_{meth}_{a:g}", sc="E", method=meth, amp=a, runs=EVENT_RUNS))
    # F: calibration grid (null only): proposed monitor, first-order EKF and
    # linear-output filter linearized at rest, with the raw statistic
    for meth in ("ekf2", "ekf1", "lkf"):
        for R in (1e-12, 1e-10, 1e-8, 1e-5):
            for qs in (1.0, 3.0, 10.0, 30.0):
                T.append(dict(tag=f"F_{meth}_R{R:g}_q{qs:g}", sc="F", method=meth, amp=0.0,
                              R=R, qs=qs, runs=NULL_RUNS, track=True))
    # G: reference-slope mismatch
    for am in (0.08, 0.09, 0.11, 0.12):
        T.append(dict(tag=f"G_ekf2_a{am:g}_null", sc="G", method="ekf2", amp=0.0, amax=am,
                      runs=NULL_RUNS, track=True))
        for a in (5.0, 10.0, 100.0):
            T.append(dict(tag=f"G_ekf2_a{am:g}_{a:g}", sc="G", method="ekf2", amp=a, amax=am,
                          runs=EVENT_RUNS))
    # H: common-mode bias (sigma = 1e-6), unprojected vs projected
    for b in (0.0, 3e-6, 1e-5):
        T.append(dict(tag=f"H_ekf2_b{b:g}_null", sc="H", method="ekf2", amp=0.0, bias=b,
                      runs=NULL_RUNS, track=True))
        for a in (5.0, 10.0):
            T.append(dict(tag=f"H_ekf2_b{b:g}_{a:g}", sc="H", method="ekf2", amp=a, bias=b,
                          runs=EVENT_RUNS))
    # I: plant-model mismatch, proposed monitor with the nominal model
    for kind, f in MISMATCH:
        mt = mismatch_tag(kind, f)
        T.append(dict(tag=f"I_ekf2_{mt}_null", sc="I", method="ekf2", amp=0.0, kind=kind,
                      factor=f, runs=NULL_RUNS, track=True))
        T.append(dict(tag=f"I_ekf2_{mt}_5", sc="I", method="ekf2", amp=5.0, kind=kind,
                      factor=f, runs=EVENT_RUNS))
    # J: tangential closure, plant and monitors
    for meth in ("ekf2", "lkf", "ekf1"):
        T.append(dict(tag=f"J_{meth}_null", sc="J", method=meth, amp=0.0, runs=NULL_RUNS,
                      track=True))
        for a in TANGENTIAL_AMPS:
            T.append(dict(tag=f"J_{meth}_{a:g}", sc="J", method=meth, amp=a, runs=EVENT_RUNS))
    for meth in ("ekf2", "lkf", "lkf_star"):
        T.append(dict(tag=f"J_{meth}_s0.05_null", sc="J", method=meth, amp=0.0, slope=0.05,
                      runs=NULL_RUNS, track=True))
    return T


def run_task(task):
    import engine as eg
    import cable_model as cm
    import mc_models as mm
    out_path = OUT / f"{task['tag']}.npz"
    if out_path.exists():
        return task["tag"], 0.0, "cached"
    t0 = time.time()
    sc = task["sc"]
    kw = {}
    truth = None
    if sc == "E":
        kw["measurement_variance"] = 1e-10
    if sc == "F":
        kw["measurement_variance"] = task["R"]
        kw["quad_scale"] = task["qs"]
    bench = eg.Bench(**kw)
    if sc == "D":
        bench = eg.Bench(ell=cm.fibre_offset_sensitivity(bench.model, task["offset"]))
    if sc == "J":
        bench = eg.Bench(ell=mm.tangential_ell(bench))
    if sc == "G":
        truth = eg.Bench(reference_slope_max=task["amax"])
    if sc == "I":
        truth = mm.mismatch_truth(task["kind"], task["factor"])
    x13 = bench.xgrid[NODE]
    pattern, position = eg.point_pattern(bench, x13), x13
    if sc == "B":
        p = task["pattern"]
        if p == "quarter":
            position = x13 + 0.25 * bench.dx; pattern = eg.point_pattern(bench, position)
        elif p == "mid":
            position = x13 + 0.5 * bench.dx; pattern = eg.point_pattern(bench, position)
        elif p in ("spread3", "spread5"):
            w = 1 if p == "spread3" else 2
            pattern = np.zeros(bench.N); pattern[NODE - w:NODE + w + 1] = 1.0 / (2 * w + 1)
            position = x13
    preload = None
    if task.get("slope", 0.0):
        preload = preload_shape(bench, task["slope"], task.get("sign", 1.0))
    steps, t_on, t_off = STEPS, 3.0, 8.0
    drift = None
    project = None
    if sc in ("H", "I"):
        steps, t_on, t_off = 3420, 63.0, 68.0     # 60 s burn-in (bias / mismatch present)
    if sc == "H":
        drift = task["bias"] * np.ones(bench.m) if task["bias"] else None
        # bias-rejection corollary of the paper (structured bias): the steady
        # innovation signature of a common-mode bias b*1 is L_b 1 with
        # L_b = I - C (I-F)^-1 A K, and it is this direction, whitened, that
        # the projected statistic removes.
        C0 = bench.C_at(np.zeros(bench.n))
        _, Kb, _, Fb = bench.steady(C0)
        L_b = np.eye(bench.m) - C0 @ np.linalg.solve(np.eye(bench.n) - Fb, bench.A @ Kb)
        project = (L_b @ np.ones(bench.m))[:, None]
    scen = eg.Scenario(steps=steps, t_on=t_on, t_off=t_off, pattern=pattern,
                       amp=task["amp"], preload=preload, position=position)
    pos, D = eg.dictionary(bench)
    # localization only in event cases (it produces nothing in event-free ones)
    use_loc = task["method"] != "ukf" and sc not in ("F", "H") and task["amp"] > 0
    mon = eg.Monitor(task["method"], windows=WINDOWS, primary=PRIMARY,
                     gamma_alarm=GAMMA_I, gamma_pre=GAMMA_PRE,
                     dict_pos=pos if use_loc else None, dict_pat=D if use_loc else None,
                     track=task.get("track", False), drift=drift,
                     raw=(sc == "F"), project=project)
    seed0 = seed_of(task)
    parts = []
    for c in range(0, task["runs"], CHUNK):
        parts.append(eg.simulate(bench, scen, mon, min(CHUNK, task["runs"] - c),
                                 seed=[seed0, c], truth=truth))
    res = {}
    for M in WINDOWS:
        res[f"first_{M}"] = np.concatenate([p["first"][M] for p in parts])
        res[f"maxev_{M}"] = np.concatenate([p["max_ev"][M] for p in parts])
        res[f"premax_{M}"] = np.concatenate([p["pre_max"][M] for p in parts])
    for key in ("loc_med", "loc_q90", "loc_cell", "loc_last", "loc_n", "nees_run",
                "fp_x", "fp_v"):
        if key in parts[0]:
            res[key] = np.concatenate([p[key] for p in parts])
    for name in ("raw", "proj"):
        if name in parts[0]["extra"]:
            res[f"{name}_first"] = np.concatenate([p["extra"][name]["first"] for p in parts])
            res[f"{name}_maxev"] = np.concatenate([p["extra"][name]["max_ev"] for p in parts])
            if name == "proj":
                res["proj_gamma"] = parts[0]["extra"]["proj"]["gamma"]
                res["proj_premax"] = np.concatenate([p["extra"]["proj"]["pre_max"] for p in parts])
    if task.get("track"):
        w = np.array([len(p["first"][PRIMARY]) for p in parts], float)
        res["tr_e"] = sum(p["tr_e"] * wi for p, wi in zip(parts, w)) / w.sum()
        res["tr_T"] = sum(p["tr_T"] * wi for p, wi in zip(parts, w)) / w.sum()
        res["tr_nees"] = sum(p["tr_nees"] * wi for p, wi in zip(parts, w)) / w.sum()
    res["gamma_I"] = parts[0]["gamma_I"]
    res["position"] = position
    res["seed"] = seed0
    res["seed_key"] = seed_key(task)
    res["steps"] = steps
    np.savez_compressed(out_path, **res, **{f"meta_{k}": v for k, v in task.items() if k != "track"})
    return task["tag"], time.time() - t0, "done"


def cost(t):
    w = {"ukf": 3.0, "ekf2": 1.0, "ekf1": 1.0, "lkf": 0.15, "lkf_star": 0.15}[t["method"]]
    if t["amp"] > 0 and t["method"] != "ukf" and t["sc"] not in ("F", "H"):
        w += 0.6
    steps = 3420 if t["sc"] in ("H", "I") else STEPS
    return t["runs"] * steps * w


if __name__ == "__main__":
    only = sys.argv[1:] or None
    todo = [t for t in tasks() if only is None or any(t["tag"].startswith(o) for o in only)]
    todo.sort(key=lambda t: -cost(t))           # longest tasks first
    print(f"{len(todo)} tasks", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(int(os.environ.get("MC_WORKERS", "12"))) as pool:
        for tag, dt_, status in pool.imap_unordered(run_task, todo):
            print(f"[{time.time() - t0:7.0f}s] {tag:32s} {status} {dt_:6.0f}s", flush=True)
    print(f"campaign finished in {time.time() - t0:.0f} s", flush=True)
