"""Monte Carlo of the sustained interaction (weak load held for 300 s).

Complements the single realization of ``long_event_study.py`` with ``RUNS``
runs of the full running filter (proposed monitor, ``engine.simulate``):
3 N/m at node 14 (index 13) for 300 s, with 60 s of event-free data before the
onset and 60 s after the end, as in the single realization.  The runs start
from the stationary distributions of the plant and of the filter error, as in
the main campaign, and a 15-s lead-in fills the longer window before the 60-s
pre-event interval starts.  The statistic is evaluated in the same runs for
M = 50 (1 s) and M = 750 (15 s).

``RUNS`` event-free runs with their own seeds (common-random-number rule of the
campaign: event and event-free cases on different seeds) give the false-alarm
probability over a 300-s event-free interval.  Thresholds: the Bonferroni value
over the 15 000 looks of 300 s, chi2.ppf(1 - 0.05/15000, 10) = 43.97 (44.0 in
the text), and the exact 5% interval thresholds for white innovations over 300
s and over 60 s, simulated for each window (``mc_reference``).

Called at the end of ``long_event_study.py``; can also be run on its own.
Worker processes: MC_WORKERS (default 12), one BLAS thread each.  Runtime about
8 minutes on 13 cores; the per-run archive is reused when present.

Outputs ../data/mc/long_event_mc.npz (per-run archive) and
../data/long_event_mc.csv (summary).
"""
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import csv
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"
ARCHIVE = DATA / "mc" / "long_event_mc.npz"

RUNS = 1000
CHUNK = 50
DENSITY = 3.0
NODE = 13
LEAD_S, PRE_S, EVENT_S, TAIL_S = 15.0, 60.0, 300.0, 60.0
WINDOWS = (50, 750)
DT = 0.02
LOOKS_EVENT = int(round(EVENT_S / DT))            # 15 000
LOOKS_PRE = int(round(PRE_S / DT))                # 3 000
GAMMA_BONF = float(chi2.ppf(1 - 0.05 / LOOKS_EVENT, 10))
REF_N = 20_000


def cp_interval(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else beta_dist.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def exact_thresholds():
    """Exact 5% interval thresholds (white innovations) for 300 s and 60 s."""
    import mc_reference as ref
    out = {}
    for M in WINDOWS:
        m300, m60 = ref.interval_maxima(M, LOOKS_EVENT, m=10, n=REF_N,
                                        prefixes=(LOOKS_EVENT, LOOKS_PRE))
        out[M] = (float(np.quantile(m300, 0.95)), float(np.quantile(m60, 0.95)))
    return out


def _seed(key):
    return int.from_bytes(key.encode(), "little") % (2**31 - 1)


def _task(args):
    kind, c, runs, thresholds = args
    import engine as eg
    bench = eg.Bench()
    x = bench.xgrid[NODE]
    t_on = LEAD_S + PRE_S
    scen = eg.Scenario(steps=int(round((LEAD_S + PRE_S + EVENT_S + TAIL_S) / DT)),
                       t_on=t_on, t_off=t_on + EVENT_S, pattern=eg.point_pattern(bench, x),
                       amp=DENSITY if kind == "event" else 0.0, position=x, pre_start=LEAD_S)
    mon = eg.Monitor("ekf2", windows=WINDOWS, primary=WINDOWS[0], thresholds=thresholds)
    key = f"L_{DENSITY:g}" if kind == "event" else "L_null"
    t0 = time.time()
    r = eg.simulate(bench, scen, mon, runs, seed=[_seed(key), c])
    out = dict(kind=kind, c=c, gamma=r["gamma_I"], fp_x=r["fp_x"], seconds=time.time() - t0)
    for M in WINDOWS:
        out[f"first_{M}"] = r["first"][M]
        out[f"maxev_{M}"] = r["max_ev"][M]
        out[f"premax_{M}"] = r["pre_max"][M]
        out[f"firstthr_{M}"] = r["first_thr"][M]
    return out


def simulate_all(runs=RUNS, workers=None):
    if ARCHIVE.exists():
        d = dict(np.load(ARCHIVE))
        if int(d["runs"]) == runs:
            return d
    ex = exact_thresholds()
    thresholds = (GAMMA_BONF,) + tuple(v for M in WINDOWS for v in ex[M])
    todo = [(kind, c, min(CHUNK, runs - c), thresholds)
            for kind in ("event", "null") for c in range(0, runs, CHUNK)]
    workers = int(os.environ.get("MC_WORKERS", "12")) if workers is None else workers
    t0 = time.time()
    parts = []
    def report(p):
        parts.append(p)
        print(f"   [{time.time() - t0:6.0f}s] {p['kind']:5s} runs {p['c']:4d}+ "
              f"done in {p['seconds']:.0f} s", flush=True)
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            for p in pool.imap_unordered(_task, todo):
                report(p)
    else:
        for a in todo:
            report(_task(a))
    wall = time.time() - t0
    res = dict(runs=runs, wall_seconds=wall, cpu_seconds=sum(p["seconds"] for p in parts),
               thresholds=np.array(thresholds), gamma_bonf=GAMMA_BONF)
    for M in WINDOWS:
        res[f"exact300_{M}"], res[f"exact60_{M}"] = ex[M]
    for kind in ("event", "null"):
        ps = sorted((p for p in parts if p["kind"] == kind), key=lambda p: p["c"])
        for key in ps[0]:
            if key.startswith(("first", "maxev", "premax", "fp_x")):
                res[f"{kind}_{key}"] = np.concatenate([p[key] for p in ps])
    np.savez_compressed(ARCHIVE, **res)
    return res


def summarize(d):
    """Summary table: quantity, M=50, M=750."""
    thr = list(np.asarray(d["thresholds"]))
    rows = []

    def add(name, f, fmt="%.6g"):
        rows.append([name] + [fmt % f(M) for M in WINDOWS])

    n_ev, n_nu = d["event_maxev_50"].size, d["null_maxev_50"].size
    add("runs_event", lambda M: n_ev, "%d")
    add("runs_event_free", lambda M: n_nu, "%d")
    add("threshold_bonferroni", lambda M: float(d["gamma_bonf"]))
    add("threshold_exact_300s", lambda M: float(d[f"exact300_{M}"]))
    add("threshold_exact_60s", lambda M: float(d[f"exact60_{M}"]))

    def first_at(M, which):
        if which == "bonf":
            return d[f"event_first_{M}"]
        i = thr.index(float(d[f"exact300_{M}"]))
        return d[f"event_firstthr_{M}"][:, i]

    for which in ("bonf", "exact"):
        for stat in ("pd", "pd_lo", "pd_hi", "delay_med", "delay_q10", "delay_q90",
                     "delay_uncond_med", "delay_uncond_q90"):
            def f(M, stat=stat, which=which):
                fi = first_at(M, which)
                det = fi[~np.isnan(fi)]
                k, n = det.size, fi.size
                if stat == "pd":
                    return k / n
                if stat in ("pd_lo", "pd_hi"):
                    return cp_interval(k, n)[0 if stat == "pd_lo" else 1]
                if stat.startswith("delay_uncond"):
                    fu = np.where(np.isnan(fi), np.inf, fi)
                    q = np.quantile(fu, 0.5 if stat.endswith("med") else 0.9, method="inverted_cdf")
                    return q if np.isfinite(q) else np.nan
                if not det.size:
                    return np.nan
                q = {"delay_med": 0.5, "delay_q10": 0.1, "delay_q90": 0.9}[stat]
                return float(np.quantile(det, q))
            add(f"{stat}_{which}", f)
    for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99):
        add(f"pre_event_max_q{int(round(q * 100)):02d}",
            lambda M, q=q: float(np.quantile(d[f"event_premax_{M}"], q)))
    add("pre_event_max_mean", lambda M: float(np.mean(d[f"event_premax_{M}"])))
    for label, key, gfun in (
            ("fa_pre60_bonferroni", "event_premax", lambda M: float(d["gamma_bonf"])),
            ("fa_pre60_exact60", "event_premax", lambda M: float(d[f"exact60_{M}"])),
            ("fa_free300_bonferroni", "null_maxev", lambda M: float(d["gamma_bonf"])),
            ("fa_free300_exact300", "null_maxev", lambda M: float(d[f"exact300_{M}"]))):
        for stat in ("", "_lo", "_hi"):
            def f(M, key=key, gfun=gfun, stat=stat):
                x = d[f"{key}_{M}"] > gfun(M)
                k, n = int(x.sum()), x.size
                return k / n if not stat else cp_interval(k, n)[0 if stat == "_lo" else 1]
            add(label + stat, f)
    add("max_statistic_during_event_median", lambda M: float(np.median(d[f"event_maxev_{M}"])))
    add("window_samples", lambda M: M, "%d")
    add("window_seconds", lambda M: M * DT, "%.2f")
    path = DATA / "long_event_mc.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "window_short", "window_matched"])
        w.writerows(rows)
    return rows, path


def main(runs=RUNS):
    print("\nSUSTAINED EVENT, MONTE CARLO: %d event and %d event-free runs" % (runs, runs),
          flush=True)
    d = simulate_all(runs)
    rows, path = summarize(d)
    print("   wall %.0f s, CPU %.0f s" % (float(d["wall_seconds"]), float(d["cpu_seconds"])))
    print("   %-36s %14s %14s" % ("", "M=50 (1 s)", "M=750 (15 s)"))
    for r in rows:
        print("   %-36s %14s %14s" % tuple(r))
    print("CSV written: %s" % path)
    return d


if __name__ == "__main__":
    main()
