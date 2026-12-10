"""Summaries of the Monte Carlo campaign (reads ../data/mc/*.npz).

Reads the archives written by ``mc_campaign.py`` and the white-innovation
reference of ``mc_reference.py`` (computed and cached in ../data/mc/ref_*.npz
on first use), checks the common random numbers (all monitors of a case must
share the plant and noise fingerprints), and writes:

  ../data/mc_null.csv          event-free cases: interval false-alarm rate at the
                               Bonferroni threshold and at the exact threshold
                               29.62, matched 5% thresholds, NEES and its
                               standard error, Kolmogorov-Smirnov test of the
                               interval maxima against the white reference
  ../data/mc_detection.csv     detection probability and delay, all windows
  ../data/mc_localization.csv  localization error statistics
  ../data/mc_roc.csv           ROC curves (selected scenarios; not quoted)
  ../data/mc_track.csv         surrogate prediction against the running EKF
                               (mean centred innovation and mean statistic)
  ../data/mc_pd_curve.csv      P_D against amplitude, four monitors at rest
  ../data/mc_fa_preload.csv    interval false alarms against the preload that
                               increases the channel gains, five monitors, with
                               Clopper-Pearson bounds and NEES
  ../data/mc_fa_preload_neg.csv  as mc_fa_preload.csv, preload decreasing the gains
  ../data/mc_pd_preload.csv      P_D at 5 N/m under preload, both signs
  ../data/mc_projected.csv     common-mode bias (scenario H), unprojected and
                               projected statistic
  ../data/mc_mismatch.csv        plant-model mismatch (scenario I)
  ../data/mc_tangential.csv      tangential closure (scenario J)
  ../data/mc_pd_common.csv       P_D at the common exact threshold 29.62, McNemar
  ../data/mc_pd_thresholds.csv   P_D and false alarms at several thresholds, M=50, 150
  ../data/mc_loc_distribution.csv  run-wise localization error in dictionary steps
  ../data/mc_loc_offdict.csv     alarm-active estimates within one cell, scenario B
  ../data/mc_window_sweep.csv    window sweep at 5 N/m with unconditional delays
  ../data/mc_pooled_null.csv     pooled event-free crossing rate
  ../data/mc/summary.log         printout, common-random-number check, list of CSVs

Runtime about ten seconds once the references are cached (the first build of
each 2e5-interval reference takes about 20 s on one core).
"""
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")          # one BLAS thread per process

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom, ks_2samp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"
MC = DATA / "mc"

import engine as eg  # noqa: E402
import mc_reference as ref  # noqa: E402

PRIMARY = 50
WINDOWS = (5, 15, 25, 50, 100, 150)
GAMMA_EXACT = 29.62            # exact 5% interval threshold, white innovations, M=50, 250 looks
GAMMA_SET = (29.62, 33.80, 40.0, 48.0)
MONITORS4 = ("ekf2", "ekf1", "lkf", "ukf")
STEP = None                    # dictionary step [m], set in main()
WRITTEN = []
LOG = []


def say(text=""):
    print(text, flush=True)
    LOG.append(text)


def cp_interval(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else beta_dist.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def mcnemar_exact(x, y):
    """Exact two-sided McNemar test for paired binary outcomes x, y."""
    b = int(np.sum(x & ~y))
    c = int(np.sum(~x & y))
    p = 1.0 if b + c == 0 else min(1.0, 2.0 * binom.cdf(min(b, c), b + c, 0.5))
    return b, c, p


_CACHE = {}


def load(tag):
    if tag in _CACHE:
        return _CACHE[tag]
    p = MC / f"{tag}.npz"
    d = dict(np.load(p, allow_pickle=True)) if p.exists() else None
    _CACHE[tag] = d
    return d


def meta(d, key, default=None):
    k = f"meta_{key}"
    return d[k].item() if k in d else default


def boot_ci(x, stat=np.median, n=2000, seed=0):
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    s = [stat(rng.choice(x, x.size)) for _ in range(n)]
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))


def write(name, rows, keys=None):
    if not rows:
        return
    if keys is None:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
    with open(DATA / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    WRITTEN.append(name)


def rate_ci(flags):
    flags = np.asarray(flags, bool)
    k, n = int(flags.sum()), flags.size
    lo, hi = cp_interval(k, n)
    return k / n, lo, hi


def null_tags():
    return sorted(p.stem for p in list(MC.glob("*_null.npz")) + list(MC.glob("F_*.npz")))


# --------------------------------------------------------------------------
def null_summary(reference, reference9):
    rows, thresholds = [], {}
    for tag in null_tags():
        d = load(tag)
        g = float(d["gamma_I"])
        mx = d[f"maxev_{PRIMARY}"]
        n = mx.size
        k = int(np.sum(mx > g))
        lo, hi = cp_interval(k, n)
        row = dict(tag=tag, runs=n, fa_interval=k / n, fa_lo=lo, fa_hi=hi,
                   median_max_T=float(np.median(mx)),
                   matched_threshold=float(np.quantile(mx, 0.95)), gamma_I=g)
        for M in WINDOWS:
            row[f"fa_M{M}"] = float(np.mean(d[f"maxev_{M}"] > g))
        if "raw_maxev" in d:
            row["fa_raw"] = float(np.mean(d["raw_maxev"] > g))
        if "proj_maxev" in d:
            row["fa_proj"] = float(np.mean(d["proj_maxev"] > float(d["proj_gamma"])))
        if "tr_nees" in d:
            row["nees"] = float(np.mean(d["tr_nees"][150:]))
        if "tr_e" in d:
            row["max_abs_mean_innov"] = float(np.max(np.abs(d["tr_e"][150:].mean(axis=0))))
        # ---- exact threshold, run-wise NEES, Kolmogorov-Smirnov test
        row["scenario"] = meta(d, "sc")
        row["method"] = meta(d, "method")
        fe, fe_lo, fe_hi = rate_ci(mx > GAMMA_EXACT)
        row.update(fa_exact=fe, fa_exact_lo=fe_lo, fa_exact_hi=fe_hi)
        if "nees_run" in d:
            nr = d["nees_run"]
            row["nees_run_mean"] = float(nr.mean())
            row["nees_se"] = float(nr.std(ddof=1) / np.sqrt(nr.size))
        ks = ks_2samp(mx, reference)
        row["ks_stat"] = float(ks.statistic)
        row["ks_p"] = float(ks.pvalue)
        if "proj_maxev" in d:
            pf, plo, phi = rate_ci(d["proj_maxev"] > float(d["proj_gamma"]))
            row.update(fa_proj_lo=plo, fa_proj_hi=phi,
                       ks_p_proj=float(ks_2samp(d["proj_maxev"], reference9).pvalue))
        rows.append(row)
        if tag.endswith("_null"):
            thresholds[tag[:-5]] = row["matched_threshold"]
    old = ["tag", "runs", "fa_interval", "fa_lo", "fa_hi", "median_max_T",
           "matched_threshold", "gamma_I"] + [f"fa_M{M}" for M in WINDOWS] + [
           "nees", "max_abs_mean_innov", "fa_raw", "fa_proj"]
    keys = old + [k for r in rows for k in r if k not in old]
    write("mc_null.csv", rows, list(dict.fromkeys(keys)))
    return rows, thresholds


def event_tasks():
    out = []
    for p in sorted(MC.glob("*.npz")):
        if p.stem.endswith("_null") or p.stem.startswith(("F_", "ref_", "long_")):
            continue
        out.append(p.stem)
    return out


def null_tag_for(tag):
    parts = tag.split("_")
    return "_".join(parts[:-1]) + "_null"


def detection_summary(thresholds):
    rows, pd_curve = [], []
    for tag in event_tasks():
        d = load(tag)
        if tag.startswith("B_"):
            continue
        g = float(d["gamma_I"])
        n = d[f"first_{PRIMARY}"].size
        first = d[f"first_{PRIMARY}"]
        k = int(np.sum(~np.isnan(first)))
        lo, hi = cp_interval(k, n)
        base = null_tag_for(tag)[:-5]
        thr = thresholds.get(base, np.nan)
        pd_matched = float(np.mean(d[f"maxev_{PRIMARY}"] > thr)) if np.isfinite(thr) else np.nan
        det = first[~np.isnan(first)]
        row = dict(tag=tag, runs=n, pd=k / n, pd_lo=lo, pd_hi=hi, pd_matched_fa=pd_matched,
                   matched_threshold=thr,
                   delay_med=float(np.median(det)) if det.size else np.nan,
                   delay_q10=float(np.quantile(det, 0.1)) if det.size else np.nan,
                   delay_q90=float(np.quantile(det, 0.9)) if det.size else np.nan)
        for M in WINDOWS:
            f = d[f"first_{M}"]
            row[f"pd_M{M}"] = float(np.mean(~np.isnan(f)))
            row[f"delay_M{M}"] = float(np.nanmedian(f)) if np.any(~np.isnan(f)) else np.nan
        pe, pe_lo, pe_hi = rate_ci(d[f"maxev_{PRIMARY}"] > GAMMA_EXACT)
        row.update(pd_exact=pe, pd_exact_lo=pe_lo, pd_exact_hi=pe_hi)
        rows.append(row)
        meth = meta(d, "method")
        if tag.startswith("A_") and meth in MONITORS4:
            pd_curve.append(dict(method=meth, amp=float(meta(d, "amp")), pd=k / n, pd_lo=lo,
                                 pd_hi=hi, pd_matched=pd_matched, pd_exact=pe,
                                 pd_exact_lo=pe_lo, pd_exact_hi=pe_hi))
    write("mc_detection.csv", rows)
    pd_curve.sort(key=lambda r: (r["method"], r["amp"]))
    # wide format for pgfplots
    amps = sorted({r["amp"] for r in pd_curve})
    meths = sorted({r["method"] for r in pd_curve})
    keys = ["amp"] + [c for m_ in meths for c in (m_, m_ + "_matched")]
    keys += [m_ + s for m_ in meths for s in ("_lo", "_hi", "_exact", "_exact_lo", "_exact_hi")]
    wide = []
    for a in amps:
        row = dict(amp=a)
        for r in pd_curve:
            if r["amp"] == a:
                m_ = r["method"]
                row[m_] = r["pd"]
                row[m_ + "_matched"] = r["pd_matched"]
                row[m_ + "_lo"], row[m_ + "_hi"] = r["pd_lo"], r["pd_hi"]
                row[m_ + "_exact"] = r["pd_exact"]
                row[m_ + "_exact_lo"], row[m_ + "_exact_hi"] = r["pd_exact_lo"], r["pd_exact_hi"]
        wide.append(row)
    write("mc_pd_curve.csv", wide, keys)
    return rows


def localization_summary():
    rows = []
    for tag in event_tasks():
        d = load(tag)
        if "loc_med" not in d:
            continue
        med = d["loc_med"]
        ok = ~np.isnan(med)
        if ok.sum() == 0:
            continue
        lo, hi = boot_ci(med)
        rows.append(dict(tag=tag, runs=med.size, localized=float(ok.mean()),
                         median_error=float(np.nanmedian(med)), median_lo=lo, median_hi=hi,
                         q90_error=float(np.nanquantile(med, 0.9)),
                         within_cell=float(np.nanmean(d["loc_cell"])),
                         final_error_median=float(np.nanmedian(np.abs(d["loc_last"] - float(d["position"]))))))
    write("mc_localization.csv", rows)
    return rows


def roc_summary():
    rows = []
    specs = [("A", "A_{m}_null", "A_{m}_{a}", MONITORS4, ("5", "10")),
             ("C0.1", "C_{m}_s0.1_null", "C_{m}_s0.1_{a}", MONITORS4 + ("lkf_star",), ("5", "10"))]
    for sc, null_fmt, ev_fmt, methods, amps in specs:
        for meth in methods:
            dn = load(null_fmt.format(m=meth))
            if dn is None:
                continue
            nm = dn[f"maxev_{PRIMARY}"]
            for a in amps:
                de = load(ev_fmt.format(m=meth, a=a))
                if de is None:
                    continue
                em = de[f"maxev_{PRIMARY}"]
                grid = np.quantile(np.concatenate([nm, em]), np.linspace(0, 1, 201))
                for g in grid:
                    rows.append(dict(scenario=sc, method=meth, amp=float(a), threshold=float(g),
                                     pfa=float(np.mean(nm > g)), pd=float(np.mean(em > g))))
    write("mc_roc.csv", rows)
    return rows


def track_summary():
    b = eg.Bench()
    C = b.C_at(np.zeros(b.n))
    from scipy.linalg import solve_discrete_are
    P = solve_discrete_are(b.A.T, C.T, b.Qx, b.R)
    S = C @ P @ C.T + b.R
    K = np.linalg.solve(S, C @ P).T
    F = b.A @ (np.eye(b.n) - K @ C)
    Sinv = np.linalg.inv(S)
    jn = int(np.argmin(np.abs(b.xgrid[b.model["channel_indices"]] - b.xgrid[13])))
    rows = []
    for amp in (10.0, 100.0):
        d = load(f"A_ekf2_{amp:g}")
        if d is None or "tr_e" not in d:
            continue
        steps = d["tr_e"].shape[0]
        k_on, k_off = 150, 400
        f = amp * eg.point_pattern(b, b.xgrid[13])
        nu = np.zeros(b.n)
        mus = np.zeros((steps, b.m))
        for k in range(steps):
            mus[k] = C @ nu
            nu = F @ nu + (b.Bd @ f if k_on <= k < k_off else 0.0)
        sd = np.sqrt(np.diag(S))
        for k in range(steps):
            lo = max(0, k - PRIMARY + 1)
            mb = mus[lo:k + 1].mean(axis=0)
            ET = b.m + PRIMARY * mb @ Sinv @ mb if k >= PRIMARY - 1 else np.nan
            rows.append(dict(amp=amp, t=k * b.dt, e_mc=d["tr_e"][k, jn] / sd[jn],
                             e_pred=mus[k, jn] / sd[jn], T_mc=d["tr_T"][k], T_pred=ET))
    write("mc_track.csv", rows)
    return rows


def track_numbers(rows):
    """Numbers quoted in the text with the surrogate-tracking figure (mc_track.csv),
    with the same definitions as the text."""
    out = {}
    for amp in (10.0, 100.0):
        r = [x for x in rows if x["amp"] == amp]
        if not r:
            continue
        t = np.array([x["t"] for x in r])
        e_mc = np.array([x["e_mc"] for x in r]); e_pr = np.array([x["e_pred"] for x in r])
        T_mc = np.array([x["T_mc"] for x in r]); T_pr = np.array([x["T_pred"] for x in r])
        ev = (t >= 3.0 - 1e-9) & (t < 8.0 - 1e-9)
        peak = np.max(np.abs(e_pr[ev]))
        dev = e_mc[ev] - e_pr[ev]
        se = 1.0 / np.sqrt(600)
        kend = int(np.flatnonzero(ev)[-1])
        pre = (t >= 0.98 - 1e-9) & (t < 3.0 - 1e-9)
        o = dict(se_over_peak=se / peak, max_dev_over_peak=float(np.max(np.abs(dev)) / peak),
                 max_dev_in_se=float(np.max(np.abs(dev)) / se),
                 peak_excess=float((e_mc[ev][np.argmax(np.abs(e_pr[ev]))] - peak) / peak),
                 T_end_mc=float(T_mc[kend]), T_end_pred=float(T_pr[kend]),
                 T_pre_mean=float(np.mean(T_mc[pre])))
        relT = (T_mc[ev] - T_pr[ev]) / T_pr[ev]
        tev = t[ev] - 3.0
        o["T_min_rel_first_s"] = float(np.min(relT[tev < 1.0]))
        bad = np.flatnonzero(np.abs(relT) > 0.01)
        o["T_within_1pct_from_s"] = float(tev[bad[-1] + 1]) if bad.size and bad[-1] + 1 < tev.size else (0.0 if not bad.size else np.nan)
        out[amp] = o
    return out


def fa_preload_rows(sign):
    slopes = (0.0, 0.01, 0.02, 0.05, 0.1) if sign > 0 else (0.0, 0.025, 0.05)
    meths = MONITORS4 + ("lkf_star",)
    keys = ["slope"] + [c for m_ in ("ekf2", "ekf1", "lkf", "ukf") for c in (m_, m_ + "_medT")]
    keys += ["lkf_star", "lkf_star_medT"]
    keys += [m_ + s for m_ in meths for s in ("_lo", "_hi", "_nees")]
    if sign < 0:
        keys.insert(1, "signed_slope")
    rows = []
    for sl in slopes:
        row = dict(slope=sl)
        if sign < 0:
            row["signed_slope"] = -sl
        for meth in meths:
            if sl == 0:
                tag = f"A_{meth}_null"
            else:
                tag = f"C_{meth}_s{sl:g}_null" if sign > 0 else f"C_{meth}_s-{sl:g}_null"
            d = load(tag)
            if d is None:
                continue
            r, lo, hi = rate_ci(d[f"maxev_{PRIMARY}"] > float(d["gamma_I"]))
            row[meth] = r
            row[meth + "_medT"] = float(np.median(d[f"maxev_{PRIMARY}"]))
            row[meth + "_lo"], row[meth + "_hi"] = lo, hi
            if "nees_run" in d:
                row[meth + "_nees"] = float(d["nees_run"].mean())
        rows.append(row)
    return rows, keys


def fa_preload_summary():
    """Interval false alarms at the nominal threshold against the preload slope."""
    rows, keys = fa_preload_rows(+1)
    write("mc_fa_preload.csv", rows, keys)
    rows_n, keys_n = fa_preload_rows(-1)
    write("mc_fa_preload_neg.csv", rows_n, keys_n)
    return rows, rows_n


def pd_preload_summary(thresholds):
    """P_D at 5 N/m under preload (both signs), nominal and recalibrated threshold."""
    rows = []
    for sign, slopes in ((-1, (0.05, 0.025)), (1, (0.0, 0.01, 0.02, 0.05, 0.1))):
        for sl in slopes:
            row = dict(slope=sign * sl, sign=sign, abs_slope=sl)
            for meth in ("ekf2", "lkf_star", "lkf"):
                if sl == 0:
                    tag = f"A_{meth}_5"
                else:
                    tag = f"C_{meth}_s{sl:g}_5" if sign > 0 else f"C_{meth}_s-{sl:g}_5"
                d = load(tag)
                if d is None:
                    continue
                first = d[f"first_{PRIMARY}"]
                r, lo, hi = rate_ci(~np.isnan(first))
                thr = thresholds.get(null_tag_for(tag)[:-5], np.nan)
                row[meth] = r
                row[meth + "_lo"], row[meth + "_hi"] = lo, hi
                row[meth + "_matched"] = float(np.mean(d[f"maxev_{PRIMARY}"] > thr))
                row[meth + "_delay"] = float(np.nanmedian(first)) if np.any(~np.isnan(first)) else np.nan
                if "loc_med" in d:
                    row[meth + "_loc_med"] = float(np.nanmedian(d["loc_med"])) if np.any(~np.isnan(d["loc_med"])) else np.nan
            rows.append(row)
    write("mc_pd_preload.csv", rows)
    return rows


def projected_summary():
    """Common-mode bias (scenario H): unprojected and projected statistics."""
    rows = []
    for b in ("0", "3e-06", "1e-05"):
        for kind in ("null", "5", "10"):
            d = load(f"H_ekf2_b{b}_{kind}")
            if d is None:
                continue
            n = d[f"maxev_{PRIMARY}"].size
            r, lo, hi = rate_ci(d[f"maxev_{PRIMARY}"] > float(d["gamma_I"]))
            rp, plo, phi = rate_ci(d["proj_maxev"] > float(d["proj_gamma"]))
            row = dict(bias=float(b), case=kind, runs=n, rate=r, rate_proj=rp)
            if kind != "null":
                det = d["proj_first"][~np.isnan(d["proj_first"])]
                row["delay_proj_med"] = float(np.median(det)) if det.size else np.nan
            row.update(rate_lo=lo, rate_hi=hi, rate_proj_lo=plo, rate_proj_hi=phi)
            if kind != "null":
                f = d[f"first_{PRIMARY}"]
                row["delay_med"] = float(np.nanmedian(f)) if np.any(~np.isnan(f)) else np.nan
            rows.append(row)
    write("mc_projected.csv", rows,
          ["bias", "case", "runs", "rate", "rate_proj", "delay_proj_med",
           "rate_lo", "rate_hi", "rate_proj_lo", "rate_proj_hi", "delay_med"])
    return rows


# ------------------------------------------- further scenarios and checks
def mismatch_summary():
    """Scenario I: plant different from the monitor's nominal model."""
    rows = []
    cases = [("nominal", 1.0, "H_ekf2_b0")]
    for kind, f, mt in (("Sw", 0.8, "Sw0.8"), ("Sw", 1.2, "Sw1.2"), ("Sw", 1.5, "Sw1.5"),
                        ("cd", 0.5, "cd0.5"), ("cd", 2.0, "cd2"), ("T", 0.9, "T0.9"),
                        ("T", 1.1, "T1.1"), ("T", 1.5, "T1.5")):
        cases.append((kind, f, f"I_ekf2_{mt}"))
    for kind, f, base in cases:
        dn, de = load(base + "_null"), load(base + "_5")
        if dn is None:
            continue
        row = dict(variant=kind, factor=f, tag=base)
        r, lo, hi = rate_ci(dn[f"maxev_{PRIMARY}"] > float(dn["gamma_I"]))
        row.update(fa=r, fa_lo=lo, fa_hi=hi, median_max_T=float(np.median(dn[f"maxev_{PRIMARY}"])))
        if "nees_run" in dn:
            nr = dn["nees_run"]       # run-wise NEES from 3 s on
            row.update(nees=float(nr.mean()), nees_se=float(nr.std(ddof=1) / np.sqrt(nr.size)),
                       nees_after_burnin=float(np.mean(dn["tr_nees"][3000:])))
        if de is not None:
            first = de[f"first_{PRIMARY}"]
            p, plo, phi = rate_ci(~np.isnan(first))
            row.update(pd5=p, pd5_lo=plo, pd5_hi=phi,
                       delay5_med=float(np.nanmedian(first)) if np.any(~np.isnan(first)) else np.nan,
                       delay5_q10=float(np.nanquantile(first, 0.1)) if np.any(~np.isnan(first)) else np.nan,
                       delay5_q90=float(np.nanquantile(first, 0.9)) if np.any(~np.isnan(first)) else np.nan)
            if "loc_med" in de and np.any(~np.isnan(de["loc_med"])):
                row.update(loc5_med=float(np.nanmedian(de["loc_med"])),
                           loc5_within_cell=float(np.nanmean(de["loc_cell"])))
        rows.append(row)
    write("mc_mismatch.csv", rows)
    return rows


def tangential_summary():
    """Scenario J: tangential closure in plant and monitors."""
    rows = []
    for meth in ("ekf2", "ekf1", "lkf", "lkf_star"):
        for case in ("null", "s0.05_null", "2.5", "5", "7.5", "10", "20", "50", "100"):
            d = load(f"J_{meth}_{case}")
            if d is None:
                continue
            row = dict(method=meth, case=case, amp=0.0 if "null" in case else float(case),
                       preload_slope=0.05 if case.startswith("s") else 0.0, runs=d[f"maxev_{PRIMARY}"].size)
            if "null" in case:
                r, lo, hi = rate_ci(d[f"maxev_{PRIMARY}"] > float(d["gamma_I"]))
                row.update(rate=r, rate_lo=lo, rate_hi=hi,
                           median_max_T=float(np.median(d[f"maxev_{PRIMARY}"])))
                if "nees_run" in d:
                    nr = d["nees_run"]
                    row.update(nees=float(nr.mean()), nees_se=float(nr.std(ddof=1) / np.sqrt(nr.size)))
            else:
                first = d[f"first_{PRIMARY}"]
                r, lo, hi = rate_ci(~np.isnan(first))
                row.update(rate=r, rate_lo=lo, rate_hi=hi,
                           delay_med=float(np.nanmedian(first)) if np.any(~np.isnan(first)) else np.nan)
                if "loc_med" in d and np.any(~np.isnan(d["loc_med"])):
                    med = d["loc_med"]
                    row.update(localized=float(np.mean(~np.isnan(med))),
                               loc_med=float(np.nanmedian(med)),
                               loc_q90=float(np.nanquantile(med, 0.9)),
                               within_cell=float(np.nanmean(d["loc_cell"])))
                    st = np.round(med[~np.isnan(med)] / STEP, 6)
                    row.update(frac_loc0=float(np.mean(st < 0.25)),
                               frac_loc_ge2=float(np.mean(st >= 1.75)))
            rows.append(row)
    write("mc_tangential.csv", rows)
    return rows


def pd_common_summary():
    """P_D at the common exact threshold, four monitors at rest, McNemar."""
    rows = []
    amps = sorted({float(meta(load(t), "amp")) for t in event_tasks() if t.startswith("A_ekf2_")})
    for a in amps:
        row = dict(amp=a)
        det, detI = {}, {}
        for meth in MONITORS4:
            d = load(f"A_{meth}_{a:g}")
            if d is None:
                continue
            det[meth] = d[f"maxev_{PRIMARY}"] > GAMMA_EXACT
            detI[meth] = d[f"maxev_{PRIMARY}"] > float(d["gamma_I"])
            r, lo, hi = rate_ci(det[meth])
            row[meth], row[meth + "_lo"], row[meth + "_hi"] = r, lo, hi
        for meth in ("ekf1", "lkf", "ukf"):
            if "ekf2" in det and meth in det:
                b, c, p = mcnemar_exact(det["ekf2"], det[meth])
                row[f"b_{meth}"], row[f"c_{meth}"], row[f"p_{meth}"] = b, c, p
        # the same paired comparison at the Bonferroni threshold 33.80
        for meth in ("ekf1", "lkf", "ukf"):
            if "ekf2" in detI and meth in detI:
                b, c, p = mcnemar_exact(detI["ekf2"], detI[meth])
                row[f"bI_{meth}"], row[f"cI_{meth}"], row[f"pI_{meth}"] = b, c, p
        rows.append(row)
    # event-free row (paired as well), for reference
    nrow = dict(amp=0.0)
    det = {}
    for meth in MONITORS4:
        d = load(f"A_{meth}_null")
        if d is None:
            return rows, nrow
        det[meth] = d[f"maxev_{PRIMARY}"] > GAMMA_EXACT
        r, lo, hi = rate_ci(det[meth])
        nrow[meth], nrow[meth + "_lo"], nrow[meth + "_hi"] = r, lo, hi
    for meth in ("ekf1", "lkf", "ukf"):
        b, c, p = mcnemar_exact(det["ekf2"], det[meth])
        nrow[f"b_{meth}"], nrow[f"c_{meth}"], nrow[f"p_{meth}"] = b, c, p
    write("mc_pd_common.csv", rows)
    return rows, nrow


def pd_thresholds_summary():
    """P_D at several thresholds for M=50 and M=150 at 5 and 7.5 N/m."""
    rows = []
    for meth in MONITORS4:
        dn = load(f"A_{meth}_null")
        if dn is None or load(f"A_{meth}_5") is None or load(f"A_{meth}_7.5") is None:
            continue
        for M in (50, 150):
            for g in GAMMA_SET:
                row = dict(method=meth, M=M, gamma=g)
                f, flo, fhi = rate_ci(dn[f"maxev_{M}"] > g)
                row.update(fa=f, fa_lo=flo, fa_hi=fhi)
                for a in (5.0, 7.5):
                    d = load(f"A_{meth}_{a:g}")
                    p, lo, hi = rate_ci(d[f"maxev_{M}"] > g)
                    row[f"pd{a:g}"], row[f"pd{a:g}_lo"], row[f"pd{a:g}_hi"] = p, lo, hi
                rows.append(row)
    write("mc_pd_thresholds.csv", rows)
    return rows


def loc_distribution_summary():
    """Run-wise median localization error in dictionary steps."""
    rows = []
    for tag in event_tasks():
        d = load(tag)
        if "loc_med" not in d or tag.startswith("B_"):
            continue
        med = d["loc_med"]
        ok = ~np.isnan(med)
        st = np.round(med[ok] / STEP, 6)
        row = dict(tag=tag, scenario=meta(d, "sc"), method=meta(d, "method"),
                   amp=float(meta(d, "amp")), runs=med.size, localized=int(ok.sum()))
        if ok.sum():
            for name, mask in (("0", st < 0.25), ("1", (st >= 0.25) & (st < 1.75)),
                               ("ge2", st >= 1.75)):
                r, lo, hi = rate_ci(mask)
                row[f"frac_{name}"], row[f"frac_{name}_lo"], row[f"frac_{name}_hi"] = r, lo, hi
            row["within_cell_mean"] = float(np.nanmean(d["loc_cell"]))
        rows.append(row)
    write("mc_loc_distribution.csv", rows)
    return rows


def loc_offdict_summary():
    """Off-dictionary and distributed loads: alarm-active estimates within one cell."""
    rows = []
    for meth in ("ekf2", "lkf"):
        for pat in ("quarter", "mid", "spread3", "spread5"):
            for a in (50, 100):
                d = load(f"B_{meth}_{pat}_{a}")
                if d is None:
                    continue
                cell, n = d["loc_cell"], d["loc_n"]
                ok = ~np.isnan(cell)
                lo, hi = boot_ci(cell, stat=np.mean)
                pooled = float(np.nansum(cell * n) / n[ok].sum()) if ok.any() else np.nan
                med = d["loc_med"]
                rows.append(dict(method=meth, pattern=pat, amp=float(a), runs=cell.size,
                                 localized=int(ok.sum()),
                                 within_cell_mean=float(np.nanmean(cell)), within_cell_lo=lo,
                                 within_cell_hi=hi, within_cell_pooled=pooled,
                                 median_error=float(np.nanmedian(med)),
                                 median_error_steps=float(np.nanmedian(med) / STEP)))
    write("mc_loc_offdict.csv", rows)
    return rows


def window_sweep_summary():
    """Window sweep at 5 N/m: conditional and unconditional delays."""
    rows = []
    for meth in MONITORS4:
        de, dn = load(f"A_{meth}_5"), load(f"A_{meth}_null")
        if de is None or dn is None:
            continue
        g = float(de["gamma_I"])
        for M in WINDOWS:
            f = de[f"first_{M}"]
            fu = np.where(np.isnan(f), np.inf, f)         # non-detection: > 5 s
            p, lo, hi = rate_ci(~np.isnan(f))
            fa, flo, fhi = rate_ci(dn[f"maxev_{M}"] > g)
            q50, q90 = np.quantile(fu, 0.5, method="inverted_cdf"), np.quantile(fu, 0.9, method="inverted_cdf")
            rows.append(dict(method=meth, M=M, amp=5.0, pd=p, pd_lo=lo, pd_hi=hi,
                             delay_med_cond=float(np.nanmedian(f)) if np.any(~np.isnan(f)) else np.nan,
                             delay_med_uncond=float(q50) if np.isfinite(q50) else np.nan,
                             delay_q90_uncond=float(q90) if np.isfinite(q90) else np.nan,
                             delay_med_uncond_str=f"{q50:.2f}" if np.isfinite(q50) else ">5",
                             delay_q90_uncond_str=f"{q90:.2f}" if np.isfinite(q90) else ">5",
                             fa_null=fa, fa_null_lo=flo, fa_null_hi=fhi))
    write("mc_window_sweep.csv", rows)
    return rows


def nominally_calibrated(tag, d):
    """Cases in which plant and monitor model agree and (A2) holds."""
    sc, meth = meta(d, "sc"), meta(d, "method")
    if sc in ("G", "I"):
        return False                                   # model mismatch
    if sc == "H":
        return float(meta(d, "bias")) == 0.0           # bias is a nuisance
    if sc == "F":
        if meth == "lkf":
            # The linear-output filter of the calibration grid is linearized at
            # rest and ignores the curvature, which the grid scales up to 30x;
            # it is not a nominally calibrated case, and all its F cases are
            # left out of the pool (the pool keeps the cases of the proposed and
            # first-order filters, as before these cases were added).
            return False
        return not (float(meta(d, "R")) == 1e-12 and float(meta(d, "qs")) == 30.0)
    if meth == "lkf" and float(meta(d, "slope", 0.0) or 0.0) != 0.0:
        return False                                   # linearized at the wrong point
    if sc == "A" and meth == "lkf_star":
        return False                                   # duplicate of A_lkf_null (same runs)
    return True


def pooled_summary(nrows):
    """Pooled event-free crossing rate over the nominally calibrated cases.

    Within one monitor every case has its own seed, so the runs are independent
    and the Clopper-Pearson interval applies.  Across monitors, the cases of the
    same scenario share their noise (common random numbers), so for the pool of
    all monitors the interval is a delta-method interval for a ratio estimator
    with clusters (seed key, run).
    """
    groups = defaultdict(lambda: [0, 0, []])
    clusters = defaultdict(lambda: np.zeros(2))
    for r in nrows:
        d = load(r["tag"])
        if not nominally_calibrated(r["tag"], d):
            continue
        mx = d[f"maxev_{PRIMARY}"]
        hit = mx > float(d["gamma_I"])
        k = int(np.sum(hit))
        for gname in ("all", f"method={r['method']}"):
            g = groups[gname]
            g[0] += k; g[1] += mx.size; g[2].append(r["tag"])
        key = str(d["seed_key"])
        for i, h in enumerate(hit):
            clusters[(key, i)] += (float(h), 1.0)
    rows = []
    for gname in sorted(groups, key=lambda s: (s != "all", s)):
        k, n, tags = groups[gname]
        if gname == "all":
            c = np.array(list(clusters.values()))
            U, R = c.shape[0], k / n
            se = np.sqrt(np.var(c[:, 0] - R * c[:, 1], ddof=1) * U) / n
            lo, hi = max(0.0, R - 1.96 * se), R + 1.96 * se
            kind = f"delta method over {U} clusters"
            if k == 0:
                lo, hi = cp_interval(0, U)
                kind = f"Clopper-Pearson over {U} clusters"
        else:
            lo, hi = cp_interval(k, n)
            kind = "Clopper-Pearson"
        rows.append(dict(group=gname, cases=len(tags), runs=n, crossings=k, rate=k / n,
                         rate_lo=lo, rate_hi=hi, interval=kind))
    write("mc_pooled_null.csv", rows)
    return rows, groups["all"][2]


def crn_check():
    """Archives sharing a seed key must share the plant and noise fingerprints."""
    groups = defaultdict(list)
    for p in sorted(MC.glob("*.npz")):
        if p.stem.startswith(("ref_", "long_")):
            continue
        d = load(p.stem)
        if "seed_key" in d:
            groups[str(d["seed_key"])].append(p.stem)
    bad, shared = [], 0
    for key, tags in groups.items():
        if len(tags) < 2:
            continue
        shared += 1
        d0 = load(tags[0])
        for t in tags[1:]:
            d = load(t)
            if not (np.array_equal(d0["fp_x"], d["fp_x"]) and np.array_equal(d0["fp_v"], d["fp_v"])):
                bad.append((tags[0], t))
    seeds = defaultdict(set)
    for key, tags in groups.items():
        seeds[int(load(tags[0])["seed"])].add(key)
    collide = [v for v in seeds.values() if len(v) > 1]
    return len(groups), shared, bad, collide


def main():
    global STEP
    STEP = eg.Bench().dx / 2.0
    reference = ref.interval_maxima(PRIMARY, 250, m=10)
    reference9 = ref.interval_maxima(PRIMARY, 250, m=9)
    say(f"WHITE-INNOVATION REFERENCE (M=50, 250 looks, {reference.size} intervals, seed "
        f"{ref.SEED}): 95% quantile {np.quantile(reference, 0.95):.3f} (m=10), "
        f"{np.quantile(reference9, 0.95):.3f} (m=9); crossing rate at 33.80: "
        f"{np.mean(reference > 33.7957609):.4f}; median {np.median(reference):.2f}")
    ng, shared, bad, collide = crn_check()
    say(f"COMMON RANDOM NUMBERS: {ng} seed keys, {shared} shared by several monitors; "
        f"fingerprint mismatches: {len(bad)} {bad[:5]}; seed collisions: {collide}")

    nrows, thr = null_summary(reference, reference9)
    say("NULL RUNS (interval false-alarm probability at the Bonferroni threshold, M=50)")
    for r in nrows:
        extra = ""
        for key in ("fa_raw", "fa_proj", "nees", "nees_se", "max_abs_mean_innov", "ks_p"):
            if key in r:
                extra += f" {key}={r[key]:.4g}"
        say(f"   {r['tag']:28s} FA {r['fa_interval']:.3f} [{r['fa_lo']:.3f},{r['fa_hi']:.3f}] "
            f"median max T {r['median_max_T']:.1f} matched thr {r['matched_threshold']:.1f} "
            f"FA@29.62 {r['fa_exact']:.3f}{extra}")
    drows = detection_summary(thr)
    say("EVENT RUNS (P_D at the Bonferroni threshold, at the matched 5% threshold, delay [s])")
    for r in drows:
        say(f"   {r['tag']:28s} P_D {r['pd']:.3f} [{r['pd_lo']:.3f},{r['pd_hi']:.3f}] matched {r['pd_matched_fa']:.3f} "
            f"delay {r['delay_med']:.2f} ({r['delay_q10']:.2f}-{r['delay_q90']:.2f}) | "
            + " ".join(f"M{M}:{r[f'pd_M{M}']:.2f}/{r[f'delay_M{M}']:.2f}" for M in WINDOWS))
    lrows = localization_summary()
    say("LOCALIZATION (run-wise median error, bootstrap CI of its median)")
    for r in lrows:
        say(f"   {r['tag']:28s} localized {r['localized']:.2f} median {r['median_error']:.1f} m "
            f"[{r['median_lo']:.1f},{r['median_hi']:.1f}] q90 {r['q90_error']:.1f} m "
            f"within cell {r['within_cell']:.2f} final {r['final_error_median']:.1f} m")
    roc_summary()
    trows = track_summary()
    say("SURROGATE AGAINST THE RUNNING FILTER (numbers quoted with mc_track.csv)")
    for amp, o in track_numbers(trows).items():
        say(f"   {amp:g} N/m: " + " ".join(f"{k}={v:.4g}" for k, v in o.items()))
    fa_preload_summary()
    pd_preload_summary(thr)
    projected_summary()
    mismatch_summary()
    tangential_summary()
    prow, pnull = pd_common_summary()
    say("COMMON EXACT THRESHOLD 29.62 (P_D, McNemar exact p, proposed vs other)")
    for r in [pnull] + prow:
        say(f"   amp {r['amp']:6g}: " + " ".join(f"{m_} {r.get(m_, np.nan):.3f}" for m_ in MONITORS4)
            + " | " + " ".join(f"p_{m_}={r.get('p_' + m_, np.nan):.3g} (b={r.get('b_' + m_)},c={r.get('c_' + m_)})"
                               for m_ in ("ekf1", "lkf", "ukf"))
            + " | at 33.80: " + " ".join(f"p_{m_}={r.get('pI_' + m_, np.nan):.3g} (b={r.get('bI_' + m_)},c={r.get('cI_' + m_)})"
                                          for m_ in ("ekf1", "lkf", "ukf")))
    pd_thresholds_summary()
    loc_distribution_summary()
    loc_offdict_summary()
    window_sweep_summary()
    prows, included = pooled_summary(nrows)
    say("POOLED EVENT-FREE CROSSING RATE (nominally calibrated cases)")
    for r in prows:
        say(f"   {r['group']:20s} cases {r['cases']:3d} runs {r['runs']:6d} rate {r['rate']:.4f} "
            f"[{r['rate_lo']:.4f},{r['rate_hi']:.4f}]")
    say("   included: " + " ".join(included))
    say("CSV written: " + ", ".join(WRITTEN))
    say("Other Monte Carlo CSVs, written by long_event_study.py (log data/mc/long_event.log): "
        "long_event_mc.csv" + ("" if (DATA / "long_event_mc.csv").exists() else " (not yet run)"))
    (MC / "summary.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
