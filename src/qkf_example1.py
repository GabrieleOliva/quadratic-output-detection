"""QKF on Example 1 of the paper (non-aligned curvature, Example 1).

    x+ = diag(0.5, 0.95) x + w,  Sigma_w = I,   y = x1 + (q/2) x2^2 + omega,  R = 1,

q = 0.05 and 0.1, 20 000 chains of 3000 steps, burn-in 400, single-window
false-alarm rate at the chi2_1 quantile 1 - 0.005, windows M = 1, 10, 50, 200
(the settings of nonaligned_example.py, which is imported).

The QKF state is Z = [x1, x2, x1^2, x1 x2, x2^2] (5 entries); the measurement is
y = [1, 0, 0, 0, q/2] Z + omega.  The QKF is the class of qkf.py applied to a
two-state model object.  Monitors run in the same loop on the same plant and
noise (the random draws are those of nonaligned_example.run with seed 5, so the
plant is the one behind the paper's table):

  ekf2    replica of the paper's proposed filter, Sigma_M = S/M (reproduces the
          'ekf2' column of nonaligned_example.csv to the last digit: CRN check)
  qkf     QKF with PSD projection of the implied covariance, Sigma_M = S_k/M
          (S_k the QKF innovation variance)
  qkf_np  QKF without projection

Also reported: NEES of the state prediction (expected 2), mean of the
normalized innovation, its autocorrelation at lags 1, 10, 50, the projection
frequency and the smallest eigenvalue of the correlation-normalized P^Z.

Usage: python src/qkf_example1.py [q ...]     (default: 0.05 0.1, in parallel)
Options: --chains, --steps (trial runs, run in one process; the defaults are the
settings of nonaligned_example.py), --data-dir (default ../data).

Outputs (data/):
    qkf_example1_q<q>.json      full results for each q
    qkf_example1.csv            single-window false-alarm rates (written when both
                                q are run): uncorrected, test only, 2nd order with
                                S/M and with full Sigma_M, QKF with and without
                                projection, replica of the 2nd-order column
    qkf_example1_diagnostics.csv  NEES, innovation mean, variance and
                                autocorrelation, projection frequency
Runtime: about 2 minutes on 2 cores.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import csv
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nonaligned_example as ne   # noqa: E402  (constants, frozen(), the paper's settings)
import qkf as qm                  # noqa: E402

OUT = HERE.parent / "data"
LAGS = (1, 10, 50)


class Window:
    """Sliding-window sums exactly as in nonaligned_example.run."""

    def __init__(self, chains):
        self.Wmax = max(ne.WINDOWS)
        self.ring = np.zeros((chains, self.Wmax))
        self.sums = {M: np.zeros(chains) for M in ne.WINDOWS}
        self.exc = {M: 0 for M in ne.WINDOWS}
        self.looks = 0

    def push(self, k, et, S, count, gam):
        sl = k % self.Wmax
        old = self.ring[:, sl].copy()
        self.ring[:, sl] = et
        for M in ne.WINDOWS:
            self.sums[M] += et - ((self.ring[:, (k - M) % self.Wmax] if M < self.Wmax else old)
                                  if k >= M else 0.0)
        if count:
            for M in ne.WINDOWS:
                stat = (self.sums[M] / M) ** 2 / (S / M)
                self.exc[M] += int(np.sum((stat > gam) | ~np.isfinite(stat)))
            self.looks += et.shape[0]


class Stats:
    def __init__(self, chains):
        self.nees = 0.0
        self.nees_list = np.zeros(chains)
        self.nmean = 0.0
        self.nsq = 0.0
        self.cnt = 0
        self.hist = np.zeros((chains, max(LAGS) + 1))
        self.lag = {r: 0.0 for r in LAGS}
        self.lagcnt = 0

    def push(self, k, nees_r, nu, count):
        self.hist[:, k % self.hist.shape[1]] = nu
        if not count:
            return
        self.nees_list += nees_r
        self.nmean += float(np.mean(nu))
        self.nsq += float(np.mean(nu ** 2))
        self.cnt += 1
        for r in LAGS:
            self.lag[r] += float(np.mean(nu * self.hist[:, (k - r) % self.hist.shape[1]]))
        self.lagcnt += 1

    def result(self):
        nr = self.nees_list / max(self.cnt, 1)
        fin = np.isfinite(nr)
        m = self.nmean / self.cnt
        var = self.nsq / self.cnt - m ** 2
        return dict(nees_mean=float(np.mean(nr[fin])), nees_median=float(np.median(nr[fin])),
                    nees_nonfinite=int((~fin).sum()), nees_gt_20=int(np.sum(~fin | (nr > 20))),
                    innov_mean_sd=float(m), innov_var=float(var),
                    autocorr={r: float((self.lag[r] / self.lagcnt - m ** 2) / var) for r in LAGS})


def two_state_model(q):
    a = np.array([ne.A1, ne.A2])
    return SimpleNamespace(A=np.diag(a), Qx=ne.SW * np.eye(2), n=2, N=2, m=1, kap=1.0,
                           ell=np.array([[1.0, 0.0]]), G=np.array([[0.0, 1.0]]), qs=q,
                           R=np.array([[ne.R]]))


def run(q, seed=5, d=0.0):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    CH = ne.CHAINS
    a = np.array([ne.A1, ne.A2])
    P_s, S_s, K_s, Xi, beta_s, gq = ne.frozen(q)
    gam = chi2.ppf(1 - ne.ALPHA, 1)
    # identical draws to nonaligned_example.run
    x = rng.standard_normal((CH, 2)) * np.sqrt(ne.SW / (1 - a ** 2))
    xh = x + rng.standard_normal((CH, 2)) @ np.linalg.cholesky(P_s).T
    Pp = np.broadcast_to(P_s, (CH, 2, 2)).copy()
    mdl = two_state_model(q)
    filt = {"qkf": qm.QKF(mdl, project=True), "qkf_np": qm.QKF(mdl, project=False)}
    Zp, PZ = {}, {}
    for name, f in filt.items():
        Zp[name], PZ[name] = f.init_from_gaussian(xh, P_s)      # predicted Z[0|-1]
    win = {k: Window(CH) for k in ("ekf2", "qkf", "qkf_np")}
    st = {k: Stats(CH) for k in ("ekf2", "qkf", "qkf_np")}
    psd_min = {k: np.inf for k in filt}
    for k in range(ne.STEPS):
        count = k >= ne.BURN
        y = x[:, 0] + 0.5 * q * x[:, 1] ** 2 + rng.standard_normal(CH) * np.sqrt(ne.R)
        # ---- proposed filter (replica of nonaligned_example.run, 'ekf2')
        H = np.stack([np.ones(CH), q * xh[:, 1]], axis=1)
        beta = 0.5 * q * Pp[:, 1, 1]
        e = y - (xh[:, 0] + 0.5 * q * xh[:, 1] ** 2)
        PH = np.einsum("rij,rj->ri", Pp, H)
        S = np.einsum("ri,ri->r", H, PH) + ne.R
        K = PH / S[:, None]
        et = e - beta
        err = x - xh
        nees = np.einsum("ri,ri->r", err, np.linalg.solve(Pp, err[..., None])[..., 0])
        st["ekf2"].push(k, nees, et / np.sqrt(S), count)
        win["ekf2"].push(k, et, S, count, gam)
        xf = xh + K * et[:, None]
        Pf = Pp - np.einsum("ri,rj->rij", K, PH)
        # ---- QKF variants
        for name, f in filt.items():
            Z, P = Zp[name], PZ[name]
            fin = np.all(np.isfinite(P), axis=(1, 2))
            if count and k % 50 == 0:
                with np.errstate(all="ignore"):
                    dg = np.sqrt(np.einsum("rii->ri", P[fin]))
                    Cn = P[fin] / (dg[:, :, None] * dg[:, None, :])
                    ok = np.all(np.isfinite(Cn), axis=(1, 2))
                    if ok.any():
                        psd_min[name] = min(psd_min[name], float(np.linalg.eigvalsh(Cn[ok])[:, 0].min()))
            err = x - Z[:, :2]
            Pxx = np.where(fin[:, None, None], P[:, :2, :2], np.eye(2)[None])
            with np.errstate(all="ignore"):
                nees_q = np.einsum("ri,ri->r", err, np.linalg.solve(Pxx, err[..., None])[..., 0])
            nees_q = np.where(fin, nees_q, np.inf)
            Zf, Pfz, eq, Sq, _ = f.update(Z, P, y[:, None])
            eq, Sq = eq[:, 0], Sq[:, 0, 0]
            with np.errstate(all="ignore"):
                st[name].push(k, nees_q, eq / np.sqrt(Sq), count)
                win[name].push(k, eq, Sq, count, gam)
            Zp[name], PZ[name] = f.predict(Zf, Pfz)
        # ---- plant
        x = x * a + rng.standard_normal((CH, 2)) * np.sqrt(ne.SW)
        x[:, 0] += d
        xh = xf * a
        Pp = np.einsum("i,rij,j->rij", a, Pf, a) + ne.SW * np.eye(2)[None]
    res = dict(q=q, seed=seed, chains=CH, steps=ne.STEPS, burn=ne.BURN, alpha=ne.ALPHA,
               theta=float(np.sqrt(gq / S_s)), beta_over_sqrtS=float(beta_s / np.sqrt(S_s)),
               elapsed_s=time.time() - t0)
    for name in win:
        res[name] = dict(fa={M: win[name].exc[M] / win[name].looks for M in ne.WINDOWS},
                         **st[name].result())
        if name in filt:
            res[name].update(proj_frac=filt[name].n_proj / max(filt[name].n_upd, 1),
                             psd_min_corr=psd_min[name])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"qkf_example1_q{q:g}.json").write_text(json.dumps(res, indent=2))
    return res


def table(results):
    ref = {}
    with open(HERE.parent / "data" / "nonaligned_example.csv") as fh:
        for r in csv.DictReader(fh):
            ref[(float(r["q"]), int(r["M"]))] = r
    hdr1 = ["q", "M", "uncorrected", "test_only", "second_order_S_over_M",
            "second_order_full_Sigma_M", "qkf_Sk_over_M", "qkf_no_projection_Sk_over_M",
            "ekf2_replica"]
    rows1 = []
    for res in results:
        q = res["q"]
        for M in ne.WINDOWS:
            r = ref[(q, M)]
            rows1.append([f"{q:g}", M, f"{float(r['fa_raw']):.4f}", f"{float(r['fa_ekf1']):.4f}",
                          f"{float(r['fa_ekf2']):.4f}", f"{float(r['fa_ekf2_full']):.4f}",
                          f"{res['qkf']['fa'][M]:.4f}", f"{res['qkf_np']['fa'][M]:.4f}",
                          f"{res['ekf2']['fa'][M]:.4f}"])
    hdr2 = ["q", "monitor", "nees_mean", "nees_median", "chains_nees_gt_20", "mean_nu",
            "var_nu", "rho_1", "rho_10", "rho_50", "proj_frac", "min_eig_corr_PZ"]
    rows2 = []
    for res in results:
        for name in ("ekf2", "qkf", "qkf_np"):
            s = res[name]
            rows2.append([f"{res['q']:g}", name, f"{s['nees_mean']:.3f}", f"{s['nees_median']:.3f}",
                          s['nees_gt_20'], f"{s['innov_mean_sd']:.4f}", f"{s['innov_var']:.3f}",
                          f"{s['autocorr'][1]:.3f}", f"{s['autocorr'][10]:.3f}",
                          f"{s['autocorr'][50]:.3f}",
                          f"{s.get('proj_frac', float('nan')):.3f}",
                          f"{s.get('psd_min_corr', float('nan')):.2e}"])
    for name, hdr, rows in (("qkf_example1.csv", hdr1, rows1),
                            ("qkf_example1_diagnostics.csv", hdr2, rows2)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(hdr)
            w.writerows(rows)
        print(name)
        for r in rows:
            print("  " + ", ".join(map(str, r)))


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("q", nargs="*", type=float, default=[0.05, 0.1])
    ap.add_argument("--chains", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.data_dir is not None:
        OUT = args.data_dir.resolve()
    qs = args.q
    if args.chains or args.steps:                       # trial run, single process
        ne.CHAINS = args.chains or ne.CHAINS
        ne.STEPS = args.steps or ne.STEPS
        ne.BURN = min(ne.BURN, ne.STEPS // 5)
        results = [run(q) for q in qs]
    else:
        with get_context("spawn").Pool(len(qs)) as pool:
            results = pool.map(run, qs)
    for r in results:
        print(f"q={r['q']}: {r['elapsed_s']:.0f} s")
    if len(results) == 2:
        table(results)


if __name__ == "__main__":
    main()
