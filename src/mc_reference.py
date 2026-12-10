"""White-innovation reference for interval maxima of the windowed statistic.

For white Gaussian innovations the whitened statistic of window M is
T_k = M |mean of the last M whitened innovations|^2, so the maximum of T_k over
an interval of ``looks`` consecutive windows can be simulated exactly from
i.i.d. standard normal vectors of dimension m.  ``interval_maxima`` returns
``n`` such maxima, simulated with a fixed seed and cached in ../data/mc/, and
optionally the maxima over the first ``p`` looks of the same intervals
(``prefixes``).  The 95% quantile is the exact (non-Bonferroni) interval
threshold; for m = 10, M = 50 and 250 looks it is 29.62.

Used by mc_summary.py and long_event_mc.py.  It writes no CSV file: the maxima
are cached in ../data/mc/ref_m<m>_M<M>_L<looks>_n<n>_s<seed>.npz and reused
when present.  Run on its own, it prints the exact thresholds.  The draws are
split into 64 blocks with their own seeds, so the result does not depend on the
number of worker processes (MC_WORKERS, default 12).
"""
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")          # one BLAS thread per process

from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "mc"
SEED = 20261115


def _batch(args):
    M, looks, m, count, seed, prefixes = args
    rng = np.random.default_rng(seed)
    out = [np.empty(count) for _ in prefixes]
    step = max(1, int(4e6 // ((looks + M) * m)))       # about 32 MB per block
    for s0 in range(0, count, step):
        b = min(step, count - s0)
        z = rng.standard_normal((b, looks + M - 1, m))
        c = np.cumsum(z, axis=1)
        c = np.concatenate([np.zeros((b, 1, m)), c], axis=1)
        w = c[:, M:, :] - c[:, :-M, :]                  # (b, looks, m) window sums
        T = np.einsum("rkj,rkj->rk", w, w) / M
        for o, p in zip(out, prefixes):
            o[s0:s0 + b] = T[:, :p].max(axis=1)
    return out


def interval_maxima(M, looks, m=10, n=200_000, prefixes=None, seed=SEED, workers=None,
                    cache=True):
    """Maxima of T_k over ``looks`` windows for white innovations (fixed seed).

    Returns an array of shape (n,), or a list of arrays when ``prefixes`` (a
    tuple of look counts, each at most ``looks``) is given.
    """
    prefixes_ = tuple(prefixes) if prefixes is not None else (looks,)
    path = OUT / f"ref_m{m}_M{M}_L{looks}_n{n}_s{seed}.npz"
    if cache and path.exists():
        d = np.load(path)
        res = [d[f"p{p}"] for p in prefixes_]
        if all(r.size == n for r in res):
            return res if prefixes is not None else res[0]
    nb = 64
    counts = [n // nb + (1 if i < n % nb else 0) for i in range(nb)]
    seeds = np.random.SeedSequence([seed, m, M, looks]).spawn(nb)
    args = [(M, looks, m, c, s, prefixes_) for c, s in zip(counts, seeds)]
    workers = int(os.environ.get("MC_WORKERS", "12")) if workers is None else workers
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_batch, args)
    else:
        parts = [_batch(a) for a in args]
    res = [np.concatenate([p[i] for p in parts]) for i in range(len(prefixes_))]
    if cache:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f"p{p}": r for p, r in zip(prefixes_, res)})
    return res if prefixes is not None else res[0]


def exact_threshold(M, looks, m=10, alpha=0.05, **kw):
    """Exact interval threshold for white innovations (simulated quantile)."""
    return float(np.quantile(interval_maxima(M, looks, m=m, **kw), 1.0 - alpha))


if __name__ == "__main__":
    for m_, M_, L_ in ((10, 50, 250), (9, 50, 250)):
        mx = interval_maxima(M_, L_, m=m_)
        print(f"m={m_} M={M_} looks={L_}: 95% quantile {np.quantile(mx, 0.95):.3f} "
              f"({mx.size} intervals)")
