"""Detection geometry at rest and under a static preload (operating-point figure
of the detection-geometry subsection).

Collocated channels (fibre on the neutral axis, ell_j = alpha_j g_j) are
compared with fibre-offset channels, whose linear row picks up the bending
strain r u'' and is therefore no longer parallel to the gauge row that carries
the quadratic term (cable_model.fibre_offset_sensitivity).  Two offsets are
reported: 2 cm, a value compatible with a fibre unit inside an armoured cable,
and 50 cm, a stress level used to make the rotation of the blind subspace
visible.  The preload is the sinusoidal static load used throughout, scaled to
a maximum gauge slope of 0.10.

Output ../data/opdetect_nc.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"

import cable_model as cm  # noqa: E402
import engine as eg       # noqa: E402

SLOPE = 0.10


def detect_map(b, C):
    P = solve_discrete_are(b.A.T, C.T, b.Qx, b.R)
    S = C @ P @ C.T + b.R
    K = np.linalg.solve(S, C @ P).T
    F = b.A @ (np.eye(b.n) - K @ C)
    G = C @ np.linalg.solve(np.eye(b.n) - F, b.Bd)
    return np.einsum("jp,jk,kp->p", G, np.linalg.inv(S), G)


def kernel(X, tol=1e-10):
    _, s, Vt = np.linalg.svd(X)
    return Vt[int(np.sum(s > tol * s.max())):].T


def angle(K1, K2):
    Q1, _ = np.linalg.qr(K1)
    Q2, _ = np.linalg.qr(K2)
    return float(np.degrees(np.arccos(np.clip(np.linalg.svd(Q1.T @ Q2, compute_uv=False).min(), -1, 1))))


def main():
    base = eg.Bench()
    shape = np.sin(np.pi * (np.arange(base.N) + 1) / (base.N + 1))
    xu = base.equilibrium(shape)
    xs = (SLOPE / np.abs(base.G @ xu[:base.N]).max()) * xu
    Gam = np.linalg.solve(np.eye(base.n) - base.A, base.Bd)
    out = {}
    for label, r_off in (("colloc", 0.0), ("r2cm", 0.02), ("r50cm", 0.5)):
        b = eg.Bench(ell=cm.fibre_offset_sensitivity(base.model, r_off))
        C0, Cs = b.C_at(np.zeros(b.n)), b.C_at(xs)
        D0, Ds = detect_map(b, C0), detect_map(b, Cs)
        ang = angle(kernel(C0 @ Gam), kernel(Cs @ Gam))
        out[label] = (D0, Ds)
        print("%-7s offset %.2f m: preload slope %.2f -> detectability ratio in [%.2f, %.2f], "
              "largest principal angle of the blind subspace %.3g deg, argmin D %.0f m -> %.0f m"
              % (label, r_off, SLOPE, (Ds / D0).min(), (Ds / D0).max(), ang,
                 b.xgrid[np.argmin(D0)], b.xgrid[np.argmin(Ds)]))
    with open(DATA / "opdetect_nc.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["x", "Drest", "Dload", "Drest_nc", "Dload_nc"])
        (a0, a1), (n0, n1) = out["colloc"], out["r50cm"]
        for p in range(base.N):
            w.writerow(["%.4f" % base.xgrid[p], "%.6e" % (a0[p] / a0.max()), "%.6e" % (a1[p] / a0.max()),
                        "%.6e" % (n0[p] / n0.max()), "%.6e" % (n1[p] / n0.max())])


if __name__ == "__main__":
    main()
