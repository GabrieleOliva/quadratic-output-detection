"""Main study for the cable benchmark.

Illustrative run and frozen-gain maps of the numerical study:

  * one realization of a 100 N/m, five-second event at node index 13
    (0-based; node 14 of the paper, 341 m), monitored by the EKF with
    second-order measurement prediction and the windowed test (M = 50, one
    second); the run also exercises the localizer, whose signatures are
    propagated through the running filter (engine.py): space-time response
    (dynamics.csv), windowed statistic (detection.csv), localization estimates
    (localization.csv);
  * the frozen-gain detectability of the nodal dictionary, at the five-second
    horizon and at steady state (detectability.csv, with the channel positions
    in channels.csv), and the steady growth of E[T_k] with M (growth.csv, not
    used by the paper);
  * the steady single-point vulnerability J/D of the attacker section
    (vulnerability.csv).

Monte Carlo statistics (calibration, detection probability, delay,
localization, comparison with other monitors) are produced by
mc_campaign.py and mc_summary.py.

Outputs (in ../data/): dynamics.csv, detection.csv, localization.csv,
detectability.csv, channels.csv, growth.csv, vulnerability.csv; the numbers
quoted in the text are printed.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.stats import chi2, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"

import engine as eg  # noqa: E402

M = 50
NODE = 13
AMP = 100.0
T_ON, T_OFF, STEPS = 5.0, 10.0, 750


def frozen(b):
    C = b.C_at(np.zeros(b.n))
    P = solve_discrete_are(b.A.T, C.T, b.Qx, b.R)
    S = C @ P @ C.T + b.R
    K = np.linalg.solve(S, C @ P).T
    F = b.A @ (np.eye(b.n) - K @ C)
    return C, P, S, K, F


def main():
    b = eg.Bench()
    N, m, dt, dx = b.N, b.m, b.dt, b.dx
    x_true = b.xgrid[NODE]
    gamma_I = chi2.ppf(1 - 0.05 / 250, m)
    pos, D = eg.dictionary(b)

    # ------------------------------------------------ illustrative realization
    scen = eg.Scenario(steps=STEPS, t_on=T_ON, t_off=T_OFF,
                       pattern=eg.point_pattern(b, x_true), amp=AMP, position=x_true)
    mon = eg.Monitor("ekf2", windows=(M,), primary=M, gamma_alarm=gamma_I,
                     gamma_pre=chi2.ppf(0.90, m), dict_pos=pos, dict_pat=D, history=True)
    r = eg.simulate(b, scen, mon, runs=1, seed=3)
    t = np.arange(STEPS) * dt
    T = r["hi_T"]
    ev = (t >= T_ON) & (t < T_OFF)
    alarms = np.flatnonzero(ev & (T > gamma_I))
    first_alarm = t[alarms[0]] - T_ON if alarms.size else np.nan
    slopes = r["hi_u"][ev] @ b.G.T
    jn = int(np.argmin(np.abs(b.xgrid[b.model["channel_indices"]] - x_true)))
    ratio = np.abs(slopes) / (2 * np.abs(b.model["ALPHA"])[None, :])
    xhat = r["hi_xhat"]
    loc = ~np.isnan(xhat)
    err = np.abs(xhat[loc] - x_true)
    print("ILLUSTRATIVE EVENT: %.0f N/m at %.0f m between %.0f and %.0f s (resultant %.2f kN)"
          % (AMP, x_true, T_ON, T_OFF, AMP * dx / 1e3))
    print("   threshold %.2f; first alarm %.2f s after onset; max T during event %.0f; "
          "max T before event %.1f" % (gamma_I, first_alarm, T[ev].max(), T[(t < T_ON) & (t >= M * dt)].max()))
    print("   max gauge slope %.4f; quadratic/linear reading ratio at the nearest channel %.0f%%, "
          "median over channels %.1f%%" % (np.abs(slopes).max(), 100 * ratio[:, jn].max(),
                                           100 * np.median(ratio.max(axis=0))))
    print("   localization: %d alarm-active samples, median error %.1f m, %.0f%% within one cell (%.1f m)"
          % (loc.sum(), np.median(err), 100 * np.mean(err <= dx + 1e-9), dx))

    with open(DATA / "dynamics.csv", "w") as fo:
        fo.write("xi,t,u\n")
        for k in range(0, STEPS, 5):
            for xi, u in zip(b.xgrid, r["hi_u"][k]):
                fo.write("%.2f,%.4f,%.5f\n" % (xi, t[k], u))
    np.savetxt(DATA / "detection.csv", np.column_stack([t, T]), delimiter=",",
               header="t,T", comments="")
    np.savetxt(DATA / "localization.csv", np.column_stack([t[loc], xhat[loc]]),
               delimiter=",", header="t,xhat", comments="")

    # ------------------------------------------------ frozen-gain maps
    C, P, S, K, F = frozen(b)
    Sinv = np.linalg.inv(S)
    ImF = np.linalg.inv(np.eye(b.n) - F)
    MU_ss = C @ ImF @ b.Bd
    D_ss = np.einsum("jp,jk,kp->p", MU_ss, Sinv, MU_ss)
    k_end = int(round((T_OFF - T_ON) / dt))
    MU = np.zeros((m, N))
    Fi = np.linalg.matrix_power(F, k_end - M + 1)
    for _ in range(k_end - M + 1, k_end + 1):
        MU += C @ (np.eye(b.n) - Fi) @ ImF @ b.Bd
        Fi = F @ Fi
    MU /= M
    D5 = np.einsum("jp,jk,kp->p", MU, Sinv, MU)
    rhoF = max(abs(np.linalg.eigvals(F)))
    rhoA = max(abs(np.linalg.eigvals(b.A)))
    static = np.linalg.solve(np.eye(b.n) - b.A, b.Bd[:, NODE])
    at5 = (np.eye(b.n) - np.linalg.matrix_power(b.A, k_end)) @ static
    print("FROZEN FILTER: rho(A)=%.6f (tau %.1f s), rho(F)=%.6f (tau %.1f s)"
          % (rhoA, -dt / np.log(rhoA), rhoF, -dt / np.log(rhoF)))
    print("   at 5 s: signature %.1f%% and displacement %.1f%% of steady state at node %d"
          % (100 * np.linalg.norm(MU[:, NODE]) / np.linalg.norm(MU_ss[:, NODE]),
             100 * np.linalg.norm(at5[:N]) / np.linalg.norm(static[:N]), NODE))
    print("   Spearman(D_5s, D_ss) over the 40 nodes = %.3f; D_5s min at %.0f m, max at %.0f m"
          % (spearmanr(D5, D_ss).statistic, b.xgrid[np.argmin(D5)], b.xgrid[np.argmax(D5)]))
    np.savetxt(DATA / "detectability.csv",
               np.column_stack([b.xgrid, D5 / D5.max(), D_ss / D_ss.max()]),
               delimiter=",", header="x,D,Dss", comments="")
    np.savetxt(DATA / "channels.csv", (b.model["channel_indices"] + 1) * dx,
               delimiter=",", header="x", comments="")
    p_hi, p_lo = int(np.argmax(D_ss)), int(np.argmin(D_ss))
    Mv = np.arange(1, 60)
    a2 = 1.0 / D_ss[p_hi]
    np.savetxt(DATA / "growth.csv",
               np.column_stack([Mv, m + Mv * D_ss[p_hi] * a2, m + Mv * D_ss[p_lo] * a2]),
               delimiter=",", header="M,hi,lo", comments="")

    # ------------------------------------------------ vulnerability
    Gol = np.linalg.solve(np.eye(b.n) - b.A, b.Bd)[:N]
    J = np.sum(Gol**2, axis=0)
    ratio_v = J / D_ss
    p_star = int(np.argmax(ratio_v))
    print("VULNERABILITY: peak J/D at %.0f m, %.1f times the median; second-highest at %.0f m"
          % (b.xgrid[p_star], ratio_v[p_star] / np.median(ratio_v),
             b.xgrid[np.argsort(ratio_v)[-2]]))
    np.savetxt(DATA / "vulnerability.csv",
               np.column_stack([b.xgrid, D_ss / D_ss.max(), J / J.max(), ratio_v / ratio_v.max()]),
               delimiter=",", header="x,D,J,ratio", comments="")


if __name__ == "__main__":
    main()
