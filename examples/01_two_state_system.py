"""A two-state system of your own: filter, windowed test and detection.

The plant is Example 1 of the paper,

    x+ = diag(0.5, 0.95) x + w + e1 d,     y = x1 + (q/2) x2^2 + omega,

with Sigma_w = I and R = 1; a persistent step d = 1 acts on x1 from sample 1000.
Replace A, Bd, C, Q, Sigma_w and R with your own model.

Run:  python examples/01_two_state_system.py
"""
import numpy as np

import qod

STEPS, ONSET, M = 2000, 1000, 50


def build(q):
    return qod.QuadraticOutputSystem(
        A=np.diag([0.5, 0.95]), Bd=[[1.0], [0.0]], C=[[1.0, 0.0]],
        Q=[np.diag([0.0, q])], Sigma_w=np.eye(2), R=[[1.0]], B=np.eye(2))


def report(q, seeds=20):
    system = build(q)
    system.check_assumptions()                       # warns if (A1), (A3) or (A5) fail
    ss = qod.steady_state(system)                    # frozen gain, (A3)-(A4)
    dg = qod.centring_diagnostics(ss)
    gamma = qod.bonferroni_threshold(system.m, looks=ONSET, alpha=0.05)
    D = qod.detectability(qod.signature_matrix(ss), ss.S)[0]   # Proposition 4
    pd = qod.detection_probability(M * D, system.m, gamma)
    print(f"q = {q}:  beta/sqrt(S) = {dg['beta_ratio'][0]:.3f}, theta = {dg['theta_max']:.3f}, "
          f"Xi = {ss.Xi[0, 0]:.2f}")
    print(f"   threshold {gamma:.2f} (Bonferroni over {ONSET} looks, 5%); steady noncentrality "
          f"of a unit step over M = {M}: {M * D:.1f} -> P(T > gamma) = {pd:.3f} per window")
    false_alarm, delays = 0, []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        _, Y = qod.simulate(system, STEPS, rng,
                            disturbance=lambda k: [1.0 if k >= ONSET else 0.0])
        res = qod.run_monitor(system, Y, window=M, threshold=gamma, steady=ss)
        a = res.alarms
        false_alarm += bool(np.any(a < ONSET))
        after = a[a >= ONSET]
        delays.append(after[0] - ONSET if after.size else np.nan)
    print(f"   {seeds} runs: event-free interval with a false alarm in {false_alarm}/{seeds}; "
          f"median detection delay {np.nanmedian(delays):.0f} samples")


if __name__ == "__main__":
    report(0.02)    # small curvature: the chi-square calibration holds
    report(0.10)    # Example 1 of the paper: the quadratic part is strongly correlated
    print("At q = 0.10 the white-innovation threshold is not reliable (Example 1 and Remark 3 "
          "of the paper):\ncalibrate gamma on event-free data or use the full window covariance.")
    # empirical calibration: 95% quantile of the maxima of T_k over event-free intervals of
    # ONSET samples (simulated here; with a real plant, pass records=[...] of quiet data)
    system = build(0.10)
    gamma_emp = qod.calibrate_threshold(system, window=M, alpha=0.05, runs=200, steps=ONSET,
                                        rng=123)
    print(f"q = 0.1: empirical threshold {gamma_emp:.1f} from 200 event-free intervals "
          f"(Bonferroni {qod.bonferroni_threshold(1, ONSET, 0.05):.1f})")
