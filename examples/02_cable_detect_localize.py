"""Cable benchmark: detect and localize a transverse load.

A 100 N/m load acts on the 1 km cable of Section 3 of the paper at 341 m
(node 14) for five seconds, as in the illustrative run of the numerical study.
The EKF with second-order prediction, the windowed test (M = 50, one second)
and the GLR localizer with signatures propagated through the running filter
monitor ten strain channels.

Run:  python examples/02_cable_detect_localize.py [amplitude N/m] [position m] [seed] [--plot]
(--plot writes cable_statistic.png if matplotlib is installed)
"""
import sys

import numpy as np

import qod
from qod.benchmarks import CableBenchmark

args = [a for a in sys.argv[1:] if not a.startswith("--")]
amp = float(args[0]) if len(args) > 0 else 100.0
where = float(args[1]) if len(args) > 1 else 341.46
seed = int(args[2]) if len(args) > 2 else 1
M, T_ON, T_OFF, STEPS = 50, 5.0, 10.0, 750

cable = CableBenchmark()
system, dt = cable.system, cable.dt
ss = qod.steady_state(system)
k_on, k_off = int(round(T_ON / dt)), int(round(T_OFF / dt))
gamma = qod.bonferroni_threshold(system.m, looks=k_off - k_on, alpha=0.05)
pre = qod.chi2_threshold(system.m, 0.10)            # pre-alarm level (onset estimate)

# what the theory predicts for this event (Lemma 1, Proposition 4)
pattern = cable.point_pattern(where)
mu5 = qod.window_signature_matrix(ss, k_off - k_on, M, pattern[:, None])
delta = qod.detectability(mu5, ss.S, M)[0] * amp**2
print(f"cable: n = {system.n} states, m = {system.m} channels, closed-loop time constant "
      f"{-dt / np.log(ss.closed_loop_radius):.1f} s")
print(f"event: {amp:g} N/m at {where:.1f} m from {T_ON:g} to {T_OFF:g} s; threshold "
      f"{gamma:.2f}; predicted noncentrality of the last window {delta:.0f}")

# plant and measurements (any recorded data Y would do here)
rng = np.random.default_rng(seed)
X, Y = qod.simulate(system, STEPS, rng, x0=np.zeros(system.n),
                    disturbance=lambda k: amp * pattern if k_on <= k < k_off else 0 * pattern)

pos, D = cable.dictionary()                          # nodes and mid-cell points
loc = qod.GLRLocalizer(system, D, M, gamma, pre, labels=pos)
res = qod.run_monitor(system, Y, window=M, threshold=gamma, steady=ss, localizer=loc)

t = np.arange(STEPS) * dt
ev = (t >= T_ON) & (t < T_OFF)
after = res.alarms[res.alarms >= k_on]
print(f"max T before the event {res.statistic[M:k_on].max():.1f}, during the event "
      f"{res.statistic[ev].max():.0f}")
print("first alarm %s" % (f"{(after[0] - k_on) * dt:.2f} s after the onset" if after.size
                          else "none"))
est = np.array([e for e, inside in zip(res.estimates, ev) if inside and e is not None])
if est.size:
    err = np.abs(est - where)
    print(f"localization: {est.size} estimates, median {np.median(est):.1f} m, median error "
          f"{np.median(err):.1f} m, {100 * np.mean(err <= cable.dx + 1e-9):.0f}% within one "
          f"cell ({cable.dx:.1f} m)")
slopes = np.abs(X[ev][:, :cable.N] @ cable.gauge.T).max()
print(f"largest gauge slope during the event {slopes:.4f} (reference slopes "
      f"{np.abs(cable.alpha).min():.4f}-{np.abs(cable.alpha).max():.4f})")
if "--plot" in sys.argv:                              # optional figure
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed: no figure (pip install matplotlib)")
    else:
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.semilogy(t, np.maximum(res.statistic, 1e-2))
        ax.axhline(gamma, color="k", ls="--")
        ax.set(xlabel="t [s]", ylabel="T_k")
        fig.tight_layout()
        fig.savefig("cable_statistic.png", dpi=120)
        print("figure written to cable_statistic.png")
