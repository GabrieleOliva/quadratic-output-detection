"""Monitoring around an operating point x* != 0 (a static preload).

The cable of Section 3 of the paper sits under a known static load f0 (a
half-sine force density whose largest gauge slope is 0.05), so it works at
x* = (I - A)^{-1} B_d f0 instead of at rest.  Three things change:

  * the linearized outputs C*(x*) = H(x*), hence the frozen filter, the
    signatures and the detectability, must be computed at x*;
  * the known load must be passed to the filter (known_input), so that the
    prediction follows x*;
  * the measurements carry a static offset h(x*) that the filter explains.

A 100 N/m point load at 341 m then acts from 5 to 10 s, as in example 02.

Run:  python examples/04_operating_point.py [max preload slope] [seed]
"""
import sys

import numpy as np

import qod
from qod.benchmarks import CableBenchmark

slope = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
M, AMP, WHERE, T_ON, T_OFF, STEPS = 50, 100.0, 341.46, 5.0, 10.0, 750

cable = CableBenchmark()
system, dt = cable.system, cable.dt
k_on, k_off = int(round(T_ON / dt)), int(round(T_OFF / dt))

# 1. operating point and frozen filter at x*
f0 = cable.sinusoidal_preload(slope)                # known static load [N/m], shape (n_d,)
xs = system.equilibrium(f0)                         # x* = (I - A)^{-1} B_d f0
ss_rest = qod.steady_state(system)                  # linearized at the origin
ss = qod.steady_state(system, xs)                   # linearized at x*: use this one
gains = qod.channel_gains(system, cable.alpha, xs)  # C*(x*) = diag(gains) C*(0), Prop. 5
print(f"preload: largest gauge slope {np.abs(cable.gauge @ xs[:cable.N]).max():.3f}; "
      f"static output offset h(x*) up to {np.abs(system.h(xs)).max():.2e}")
print(f"channel gains lambda_j from {gains.min():.3f} to {gains.max():.3f}")

# 2. what the theory predicts at x* and at rest (Lemma 1, Proposition 4)
pattern = cable.point_pattern(WHERE)
for name, s in (("at rest", ss_rest), ("at x*  ", ss)):
    mu = qod.window_signature_matrix(s, k_off - k_on, M, pattern)
    print(f"predicted noncentrality of the last window, {name}: "
          f"{qod.detectability(mu, s.S, M)[0] * AMP**2:.0f}")

# 3. data: preload plus the event (replace Y by your records; they need not start at x*)
gamma = qod.bonferroni_threshold(system.m, looks=k_off - k_on, alpha=0.05)
rng = np.random.default_rng(seed)
_, Y = qod.simulate(system, STEPS, rng, x0=xs, known_input=f0,
                    disturbance=lambda k: AMP * pattern if k_on <= k < k_off else 0 * pattern)

# 4. monitor: filter started at x* and told about the known load
pos, D = cable.dictionary()
loc = qod.GLRLocalizer(system, D, M, gamma, qod.chi2_threshold(system.m, 0.10), labels=pos)
res = qod.run_monitor(system, Y, window=M, threshold=gamma, steady=ss, known_input=f0,
                      localizer=loc)
t = np.arange(STEPS) * dt
ev = (t >= T_ON) & (t < T_OFF)
after = res.alarms[res.alarms >= k_on]
print(f"\nwith known_input and steady state at x*: max T before the event "
      f"{res.statistic[M:k_on].max():.1f} (threshold {gamma:.1f}), during {res.statistic[ev].max():.0f}")
print("  first alarm %s" % (f"{(after[0] - k_on) * dt:.2f} s after the onset" if after.size
                            else "none"))
est = np.array([e for e, inside in zip(res.estimates, ev) if inside and e is not None])
if est.size:
    print(f"  localization: median estimate {np.median(est):.1f} m (true {WHERE:.1f} m)")

# 5. the mistake to avoid: ignoring the preload
wrong = qod.run_monitor(system, Y, window=M, threshold=gamma)
print(f"\nignoring the preload (filter at rest, no known_input): first alarm at "
      f"{wrong.first_alarm * dt:.2f} s, before the event at {T_ON:g} s: the static load is "
      f"itself detected as an event" if wrong.first_alarm is not None and wrong.first_alarm < k_on
      else "\nignoring the preload: no early alarm in this run")
