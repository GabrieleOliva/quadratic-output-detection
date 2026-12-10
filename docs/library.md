# The `qod` library: user guide

`qod` (distribution name `quadratic-output-detection`) implements the methods
of the paper

> G. Oliva, C. Fioravanti, M. Menci, B. Mazzá, M. Vasta, R. Setola,
> *Innovation-based detection and localization of persistent disturbances in
> linear systems with quadratic outputs, motivated by submarine-cable
> monitoring*, European Journal of Control, submitted (under review), 2026.

for **your own** discrete-time linear system with quadratic output channels.
It depends only on NumPy and SciPy. Equation, proposition and section numbers
below and in the docstrings refer to the paper.

The library is distributed with the paper's reproducibility package (source
repository: the `Repository` link of the package metadata). In that
repository, the scripts that reproduce the paper keep their own engine; the
library is a separate, documented interface to the same algorithms, and a
test suite checks that the two agree on the cable benchmark (see
[Equivalence with the paper scripts](#equivalence-with-the-paper-scripts)).
Paths such as `examples/` or `tests/` below refer to that repository (and to
the source distribution); they are not installed with the package.

## Contents

- [Install](#install)
- [Before you start](#before-you-start)
- [The model](#the-model)
- [Quick start](#quick-start)
- [At an operating point x* != 0](#at-an-operating-point-x--0)
- [Choosing the threshold](#choosing-the-threshold)
- [API overview](#api-overview)
- [Assumptions and what happens when they fail](#assumptions-and-what-happens-when-they-fail)
- [Limitations](#limitations)
- [Equivalence with the paper scripts](#equivalence-with-the-paper-scripts)
- [How to cite](#how-to-cite)

## Install

From a checkout of the source repository or an unpacked source distribution,
in the folder that contains `pyproject.toml`:

```bash
pip install .            # the library only: numpy, scipy
pip install ".[test]"    # plus pytest
pip install ".[sdp]"     # plus cvxpy and scs, to cross-check the attacker problem with an SDP solver
pip install -e .         # editable install, for working on the library itself
```

`pip install .` writes a `build/` folder and a `*.egg-info` folder into the
source tree (both are git-ignored); to keep the tree clean, build a wheel
elsewhere (`pip wheel . -w /some/other/folder`) and install that.

Python 3.10 or later, NumPy 2.0 or later, SciPy 1.13 or later. Importing `qod`
needs neither the data nor the paper scripts of the repository.

## Before you start

The library works on a model that **you** provide, and it takes that model
literally. Check these points first.

- **Discrete time.** `A`, `B`, `B_d` describe one sampling step. A plant
  given in continuous time must be discretized first (for example with
  `scipy.signal.cont2discrete`, or `scipy.linalg.expm` as the cable benchmark
  does), and so must the noise: `Sigma_w` is the covariance of the discrete
  process noise per step and `R` that of the measurement noise per sample,
  not continuous-time spectral densities.
- **Units of time are samples.** The window `M`, the horizons of the
  signatures and attacker, the `looks` of the threshold and every delay
  reported by the monitor are counted in samples; multiply by the sampling
  period to get seconds.
- **No constant output term.** The model is `y_j = c_j'x + 1/2 x'Q_j x +
  omega_j`, zero at `x = 0`. If your sensor reads an offset at rest, subtract
  it from the data first (the paper does this in Remark 1 for a
  range-squared reading). An *unknown* constant offset is handled by
  `BiasRejection` (Corollary 1).
- **Timing of the disturbance.** `d[k]` acts on the transition from `x[k]` to
  `x[k+1]`, so a disturbance that starts at `k0` first shows in `y[k0+1]`.
- **Data format.** A record is an array of shape `(steps, m)`, one row per
  sample, one column per channel, in the order of the rows of `C` (a 1-D
  array is accepted when `m = 1`). NaN or inf raise `ValueError` with the
  index of the first bad row: missing samples are not supported, so remove or
  interpolate them.
- **Shapes.** Matrices are 2-D. A 1-D array is accepted where it is
  unambiguous: `Bd` and `B` with one column, `C` with one row, signatures and
  dictionaries with one column; scalars are accepted for `1 x 1` matrices
  such as `R` with one channel. Anything else raises `ValueError` naming the
  argument and the expected shape. Complex input is refused.
- **Process-noise input.** `B` defaults to `Bd` (noise enters where the
  disturbance does, as in the cable). For noise on every state pass
  `B=np.eye(n)` and an `n x n` `Sigma_w`.

## The model

The class of Section 2 is

```
x[k+1] = A x[k] + B w[k] + B_d d[k]                         (1)
y_j[k] = c_j' x[k] + 1/2 x[k]' Q_j x[k] + omega_j[k],  j = 1..m   (2)
```

with process noise `w ~ N(0, Sigma_w)`, measurement noise `omega ~ N(0, R)`,
symmetric curvatures `Q_j` and an unknown disturbance `d`, zero under nominal
conditions. Stacking the channels, `y = h(x) + omega` and the Jacobian is
`H(x) = C + [Q_1 x ... Q_m x]'` (equation (3)); `C* = H(x*)` is the output
matrix linearized at an operating point `x*`.

| paper | `QuadraticOutputSystem` argument / attribute |
|---|---|
| `A` | `A` (n x n) |
| `B_d` | `Bd` (n x n_d), the disturbance input |
| `B` | `B` (n x n_w), the process-noise input; default `Bd` (pass `B=np.eye(n)` for noise on every state) |
| `c_j'` (rows of `C`) | `C` (m x n) |
| `Q_j` | `Q`: a list of m symmetric n x n matrices, **or** |
| `Q_j = kappa g_j g_j'` (rank-one form (5)) | `G` (m x n, rows `g_j'`) and `kappa` (scalar or length m) |
| `Sigma_w`, `R` | `Sigma_w`, `R` |

The rank-one form is faster and is required by the collocation results
(Propositions 5 and 6), which also need the reference slopes `alpha_j`
(`c_j = kappa (alpha_j g_j + delta_j)`; outside the cable, `alpha_j` is the
ratio between the linear and the quadratic sensitivity of channel `j`). A
linear channel in the rank-one form has `g_j = 0`. The attribute `G` of
`QuadraticOutputSystem` is this matrix of rows `g_j'` (the gauge matrix of
Section 6.2), not the signature matrix that Section 6.1 also calls `G`; the
latter is returned by `signature_matrix`.

```python
import numpy as np
import qod

system = qod.QuadraticOutputSystem(
    A=np.diag([0.5, 0.95]), Bd=[[1.0], [0.0]], C=[[1.0, 0.0]],
    Q=[np.diag([0.0, 0.02])], Sigma_w=np.eye(2), R=[[1.0]], B=np.eye(2))
x, P = np.array([0.1, 0.2]), np.eye(2)
system.h(x), system.jacobian(x), system.beta(P)    # h(x), H(x), 1/2 tr(Q_j P)
system.check_assumptions()                         # (A1), (A3), (A5); warns on failure
```

Shapes, symmetry, finiteness and definiteness are validated in the
constructor (`ValueError` with a message that names the offending argument).

## Quick start

```python
import numpy as np
import qod

system = qod.QuadraticOutputSystem(A=np.diag([0.5, 0.95]), Bd=[[1.0], [0.0]],
                                   C=[[1.0, 0.0]], Q=[np.diag([0.0, 0.02])],
                                   Sigma_w=np.eye(2), R=[[1.0]], B=np.eye(2))
ss = qod.steady_state(system)                          # frozen gain: P_bar, K, S, F
gamma = qod.bonferroni_threshold(m=1, looks=1000, alpha=0.05)
X, Y = qod.simulate(system, 2000, np.random.default_rng(0),
                    disturbance=lambda k: [1.0 if k >= 1000 else 0.0])
res = qod.run_monitor(system, Y, window=50, threshold=gamma, steady=ss)
print(res.first_alarm, qod.detectability(qod.signature_matrix(ss), ss.S))
```

With your own data, the simulation line is replaced by the record itself:

```python
Y = np.loadtxt("my_record.csv", delimiter=",")         # shape (steps, m), event-free start
res = qod.run_monitor(system, Y, window=50, threshold=gamma, steady=ss)
print(res.alarms)                                      # sample indices with T_k > gamma
```

`run_monitor(..., store_states=True)` also returns the estimates `x_hat`, the
innovation covariances `S` and the window means `e_bar`; `threshold=None`
computes the statistic only.

For the cable benchmark of the paper:

```python
from qod.benchmarks import CableBenchmark
cable = CableBenchmark()                       # 1 km cable, 40 nodes, 10 strain channels
cable_system = cable.system                    # a QuadraticOutputSystem, n = 80
positions, D = cable.dictionary()              # point-load dictionary (Section 5.3)
```

Four runnable examples are in `examples/` of the source repository:

| script | what it shows | runtime |
|---|---|---|
| `01_two_state_system.py` | a 2-state system (Example 1): filter, test, detection; when the chi-square calibration fails, and the empirical threshold | ~4 s |
| `02_cable_detect_localize.py` | cable: detect and localize a load (`[amp] [position] [seed] [--plot]`) | <1 s |
| `03_blind_spots_and_placement.py` | blind subspace and placement certificate of a layout you pass on the command line | <1 s |
| `04_operating_point.py` | cable under a static preload (`x* != 0`): filter and signatures at `x*`, known input | <1 s |

## At an operating point x* != 0

If the plant works around a known static load `d0` (a preload), the operating
point is `x* = (I - A)^-1 B_d d0` and every linearized quantity must be taken
there; the filter must also be told about `d0`, otherwise the preload itself
is detected as an event:

```python
d0 = np.array([0.5])            # quick-start system: known static load, shape (n_d,)
xs = system.equilibrium(d0)                            # x*; needs A Schur (A5)
ss = qod.steady_state(system, xs)                      # P_bar, K, S, F at C* = H(x*)
G = qod.signature_matrix(ss)                           # signatures at x*
X, Y = qod.simulate(system, 2000, 0, x0=xs, known_input=d0,
                    disturbance=lambda k: [1.0 if k >= 1000 else 0.0])
res = qod.run_monitor(system, Y, window=50, threshold=gamma, steady=ss, known_input=d0)
```

`known_input` has the same meaning in `simulate`, `ExtendedKalmanFilter`,
`run_monitor` and `calibrate_threshold`: a constant disturbance that is
known, added to the unknown one. Without `x0`, `simulate` draws the initial
state around `equilibrium(known_input)`. The measurements then carry the
static offset `h(x*)`, which the filter explains: do not subtract it. For
rank-one channels, `channel_gains(system, alpha, xs)` gives the factors
`lambda_j` by which the preload rescales each channel (Proposition 5), and
`near_collocation_bound` how much the blind subspace rotates
(Proposition 6). `examples/04_operating_point.py` runs this on the cable.

## Choosing the threshold

The statistic `T_k` is zero for the first `M - 1` samples of a record (the
window is not yet full) and is evaluated once per sample afterwards. For an
interval of `N_I` samples that you want to protect with false-alarm
probability `alpha`, use

```python
gamma = qod.bonferroni_threshold(system.m, looks=1000, alpha=0.05)   # N_I = 1000 samples
```

with `looks` the number of samples of that interval (the paper's `N_I`); the
Bonferroni bound ignores the overlap of the windows and is therefore
conservative. It also relies on the innovation being white and Gaussian, which
holds when the quadratic part is small: `centring_diagnostics(ss)
["theta_max"]` (`vartheta`, equation (14)) of 0.10 keeps the calibration
(example 01 with `q = 0.02`), while 0.50 breaks it (Example 1 of the paper,
`q = 0.1`: 12 false alarms in 20 event-free intervals). In that case, or when
the noise model is doubtful, calibrate on event-free data:

```python
gamma = qod.calibrate_threshold(system, window=50, alpha=0.05, runs=200, steps=1000, rng=0)
gamma = qod.calibrate_threshold(system, window=50, alpha=0.05, records=quiet_records)
```

which runs the monitor on each event-free record (simulated from the model, or
measured) and returns the empirical `1 - alpha` quantile of the maxima of
`T_k` over the records, so that about a fraction `alpha` of event-free
intervals of that length raise an alarm. Use many more records than
`1 / alpha`. The pre-alarm level of the localizer (the onset estimate) is a
per-window quantile; the paper uses the 90% quantile,
`qod.chi2_threshold(m, 0.10)`.

## API overview

All names are importable from `qod`. Matrices follow the shapes of the paper:
signatures are `(m, p)` with one column per disturbance direction.

### Model (`qod.model`, Section 2)

| function / class | what it does | paper |
|---|---|---|
| `QuadraticOutputSystem(A, Bd, C, Q=None, *, G=None, kappa=1.0, Sigma_w, R, B=None)` | model container, `h`, `jacobian`, `beta`, `linearize`, `equilibrium` | eqs. (1)-(3), (5), (7) |
| `.check_assumptions(x_star=None)` | `AssumptionReport`: A Schur, `(A, C*)` detectable, `(A, B Sigma_w^1/2)` stabilizable; `ok_filter` ((A1), (A3)) and `ok` (also (A5)) | (A1), (A3), (A5) |
| `simulate(system, steps, rng=None, *, x0=None, disturbance=None, known_input=None, output_bias=None)` | plant and measurements; `rng` a `numpy.random.Generator` or an int seed; `disturbance` a callable `k -> d[k]`, a constant vector or a `(steps, n_d)` array | eqs. (1)-(2) |

### Filter (`qod.filter`, Section 4)

| function / class | what it does | paper |
|---|---|---|
| `steady_state(system, x_star=None, *, C=None, R=None)` | `SteadyState`: DARE solution `P`, gain `K`, innovation covariance `S`, closed loop `F`; properties `Xi`, `bias_gain` (`L_b`), `P_post` | (A3)-(A4), Sec. 4.3 |
| `centring_diagnostics(ss)` | `beta_bar`, `beta/sqrt(S)`, `vartheta_j`, `M*`, first-order-filter bias `((I+Xi)^-1 - I) beta_bar`, `||Xi||` | eq. (14), Prop. 2(e), eq. (19), Sec. 4.5 |
| `ExtendedKalmanFilter(system, x_pred, P_pred, *, second_order=True, known_input=None)` | time-varying EKF with second-order prediction; `update(y)` returns a `FilterStep` (centred innovation, `S`, `H`, `K`, ...), `predict()`, `step(y)` | eqs. (7)-(8) |

### Detection (`qod.detection`, Sections 4.4, 5.1, 5.2)

| function / class | what it does | paper |
|---|---|---|
| `chi2_threshold(m, alpha)`, `bonferroni_threshold(m, looks, alpha)` | per-window and interval (Bonferroni over `looks` samples) thresholds | Sec. 4.4 |
| `WindowedChiSquare(m, window, threshold=None)` | running statistic `T_k = M e_bar' S[k]^-1 e_bar`; `update(innovation, S)`, `mean`, `alarm` | eq. (20), Remark 3 |
| `signature_matrix(ss, directions)` | steady signature `C*(I-F)^-1 B_d` | Lemma 1, eq. (22) |
| `transient_signature_matrix(ss, k, directions=None)` | `C*(I-F^k)(I-F)^-1 B_d`, k steps after onset | Lemma 1 |
| `window_signature_matrix(ss, k_end, window, directions=None)` | window average `G_k`; for `k_end < M` the `M - k_end` pre-onset samples count as zeros (the sum is still divided by `M`) | Sec. 6.3 |
| `detectability(signatures, S, window=1)` | `M mu_p' S^-1 mu_p` per column; per-sample detectability `D(p)` | Prop. 4 |
| `noncentrality(mu_bar, S, window)`, `detection_probability(delta, m, gamma)` | `delta_M`, `P(chi2_m(delta) > gamma)` | Prop. 4(ii)-(iii) |
| `BiasRejection(ss, nuisance)` | projected statistic invariant to an output bias `B_b a`, `chi2_{m - rank B_b}`; `statistic`, `threshold`, `detectability` | Cor. 1 |

### Localization (`qod.localization`, Section 5.3)

| function / class | what it does | paper |
|---|---|---|
| `glr_scores(e_bar, mu_bar, S, window)` | GLR score of every dictionary element | eq. (24) |
| `GLRLocalizer(system, dictionary, window, alarm_threshold, pre_alarm, labels=None)` | online localizer, signatures propagated through the running filter, restarted at the onset estimate; `update(step, T, e_bar)` returns the label of the estimate, `scores` the GLR scores; `reset()` before a new record (`run_monitor` does it) | Sec. 5.3 |
| `signature_angles(signatures, S)` | smallest angle between whitened signatures (identifiability check); `nan`, with a warning, for elements with a zero signature | Prop. 7 |

### Blind spots (`qod.blindspots`, Section 5.2)

| function | what it does | paper |
|---|---|---|
| `steady_map(system)` | `Gamma = (I-A)^-1 B_d` | Lemma 2 |
| `undetectable_subspace(system, x_star=None, *, C=None, rtol=1e-10)` | basis of `U(x*) = ker(C*(x*) Gamma)`, gain free | Lemma 2, Prop. 4(iv) |
| `gain_free_residual(ss)` | residual of `C*(I-F)^-1 = (I+Xi)^-1 C*(I-A)^-1` | Lemma 2 |
| `channel_gains(system, alpha, x_star)` | `lambda_j = 1 + g_j'x*/alpha_j` | Prop. 5, Remark 5 |
| `collocation_defect(system, alpha)` | `Delta` (rows `delta_j`) | Prop. 6 |
| `near_collocation_bound(system, alpha, x_star)` | actual rotation of `U` and the two bounds of (23) | Prop. 6 |
| `kernel_basis`, `largest_principal_angle` | helpers (angles via arccos, as the paper scripts: resolution about 1e-6 degrees) | |

### Attacker and placement (`qod.attacker`, Section 6)

| function | what it does | paper |
|---|---|---|
| `damage_map(system, S_u, horizon=None)` | `Gamma_u` or `Gamma_{u,k}`; the rows of `S_u` select the quantities to protect (e.g. `np.eye(n)[:N]` for the positions) | Sec. 6.1, 6.3 |
| `attack_matrices(ss, S_u, horizon=None, window=None)` | `(W, V)` steady, or `(W_k, V_k)` at a finite horizon | eq. (25), Sec. 6.3 |
| `damage_to_detection_ratio(V, W)` | `sup d'Vd / d'Wd` (finite iff `ker W` in `ker V`) and its direction | Thm. 1 |
| `perfect_stealth(V, W, fbar)` | `fbar^2 lambda_max(Pi V Pi)` and the attack | Thm. 1 |
| `optimal_attack(V, W, eta, fbar)` | solution of (26) through the Lagrangian dual of its exact relaxation (27): value, dual upper bound, feasible attack | eqs. (26)-(27) |
| `placement_certificate(V, W, eta, fbar)` | `(Phi, Psi, J*)` | Prop. 9 |
| `dictionary_certificate(r, J, eta, fbar, tau)` | `(Phi_D, Psi_D, J*_D)` for single-ray attacks | Remark 6 |
| `second_order_noncentrality(ss, d)` | per-sample noncentrality per `a^4` of a first-order-stealthy attack | Prop. 8(ii), eq. (28) |

### Monitor and benchmark

| | | |
|---|---|---|
| `run_monitor(system, Y, *, window, threshold, steady=None, x_pred=None, localizer=None, second_order=True, known_input=None, store_states=False)` | EKF + test (+ localizer) over a record; `MonitorResult` with `statistic`, `innovation`, `alarms`, `first_alarm`, `estimates` (and `x_hat`, `S`, `e_bar` with `store_states=True`) | Secs. 4-5 |
| `calibrate_threshold(system, *, window, alpha=0.05, records=None, runs=None, steps=None, rng=None, ...)` | empirical event-free threshold: `1 - alpha` quantile of the interval maxima of `T_k` | Sec. 4.4 |
| `qod.benchmarks.CableBenchmark(config, channel_indices, fibre_offset, ell, quad_scale, **overrides)` | the cable of Section 3: `system`, `alpha`, `gauge`, `xgrid`, `point_pattern`, `dictionary`, `equilibrium`, `sinusoidal_preload`, `displacement_selector`, `curvature_rows` | Sec. 3 |

## Assumptions and what happens when they fail

The analytical results of the paper rest on five standing assumptions
(Section 2.3). In words:

- **(A1) Noise.** Process and measurement noise are white, Gaussian,
  mutually independent and independent of the initial state, with `R`
  positive definite; there is no disturbance under nominal conditions.
  *Checked:* `R` positive definite and `Sigma_w` positive semidefinite (the
  constructor raises otherwise); measurements must be finite. *If it fails* (coloured, heavy-tailed or
  correlated noise), the chi-square calibration of the test is wrong:
  calibrate the threshold on event-free data.
- **(A2) Local operating range.** State and estimate stay in a neighbourhood
  of the operating point where the measurement map is injective along the row
  space of `C*`. For rank-one channels it holds while every channel gain
  `lambda_j` stays away from zero (`channel_gains`). *Not checked
  automatically.* *If it fails* (a channel slope crosses zero), the filter can
  lock on the wrong branch of the parabola and the linearized results do not
  describe it.
- **(A3) Detectability.** `(A, C*)` detectable and `(A, B Sigma_w^1/2)`
  stabilizable, so the DARE has a stabilizing solution and `F` is Schur.
  *Checked* by `check_assumptions` (PBH tests); `steady_state` raises
  `RuntimeError` if the DARE fails or `F` is not Schur. *If it fails*, there
  is no steady filter: the frozen-gain quantities are undefined.
- **(A4) Frozen gain.** The filter has finished its burn-in and its gain and
  linearization point are frozen at `K` and `x*`. *Not checkable from the
  model.* `steady_state` gives the frozen quantities; `run_monitor` starts the
  covariance at `P_bar`. With real data whose initial state is unknown,
  ignore the alarms of the first filter time constants
  (`-1 / log(ss.closed_loop_radius)` samples each), or start the record on
  event-free data. *If it fails* (start-up, large excursions of the
  estimate), signatures, detectability and blind spots are approximations;
  the running filter and localizer still work, since they use the time-varying
  quantities.
- **(A5) Stable plant.** `A` Schur. *Checked* (`check_assumptions` warns;
  `report.ok_filter` tells whether the filter and the test are still usable).
  Needed only where a steady plant deviation must exist: `steady_map`,
  `undetectable_subspace`, `near_collocation_bound`, `equilibrium`, steady
  `damage_map` and `attack_matrices` raise `ValueError` without it. With an
  eigenvalue of `A` at one (an integrator), `ss.Xi` and `gain_free_residual`
  raise `ValueError` saying that `I - A` must be invertible, and
  `centring_diagnostics` returns `nan` for the two entries that need it. The
  filter, the test, the signatures, the localizer and the finite-horizon
  attacker (`horizon=k`) do not need (A5).

Beyond the assumptions, the white-innovation threshold relies on the quadratic
part of the innovation being small: `centring_diagnostics(ss)["theta_max"]`
(`vartheta`, equation (14)) of about 0.1 is fine, 0.5 is not (see
[Choosing the threshold](#choosing-the-threshold)); then calibrate on
event-free data with `calibrate_threshold`.

## Limitations

- The windowed test uses the white-innovation covariance `Sigma_M = S[k]/M`.
  The full window covariance of Remark 3 needs the autocovariances of the
  innovation, which are not computed for a general system.
- The detection and localization results are first order in the disturbance
  amplitude and leading order in `vartheta`; signatures, detectability and the
  attacker are frozen-gain quantities at one operating point.
- `ExtendedKalmanFilter` and `GLRLocalizer` process one realization at a time
  (plain NumPy, no batching): fine for monitoring and examples, slow for large
  Monte Carlo studies, for which the paper's `src/engine.py` vectorizes over
  runs.
- `optimal_attack` solves the two-constraint problem (26) only; a third
  quadratic constraint (e.g. per-actuator saturation) would need an SDP
  solver and allows rank-two optima (Section 6.1).
- Collocation results (Propositions 5, 6, 8(i)) need rank-one channels with a
  common curvature scale `kappa` and user-supplied reference slopes `alpha_j`.
- The two-stage attack with a preload (end of Section 6.1) and the augmented
  (quadratic) Kalman filter of Example 1 are not implemented.
- Principal angles are computed with arccos, as in the paper scripts; angles
  below about 1e-6 degrees are at rounding level.
- Missing samples are not supported (NaN raises `ValueError`); the known
  input is constant; the model has no constant output term.

## Equivalence with the paper scripts

In a checkout of the source repository,
`python -m unittest tests.test_qod_equivalence` (or `pytest tests`) runs the
deterministic paper scripts (folder `src/`) unchanged, with their output folder redirected
to a temporary directory, and compares their results with the library on the
cable benchmark: plant matrices (bit for bit), frozen filter, centring
diagnostics, detectability maps, identifiability angles, a seeded 750-step run
of the filter, test and localizer (identical localization estimates), the
bias-rejecting statistic, blind subspaces and the near-collocation bound,
placement certificates at eight horizons, and the second-order stealth
coefficient. Set `QOD_VERBOSE=1` to print the largest relative difference of
every check. The source distribution contains the library tests
(`tests/test_qod_library.py`) but not the paper scripts, so there the
equivalence tests are not included.

## How to cite

If you use the library, please cite the paper above; the file `CITATION.cff`
of the source repository (also in the source distribution) has the full
reference.
