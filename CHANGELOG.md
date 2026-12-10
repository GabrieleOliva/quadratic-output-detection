# Changelog

## 1.0.0

First public release, accompanying the paper submitted to the European Journal
of Control.

- Reproducibility package: the scripts in `src/` and the data in `data/` that
  produce every figure, table and quoted number of the numerical study;
  `reproduce.py` runs them in order.
- Library `qod` (distribution `quadratic-output-detection`), NumPy and SciPy
  only:
  - `QuadraticOutputSystem` (general or rank-one curvatures) with input
    validation (shapes, symmetry, finiteness, real input) and checks of
    (A1), (A3), (A5); `simulate` with an integer seed or a generator, a
    callable, constant or per-sample disturbance and a known static input;
  - `ExtendedKalmanFilter` with second-order measurement prediction (NaN or
    inf measurements raise `ValueError`), `steady_state` (frozen-gain
    quantities, at the origin or at an operating point), `centring_diagnostics`;
  - `WindowedChiSquare`, chi-square and Bonferroni thresholds, steady,
    transient and window signatures, detectability, noncentrality and
    detection probability, `BiasRejection` (Corollary 1);
  - `GLRLocalizer` with signatures propagated through the running filter and
    `reset()`, `glr_scores`, `signature_angles`;
  - blind subspaces (`undetectable_subspace`), collocation and
    near-collocation results (`channel_gains`, `near_collocation_bound`);
  - attacker and placement: `attack_matrices` (steady and finite horizon),
    `damage_to_detection_ratio`, `perfect_stealth`, `optimal_attack`
    (without an SDP solver), `placement_certificate`,
    `dictionary_certificate`, `second_order_noncentrality`;
  - `run_monitor` (optionally storing estimates, covariances and window
    means), `calibrate_threshold` (empirical event-free threshold) and the
    cable benchmark `qod.benchmarks.CableBenchmark`.
- Examples in `examples/` (including monitoring at an operating point under
  a static preload), user guide in `docs/library.md`.
- Tests: `tests/test_qod_library.py` (library) and
  `tests/test_qod_equivalence.py` (library against the paper scripts; not in
  the source distribution, which does not contain the scripts).
