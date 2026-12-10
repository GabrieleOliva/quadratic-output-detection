"""One-call monitor: filter, windowed test and (optionally) localization over a record."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike

from ._linalg import Array, as_int, as_vector
from .detection import WindowedChiSquare
from .filter import ExtendedKalmanFilter, SteadyState, steady_state
from .localization import GLRLocalizer
from .model import QuadraticOutputSystem, simulate

__all__ = ["MonitorResult", "run_monitor", "calibrate_threshold"]


@dataclass(frozen=True)
class MonitorResult:
    """Output of :func:`run_monitor`.

    Attributes
    ----------
    statistic : (steps,) ndarray
        Windowed statistic ``T_k`` (zero for the first ``M - 1`` samples,
        before the first window is full).
    innovation : (steps, m) ndarray
        Centred innovations.
    estimates : list
        Localizer estimate at every step (``None`` when there is none).
    threshold : float or None
        Alarm threshold (``None``: no alarms are computed).
    x_hat : (steps, n) ndarray or None
        Updated estimates ``x[k|k]``; only with ``store_states=True``.
    S : (steps, m, m) ndarray or None
        Innovation covariances ``S[k]``; only with ``store_states=True``.
    e_bar : (steps, m) ndarray or None
        Window means of the innovations; only with ``store_states=True``.
    """

    statistic: Array
    innovation: Array
    estimates: list
    threshold: float | None
    x_hat: Array | None = None
    S: Array | None = None
    e_bar: Array | None = None

    @property
    def alarms(self) -> Array:
        """Indices of the samples with ``T_k > threshold`` (empty without a threshold)."""
        if self.threshold is None:
            return np.zeros(0, dtype=int)
        return np.flatnonzero(self.statistic > self.threshold)

    @property
    def first_alarm(self) -> int | None:
        """Index of the first alarm, or ``None``."""
        a = self.alarms
        return int(a[0]) if a.size else None


def _as_record(Y: ArrayLike, m: int) -> Array:
    arr = np.asarray(Y)
    if np.iscomplexobj(arr):
        raise ValueError("Y must be real")
    arr = arr.astype(float)
    if arr.ndim == 1 and m == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[1] != m:
        raise ValueError(f"Y must have shape (steps, m) = (steps, {m}), one row per sample; "
                         f"got {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("Y is empty")
    bad = ~np.all(np.isfinite(arr), axis=1)
    if bad.any():
        raise ValueError(f"Y contains non-finite values (NaN or inf), first at row "
                         f"{int(np.flatnonzero(bad)[0])}; missing samples are not supported: "
                         "remove or interpolate them")
    return arr


def run_monitor(system: QuadraticOutputSystem, Y: ArrayLike, *, window: int,
                threshold: float | None, steady: SteadyState | None = None,
                x_pred: ArrayLike | None = None, localizer: GLRLocalizer | None = None,
                second_order: bool = True, known_input: ArrayLike | None = None,
                store_states: bool = False) -> MonitorResult:
    """Run the EKF (8), the windowed test (20) and an optional localizer over ``Y``.

    Parameters
    ----------
    system : QuadraticOutputSystem
    Y : (steps, m) array_like
        Measurements ``y[0..steps-1]``, one row per sample (a 1-D array is
        accepted when ``m = 1``).  NaN or inf raise ``ValueError``.
    window : int
        Window ``M`` in samples.
    threshold : float or None
        Alarm threshold ``gamma``; ``None`` to compute only the statistic.
    steady : SteadyState, optional
        Frozen filter whose ``P_bar`` initializes the covariance (end of the
        burn-in); computed at ``x_pred`` (default the origin) if absent.  At
        an operating point ``x* != 0`` pass ``steady_state(system, x*)``.
    x_pred : (n,) array_like, optional
        Initial prediction (default the operating point of ``steady``).
    localizer : GLRLocalizer, optional
        Fed at every step; :meth:`GLRLocalizer.reset` is called first.
    second_order, known_input :
        Passed to :class:`ExtendedKalmanFilter`.
    store_states : bool
        Also store ``x_hat``, ``S`` and ``e_bar`` in the result.
    """
    Y = _as_record(Y, system.m)
    M = as_int("window", window, 1)
    if M > Y.shape[0]:
        warnings.warn(f"window M={M} is longer than the record ({Y.shape[0]} samples): "
                      "the statistic stays zero", stacklevel=2)
    ss = steady_state(system, x_pred) if steady is None else steady
    xp = ss.x_star if x_pred is None else x_pred
    ekf = ExtendedKalmanFilter(system, xp, ss.P, second_order=second_order,
                               known_input=known_input)
    test = WindowedChiSquare(system.m, M, threshold)
    if localizer is not None:
        localizer.reset()
    steps = Y.shape[0]
    T = np.zeros(steps)
    E = np.zeros_like(Y)
    Xh = np.zeros((steps, system.n)) if store_states else None
    Ss = np.zeros((steps, system.m, system.m)) if store_states else None
    Eb = np.zeros_like(Y) if store_states else None
    est = []
    for k, y in enumerate(Y):
        st = ekf.step(y)
        T[k] = test.update(st.innovation, st.S)
        E[k] = st.innovation
        if store_states:
            Xh[k], Ss[k], Eb[k] = st.x_post, st.S, test.mean
        est.append(None if localizer is None else localizer.update(st, T[k], test.mean))
    return MonitorResult(T, E, est, None if threshold is None else float(threshold), Xh, Ss, Eb)


def calibrate_threshold(system: QuadraticOutputSystem, *, window: int, alpha: float = 0.05,
                        records: Iterable[ArrayLike] | None = None, runs: int | None = None,
                        steps: int | None = None, rng: np.random.Generator | int | None = None,
                        steady: SteadyState | None = None, known_input: ArrayLike | None = None,
                        second_order: bool = True, skip: int = 0,
                        return_maxima: bool = False) -> float | tuple[float, Array]:
    """Empirical event-free threshold: the ``1 - alpha`` quantile of interval maxima of ``T_k``.

    Each event-free record (simulated or measured) gives one interval
    maximum ``max_k T_k`` over its full windows (``k >= M - 1 + skip``); the
    threshold is the empirical ``1 - alpha`` quantile of these maxima, so that
    about a fraction ``alpha`` of event-free intervals of that length raise a
    false alarm.  This is the empirical calibration used for the cable study,
    an alternative to the Bonferroni bound
    (:func:`~qod.detection.bonferroni_threshold`) when the window overlap or
    the model error make that bound loose or wrong.  It is only as good as
    the event-free records: with ``R`` records the quantile is resolved to
    about ``1/R``, so use ``R`` well above ``1/alpha``.

    Parameters
    ----------
    window : int
        Window ``M`` in samples.
    alpha : float
        Target false-alarm probability per interval, in ``(0, 1)``.
    records : iterable of (steps, m) array_like, optional
        Measured event-free records.  If absent, ``runs`` records of ``steps``
        samples are simulated with :func:`~qod.model.simulate` (no
        disturbance, plus ``known_input``).
    runs, steps : int
        Number and length of simulated records (only without ``records``).
    rng : Generator, int or None
        Seed or generator of the simulation.
    steady, known_input, second_order :
        Passed to :func:`run_monitor` (and ``known_input`` to ``simulate``).
    skip : int
        Samples ignored after the first full window (e.g. a filter transient).
    return_maxima : bool
        Also return the interval maxima.

    Returns
    -------
    threshold : float
        Empirical quantile (``numpy.quantile`` with ``method="higher"``: an
        observed maximum, rounded up).
    maxima : (R,) ndarray
        Only with ``return_maxima=True``.
    """
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    M = as_int("window", window, 1)
    skip = as_int("skip", skip, 0)
    if known_input is not None:
        known_input = as_vector("known_input", known_input, system.nd)
    if steady is None:
        x_star = None if known_input is None else system.equilibrium(known_input)
        steady = steady_state(system, x_star)
    if records is None:
        if runs is None or steps is None:
            raise ValueError("give either event-free records or both runs and steps")
        runs, steps = as_int("runs", runs, 1), as_int("steps", steps, 1)
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        records = (simulate(system, steps, gen, known_input=known_input)[1] for _ in range(runs))
    elif runs is not None or steps is not None:
        raise ValueError("runs and steps are used only without records")
    first = M - 1 + skip
    maxima = []
    for i, Y in enumerate(records):
        Y = _as_record(Y, system.m)
        if Y.shape[0] <= first:
            raise ValueError(f"record {i} has {Y.shape[0]} samples, fewer than M + skip = "
                             f"{first + 1}")
        res = run_monitor(system, Y, window=M, threshold=None, steady=steady,
                          second_order=second_order, known_input=known_input)
        maxima.append(res.statistic[first:].max())
    if not maxima:
        raise ValueError("no event-free records")
    maxima = np.asarray(maxima)
    thr = float(np.quantile(maxima, 1.0 - alpha, method="higher"))
    return (thr, maxima) if return_maxima else thr
