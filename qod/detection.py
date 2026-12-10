"""Windowed chi-square test, innovation signatures and detectability (Sections 4.4, 5.1, 5.2).

Notation: ``ss`` is a :class:`~qod.filter.SteadyState`; a *signature matrix*
has one column per disturbance direction (a column of ``B_d`` or of a
dictionary), and a *window signature* is its average over the ``M`` samples of
a window.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import chi2, ncx2

from ._linalg import Array, as_int, as_matrix, as_vector
from .filter import SteadyState

__all__ = ["chi2_threshold", "bonferroni_threshold", "WindowedChiSquare",
           "signature_matrix", "transient_signature_matrix", "window_signature_matrix",
           "detectability", "noncentrality", "detection_probability", "BiasRejection"]


def chi2_threshold(m: int, alpha: float) -> float:
    """``(1 - alpha)`` quantile of ``chi2_m``: per-window threshold (Section 4.4)."""
    m = as_int("m", m, 1)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return float(chi2.ppf(1.0 - alpha, m))


def bonferroni_threshold(m: int, looks: int, alpha: float) -> float:
    """Threshold for an interval of ``looks`` evaluations of the test (Section 4.4).

    Allocates ``alpha / looks`` to each look (Bonferroni correction), so the
    probability of at least one false alarm over the interval stays below
    ``alpha`` under the chi-square surrogate, whatever the correlation of
    overlapping windows (conservative).  ``looks`` is the number of samples
    of the interval to protect (the paper's ``N_I``); note that the first
    ``M - 1`` samples of a record produce no test.
    """
    looks = as_int("looks", looks, 1)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    gamma = chi2_threshold(m, alpha / looks)
    if not np.isfinite(gamma):
        raise ValueError(f"alpha / looks = {alpha / looks:.3g} is below the floating-point "
                         "resolution of the chi-square quantile")
    return gamma


class WindowedChiSquare:
    """Windowed test ``T_k = M e_bar' S[k]^{-1} e_bar`` (equation (20) with ``Sigma_M = S/M``).

    ``e_bar`` is the mean of the last ``M`` centred innovations, kept as a
    running sum; ``S[k]`` is the innovation covariance of the current step
    (the white-innovation value of Remark 3).  ``T_k`` is zero until the first
    window is full.

    Parameters
    ----------
    m : int
        Number of channels.
    window : int
        Window length ``M`` in samples.
    threshold : float, optional
        Alarm threshold ``gamma`` (e.g. :func:`bonferroni_threshold`).
    """

    def __init__(self, m: int, window: int, threshold: float | None = None) -> None:
        self.m, self.M = as_int("m", m, 1), as_int("window", window, 1)
        self.threshold = threshold
        self._buf: deque[Array] = deque()
        self._sum = np.zeros(self.m)
        self.k = 0
        self.statistic = 0.0

    @property
    def mean(self) -> Array:
        """Current windowed mean ``e_bar`` (divided by ``M``)."""
        return self._sum / self.M

    @property
    def full(self) -> bool:
        """True once ``M`` innovations have been seen."""
        return self.k >= self.M

    @property
    def alarm(self) -> bool:
        """True if the last statistic exceeded the threshold."""
        return self.threshold is not None and self.statistic > self.threshold

    def update(self, innovation: ArrayLike, S: ArrayLike) -> float:
        """Add one centred innovation with its covariance ``S``; return ``T_k``."""
        e = as_vector("innovation", innovation, self.m)
        old = self._buf.popleft() if len(self._buf) == self.M else 0.0
        self._sum += e - old
        self._buf.append(e)
        self.k += 1
        if self.k >= self.M:
            eb = self._sum / self.M
            self.statistic = float(self.M * eb @ np.linalg.inv(S) @ eb)
        else:
            self.statistic = 0.0
        return self.statistic


# ---------------------------------------------------------------- signatures
def _inputs(ss: SteadyState, directions: ArrayLike | None) -> Array:
    Bd = ss.system.Bd
    if directions is None:
        return Bd
    return Bd @ as_matrix("directions", directions, (ss.system.nd, None), vector="column")


def signature_matrix(ss: SteadyState, directions: ArrayLike | None = None) -> Array:
    """Steady-state signature ``G = C* (I - F)^{-1} B_d`` (Lemma 1, equation (22)).

    Parameters
    ----------
    directions : (n_d, p) array_like, optional
        Disturbance directions (e.g. dictionary columns; 1-D: one direction);
        default the identity, i.e. one column per disturbance input.

    Notes
    -----
    This is the matrix called ``G`` in Section 6.1 of the paper (not the
    gauge rows ``G`` of :class:`~qod.model.QuadraticOutputSystem`).
    """
    n = ss.system.n
    return ss.C @ np.linalg.solve(np.eye(n) - ss.F, _inputs(ss, directions))


def transient_signature_matrix(ss: SteadyState, k: int,
                               directions: ArrayLike | None = None) -> Array:
    """Mean innovation ``k`` steps after the onset, ``C* (I - F^k)(I - F)^{-1} B_d`` (Lemma 1)."""
    n = ss.system.n
    Fk = np.linalg.matrix_power(ss.F, as_int("k", k, 0))
    return ss.C @ (np.eye(n) - Fk) @ np.linalg.solve(np.eye(n) - ss.F, _inputs(ss, directions))


def window_signature_matrix(ss: SteadyState, k_end: int, window: int,
                            directions: ArrayLike | None = None) -> Array:
    """Window signature ``G_k`` of Section 6.3 for the window closing ``k_end`` steps after onset.

    ``G_k = (1/M) sum_{i=k-M+1}^{k} C* (I - F^i)(I - F)^{-1} B_d``, the mean
    over the ``M`` samples of the window of the innovation mean of Lemma 1.
    When ``k_end < M`` the window still averages ``M`` samples, of which the
    ``M - k_end`` before the onset have zero mean: the sum runs over
    ``i = 1..k_end`` and is divided by ``M``, as the test (20) does.  (All
    horizons of the paper scripts have ``k_end >= M``.)

    Raises
    ------
    ValueError
        If ``k_end < 1`` or ``window < 1``.
    """
    k_end = as_int("k_end", k_end, 1)
    window = as_int("window", window, 1)
    n = ss.system.n
    F = ss.F
    ImF = np.linalg.inv(np.eye(n) - F)
    Bdd = _inputs(ss, directions)
    i0 = max(1, k_end - window + 1)
    Fi = np.linalg.matrix_power(F, i0)
    acc = np.zeros((ss.C.shape[0], Bdd.shape[1]))
    for _ in range(i0, k_end + 1):
        acc += ss.C @ (np.eye(n) - Fi) @ ImF @ Bdd
        Fi = F @ Fi
    return acc / window


def detectability(signatures: ArrayLike, S: ArrayLike, window: int = 1) -> Array:
    """Noncentrality per unit amplitude of every column: ``M mu_p' S^{-1} mu_p``.

    With steady signatures and ``window=1`` this is the per-sample
    detectability ``D(p)`` of Proposition 4; with a window signature and
    ``window=M`` it is the window noncentrality of a unit-amplitude event.
    """
    m = np.shape(S)[0]
    mu = as_matrix("signatures", signatures, (m, None), vector="column")
    window = as_int("window", window, 1)
    return window * np.einsum("jp,jk,kp->p", mu, np.linalg.inv(S), mu)


def noncentrality(mu_bar: ArrayLike, S: ArrayLike, window: int) -> float:
    """``delta_M = M mu_bar' S^{-1} mu_bar`` of Proposition 4(ii) (white innovation, steady state)."""
    mu = as_vector("mu_bar", mu_bar, np.shape(S)[0])
    window = as_int("window", window, 1)
    return float(window * mu @ np.linalg.solve(S, mu))


def detection_probability(delta: ArrayLike, m: int, threshold: float) -> Array:
    """``P(T_k > gamma)`` with ``T_k ~ chi2_m(delta)`` (Proposition 4)."""
    return ncx2.sf(threshold, m, np.asarray(delta, dtype=float))


class BiasRejection:
    """Statistic that rejects a persistent output bias ``b = B_b a`` (Corollary 1).

    The bias leaves the steady innovation signature ``L_b b``; the statistic
    projects the whitened window mean away from the whitened directions
    ``L_b B_b`` and follows ``chi2_{m - rank B_b}`` under the null hypothesis.

    Parameters
    ----------
    ss : SteadyState
        Frozen filter; its ``S`` whitens the window mean (``Sigma_M = S/M``).
    nuisance : (m, n_b) array_like
        Known nuisance directions ``B_b``, e.g. ``ones((m, 1))`` for a
        common-mode drift.
    """

    def __init__(self, ss: SteadyState, nuisance: ArrayLike) -> None:
        m = ss.system.m
        Bb = as_matrix("nuisance", nuisance, (m, None), vector="column")
        if Bb.shape[1] >= m:
            raise ValueError(f"nuisance must have shape (m, n_b) with n_b < m={m}")
        self.directions = ss.bias_gain @ Bb
        self.Wh = np.linalg.cholesky(np.linalg.inv(ss.S)).T      # S^{-1} = Wh' Wh
        Bt = self.Wh @ self.directions
        self.Pi = np.eye(m) - Bt @ np.linalg.pinv(Bt)
        self.dof = m - int(np.linalg.matrix_rank(Bb))

    def statistic(self, e_bar: ArrayLike, window: int) -> float:
        """``T_perp = M ||Pi Wh e_bar||^2`` for the window mean ``e_bar``."""
        z = self.Pi @ (self.Wh @ as_vector("e_bar", e_bar, self.Pi.shape[0]))
        return float(window * z @ z)

    def threshold(self, alpha: float) -> float:
        """Chi-square threshold with ``m - rank B_b`` degrees of freedom."""
        return chi2_threshold(self.dof, alpha)

    def detectability(self, signatures: ArrayLike, window: int = 1) -> Array:
        """Detectability left after the projection, ``M ||Pi Wh mu_p||^2`` per column."""
        z = self.Pi @ (self.Wh @ np.asarray(signatures, dtype=float))
        return window * np.sum(z**2, axis=0)
