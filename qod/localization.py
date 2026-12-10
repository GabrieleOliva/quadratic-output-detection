"""Dictionary-based GLR localization (Section 5.3 of the paper)."""
from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

import warnings

from ._linalg import Array, as_int, as_matrix, as_vector
from .filter import FilterStep
from .model import QuadraticOutputSystem

__all__ = ["glr_scores", "signature_angles", "GLRLocalizer"]


def glr_scores(e_bar: ArrayLike, mu_bar: ArrayLike, S: ArrayLike, window: int) -> Array:
    """GLR score ``L_k(p)`` of equation (24), with ``Sigma_M = S / M``.

    ``L_k(p) = M (mu_p' S^{-1} e_bar)^2 / (mu_p' S^{-1} mu_p)``: the
    likelihood gain of the best amplitude along element ``p``.

    Parameters
    ----------
    e_bar : (m,) array_like
        Window mean of the centred innovation.
    mu_bar : (m, p) array_like
        Window means of the signatures of the dictionary elements.
    S : (m, m) array_like
        Innovation covariance.
    window : int
        Window length ``M``.
    """
    Si = np.linalg.inv(S)
    m = Si.shape[0]
    mu = as_matrix("mu_bar", mu_bar, (m, None), vector="column")
    num = (mu.T @ Si @ as_vector("e_bar", e_bar, m)) ** 2
    den = np.einsum("jp,jk,kp->p", mu, Si, mu)
    return window * num / np.maximum(den, 1e-300)


def signature_angles(signatures: ArrayLike, S: ArrayLike) -> Array:
    """Smallest angle (degrees) between each whitened signature and any other one.

    Proposition 7 needs nonzero steady signatures ``S^{-1/2} mu_p``, with the
    true one not parallel to any other; a small angle flags elements that
    are hard to tell apart.

    Elements with a zero signature (exactly zero, i.e. blind) get ``nan``, with
    a ``UserWarning`` naming them; the angles of the other elements are
    computed among the nonzero signatures only.  Nearly blind elements (tiny
    but nonzero signature) are kept: check their norm with
    :func:`~qod.detection.detectability`.
    """
    Wh = np.linalg.cholesky(np.linalg.inv(S)).T
    Z = Wh @ as_matrix("signatures", signatures, (Wh.shape[0], None), vector="column")
    norms = np.linalg.norm(Z, axis=0)
    zero = norms == 0.0
    out = np.full(Z.shape[1], np.nan)
    if zero.any():
        warnings.warn(f"elements {np.flatnonzero(zero).tolist()} have a zero signature "
                      "(blind): their angle is nan", stacklevel=2)
    keep = np.flatnonzero(~zero)
    if keep.size < 2:
        return out
    Zn = Z[:, keep] / norms[keep]
    cosm = np.abs(Zn.T @ Zn)
    np.fill_diagonal(cosm, 0.0)
    out[keep] = np.degrees(np.arccos(np.clip(cosm.max(axis=1), -1.0, 1.0)))
    return out


class GLRLocalizer:
    """Online localizer with signatures propagated through the running filter.

    For every dictionary element ``p`` the mean prediction error and the mean
    innovation are propagated as in Section 5.3 (Willsky-Jones GLR):

        nu_{k+1}(p) = A (I - K[k] H_k) nu_k(p) + B_d d_p,   mu_k(p) = H_k nu_k(p),

    restarted at an onset estimate: the first time the windowed statistic
    exceeds a pre-alarm level after ``M`` consecutive samples below it.  While
    the episode is open and the statistic exceeds the alarm threshold, the
    estimate is the maximizer of the GLR score (24).  An episode closes after
    ``M`` consecutive samples below the pre-alarm level.

    Parameters
    ----------
    system : QuadraticOutputSystem
    dictionary : (n_d, n_D) array_like
        Disturbance directions ``d_p`` (columns); shapes or locations, not
        amplitudes.
    window : int
        Window ``M`` of the test that drives the localizer.
    alarm_threshold : float
        Alarm threshold ``gamma``.
    pre_alarm : float
        Pre-alarm level, below ``gamma``, for the onset estimate (the paper
        uses the 90% quantile of ``chi2_m``).
    labels : sequence, optional
        Label of each element (e.g. positions, names); default the indices.
        Kept as given (a list), one per dictionary column.

    Notes
    -----
    The localizer keeps its episode state between calls; :func:`run_monitor`
    calls :meth:`reset` at the start of each record.
    """

    def __init__(self, system: QuadraticOutputSystem, dictionary: ArrayLike, window: int,
                 alarm_threshold: float, pre_alarm: float,
                 labels: Sequence | ArrayLike | None = None) -> None:
        D = as_matrix("dictionary", dictionary, (system.nd, None), vector="column")
        if pre_alarm > alarm_threshold:
            raise ValueError("pre_alarm must not exceed alarm_threshold")
        self.system, self.M = system, as_int("window", window, 1)
        self.gamma, self.gamma_pre = float(alarm_threshold), float(pre_alarm)
        self.BdD = system.Bd @ D
        nD = D.shape[1]
        self.labels = list(range(nD)) if labels is None else list(labels)
        if len(self.labels) != nD:
            raise ValueError(f"labels has {len(self.labels)} entries but the dictionary has "
                             f"{nD} elements")
        self.reset()

    def reset(self) -> None:
        """Forget the current episode and the propagated signatures (start of a new record)."""
        nD = self.BdD.shape[1]
        self._nu = np.zeros((self.system.n, nD))
        self._ring: deque[Array] = deque()
        self._mu_sum = np.zeros((self.system.m, nD))
        self.active = False
        self._quiet = self.M
        self.scores: Array | None = None

    def update(self, step: FilterStep, statistic: float, e_bar: ArrayLike) -> object | None:
        """Process one filter step.

        Parameters
        ----------
        step : FilterStep
            Output of :meth:`ExtendedKalmanFilter.update` at this sample.
        statistic : float
            ``T_k`` of the window test at this sample.
        e_bar : (m,) array_like
            Window mean of the centred innovation at this sample.

        Returns
        -------
        The label of the estimated element when an alarm is raised in an open
        episode, else ``None``.  The GLR scores are kept in ``self.scores``.
        """
        if not self.active and statistic > self.gamma_pre:      # onset estimate
            self._nu[:] = 0.0
            self._ring.clear()
            self._mu_sum[:] = 0.0
            self.active = True
        self._quiet = 0 if statistic > self.gamma_pre else self._quiet + 1
        if self.active and self._quiet >= self.M:
            self.active = False
        mu = step.H @ self._nu
        old = self._ring.popleft() if len(self._ring) == self.M else 0.0
        self._mu_sum += mu - old
        self._ring.append(mu)
        estimate = None
        self.scores = None
        # signatures restarted at this very step are still zero: skip
        if self.active and statistic > self.gamma and np.abs(self._mu_sum).max() > 0:
            self.scores = glr_scores(e_bar, self._mu_sum / self.M, step.S, self.M)
            estimate = self.labels[int(np.argmax(self.scores))]
        if self.active:
            A = self.system.A
            self._nu = A @ (np.eye(self.system.n) - step.K @ step.H) @ self._nu + self.BdD
        else:
            self._nu[:] = 0.0
        return estimate
