"""Extended Kalman filter with second-order measurement prediction (Section 4).

:func:`steady_state` gives the frozen-gain quantities of assumptions (A3)-(A4)
(``P_bar``, ``K``, ``S``, ``F``); :class:`ExtendedKalmanFilter` is the
time-varying filter (8) of the paper, whose centred innovation
``y - h(x_hat) - beta`` feeds both the update and the detector.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_discrete_are

from ._linalg import Array, as_matrix, as_vector, resolvent_I_minus_A, spectral_radius
from .model import QuadraticOutputSystem

__all__ = ["SteadyState", "steady_state", "centring_diagnostics", "FilterStep",
           "ExtendedKalmanFilter"]


@dataclass(frozen=True)
class SteadyState:
    """Frozen-gain filter quantities at an operating point (assumptions (A3)-(A4)).

    Attributes
    ----------
    system : QuadraticOutputSystem
    x_star : (n,) ndarray
        Operating point of the linearization.
    C : (m, n) ndarray
        ``C* = H(x*)``.
    P : (n, n) ndarray
        Stabilizing DARE solution ``P_bar`` (prediction covariance).
    K : (n, m) ndarray
        Steady gain ``P_bar C*' S^{-1}``.
    S : (m, m) ndarray
        Innovation covariance ``C* P_bar C*' + R``.
    F : (n, n) ndarray
        Closed-loop matrix ``A (I - K C*)``, Schur by (A3).
    """

    system: QuadraticOutputSystem = field(repr=False)
    x_star: Array
    C: Array
    P: Array
    K: Array
    S: Array
    F: Array

    @property
    def P_post(self) -> Array:
        """Steady posterior covariance ``(I - K C*) P_bar``."""
        return (np.eye(self.system.n) - self.K @ self.C) @ self.P

    @property
    def Xi(self) -> Array:
        """``Xi = C* (I - A)^{-1} A K``, steady gain from a constant innovation to the
        predicted output (Proposition 2(e), Lemma 2); needs ``I - A`` nonsingular
        (``ValueError`` otherwise)."""
        A = self.system.A
        resolvent_I_minus_A(A, "Xi = C* (I - A)^-1 A K")
        return self.C @ np.linalg.solve(np.eye(self.system.n) - A, A @ self.K)

    @property
    def bias_gain(self) -> Array:
        """``L_b = I - C* (I - F)^{-1} A K = (I + Xi)^{-1}`` (Corollary 1): steady
        innovation signature of a persistent additive output bias."""
        A, n = self.system.A, self.system.n
        return np.eye(self.system.m) - self.C @ np.linalg.solve(np.eye(n) - self.F, A @ self.K)

    @property
    def closed_loop_radius(self) -> float:
        """Spectral radius of ``F``."""
        return spectral_radius(self.F)


def steady_state(system: QuadraticOutputSystem, x_star: ArrayLike | None = None, *,
                 C: ArrayLike | None = None, R: ArrayLike | None = None) -> SteadyState:
    """Frozen-gain filter at the operating point ``x*`` (Section 4.3).

    Solves the DARE of the pair ``(A, C*)`` with state noise ``B Sigma_w B'``
    and measurement noise ``R``.

    Parameters
    ----------
    system : QuadraticOutputSystem
    x_star : (n,) array_like, optional
        Operating point (default the origin); ``C* = H(x*)``.
    C : (m, n) array_like, optional
        Use this output matrix instead of ``H(x*)``.
    R : (m, m) array_like, optional
        Use this measurement covariance instead of ``system.R``.

    Raises
    ------
    RuntimeError
        If the DARE has no stabilizing solution, i.e. (A3) fails.
    """
    n = system.n
    xs = np.zeros(n) if x_star is None else as_vector("x_star", x_star, n)
    Cs = system.linearize(xs) if C is None else as_matrix("C", C, (system.m, n), vector="row")
    Rm = system.R if R is None else as_matrix("R", R, (system.m, system.m))
    try:
        P = solve_discrete_are(system.A.T, Cs.T, system.process_covariance, Rm)
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise RuntimeError("the DARE of (A, C*) has no stabilizing solution: check (A3), "
                           "detectability of (A, C*) and stabilizability of (A, B Sigma_w^1/2) "
                           f"(solver message: {exc})") from exc
    S = Cs @ P @ Cs.T + Rm
    K = np.linalg.solve(S, Cs @ P).T
    F = system.A @ (np.eye(n) - K @ Cs)
    if spectral_radius(F) >= 1.0:
        raise RuntimeError("closed-loop matrix F = A (I - K C*) is not Schur: (A3) fails")
    return SteadyState(system, xs, Cs, P, K, S, F)


def centring_diagnostics(ss: SteadyState) -> dict[str, Array | float]:
    """When the second-order correction matters (Sections 4.3 and 4.5).

    Returns
    -------
    dict with
        ``beta`` : steady offsets ``beta_bar_j = 1/2 tr(Q_j P_bar)``;
        ``beta_ratio`` : ``beta_bar_j / sqrt(S_jj)``, the offset in innovation
        standard deviations;
        ``theta`` : ``vartheta_j`` of equation (14), the size of the quadratic
        part of the innovation; ``theta_max`` its maximum;
        ``M_star`` : window length (samples) at which the uncorrected statistic
        gains unit noncentrality, ``(beta' S^{-1} beta)^{-1}`` (``inf`` for
        linear channels);
        ``first_order_bias`` : mean error ``((I + Xi)^{-1} - I) beta_bar`` that a
        first-order filter leaves when ``beta`` is subtracted only in the test
        (Proposition 2(e), equation (19));
        ``Xi_norm`` : spectral norm of ``Xi``.

        The last two need ``I - A`` invertible; they are ``nan`` when ``A`` has
        an eigenvalue at one (integrator), the others are always defined.
    """
    system = ss.system
    beta = system.beta(ss.P)
    sS = np.sqrt(np.diag(ss.S))
    QP = system.Q @ ss.P
    tr2 = np.einsum("jab,jba->j", QP, QP)
    theta = np.sqrt(0.5 * tr2) / sS
    bSb = float(beta @ np.linalg.solve(ss.S, beta))
    try:
        Xi = ss.Xi
        fo_bias = np.linalg.solve(np.eye(system.m) + Xi, beta) - beta
        xi_norm = float(np.linalg.norm(Xi, 2))
    except ValueError:
        fo_bias, xi_norm = np.full(system.m, np.nan), float("nan")
    return {
        "beta": beta,
        "beta_ratio": beta / sS,
        "theta": theta,
        "theta_max": float(theta.max()),
        "M_star": (float(1.0 / bSb) if bSb > 0 else float("inf")),
        "first_order_bias": fo_bias,
        "Xi_norm": xi_norm,
    }


@dataclass(frozen=True)
class FilterStep:
    """Output of one measurement update of :class:`ExtendedKalmanFilter`.

    Attributes
    ----------
    innovation : (m,) ndarray
        Centred innovation ``y - h(x_pred) - beta`` (the test innovation).
    raw_innovation : (m,) ndarray
        ``y - h(x_pred)``.
    beta : (m,) ndarray
        Offset ``1/2 tr(Q_j P_pred)``.
    S, H, K : ndarray
        Innovation covariance, Jacobian ``H(x_pred)`` and gain of the step.
    x_pred, P_pred : ndarray
        Prediction used by the step.
    x_post, P_post : ndarray
        Updated estimate and covariance.
    """

    innovation: Array
    raw_innovation: Array
    beta: Array
    S: Array
    H: Array
    K: Array
    x_pred: Array
    P_pred: Array
    x_post: Array
    P_post: Array


class ExtendedKalmanFilter:
    """EKF with second-order measurement prediction, equation (8) of the paper.

    Parameters
    ----------
    system : QuadraticOutputSystem
    x_pred : (n,) array_like
        Prediction ``x_hat_{0|-1}`` for the first measurement.
    P_pred : (n, n) array_like
        Its covariance; ``steady_state(system).P`` starts the filter at the end
        of the burn-in.
    second_order : bool, default True
        If False, the filter is updated with the raw innovation and ``beta`` is
        subtracted only in the returned (test) innovation: the first-order
        filter of Proposition 2(e), kept for comparison.
    known_input : (n_d,) array_like, optional
        Known constant disturbance (e.g. a static preload) added to the
        prediction as ``B_d d_known``.

    Notes
    -----
    The covariance update uses the Joseph form
    ``(I - K H) P (I - K H)' + K R K'``, symmetrized, as the paper scripts do;
    it equals ``(I - K H) P`` of equation (8) in exact arithmetic.
    """

    def __init__(self, system: QuadraticOutputSystem, x_pred: ArrayLike, P_pred: ArrayLike, *,
                 second_order: bool = True, known_input: ArrayLike | None = None) -> None:
        self.system = system
        n = system.n
        self.x_pred = as_vector("x_pred", x_pred, n).copy()
        self.P_pred = as_matrix("P_pred", P_pred, (n, n)).copy()
        self.second_order = bool(second_order)
        self._u = (np.zeros(n) if known_input is None
                   else system.Bd @ as_vector("known_input", known_input, system.nd))
        self.x_post: Array | None = None
        self.P_post: Array | None = None

    def update(self, y: ArrayLike) -> FilterStep:
        """Measurement update with ``y`` (shape ``(m,)``, or a scalar if ``m = 1``).

        Raises ``ValueError`` if ``y`` contains NaN or inf: a missing sample
        would otherwise poison every later estimate.  Drop or interpolate
        missing samples before monitoring.
        """
        sysm = self.system
        y = np.asarray(y)
        if np.iscomplexobj(y):
            raise ValueError("y must be real")
        y = np.array(y, dtype=float)
        if y.ndim == 0 and sysm.m == 1:
            y = y.reshape(1)
        if y.shape != (sysm.m,):
            raise ValueError(f"y must have shape (m,) = ({sysm.m},), got {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("measurement y contains non-finite values (NaN or inf); missing "
                             "samples are not supported: remove or interpolate them")
        xp, Pp = self.x_pred, self.P_pred
        H = sysm.jacobian(xp)
        beta = sysm.beta(Pp)
        e = y - sysm.h(xp)
        PHt = Pp @ H.T
        S = H @ PHt + sysm.R
        K = np.linalg.solve(S, PHt.T).T
        et = e - beta
        xf = xp + K @ (et if self.second_order else e)
        IKH = np.eye(sysm.n) - K @ H
        P = IKH @ Pp @ IKH.T + K @ sysm.R @ K.T
        P = 0.5 * (P + P.T)
        self.x_post, self.P_post = xf, P
        return FilterStep(et, e, beta, S, H, K, xp, Pp, xf, P)

    def predict(self) -> None:
        """Time update ``x_pred = A x_post (+ B_d d_known)``, ``P_pred = A P A' + B Sigma_w B'``."""
        if self.x_post is None:
            raise RuntimeError("predict() called before update()")
        A = self.system.A
        self.x_pred = A @ self.x_post + self._u
        self.P_pred = A @ self.P_post @ A.T + self.system.process_covariance

    def step(self, y: ArrayLike) -> FilterStep:
        """Update with ``y``, then predict the next sample."""
        out = self.update(y)
        self.predict()
        return out
