"""Linear systems with quadratic outputs (Section 2 of the paper).

The class is the **discrete-time** system (a continuous-time plant must be
discretized first, including its noise: ``Sigma_w`` and ``R`` are the
covariances of the noise *per sample*)

    x[k+1] = A x[k] + B w[k] + B_d d[k],
    y_j[k] = c_j' x[k] + 1/2 x[k]' Q_j x[k] + omega_j[k],   j = 1..m,

with process noise ``w ~ N(0, Sigma_w)``, measurement noise
``omega ~ N(0, R)`` and an unknown disturbance ``d``, zero under nominal
conditions (equations (1)-(2) of the paper).  The Jacobian of the stacked
output map is ``H(x) = C + [Q_1 x ... Q_m x]'`` (equation (3)).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_discrete_lyapunov

from ._linalg import Array, as_int, as_matrix, as_vector, pbh_detectable, psd_sqrt, spectral_radius

__all__ = ["QuadraticOutputSystem", "AssumptionReport", "simulate"]


@dataclass(frozen=True)
class AssumptionReport:
    """Result of :meth:`QuadraticOutputSystem.check_assumptions`.

    Attributes
    ----------
    schur : bool
        (A5): ``A`` is Schur.
    spectral_radius : float
        Spectral radius of ``A``.
    detectable : bool
        First half of (A3): ``(A, C*)`` is detectable.
    stabilizable : bool
        Second half of (A3): ``(A, B Sigma_w^{1/2})`` is stabilizable.
    noise_ok : bool
        (A1), the checkable part: ``R`` positive definite, ``Sigma_w`` PSD.
    """

    schur: bool
    spectral_radius: float
    detectable: bool
    stabilizable: bool
    noise_ok: bool

    @property
    def ok_filter(self) -> bool:
        """(A1) and (A3): enough for the filter, the test, signatures and localization."""
        return self.detectable and self.stabilizable and self.noise_ok

    @property
    def ok(self) -> bool:
        """True when every checked assumption holds, including (A5) (needed only by the
        steady plant deviation: blind subspaces, ``Xi`` and the steady attacker)."""
        return self.ok_filter and self.schur


class QuadraticOutputSystem:
    """Linear dynamics with quadratic output channels (Section 2 of the paper).

    Parameters
    ----------
    A : (n, n) array_like
        State matrix of the discrete-time model.
    Bd : (n, n_d) array_like
        Disturbance input matrix ``B_d`` (1-D: a single disturbance column).
    C : (m, n) array_like
        Linear output rows ``c_j'`` (1-D: a single channel).
    Q : sequence of m (n, n) arrays, optional
        Symmetric curvatures ``Q_j``.  Give either ``Q`` or ``G``.
    G : (m, n) array_like, optional
        Rank-one form: ``Q_j = kappa_j g_j g_j'`` with ``g_j'`` the rows of
        ``G`` (equation (5) of the paper, where the linear rows are
        ``c_j = kappa ell_j``).  Faster than a general ``Q`` and needed by the
        collocation results.  This ``G`` is the paper's gauge matrix
        ``[g_1 ... g_m]'`` of Section 6.2, *not* the signature matrix ``G`` of
        Section 6.1 (see :func:`qod.signature_matrix`).  A purely linear
        channel has ``g_j = 0``.
    kappa : float or (m,) array_like, default 1.0
        Curvature scale of the rank-one form (ignored with ``Q``).
    Sigma_w : (n_w, n_w) array_like
        Covariance of the discrete process noise ``w[k]`` (symmetric PSD); a
        scalar if ``n_w = 1``.
    R : (m, m) array_like
        Covariance of the discrete measurement noise (symmetric positive
        definite); a scalar if ``m = 1``.
    B : (n, n_w) array_like, optional
        Process-noise input matrix; **defaults to** ``Bd`` (as in the cable
        benchmark, where noise and load act through the same channels).  Pass
        ``B=np.eye(n)`` for noise on every state.
    sym_tol : float
        Relative tolerance of the symmetry checks.

    Raises
    ------
    ValueError
        On inconsistent shapes, non-symmetric ``Q_j``, ``Sigma_w`` or ``R``,
        or a covariance that is not (semi)definite.
    """

    def __init__(self, A: ArrayLike, Bd: ArrayLike, C: ArrayLike,
                 Q: Sequence[ArrayLike] | ArrayLike | None = None, *,
                 G: ArrayLike | None = None, kappa: float | ArrayLike = 1.0,
                 Sigma_w: ArrayLike, R: ArrayLike, B: ArrayLike | None = None,
                 sym_tol: float = 1e-10) -> None:
        self.A = as_matrix("A", A)
        n = self.A.shape[0]
        if self.A.shape != (n, n):
            raise ValueError(f"A must be square, got shape {self.A.shape}")
        self.Bd = as_matrix("Bd", Bd, (n, None), vector="column")
        self.C = as_matrix("C", C, (None, n), vector="row")
        m = self.C.shape[0]
        self.B = self.Bd if B is None else as_matrix("B", B, (n, None), vector="column")
        nw = self.B.shape[1]
        Sw = as_matrix("Sigma_w", Sigma_w)
        if Sw.shape != (nw, nw):
            hint = (" B was not given and defaults to Bd; pass B=np.eye(n) for noise on every "
                    "state" if B is None else "")
            raise ValueError(f"Sigma_w has shape {Sw.shape} but must be n_w x n_w with "
                             f"n_w = B.shape[1] = {nw}.{hint}")
        self.Sigma_w = Sw
        self.R = as_matrix("R", R, (m, m))
        _check_symmetric("Sigma_w", self.Sigma_w, sym_tol)
        _check_symmetric("R", self.R, sym_tol)
        if np.linalg.eigvalsh(self.Sigma_w).min() < -sym_tol * max(1.0, np.abs(self.Sigma_w).max()):
            raise ValueError("Sigma_w must be positive semidefinite (assumption (A1))")
        try:
            np.linalg.cholesky(self.R)
        except np.linalg.LinAlgError:
            raise ValueError("R must be positive definite (assumption (A1))") from None

        if (Q is None) == (G is None):
            raise ValueError("give exactly one of Q (general curvatures) or G (rank-one form)")
        if G is not None:
            self.G: Array | None = as_matrix("G", G, (m, n))
            k = np.asarray(kappa, dtype=float)
            if k.ndim == 0:
                k = np.full(m, float(k))
            elif k.shape != (m,):
                raise ValueError(f"kappa must be a scalar or a vector of length m={m}, "
                                 f"got shape {k.shape}")
            if not np.all(np.isfinite(k)):
                raise ValueError("kappa contains non-finite entries")
            self.kappa: Array | None = k
            self.Q = np.einsum("j,ja,jb->jab", k, self.G, self.G)
        else:
            Qa = np.asarray(Q)
            if np.iscomplexobj(Qa):
                raise ValueError("Q must be real")
            Qa = np.array(Qa, dtype=float)
            if Qa.ndim == 2 and m == 1:
                Qa = Qa[None]
            if Qa.shape != (m, n, n):
                raise ValueError(f"Q must hold m={m} matrices of size {n}x{n}, got shape {Qa.shape}")
            if not np.all(np.isfinite(Qa)):
                raise ValueError("Q contains non-finite entries")
            for j in range(m):
                _check_symmetric(f"Q[{j}]", Qa[j], sym_tol)
            self.Q = 0.5 * (Qa + Qa.transpose(0, 2, 1))
            self.G = None
            self.kappa = None

    # ------------------------------------------------------------ dimensions
    @property
    def n(self) -> int:
        """State dimension."""
        return self.A.shape[0]

    @property
    def m(self) -> int:
        """Number of output channels."""
        return self.C.shape[0]

    @property
    def nd(self) -> int:
        """Disturbance dimension ``n_d``."""
        return self.Bd.shape[1]

    @property
    def rank_one(self) -> bool:
        """True if the curvatures were given in the rank-one form."""
        return self.G is not None

    @property
    def process_covariance(self) -> Array:
        """State process-noise covariance ``B Sigma_w B'``."""
        return self.B @ self.Sigma_w @ self.B.T

    # ------------------------------------------------------------ output map
    def h(self, x: ArrayLike) -> Array:
        """Noise-free outputs ``h(x)``; ``x`` has shape ``(..., n)``, result ``(..., m)``."""
        x = np.asarray(x, dtype=float)
        if self.G is not None:
            s = x @ self.G.T
            return x @ self.C.T + 0.5 * self.kappa * s * s
        return x @ self.C.T + 0.5 * np.einsum("...a,jab,...b->...j", x, self.Q, x)

    def jacobian(self, x: ArrayLike) -> Array:
        """Jacobian ``H(x) = C + Q(x)`` (equation (3)); shape ``(..., m, n)``."""
        x = np.asarray(x, dtype=float)
        if self.G is not None:
            s = x @ self.G.T
            return self.C + (self.kappa * s)[..., :, None] * self.G
        return self.C + np.einsum("jab,...b->...ja", self.Q, x)

    def linearize(self, x_star: ArrayLike | None = None) -> Array:
        """Output matrix ``C* = H(x*)`` at an operating point (default the origin)."""
        if x_star is None:
            return self.C.copy()
        return self.jacobian(as_vector("x_star", x_star, self.n))

    def beta(self, P: ArrayLike) -> Array:
        """Second-order offset ``beta_j = 1/2 tr(Q_j P)`` (equation (7)); ``P`` is ``(..., n, n)``."""
        P = np.asarray(P, dtype=float)
        if self.G is not None:
            return 0.5 * self.kappa * np.einsum("ja,...ab,jb->...j", self.G, P, self.G)
        return 0.5 * np.einsum("jab,...ba->...j", self.Q, P)

    # ------------------------------------------------------------ assumptions
    def equilibrium(self, d: ArrayLike) -> Array:
        """Steady state ``(I - A)^{-1} B_d d`` under a constant disturbance ``d``.

        This is the operating point ``x*`` reached under a static preload; it
        exists only for a Schur ``A`` (A5), otherwise ``ValueError``.
        """
        if spectral_radius(self.A) >= 1.0:
            raise ValueError("A is not Schur: (A5) fails and a constant disturbance has no "
                             "steady state; give the operating point x* explicitly")
        return np.linalg.solve(np.eye(self.n) - self.A, self.Bd @ as_vector("d", d, self.nd))

    def check_assumptions(self, x_star: ArrayLike | None = None, *, warn: bool = True,
                          tol: float = 1e-9) -> AssumptionReport:
        """Check the assumptions of Section 2.3 that can be checked cheaply.

        (A2) and (A4) concern the trajectory of the filter and are not
        checked here.

        Parameters
        ----------
        x_star : array_like, optional
            Operating point of the linearization ``C* = H(x*)``.
        warn : bool
            Emit a ``UserWarning`` for every assumption that fails.
        tol : float
            Tolerance of the rank tests.
        """
        rho = spectral_radius(self.A)
        Cs = self.linearize(None if x_star is None else as_vector("x_star", x_star, self.n))
        L = psd_sqrt(self.Sigma_w)
        rep = AssumptionReport(
            schur=rho < 1.0,
            spectral_radius=rho,
            detectable=pbh_detectable(self.A, Cs, tol),
            stabilizable=pbh_detectable(self.A.T, (self.B @ L).T, tol),
            noise_ok=True,
        )
        if warn:
            if not rep.schur:
                warnings.warn(f"A is not Schur (spectral radius {rho:.6g}): (A5) fails, so the steady "
                              "plant deviation does not exist: steady_map, undetectable_subspace, "
                              "near_collocation_bound, Xi, equilibrium and the steady attacker are "
                              "undefined; the filter, the test, signatures and the localizer are "
                              "unaffected", stacklevel=2)
            if not rep.detectable:
                warnings.warn("(A, C*) is not detectable: (A3) fails and the DARE has no "
                              "stabilizing solution", stacklevel=2)
            if not rep.stabilizable:
                warnings.warn("(A, B Sigma_w^1/2) is not stabilizable: (A3) fails", stacklevel=2)
        return rep

    def __repr__(self) -> str:
        form = "rank-one" if self.rank_one else "general"
        return (f"QuadraticOutputSystem(n={self.n}, m={self.m}, n_d={self.nd}, "
                f"curvature={form})")


def _check_symmetric(name: str, M: Array, tol: float) -> None:
    if M.shape[0] != M.shape[1]:
        raise ValueError(f"{name} must be square, got shape {M.shape}")
    scale = max(1.0, float(np.abs(M).max()))
    if np.abs(M - M.T).max() > tol * scale:
        raise ValueError(f"{name} must be symmetric")


def simulate(system: QuadraticOutputSystem, steps: int,
             rng: np.random.Generator | int | None = None, *,
             x0: ArrayLike | None = None,
             disturbance: Callable[[int], ArrayLike] | ArrayLike | None = None,
             known_input: ArrayLike | None = None,
             output_bias: ArrayLike | None = None) -> tuple[Array, Array]:
    """Simulate the plant and its quadratic measurements.

    Parameters
    ----------
    system : QuadraticOutputSystem
    steps : int
        Number of samples.
    rng : numpy.random.Generator, int or None
        Source of all random draws; an int or None is passed to
        ``numpy.random.default_rng``.
    x0 : array_like, optional
        Initial state.  By default it is drawn from the stationary law
        ``N(x*, P_ol)`` of the plant around ``x* = equilibrium(known_input)``
        (the origin without a known input); ``x*`` if ``A`` is not Schur.
    disturbance : callable, (n_d,) or (steps, n_d) array_like, optional
        Unknown disturbance ``d[k]``: a callable ``disturbance(k)``, a constant
        vector, or one row per sample.  It enters the transition from ``k`` to
        ``k + 1`` (equation (1)), so the first affected measurement is
        ``y[k + 1]``.
    known_input : (n_d,) array_like, optional
        Known constant disturbance (static preload), added to ``disturbance``;
        pass the same vector to :class:`~qod.filter.ExtendedKalmanFilter` or
        :func:`~qod.monitor.run_monitor`.
    output_bias : (m,) array_like, optional
        Constant additive output bias (Corollary 1).

    Returns
    -------
    X : (steps, n) ndarray
        States ``x[0..steps-1]``.
    Y : (steps, m) ndarray
        Measurements ``y[k] = h(x[k]) + omega[k] (+ bias)``.

    Notes
    -----
    Draw order: the initial state (if drawn), then at every step the
    measurement noise and the process noise.
    """
    steps = as_int("steps", steps, 1)
    rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    n, m, nd = system.n, system.m, system.nd
    Lw = psd_sqrt(system.Sigma_w)
    Lr = np.linalg.cholesky(system.R)
    u = np.zeros(nd) if known_input is None else as_vector("known_input", known_input, nd)
    schur = spectral_radius(system.A) < 1.0
    if x0 is None:
        x_star = system.equilibrium(u) if (schur and known_input is not None) else np.zeros(n)
        if schur:
            P_ol = solve_discrete_lyapunov(system.A, system.process_covariance)
            x = x_star + psd_sqrt(P_ol) @ rng.standard_normal(n)
        else:
            x = x_star
    else:
        x = as_vector("x0", x0, n).copy()
    if disturbance is None:
        dist = lambda k: u                                          # noqa: E731
    elif callable(disturbance):
        fun = disturbance
        dist = lambda k: u + as_vector("disturbance(k)", fun(k), nd)   # noqa: E731
    else:
        D = _real_array("disturbance", disturbance)
        if D.ndim <= 1:
            Dc = u + as_vector("disturbance", D, nd)
            dist = lambda k: Dc                                     # noqa: E731
        elif D.shape == (steps, nd):
            dist = lambda k: u + D[k]                               # noqa: E731
        else:
            raise ValueError(f"disturbance must be a callable, a vector of length n_d={nd} or "
                             f"an array of shape (steps, n_d)=({steps}, {nd}); got {D.shape}")
    bias = None if output_bias is None else as_vector("output_bias", output_bias, m)
    X = np.zeros((steps, n))
    Y = np.zeros((steps, m))
    for k in range(steps):
        X[k] = x
        y = system.h(x) + Lr @ rng.standard_normal(m)
        Y[k] = y if bias is None else y + bias
        x = (system.A @ x + system.B @ (Lw @ rng.standard_normal(system.B.shape[1]))
             + system.Bd @ dist(k))
    return X, Y


def _real_array(name: str, value) -> Array:
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real")
    return np.array(arr, dtype=float)
