"""Blind spots and their dependence on the operating point (Section 5.2 of the paper).

All quantities here are steady-state ones and need a Schur ``A`` (A5).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._linalg import (Array, as_matrix, as_vector, kernel_basis, largest_principal_angle,
                      resolvent_I_minus_A, spectral_radius)
from .filter import SteadyState
from .model import QuadraticOutputSystem

__all__ = ["kernel_basis", "largest_principal_angle", "steady_map", "undetectable_subspace",
           "gain_free_residual", "channel_gains", "collocation_defect",
           "NearCollocationBound", "near_collocation_bound"]


def steady_map(system: QuadraticOutputSystem) -> Array:
    """``Gamma = (I - A)^{-1} B_d``: steady plant deviation per unit constant disturbance."""
    if spectral_radius(system.A) >= 1.0:
        raise ValueError("A is not Schur: (A5) fails and the steady deviation does not exist")
    return np.linalg.solve(np.eye(system.n) - system.A, system.Bd)


def undetectable_subspace(system: QuadraticOutputSystem, x_star: ArrayLike | None = None, *,
                          C: ArrayLike | None = None, rtol: float = 1e-10) -> Array:
    """Orthonormal basis of ``U(x*) = ker(C*(x*) (I - A)^{-1} B_d)`` (Lemma 2, Proposition 4(iv)).

    The disturbances in this subspace leave no steady innovation signature to
    first order, whatever the filter gain.

    Parameters
    ----------
    x_star : (n,) array_like, optional
        Operating point (default the origin).
    C : (m, n) array_like, optional
        Use this output matrix instead of ``H(x*)``.
    rtol : float
        Singular values below ``rtol`` times the largest count as zero.
    """
    Cs = (system.linearize(x_star) if C is None
          else as_matrix("C", C, (system.m, system.n), vector="row"))
    return kernel_basis(Cs @ steady_map(system), rtol)


def gain_free_residual(ss: SteadyState) -> float:
    """Relative residual of ``C*(I - F)^{-1} = (I + Xi)^{-1} C*(I - A)^{-1}`` (Lemma 2).

    A value at rounding level confirms numerically that the blind subspace
    does not depend on the gain.
    """
    system = ss.system
    resolvent_I_minus_A(system.A, "gain_free_residual")
    eye = np.eye(system.n)
    lhs = ss.C @ np.linalg.inv(eye - ss.F)
    rhs = np.linalg.solve(np.eye(system.m) + ss.Xi, ss.C @ np.linalg.inv(eye - system.A))
    return float(np.linalg.norm(lhs - rhs) / np.linalg.norm(lhs))


def _rank_one(system: QuadraticOutputSystem) -> tuple[Array, float]:
    if not system.rank_one:
        raise ValueError("this result needs channels in the rank-one form (give G, not Q)")
    k = system.kappa
    if np.ptp(k) > 1e-12 * np.abs(k).max():
        raise ValueError("this result needs a common curvature scale kappa for all channels")
    return system.G, float(k[0])


def channel_gains(system: QuadraticOutputSystem, alpha: ArrayLike, x_star: ArrayLike) -> Array:
    """Channel gains ``lambda_j = 1 + g_j' x* / alpha_j`` (Proposition 5).

    Under collocation ``C*(x*) = diag(lambda) C*(0)``; the blind subspace is
    the same as at rest while every ``lambda_j`` is nonzero.  Gains near zero
    mean that (A2) can fail near ``x*`` (Remark 5).
    """
    G, _ = _rank_one(system)
    alpha = as_vector("alpha", alpha, system.m)
    if np.any(alpha == 0.0):
        raise ValueError("every alpha_j must be nonzero")
    return 1.0 + (G @ as_vector("x_star", x_star, system.n)) / alpha


def collocation_defect(system: QuadraticOutputSystem, alpha: ArrayLike) -> Array:
    """``Delta`` with rows ``delta_j = ell_j - alpha_j g_j``, where ``c_j = kappa ell_j``.

    Zero for collocated sensing (equation (6)); Proposition 6 bounds the
    rotation of the blind subspace in terms of it.  Entries at rounding level
    (a few ulps of ``ell_j``) are set to zero, so that exactly collocated
    channels give ``Delta = 0``.

    ``alpha_j`` is the ratio between the linear and the quadratic sensitivity
    of channel ``j`` (the reference slope of the cable).  A linear channel
    (``g_j = 0``) has ``delta_j = ell_j``: it counts as non-collocated here
    and in :func:`near_collocation_bound`.
    """
    G, kappa = _rank_one(system)
    ell = system.C / kappa
    Delta = ell - as_vector("alpha", alpha, system.m)[:, None] * G
    Delta[np.abs(Delta) <= 4.0 * np.finfo(float).eps * np.abs(ell)] = 0.0
    return Delta


@dataclass(frozen=True)
class NearCollocationBound:
    """Result of :func:`near_collocation_bound` (Proposition 6).

    Attributes
    ----------
    angle_deg : float
        Actual largest principal angle between ``U(x*)`` and ``U(0)`` (90 if the
        dimensions differ).
    bound_sin : float
        First bound on ``sin(theta_max)``,
        ``|kappa| ||Lambda^{-1}(I - Lambda) Delta Gamma|| / sigma_m(G_0)``.
    bound_deg : float
        The same bound as an angle (90 when it exceeds one).
    eps_prime, rho_tilde : float
        Degree of non-collocation ``eps'`` and relative excursion ``rho~``;
        ``eps_prime * rho_tilde`` is the second, coarser bound.
    min_gain : float
        Smallest ``|lambda_j|``.
    """

    angle_deg: float
    bound_sin: float
    bound_deg: float
    eps_prime: float
    rho_tilde: float
    min_gain: float

    @property
    def coarse_bound_sin(self) -> float:
        """``eps' * rho~``, the right-hand bound of equation (23)."""
        return self.eps_prime * self.rho_tilde


def near_collocation_bound(system: QuadraticOutputSystem, alpha: ArrayLike, x_star: ArrayLike,
                           *, rtol: float = 1e-10) -> NearCollocationBound:
    """Rotation of the blind subspace under near-collocation (Proposition 6, equation (23)).

    Parameters
    ----------
    system : QuadraticOutputSystem
        Rank-one channels ``c_j = kappa (alpha_j g_j + delta_j)``,
        ``Q_j = kappa g_j g_j'``.
    alpha : (m,) array_like
        Reference slopes ``alpha_j`` (nonzero).
    x_star : (n,) array_like
        Operating point.

    Raises
    ------
    ValueError
        If ``G_0 = C*(0) Gamma`` is not of full row rank or a gain vanishes.
    """
    G, kappa = _rank_one(system)
    alpha = as_vector("alpha", alpha, system.m)
    xs = as_vector("x_star", x_star, system.n)
    if np.any(alpha == 0.0):
        raise ValueError("every alpha_j must be nonzero")
    Gam = steady_map(system)
    Delta = collocation_defect(system, alpha)
    G0 = system.linearize(None) @ Gam
    sv = np.linalg.svd(G0, compute_uv=False)
    m = system.m
    if sv.size < m or sv[m - 1] <= 1e-12 * sv[0]:
        raise ValueError("G_0 = C*(0) (I - A)^{-1} B_d must have full row rank m (so n_d >= m)")
    smin = sv[m - 1]
    gx = G @ xs
    lam = 1.0 + gx / alpha
    if np.any(lam == 0.0):
        raise ValueError("a channel gain lambda_j vanishes at x*")
    eps_p = abs(kappa) * np.linalg.norm(Delta @ Gam, 2) / smin
    E1 = kappa * np.diag((1.0 - lam) / lam) @ Delta @ Gam
    sin_b = float(np.linalg.norm(E1, 2) / smin)
    U0 = kernel_basis(G0, rtol)
    Ux = kernel_basis(system.linearize(xs) @ Gam, rtol)
    return NearCollocationBound(
        angle_deg=largest_principal_angle(U0, Ux),
        bound_sin=sin_b,
        bound_deg=float(np.degrees(np.arcsin(min(sin_b, 1.0)))),
        eps_prime=float(eps_p),
        rho_tilde=float(np.max(np.abs(gx) / np.abs(alpha + gx))),
        min_gain=float(np.min(np.abs(lam))),
    )
