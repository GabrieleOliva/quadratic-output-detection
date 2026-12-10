"""Stealthy physical attacker and sensor placement (Section 6 of the paper).

A persistent attack is a disturbance direction ``d``.  Its detection channel is
the signature ``G d`` and its damage channel the plant deviation ``Gamma_u d``;
the attacker solves

    max d' V d   subject to   d' W d <= eta,   ||d||^2 <= fbar^2      (26)

with ``W = G' S^{-1} G`` and ``V = Gamma_u' Gamma_u`` (equation (25)), or with
their finite-horizon counterparts ``W_k``, ``V_k`` (Section 6.3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

from ._linalg import Array, as_int, as_matrix, as_vector, spectral_radius
from .detection import signature_matrix, window_signature_matrix
from .filter import SteadyState
from .model import QuadraticOutputSystem

__all__ = ["damage_map", "attack_matrices", "damage_to_detection_ratio", "perfect_stealth",
           "AttackSolution", "optimal_attack", "Certificate", "placement_certificate",
           "dictionary_certificate", "second_order_noncentrality"]


def damage_map(system: QuadraticOutputSystem, S_u: ArrayLike, horizon: int | None = None) -> Array:
    """Damage channel ``Gamma_u = S_u (I - A)^{-1} B_d`` or ``Gamma_{u,k} = S_u sum_{i<k} A^i B_d``.

    Parameters
    ----------
    S_u : (q, n) array_like
        Selects the physical quantity to protect (e.g. the displacements).
    horizon : int, optional
        ``k`` (samples since the onset) for the finite-horizon damage; default
        steady state, which needs (A5).
    """
    A, Bd, n = system.A, system.Bd, system.n
    S_u = as_matrix("S_u", S_u, (None, n), vector="row")
    if horizon is not None:
        horizon = as_int("horizon", horizon, 0)
    schur = spectral_radius(A) < 1.0
    if horizon is None:
        if not schur:
            raise ValueError("A is not Schur: (A5) fails; give a finite horizon")
        return S_u @ np.linalg.solve(np.eye(n) - A, Bd)
    if schur:
        return S_u @ ((np.eye(n) - np.linalg.matrix_power(A, int(horizon)))
                      @ np.linalg.solve(np.eye(n) - A, Bd))
    acc, term = np.zeros_like(Bd), Bd.copy()
    for _ in range(int(horizon)):
        acc += term
        term = A @ term
    return S_u @ acc


def attack_matrices(ss: SteadyState, S_u: ArrayLike, horizon: int | None = None,
                    window: int | None = None) -> tuple[Array, Array]:
    """Detection and damage Gram matrices ``(W, V)`` of equation (25), or ``(W_k, V_k)``.

    Steady state: ``W = G' S^{-1} G`` with ``G = C*(I - F)^{-1} B_d``, so that
    ``d' W d`` is the per-sample noncentrality.  Finite horizon (Section 6.3):
    ``W_k = M G_k' S^{-1} G_k`` with the window signature ``G_k`` of the
    window of ``M`` samples closing ``k = horizon`` steps after the onset, a
    budget on ``delta_M``; ``V_k`` is the terminal damage.
    """
    Si = np.linalg.inv(ss.S)
    if horizon is None:
        Gs = signature_matrix(ss)
        W = Gs.T @ Si @ Gs
    else:
        if window is None:
            raise ValueError("a finite horizon needs the window length M")
        Gs = window_signature_matrix(ss, int(horizon), int(window))
        W = window * Gs.T @ Si @ Gs
    Gu = damage_map(ss.system, S_u, horizon)
    return 0.5 * (W + W.T), Gu.T @ Gu


def _kernel_split(W: Array, rtol: float) -> tuple[Array, Array, Array]:
    w, U = np.linalg.eigh(0.5 * (W + W.T))
    tol = rtol * max(abs(w).max(), np.finfo(float).tiny)
    return U[:, w > tol], w[w > tol], U[:, w <= tol]


def damage_to_detection_ratio(V: ArrayLike, W: ArrayLike, *,
                              rtol: float = 1e-10) -> tuple[float, Array]:
    """Supremum of ``d'Vd / d'Wd`` over ``d'Wd > 0`` and a maximizing direction (Theorem 1).

    Finite (``lambda_max(V, W)`` on ``(ker W)^perp``) when ``ker W`` is inside
    ``ker V``; otherwise ``inf``, returned with a direction of ``ker W`` that
    does damage.  ``W`` eigenvalues below ``rtol`` times the largest count as
    zero.
    """
    V = np.asarray(V, dtype=float)
    Ur, wr, U0 = _kernel_split(np.asarray(W, dtype=float), rtol)
    if wr.size == 0:
        raise ValueError("W = 0: every direction is undetectable")
    if U0.shape[1]:
        val, d = perfect_stealth(V, W, 1.0, rtol=rtol)
        if val > rtol * max(np.linalg.eigvalsh(V).max(), np.finfo(float).tiny):
            return float("inf"), d
    lam, Z = eigh(Ur.T @ V @ Ur, np.diag(wr))
    d = Ur @ Z[:, -1]
    return float(lam[-1]), d / np.linalg.norm(d)


def perfect_stealth(V: ArrayLike, W: ArrayLike, fbar: float, *,
                    rtol: float = 1e-10) -> tuple[float, Array]:
    """Value ``fbar^2 lambda_max(Pi V Pi)`` of (26) at ``eta = 0`` and its attack (Theorem 1).

    ``Pi`` projects onto ``ker W``, the undetectable set; the attack has norm
    ``fbar`` (zero if ``ker W = {0}``).
    """
    V = np.asarray(V, dtype=float)
    _, _, U0 = _kernel_split(np.asarray(W, dtype=float), rtol)
    if U0.shape[1] == 0:
        return 0.0, np.zeros(V.shape[0])
    lam, Z = np.linalg.eigh(U0.T @ V @ U0)
    return float(fbar**2 * max(lam[-1], 0.0)), fbar * (U0 @ Z[:, -1])


@dataclass(frozen=True)
class AttackSolution:
    """Solution of the attacker problem (26), from :func:`optimal_attack`.

    Attributes
    ----------
    value : float
        Damage ``d' V d`` of the returned feasible attack ``d``.
    upper_bound : float
        Value of the Lagrangian dual of the exact relaxation (27); equals the
        optimum, so ``upper_bound - value`` measures the numerical accuracy.
    d : (n_d,) ndarray
        Attack, with ``d'Wd <= eta`` and ``||d|| <= fbar``.
    multiplier : float
        Optimal multiplier ``mu`` of the detection budget.
    """

    value: float
    upper_bound: float
    d: Array
    multiplier: float


def optimal_attack(V: ArrayLike, W: ArrayLike, eta: float, fbar: float, *,
                   rtol: float = 1e-10) -> AttackSolution:
    """Most damaging attack under a detection and a force budget, problem (26).

    The relaxation (27) is exact (Section 6.1) and strictly feasible for
    ``eta > 0``, so its value equals that of its Lagrangian dual
    ``min_{mu >= 0} mu eta + fbar^2 max(lambda_max(V - mu W), 0)``, a convex
    problem in one variable solved here without an SDP solver.  The attack is
    then recovered from the top eigenspace of ``V - mu W``.  With the
    ``[sdp]`` extra the same value can be checked with cvxpy, as the paper's
    ``src/sdp_check.py`` does.
    """
    V = 0.5 * (np.asarray(V, dtype=float) + np.asarray(V, dtype=float).T)
    W = 0.5 * (np.asarray(W, dtype=float) + np.asarray(W, dtype=float).T)
    if eta < 0 or fbar <= 0:
        raise ValueError("need eta >= 0 and fbar > 0")
    if eta == 0:
        val, d = perfect_stealth(V, W, fbar, rtol=rtol)
        return AttackSolution(val, val, d, float("inf"))

    def dual(mu: float) -> float:
        return mu * eta + fbar**2 * max(np.linalg.eigvalsh(V - mu * W)[-1], 0.0)

    hi = dual(0.0) / eta
    if hi > 0:
        res = minimize_scalar(dual, bounds=(0.0, hi), method="bounded",
                              options={"xatol": 1e-13 * hi, "maxiter": 2000})
        mu = float(res.x) if res.fun <= dual(0.0) else 0.0
    else:
        mu = 0.0
    ub = dual(mu)
    # recover a feasible attack from the top eigenspace of V - mu W
    lam, Z = np.linalg.eigh(V - mu * W)
    scale = max(abs(lam).max(), np.finfo(float).tiny)
    E = Z[:, lam >= lam[-1] - 1e-7 * scale]
    wE, ZE = np.linalg.eigh(E.T @ W @ E)
    u_lo, u_hi = E @ ZE[:, 0], E @ ZE[:, -1]
    cands = [u_lo, u_hi]
    t = eta / fbar**2
    if wE[0] < t < wE[-1]:
        s2 = (t - wE[0]) / (wE[-1] - wE[0])
        cands.append(np.sqrt(1 - s2) * u_lo + np.sqrt(s2) * u_hi)
    best, d_best = -np.inf, np.zeros(V.shape[0])
    for u in cands:
        u = u / np.linalg.norm(u)
        wu = u @ W @ u
        a2 = fbar**2 if wu <= 0 else min(fbar**2, eta / wu)
        d = np.sqrt(a2) * u
        if d @ V @ d > best:
            best, d_best = float(d @ V @ d), d
    return AttackSolution(best, float(ub), d_best, mu)


@dataclass(frozen=True)
class Certificate:
    """Placement certificate (Proposition 9, Remark 6).

    Attributes
    ----------
    Phi : float
        Worst damage-to-detection ratio over detectable directions.
    Psi : float
        Worst damage of a perfectly stealthy unit attack.
    J_star : float
        Optimal attacker damage at budgets ``(eta, fbar)``.
    blind : int
        Dimension of ``ker W`` (subspace form) or number of blind rays
        (dictionary form).
    """

    Phi: float
    Psi: float
    J_star: float
    blind: int


def placement_certificate(V: ArrayLike, W: ArrayLike, eta: float, fbar: float, *,
                          rtol: float = 1e-10) -> Certificate:
    """Subspace placement certificate ``(Phi, Psi, J*)`` of Proposition 9.

    ``Psi = lambda_max(Pi V Pi)`` with ``Pi`` the projector onto ``ker W``;
    ``Phi = lambda_max(V, W)`` if ``Psi = 0``, else ``inf``; ``J*`` solves (26).
    Compare placements with the same number of channels: a robust placement
    minimizes ``Phi`` subject to ``Psi = 0`` or, in general, ``J*``.
    """
    Psi, _ = perfect_stealth(V, W, 1.0, rtol=rtol)
    Phi, _ = damage_to_detection_ratio(V, W, rtol=rtol)
    blind = _kernel_split(np.asarray(W, dtype=float), rtol)[2].shape[1]
    return Certificate(Phi, Psi, optimal_attack(V, W, eta, fbar, rtol=rtol).value, blind)


def dictionary_certificate(r: ArrayLike, J: ArrayLike, eta: float, fbar: float = 1.0,
                           tau: float = 1e-3) -> Certificate:
    """Dictionary form of the certificate (Remark 6), attacker restricted to unit rays ``d_p``.

    Parameters
    ----------
    r : (n_D,) array_like
        Detectability ``r_p = d_p' W d_p`` of every ray.
    J : (n_D,) array_like
        Damage ``J(d_p) = d_p' V d_p``.
    eta, fbar : float
        Detection and force budgets.
    tau : float
        Blindness tolerance as a fraction of ``max_p r_p``.

    Notes
    -----
    These are lower bounds on the subspace quantities; ``Psi_D = 0`` does not
    certify ``Psi = 0``.
    """
    r = np.asarray(r, dtype=float).ravel()
    J = np.asarray(J, dtype=float).ravel()
    if r.shape != J.shape or r.size == 0:
        raise ValueError(f"r and J must be nonempty and of the same length (got {r.size} and {J.size})")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J))):
        raise ValueError("r and J must be finite")
    if np.any(r < 0):
        raise ValueError("detectabilities r must be nonnegative")
    if r.max() == 0.0:
        raise ValueError("all detectabilities r_p are zero: every ray is blind, the tolerance tau "
                         "is relative to max r_p and the certificate is undefined (Phi_D = 0 "
                         "trivially, Psi_D = max J)")
    det = r / r.max() > tau
    Phi = float((J[det] / r[det]).max()) if det.any() else float("inf")
    Psi = float(J[~det].max()) if (~det).any() else 0.0
    cap = np.where(r > 0, eta / np.maximum(r, 1e-300), np.inf)  # blind ray: only the force budget binds
    Jst = float(np.max(J * np.minimum(cap, fbar**2)))
    return Certificate(Phi, Psi, Jst, int((~det).sum()))


def second_order_noncentrality(ss: SteadyState, d: ArrayLike) -> float:
    """Per-sample noncentrality per ``a^4`` of a first-order stealthy attack ``a d`` (Proposition 8(ii)).

    Returns ``1/4 q' L_b' S^{-1} L_b q`` with ``q_j = nu' Q_j nu`` and
    ``nu = (I - F)^{-1} B_d d``, the steady prediction-error mean, which equals
    ``Gamma d`` for ``d`` in ``ker W`` (Lemma 2); ``a^4`` times it is the
    noncentrality per sample of equation (28).  Zero under collocation
    (Proposition 8(i)).
    """
    system = ss.system
    nu = np.linalg.solve(np.eye(system.n) - ss.F, system.Bd @ as_vector("d", d, system.Bd.shape[1]))
    if system.rank_one:
        q = system.kappa * (system.G @ nu) ** 2
    else:
        q = np.einsum("a,jab,b->j", nu, system.Q, nu)
    Lq = ss.bias_gain @ q
    return float(0.25 * Lq @ np.linalg.solve(ss.S, Lq))
