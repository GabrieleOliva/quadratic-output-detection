"""The tensioned-cable benchmark of Section 3 of the paper, as a model builder.

A cable of length ``L`` laid along a plan-view parabola with end slopes
``+/- alpha_max``; ``N`` interior finite-difference nodes, state
``x = [u; u_dot]`` (``n = 2N``), exact zero-order-hold discretization, input
``d`` = nodal transverse force density [N/m] (a force ``F`` [N] on one node is
the density ``F / dx``).  The ``m`` strain channels have the rank-one form (5)

    y_j = kappa (ell_j' x + 1/2 (g_j' x)^2) + omega_j,   ell_j = alpha_j g_j,

with ``g_j`` the gauge-slope row of one cell and ``alpha_j`` the reference slope
at the gauge (collocated sensing, equation (6)).  The construction is the one
of ``src/cable_model.py`` and ``src/engine.py`` of the paper repository,
operation by operation, so the matrices are identical.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from .._linalg import Array
from ..model import QuadraticOutputSystem

__all__ = ["CableConfig", "CableBenchmark"]


@dataclass(frozen=True)
class CableConfig:
    """Physical and sensing parameters (nominal values of the paper, SI units)."""

    length: float = 1000.0                     # L [m]
    nodes: int = 40                            # N interior nodes
    time_step: float = 0.02                    # Delta t [s]
    mass_density: float = 15.0                 # rho, structural + added mass [kg/m]
    tension: float = 4.0e4                     # T [N]
    distributed_damping: float = 50.0          # c_d [N s/m^2]
    axial_stiffness: float = 1.0e7             # EA [N]; T_eff = T + EA b(xi)^2
    discretization: str = "zoh"                # "zoh" (exact) or "euler"
    channels: int = 10                         # m
    transduction: float = 0.78                 # kappa
    reference_slope_max: float = 0.10          # alpha_max
    process_density_variance: float = 20.0     # Sigma_w = this * I_N [(N/m)^2]
    measurement_variance: float = 1.0e-12      # R = this * I_m


class CableBenchmark:
    """Cable benchmark with its quadratic-output system.

    Parameters
    ----------
    config : CableConfig, optional
        Parameters; keyword ``overrides`` replace single fields.
    channel_indices : (m,) array_like of int, optional
        Interval-start node index (0-based, ``0..N-2``) of each gauge; default
        uniform, ``j * (N // m)``.
    fibre_offset : float, default 0
        Lateral fibre offset ``r`` [m]: the linear rows become
        ``alpha_j g_j + r d_j`` (bending strain, non-collocated sensing).
    ell : (m, N) array_like, optional
        Linear rows acting on the displacement, replacing the collocated ones.
    quad_scale : float, default 1
        Multiplies the curvatures (robustness studies only).

    Attributes
    ----------
    system : QuadraticOutputSystem
        The model, ready for :mod:`qod`.
    xgrid : (N,) ndarray
        Node positions [m].
    alpha : (m,) ndarray
        Reference slopes ``alpha_j``.
    gauge : (m, N) ndarray
        Gauge-slope rows acting on the displacement.
    """

    def __init__(self, config: CableConfig | None = None,
                 channel_indices: ArrayLike | None = None, *, fibre_offset: float = 0.0,
                 ell: ArrayLike | None = None, quad_scale: float = 1.0, **overrides) -> None:
        cfg = CableConfig() if config is None else config
        if overrides:
            cfg = replace(cfg, **overrides)
        self.config = cfg
        N = cfg.nodes
        self.N, self.n = N, 2 * N
        self.dx = cfg.length / (N + 1)
        self.dt = cfg.time_step
        self.xgrid = (np.arange(N) + 1) * self.dx
        self.Ac, self.Bc = self._continuous()
        self.A, self.Bd = _discretize(self.Ac, self.Bc, cfg.time_step, cfg.discretization)

        if channel_indices is None:
            spacing = N // cfg.channels
            channel_indices = np.array([j * spacing for j in range(cfg.channels)], dtype=int)
        self.channel_indices = np.asarray(channel_indices, dtype=int)
        self.gauge = _make_gauge(self.channel_indices, N, cfg.length)
        self.m = self.gauge.shape[0]
        xr = (np.arange(N) + 1) * cfg.length / (N + 1)     # as src/cable_model.py, bit for bit
        self.reference_displacement = cfg.reference_slope_max * xr * (1.0 - xr / cfg.length)
        self.alpha = self.gauge @ self.reference_displacement
        if np.any(np.isclose(self.alpha, 0.0, atol=1.0e-12)):
            raise ValueError("a channel lies at a zero-slope point of the reference shape; "
                             "move the gauge")
        ell_c = np.diag(self.alpha) @ self.gauge
        if ell is not None:
            self.ell = np.asarray(ell, dtype=float)
        elif fibre_offset:
            self.ell = ell_c + fibre_offset * self.curvature_rows()
        else:
            self.ell = ell_c
        self.Sigma_w = cfg.process_density_variance * np.eye(N)
        self.R = cfg.measurement_variance * np.eye(self.m)
        zeros = np.zeros((self.m, N))
        kap = cfg.transduction
        self.system = QuadraticOutputSystem(
            self.A, self.Bd, np.hstack([kap * self.ell, zeros]),
            G=np.hstack([self.gauge, zeros]), kappa=kap * float(quad_scale),
            Sigma_w=self.Sigma_w, R=self.R)

    def _continuous(self) -> tuple[Array, Array]:
        cfg, N, dx = self.config, self.N, self.dx
        d2 = (np.diag(-2.0 * np.ones(N)) + np.diag(np.ones(N - 1), 1)
              + np.diag(np.ones(N - 1), -1)) / dx**2
        if cfg.axial_stiffness == 0.0:
            dyn = (cfg.tension / cfg.mass_density) * d2
        else:
            mid = (np.arange(N + 1) + 0.5) * dx
            t_eff = cfg.tension + cfg.axial_stiffness * (
                cfg.reference_slope_max * (1.0 - 2.0 * mid / cfg.length)) ** 2
            dm = (np.eye(N + 1, N) - np.eye(N + 1, N, -1)) / dx
            dyn = -((dm.T * t_eff) @ dm) / cfg.mass_density
        Ac = np.block([[np.zeros((N, N)), np.eye(N)],
                       [dyn, -(cfg.distributed_damping / cfg.mass_density) * np.eye(N)]])
        Bc = np.block([[np.zeros((N, N))], [np.eye(N) / cfg.mass_density]])
        return Ac, Bc

    # ------------------------------------------------------------ helpers
    @property
    def channel_positions(self) -> Array:
        """Position [m] of the start node of every gauge interval."""
        return (self.channel_indices + 1) * self.dx

    @property
    def displacement_selector(self) -> Array:
        """``S_u = [I_N 0]``, the damage selector of Section 6 (displacements)."""
        return np.hstack([np.eye(self.N), np.zeros((self.N, self.N))])

    def curvature_rows(self) -> Array:
        """Gauge-averaged curvature rows ``d_j`` (fibre-offset sensing), shape ``(m, N)``."""
        N, L = self.N, self.config.length
        rows = np.zeros((self.m, N))
        for row, i in enumerate(self.channel_indices):
            left = _make_gauge([max(i - 1, 0)], N, L)[0]
            right = _make_gauge([min(i + 1, N - 2)], N, L)[0]
            rows[row] = (right - left) / (2.0 * self.dx)
        return rows

    def point_pattern(self, position: float) -> Array:
        """Unit force-density pattern of a point load at ``position`` [m].

        Linear interpolation between the two neighbouring nodes.
        """
        x = self.xgrid
        f = np.zeros(self.N)
        if position <= x[0]:
            f[0] = 1.0
        elif position >= x[-1]:
            f[-1] = 1.0
        else:
            up = int(np.searchsorted(x, position))
            lo = up - 1
            w = (position - x[lo]) / (x[up] - x[lo])
            f[lo], f[up] = 1.0 - w, w
        return f

    def dictionary(self, per_cell: int = 2) -> tuple[Array, Array]:
        """Point-load dictionary: the nodes plus ``per_cell - 1`` points per cell.

        Returns ``(positions, D)`` with ``D`` of shape ``(N, n_D)``.
        """
        x = self.xgrid
        pos = np.linspace(x[0], x[-1], per_cell * (self.N - 1) + 1)
        return pos, np.stack([self.point_pattern(p) for p in pos], axis=1)

    def equilibrium(self, force_density: ArrayLike) -> Array:
        """Static state ``(I - A)^{-1} B_d f`` under a constant force density ``f`` [N/m]."""
        ImA_inv = np.linalg.inv(np.eye(self.n) - self.A)
        return ImA_inv @ (self.Bd @ np.asarray(force_density, dtype=float))

    def sinusoidal_preload(self, max_slope: float, sign: float = 1.0) -> Array:
        """Half-sine static force density [N/m] scaled so that its steady state has the
        given maximum gauge slope (the preload of the paper); the operating point is
        ``equilibrium(f)``."""
        shape = np.sin(np.pi * (np.arange(self.N) + 1) / (self.N + 1))
        xu = self.equilibrium(shape)
        return sign * (max_slope / np.abs(self.gauge @ xu[:self.N]).max()) * shape


def _make_gauge(indices: ArrayLike, nodes: int, length: float) -> Array:
    indices = np.asarray(indices, dtype=int)
    dx = length / (nodes + 1)
    gauge = np.zeros((indices.size, nodes))
    for row, index in enumerate(indices):
        if index < 0 or index >= nodes - 1:
            raise ValueError(f"gauge interval index {index} outside [0, {nodes - 2}]")
        gauge[row, index] = -1.0 / dx
        gauge[row, index + 1] = 1.0 / dx
    return gauge


def _discretize(Ac: Array, Bc: Array, dt: float, scheme: str) -> tuple[Array, Array]:
    n, p = Bc.shape
    if scheme == "euler":
        return np.eye(n) + dt * Ac, dt * Bc
    if scheme == "zoh":
        block = np.zeros((n + p, n + p))
        block[:n, :n] = Ac
        block[:n, n:] = Bc
        E = expm(block * dt)
        return E[:n, :n], E[:n, n:]
    raise ValueError(f"unknown discretization {scheme!r}")
