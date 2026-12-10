"""Shared cable-model construction and numerical checks.

The simulation scripts import this module so that the plant, channel geometry,
noise convention and steady-state filter are defined in one place.

The input vector is a sample of transverse force density [N/m]. A physical
force assigned to one finite-difference cell must therefore be divided by the
cell width before it is passed to the model.

Nominal plant.  The benchmark is a tensioned cable laid along a plan-view
parabola u_bar(xi) = alpha_max xi (1 - xi/L), with slope
b(xi) = alpha_max (1 - 2 xi/L), transverse displacement u and the local axial
closure.  The first-order extension of the curved cable adds the incremental
tension Delta T = EA b u_xi to the pretension, which gives the linear model

    rho u_tt = d/dxi[ T_eff(xi) u_xi ] - c_d u_t + f,
    T_eff(xi) = T + EA b(xi)^2,

with EA = ``axial_stiffness`` (nominal 1e7 N; EA = 0 is the constant-tension
string).  T_eff is evaluated at the N + 1 cell midpoints and the stiffness
operator is K = D_m' diag(T_eff) D_m, with D_m the (N+1) x N first
differences and u_0 = u_{N+1} = 0, so that

    rho u_tt = -K u - c_d u_t + f        (K in N/m^2, f in N/m).

The time discretization is the exact zero-order hold (``discretization =
"zoh"``, nominal): the force density w is held constant over a step,
[A_d B_d; 0 I] = expm([A_c B_c; 0 0] dt).  ``discretization = "euler"`` gives
forward Euler, A_d = I + dt A_c, B_d = dt B_c; with ``axial_stiffness = 0`` and
forward Euler the model coincides with the constant-tension benchmark of the
submitted version.  Sigma_w (per sample) and R (per sample) do not depend on
the scheme.

This module writes no files.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_discrete_are
from scipy.stats import chi2


@dataclass(frozen=True)
class CableConfig:
    length: float = 1000.0
    nodes: int = 40
    time_step: float = 0.02
    mass_density: float = 15.0
    tension: float = 4.0e4
    distributed_damping: float = 50.0
    # incremental tension EA b u_xi of the curved cable: T_eff = T + EA b^2
    axial_stiffness: float = 1.0e7
    # "zoh" (exact zero-order hold, nominal) or "euler" (forward Euler)
    discretization: str = "zoh"
    channels: int = 10
    transduction: float = 0.78
    reference_slope_max: float = 0.10
    process_density_variance: float = 20.0
    # One-microstrain-class interrogator noise (FBG arrays): standard deviation
    # 1e-6 on the normalized reading, about 1.3 microstrain since the reading
    # is the strain times the transduction factor 0.78.  The noise-level study
    # also uses a standard deviation of 1e-5 (pessimistic) and a variance of
    # 1e-5 (standard deviation 3.2e-3), at which the innovation is essentially
    # pure measurement noise.
    measurement_variance: float = 1.0e-12
    # Mass split used only for the weight and friction estimates of the text:
    # rho = structural mass + hydrodynamic added mass (C_a = 1).
    structural_mass: float = 12.0
    added_mass: float = 3.0
    water_density: float = 1025.0


DEFAULT = CableConfig()


def make_gauge(indices, *, nodes=DEFAULT.nodes, length=DEFAULT.length):
    """Return gauge-slope rows for interval-start indices."""
    indices = np.asarray(indices, dtype=int)
    dx = length / (nodes + 1)
    gauge = np.zeros((indices.size, nodes))
    for row, index in enumerate(indices):
        if index < 0 or index >= nodes - 1:
            raise ValueError(f"gauge interval index {index} outside [0, {nodes - 2}]")
        gauge[row, index] = -1.0 / dx
        gauge[row, index + 1] = 1.0 / dx
    return gauge


def parabolic_reference_shape(config=DEFAULT):
    """Return a pre-curved reference configuration and its gauge slopes.

    The reference centreline is

        u_bar(x) = alpha_max * x * (1 - x/L),

    whose end slopes are +/- ``alpha_max`` and whose midspan route offset is
    ``alpha_max*L/4``.  The curvature lies in the horizontal seabed plane, so
    this is a plan-view route bend, not a gravitational sag.
    Linearizing the incremental von Karman strain about
    this configuration gives ``alpha_j * g_j u + 0.5*(g_j u)**2`` on gauge j.
    """
    xgrid = (np.arange(config.nodes) + 1) * config.length / (config.nodes + 1)
    displacement = (
        config.reference_slope_max
        * xgrid
        * (1.0 - xgrid / config.length)
    )
    return displacement


def reference_slope(config, x):
    """Slope b(x) = alpha_max (1 - 2x/L) of the plan-view reference route."""
    return config.reference_slope_max * (1.0 - 2.0 * np.asarray(x, float) / config.length)


def effective_tension(config, x):
    """T_eff(x) = T + EA b(x)^2 [N] of the first-order curved-cable model."""
    return config.tension + config.axial_stiffness * reference_slope(config, x) ** 2


def difference_matrix(nodes, dx):
    """(N+1) x N first differences of the cells, u_0 = u_{N+1} = 0."""
    return (np.eye(nodes + 1, nodes) - np.eye(nodes + 1, nodes, -1)) / dx


def stiffness_operator(config=DEFAULT):
    """Return (K, T_eff at the cell midpoints, D2).

    K = D_m' diag(T_eff) D_m [N/m^2], so that rho u_tt = -K u - c_d u_t + f.
    With EA = 0 it is formed as -T D2, the constant-tension operator of the
    submitted version (bit for bit).
    """
    n = config.nodes
    dx = config.length / (n + 1)
    second_difference = (
        np.diag(-2.0 * np.ones(n))
        + np.diag(np.ones(n - 1), 1)
        + np.diag(np.ones(n - 1), -1)
    ) / dx**2
    midpoints = (np.arange(n + 1) + 0.5) * dx
    t_eff = effective_tension(config, midpoints)
    if config.axial_stiffness == 0.0:
        stiffness = -config.tension * second_difference
    else:
        dm = difference_matrix(n, dx)
        stiffness = (dm.T * t_eff) @ dm
    return stiffness, t_eff, second_difference


def discretize(continuous, density_input, time_step, scheme):
    """(A_d, B_d) of the continuous pair, "zoh" (exact) or "euler"."""
    n, p = density_input.shape
    if scheme == "euler":
        return np.eye(n) + time_step * continuous, time_step * density_input
    if scheme == "zoh":
        block = np.zeros((n + p, n + p))
        block[:n, :n] = continuous
        block[:n, n:] = density_input
        exponential = expm(block * time_step)
        return exponential[:n, :n], exponential[:n, n:]
    raise ValueError(f"unknown discretization {scheme!r}")


def build_model(config=DEFAULT, channel_indices=None):
    """Construct the plant and pre-curved, slope-collocated strain channels."""
    n = config.nodes
    dx = config.length / (n + 1)
    stiffness, t_eff, second_difference = stiffness_operator(config)
    if config.axial_stiffness == 0.0:
        dynamic_stiffness = (config.tension / config.mass_density) * second_difference
    else:
        dynamic_stiffness = -stiffness / config.mass_density
    continuous = np.block(
        [
            [np.zeros((n, n)), np.eye(n)],
            [
                dynamic_stiffness,
                -(config.distributed_damping / config.mass_density) * np.eye(n),
            ],
        ]
    )
    density_input = np.block(
        [[np.zeros((n, n))], [np.eye(n) / config.mass_density]]
    )
    discrete, discrete_input = discretize(
        continuous, density_input, config.time_step, config.discretization
    )

    if channel_indices is None:
        spacing = n // config.channels
        channel_indices = np.array(
            [j * spacing for j in range(config.channels)], dtype=int
        )
    else:
        channel_indices = np.asarray(channel_indices, dtype=int)
    gauge = make_gauge(
        channel_indices, nodes=n, length=config.length
    )
    reference_displacement = parabolic_reference_shape(config)
    reference_slopes = gauge @ reference_displacement
    if np.any(np.isclose(reference_slopes, 0.0, atol=1.0e-12)):
        raise ValueError(
            "a channel lies at a zero-slope point of the reference shape; "
            "move the gauge or choose a different reference configuration"
        )
    linear_sensitivity = np.diag(reference_slopes) @ gauge
    process_covariance = (
        config.process_density_variance * np.eye(n)
    )
    measurement_covariance = (
        config.measurement_variance * np.eye(channel_indices.size)
    )
    return {
        "config": config,
        "dx": dx,
        "D2": second_difference,
        "K": stiffness,
        "T_eff": t_eff,
        "Ac": continuous,
        "Bc": density_input,
        "Ad": discrete,
        "Bd": discrete_input,
        "channel_indices": channel_indices,
        "G": gauge,
        "ALPHA": reference_slopes,
        "ELL": linear_sensitivity,
        "reference_displacement": reference_displacement,
        "Sigma_w": process_covariance,
        "R": measurement_covariance,
        "xgrid": (np.arange(n) + 1) * dx,
    }


def output_matrix(model, ell=None, operating_state=None):
    """Return the quadratic-output Jacobian at an operating state."""
    config = model["config"]
    n = config.nodes
    gauge = model["G"]
    if ell is None:
        ell = model["ELL"]
    if operating_state is None:
        operating_state = np.zeros(2 * n)
    slopes = gauge @ operating_state[:n]
    return np.hstack(
        [
            config.transduction * (ell + np.diag(slopes) @ gauge),
            np.zeros((gauge.shape[0], n)),
        ]
    )


def steady_filter(model, output, measurement_covariance=None, *, tolerance=1e-9):
    """Return the stabilizing DARE prediction covariance, gain and innovation."""
    if measurement_covariance is None:
        measurement_covariance = model["R"]
    discrete = model["Ad"]
    density_input = model["Bd"]
    process = model["Sigma_w"]
    process_state_covariance = density_input @ process @ density_input.T
    prediction = solve_discrete_are(
        discrete.T,
        output.T,
        process_state_covariance,
        measurement_covariance,
    )
    innovation = output @ prediction @ output.T + measurement_covariance
    gain = np.linalg.solve(innovation, output @ prediction).T
    residual = (
        discrete @ prediction @ discrete.T
        - discrete
        @ prediction
        @ output.T
        @ np.linalg.solve(innovation, output @ prediction @ discrete.T)
        + process_state_covariance
        - prediction
    )
    relative_residual = np.linalg.norm(residual) / max(
        np.linalg.norm(prediction), 1.0
    )
    if relative_residual > tolerance:
        raise RuntimeError(
            f"DARE residual {relative_residual:.3e} exceeds {tolerance:.3e}"
        )
    return prediction, gain, innovation


def quadratic_reading(model, states, ell=None):
    """Noise-free channel readings for a batch of states (rows)."""
    config = model["config"]
    n = config.nodes
    gauge = model["G"]
    if ell is None:
        ell = model["ELL"]
    states = np.atleast_2d(states)
    slopes = states[:, :n] @ gauge.T
    return config.transduction * (states[:, :n] @ ell.T + 0.5 * slopes**2)


def jacobian_batch(model, states, ell=None):
    """Output Jacobians H(x) for a batch of states, shape (runs, m, 2n)."""
    config = model["config"]
    n = config.nodes
    gauge = model["G"]
    if ell is None:
        ell = model["ELL"]
    states = np.atleast_2d(states)
    slopes = states[:, :n] @ gauge.T
    rows = config.transduction * (ell[None, :, :] + slopes[:, :, None] * gauge[None, :, :])
    out = np.zeros((states.shape[0], gauge.shape[0], 2 * n))
    out[:, :, :n] = rows
    return out


def curvature_rows(model):
    """Gauge-averaged curvature operator for every channel (rows act on u).

    For a gauge spanning the cell [xi_i, xi_{i+1}], the mean curvature over the
    gauge is approximated by the difference of the slopes of the two adjacent
    cells divided by twice the cell width.  Used for the fibre-offset model of
    non-collocated sensing.
    """
    config = model["config"]
    n = config.nodes
    dx = model["dx"]
    rows = np.zeros((model["G"].shape[0], n))
    for row, i in enumerate(model["channel_indices"]):
        left = make_gauge([max(i - 1, 0)], nodes=n, length=config.length)[0]
        right = make_gauge([min(i + 1, n - 2)], nodes=n, length=config.length)[0]
        rows[row] = (right - left) / (2.0 * dx)
    return rows


def fibre_offset_sensitivity(model, offset):
    """Linear sensitivity of a fibre at lateral offset ``offset`` [m].

    A fibre bonded at distance r from the neutral axis, in the plane of the
    route bend, reads the membrane strain plus the bending strain r*u''.  The
    linear row becomes alpha_j g_j + r d_j, with d_j the curvature row, and is
    no longer parallel to the gauge row g_j that carries the quadratic term.
    """
    return model["ELL"] + offset * curvature_rows(model)


def submerged_weight(config=None):
    """Submerged weight per unit length [N/m] from the structural mass.

    For a circular section with added-mass coefficient 1 the displaced water
    mass per unit length equals the added mass, so the submerged weight is
    (structural mass - added mass) * g.
    """
    if config is None:
        config = DEFAULT
    return (config.structural_mass - config.added_mass) * 9.81


def continuum_static_displacement(config, left, right, density):
    """Continuum static deflection under a uniform patch load.

    Solves -(T_eff u')' = q on [0, L], u(0) = u(L) = 0, with q = ``density``
    on [left, right] and zero elsewhere, and T_eff = T + EA b^2 of the model.
    With Q(x) the load resultant on [0, x], T_eff u' = R0 - Q, so

        u(x) = int_0^x (R0 - Q(s)) / T_eff(s) ds,
        R0 = int_0^L Q/T_eff / int_0^L 1/T_eff,

    evaluated in closed form (T_eff is quadratic in x).  Returns a function of
    x (scalar or array).  With EA = 0 it is the piecewise-quadratic
    constant-tension solution.
    """
    length, tension = config.length, config.tension
    c = config.axial_stiffness * config.reference_slope_max**2

    if c == 0.0:
        def p0(x):
            return x / tension

        def p1(x):
            return x * x / (2.0 * tension)
    else:
        k, root = np.sqrt(c / tension), np.sqrt(c * tension)

        def p0(x):          # antiderivative of 1 / T_eff
            z = 1.0 - 2.0 * x / length
            return -0.5 * length * np.arctan(k * z) / root

        def p1(x):          # antiderivative of x / T_eff
            z = 1.0 - 2.0 * x / length
            return -0.25 * length**2 * (np.arctan(k * z) / root
                                        - np.log(tension + c * z * z) / (2.0 * c))

    def i0(a, b):
        return p0(b) - p0(a)

    def i1(a, b):
        return p1(b) - p1(a)

    width = right - left

    def load_integral(x):
        """int_0^x Q(s) / T_eff(s) ds."""
        x = np.asarray(x, dtype=float)
        xa = np.clip(x, left, right)
        inside = density * (i1(left, xa) - left * i0(left, xa))
        beyond = density * width * i0(right, np.maximum(x, right))
        return inside + beyond

    reaction = load_integral(length) / i0(0.0, length)

    def displacement(x):
        x = np.asarray(x, dtype=float)
        out = reaction * i0(0.0, x) - load_integral(x)
        return float(out) if out.ndim == 0 else out

    return displacement


def spectral_radius(matrix):
    """Return the maximum modulus of the matrix eigenvalues."""
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def forward_euler_stability_limit(continuous_matrix):
    """Return the largest stable forward-Euler step for a Hurwitz matrix.

    Diagnostic only: the nominal plant uses the exact (zero-order-hold)
    discretization, which is stable for every step.

    For each continuous-time eigenvalue ``lambda``, forward Euler requires
    ``|1 + dt*lambda| < 1``. The corresponding upper bound is
    ``-2*Re(lambda)/|lambda|^2``.
    """
    eigenvalues = np.linalg.eigvals(continuous_matrix)
    if np.any(np.real(eigenvalues) >= 0.0):
        raise ValueError("continuous matrix must be Hurwitz")
    bounds = -2.0 * np.real(eigenvalues) / np.abs(eigenvalues) ** 2
    return float(np.min(bounds))


def point_force_to_density(force, dx):
    """Convert a force [N] assigned to one grid cell to force density [N/m]."""
    return force / dx


def bonferroni_chi_square_threshold(
    channels, look_count, interval_false_alarm_probability
):
    """Return a conservative chi-square threshold for repeated monitoring.

    The local Gaussian calibration gives a chi-square tail probability for
    one window.  Allocating ``interval_false_alarm_probability / look_count``
    to each look makes the family-wise probability no larger than the requested
    interval value under the surrogate, without assuming independent windows.
    """
    if channels <= 0 or look_count <= 0:
        raise ValueError("channels and look_count must be positive")
    if not 0.0 < interval_false_alarm_probability < 1.0:
        raise ValueError("interval false-alarm probability must lie in (0, 1)")
    per_look_probability = interval_false_alarm_probability / look_count
    return float(chi2.ppf(1.0 - per_look_probability, channels))
