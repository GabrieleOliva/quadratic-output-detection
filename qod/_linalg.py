"""Small linear-algebra helpers shared by the modules of :mod:`qod` (private)."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _real(name: str, value) -> Array:
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real, got a complex array")
    try:
        return np.array(arr, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real numeric array") from None


def as_matrix(name: str, value, shape: tuple[int | None, int | None] | None = None, *,
              vector: str | None = None) -> Array:
    """Convert ``value`` to a real 2-D float array and check its shape.

    Shape rule of the library: matrices are 2-D; a scalar becomes a 1 x 1
    matrix; a 1-D array becomes a column (``vector="column"``, e.g. ``Bd`` with
    one disturbance) or a row (``vector="row"``, e.g. ``C`` with one channel)
    only where the argument allows it.
    """
    arr = _real(name, value)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1 and vector == "column":
        arr = arr[:, None]
    elif arr.ndim == 1 and vector == "row":
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {arr.shape}")
    if shape is not None:
        for axis, expected in enumerate(shape):
            if expected is not None and arr.shape[axis] != expected:
                raise ValueError(
                    f"{name} has shape {arr.shape}; dimension {axis} must be {expected}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite entries")
    return arr


def as_vector(name: str, value, size: int) -> Array:
    """Convert ``value`` to a real 1-D float array of length ``size`` (a scalar if size 1)."""
    arr = _real(name, value)
    if arr.ndim == 0 and size == 1:
        arr = arr.reshape(1)
    if arr.ndim != 1 or arr.shape[0] != size:
        raise ValueError(f"{name} must be a vector of length {size}, got shape {arr.shape}")
    return arr


def as_int(name: str, value, minimum: int) -> int:
    """Check that ``value`` is an integer (not a float with a fraction) >= ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not float(value).is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    v = int(value)
    if v < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {v}")
    return v


def resolvent_I_minus_A(A: Array, what: str) -> None:
    """Raise a clear error if ``I - A`` is singular (an eigenvalue of ``A`` at one)."""
    n = A.shape[0]
    if np.linalg.cond(np.eye(n) - A) > 1.0 / (1e3 * np.finfo(float).eps):
        raise ValueError(f"{what} needs I - A invertible, but A has an eigenvalue at 1 "
                         "(an integrator or random walk): this steady-state quantity does not "
                         "exist; see assumption (A5)")


def spectral_radius(M: Array) -> float:
    """Largest modulus of the eigenvalues of ``M``."""
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def psd_sqrt(P: Array) -> Array:
    """A square root ``L`` with ``L @ L.T == P`` for a symmetric PSD ``P``."""
    w, V = np.linalg.eigh(0.5 * (P + P.T))
    return V * np.sqrt(np.clip(w, 0.0, None))


def kernel_basis(X: Array, rtol: float = 1e-10) -> Array:
    """Orthonormal basis (columns) of the null space of ``X``.

    Singular values below ``rtol`` times the largest one count as zero, the
    rule used by the paper scripts.
    """
    X = np.atleast_2d(X)
    _, s, Vt = np.linalg.svd(X)
    smax = s.max() if s.size else 0.0
    r = int(np.sum(s > rtol * smax)) if smax > 0 else 0
    return Vt[r:].T


def largest_principal_angle(B1: Array, B2: Array) -> float:
    """Largest principal angle, in degrees, between the column spaces of two bases.

    Returns 90 degrees when the two subspaces have different dimensions.
    """
    if B1.shape[1] != B2.shape[1]:
        return 90.0
    if B1.shape[1] == 0:
        return 0.0
    Q1, _ = np.linalg.qr(B1)
    Q2, _ = np.linalg.qr(B2)
    sv = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.degrees(np.arccos(np.clip(sv.min(), -1.0, 1.0))))


def pbh_detectable(A: Array, C: Array, tol: float = 1e-9) -> bool:
    """Popov-Belevitch-Hautus test of detectability of the pair ``(A, C)``.

    Every eigenvalue of ``A`` with modulus at least one must be observable:
    ``rank [A - lambda I; C] = n``.
    """
    n = A.shape[0]
    for lam in np.linalg.eigvals(A):
        if abs(lam) >= 1.0 - tol:
            M = np.vstack([A - lam * np.eye(n), C])
            if np.linalg.matrix_rank(M, tol=tol * max(1.0, np.linalg.norm(M))) < n:
                return False
    return True
