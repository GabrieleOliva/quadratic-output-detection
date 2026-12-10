"""qod: detection, localization and attack analysis for linear systems with quadratic outputs.

Library companion of the paper

    G. Oliva, C. Fioravanti, M. Menci, B. Mazzá, M. Vasta, R. Setola,
    "Innovation-based detection and localization of persistent disturbances in
    linear systems with quadratic outputs, motivated by submarine-cable
    monitoring", European Journal of Control (submitted), 2026.

Equation, proposition and section numbers in the docstrings refer to that
paper.  See ``docs/library.md`` for a user guide.
"""
from .attacker import (AttackSolution, Certificate, attack_matrices, damage_map,
                       damage_to_detection_ratio, dictionary_certificate, optimal_attack,
                       perfect_stealth, placement_certificate, second_order_noncentrality)
from .blindspots import (NearCollocationBound, channel_gains, collocation_defect,
                         gain_free_residual, kernel_basis, largest_principal_angle,
                         near_collocation_bound, steady_map, undetectable_subspace)
from .detection import (BiasRejection, WindowedChiSquare, bonferroni_threshold, chi2_threshold,
                        detectability, detection_probability, noncentrality, signature_matrix,
                        transient_signature_matrix, window_signature_matrix)
from .filter import (ExtendedKalmanFilter, FilterStep, SteadyState, centring_diagnostics,
                     steady_state)
from .localization import GLRLocalizer, glr_scores, signature_angles
from .model import AssumptionReport, QuadraticOutputSystem, simulate
from .monitor import MonitorResult, calibrate_threshold, run_monitor

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # model
    "QuadraticOutputSystem", "AssumptionReport", "simulate",
    # filter
    "SteadyState", "steady_state", "centring_diagnostics", "FilterStep", "ExtendedKalmanFilter",
    # detection
    "chi2_threshold", "bonferroni_threshold", "WindowedChiSquare", "signature_matrix",
    "transient_signature_matrix", "window_signature_matrix", "detectability", "noncentrality",
    "detection_probability", "BiasRejection",
    # localization
    "glr_scores", "signature_angles", "GLRLocalizer",
    # blind spots
    "kernel_basis", "largest_principal_angle", "steady_map", "undetectable_subspace",
    "gain_free_residual", "channel_gains", "collocation_defect", "NearCollocationBound",
    "near_collocation_bound",
    # attacker
    "damage_map", "attack_matrices", "damage_to_detection_ratio", "perfect_stealth",
    "AttackSolution", "optimal_attack", "Certificate", "placement_certificate",
    "dictionary_certificate", "second_order_noncentrality",
    # monitor
    "MonitorResult", "run_monitor", "calibrate_threshold",
]
