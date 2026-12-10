"""Window-length relevance of the curvature bias.

The bias beta is a fixed offset rather than noise, so averaging over a window of
length M leaves it untouched while shrinking the noise by sqrt(M). The windowed
statistic T_k = M ebar' S^-1 ebar therefore reads it as it would read a
persistent disturbance, with noncentrality

    delta_M = M beta' S^-1 beta,

and the window length at which that noncentrality reaches one unit,

    M* = 1 / (beta' S^-1 beta),

is a characteristic scale, not a threshold: the inflation of the false-alarm
rate grows smoothly through it.

Two things are computed here. First, the diagnostics of the laid cable of the
main study, including the open-loop ceiling and the insensitivity of the ratio
to the linear sensitivity ell_j. Second, the map from delta_M to the
false-alarm rate of the uncorrected statistic. That map is exact and
dimensionless: it depends only on the number of channels and on delta_M, so it
covers every instance of the class without reference to any particular
structure.

Outputs (in ../data/): window_inflation.csv (the inflation map, the table of
the paper on when the correction is needed), window_summary.csv and
window_robustness.csv (diagnostics of the laid cable, not quoted).
"""

import csv
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import chi2, ncx2

from cable_model import (
    DEFAULT,
    build_model,
    forward_euler_stability_limit,
    output_matrix,
    steady_filter,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

ALPHA = 0.005
NONCENTRALITIES = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)


def diagnostics(config):
    """Bias diagnostics at the zero-slope operating point."""
    model = build_model(config)
    nodes = config.nodes
    gauge = model["G"]
    output = output_matrix(model)
    prediction, _, innovation = steady_filter(model, output, model["R"])

    slope_variance = np.einsum(
        "ij,jk,ik->i", gauge, prediction[:nodes, :nodes], gauge
    )
    bias = 0.5 * config.transduction * slope_variance
    ratio = bias / np.sqrt(np.diag(innovation))
    quadratic_form = float(bias @ np.linalg.solve(innovation, bias))

    limit = forward_euler_stability_limit(model["Ac"])
    if config.discretization == "euler" and config.time_step >= limit:
        raise RuntimeError(
            f"time step {config.time_step} exceeds Euler limit {limit:.4f}"
        )
    return {
        "config": config,
        "rms_slope": float(np.median(np.sqrt(slope_variance))),
        "ratio": float(np.median(ratio)),
        "ratio_max": float(np.max(np.abs(ratio))),
        "quadratic_form": quadratic_form,
        "m_star": 1.0 / quadratic_form,
        "channels": gauge.shape[0],
    }


def ratio_for(config, ell=None, open_loop=False):
    """Median beta_j/sqrt(S_jj) for a given linear sensitivity.

    With ``open_loop`` the stabilizing prediction covariance is replaced by the
    stationary open-loop covariance. The latter is the state uncertainty with
    the measurements switched off and is reported as a conservative stress
    diagnostic; no monotonicity claim is made for the normalized ratio itself.
    """
    model = build_model(config)
    nodes = config.nodes
    gauge = model["G"]
    if ell is not None:
        model["ELL"] = ell(model)
    noise = model["R"]
    output = output_matrix(model)
    if open_loop:
        prediction = solve_discrete_lyapunov(
            model["Ad"], model["Bd"] @ model["Sigma_w"] @ model["Bd"].T
        )
        innovation = output @ prediction @ output.T + noise
    else:
        prediction, _, innovation = steady_filter(model, output, noise)
    slope_variance = np.einsum(
        "ij,jk,ik->i", gauge, prediction[:nodes, :nodes], gauge
    )
    bias = 0.5 * config.transduction * slope_variance
    signal = config.transduction**2 * slope_variance
    return (
        float(np.median(bias / np.sqrt(np.diag(innovation)))),
        float(np.median(signal)),
    )


def curvature_rows(model):
    """Second-difference rows at the channel locations."""
    rows = np.zeros_like(model["G"])
    width = model["G"].shape[1]
    for row, index in enumerate(model["channel_indices"]):
        centre = min(max(int(index), 1), width - 2)
        rows[row, centre - 1] = 1.0 / model["dx"] ** 2
        rows[row, centre] = -2.0 / model["dx"] ** 2
        rows[row, centre + 1] = 1.0 / model["dx"] ** 2
    return rows


def robustness(config):
    """Sensitivity of the normalized bias to the assumed linear channel row.

    The proposition on the relevance of the correction states that beta_j
    depends on g_j alone. These variants scale the physically derived pre-curved row and
    replace it by two qualitatively different directions.
    """
    variants = [("precurved", lambda model: model["ELL"].copy())]
    for gain in (0.1, 1.0, 10.0):
        variants.append(
            (
                f"ell_scale={gain:g}",
                lambda model, gain=gain: gain * model["ELL"],
            )
        )
    variants.append(("curvature_row", curvature_rows))
    variants.append(
        ("slope_shifted_8", lambda model: np.roll(model["G"], 8, axis=1))
    )
    rows = []
    for name, ell in variants:
        ratio, _ = ratio_for(config, ell=ell)
        rows.append({"variant": name, "ratio": ratio})
    reference = rows[0]["ratio"]
    for row in rows:
        row["relative_deviation"] = row["ratio"] / reference - 1.0
    increase = max(row["relative_deviation"] for row in rows)
    return rows, increase


def inflation_map(channels, noncentralities=NONCENTRALITIES):
    """Exceedance of the uncorrected statistic as a function of delta_M.

    Dimensionless: it depends only on the channel count and on delta_M, so it
    applies to any instance of the class. M* is where delta_M = 1.
    """
    threshold = float(chi2.ppf(1.0 - ALPHA, channels))
    rows = []
    for delta in noncentralities:
        raw = float(ncx2.sf(threshold, channels, delta))
        rows.append({
            "delta_M": delta,
            "raw_exceedance": raw,
            "inflation": raw / ALPHA,
        })
    return threshold, rows


def main():
    diag = diagnostics(DEFAULT)
    config = DEFAULT
    threshold, rows = inflation_map(diag["channels"])

    print("=" * 74)
    print("LAID CABLE  (T=%.0f N, EA=%.0e N, rho=%.1f kg/m, c=%.1f, Sigma_w=%.0e)"
          % (config.tension, config.axial_stiffness, config.mass_density,
             config.distributed_damping, config.process_density_variance))
    print("-" * 74)
    print("  RMS gauge slope          %.4e   (moderate rotation requires "
          "<~ 0.3)" % diag["rms_slope"])
    print("  med beta_j / sqrt(S_jj)  %.4e   max %.4e"
          % (diag["ratio"], diag["ratio_max"]))
    print("  beta' S^-1 beta          %.4e" % diag["quadratic_form"])
    print("  M*                       %.4g samples = %.4g s"
          % (diag["m_star"], diag["m_star"] * config.time_step))

    ceiling, signal = ratio_for(DEFAULT, open_loop=True)[0], ratio_for(DEFAULT)[1]
    variants, increase = robustness(DEFAULT)
    print("  open-loop ceiling ratio  %.4e" % ceiling)
    print("  kappa^2 g' Pbar g        %.4e  against R_jj=%.1e"
          % (signal, config.measurement_variance))
    print("  largest increase over ell %+.2f%%" % (100 * increase))
    for row in variants:
        print("    %-16s ratio=%.4e  deviation %+.2f%%"
              % (row["variant"], row["ratio"],
                 100 * row["relative_deviation"]))
    print("-" * 74)
    print("DIMENSIONLESS INFLATION MAP (m=%d channels, alpha=%.3f, "
          "threshold %.3f)" % (diag["channels"], ALPHA, threshold))
    for row in rows:
        print("    delta_M=%-6.2f raw=%.5f  %6.2fx"
              % (row["delta_M"], row["raw_exceedance"], row["inflation"]))
    print("=" * 74)

    summary_path = DATA_DIR / "window_summary.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "channels", "rms_slope", "beta_over_sd", "beta_over_sd_max",
            "beta_S_beta", "M_star_samples", "M_star_seconds", "threshold",
        ])
        writer.writerow([
            diag["channels"],
            "%.6e" % diag["rms_slope"],
            "%.6e" % diag["ratio"],
            "%.6e" % diag["ratio_max"],
            "%.6e" % diag["quadratic_form"],
            "%.6e" % diag["m_star"],
            "%.6e" % (diag["m_star"] * config.time_step),
            "%.6f" % threshold,
        ])
    print("CSV written:", summary_path)

    robustness_path = DATA_DIR / "window_robustness.csv"
    with robustness_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["quantity", "value"])
        writer.writerow(["open_loop_ceiling_ratio", "%.6e" % ceiling])
        writer.writerow(["signal_variance", "%.6e" % signal])
        writer.writerow(
            ["measurement_variance", "%.6e" % config.measurement_variance]
        )
        writer.writerow(["max_relative_increase", "%.6e" % increase])
        for row in variants:
            writer.writerow(
                ["ratio[%s]" % row["variant"], "%.6e" % row["ratio"]]
            )
    print("CSV written:", robustness_path)

    inflation_path = DATA_DIR / "window_inflation.csv"
    with inflation_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["delta_M", "raw_exceedance", "inflation"])
        for row in rows:
            writer.writerow([
                "%.6g" % row["delta_M"],
                "%.6e" % row["raw_exceedance"],
                "%.6f" % row["inflation"],
            ])
    print("CSV written:", inflation_path)


if __name__ == "__main__":
    main()
