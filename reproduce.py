"""Run every script that produces the data of the paper, then the unit tests.

Usage, from the repository root:

  python reproduce.py                  run every step in order
  python reproduce.py --skip-campaign  the same without mc_campaign.py; the Monte
                                       Carlo summaries are recomputed from the
                                       archives in data/mc/
  python reproduce.py --check          run in a temporary copy, without the
                                       Monte Carlo archives, and compare every
                                       generated data/*.csv byte for byte with
                                       the committed file; with --skip-campaign
                                       the committed archives are reused
  python reproduce.py --dry-run        list the steps and their outputs, run nothing
  python reproduce.py --with-qkf       also run the two optional comparisons with the
                                       quadratic Kalman filter (off by default:
                                       about 6 min for src/qkf_reduced_cable.py on
                                       12 cores, which also recomputes data/qkf_raw/,
                                       and about 2 min for src/qkf_example1.py);
                                       their qkf_* files are not part of --check

The Monte Carlo campaign, the white-innovation references and the sustained-event
Monte Carlo reuse the archives already in data/mc/, so a plain run with the
committed archives, like --skip-campaign, takes about 10 minutes.  Recomputing
the archives (delete data/mc/*.npz, or --check) adds about 25-40 minutes for the
campaign and 8 minutes for the sustained event on 13 cores.  Every step is a
script in src/ that can also be run on its own.  The Monte Carlo scripts use
MC_WORKERS worker processes (default 12) with one BLAS thread each.
"""

import argparse
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CAMPAIGN = "mc_campaign.py"

# (script in src/, what it computes, what it writes in data/), in the order of
# the paper: theory checks and illustrative run first, the Monte Carlo
# campaign and its summaries last.
STEPS = (
    ("main_study.py",
     "illustrative realization, frozen-gain detectability and vulnerability maps",
     "dynamics, detection, localization, detectability, channels, vulnerability, "
     "growth (.csv)"),
    ("geometry_studies.py",
     "detection geometry at rest and under a static preload, fibre offset",
     "opdetect_nc.csv"),
    ("verify_gain_independence.py",
     "gain-free blind set, collocation factorization, principal angles",
     "printed only"),
    ("window_relevance_study.py",
     "window-length relevance of the curvature bias",
     "window_inflation, window_summary, window_robustness (.csv)"),
    ("validation_studies.py",
     "plant and DARE checks, forward-Euler limit (diagnostic), static mesh study",
     "validation, mesh_convergence (.csv)"),
    ("deterministic_studies.py",
     "frozen-gain studies: noise level, identifiability, axial closure, operating "
     "range, near-collocation bound, placement certificate, second-order stealth",
     "det_*.csv"),
    ("benchmark_studies.py",
     "sensitivity to tension, stiffening, closure, mesh, damping, time step, process "
     "noise and preload; white-innovation false-alarm reference (about 5 min)",
     "bench_*.csv, bench_studies.log"),
    ("long_event_study.py",
     "horizon sweep and sustained interaction, one realization and a Monte Carlo "
     "(about 8 min when its archive is recomputed)",
     "horizon_sweep, long_event, long_event_trace, long_event_mc (.csv); "
     "mc/long_event_mc.npz"),
    ("propagation_check.py",
     "moments of the centred innovation of the running filter (about 2 min)",
     "propagation_scalar, propagation_cable, propagation_full_ekf, "
     "propagation_fa (.csv)"),
    ("nonaligned_example.py",
     "non-aligned example of the innovation section",
     "nonaligned_example, nonaligned_mean (.csv)"),
    ("sdp_check.py",
     "exactness of the semidefinite relaxation of the attacker problem (needs "
     "cvxpy; skipped if it is not installed)",
     "printed only"),
    ("augmented_dimension.py",
     "state dimensions of the augmented-state filters not simulated",
     "printed only"),
    (CAMPAIGN,
     "Monte Carlo campaign, 290 cases (about 25-40 min on 13 cores; cases whose "
     "archive exists are skipped)",
     "mc/*.npz"),
    ("mc_summary.py",
     "Monte Carlo summaries and common-random-number check (seconds)",
     "mc_*.csv, mc/summary.log"),
    ("derived_checks.py",
     "numbers quoted in the text that no other script writes: tangential-closure "
     "restraint, window sweep at matched thresholds, cost of the bias projection, "
     "event-free mean of the statistic under mismatch, stiffening rank "
     "correlation (about 30 s; needs the Monte Carlo archives)",
     "derived_checks.csv"),
)

# Optional steps (--with-qkf): comparison with the quadratic Kalman filter.
OPTIONAL_STEPS = (
    ("qkf_reduced_cable.py",
     "proposed monitor against the QKF on the reduced cable (N = 10, 230 augmented "
     "states); about 6 min on 12 cores",
     "qkf_reduced_cable.csv, qkf_reduced_cable_tables.md, qkf_checks, qkf_timing, "
     "qkf_transient (.json), qkf_raw/*.npz"),
    ("qkf_example1.py",
     "QKF on Example 1 (5-state augmented filter); about 2 min on 2 cores",
     "qkf_example1.csv, qkf_example1_diagnostics.csv, qkf_example1_q*.json"),
)

# Never copied by --check: version control, environments, caches, and local
# folders that are not part of the pipeline.
CHECK_IGNORE = (
    ".git", ".venv", "venv", "env", "__pycache__", "*.pyc", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints", ".DS_Store", "build",
    "dist", "*.egg-info", "figures", "superseded", "mc_prefix_backup",
)


def run_all(root, skip_campaign=False, with_qkf=False):
    for script, _, _ in STEPS + (OPTIONAL_STEPS if with_qkf else ()):
        if skip_campaign and script == CAMPAIGN:
            print(f"\n=== {script} skipped: committed archives in data/mc/ ===", flush=True)
            continue
        if script == "sdp_check.py" and importlib.util.find_spec("cvxpy") is None:
            # optional check: it writes no file, so the CSVs are unaffected
            print(f"\n=== {script} skipped: cvxpy is not installed ===", flush=True)
            continue
        print(f"\n=== {script} ===", flush=True)
        subprocess.run([sys.executable, str(root / "src" / script)], cwd=root, check=True)
    print("\n=== unit tests ===", flush=True)
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=root,
        check=True,
    )


def list_steps(skip_campaign=False, with_qkf=False):
    steps = STEPS + (OPTIONAL_STEPS if with_qkf else ())
    for i, (script, what, outputs) in enumerate(steps, 1):
        note = "  [skipped with --skip-campaign]" if skip_campaign and script == CAMPAIGN else ""
        print(f"{i:2d}. src/{script}{note}\n      {what}\n      -> {outputs}")
    print(f"{len(steps) + 1:2d}. unit tests (python -m unittest discover -s tests)")
    if not with_qkf:
        print("\nOptional (--with-qkf):")
        for script, what, outputs in OPTIONAL_STEPS:
            print(f"    src/{script}\n      {what}\n      -> {outputs}")


def csv_bytes(root):
    """Return committed/generated CSV contents keyed by relative path."""
    return {
        path.relative_to(root): path.read_bytes()
        for path in sorted((root / "data").glob("*.csv"))
        if not path.name.startswith("qkf_")       # optional QKF comparison
    }


def check_reproduction(skip_campaign=False):
    """Reproduce in isolation and compare all CSVs byte for byte."""
    reference = csv_bytes(ROOT)
    ignored = list(CHECK_IGNORE)
    if not skip_campaign:
        ignored.append("*.npz")       # recompute the Monte Carlo archives too
    with tempfile.TemporaryDirectory(prefix="quadratic-output-check-") as tmp:
        work = Path(tmp) / ROOT.name
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(*ignored))
        for path in (work / "data").glob("*.csv"):
            path.unlink()             # every CSV must be regenerated
        run_all(work, skip_campaign=skip_campaign)
        generated = csv_bytes(work)

    missing = sorted(set(reference) - set(generated))
    unexpected = sorted(set(generated) - set(reference))
    changed = sorted(
        path
        for path in set(reference) & set(generated)
        if reference[path] != generated[path]
    )
    if missing or unexpected or changed:
        details = []
        if missing:
            details.append("missing: " + ", ".join(map(str, missing)))
        if unexpected:
            details.append("unexpected: " + ", ".join(map(str, unexpected)))
        if changed:
            details.append("changed: " + ", ".join(map(str, changed)))
        raise SystemExit("CSV reproducibility check failed; " + "; ".join(details))
    print(
        "\nCSV reproducibility check passed: "
        f"{len(reference)} files match byte for byte."
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run in a temporary copy and compare generated CSVs byte for byte",
    )
    parser.add_argument(
        "--skip-campaign",
        action="store_true",
        help="do not rerun mc_campaign.py; summarize the committed archives",
    )
    parser.add_argument(
        "--with-qkf",
        action="store_true",
        help="also run src/qkf_reduced_cable.py and src/qkf_example1.py (optional)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list the steps and their outputs without running anything",
    )
    args = parser.parse_args()
    if args.dry_run:
        list_steps(skip_campaign=args.skip_campaign, with_qkf=args.with_qkf)
    elif args.check:
        check_reproduction(skip_campaign=args.skip_campaign)
    else:
        run_all(ROOT, skip_campaign=args.skip_campaign, with_qkf=args.with_qkf)


if __name__ == "__main__":
    main()
