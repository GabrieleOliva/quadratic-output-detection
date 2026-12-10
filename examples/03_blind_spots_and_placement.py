"""Blind spots and placement certificate for a sensor layout of your choice.

The layout is a list of gauge-interval start nodes (0-based, 0..38) on the
cable benchmark; it is compared with the uniform baseline of the paper.
For each layout the script reports

* the blind subspace U = ker(C* (I-A)^{-1} B_d) (Lemma 2) and the rays of the
  point-load dictionary that the layout cannot see;
* whether the blind subspace moves under a static preload (Proposition 5 for
  collocated fibres, Proposition 6 for a fibre offset of 2 cm);
* the attacker certificate (Section 6): perfect-stealth damage Psi (Theorem 1)
  and, for single-point attacks, the dictionary certificate Phi_D, Psi_D,
  J*_D of Remark 6 at the five-second horizon and at steady state.

Run:  python examples/03_blind_spots_and_placement.py 0 6 12 15 18 20 22 25 30 36
"""
import sys

import numpy as np

import qod
from qod.benchmarks import CableBenchmark

M, H5 = 50, 250                                  # one-second window, five-second horizon
baseline = [4 * j for j in range(10)]
user = [int(a) for a in sys.argv[1:]] or [0, 6, 12, 15, 18, 20, 22, 25, 30, 36]


def analyse(indices, eta=None):
    cable = CableBenchmark(channel_indices=indices)
    system, S_u = cable.system, cable.displacement_selector
    system.check_assumptions()
    ss = qod.steady_state(system)
    U = qod.undetectable_subspace(system)
    xs = cable.equilibrium(cable.sinusoidal_preload(0.05))
    colloc = qod.near_collocation_bound(system, cable.alpha, xs)
    offset = CableBenchmark(channel_indices=indices, fibre_offset=0.02)
    nc = qod.near_collocation_bound(offset.system, offset.alpha, xs)
    W, V = qod.attack_matrices(ss, S_u)
    psi, _ = qod.perfect_stealth(V, W, fbar=1.0)
    out = dict(blind_dim=U.shape[1], angle_colloc=colloc.angle_deg, angle_nc=nc.angle_deg,
               bound_nc=nc.bound_deg, psi=psi, min_gain=colloc.min_gain)
    for tag, horizon in (("5 s", H5), ("steady", None)):
        if horizon is None:
            Wd, Vd = M * W, V                        # per-window noncentrality
        else:
            Wd, Vd = qod.attack_matrices(ss, S_u, horizon, M)
        r, J = np.diag(Wd), np.diag(Vd)              # unit point loads at the 40 nodes
        if eta is None:
            eta = {}
        eta.setdefault(tag, 0.25 * np.median(r))    # detection budget: a quarter of the median
        cert = qod.dictionary_certificate(r, J, eta[tag], fbar=1.0, tau=1e-3)
        out[tag] = (cert, cable.xgrid[r / r.max() <= 1e-3], cable.xgrid[np.argmax(J / r)])
    return out, eta


base, eta = analyse(baseline)
mine, _ = analyse(user, eta)
print(f"baseline layout {baseline}\nyour layout     {user}\n")
print(f"{'':42s}{'baseline':>14s}{'yours':>14s}")
rows = [("dim of the blind subspace U (Lemma 2)", "blind_dim", "{:d}"),
        ("Psi = max damage of a stealthy unit attack", "psi", "{:.3e}"),
        ("min channel gain, preload slope 0.05", "min_gain", "{:.3f}"),
        ("rotation of U, collocated [deg] (rounding)", "angle_colloc", "{:.1e}"),
        ("rotation of U, 2-cm fibre offset [deg]", "angle_nc", "{:.3f}"),
        ("  Proposition 6 bound [deg]", "bound_nc", "{:.3f}")]
for label, key, fmt in rows:
    print(f"{label:42s}{fmt.format(base[key]):>14s}{fmt.format(mine[key]):>14s}")
print("(a rotation at rounding level, ~1e-6 deg from the principal-angle computation, is zero:\n"
      " collocated fibres keep the blind subspace fixed, Proposition 5)")
for tag in ("5 s", "steady"):
    (cb, blind_b, worst_b), (cm_, blind_m, worst_m) = base[tag], mine[tag]
    print(f"\nsingle-point attacker, {tag} (Remark 6; relative to the baseline):")
    print(f"   Phi_D  {1.0:12.3f}  {cm_.Phi / cb.Phi:12.3f}   worst position "
          f"{worst_b:.0f} m vs {worst_m:.0f} m")
    print(f"   J*_D   {1.0:12.3f}  {cm_.J_star / cb.J_star:12.3f}")
    print(f"   blind rays: baseline {np.round(blind_b).astype(int).tolist()} m, "
          f"yours {np.round(blind_m).astype(int).tolist()} m")
print("\nLower Phi_D and J*_D is better; a layout with blind rays leaves loads there "
      "undetected at first order.")
