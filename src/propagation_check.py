"""Propagation of the quadratic remainder through the running filter.

Verifies the moments of the centred innovation of the running filter (paper:
proposition on the moments of the running filter, and the third-moment table
of the innovation section, which compares the Monte Carlo estimate with the
one-step formula and with the one-step formula plus the propagation term).
Outputs
  ../data/propagation_scalar.csv    part A, frozen-gain scalar recursion
                                    (third-moment table)
  ../data/propagation_cable.csv     part C, closed forms on the cable benchmark
                                    (first-order error, settings of the
                                    numerical study)
  ../data/propagation_full_ekf.csv  part D, full time-varying scalar EKF
                                    (third-moment table)
  ../data/propagation_fa.csv        part E, single-window false alarms of the
                                    full scalar EKF (when the correction is needed)
Part B (three states, two channels) prints only.  Runtime about 2 minutes.

In the printout, "one-step" is the one-step third-moment formula and "Delta"
the propagation term; in the CSV columns the one-step formula is "prop1"
(k3_prop1, skew_prop1, delta_over_prop1).

Frozen-gain error recursion with the second-order measurement prediction
h(x_hat) + beta_bar:

    eps[k+1] = F eps[k] - A K psi(eps[k]) + eta[k],
    psi_l(e) = 0.5 * (e' Q_l e - tr(Q_l Pbar)),
    e_tilde[k] = C eps[k] + psi(eps[k]) + omega[k].

Claims verified here (Q_l -> gamma Q_l):
  (b) E e_tilde = O(gamma^3)
  (c) Var e_tilde_j = S_jj + O(gamma^2)
  (d) third central moment of e_tilde_j =
        3 c_j' Pbar Q_j Pbar c_j + Delta_j + O(gamma^3),
      Delta_j = -3 sum_i sum_l (c_j' F^i A K)_l  c_j' F^{i+1} Pbar Q_l Pbar F^{i+1}' c_j
  first-order feedback (raw innovation): E e - beta_bar = ((I+Xi)^-1 - I) beta_bar + O(gamma^3)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATA = HERE.parent / "data"


# ------------------------------------------------------------------ theory
def steady(A, B, Sw, C, R):
    P = solve_discrete_are(A.T, C.T, B @ Sw @ B.T, R)
    S = C @ P @ C.T + R
    K = np.linalg.solve(S, C @ P).T
    F = A @ (np.eye(A.shape[0]) - K @ C)
    return P, S, K, F


def delta_third(A, K, F, C, P, Qs, tol=1e-14, max_iter=400000):
    """Delta_j for every channel, by summing the lag series."""
    n, m = A.shape[0], C.shape[0]
    AK = A @ K
    M = [P @ Q @ P for Q in Qs]
    U = C.T.copy()                      # (F^i)' C', i = 0
    V = F.T @ U                         # (F^{i+1})' C'
    out = np.zeros(m)
    for i in range(max_iter):
        a = U.T @ AK                    # a[j, l] = (c_j' F^i A K)_l
        b = np.stack([np.einsum("aj,ab,bj->j", V, Ml, V) for Ml in M], axis=1)
        term = -3.0 * np.sum(a * b, axis=1)
        out += term
        if i > 10 and np.max(np.abs(term)) < tol * max(np.max(np.abs(out)), 1e-300):
            return out, i + 1
        U = F.T @ U
        V = F.T @ V
    return out, max_iter


def prop1_third(C, P, Qs):
    return np.array([3 * C[j] @ P @ Qs[j] @ P @ C[j]
                     + np.trace(np.linalg.matrix_power(Qs[j] @ P, 3))
                     for j in range(C.shape[0])])


def first_order_mean_error(A, K, C, beta):
    n = A.shape[0]
    Xi = C @ np.linalg.solve(np.eye(n) - A, A @ K)
    return np.linalg.solve(np.eye(C.shape[0]) + Xi, beta) - beta, Xi


# ------------------------------------------------------------- simulation
def simulate(A, B, Sw, C, R, Qs, P, K, F, *, second_order, chains, steps,
             burn, seed):
    rng = np.random.default_rng(seed)
    n, m = A.shape[0], C.shape[0]
    AK = A @ K
    beta = np.array([0.5 * np.trace(Q @ P) for Q in Qs])
    Lp = np.linalg.cholesky(P)
    Lw = np.linalg.cholesky(B @ Sw @ B.T + 1e-300 * np.eye(n))
    Lr = np.linalg.cholesky(R)
    eps = rng.standard_normal((chains, n)) @ Lp.T
    s1 = np.zeros((chains, m)); s2 = np.zeros((chains, m)); s3 = np.zeros((chains, m))
    cnt = 0
    alive = np.ones(chains, dtype=bool)
    escape = 50.0 * np.sqrt(np.max(np.diag(P)))
    for k in range(burn + steps):
        om = rng.standard_normal((chains, m)) @ Lr.T
        quad = np.stack([0.5 * np.einsum("ca,ab,cb->c", eps, Q, eps) for Q in Qs], axis=1)
        e_raw = eps @ C.T + quad + om                 # y - h(x_hat)
        e_til = e_raw - beta                          # centered
        upd = e_til if second_order else e_raw
        if k >= burn:
            s1 += e_til; s2 += e_til**2; s3 += e_til**3; cnt += 1
        w = rng.standard_normal((chains, n)) @ Lw.T
        eps = eps @ A.T - upd @ AK.T + w
        gone = ~np.all(np.abs(eps) < escape, axis=1)
        if np.any(gone):          # quadratic escape: freeze and exclude the chain
            alive &= ~gone
            eps[gone] = 0.0
    # per-chain moments over surviving chains, then mean and s.e. across chains
    s1, s2, s3 = s1[alive], s2[alive], s3[alive]
    chains = int(alive.sum())
    m1 = s1 / cnt
    m2c = s2 / cnt - m1**2
    m3c = s3 / cnt - 3 * m1 * (s2 / cnt) + 2 * m1**3
    stat = {}
    for name, arr in (("mean", m1), ("var", m2c), ("k3", m3c)):
        stat[name] = arr.mean(axis=0)
        stat[name + "_se"] = arr.std(axis=0, ddof=1) / np.sqrt(chains)
    stat["escaped"] = int(alive.size - chains)
    return stat


# ----------------------------------------------------------------- part A
def scalar_case(q, chains=20000, steps=4000, burn=400, seed=0):
    a, c = 0.95, 1.0
    A = np.array([[a]]); B = np.eye(1); Sw = np.eye(1)
    C = np.array([[c]]); R = np.eye(1)
    Qs = [np.array([[q]])]
    P, S, K, F = steady(A, B, Sw, C, R)
    beta = np.array([0.5 * q * P[0, 0]])
    p1 = prop1_third(C, P, Qs)[0]
    d, _ = delta_third(A, K, F, C, P, Qs)
    f, aK = F[0, 0], (A @ K)[0, 0]
    d_closed = -3 * c**3 * aK * q * P[0, 0]**2 * f**2 / (1 - f**3)
    mean1, Xi = first_order_mean_error(A, K, C, beta)
    so = simulate(A, B, Sw, C, R, Qs, P, K, F, second_order=True,
                  chains=chains, steps=steps, burn=burn, seed=seed)
    fo = simulate(A, B, Sw, C, R, Qs, P, K, F, second_order=False,
                  chains=chains, steps=steps, burn=burn, seed=seed + 1)
    theta = np.sqrt(0.5 * (q * P[0, 0])**2 / S[0, 0])
    return dict(q=q, theta=theta, f=f, S=S[0, 0], beta=beta[0],
                k3_prop1=p1, delta=d[0], delta_closed=d_closed,
                k3_mc=so["k3"][0], k3_se=so["k3_se"][0],
                var_mc=so["var"][0], var_se=so["var_se"][0],
                mean_so=so["mean"][0], mean_so_se=so["mean_se"][0],
                mean_fo=fo["mean"][0], mean_fo_se=fo["mean_se"][0],
                mean_fo_pred=mean1[0], Xi=Xi[0, 0],
                escaped_so=so["escaped"], escaped_fo=fo["escaped"])


# ----------------------------------------------------------------- part B
def vector_case(gamma, chains=20000, steps=3000, burn=400, seed=10):
    rng = np.random.default_rng(123)
    n, m = 3, 2
    Qo, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = 0.9 * Qo @ np.diag([1.0, 0.8, 0.6]) @ Qo.T + 0.05 * rng.standard_normal((n, n))
    B = np.eye(n); Sw = 0.5 * np.eye(n)
    C = rng.standard_normal((m, n)); R = 0.5 * np.eye(m)
    Qs = []
    for _ in range(m):
        X = rng.standard_normal((n, n)); Qs.append(gamma * (X + X.T) / 2)
    P, S, K, F = steady(A, B, Sw, C, R)
    p1 = prop1_third(C, P, Qs)
    d, _ = delta_third(A, K, F, C, P, Qs)
    so = simulate(A, B, Sw, C, R, Qs, P, K, F, second_order=True,
                  chains=chains, steps=steps, burn=burn, seed=seed)
    theta = np.array([np.sqrt(0.5 * np.trace((Q @ P) @ (Q @ P)) / S[j, j])
                      for j, Q in enumerate(Qs)])
    return dict(gamma=gamma, theta=theta, rhoF=max(abs(np.linalg.eigvals(F))),
                k3_prop1=p1, delta=d, k3_mc=so["k3"], k3_se=so["k3_se"],
                mean_mc=so["mean"], mean_se=so["mean_se"],
                var_mc=so["var"], var_se=so["var_se"], S=np.diag(S))


# ----------------------------------------------------------------- part C
def cable_case(Rv):
    import cable_model as cm
    mdl = cm.build_model()
    A, Bd, Sw = mdl["Ad"], mdl["Bd"], mdl["Sigma_w"]
    kap, G = mdl["config"].transduction, mdl["G"]
    N = G.shape[1]
    Gs = np.hstack([G, np.zeros_like(G)])
    C = kap * np.hstack([mdl["ELL"], np.zeros_like(mdl["ELL"])])
    R = Rv * np.eye(C.shape[0])
    P, S, K, F = steady(A, Bd, Sw, C, R)
    Qs = [kap * np.outer(g, g) for g in Gs]
    beta = np.array([0.5 * np.trace(Q @ P) for Q in Qs])
    sS = np.sqrt(np.diag(S))
    theta = np.array([np.sqrt(0.5 * np.trace((Q @ P) @ (Q @ P))) for Q in Qs]) / sS
    p1 = prop1_third(C, P, Qs)
    d, iters = delta_third(A, K, F, C, P, Qs, tol=1e-10)
    mean1, Xi = first_order_mean_error(A, K, C, beta)
    m_state = -np.linalg.solve(np.eye(A.shape[0]) - F, A @ K @ beta)
    slope_bias = (Gs @ m_state) / np.sqrt(np.einsum("ja,ab,jb->j", Gs, P, Gs))
    return dict(R=Rv, theta=theta, slope_bias=slope_bias, beta_ratio=beta / sS, k3_prop1=p1, delta=d,
                skew_prop1=p1 / sS**3, skew_corr=(p1 + d) / sS**3,
                fo_mean_err=mean1 / sS, Xi=np.linalg.norm(Xi, 2), iters=iters)


# ----------------------------------------------------------------- part D
def full_ekf_scalar(q, second_order, chains=20000, steps=4000, burn=400, seed=50):
    """Time-varying EKF on x+ = a x + w, y = c x + q x^2/2 + omega."""
    a, c, sw, r = 0.95, 1.0, 1.0, 1.0
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(chains) * np.sqrt(sw / (1 - a * a))
    P0 = solve_discrete_are(np.array([[a]]), np.array([[c]]),
                            np.array([[sw]]), np.array([[r]]))[0, 0]
    xh = x + rng.standard_normal(chains) * np.sqrt(P0)   # start consistent
    Pp = np.full(chains, P0)
    xhp = xh.copy()
    acc = {k: np.zeros(chains) for k in ("n1", "n2", "n3", "nees")}
    alive = np.ones(chains, dtype=bool); cnt = 0
    for k in range(burn + steps):
        y = c * x + 0.5 * q * x**2 + rng.standard_normal(chains) * np.sqrt(r)
        H = c + q * xhp
        beta = 0.5 * q * Pp
        e = y - (c * xhp + 0.5 * q * xhp**2)
        S = H * H * Pp + r
        K = Pp * H / S
        nu = (e - beta) / np.sqrt(S)                    # normalized, centered
        if k >= burn:
            acc["n1"] += nu; acc["n2"] += nu**2; acc["n3"] += nu**3
            acc["nees"] += (x - xhp)**2 / Pp; cnt += 1
        xf = xhp + K * ((e - beta) if second_order else e)
        Pf = (1 - K * H) * Pp
        x = a * x + rng.standard_normal(chains) * np.sqrt(sw)
        xhp = a * xf
        Pp = a * a * Pf + sw
        bad = ~np.isfinite(xhp) | (np.abs(x - xhp) > 50 * np.sqrt(P0))
        alive &= ~bad; xhp[bad] = x[bad]; Pp[bad] = P0
    out = {}
    for key in acc:
        v = acc[key][alive] / cnt
        out[key] = v.mean(); out[key + "_se"] = v.std(ddof=1) / np.sqrt(v.size)
    out["escaped"] = int((~alive).sum())
    return out


# ----------------------------------------------------------------- part E
def full_ekf_false_alarms(q, method, windows=(1, 10, 50, 200), chains=20000,
                          steps=3000, burn=400, alpha=0.005, seed=70):
    """Single-window false-alarm rates of three monitors on the scalar EKF.

    raw : first-order EKF, uncentred innovation
    ekf1: first-order EKF, beta subtracted only in the test
    ekf2: second-order measurement prediction (proposed filter)
    The window covariance is M^-2 sum_i S[i] over the window, i.e. the
    white-innovation covariance of the window mean with the time-varying S.
    """
    from scipy.stats import chi2 as _chi2
    a, c, sw, r = 0.95, 1.0, 1.0, 1.0
    rng = np.random.default_rng(seed)
    P0 = solve_discrete_are(np.array([[a]]), np.array([[c]]),
                            np.array([[sw]]), np.array([[r]]))[0, 0]
    x = rng.standard_normal(chains) * np.sqrt(sw / (1 - a * a))
    xhp = x + rng.standard_normal(chains) * np.sqrt(P0)
    Pp = np.full(chains, P0)
    Wmax = max(windows)
    ring_e = np.zeros((chains, Wmax)); ring_s = np.zeros((chains, Wmax))
    se = {M: np.zeros(chains) for M in windows}
    ss = {M: np.zeros(chains) for M in windows}
    exc = {M: 0 for M in windows}; looks = 0
    gam = _chi2.ppf(1 - alpha, 1)
    alive = np.ones(chains, dtype=bool)
    ratio = []
    for k in range(steps):
        y = c * x + 0.5 * q * x**2 + rng.standard_normal(chains) * np.sqrt(r)
        H = c + q * xhp
        beta = 0.5 * q * Pp
        e = y - (c * xhp + 0.5 * q * xhp**2)
        S = H * H * Pp + r
        K = Pp * H / S
        et = e if method == "raw" else e - beta
        upd = e - beta if method == "ekf2" else e
        xf = xhp + K * upd
        Pf = (1 - K * H) * Pp
        sl = k % Wmax
        oe, os_ = ring_e[:, sl].copy(), ring_s[:, sl].copy()
        ring_e[:, sl], ring_s[:, sl] = et, S
        for M in windows:
            if k >= M:
                j = (k - M) % Wmax
                se[M] += et - (ring_e[:, j] if M < Wmax else oe)
                ss[M] += S - (ring_s[:, j] if M < Wmax else os_)
            else:
                se[M] += et; ss[M] += S
        if k >= burn:
            for M in windows:
                T = se[M] ** 2 / ss[M]          # = (mean e)^2 / (M^-2 sum S)
                exc[M] += int(np.sum((T > gam) & alive))
            looks += int(alive.sum())
            ratio.append(np.median(beta / np.sqrt(S)))
        x = a * x + rng.standard_normal(chains) * np.sqrt(sw)
        xhp = a * xf
        Pp = a * a * Pf + sw
        bad = ~np.isfinite(xhp) | (np.abs(x - xhp) > 50 * np.sqrt(P0))
        alive &= ~bad; xhp[bad] = x[bad]; Pp[bad] = P0
    return {M: exc[M] / looks for M in windows}, float(np.median(ratio)), int((~alive).sum())


def part_d():
    """Full time-varying scalar EKF: rows of the third-moment table
    (data/propagation_full_ekf.csv).

    The theory columns are the stationary frozen-gain values of the third moment,
    one-step formula and one-step formula plus Delta, divided by S^(3/2), since the
    simulation reports E nu^3 with nu = e_tilde / sqrt(S[k]).
    """
    import csv
    print("\n=== D. scalar, full time-varying EKF (H_k = c + q x_hat_k) ===")
    rows = []
    for q in (0.05, 0.1):
        A = np.array([[0.95]]); B = np.eye(1); Sw = np.eye(1)
        C = np.array([[1.0]]); R = np.eye(1); Qs = [np.array([[q]])]
        P, S, K, F = steady(A, B, Sw, C, R)
        p1 = prop1_third(C, P, Qs)[0]
        d, _ = delta_third(A, K, F, C, P, Qs)
        s32 = S[0, 0] ** 1.5
        for so in (False, True):
            r = full_ekf_scalar(q, so)
            tag = "2nd-order prediction" if so else "1st-order EKF, beta subtracted in test"
            print(f"q={q:.2f} {tag:40s} mean nu {r['n1']:+.5f}±{r['n1_se']:.5f}  var nu {r['n2']:.4f}"
                  f"  E nu^3 {r['n3']:+.4f}±{r['n3_se']:.4f}  NEES {r['nees']:.4f}±{r['nees_se']:.4f}"
                  f"  escaped {r['escaped']} | theory {p1 / s32:.4f}, with Delta {(p1 + d[0]) / s32:.4f}")
            rows.append(dict(q=q, second_order=so, mean_nu=r["n1"], mean_nu_se=r["n1_se"],
                             var_nu=r["n2"], E_nu3=r["n3"], E_nu3_se=r["n3_se"],
                             nees=r["nees"], nees_se=r["nees_se"], escaped=r["escaped"],
                             theory_one_step=p1 / s32, theory_with_delta=(p1 + d[0]) / s32))
    with open(DATA / "propagation_full_ekf.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    import csv
    np.set_printoptions(precision=4, suppress=False, linewidth=140)

    print("=== A. scalar, frozen gain (a=0.95, c=1, Sw=1, R=1) ===")
    rows = []
    for q in (0.05, 0.1, 0.2, 0.3, 0.4):
        r = scalar_case(q)
        rows.append(r)
        print(f"q={q:.2f} theta={r['theta']:.3f} f={r['f']:.3f} | k3: MC {r['k3_mc']:.5f}±{r['k3_se']:.5f}"
              f"  one-step {r['k3_prop1']:.5f}  one-step+Delta {r['k3_prop1']+r['delta']:.5f}"
              f"  (Delta {r['delta']:.5f}, closed {r['delta_closed']:.5f})")
        print(f"        var: MC {r['var_mc']:.5f}±{r['var_se']:.5f}  S {r['S']:.5f}"
              f" | mean 2nd-order: {r['mean_so']:.2e}±{r['mean_so_se']:.1e}"
              f" | mean 1st-order: {r['mean_fo']:.5f}±{r['mean_fo_se']:.5f} pred {r['mean_fo_pred']:.5f}"
              f" (beta {r['beta']:.5f}, Xi {r['Xi']:.2f}) | escaped chains {r['escaped_so']}/{r['escaped_fo']} of 20000")
    with open(DATA / "propagation_scalar.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    print("\n=== B. vector n=3, m=2, indefinite Q, frozen gain ===")
    for g in (0.03, 0.06, 0.12):
        r = vector_case(g)
        print(f"gamma={g} theta={np.round(r['theta'],3)} rho(F)={r['rhoF']:.3f}")
        print("   k3 MC      ", r["k3_mc"], "±", r["k3_se"])
        print("   one-step      ", r["k3_prop1"])
        print("   one-step+Delta", r["k3_prop1"] + r["delta"])
        print("   mean MC    ", r["mean_mc"], "±", r["mean_se"])
        print("   var MC - S ", r["var_mc"] - r["S"], "±", r["var_se"])
        print("   residual k3 (MC - one-step - Delta)", r["k3_mc"] - r["k3_prop1"] - r["delta"])

    print("\n=== C. cable benchmark, closed forms ===")
    crow = []
    for Rv in (1e-5, 1e-12):
        r = cable_case(Rv)
        print(f"R={Rv:.0e}: max theta={r['theta'].max():.2e}  ||Xi||={r['Xi']:.3g}  (series terms {r['iters']})")
        print("   Delta/one-step per channel:", np.round(r["delta"] / r["k3_prop1"], 3))
        print("   skewness one-step       :", r["skew_prop1"])
        print("   skewness one-step+Delta :", r["skew_corr"])
        print("   1st-order EKF mean error / sqrt(S):", r["fo_mean_err"])
        print("   1st-order EKF slope-estimate bias / rms slope error:", r["slope_bias"])
        for j in range(len(r["theta"])):
            crow.append(dict(R=Rv, channel=j, theta=r["theta"][j], beta_ratio=r["beta_ratio"][j],
                             skew_prop1=r["skew_prop1"][j], skew_corr=r["skew_corr"][j],
                             delta_over_prop1=r["delta"][j] / r["k3_prop1"][j],
                             fo_mean_err_over_sqrtS=r["fo_mean_err"][j]))
    with open(DATA / "propagation_cable.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(crow[0].keys())); w.writeheader(); w.writerows(crow)

    part_d()

    print("\n=== E. scalar full EKF: single-window false-alarm rate (design 0.005) ===")
    from scipy.stats import chi2 as _c2, ncx2 as _ncx2
    erows = []
    for q in (0.1, 0.2):
        res = {meth: full_ekf_false_alarms(q, meth) for meth in ("raw", "ekf1", "ekf2")}
        ratio = res["ekf2"][1]
        for M in (1, 10, 50, 200):
            sur = _ncx2.sf(_c2.ppf(0.995, 1), 1, M * ratio**2)
            row = dict(q=q, M=M, beta_ratio=ratio, Mstar=1 / ratio**2, surrogate_raw=sur,
                       fa_raw=res["raw"][0][M], fa_ekf1=res["ekf1"][0][M], fa_ekf2=res["ekf2"][0][M])
            erows.append(row)
            print(f"q={q} M={M:3d} beta/sqrtS={ratio:.3f} M*={1/ratio**2:.0f} | raw {row['fa_raw']:.4f}"
                  f" (surrogate {sur:.4f})  ekf1 {row['fa_ekf1']:.4f}  ekf2 {row['fa_ekf2']:.4f}"
                  f" | escaped {res['raw'][2]}/{res['ekf1'][2]}/{res['ekf2'][2]}", flush=True)
    with open(DATA / "propagation_fa.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(erows[0].keys())); w.writeheader(); w.writerows(erows)
