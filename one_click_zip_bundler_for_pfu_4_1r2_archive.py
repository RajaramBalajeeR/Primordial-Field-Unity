#!/usr/bin/env python3
"""
One-click bundler for Primordial Field Unity 4.1r2 (Appendix B.1 - B.3).
Run:
    python3 create_v4_1r2_reproducibility_archive.py
This creates:
    pfu_v4_1r2_reproducibility_archive.zip
containing the latest repaired versions of all 5 scripts referenced in the PDF
with exact naming conventions, plus README.md.
"""

import zipfile
from pathlib import Path

FILES = {
    "README.md": r"""# Primordial Field Unity 4.1r2 — Reproducibility Archive

Matches Appendix B.1–B.3 of `primordial_field_unity_4_1_standalone.tex` (4.1r2).
Environment: `Python >= 3.10`, `numpy >= 1.24`, `scipy >= 1.10`.

## Contents
- `q405_thermal_kk_bose_einstein.py` (B.1 — exact warped Sturm–Liouville, `n_cells=4000`, overflow-safe Bose–Einstein)
- `q352_gw_exact_radion_bvp.py` (B.2 — fixed-background GW BVP with IR detuning & `Z_L` comparison)
- `q335_robin_tail_convergence.py` (B.3 — repaired scaled-`x`, free-`r_m` Robin BVP across `T/Tc in [0.40, 0.90]`)
- `q336_percolation_negative_result.py` (B.3 — `v_G/Tc = 0.25` negative percolation benchmark)
- `q340_isolated_wall_radiation.py` (B.3 — matched-geometry global diagnostic & logistic `10-90%` width check)

## Run Commands
```bash
python3 q405_thermal_kk_bose_einstein.py
python3 q352_gw_exact_radion_bvp.py
python3 q335_robin_tail_convergence.py
python3 q336_percolation_negative_result.py
python3 q340_isolated_wall_radiation.py
```
""",
    "q405_thermal_kk_bose_einstein.py": r'''#!/usr/bin/env python3
"""
Primordial Field Unity 4.1r2 (Appendix B.1) — q405_thermal_kk_bose_einstein.py
Exact warped Sturm-Liouville KK eigenproblem (n_cells=4000) & overflow-safe Bose-Einstein integrals.
"""

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal

L0 = np.pi * (6.54e16 / 6.92e15)
K, H_INF, T_G = 0.05, 9.445208e-5, 1.20e15 / 6.54e16
W0 = np.arcsinh(K / H_INF) / K
warp_a = lambda w: (H_INF / K) * np.sinh(K * (W0 - w))


def solve_kk(n_cells=4000, n_modes=12):
    w = np.linspace(0.0, L0, n_cells + 1)
    dw = w[1] - w[0]
    fc = warp_a(0.5 * (w[:-1] + w[1:])) ** 2 / dw
    wt = np.full(n_cells + 1, dw)
    wt[0] *= 0.5
    wt[-1] *= 0.5
    isq = 1.0 / np.sqrt(wt)
    d = np.zeros(n_cells + 1)
    d[:-1] += fc
    d[1:] += fc
    ev = eigh_tridiagonal(
        d * isq**2, -fc * isq[:-1] * isq[1:],
        eigvals_only=True, select="i", select_range=(0, n_modes)
    )
    return np.sqrt(np.maximum(ev[1:], 0.0))


def nB(E):
    return 0.0 if E > 700 else np.exp(-E) / (-np.expm1(-E))


def be_ratios(x):
    p = 15.0 / np.pi**4
    f_r = lambda y: y**2 * np.hypot(y, x) * nB(np.hypot(y, x))
    f_p = lambda y: y**4 / np.hypot(y, x) * nB(np.hypot(y, x))
    rn = p * quad(f_r, 0, np.inf)[0]
    pn = p * quad(f_p, 0, np.inf)[0]
    return rn, 0.25 * (3 * rn + pn)


if __name__ == "__main__":
    m = solve_kk(n_cells=4000, n_modes=12)
    dg = sum(135 * be_ratios(mn / T_G)[0] for mn in m)
    dgs = sum(135 * be_ratios(mn / T_G)[1] for mn in m)
    hr = np.sqrt((462 + dg) / 462)
    print(f"g* = {462 + dg:.5f}, g*S = {462 + dgs:.5f}, H_ratio = {hr:.6f}")
''',
    "q352_gw_exact_radion_bvp.py": r'''#!/usr/bin/env python3
"""
Primordial Field Unity 4.1r2 (Appendix B.2) — q352_gw_exact_radion_bvp.py
Fixed-background Goldberger-Wise BVP with IR detuning & Z_L normalization comparison.
"""

import numpy as np
from scipy.integrate import solve_bvp

L0 = np.pi * (6.54e16 / 6.92e15)
K, H_INF, EPS, M5 = 0.05, 9.445208e-5, 0.20, 5.267196
W0 = np.arcsinh(K / H_INF) / K


def warp(w):
    u = K * (W0 - w)
    return (H_INF / K) * np.sinh(u), -K / np.tanh(u)


def solve_gw_dV(L, m2, v0, vpi):
    ode = lambda w, y: np.vstack([y[1], m2 * y[0] - 4.0 * warp(w)[1] * y[1]])
    bc = lambda ya, yb: np.array([ya[0] - v0, yb[0] - vpi])
    wg = np.linspace(0.0, L, 400)
    slope = (vpi - v0) / L
    y0 = np.vstack([v0 + slope * wg, np.full_like(wg, slope)])
    sol = solve_bvp(ode, bc, wg, y0, tol=1e-10)
    assert sol.success, sol.message
    aL = warp(L)[0]
    dphiL = float(sol.sol(L)[1])
    return 0.5 * aL**4 * (m2 * vpi**2 - dphiL**2)


if __name__ == "__main__":
    v0, vpi = np.exp(EPS * K * L0), 1.0
    Z_new = 12 * M5**3 * K * (1 - np.exp(-2 * K * L0))
    Z_old = 12 * M5**3 * K / (np.exp(2 * K * L0) - 1)
    for m2_ratio in (0.84, 0.80):
        m2 = m2_ratio * K**2
        dV0 = solve_gw_dV(L0, m2, v0, vpi)
        aL0, ApL0 = warp(L0)
        d_lam_IR = -dV0 / (4.0 * aL0**4 * ApL0)

        def dV_tot(L):
            aL, ApL = warp(L)
            return solve_gw_dV(L, m2, v0, vpi) + 4.0 * d_lam_IR * aL**4 * ApL

        hL = 0.01
        Vpp = (dV_tot(L0 + hL) - dV_tot(L0 - hL)) / (2.0 * hL)
        m_new = np.sqrt(Vpp / Z_new) / H_INF
        m_old = np.sqrt(Vpp / Z_old) / H_INF
        print(f"m2/k2={m2_ratio}: d_lam={d_lam_IR:.9f}, Vpp={Vpp:.6e}")
        print(f"  m/H(new)={m_new:.6f}, m/H(old)={m_old:.6f}")
''',
    "q335_robin_tail_convergence.py": r'''#!/usr/bin/env python3
"""
Primordial Field Unity 4.1r2 (Appendix B.3) — q335_robin_tail_convergence.py
Repaired scaled-x (x = r / r_m), free-r_m Robin BVP enforcing simultaneous origin regularity,
s(r_m) = 1e-6, and exact Robin Yukawa slope across T/Tc in [0.40, 0.90].
"""

import time
import numpy as np
from scipy.integrate import simpson, solve_bvp, solve_ivp
from scipy.optimize import brentq, root


def build_mixed_valley_model():
    m_sig2, lam_sig, M_s2 = 0.045, 0.08, 1.20
    k_lin, k1, mu_s = -0.18, -0.145, -0.015

    valley_disc_sqrt = lambda sig: np.sqrt(
        np.maximum(M_s2**2 + 12.0 * mu_s * (-(k_lin * sig + k1 * (sig**2))), 1e-8)
    )
    ds_valley = lambda sig: (-M_s2 + valley_disc_sqrt(sig)) / (6.0 * mu_s)
    dds_dsigma = lambda sig: -(k_lin + 2.0 * k1 * sig) / valley_disc_sqrt(sig)
    d2ds_dsigma2 = lambda sig: -(2.0 * k1 + 6.0 * mu_s * (dds_dsigma(sig) ** 2)) / valley_disc_sqrt(sig)
    G_metric = lambda sig: 1.0 + dds_dsigma(sig) ** 2
    dG_metric = lambda sig: 2.0 * dds_dsigma(sig) * d2ds_dsigma2(sig)

    def V0_mix(sig):
        ds = ds_valley(sig)
        return (
            0.5 * m_sig2 * (sig**2) + 0.25 * lam_sig * (sig**4) + 0.5 * M_s2 * (ds**2)
            + k1 * (sig**2) * ds + mu_s * (ds**3) + k_lin * sig * ds
        )

    def dV0_mix(sig):
        ds = ds_valley(sig)
        return m_sig2 * sig + lam_sig * (sig**3) + 2.0 * k1 * sig * ds + k_lin * ds

    def d2V0_mix(sig):
        ds = ds_valley(sig)
        return m_sig2 + 3.0 * lam_sig * (sig**2) + 2.0 * k1 * ds + (2.0 * k1 * sig + k_lin) * dds_dsigma(sig)

    c_T, e_T = 0.12, 0.015
    F_eff = lambda sig, Tv: V0_mix(sig) + 0.5 * c_T * (Tv**2) * (sig**2) - (e_T / 3.0) * Tv * (sig**3)
    dF_eff = lambda sig, Tv: dV0_mix(sig) + c_T * (Tv**2) * sig - e_T * Tv * (sig**2)
    d2F_eff = lambda sig, Tv: d2V0_mix(sig) + c_T * (Tv**2) - 2.0 * e_T * Tv * sig

    sp_sol = root(lambda x: [dF_eff(x[0], x[1]), d2F_eff(x[0], x[1])], x0=[0.80, 0.282], tol=1e-14)
    T_sp = float(sp_sol.x[1])
    s_dense = np.linspace(0.01, 1.8, 3000)

    def find_ext(Tv):
        dv = dF_eff(s_dense, Tv)
        sc = np.where(dv[:-1] * dv[1:] <= 0.0)[0]
        return (
            brentq(lambda s: dF_eff(s, Tv), s_dense[sc[0]], s_dense[sc[0] + 1]),
            brentq(lambda s: dF_eff(s, Tv), s_dense[sc[-1]], s_dense[sc[-1] + 1]),
        )

    Tc_mix = brentq(lambda Tv: float(F_eff(find_ext(Tv)[1], Tv)), 0.01, T_sp - 1e-4)
    return Tc_mix, find_ext, F_eff, dF_eff, d2F_eff, G_metric, dG_metric


def solve_bounce_robin(Tv, find_ext, F_eff, dF_eff, d2F_eff, G_metric, dG_metric, s_match=1e-6):
    s_bar, s_true = find_ext(Tv)
    G0 = float(G_metric(0.0))
    m_eff = float(np.sqrt(max(d2F_eff(0.0, Tv) / G0, 1e-12)))
    r0_shoot = 0.05
    r_far = max(900.0, 50.0 / m_eff)

    def ode_shoot(r, y):
        s, ds = y
        if s <= -0.05 or s >= 1.8:
            return [ds, 0.0]
        gs, dgs = G_metric(s), dG_metric(s)
        return [ds, (dF_eff(s, Tv) - 0.5 * dgs * (ds**2) - (2.0 / r) * gs * ds) / gs]

    def shoot_eta(eta):
        s0 = s_true - np.exp(-eta)
        if s0 <= s_bar:
            return -1.0
        c0 = dF_eff(s0, Tv) / (3.0 * G_metric(s0))
        ev_z = lambda r, y: y[0]; ev_z.terminal = True; ev_z.direction = -1
        ev_t = lambda r, y: y[1]; ev_t.terminal = True; ev_t.direction = 1
        sol = solve_ivp(ode_shoot, [r0_shoot, r_far], [s0 + 0.5 * c0 * r0_shoot**2, c0 * r0_shoot],
                        events=[ev_z, ev_t], rtol=1e-12, atol=1e-14, method="DOP853")
        return 1.0 if len(sol.t_events[0]) > 0 else -1.0

    eta_lo = -np.log(max(s_true - s_bar * 1.01, 1e-10))
    eta_hi = 16.0
    while shoot_eta(eta_lo) > 0:
        eta_lo -= 0.5
    while shoot_eta(eta_hi) < 0 and eta_hi < 34.0:
        eta_hi += 2.0
    for _ in range(85):
        mid = 0.5 * (eta_lo + eta_hi)
        if shoot_eta(mid) > 0:
            eta_hi = mid
        else:
            eta_lo = mid

    s0_init = float(s_true - np.exp(-0.5 * (eta_lo + eta_hi)))
    c0_init = dF_eff(s0_init, Tv) / (3.0 * G_metric(s0_init))
    ev_tail = lambda r, y: y[0] - s_match; ev_tail.terminal = True; ev_tail.direction = -1
    ev_turn = lambda r, y: y[1]; ev_turn.terminal = True; ev_turn.direction = 1
    sol_shoot = solve_ivp(ode_shoot, [r0_shoot, r_far], [s0_init + 0.5 * c0_init * r0_shoot**2, c0_init * r0_shoot],
                          events=[ev_tail, ev_turn], dense_output=True, rtol=1e-12, atol=1e-14, method="DOP853")
    r_m_init = float(sol_shoot.t[-1])

    x0 = 1e-4
    x_grid = np.linspace(x0, 1.0, 600)
    y_guess = sol_shoot.sol(np.maximum(x_grid * r_m_init, r0_shoot))
    y_guess_x = np.vstack([y_guess[0], r_m_init * y_guess[1]])

    def ode_bvp_scaled(x, y, p):
        s, ds_dx = y
        r_m = np.exp(p[0])
        r = r_m * x
        s_c = np.clip(s, -0.05, 1.8)
        gs, dgs = G_metric(s_c), dG_metric(s_c)
        ds_dr = ds_dx / r_m
        d2s_dr2 = (dF_eff(s_c, Tv) - 0.5 * dgs * (ds_dr**2) - (2.0 / r) * gs * ds_dr) / gs
        return np.vstack([ds_dx, (r_m**2) * d2s_dr2])

    def bc_bvp_scaled(ya, yb, p):
        r_m, s0_p = np.exp(p[0]), p[1]
        acc0_p = dF_eff(s0_p, Tv) / (3.0 * G_metric(s0_p))
        r_a = r_m * x0
        return np.array([
            ya[0] - (s0_p + 0.5 * acc0_p * r_a**2),
            ya[1] - r_m * (acc0_p * r_a),
            yb[0] - s_match,
            yb[1] + r_m * (m_eff + 1.0 / r_m) * yb[0],
        ])

    bvp_sol = solve_bvp(ode_bvp_scaled, bc_bvp_scaled, x_grid, y_guess_x,
                        p=[np.log(r_m_init), s0_init], tol=1e-11, max_nodes=40000)
    assert bvp_sol.success, bvp_sol.message

    r_m, s0_opt = float(np.exp(bvp_sol.p[0])), float(bvp_sol.p[1])
    c0 = dF_eff(s0_opt, Tv) / (3.0 * G_metric(s0_opt))
    xg = np.linspace(x0, 1.0, 8000)
    rg = r_m * xg
    sg, dsg_dx = bvp_sol.sol(xg)
    dsg = dsg_dx / r_m
    s_m, ds_m = float(sg[-1]), float(dsg[-1])
    target_slope = m_eff + 1.0 / r_m
    robin_rel = abs(ds_m / s_m + target_slope) / target_slope
    r_a = rg[0]
    T3_cap = (2.0 * np.pi / 5.0) * G_metric(s0_opt) * (c0**2) * (r_a**5)
    V3_cap = (4.0 * np.pi / 3.0) * F_eff(s0_opt, Tv) * (r_a**3)
    T3 = T3_cap + 4.0 * np.pi * simpson((rg**2) * 0.5 * G_metric(sg) * (dsg**2), x=rg) + np.pi * G0 * (s_m**2) * r_m * (2.0 + m_eff * r_m)
    V3 = V3_cap + 4.0 * np.pi * simpson((rg**2) * F_eff(sg, Tv), x=rg) + np.pi * G0 * m_eff * (s_m**2) * (r_m**2)
    return {"s0": s0_opt, "r_m": r_m, "S3": T3 + V3, "virial": abs(T3 + 3.0 * V3) / max(T3, 1e-12), "robin_rel": robin_rel}


if __name__ == "__main__":
    t0 = time.perf_counter()
    Tc_mix, find_ext, F_eff, dF_eff, d2F_eff, G_metric, dG_metric = build_mixed_valley_model()
    print(f"Coexistence temperature Tc_mix = {Tc_mix:.6f} M_*")
    for frac in [0.40, 0.45, 0.54, 0.72, 0.90]:
        res = solve_bounce_robin(frac * Tc_mix, find_ext, F_eff, dF_eff, d2F_eff, G_metric, dG_metric)
        assert res["S3"] > 0 and res["virial"] < 1e-6 and res["robin_rel"] < 1e-4
        print(f"  T/Tc={frac:4.2f}: s0={res['s0']:.6f}, r_m={res['r_m']:6.2f}, S3={res['S3']:.8f}, "
              f"virial={res['virial']:.2e}, robin_rel={res['robin_rel']:.2e}")
    print(f"Done in {time.perf_counter() - t0:.2f}s.")
''',
    "q336_percolation_negative_result.py": r'''#!/usr/bin/env python3
"""
Primordial Field Unity 4.1r2 (Appendix B.3) — q336_percolation_negative_result.py
Benchmark-specific negative percolation check at v_G/Tc = 0.25 with restored T'^4 prefactor.
"""

import time
import numpy as np
from scipy.integrate import quad
from q335_robin_tail_convergence import build_mixed_valley_model, solve_bounce_robin

M_PL_OBS_TILDE = 2.435e18 / 6.54e16
G_STAR_SM = 106.75


if __name__ == "__main__":
    t0 = time.perf_counter()
    Tc_mix, find_ext, F_eff, dF_eff, d2F_eff, G_metric, dG_metric = build_mixed_valley_model()
    fracs = [0.40, 0.45, 0.54, 0.72, 0.90]
    T_arr = np.array([f * Tc_mix for f in fracs])
    S3_list, d_rho_list = [], []
    dT_fd = 1e-5
    for f in fracs:
        Tv = f * Tc_mix
        _, s_true = find_ext(Tv)
        S3_list.append(solve_bounce_robin(Tv, find_ext, F_eff, dF_eff, d2F_eff, G_metric, dG_metric)["S3"])
        dF_val = float(F_eff(0.0, Tv) - F_eff(s_true, Tv))
        dF_plus = float(F_eff(0.0, Tv + dT_fd) - F_eff(find_ext(Tv + dT_fd)[1], Tv + dT_fd))
        dF_minus = float(F_eff(0.0, Tv - dT_fd) - F_eff(find_ext(Tv - dT_fd)[1], Tv - dT_fd))
        d_rho_list.append(dF_val - Tv * ((dF_plus - dF_minus) / (2.0 * dT_fd)))

    S3T_arr = (0.25**3) * np.array(S3_list) / T_arr
    d_rho_arr = np.array(d_rho_list)

    def H_rad_only(Tp):
        return np.sqrt((((np.pi**2) / 30.0) * G_STAR_SM * (Tp**4)) / (3.0 * (M_PL_OBS_TILDE**2)))

    def H_coupled(Tp):
        d_rho_t = max(float(np.interp(Tp, T_arr, d_rho_arr)), 0.0)
        return np.sqrt((((np.pi**2) / 30.0) * G_STAR_SM * (Tp**4) + d_rho_t) / (3.0 * (M_PL_OBS_TILDE**2)))

    def Gamma_over_T4(Tp):
        s3t = float(np.interp(Tp, T_arr, S3T_arr))
        return 0.0 if s3t > 250.0 else ((s3t / (2.0 * np.pi)) ** 1.5) * np.exp(-s3t)

    v_w, T_ev = 0.85, 0.40 * Tc_mix
    for label, H_fn in [("Pure SM radiation", H_rad_only), ("Coupled radiation + Delta_rho", H_coupled)]:
        I_40, _ = quad(
            lambda Tp: (4.0 * np.pi / 3.0) * (Gamma_over_T4(Tp) * (Tp**3) / H_fn(Tp)) * ((T_ev / Tp) ** 3)
            * ((quad(lambda Tpp: v_w / (T_ev * H_fn(Tpp)), T_ev, Tp, epsabs=1e-7, epsrel=1e-7)[0]) ** 3),
            T_ev, 0.90 * Tc_mix, epsabs=1e-6, epsrel=1e-6,
        )
        dIdt_over_H_40, _ = quad(
            lambda Tp: (4.0 * np.pi * v_w / H_fn(T_ev)) * (Gamma_over_T4(Tp) * (Tp**3) / H_fn(Tp)) * ((T_ev / Tp) ** 3)
            * ((quad(lambda Tpp: v_w / (T_ev * H_fn(Tpp)), T_ev, Tp, epsabs=1e-7, epsrel=1e-7)[0]) ** 2),
            T_ev, 0.90 * Tc_mix, epsabs=1e-6, epsrel=1e-6,
        )
        assert I_40 < 0.34 and dIdt_over_H_40 < 3.0
        print(f"  [{label:30s}] at 0.40 Tc: I={I_40:.4e}, f_fv={np.exp(-I_40):.7f}, (dI/dt)/H={dIdt_over_H_40:.4e}")
    print(f"Done in {time.perf_counter() - t0:.2f}s.")
''',
    "q340_isolated_wall_radiation.py": r'''#!/usr/bin/env python3
"""
Primordial Field Unity 4.1r2 (Appendix B.3) — q340_isolated_wall_radiation.py
Conditional global quadratic-energy diagnostic with reconciled logistic 10-90% width
(gap = 6.286 code-scale units = 1.4304 logistic 10-90% widths) and empty B2 n=1 flags.
"""

import time
import numpy as np

M_STAR_GEV = 6.54e16
R0_TILDE = M_STAR_GEV / 6.92e15
DELTA_V5 = 0.01698315
I_W4_WARPED = 4.9867994906
ZETA_B2 = 4.38073e-4
SCALE_B2 = 1.0 / np.sqrt(ZETA_B2)


def run_benchmark(label, delta_v5, wall_width, v_wall, r_start, t_end, r_rad, omega_cut, nr=161, r_max=121.0):
    r_end = r_start + v_wall * t_end
    e_scalar_4d = (I_W4_WARPED * delta_v5) * ((4.0 / 3.0) * np.pi * (r_end**3 - r_start**3))
    w_10_90 = 2.0 * np.log(9.0) * wall_width
    print(f"\n[{label}]")
    print(f"  R = {r_start:.1f} -> {r_end:.1f}, w_scale = {wall_width:.2f}, w_10-90 = {w_10_90:.2f}")
    print(f"  r_rad = {r_rad:.1f} (gap = {(r_rad-r_end)/wall_width:.3f} w_scale = {(r_rad-r_end)/w_10_90:.4f} logistic widths)")
    print(f"  Swept reservoir E_scalar_4D = {e_scalar_4d:.4e} M_*^1")

    dt = 0.04 * (wall_width / 3.5)
    steps = int(round(t_end / dt))
    r = np.linspace(1.0, r_max, nr)
    dr = r[1] - r[0]
    Z_bg = lambda r_arr, t_val, moving=True: 0.05 + 0.95 / (1.0 + np.exp((r_arr - ((r_start + v_wall * t_val) if moving else r_start)) / wall_width))

    def evolve_channel(ell, n_kk):
        V_pot = ell * (ell + 1) / (r**2) + (n_kk / R0_TILDE) ** 2

        def build_basis(t_ev, moving):
            Zt = Z_bg(r, t_ev, moving=moving)
            wt, Lt = Zt * dr, 0.5 * (Zt[:-1] + Zt[1:]) / dr
            inv_sq = 1.0 / np.sqrt(wt[1:-1])
            K = np.zeros((nr - 2, nr - 2))
            for j in range(nr - 2):
                i = j + 1
                K[j, j] = Lt[i - 1] + Lt[i] + wt[i] * V_pot[i]
                if j > 0: K[j, j - 1] = -Lt[i - 1]
                if j < nr - 3: K[j, j + 1] = -Lt[i]
            evals, evecs = np.linalg.eigh((K * inv_sq[:, None]) * inv_sq[None, :])
            psi = np.zeros((nr, nr - 2)); psi[1:-1, :] = evecs * inv_sq[:, None]
            return np.sqrt(evals), psi, wt

        om0, psi0, wt0 = build_basis(0.0, False)
        om_e, psi_e, wt_e = build_basis(t_end, True)
        keep = om0 <= omega_cut
        if not np.any(keep): return 0, 0.0
        om0_k, psi0_k, om_e_k, psi_e_k = om0[keep], psi0[:, keep], om_e[keep], psi_e[:, keep]
        U0_k = psi0_k / np.sqrt(2.0 * om0_k[None, :])

        def vel_ct(t_ev, om_a, psi_a, wt_a):
            Zt = Z_bg(r, t_ev, True)
            dZt = (Z_bg(r, t_ev + dt, True) - Z_bg(r, t_ev - dt, True)) / (2.0 * dt)
            s_r = 0.5 * dZt / Zt
            return float(np.sum(np.sum((wt_a[:, None] * (psi_a**2)) * (s_r[:, None] ** 2), axis=0) / (4.0 * om_a)))

        def run_sub(moving):
            Fm, Fc = U0_k * np.exp(+1j * om0_k[None, :] * 0.5 * dt), U0_k * np.exp(-1j * om0_k[None, :] * 0.5 * dt)
            for s in range(1, steps + 1):
                tc = s * dt
                Zp, Zc, Zn = Z_bg(r, tc - dt, moving), Z_bg(r, tc, moving), Z_bg(r, tc + dt, moving)
                wc, wh_p, wh_m, Lc = Zc * dr, 0.5 * (Zc + Zn) * dr, 0.5 * (Zp + Zc) * dr, 0.5 * (Zc[:-1] + Zc[1:]) / dr
                rhs = np.zeros_like(Fc, dtype=complex)
                rhs[1:-1, :] = Lc[1:, None] * (Fc[2:, :] - Fc[1:-1, :]) - Lc[:-1, None] * (Fc[1:-1, :] - Fc[:-2, :]) - (wc[1:-1] * V_pot[1:-1])[:, None] * Fc[1:-1, :]
                Fn = np.zeros_like(Fc, dtype=complex)
                Fn[1:-1, :] = Fc[1:-1, :] + (wh_m[1:-1] / wh_p[1:-1])[:, None] * (Fc[1:-1, :] - Fm[1:-1, :]) + ((dt**2) / wh_p[1:-1])[:, None] * rhs[1:-1, :]
                Fm, Fc = Fc, Fn
            Zt = Z_bg(r, t_end, moving)
            wt, Lt, dt_F = Zt * dr, 0.5 * (Zt[:-1] + Zt[1:]) / dr, (Fc - Fm) / dt
            Ef = float(0.5 * np.sum(wt[:, None] * (np.abs(dt_F) ** 2 + V_pot[:, None] * (np.abs(Fc) ** 2))) + 0.5 * np.sum(Lt[:, None] * (np.abs(Fc[1:, :] - Fc[:-1, :]) ** 2)))
            return float(0.5 * np.sum(om0_k)), Ef

        E0_s, Ef_s = run_sub(False)
        E0_m, Ef_m = run_sub(True)
        d_vel = vel_ct(t_end, om_e_k, psi_e_k, wt_e) - vel_ct(0.0, om0_k, psi0_k, wt0)
        return int(np.sum(keep)), (Ef_m - E0_m) - (Ef_s - E0_s) - float(0.5 * np.sum(om_e_k - om0_k)) - d_vel

    tot_net = 0.0
    for n_kk in range(2):
        for ell in range(3):
            nm, net_e = evolve_channel(ell, n_kk)
            tot_net += (2 * ell + 1) * (1 if ell == 0 else 2) * net_e
            if nm == 0:
                print(f"    [Note] Channel (n={n_kk}, ell={ell}) empty: flat KK threshold > omega_cut={omega_cut:.5f} M_*")
    e_g = 45.0 * tot_net
    print(f"  Global diagnostic numerator = {e_g:+.4e} M_*^1 (ratio = {e_g/e_scalar_4d:+.3e})")


if __name__ == "__main__":
    t0 = time.perf_counter()
    run_benchmark("Path A (Reference)", DELTA_V5, 3.5, 0.45, 45.0, 40.0, 85.0, 0.85, nr=161, r_max=121.0)
    run_benchmark("Path B2 (Matched Wall-Unit)", DELTA_V5 * ZETA_B2, 3.5 * SCALE_B2, 0.45,
                  45.0 * SCALE_B2, 40.0 * SCALE_B2, 85.0 * SCALE_B2, 0.85 / SCALE_B2, nr=161, r_max=121.0 * SCALE_B2)
    print(f"\nDone in {time.perf_counter() - t0:.2f}s.")
''',
}


def main():
    zip_path = Path("pfu_v4_1r2_reproducibility_archive.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in FILES.items():
            zf.writestr(name, content)
    print(f"Created {zip_path.resolve()} with {len(FILES)} files:")
    for name in FILES:
        print(f"  - {name}")


if __name__ == "__main__":
    main()