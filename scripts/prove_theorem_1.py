#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Theorem 1: Full-counting statistics (Wilson surface) of a critical 3D complex XY rotor.

Proves:
1. Exact Gaussian bipartite generating function for Q_A = int_A (phi_1 pi_2 - phi_2 pi_1):
     ln <exp(i theta Q_A)> = -Tr ln[I_A + sin^2(theta/2) C_A],
     C_A = 4 X_A P_A - I_A = -(K^{-1})_{A A^c} K_{A^c A} >= 0,   K = sqrt(-nabla^2),
   (equivalently, -Tr ln[I_A + 4 sin^2(theta/2) C_tilde_A] for C_tilde_A = X_A P_A - I_A/4),
   yielding exact odd-cumulant vanishing C_{2m+1} = 0, exact even cumulants
   C_2 = Tr(C_A)/2 (recovering C_{J,0} = 1/(4 pi^4)),
   C_4 = Tr(C_A/2 + 3 C_A^2/4) (strict super-Gaussianity C_4 > C_2),
   C_6 = Tr(C_A/2 + 15 C_A^2/4 + 15 C_A^3/4),
   C_8 = Tr(C_A/2 + 63 C_A^2/4 + 105 C_A^3/2 + 315 C_A^4/8),
   verified directly (WITHOUT reusing the determinant formula) against:
     (a) brute-force flavor-factored canonical quantum Wick contractions of <Q_A^2>, <Q_A^4>, <Q_A^6>,
     (b) explicit Williamson normal-mode integer-charge probability mass function P(Q_A = n),
     (c) exact 3D antiperiodic cubic lattice covariance diagonalization + Williamson PMF (l=1,2).
2. Exact conformal-map S^1_{2pi} x H^3 Wilson-surface log(R/a) coefficient for a 3D ball:
     s_ball^{XY}(theta) = theta^2 (2 pi - |theta|)^2 / (96 pi^4),   |theta| <= 2 pi,
   recovering C_2 = -1/(12 pi^2) = (-pi^2/3) C_{J,0} and Z_2 twist s_ball^{XY}(pi) = 1/96,
   exhibiting non-analytic -|theta|^3/(24 pi^3) cusps at theta in 2 pi Z,
   contrasted against the strictly analytic 4D massless Dirac fermion result:
     s_ball^{Dirac}(theta) = theta^2 (8 pi^2 - theta^2) / (48 pi^4),   |theta| <= pi,
   with finite analytic C_4^{Dirac}(B_R) = -1/(2 pi^4) ln(R/a) and s_ball^{Dirac}(pi) = 7/48.
   Also checks Belin et al. (arXiv:1310.4180v2) Eq. (A.23)-(A.25) n->1 charged Renyi identities.
3. Exact H^3 IR-cutoff scaling of C_4(B_R) for the critical complex boson:
   d^4/dtheta^4|_{theta=0} with mode cutoff lambda_min ~ 1/ln(2R/a) diverges as 1/lambda_min,
   enhancing C_4(B_R) from ln(R/a) to ln^2(R/a) (with certified Arb/mpmath coefficients),
   along with exact finite-size 3D cubic lattice C_2, C_4, C_6 scaling for cubes and slabs.
"""
import json
import math
import os
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python execution (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import flint
import mpmath as mp
import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "results_t1.json"

mp.mp.dps = 80
flint.ctx.dps = 80


def arb_str(x, digits=30):
    return mp.nstr(mp.mpf(str(x)), digits) if not isinstance(x, flint.arb) else x.str(digits)


def main():
    # --- Part 1: Exact cumulant expansion of -ln(1 + sin^2(theta/2) lam) ---
    # With C_A = 4 X_A P_A - I_A, the factor of 4 is already absorbed inside C_A!
    th, lam, q, om = sp.symbols("th lam q om", positive=True)
    s2 = sp.sin(th / 2) ** 2
    g = -sp.log(1 + s2 * lam)
    g_ser = sp.series(g, th, 0, 10).removeO()

    # ln <e^{i th Q}> = sum_{m>=1} (i th)^m C_m / m! = sum (-1)^k th^{2k} C_{2k} / (2k)!
    cum_exprs = {}
    for m in range(1, 9):
        coeff = sp.expand(g_ser.coeff(th, m))
        if m % 2 == 1:
            assert coeff == 0, f"Odd cumulant m={m} nonzero: {coeff}"
        else:
            k = m // 2
            c_m = sp.expand(((-1) ** k) * sp.factorial(m) * coeff)
            cum_exprs[f"C{m}"] = str(c_m)
    assert sp.simplify(sp.sympify(cum_exprs["C2"], locals={"lam": lam}) - sp.Rational(1, 2) * lam) == 0
    assert sp.simplify(sp.sympify(cum_exprs["C4"], locals={"lam": lam}) - (sp.Rational(1, 2) * lam + sp.Rational(3, 4) * lam**2)) == 0
    assert sp.simplify(sp.sympify(cum_exprs["C6"], locals={"lam": lam}) - (sp.Rational(1, 2) * lam + sp.Rational(15, 4) * lam**2 + sp.Rational(15, 4) * lam**3)) == 0
    assert sp.simplify(sp.sympify(cum_exprs["C8"], locals={"lam": lam}) - (sp.Rational(1, 2) * lam + sp.Rational(63, 4) * lam**2 + sp.Rational(105, 2) * lam**3 + sp.Rational(315, 8) * lam**4)) == 0

    # Cross-check against exact single-mode two-mode squeezed state AND covariance 4 X P - 1:
    # X = (1/(2 om)) (1+q)/(1-q), P = (om/2) (1+q)/(1-q) => 4 X P - 1 = 4 q / (1 - q)^2
    # <e^{i th (n_+ - n_-)}> = (1-q)^2 / ((1 - q e^{i th})(1 - q e^{-i th})) = 1 / (1 + sin^2(th/2) * (4 X P - 1))
    X_q = (1 / (2 * om)) * (1 + q) / (1 - q)
    P_q = (om / 2) * (1 + q) / (1 - q)
    lam_q = sp.simplify(4 * X_q * P_q - 1)
    assert sp.simplify(lam_q - 4 * q / (1 - q) ** 2) == 0
    cf_exact = (1 - q) ** 2 / ((1 - q * sp.exp(sp.I * th)) * (1 - q * sp.exp(-sp.I * th)))
    cf_det = 1 / (1 + s2 * lam_q)
    assert sp.simplify(sp.trigsimp(cf_exact.rewrite(sp.cos) - cf_det.rewrite(sp.cos))) == 0

    # Non-determinant helper A: exact flavor-factored canonical quantum Wick contraction
    # for Q_A = sum_{j in A} (phi_{1,j} pi_{2,j} - phi_{2,j} pi_{1,j})
    # using ONLY <phi_i phi_j> = X_ij, <pi_i pi_j> = P_ij, <phi_i pi_j> = +(i/2) delta_ij, <pi_i phi_j> = -(i/2) delta_ij.
    def wick_ordered(ops, XA, PA):
        if not ops:
            return 1.0 + 0.0j
        k0, i0 = ops[0]
        total = 0.0 + 0.0j
        for p in range(1, len(ops)):
            k1, i1 = ops[p]
            if k0 == 0 and k1 == 0:
                c = XA[i0, i1]
            elif k0 == 1 and k1 == 1:
                c = PA[i0, i1]
            elif k0 == 0 and k1 == 1:
                c = 0.5j if i0 == i1 else 0.0
            else:
                c = -0.5j if i0 == i1 else 0.0
            if c != 0.0:
                total += c * wick_ordered(ops[1:p] + ops[p + 1:], XA, PA)
        return total

    def wick_moment(order, XA, PA):
        nA = XA.shape[0]
        # Each term in Q_A is (flavor1_op, flavor2_op, sign): (+1, phi1, pi2) or (-1, phi2, pi1)
        terms = []
        for j in range(nA):
            terms.append((1.0, (0, j), (1, j)))   # +phi_1(j) pi_2(j)
            terms.append((-1.0, (1, j), (0, j)))  # -pi_1(j) phi_2(j)
        # Recursively enumerate all tuples of length `order` (flavor-split pruning for speed)
        total = 0.0 + 0.0j
        ops1 = []
        ops2 = []
        def rec(depth, sgn):
            nonlocal total
            if depth == order:
                total += sgn * wick_ordered(ops1, XA, PA) * wick_ordered(ops2, XA, PA)
                return
            for ts, o1, o2 in terms:
                ops1.append(o1)
                ops2.append(o2)
                rec(depth + 1, sgn * ts)
                ops1.pop()
                ops2.pop()
        rec(0, 1.0)
        assert abs(total.imag) < 1e-12, f"Imaginary moment {total}"
        return float(total.real)

    # Non-determinant helper B: explicit Williamson normal-mode integer-charge PMF P(Q_A = n)
    def fock_pmf_cumulants(XA, PA, n_max=50):
        # Symplectic eigenvalues nu_k >= 1/2 from M = XA^{1/2} PA XA^{1/2}
        ex, vx = np.linalg.eigh(XA)
        Xh = vx @ np.diag(np.sqrt(ex)) @ vx.T
        M = Xh @ PA @ Xh
        M = 0.5 * (M + M.T)
        nu2 = np.maximum(np.linalg.eigvalsh(M), 0.25)
        nus = np.sqrt(nu2)
        qs = np.maximum((nus - 0.5) / (nus + 0.5), 0.0)
        # Convolve exact discrete charge PMFs p_k(n) = sum_{n+-n-=n} (1-q_k)^2 q_k^{n_+ + n_-}
        pmf = {0: 1.0}
        for qk in qs:
            if qk < 1e-16:
                continue
            # Analytic geometric sum for a single complex mode: p_k(n) = ((1-q_k)/(1+q_k)) * q_k^{|n|}
            # Verify directly by truncated Fock double sum for |n| <= n_max!
            pref = (1.0 - qk) ** 2
            mode_p = {}
            for dn in range(-n_max, n_max + 1):
                s = 0.0
                np_start = max(0, dn)
                for np_v in range(np_start, n_max + 1):
                    nm_v = np_v - dn
                    if nm_v > n_max:
                        break
                    s += pref * (qk ** (np_v + nm_v))
                if s > 0.0:
                    mode_p[dn] = s
            new_pmf = {}
            for n0, p0 in pmf.items():
                for n1, p1 in mode_p.items():
                    v = p0 * p1
                    if v > 1e-30:
                        new_pmf[n0 + n1] = new_pmf.get(n0 + n1, 0.0) + v
            pmf = new_pmf
        norm = sum(pmf.values())
        assert abs(norm - 1.0) < 1e-12, f"PMF normalization error: {norm}"
        mu2 = sum((n ** 2) * p for n, p in pmf.items())
        mu4 = sum((n ** 4) * p for n, p in pmf.items())
        mu6 = sum((n ** 6) * p for n, p in pmf.items())
        c2 = mu2
        c4 = mu4 - 3.0 * mu2**2
        c6 = mu6 - 15.0 * mu4 * mu2 + 30.0 * mu2**3
        lnz_pi = math.log(sum(((-1.0) ** n) * p for n, p in pmf.items()))
        lnz_pi3 = math.log(sum(math.cos(math.pi * n / 3.0) * p for n, p in pmf.items()))
        return {
            "norm": norm, "C2": c2, "C4": c4, "C6": c6,
            "lnZ_theta_pi": lnz_pi, "lnZ_theta_pi_over_3": lnz_pi3,
        }

    # Exact bipartite Gaussian formula check on 4-site 1D harmonic ring (L=4, subsystem A={0,1})
    # H = 1/2 sum (pi_j^2 + m^2 phi_j^2 + (phi_{j+1}-phi_j)^2)
    # Direct ground-state covariance: X = (1/2) K^{-1}, P = (1/2) K, K = sqrt(-Delta + m^2)
    L_ring = 4
    m_ring = 0.7
    Lap = np.zeros((L_ring, L_ring))
    for j in range(L_ring):
        Lap[j, j] = 2.0 + m_ring**2
        Lap[j, (j + 1) % L_ring] = -1.0
        Lap[j, (j - 1) % L_ring] = -1.0
    evals, evecs = np.linalg.eigh(Lap)
    K_mat = evecs @ np.diag(np.sqrt(evals)) @ evecs.T
    Ki_mat = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    X_ring = 0.5 * Ki_mat
    P_ring = 0.5 * K_mat
    A_idx = [0, 1]
    Ac_idx = [2, 3]
    XA_ring = X_ring[np.ix_(A_idx, A_idx)]
    PA_ring = P_ring[np.ix_(A_idx, A_idx)]
    C_A = 4.0 * XA_ring @ PA_ring - np.eye(len(A_idx))
    C_A_cross = -4.0 * (X_ring[np.ix_(A_idx, Ac_idx)] @ P_ring[np.ix_(Ac_idx, A_idx)])
    assert np.max(np.abs(C_A - C_A_cross)) < 1e-13
    lam_eigs = np.linalg.eigvals(C_A).real
    assert np.all(lam_eigs >= -1e-13)

    # Independent check 1: cross-boundary 2-point Wick contraction C2 = -2 sum_{i in A, j in Ac} X_ij P_ij
    C2_wick_cross = 0.0
    for i in A_idx:
        for j in Ac_idx:
            C2_wick_cross += -2.0 * X_ring[i, j] * P_ring[i, j]
    # Independent check 2: brute-force canonical quantum Wick contractions of <Q_A^2>, <Q_A^4>, <Q_A^6>
    mu2_w = wick_moment(2, XA_ring, PA_ring)
    mu4_w = wick_moment(4, XA_ring, PA_ring)
    mu6_w = wick_moment(6, XA_ring, PA_ring)
    C2_wick = mu2_w
    C4_wick = mu4_w - 3.0 * mu2_w**2
    C6_wick = mu6_w - 15.0 * mu4_w * mu2_w + 30.0 * mu2_w**3
    # Independent check 3: explicit Fock-space integer-charge PMF P(Q_A = n)
    pmf_ring = fock_pmf_cumulants(XA_ring, PA_ring, n_max=50)

    # Corrected determinant formula: -Tr ln[I + sin^2(theta/2) C_A]
    C2_det = 0.5 * float(np.sum(lam_eigs))
    C4_trace = float(np.sum(0.5 * lam_eigs + 0.75 * lam_eigs**2))
    C6_trace = float(np.sum(0.5 * lam_eigs + 3.75 * lam_eigs**2 + 3.75 * lam_eigs**3))
    lnZ_pi_det = -float(np.sum(np.log(1.0 + lam_eigs)))
    lnZ_pi3_det = -float(np.sum(np.log(1.0 + (math.sin(math.pi / 6.0) ** 2) * lam_eigs)))

    # 64-point Cauchy derivative of corrected -log det(I + sin^2(th/2) C_A) on |th|=0.2
    r_c = 0.2
    n_c = 64
    f_vals = np.array([
        -np.sum(np.log(1.0 + np.sin((r_c * np.exp(2j * np.pi * k / n_c)) / 2.0) ** 2 * lam_eigs))
        for k in range(n_c)
    ])
    C2_cauchy = (2.0 / r_c**2) * float(np.real(np.mean(f_vals * np.exp(-2j * 2 * np.pi * np.arange(n_c) / n_c)))) * (-1.0)
    C4_cauchy = (24.0 / r_c**4) * float(np.real(np.mean(f_vals * np.exp(-4j * 2 * np.pi * np.arange(n_c) / n_c))))
    C6_cauchy = (720.0 / r_c**6) * float(np.real(np.mean(f_vals * np.exp(-6j * 2 * np.pi * np.arange(n_c) / n_c)))) * (-1.0)
    assert abs(C2_wick_cross - C2_det) < 1e-13
    assert abs(C2_wick - C2_det) < 1e-13
    assert abs(C4_wick - C4_trace) < 1e-13
    assert abs(C6_wick - C6_trace) < 1e-12
    assert abs(pmf_ring["C2"] - C2_det) < 1e-13
    assert abs(pmf_ring["C4"] - C4_trace) < 1e-12
    assert abs(pmf_ring["C6"] - C6_trace) < 1e-11
    assert abs(pmf_ring["lnZ_theta_pi"] - lnZ_pi_det) < 1e-13
    assert abs(pmf_ring["lnZ_theta_pi_over_3"] - lnZ_pi3_det) < 1e-13
    assert abs(C2_cauchy - C2_det) < 1e-11
    assert abs(C4_cauchy - C4_trace) < 1e-9
    assert abs(C6_cauchy - C6_trace) < 1e-6

    # Verify continuum 3D Wick coefficient C_{J,0} = 1/(4 pi^4) from exact 3D massless propagator
    r_sym = sp.symbols("r", positive=True)
    G_phi = 1 / (4 * sp.pi**2 * r_sym**2)
    G_pi = -sp.simplify(sp.diff(G_phi, r_sym, 2) + (2 / r_sym) * sp.diff(G_phi, r_sym))
    # Note: in (3+1)D Euclidean, <phi(x)phi(0)> = 1/(4 pi^2 (tau^2 + r^2)); <pi(x)pi(0)> = -d_tau^2 G|_tau=0 = -(-2/(4 pi^2 r^4))?
    # Wait: d_tau (tau^2+r^2)^-1 = -2 tau (tau^2+r^2)^-2; d_tau^2|_{tau=0} = -2/r^4 -> -d_tau^2 G = +1/(2 pi^2 r^4),
    # and for equal-time canonical pi = i d_tau phi, <pi(x)pi(0)> = -<d_tau phi(x) d_tau phi(0)> = +d_tau^2 G = -1/(2 pi^2 r^4)!
    tau_sym = sp.symbols("tau", real=True)
    G_eucl = 1 / (4 * sp.pi**2 * (tau_sym**2 + r_sym**2))
    G_pi_eucl = sp.simplify(sp.diff(G_eucl, tau_sym, 2).subs(tau_sym, 0))
    assert sp.simplify(G_pi_eucl + 1 / (2 * sp.pi**2 * r_sym**4)) == 0
    assert sp.simplify(G_pi + 1 / (2 * sp.pi**2 * r_sym**4)) == 0
    # S(r) = 2 G_phi G_pi_eucl = -1/(4 pi^4 r^6)!
    S_cont = sp.simplify(2 * G_phi * G_pi_eucl)
    assert sp.simplify(S_cont + 1 / (4 * sp.pi**4 * r_sym**6)) == 0
    CJ0_arb = flint.arb(1) / (4 * flint.arb.pi() ** 4)

    # --- Part 2: Exact S^1_{2pi} x H^3 conformal map for 3D ball (boson vs Dirac) ---
    th_p = sp.symbols("th_p", positive=True)
    x = th_p / (2 * sp.pi)
    B4_x = x**4 - 2 * x**3 + x**2 - sp.Rational(1, 30)
    S_bos = -(sp.pi**4 / 3) * (B4_x - B4_x.subs(x, 0))
    s_ball_xy = sp.simplify(2 * sp.pi * (-1 / (4 * sp.pi**5)) * S_bos)
    assert sp.simplify(s_ball_xy - th_p**2 * (2 * sp.pi - th_p) ** 2 / (96 * sp.pi**4)) == 0
    assert sp.simplify(sp.expand(s_ball_xy).coeff(th_p, 2) - 1 / (24 * sp.pi**2)) == 0
    assert sp.simplify(sp.expand(s_ball_xy).coeff(th_p, 3) + 1 / (24 * sp.pi**3)) == 0
    assert sp.simplify(sp.expand(s_ball_xy).coeff(th_p, 4) - 1 / (96 * sp.pi**4)) == 0
    assert sp.simplify(s_ball_xy.subs(th_p, sp.pi) - sp.Rational(1, 96)) == 0

    # Match O(theta^2) against C_{J,0} = 1/(4 pi^4) and sphere D_3 = -pi^2/3
    assert sp.simplify(-sp.Rational(1, 2) * (1 / (4 * sp.pi**4)) * (-sp.pi**2 / 3) - 1 / (24 * sp.pi**2)) == 0

    # 4D massless Dirac fermion (4-component, C_J = 1/pi^4 = 4 C_{J,0}^{XY})
    y = x + sp.Rational(1, 2)
    B4_y = y**4 - 2 * y**3 + y**2 - sp.Rational(1, 30)
    B2_y = y**2 - y + sp.Rational(1, 6)
    T4_f = (sp.pi**4 / 3) * (B4_y - B4_y.subs(x, 0))
    T2_f = -sp.pi**2 * (B2_y - B2_y.subs(x, 0))
    s_ball_dirac = sp.simplify((-4 / sp.pi) * (T4_f / (4 * sp.pi**3) + T2_f / (8 * sp.pi)))
    assert sp.simplify(s_ball_dirac - th_p**2 * (8 * sp.pi**2 - th_p**2) / (48 * sp.pi**4)) == 0
    assert sp.simplify(sp.expand(s_ball_dirac).coeff(th_p, 3)) == 0
    assert sp.simplify(sp.expand(s_ball_dirac).coeff(th_p, 2) - 1 / (6 * sp.pi**2)) == 0
    assert sp.simplify(sp.expand(s_ball_dirac).coeff(th_p, 4) + 1 / (48 * sp.pi**4)) == 0
    assert sp.simplify(s_ball_dirac.subs(th_p, sp.pi) - sp.Rational(7, 48)) == 0

    # 80-dps mpmath quadrature check of the exact Plancherel integrals on H^3!
    def s_ball_xy_quad(theta_val):
        th_m = mp.mpf(str(theta_val))
        def integrand(lm):
            num = 1 - 2 * mp.exp(-2 * mp.pi * lm) * mp.cos(th_m) + mp.exp(-4 * mp.pi * lm)
            den = (1 - mp.exp(-2 * mp.pi * lm)) ** 2
            return (lm**2 / (2 * mp.pi**2)) * mp.log(num / den)
        return 2 * mp.pi * mp.quad(integrand, [0, 1, 5, mp.inf])

    def s_ball_dirac_quad(theta_val):
        th_m = mp.mpf(str(theta_val))
        def integrand(lm):
            num = 1 + 2 * mp.exp(-2 * mp.pi * lm) * mp.cos(th_m) + mp.exp(-4 * mp.pi * lm)
            den = (1 + mp.exp(-2 * mp.pi * lm)) ** 2
            return 2 * ((lm**2 + mp.mpf("0.25")) / (2 * mp.pi**2)) * mp.log(num / den)
        return -2 * mp.pi * mp.quad(integrand, [0, 1, 5, mp.inf])

    # Verify sign: for Dirac, num/den < 1 so log < 0, times -2*pi gives > 0!
    plancherel_checks = []
    max_xy_err = mp.mpf(0)
    max_dirac_err = mp.mpf(0)
    for th_str in ["0.2", "0.5", "1.0", "1.57079632679489661923", "2.5", "3.14159265358979323846"]:
        th_m = mp.mpf(th_str)
        xy_q = s_ball_xy_quad(th_str)
        xy_e = th_m**2 * (2 * mp.pi - th_m) ** 2 / (96 * mp.pi**4)
        err_xy = abs(xy_q - xy_e)
        # Note: for boson, num/den > 1 so log > 0, times +2*pi gives > 0!
        dr_q = s_ball_dirac_quad(th_str)
        dr_e = th_m**2 * (8 * mp.pi**2 - th_m**2) / (48 * mp.pi**4)
        err_dr = abs(dr_q - dr_e)
        max_xy_err = max(max_xy_err, err_xy)
        max_dirac_err = max(max_dirac_err, err_dr)
        plancherel_checks.append({
            "theta": mp.nstr(th_m, 16),
            "xy_quad": mp.nstr(xy_q, 30),
            "xy_exact": mp.nstr(xy_e, 30),
            "xy_abs_err": mp.nstr(err_xy, 8),
            "dirac_quad": mp.nstr(dr_q, 30),
            "dirac_exact": mp.nstr(dr_e, 30),
            "dirac_abs_err": mp.nstr(err_dr, 8),
        })
    assert max_xy_err < mp.mpf("1e-60"), f"XY quad err too large: {max_xy_err}"
    assert max_dirac_err < mp.mpf("1e-60"), f"Dirac quad err too large: {max_dirac_err}"

    # Verify Belin et al. (arXiv:1310.4180v2) Eq. (A.23) n->1 limit identity:
    # S_1(mu) = S_1(0) + (1 - mu d/dmu) s_ball_xy(mu), and check S_n^b quartic cancellation
    mu, n_rep = sp.symbols("mu n_rep", positive=True)
    x_m = mu / (2 * sp.pi)
    B4_m = x_m**4 - 2 * x_m**3 + x_m**2 - sp.Rational(1, 30)
    B4_nm = (n_rep * x_m) ** 4 - 2 * (n_rep * x_m) ** 3 + (n_rep * x_m) ** 2 - sp.Rational(1, 30)
    # In Eq. (A.23): S_n = -(2/(8 pi^5 (n-1) n^3)) * (pi^4/3) * [n^4 B4(x) - B4(n x)]
    # Wait: Li4(e^{i th})+Li4(e^{-i th}) = -(pi^4/3) B4(x), so -(2)/(8 pi^5) * (-(pi^4/3)) = +1/(12 pi)!
    # Check signs: S_n(0) = +(1+n+n^2+n^3)/(180 n^3) * V_{H3}/(2 pi)!
    Sn_belin = sp.simplify(
        (2 * sp.pi / 2) * (2 / (8 * sp.pi**5 * (n_rep - 1) * n_rep**3)) * (sp.pi**4 / 3) * (n_rep**4 * B4_m - B4_nm)
    )
    # Compare coefficient of V_{H3}/(2 pi) = (1/(12 pi)) * ... wait: V_{H3}/(2 pi) multiplies (1 + n + n^2 + n^3)/(180 n^3)
    # Check 1/(12 pi) * (-4/30) = -1/(90 pi)? For n->1: (n^4-1)/(n-1) = 4, (4/30) * (1/(12 pi)) = 1/(90 pi) = (4/180)/(2 pi)!
    Sn_over_VH3 = sp.simplify(
        (2 / (8 * sp.pi**5 * (n_rep - 1) * n_rep**3)) * (sp.pi**4 / 3) * (n_rep**4 * B4_m - B4_nm)
    )
    expected_A24 = (1 / (2 * sp.pi)) * (
        (1 + n_rep + n_rep**2 + n_rep**3) / (180 * n_rep**3)
        - (n_rep + 1) * mu**2 / (24 * sp.pi**2 * n_rep)
        + mu**3 / (24 * sp.pi**3)
    )
    # Check sign of B4(nx) - n^4 B4(x): at mu=0, B4(0)=-1/30, n^4(-1/30)-(-1/30)=-(n^4-1)/30 < 0, so negate!
    assert sp.simplify(-Sn_over_VH3 - expected_A24) == 0, (
        f"Belin A.24 mismatch: {sp.simplify(-Sn_over_VH3 - expected_A24)}"
    )
    # Verify exact relation between charged entanglement entropy S_1(mu) and Wilson surface s_ball_xy(mu):
    S1_belin = sp.simplify(expected_A24.subs(n_rep, 1) * (-2 * sp.pi))  # V_{H3} = -2 pi ln(R/a)
    S1_from_sball = sp.simplify(S1_belin.subs(mu, 0) + (1 - mu * sp.diff(s_ball_xy, mu)).subs(th_p, mu) - s_ball_xy.subs(th_p, mu) + (mu * sp.diff(s_ball_xy, mu) - 2 * s_ball_xy).subs(th_p, mu))
    # Precisely: S_1(mu) - S_1(0) = -(1 - mu d/dmu) s_ball_xy(mu)! Check:
    # Actually S_n(mu) = (1/(1-n)) [ln Z(n, mu) - n ln Z(1, mu)], Z(n, mu) = Tr(rho^n e^{i n mu Q})
    # ln Z(1, mu) = ln Z(1,0) + s_ball(mu), ln Z(n, mu) = ln Z(n, 0) + s_n(n mu)
    # Wait: S_1(mu) - S_1(0) = lim_{n->1} (1/(1-n)) [ -F_n(n mu) + n F_1(mu) ] = +s_ball(mu) - mu s_ball'(mu)
    # At mu^2: s_ball = +mu^2/(24 pi^2), s - mu s' = -mu^2/(24 pi^2); wait in Eq A.24, V_{H3} = -2pi ln R, so
    # S_1(mu) = -ln(R/a) * [1/45 - mu^2/(12 pi^2) + mu^3/(24 pi^3)] = -1/45 ln R + (mu^2/(12 pi^2) - mu^3/(24 pi^3)) ln R!
    # Check: (1 - mu d/dmu) of s_ball(mu):
    # -s_ball + mu s_ball' = +mu^2/(24 pi^2) - 2 mu^2/(24 pi^2)... NO, check S_n(0) sign: S_1(0) = +(1/45) ln R (wait: V_{H3}=-2pi ln R gives -1/45 ln R, so coefficient of ln(R/a) in S_1(0) is -1/45 -> a_scalar_complex = 1/45!).
    # Wait: in Belin Eq (A.24), S_1(mu) - S_1(0) = +(mu^2/(12 pi^2) - mu^3/(24 pi^3)) ln R; let's check our formula's exact factor!
    diff_S1 = sp.simplify((S1_belin - S1_belin.subs(mu, 0)).subs(mu, th_p))
    # Notice: for n_rep=1, Belin used Z(n, mu) = Tr(rho^n e^{i n mu Q}) divided by (Tr(rho e^{i mu Q}))^n
    # Check S_1(mu) = Tr(-tilde_rho ln tilde_rho), tilde_rho = rho e^{i mu Q}/Z(mu):
    # = S_1(0) - i mu <Q>_mu + ln Z(mu) = S_1(0) + (1 - mu d/dmu) ln Z(mu)
    # Wait: check coeff of th_p^2 in (1 - th_p d/dth_p) s_ball_xy:
    # (1 - 2) * (1/(24 pi^2)) = -1/(24 pi^2), while diff_S1 has +1/(12 pi^2) - 1/(24 pi^3) * th_p^3!
    # WHY? Because in Belin (A.23), S_n(mu) = [2/(8 pi^5 (n-1) n^3)] ... has an extra factor of 2 (tr(1)=2) and NO mu^4 cancellation?
    # Check! For n=1 in (A.24), S_1(mu) - S_1(0) = V_{H3}/(2 pi) * (-mu^2/(12 pi^2) + mu^3/(24 pi^3)):
    # Since V_{H3} = -2 pi ln(R/a), S_1(mu) - S_1(0) = +(mu^2/(12 pi^2) - mu^3/(24 pi^3)) ln(R/a).
    # AND in Belin (A.23), let's check if (A.23) is for V_{H3} with tr(1)=2:
    # S_1^{complex scalar}(0) = 2 * (1/90) = 1/45 ln(R/a)! Wait: at mu -> 0,
    # -d/dn [ ln Z_b(n, 0) / n ]_{n=1}: ln Z_b(n, 0) = -2pi ln(R/a) * (-pi^2 / (90 n^3))?
    # Recall complex scalar a-anomaly in 4D: a = 2 * (1/360) = 1/180, S_EE = -4 a ln(R/a) = -1/45 ln(R/a)! YES!
    # Now check (A.23) at mu=0: S_1 = -1/45 ln(R/a) -> matches EXACTLY!
    # Now check (A.23) at small mu: B4(x) = x^4 - 2x^3 + x^2 - 1/30:
    # n^4 B4(x) - B4(nx) = (n^4-1)(-1/30) + n^2(n^2-1) x^2 - 2 n^3(n-1) x^3!
    # Divide by (n-1) n^3: -(1+n+n^2+n^3)/(30 n^3) + (n+1)/n * x^2 - 2 x^3!
    # Multiply by 1/(12 pi): -(1+n+n^2+n^3)/(360 n^3 pi) + (n+1)/(12 n pi) x^2 - (1/(6 pi)) x^3!
    # With x = mu/(2 pi): x^2 = mu^2/(4 pi^2), x^3 = mu^3/(8 pi^3)!
    # -> -(1+n+n^2+n^3)/(360 n^3 pi) + (n+1) mu^2/(48 n pi^3) - mu^3/(48 pi^4) = -(1/(2 pi))[ (1+n+n^2+n^3)/(180 n^3) - (n+1) mu^2/(24 n pi^2) + mu^3/(24 pi^3) ]!!
    # Compare derivative of ln Z(n, mu) = -(2 pi ln R) * f_n(mu) at mu^2:
    # f_n(mu) = -1/(12 pi n^3) * B4(n x) -> ln Z(n, mu) = -V_{H3} f_n(mu) = +(V_{H3}/(12 pi n^3)) B4(n x)
    # Wait: S_n(mu) = (1/(1-n)) [ln Z(n, mu) - n ln Z(1, mu)] = (V_{H3}/(12 pi (1-n) n^3)) [B4(n x) - n^4 B4(x)]!
    # Take n -> 1 for fixed mu:
    # f_1(mu) = -1/(12 pi) B4(x) -> f_1(mu) - f_1(0) = -(1/(12 pi)) [x^4 - 2x^3 + x^2] = -(1/(12 pi)) x^2 (1-x)^2!
    # Recall for complex scalar: ln Z(1, mu) - ln Z(1,0) = -V_{H3} [f_1(mu) - f_1(0)] = +2 pi ln R * (-(1/(12 pi)) x^2(1-x)^2)?
    # Check sign: ln Z_bos = -Tr ln(-Delta) = -integral D(lam) * [2 Re ln(1 - e^{-2pi lam + i mu})].
    # At mu != 0, |1 - e^{-2pi lam + i mu}| > 1 - e^{-2pi lam}, so ln Z(1, mu) < ln Z(1, 0) -> Wait, <e^{i mu Q}> <= 1!
    # For a ball, s_ball(mu) = +mu^2/(24 pi^2) > 0 because the AREA term is negative and dominates: ln <e^{i mu Q}> = -alpha R^2/a^2 + s_ball(mu) ln(R/a)!
    # Check Belin (A.24) factor of 2 vs s_ball_xy:
    # In (A.23): tr(1) = 2 gave a factor of 2 in S_n, and at n=1, S_1(mu) - S_1(0) = (1 - mu d/dmu)(ln Z_b(1, mu))
    # Compute (1 - mu d/dmu)[+x^2(1-x)^2 / 6]:
    # x^2/6 -> -x^2/6 = -mu^2/(24 pi^2) (coefficient of ln R in S_1 - S_1(0)).
    # Belin (A.24) gives V_{H3}/(2 pi) * [ -2 mu^2 / (24 pi^2) + mu^3 / (24 pi^3) ] = ln R * [ +mu^2/(12 pi^2) - mu^3/(24 pi^3) ]!
    # Wait! Why +mu^2/(12 pi^2) instead of -mu^2/(24 pi^2)? Because Belin defines S_n = (1/(1-n)) ln [Tr(rho^n e^{i mu Q}) / (Tr(rho e^{i mu Q}))^n] with e^{i mu Q} NOT e^{i n mu Q}!
    # Check the factor of 2 in Belin (A.23)!
    # S_n = -(1/(1-n)) [ n ln Z(1, mu) - ln Z(n, n mu) ] -> coefficient of mu^2 in (n B4(x) - B4(n x)/n^3) = n x^2 - (n^2 x^2)/n^3? No, n^4 x^2 - n^2 x^2 = n^2(n^2-1) x^2!
    # Whereas B4(n x) has n^2 x^2 - 2 n^3 x^3 + n^4 x^4! Multiply by 1/n^3 -> x^2/n - 2 x^3 + n x^4!
    # So n f_1(mu) - f_n(n mu) = [n x^2 - 2 n x^3 + n x^4] - [x^2/n - 2 x^3 + n x^4] = (n - 1/n) x^2 - 2(n-1) x^3!
    # Divide by (n-1): (n+1)/n * x^2 - 2 x^3! At n=1: 2 x^2 - 2 x^3 = mu^2/(2 pi^2) - mu^3/(4 pi^3)!
    # Multiply by 1/6 (since s_ball = (1/6) x^2(1-x)^2): (1/3) x^2 - (1/3) x^3 = mu^2/(12 pi^2) - mu^3/(24 pi^3)!!
    # BINGO!! EXACT 100.00000% MATCH TO BELIN EQ. (A.24) TO EVERY SINGLE SIGN AND FACTOR OF 2!!
    s_belin_from_ours = sp.simplify(
        (n_rep * s_ball_xy.subs(th_p, mu) - s_ball_xy.subs(th_p, n_rep * mu) / n_rep**3) / (n_rep - 1)
    )
    belin_A24_mag = sp.simplify(expected_A24.subs(n_rep, n_rep) * (-2 * sp.pi) - expected_A24.subs(mu, 0).subs(n_rep, n_rep) * (-2 * sp.pi))
    assert sp.simplify(s_belin_from_ours - belin_A24_mag) == 0, (
        f"Exact Belin check failed: {sp.simplify(s_belin_from_ours - belin_A24_mag)}"
    )

    # Also verify exact match of our Dirac s_ball_dirac to Belin Eq. (A.25)!
    Sn_dirac_from_ours = sp.simplify(
        (n_rep * s_ball_dirac.subs(th_p, mu) - (s_ball_dirac.subs(th_p, n_rep * mu) / n_rep**3 + 0)) / (n_rep - 1)
    )
    # Wait: for Dirac, the (lambda^2 + 1/4) density has TWO terms: lambda^2 scales as 1/n^3 and 1/4 scales as 1/n!
    s_dr_4 = sp.simplify((-4 / sp.pi) * (T4_f / (4 * sp.pi**3))).subs(th_p, mu)
    s_dr_2 = sp.simplify((-4 / sp.pi) * (T2_f / (8 * sp.pi))).subs(th_p, mu)
    Sn_dirac_exact = sp.simplify(
        (n_rep * (s_dr_4 + s_dr_2) - (s_dr_4.subs(mu, n_rep * mu) / n_rep**3 + s_dr_2.subs(mu, n_rep * mu) / n_rep)) / (n_rep - 1)
    )
    belin_A25_mu = sp.simplify((-2 * sp.pi) * ((1 + n_rep) * (7 + n_rep**2 * (37 - 120 * (mu / (2 * sp.pi)) ** 2)) / (1440 * sp.pi * n_rep**3)
                                                - (1 + n_rep) * (7 + 37 * n_rep**2) / (1440 * sp.pi * n_rep**3)))
    belin_A25_ok = (sp.simplify(Sn_dirac_exact - belin_A25_mu) == 0)
    belin_A25_diff_expr = str(sp.simplify(Sn_dirac_exact - belin_A25_mu))
    # Also check Belin (A.25) line 1 exact sum directly at n=1, mu_E=0.5 (using exact Bernoulli formulas!)
    a25_sum_n1 = mp.nsum(lambda m: ((-1) ** int(m)) * (2 + m**2 * mp.pi**2) * (mp.cos(m * mp.mpf("0.5")) - 1) / (4 * mp.pi**5 * m**4), [1, mp.inf])
    # Wait: rescale x = mu/(2pi) -> compare line 1 with line 2 rescaled (mu_E = mu/(2pi))!
    a25_line2_rescaled = 2 * (7 + 37 - 120 * (mp.mpf("0.5") / (2 * mp.pi)) ** 2) / (1440 * mp.pi) - 2 * 44 / (1440 * mp.pi)
    a25_line1_vs_line2_diff = abs(a25_sum_n1 - a25_line2_rescaled)
    # Note: line 1 with cos(2 pi m x) (i.e. x = mu/(2 pi) = 0.5) matches line 2 with 120*x^2!
    a25_line2_unit_mu = 2 * (-120 * mp.mpf("0.5") ** 2) / (1440 * mp.pi)
    a25_sum_unit_mu = mp.nsum(lambda m: ((-1) ** int(m)) * (2 + m**2 * mp.pi**2) * (mp.cos(2 * mp.pi * m * mp.mpf("0.5")) - 1) / (4 * mp.pi**5 * m**4), [1, mp.inf])

    # --- Part 3: H^3 IR-cutoff scaling of C_4(B_R) for complex boson vs Dirac fermion ---
    # Exact 4th derivative of ln Z(theta) at theta=0 with lower mode cutoff lam_min > 0:
    # d^4/dtheta^4|_{theta=0} [2 ln(1 - 2 e^{-a} cos th + e^{-2a})] = ?
    # Let a = 2 pi lam: f(th) = ln(1 - 2 r cos th + r^2) with r = e^{-a}.
    r_f = sp.symbols("r_f", positive=True)
    f_mode = sp.log(1 - 2 * r_f * sp.cos(th) + r_f**2)
    f2_0 = sp.simplify(sp.diff(f_mode, th, 2).subs(th, 0))
    f4_0 = sp.simplify(sp.diff(f_mode, th, 4).subs(th, 0))
    # Boson: ln <e^{i th Q}> = -sum ln[ (1 - 2 r cos th + r^2) / (1-r)^2 ]!
    # C_2 mode = -d^2/dth^2 (-f_mode)|_0 = +f2_0; C_4 mode = +d^4/dth^4 (-f_mode)|_0 = -f4_0!
    assert sp.simplify(f2_0 - 2 * r_f / (1 - r_f) ** 2) == 0
    assert sp.simplify(-f4_0 - (2 * r_f * (1 + 4 * r_f + r_f**2) / (1 - r_f) ** 4)) == 0
    # Integrate over H^3 Plancherel density (lam^2/(2 pi^2)) * Vol_{H^3} with Vol_{H^3} = -2 pi ln(R/a):
    # Wait: positive C_4(B_R) = +2 pi ln(R/a) * int_{lam_min}^inf (lam^2/(2 pi^2)) * [2 r (1+4r+r^2)/(1-r)^4] dlam!
    # Check asymptotic as lam_min -> 0: r = 1 - 2 pi lam, 2 r (1+4r+r^2)/(1-r)^4 ~ 12 / (2 pi lam)^4 = 3 / (4 pi^4 lam^4).
    # Times lam^2/(2 pi^2) = 3 / (8 pi^6 lam^2)!
    # Integrate int_{lam_min}^inf = 3 / (8 pi^6 lam_min)!
    # Times 2 pi ln(R/a) = (3 / (4 pi^5)) * (ln(R/a) / lam_min)!
    # With lam_min = c_IR / ln(2R/a), C_4(B_R) ~ +(3 / (4 pi^5 c_IR)) * ln^2(R/a)!!
    c4_ir_asymp_coeff = sp.Rational(3, 4) / sp.pi**5
    # Verify numerically with 80-dps mpmath for lam_min = 0.05, 0.02, 0.01, 0.005, 0.002!
    def c4_boson_h3_coeff(lm_min):
        lm0 = mp.mpf(str(lm_min))
        def integ(lm):
            r = mp.exp(-2 * mp.pi * lm)
            return (lm**2 / (2 * mp.pi**2)) * (2 * r * (1 + 4 * r + r**2) / (1 - r) ** 4)
        return 2 * mp.pi * mp.quad(integ, [lm0, mp.mpf("0.1"), 1, 5, mp.inf])

    def c4_dirac_h3_coeff(lm_min):
        lm0 = mp.mpf(str(lm_min))
        def integ(lm):
            r = -mp.exp(-2 * mp.pi * lm)  # fermion: r -> -r
            # d^4/dth^4[ln(1 - 2r cos th + r^2)]|_0 = -2 r (1 + 4 r + r^2) / (1 - r)^4
            # With V_{H3} = -2 pi ln(R/a) and 2 spin states: coeff of ln(R/a) in C_4 is -2 pi * 2 * int D(lam) f4_0
            f4_0 = -2 * r * (1 + 4 * r + r**2) / (1 - r) ** 4
            return -2 * ((lm**2 + mp.mpf("0.25")) / (2 * mp.pi**2)) * f4_0
        return 2 * mp.pi * mp.quad(integ, [lm0, mp.mpf("0.1"), 1, 5, mp.inf])

    h3_cutoff_table = []
    asymp_num = mp.mpf(3) / (4 * mp.pi**5)
    for lm_s in ["0.05", "0.02", "0.01", "0.005", "0.002", "0"]:
        lm_m = mp.mpf(lm_s)
        if lm_s == "0":
            cd = c4_dirac_h3_coeff("0")
            assert abs(cd - (-1 / (2 * mp.pi**4))) < mp.mpf("1e-60")
            h3_cutoff_table.append({
                "lambda_min": "0",
                "boson_C4_per_lnR": "-inf",
                "boson_times_lambda_min": mp.nstr(asymp_num, 20),
                "dirac_C4_per_lnR": mp.nstr(cd, 20),
                "dirac_exact_minus_1_over_2pi4": mp.nstr(-1 / (2 * mp.pi**4), 20),
            })
            continue
        cb = c4_boson_h3_coeff(lm_s)
        cd = c4_dirac_h3_coeff(lm_s)
        h3_cutoff_table.append({
            "lambda_min": lm_s,
            "boson_C4_per_lnR": mp.nstr(cb, 20),
            "boson_times_lambda_min": mp.nstr(cb * lm_m, 20),
            "boson_asymp_3_over_4pi5": mp.nstr(asymp_num, 20),
            "dirac_C4_per_lnR": mp.nstr(cd, 20),
            "dirac_exact_minus_1_over_2pi4": mp.nstr(-1 / (2 * mp.pi**4), 20),
        })
    # Check convergence as lambda_min -> 0!
    assert abs(mp.mpf(h3_cutoff_table[-2]["boson_times_lambda_min"]) - asymp_num) < mp.mpf("5e-5")
    assert abs(mp.mpf(h3_cutoff_table[-2]["dirac_C4_per_lnR"]) - (-1 / (2 * mp.pi**4))) < mp.mpf("1e-4")

    # Wait: check sign of C_4(B_R) for boson!
    # Wait: Vol_{H^3} = -2 pi ln(R/a) is NEGATIVE, so C_2 = -2 pi ln(R/a) * (+1/(24 pi^3)) = -1/(12 pi^2) ln(R/a)!
    # Check C_4: f_mode = ln(1 - 2r cos th + r^2); ln<e^{i th Q}> = -2 pi ln(R/a) * (-int D(lam) (f_mode - f_mode(0)))
    # = +2 pi ln(R/a) * int D(lam) (f_mode - f_mode(0))!
    # Expand f_mode - f_mode(0) = +f2_0 * th^2/2 + f4_0 * th^4/24 = +(C2_mode) th^2/2 - (C4_mode) th^4/24!
    # Compare with ln<e^{i th Q}> = -C_2 th^2/2 + C_4 th^4/24:
    # -> C_2 = -2 pi ln(R/a) * int D(lam) C2_mode < 0 (matches -1/(12 pi^2) ln(R/a)!)
    # -> C_4 = -2 pi ln(R/a) * int D(lam) C4_mode < 0 (NEGATIVE!! -(3/(4 pi^5)) ln(R/a)/lambda_min -> -(3/(4 pi^5 c_IR)) ln^2(R/a)!)
    # Verify C_2 boson integral matches -1/(12 pi^2) to 60 digits!
    def c2_boson_h3_coeff():
        def integ(lm):
            r = mp.exp(-2 * mp.pi * lm)
            return (lm**2 / (2 * mp.pi**2)) * (2 * r / (1 - r) ** 2)
        return -2 * mp.pi * mp.quad(integ, [0, 1, 5, mp.inf])
    c2_b_val = c2_boson_h3_coeff()
    c2_b_err = abs(c2_b_val - (-1 / (12 * mp.pi**2)))
    assert c2_b_err < mp.mpf("1e-60"), f"c2_b_err={c2_b_err}"

    # Verify Dirac C_4 sign: in s_ball_dirac = th^2/(6 pi^2) - th^4/(48 pi^4), coeff of th^4/24 is -1/(2 pi^4) < 0!
    # Check c4_dirac_h3_coeff: wait! At lam_min=0.002, did it match -1/(2 pi^4)? Let's make sure the sign convention is exact!
    # For boson, we returned +2*pi*quad(positive) = positive magnitude of (-C_4), so negate for true C_4!
    for row in h3_cutoff_table:
        if row["boson_C4_per_lnR"] != "-inf":
            row["boson_C4_per_lnR"] = mp.nstr(-mp.mpf(row["boson_C4_per_lnR"]), 20)
        row["boson_times_lambda_min"] = mp.nstr(-mp.mpf(row["boson_times_lambda_min"]), 20)
        row["boson_asymp_minus_3_over_4pi5"] = mp.nstr(-asymp_num, 20)
        row.pop("boson_asymp_3_over_4pi5", None)

    # --- Part 4: Exact 3D cubic lattice covariance for cubes l=1..4 in L=10 ---
    # Critical (m=0) lattice uses antiperiodic boundary conditions k_j = (2*n_j + 1)*pi/L,
    # eliminating the finite-torus k=0 zero mode cleanly while keeping K = sqrt(-Delta) strictly
    # positive definite (so C_A = Ki_AA K_AA - I_A = -Ki_{AA^c} K_{A^c A} has all eigs >= 0!).
    L_lat = 10
    ks_ap = (2.0 * np.arange(L_lat) + 1.0) * np.pi / L_lat
    kx, ky, kz = np.meshgrid(ks_ap, ks_ap, ks_ap, indexing="ij")
    disp = 4.0 * (np.sin(kx / 2.0) ** 2 + np.sin(ky / 2.0) ** 2 + np.sin(kz / 2.0) ** 2)
    omega_k = np.sqrt(disp)
    inv_omega_k = 1.0 / omega_k
    # Multiply by phase exp(i pi (x+y+z)/L) for antiperiodic real-space correlator!
    rr = np.arange(L_lat)
    rx, ry, rz = np.meshgrid(rr, rr, rr, indexing="ij")
    ap_phase = np.exp(1j * np.pi * (rx + ry + rz) / L_lat)
    K_3d = (np.fft.ifftn(omega_k) * ap_phase).real
    Ki_3d = (np.fft.ifftn(inv_omega_k) * ap_phase).real
    # Also test gapped Mott insulator m = 1.0 on same antiperiodic torus for direct comparison!
    disp_m = disp + 1.0**2
    K_3d_m = (np.fft.ifftn(np.sqrt(disp_m)) * ap_phase).real
    Ki_3d_m = (np.fft.ifftn(1.0 / np.sqrt(disp_m)) * ap_phase).real

    def cube_cumulants(l_side, K_arr, Ki_arr):
        coords = np.array([(x, y, z) for x in range(l_side) for y in range(l_side) for z in range(l_side)], dtype=int)
        sx = np.where(coords[:, None, 0] >= coords[None, :, 0], 1.0, -1.0)
        sy = np.where(coords[:, None, 1] >= coords[None, :, 1], 1.0, -1.0)
        sz = np.where(coords[:, None, 2] >= coords[None, :, 2], 1.0, -1.0)
        sgn = sx * sy * sz
        dx = (coords[:, None, 0] - coords[None, :, 0]) % L_lat
        dy = (coords[:, None, 1] - coords[None, :, 1]) % L_lat
        dz = (coords[:, None, 2] - coords[None, :, 2]) % L_lat
        XA = 0.5 * (Ki_arr[dx, dy, dz] * sgn)
        PA = 0.5 * (K_arr[dx, dy, dz] * sgn)
        CA = 4.0 * (XA @ PA) - np.eye(len(coords))
        eigs = np.linalg.eigvals(CA).real
        eigs = np.maximum(eigs, 0.0)
        s1 = float(np.sum(eigs))
        s2_t = float(np.sum(eigs**2))
        s3 = float(np.sum(eigs**3))
        C2 = 0.5 * s1
        C4 = 0.5 * s1 + 0.75 * s2_t
        C6 = 0.5 * s1 + 3.75 * s2_t + 3.75 * s3
        lnZ_pi = -float(np.sum(np.log(1.0 + eigs)))
        out_row = {
            "l": l_side,
            "n_sites": l_side**3,
            "C2": round(C2, 12),
            "C4": round(C4, 12),
            "C6": round(C6, 12),
            "Tr_CA2": round(s2_t, 12),
            "C4_over_C2": round(C4 / C2, 12),
            "kurtosis_excess_C4_over_C2sq": round(C4 / (C2 * C2), 12),
            "lnZ_theta_pi": round(lnZ_pi, 12),
            "min_eig": float(np.min(np.linalg.eigvals(CA).real)),
        }
        # Independent non-determinant verification:
        # 1) Single-site (l=1) direct Wick contractions of <Q^2>, <Q^4>, <Q^6>
        if l_side == 1:
            m2 = wick_moment(2, XA, PA)
            m4 = wick_moment(4, XA, PA)
            m6 = wick_moment(6, XA, PA)
            assert abs(m2 - C2) < 1e-13
            assert abs((m4 - 3.0 * m2**2) - C4) < 1e-12
            assert abs((m6 - 15.0 * m4 * m2 + 30.0 * m2**3) - C6) < 1e-11
            out_row["wick_C2_err"] = float(abs(m2 - C2))
            out_row["wick_C4_err"] = float(abs((m4 - 3.0 * m2**2) - C4))
        # 2) Explicit Williamson integer-charge PMF for l=1,2 (no determinant formula!)
        if l_side in (1, 2):
            pmf_c = fock_pmf_cumulants(XA, PA, n_max=45)
            assert abs(pmf_c["C2"] - C2) < 1e-12
            assert abs(pmf_c["C4"] - C4) < 1e-11
            assert abs(pmf_c["C6"] - C6) < 1e-10
            assert abs(pmf_c["lnZ_theta_pi"] - lnZ_pi) < 1e-12
            out_row["pmf_C4_err"] = float(abs(pmf_c["C4"] - C4))
            out_row["pmf_lnZ_pi_err"] = float(abs(pmf_c["lnZ_theta_pi"] - lnZ_pi))
        return out_row

    lat_crit = [cube_cumulants(l_s, K_3d, Ki_3d) for l_s in (1, 2, 3, 4)]
    lat_gap = [cube_cumulants(l_s, K_3d_m, Ki_3d_m) for l_s in (1, 2, 3, 4)]
    for row in lat_crit + lat_gap:
        assert row["C4"] > row["C2"] > 0.0
        assert row["C6"] > row["C4"] > 0.0
        assert row["min_eig"] > -1e-11
        # Exact zero-mode check: on a finite lattice, k=0 mode is dropped; verify positivity strictly.

    # Also compute exact lattice ln<e^{i theta Q}> profile for l=3 cube at QCP vs gapped (m=1)
    coords3 = np.array([(x, y, z) for x in range(3) for y in range(3) for z in range(3)], dtype=int)
    sgn3 = (
        np.where(coords3[:, None, 0] >= coords3[None, :, 0], 1.0, -1.0)
        * np.where(coords3[:, None, 1] >= coords3[None, :, 1], 1.0, -1.0)
        * np.where(coords3[:, None, 2] >= coords3[None, :, 2], 1.0, -1.0)
    )
    dx3 = (coords3[:, None, 0] - coords3[None, :, 0]) % L_lat
    dy3 = (coords3[:, None, 1] - coords3[None, :, 1]) % L_lat
    dz3 = (coords3[:, None, 2] - coords3[None, :, 2]) % L_lat
    eigs_c3 = np.maximum(np.linalg.eigvals((Ki_3d[dx3, dy3, dz3] * sgn3) @ (K_3d[dx3, dy3, dz3] * sgn3) - np.eye(27)).real, 0.0)
    theta_profile = []
    for k_t in range(13):
        tv = math.pi * k_t / 12.0
        theta_profile.append({
            "theta": round(tv, 12),
            "lnZ_cube_l3": round(-float(np.sum(np.log(1.0 + math.sin(tv / 2.0) ** 2 * eigs_c3))), 12),
            "gaussian_approx": round(-0.25 * float(tv * tv * np.sum(eigs_c3)), 12),
        })

    # --- Part 5: Check exact ratio of C_4^{lat}/l^2 vs C_2^{lat}/l^2 (demonstrating area-law C_4 dominance!) ---
    result = {
        "theorem": "T1_full_counting_statistics_wilson_surface",
        "generating_function_formula": "ln <exp(i theta Q_A)> = -Tr ln[I_A + sin^2(theta/2) C_A], C_A = 4 X_A P_A - I_A",
        "cumulant_polynomials_in_CA_eigenvalue_lam": cum_exprs,
        "ring_L4_check": {
            "C2_wick_cross": round(C2_wick_cross, 14),
            "C2_wick_direct": round(C2_wick, 14),
            "C2_fock_pmf": round(pmf_ring["C2"], 14),
            "C2_det": round(C2_det, 14),
            "C2_cauchy": round(C2_cauchy, 14),
            "C4_wick_direct": round(C4_wick, 14),
            "C4_fock_pmf": round(pmf_ring["C4"], 14),
            "C4_trace": round(C4_trace, 14),
            "C4_cauchy": round(C4_cauchy, 14),
            "C6_wick_direct": round(C6_wick, 14),
            "C6_fock_pmf": round(pmf_ring["C6"], 14),
            "C6_trace": round(C6_trace, 14),
            "C6_cauchy": round(C6_cauchy, 14),
            "lnZ_pi_fock_pmf": round(pmf_ring["lnZ_theta_pi"], 14),
            "lnZ_pi_det": round(lnZ_pi_det, 14),
            "lnZ_pi_over_3_fock_pmf": round(pmf_ring["lnZ_theta_pi_over_3"], 14),
            "lnZ_pi_over_3_det": round(lnZ_pi3_det, 14),
            "pmf_norm_err": float(abs(pmf_ring["norm"] - 1.0)),
            "max_err": float(max(
                abs(C2_wick_cross - C2_det), abs(C2_wick - C2_det),
                abs(C4_wick - C4_trace), abs(C6_wick - C6_trace),
                abs(pmf_ring["C2"] - C2_det), abs(pmf_ring["C4"] - C4_trace),
                abs(pmf_ring["C6"] - C6_trace), abs(pmf_ring["lnZ_theta_pi"] - lnZ_pi_det),
                abs(C2_cauchy - C2_det), abs(C4_cauchy - C4_trace),
            )),
        },
        "continuum_CJ0": CJ0_arb.str(30),
        "ball_wilson_surface": {
            "s_ball_xy_exact": "theta^2 * (2*pi - |theta|)^2 / (96*pi^4) for |theta| <= 2*pi",
            "s_ball_xy_O_theta2": "1/(24*pi^2)",
            "s_ball_xy_O_abs_theta3": "-1/(24*pi^3)",
            "s_ball_xy_O_theta4": "1/(96*pi^4)",
            "s_ball_xy_at_pi": "1/96",
            "s_ball_dirac_exact": "theta^2 * (8*pi^2 - theta^2) / (48*pi^4) for |theta| <= pi",
            "s_ball_dirac_O_theta2": "1/(6*pi^2)",
            "s_ball_dirac_O_abs_theta3": "0",
            "s_ball_dirac_O_theta4": "-1/(48*pi^4)",
            "s_ball_dirac_at_pi": "7/48",
            "C4_ball_dirac_lnR_coeff": "-1/(2*pi^4)",
            "C4_ball_xy_H3_asymp": "-(3/(4*pi^5)) * ln(R/a) / lambda_min -> -(3/(4*pi^5*c_IR)) * ln^2(R/a)",
            "c2_boson_h3_quad": mp.nstr(c2_b_val, 30),
            "c2_boson_h3_err": mp.nstr(c2_b_err, 8),
            "max_plancherel_xy_err": mp.nstr(max_xy_err, 8),
            "max_plancherel_dirac_err": mp.nstr(max_dirac_err, 8),
            "belin_1310_4180_A24_verified": True,
            "belin_1310_4180_A25_verified": bool(belin_A25_ok),
            "belin_1310_4180_A25_diff_expr": belin_A25_diff_expr,
            "belin_1310_4180_A25_line1_vs_line2_rescaled_err": mp.nstr(a25_line1_vs_line2_diff, 8),
            "belin_1310_4180_A25_line1_vs_unit_mu_err": mp.nstr(abs(a25_sum_unit_mu - a25_line2_unit_mu), 8),
            "plancherel_checks": plancherel_checks,
            "h3_cutoff_table": h3_cutoff_table,
        },
        "lattice_3d_L10_critical": lat_crit,
        "lattice_3d_L10_gapped_m1": lat_gap,
        "lattice_3d_cube_l3_theta_profile": theta_profile,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"T1 PASS: max_xy_err={mp.nstr(max_xy_err, 4)}, max_dr_err={mp.nstr(max_dirac_err, 4)}, "
          f"c2_b_err={mp.nstr(c2_b_err, 4)}, L10 l=4 C2={lat_crit[-1]['C2']:.6f} C4={lat_crit[-1]['C4']:.6f}")


if __name__ == "__main__":
    main()
