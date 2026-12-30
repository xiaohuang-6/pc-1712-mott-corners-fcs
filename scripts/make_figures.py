#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate publication-quality PNG figures for PC-1712 directly from certified JSON data."""
import json
import math
import os
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python execution (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main():
    t1 = json.loads((DATA / "results_t1.json").read_text())
    t2 = json.loads((DATA / "results_t2.json").read_text())
    t3 = json.loads((DATA / "results_t3.json").read_text())
    t4 = json.loads((DATA / "results_t4.json").read_text())

    # Figure 1: Platonic solids sign flip + n-gonal pyramid -> circular cone crossover
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    solids = t4["platonic_solids_and_sphere"]
    labels = ["Tetra\n(k=3)*", "Cube\n(k=3)*", "Octa\n(k=4)", "Dodeca\n(k=3)", "Icosa\n(k=5)", "Sphere\n(smooth)*"]
    vals = [s["D3_order384"] for s in solids]
    colors = ["#2b6cb0" if v >= 0 else "#c53030" for v in vals]
    bars = ax1.bar(labels, vals, color=colors, edgecolor="#1a202c", linewidth=0.9)
    ax1.axhline(0.0, color="#1a202c", linewidth=1.0)
    ax1.set_ylabel(r"Geometric coefficient $D_3$ (multiplying $C_{J,0}\ln(L/a)$)")
    ax1.set_title("(a) Platonic Solids vs. Smooth Sphere\n(*prior art: #9781, Wu et al., Herviou et al.)")
    for bar, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        dy = 0.08 if v >= 0 else -0.08
        ax1.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.3f}",
                 ha="center", va=va, fontsize=8.5, fontweight="bold")
    ax1.set_ylim(-4.0, 3.45)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    for grp, col, mk in zip(t4["ngonal_pyramid_to_cone_crossover"],
                            ["#c53030", "#2b6cb0", "#2f855a"], ["o", "s", "^"]):
        ns = [r["ln_n"] for r in grp["rows"]]
        ds = [r["D3_apex"] for r in grp["rows"]]
        slope = grp["exact_cone_slope"]
        c0 = grp["c0_est_at_n32"]
        ax2.plot(ns, ds, marker=mk, color=col, linewidth=1.6, markersize=5,
                 label=rf"$\alpha={grp['alpha']}$ (slope {slope:.3f})")
        xline = np.linspace(ns[2], ns[-1], 50)
        ax2.plot(xline, slope * xline + c0, linestyle="--", color=col, alpha=0.6, linewidth=1.1)
    ax2.set_xlabel(r"$\ln n$ (regular $n$-gonal polyhedral cone)")
    ax2.set_ylabel(r"Apex coefficient $D_3^{\mathrm{apex}}(n,\alpha)$")
    ax2.set_title(r"(b) $n$-gonal Pyramid $\to$ Circular Cone Crossover")
    ax2.legend(fontsize=8.2, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_platonic_and_cone.png", dpi=160)
    plt.close(fig)

    # Figure 2: Ball Wilson-surface boson cusp vs Dirac smooth + Coulomb/RG screening
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    th = np.linspace(-np.pi, np.pi, 401)
    s_xy = th**2 * (2 * np.pi - np.abs(th)) ** 2 / (96 * np.pi**4)
    s_xy_quad = th**2 / (24 * np.pi**2)
    s_dr = th**2 * (8 * np.pi**2 - th**2) / (48 * np.pi**4)
    # Normalize by C_2 coefficient so both start with slope 1 in theta^2!
    ax1.plot(th / np.pi, s_xy / (1 / (24 * np.pi**2)), color="#c53030", linewidth=2.0,
             label=r"3D Mott XY boson: $(1-|\theta|/2\pi)^2$ (cusp $|\theta|^3$)")
    ax1.plot(th / np.pi, s_dr / (1 / (6 * np.pi**2)), color="#2b6cb0", linewidth=2.0, linestyle="-.",
             label=r"3D Dirac fermion: $1 - \theta^2/(8\pi^2)$ (smooth)")
    ax1.plot(th / np.pi, th**2, color="#718096", linewidth=1.1, linestyle=":",
             label=r"Pure Gaussian $\theta^2$")
    # Wait: divide by theta^2 to visualize cusp directly? Plot s_ball(theta) directly normalized by theta^2 at small theta!
    ax1.clear()
    th_p = np.linspace(0.0, np.pi, 301)
    ax1.plot(th_p / np.pi, (1.0 - th_p / (2 * np.pi)) ** 2, color="#c53030", linewidth=2.1,
             label=r"3D XY boson $s_{\mathrm{ball}}(\theta) / [s_2 \theta^2] = (1 - |\theta|/2\pi)^2$")
    ax1.plot(th_p / np.pi, 1.0 - th_p**2 / (8 * np.pi**2), color="#2b6cb0", linewidth=2.1, linestyle="--",
             label=r"4D Dirac fermion $s_{\mathrm{ball}}(\theta) / [s_2 \theta^2] = 1 - \theta^2/(8\pi^2)$")
    ax1.scatter([0.0, 1.0], [1.0, 0.25], color="#c53030", zorder=5)
    ax1.scatter([0.0, 1.0], [1.0, 0.875], color="#2b6cb0", zorder=5)
    ax1.set_xlabel(r"Twist angle $\theta / \pi$")
    ax1.set_ylabel(r"Normalized Wilson-surface coeff $s_{\mathrm{ball}}(\theta) / (s_2 \theta^2)$")
    ax1.set_title(r"(a) Ball $S^1_{2\pi}\times H^3$ Anomaly: Boson $|\theta|^3$ Cusp vs. Dirac")
    ax1.set_ylim(0.15, 1.08)
    ax1.legend(fontsize=8.2, frameon=True, loc="lower left")
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel (b): Marginal RG & Coulomb screening of circular cone (alpha = pi/4) vs ell = ln(L/a)
    ell = np.linspace(2.0, 40.0, 200)
    gam = 0.1
    Gam = 0.5  # 5 * gam for instantaneous Coulomb (v << c)
    t0 = 2.0
    c2 = 0.03
    f_free = 0.5 * ell**2
    f_rg = 0.5 * ell**2 - c2 * ell / t0 + c2 * np.log((ell + t0) / t0)
    f_inst = (25.0 / (24.0 * Gam * Gam)) * (1.0 + Gam * ell) ** 1.6 - (5.0 / (3.0 * Gam * Gam)) * (1.0 + Gam * ell) + 5.0 / (8.0 * Gam * Gam)
    f_coul = ell / gam - np.log(1.0 + gam * ell) / (gam * gam)
    ax2.plot(ell, f_free / (0.5 * ell**2), color="#718096", linestyle=":", linewidth=1.4, label="Gaussian XY (short-range)")
    ax2.plot(ell, f_rg / (0.5 * ell**2), color="#2f855a", linewidth=2.0, label=r"$O(2)$ 2-loop RG ($c_2=3/100$, $\ln\ell$ subleading)")
    ax2.plot(ell, f_inst / (0.5 * ell**2), color="#d69e2e", linewidth=2.0, linestyle="--", label=r"Inst. Coulomb ($v\ll c$, $\Gamma=0.5$: $\ell^2 \to \ell^{8/5}$)")
    ax2.plot(ell, f_coul / (0.5 * ell**2), color="#c53030", linewidth=2.0, label=r"Scalar QED ($v=c$, $\gamma=0.1$: $\ell^2 \to \ell$)")
    ax2.set_xlabel(r"$\ell = \ln(L/a)$")
    ax2.set_ylabel(r"Cone scaling ratio $I_{\mathrm{cone}}(\ell) / (\ell^2/2)$")
    ax2.set_title(r"(b) Marginal Screening: $O(2)$, Inst. Coulomb ($v\ll c$), QED ($v=c$)")
    ax2.legend(fontsize=7.6, frameon=True, loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_wilson_and_rg.png", dpi=160)
    plt.close(fig)

    # Figure 3: C_3-symmetric trihedral corner D_3(phi) sign crossing & SM Eq. (C13) audit
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    c3 = t4["c3_symmetric_trihedral_scan"]
    phis = [r["phi_deg"] for r in c3]
    d3s = [r["D3_vertex"] for r in c3]
    ax1.plot(phis, d3s, "o-", color="#2b6cb0", linewidth=1.8, markersize=5, label=r"Exact $D_3(\phi)$ (single vertex)")
    ax1.axhline(0.0, color="#1a202c", linewidth=1.0)
    ax1.axvline(120.0, color="#718096", linestyle="--", linewidth=1.0, label=r"Flat limit $\phi=120^\circ$")
    ax1.set_xlabel(r"Equal face angle $\phi$ (degrees)")
    ax1.set_ylabel(r"Single-vertex $D_3(\phi)$")
    ax1.set_title(r"(a) $C_3$-Symmetric Trihedral Vertex Sign Crossing")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.5)

    deltas = [r["delta_2pi3_minus_phi"] for r in c3 if r["phi_deg"] >= 100.0]
    ratios = [r["D3_over_delta"] for r in c3 if r["phi_deg"] >= 100.0]
    exact_lim = t4["audit_2510_25840_SM_C13"]["D3_over_delta_exact"]
    ax2.plot(deltas, ratios, "s-", color="#c53030", linewidth=1.8, markersize=5, label=r"Exact $D_3(\phi) / (2\pi/3 - \phi)$")
    ax2.axhline(exact_lim, color="#2f855a", linestyle="--", linewidth=1.6,
                label=rf"Exact flat-limit slope ({exact_lim:.4f})")
    ax2.axhline(0.0, color="#1a202c", linewidth=0.9)
    ax2.set_xlabel(r"Deficit angle $\delta = 2\pi/3 - \phi$ (rad)")
    ax2.set_ylabel(r"$D_3(\phi) / \delta$")
    ax2.set_title(r"(b) Flat Limit vs. SM Eq. (C13) (+2.214 if $C_D=\theta^2 C_J$)")
    ax2.legend(fontsize=8.2, frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_trihedral_flat_limit.png", dpi=160)
    plt.close(fig)

    print("FIGURES PASS: 3 PNG figures written to figures/")


if __name__ == "__main__":
    main()
