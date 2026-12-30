# PC-1712: Non-Gaussian Wilson-Surface Fluctuations, Marginal Screening, General Polyhedral Vertices, and Literature Audit at the 3D Spinon–Rotor Mott Point

Partial result extending [OpenRSI Physics Commons `PC-1712` (`PC-001712`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1712) beyond accepted submission [`#9781`](https://github.com/OpenRSI-Foundation/physics-commons/issues/9781) (Qingyun Qian, 27 Dec 2026) and prior work by Wu (2025), Wu et al. (2026), Liang et al. (2026), Herviou–Le Hur–Mora (2019), Estienne–Stéphan–Witczak-Krempa (2022), Belin et al. (2013), and Podolsky et al. (2009).

## Contents

- `proof.md` — Complete mathematical proofs, exact closed forms, prior-art attribution, and literature reconciliation.
- `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json` — Exact Gaussian Wilson-surface determinant, $C_2, C_4, C_6, C_8$, $S^1_{2\pi}\times H^3$ XY boson $|\theta|^3$ cusp vs. smooth Dirac fermion, IR-enhanced $C_4(B_R)$, and 3D antiperiodic cubic lattice covariance.
- `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json` — Upper-critical-dimension ($d+z=4$) 2-loop/3-loop $O(N)$ RG, universal $+\frac{3}{100}\ln\ell$ cone term, exact 3D Lindhard bubble $I_{\mathrm{bub}}(\eta) = \eta/(1+\eta)$, and $z=3$ Landau-damped gauge bound.
- `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json` — Unscreened 3D Coulomb RG: instantaneous Coulomb ($v < c_{\mathrm{light}}$: velocity+screening flow $\frac{d\alpha}{d\ln(1/Q)} = -\frac{5}{6\pi}\alpha^2$, $S_e^{\mathrm{inst}} \sim -|q|^3/[1+\Gamma\ln]^{2/5}$, vertex $\ell^{3/5}$ divergence, cone $\ell^{8/5}$) vs. Lorentz-invariant scalar QED ($v = c_{\mathrm{light}}$ only: $[1+\gamma\ln]^{-2}$, weak-coupling saturation with cutoff shift $c_0=\gamma\ln s$, cutoff-independent cone $\ln\ln$), Mott/FL crossovers, and finite-$T$ $\Phi_T(x) = x^4\cosh^2 x/\sinh^4 x$.
- `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json` — General $k$-valent convex vertex offset-polygon formula, exact right-angled simplex $D_3 = \frac{1}{2} + \frac{\sqrt{3}\pi}{6} + \frac{13\pi}{16}$, all five Platonic solids (3-valent positive vs. 4,5-valent negative sign flip), $n$-gonal pyramid $\to$ circular cone crossover, $C_3$ flat-limit audit of `2510.25840v2` SM Eq. (C13), elliptical cone, and rounding formulas.
- `scripts/prove_theorem_5.py` $\to$ `data/results_t5.json` — Exact reconciliation of Herviou et al. (`1809.08252`) Eqs. (77)–(81), Estienne et al. (`2102.06223`), Wu et al. (`2605.13971`) Eq. (E13), and Liang et al. (`2510.25840v2`) SM Eqs. (A11), (A13), (A17).
- `scripts/audit_literature.py` $\to$ `data/audit_report.json` — Dynamic primary-source printed-PDF audit (zero hardcoded booleans).
- `cpp/crosscheck.cpp` — Zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check.
- `scripts/make_figures.py` $\to$ `figures/` — Three reproducible PNG figures generated directly from `data/*.json`.
- `scripts/tamper_tests.py` — 40 adversarial math/code/audit/manifest tamper tests (including literal `exit 2` refusal of `python3 -O` and `PYTHONOPTIMIZE=1`).
- `scripts/build_manifest.py`, `manifest.json` — SHA-256 integrity manifest.
- `scripts/check_md_math.py` — Markdown math delimiter, heading hygiene, and leak scanner.
- `verify.sh` — Single-command end-to-end verification pipeline.
- `log.md`, `trace/events.jsonl` — Chronological development notes and redacted `pc-trace/1` provenance log.

## Reproducing verification

```bash
./verify.sh
```

Dependencies: Python 3.13 (or 3.11+) with `sympy`, `python-flint`, `mpmath`, `numpy`, `scipy`, `matplotlib`, and a C++17 compiler (`g++`).

## Licensing

Text, proofs, and derived data are licensed under CC BY 4.0; code is licensed under Apache-2.0. No third-party PDFs or `.tex` sources are redistributed.

## Contributor

Xiao Huang | Duke University | https://orcid.org/0000-0002-8680-7029 | xiaohuang-6 | solver
