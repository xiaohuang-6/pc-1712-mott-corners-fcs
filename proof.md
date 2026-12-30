# Non-Gaussian Wilson-Surface Fluctuations, Marginal Screening, General Polyhedral Vertices, and Literature Audit at the 3D Spinon–Rotor Mott Point (`PC-1712`)

## Scope, honesty statement, and explicit prior-art credit

This work is a **partial result** advancing **PC-1712** (`PC-001712`, *Universal corner and cone contributions at a three-dimensional Mott transition*, posed in [Wu, *Phys. Rev. X* 15, 031035 (2025)](https://arxiv.org/abs/2404.04331), DOI `10.1103/dflw-rksw`, and restated in [Wu et al. (2026)](https://arxiv.org/abs/2605.13971)). It builds explicitly on—and claims **zero overlap** with—the following accepted and published results:

- **Accepted Physics Commons submission [`#9781`](https://github.com/OpenRSI-Foundation/physics-commons/issues/9781)** (Qingyun Qian, accepted 27 Dec 2026, commit `0e3d909231f66b4c6a628589145f154fa3081cf3`): established that under screened short-range physical interactions, the longitudinal internal gauge constraint preserves the Gaussian unit-charge complex rotor's equal-time $|k|^3$ coefficient $C_{J,0} = 1/(4\pi^4)$, derived the local trihedral (3-valent) face-offset formula (their Eq. (3)), evaluated the regular tetrahedron $D_3 = \frac{1}{2} + \frac{5\sqrt{3}\pi}{12}$ (ratio $\approx 2.76725$ to the cube), and derived the smooth conical-tip coefficient $-\frac{C\pi}{64}(\oint \kappa_g^2\,dt)\ell^2$.
- **Wu et al.** ([arXiv:2605.13971v1](https://arxiv.org/abs/2605.13971)): general $d$-dimensional parallelotope angle formula $f_d(\theta_{ij})$ with $C_J = 1/(4\pi^4)$ (Eqs. (9)–(12)), wedge quantum metric $\mathcal{W}_3$ (Eqs. (14)–(16)), and capped-wedge subleading logarithm (Eq. (E13)).
- **Liang et al.** ([arXiv:2510.25840v2](https://arxiv.org/abs/2510.25840)): cubic disorder operator at the (3+1)D $O(3)$ QCP, dual 2-form Wilson surface (SM Appendix A, Eqs. (A1)–(A17)), 2-loop $O(N)$ RG running of $C_J(x)$ (SM Appendix B, Eqs. (B1)–(B13)), and planar-limit displacement-operator expansion of a symmetric trihedral corner (SM Appendix C, Eqs. (C1)–(C13)).
- **Herviou, Le Hur, and Mora** ([arXiv:1809.08252](https://arxiv.org/abs/1809.08252)): sphere, cylinder, wedge, circular-cone, and parallelepiped coefficients for an isotropic 3D Weyl node (Eqs. (77)–(81), App. D3 Eq. (D18)).
- **Estienne, Stéphan, and Witczak-Krempa** ([arXiv:2102.06223](https://arxiv.org/abs/2102.06223)): universal 3D CFT circular-cone angle law $\cos^2(\theta/2)/\sin(\theta/2)\,(\ln|\partial A|)^2$.
- **Podolsky, Paramekanti, Kim, and Senthil** ([arXiv:0811.2218v2](https://arxiv.org/abs/0811.2218)): 3D slave-rotor Mott transition action (Eq. (1)), $z=1$ critical rotor, $z=3$ Landau-damped transverse gauge field, and $T^* \sim |U - U_c|^{1/2}$, $T^{**} \sim |U - U_c|^{3/2}$ crossovers.
- **Belin, Hung, Maloney, Matsuura, Myers, and Sierens** ([arXiv:1310.4180v2](https://arxiv.org/abs/1310.4180)): charged Rényi entropies on $S^1_{2\pi n}\times H^3$ (App. A.1.2, Eqs. (A.21)–(A.25)).
- **Throckmorton, Hofmann, Barnes, and Das Sarma** ([arXiv:1505.05154](https://arxiv.org/abs/1505.05154)): 3D Dirac semimetal Coulomb RG flow (Eqs. (4)–(5)), serving as the fermionic analogue of our boson velocity + screening flow in Theorem 3, Section 3.1.

We do **not** claim to prove that a specific microscopic Hamiltonian (such as a hyper-kagome Hubbard model) flows to this continuous fixed point, nor do we compute the non-Gaussian 4th cumulant for an interacting $O(2)$ theory beyond the Gaussian sector or for arbitrary sharp polyhedral cones in closed form.

Below, **five new theorems** (Theorems 1–5) plus a **dynamic primary-source printed-PDF audit** address the major open facets of `PC-1712` beyond `#9781`: full counting statistics / finite-twist Wilson surface $\ln\langle e^{i\theta Q_A}\rangle$ and $C_4$, upper-critical-dimension ($d+z=4$) marginal-interaction $\ln\ell$ cone term and 3D spinon-Lindhard analysis, unscreened 3D Coulomb marginal screening (weak-coupling 1-loop RPA saturation and cutoff-independent cone $\ln\ln$ term, plus Mott/FL and finite-$T$ crossovers), general $k$-valent convex polyhedral vertices (exact right simplex, all five Platonic solids, $n$-gonal pyramid $\to$ circular cone crossover, and exact $C_3$ flat-limit audit of `2510.25840v2` SM Eq. (C13)), and complete reconciliation of the Herviou et al. Eq. (79) wedge discrepancy flagged on the `PC-1712` problem card.

---

## Theorem 1 — Full-counting statistics (Wilson surface), exact cumulants $C_{2m}$, and the boson $|\theta|^3$ cusp vs. Dirac analyticity

Script: `scripts/prove_theorem_1.py` $\to$ `data/results_t1.json`. Independent cross-check: `cpp/crosscheck.cpp`.

### 1.1 Exact Gaussian bipartite generating function

For the free complex rotor $\phi = (\phi_1 + i\phi_2)/\sqrt{2}$ with canonical Hamiltonian kernel $K = \sqrt{-\nabla^2}$ ($c = 1$) and electric charge density $\rho = \phi_1\pi_2 - \phi_2\pi_1$ inside a spatial subregion $A$, the ground-state covariance blocks are $X_A = \frac{1}{2} K^{-1}|_A$ and $P_A = \frac{1}{2} K|_A$. Setting the positive-semidefinite boundary operator
$$C_A \equiv 4 X_A P_A - I_A = K^{-1}|_A K|_A - I_A = -(K^{-1})_{A A^c} K_{A^c A} \succeq 0,$$
the factor of $4$ is already absorbed inside $C_A$ (for a single thermal mode of occupation parameter $q$, $X = \frac{1}{2\omega}\frac{1+q}{1-q}$ and $P = \frac{\omega}{2}\frac{1+q}{1-q}$, so $\lambda = 4XP - 1 = \frac{4q}{(1-q)^2}$), and the exact Wilson-surface generating function is
$$\ln\bigl\langle e^{i\theta Q_A}\bigr\rangle = -\operatorname{Tr}\ln\!\left[I_A + \sin^2\!\left(\frac{\theta}{2}\right) C_A\right].$$
(Equivalently, with $\tilde{C}_A \equiv X_A P_A - \frac{1}{4} I_A = \frac{1}{4} C_A$, this reads $-\operatorname{Tr}\ln[I_A + 4\sin^2(\theta/2)\tilde{C}_A]$.)

Expanding in $\theta$ via SymPy (`cumulant_polynomials_in_CA_eigenvalue_lam`) proves:
- All odd cumulants vanish identically: $C_{2m+1}(A) \equiv 0$ (by charge-conjugation symmetry $\phi \leftrightarrow \phi^*$).
- Exact even cumulants in terms of the eigenvalues $\{\lambda_n \ge 0\}$ of $C_A = 4 X_A P_A - I_A$:
  $$C_2(A) = \frac{1}{2}\operatorname{Tr}(C_A), \qquad C_4(A) = \frac{1}{2}\operatorname{Tr}(C_A) + \frac{3}{4}\operatorname{Tr}(C_A^2),$$
  $$C_6(A) = \frac{1}{2}\operatorname{Tr}(C_A) + \frac{15}{4}\operatorname{Tr}(C_A^2) + \frac{15}{4}\operatorname{Tr}(C_A^3), \qquad C_8(A) = \frac{1}{2}\operatorname{Tr}(C_A) + \frac{63}{4}\operatorname{Tr}(C_A^2) + \frac{105}{2}\operatorname{Tr}(C_A^3) + \frac{315}{8}\operatorname{Tr}(C_A^4).$$
- Because $C_A \succeq 0$, the total charge fluctuations are **strictly super-Gaussian**: $C_4(A) > C_2(A) > 0$ and $C_6(A) > C_4(A) > 0$ whenever $C_A \neq 0$.
- In the continuum, $G_\phi(r) = X(r) = 1/(4\pi^2 r^2)$ and $G_\pi(r) = P(r) = -\nabla^2 G_\phi(r) = -1/(2\pi^2 r^4)$ (so $K^{-1}(r) = 2 X(r)$ and $K(r) = 2 P(r)$), yielding $C_2(A) = -\frac{1}{2}\operatorname{Tr}[(K^{-1})_{AA^c} K_{A^c A}] = -2\operatorname{Tr}[X_{AA^c} P_{A^c A}] = \int_A \int_{A^c} \frac{dx\,dy}{4\pi^4 |x-y|^6}$, reproducing $C_{J,0} = 1/(4\pi^4)$ (`0.00256649556367108379728819581678`).
- **Triple verification without reusing the determinant formula** on a 4-site harmonic ring ($L=4$, $m=0.7$, $A=\{0,1\}$): (i) brute-force flavor-factored canonical quantum Wick contractions of $\langle Q_A^2\rangle$, $\langle Q_A^4\rangle$, $\langle Q_A^6\rangle$ directly from $X, P$ and $[\phi_i, \pi_j] = i\delta_{ij}$; (ii) explicit Williamson normal-mode integer-charge PMF $P(Q_A = n)$ (`pmf_norm_err = 2.22e-16`); and (iii) the corrected determinant formula + 64-point complex Cauchy differentiation all agree identically: `C2 = 0.09817299505453`, `C4 = 0.12136030034556`, `C6 = 0.23406225256499`, `lnZ(pi) = -0.18245793124258`, `lnZ(pi/3) = -0.04814719744067` (`max_err = 3.04e-13`; independent C++17 direct Wick contraction agrees to machine precision).
- On a 3D antiperiodic cubic lattice ($L=10$, strictly positive-definite $K$ with no $k=0$ zero mode), exact cubes $l=1,\dots,4$ verify $\lambda_{\min} > 0$, strict super-Gaussianity, direct Wick contraction at $l=1$ (`wick_C2_err = 0.0`, `wick_C4_err = 1.11e-16`), and explicit integer-charge PMF at $l=1,2$ (`pmf_C4_err <= 1.75e-15`, `pmf_lnZ_pi_err <= 2.78e-15`). At criticality ($m=0, l=4$): $C_2 = 0.755426$, $C_4 = 0.849952$, $C_6 = 1.299596$, $\ln\langle(-1)^{Q_A}\rangle = -1.453415$; in the gapped Mott insulator ($m=1, l=4$): $C_2 = 0.373594$, $C_4 = 0.386642$, $C_6 = 0.441001$, $\ln\langle(-1)^{Q_A}\rangle = -0.738677$.

### 1.2 Exact $S^1_{2\pi}\times H^3$ ball Wilson surface: XY boson $|\theta|^3$ cusp vs. Dirac fermion

Conformal mapping of a 3D ball $B_R$ to $S^1_{2\pi} \times H^3$ ($\operatorname{Vol}_{\mathrm{reg}}(H^3) = -2\pi\ln(R/a)$) with flat $U(1)$ holonomy $\theta$ yields the exact universal $\ln(R/a)$ coefficient $s_{\mathrm{ball}}(\theta) = \ln\langle e^{i\theta Q_{B_R}}\rangle|_{\ln(R/a)}$:
- **Critical 3D complex XY boson** (conformally coupled $\xi = 1/6$ on $H^3$, Plancherel density $\lambda^2/(2\pi^2)$):
  $$s_{\mathrm{ball}}^{\mathrm{XY}}(\theta) = \frac{\theta^2 (2\pi - |\theta|)^2}{96\pi^4} = \frac{\theta^2}{24\pi^2} - \frac{|\theta|^3}{24\pi^3} + \frac{\theta^4}{96\pi^4}, \qquad |\theta| \le 2\pi,$$
  extended $2\pi$-periodically. It reproduces $C_2 = -1/(12\pi^2) = (-\pi^2/3) C_{J,0}$ (`c2_boson_h3_err = 0.0` at 80 dps), yields the $\mathbb{Z}_2$ parity disorder-operator coefficient $s_{\mathrm{ball}}^{\mathrm{XY}}(\pi) = 1/96$, and matches 80-dps `mpmath` Plancherel quadrature to **`1.65e-83`** (ISO C++17 64-pt composite GL with $\lambda = u^2$ substitution: **`2.91e-15`**).
- **4-component massless Dirac fermion** ($C_J = 1/\pi^4 = 4 C_{J,0}^{\mathrm{XY}}$, Plancherel density $(\lambda^2 + 1/4)/(2\pi^2)$):
  $$s_{\mathrm{ball}}^{\mathrm{Dirac}}(\theta) = \frac{\theta^2 (8\pi^2 - \theta^2)}{48\pi^4} = \frac{\theta^2}{6\pi^2} - \frac{\theta^4}{48\pi^4}, \qquad |\theta| \le \pi,$$
  with **zero** $|\theta|^3$ cusp, $s_{\mathrm{ball}}^{\mathrm{Dirac}}(\pi) = 7/48$, and finite analytic 4th cumulant $C_4^{\mathrm{Dirac}}(B_R)|_{\ln(R/a)} = -1/(2\pi^4) \approx -0.005132991127342168$ (80-dps Plancherel error `3.14e-69`).
- **IR-enhanced 4th cumulant for the critical XY boson:** Because of the $-|\theta|^3/(24\pi^3)$ cusp at $\theta = 0$, differentiating four times on $H^3$ with lower mode cutoff $\lambda_{\min} > 0$ gives
  $$\frac{C_4^{\mathrm{XY}}(B_R)}{\ln(R/a)} \sim -\frac{3}{4\pi^5 \lambda_{\min}} \approx -\frac{0.002450822732}{\lambda_{\min}}.$$
  At $\lambda_{\min} = 0.002$, 80-dps quadrature gives $\lambda_{\min}\cdot C_4/\ln(R/a) = -0.002445689741$ (approaching $-3/(4\pi^5)$). With the hyperbolic-radius IR cutoff $\lambda_{\min} = c_{\mathrm{IR}}/\ln(2R/a)$, the 4th cumulant of a 3D ball at the Gaussian Mott point is **enhanced from $\ln(R/a)$ to $-\frac{3}{4\pi^5 c_{\mathrm{IR}}}\ln^2(R/a)$**, in sharp contrast with the analytic $\ln(R/a)$ scaling of 3D Weyl/Dirac fermions.
- **Cross-check with Belin et al. (`arXiv:1310.4180v2`):** Our $s_{\mathrm{ball}}^{\mathrm{XY}}$ and $s_{\mathrm{ball}}^{\mathrm{Dirac}}$ reproduce the printed charged Rényi formulas Eq. (A.24) and Eq. (A.25) algebraically (`diff_expr = "0"`) once $\mu_E$ in Eq. (A.25) line 2 is rescaled as $\mu_E = \theta/(2\pi)$ (note the $2\pi$ convention shift between Eq. (A.25) line 1, which writes $\cos(mn\mu_E)$, and line 2, which writes $120\mu_E^2$ without $\pi^2$).

---

## Theorem 2 — Upper-critical-dimension ($d+z=4$) marginal-interaction RG: universal $\ln\ell$ cone correction and 3D spinon–rotor Lindhard bubble

Script: `scripts/prove_theorem_2.py` $\to$ `data/results_t2.json`. Independent cross-check: `cpp/crosscheck.cpp`.

Credit: [Liang et al. (`arXiv:2510.25840v2`, SM Appendix B, Eqs. (B1)–(B13))](https://arxiv.org/abs/2510.25840) derived the 2-loop $O(N)$ running current central charge $C_J(x) = C_{J,0}\bigl[1 - c_2(N)/\ln^2(\mu|x|) + \dots\bigr]$ with $c_2(N) = \frac{3(N+2)}{4(N+8)^2}$ and proved that polyhedral corners retain the unshifted leading $\ln(L/a)$ coefficient. (We note an inverted-formula typo in their SM Eq. (B3), which prints $\Omega_d = \Gamma((d+1)/2)/(2\pi^{(d+1)/2})$ instead of the true $S^d$ area $\Omega_d = 2\pi^{(d+1)/2}/\Gamma((d+1)/2) = 2\pi^2$ at $d=3$.)

### 2.1 Universal UV-independent $\ln\ln(L/a)$ term for cones vs. vanishing for vertices

For the 3D Mott charged rotor ($N = 2$, $O(2)$ XY), $c_2(2) = 3/100 = 0.03$ (vs. $1/36$ for Ising $N=1$ and $15/484 \approx 0.030992$ for Heisenberg $N=3$). Setting $t = \ln(\mu r)$, $t_0 = \ln(\mu a)$, $T = \ln(\mu L)$, and $\ell = T - t_0 = \ln(L/a)$:
1. **Polyhedral vertices:** $\int_{t_0}^{T}\bigl(1 - c_2/t^2\bigr)\,dt = \ell - c_2\frac{\ell}{T t_0} = \ell - \frac{c_2}{t_0} + \frac{c_2}{T}$ — **zero** $\ln\ell$ term (only a UV constant and $O(1/\ell)$ decay).
2. **Smooth/circular cones:**
   $$\int_{t_0}^{T} (T - t)\!\left(1 - \frac{c_2}{t^2}\right)dt = \frac{\ell^2}{2} - \frac{c_2}{t_0}\ell + c_2\ln\!\left(\frac{T}{t_0}\right) + c_2.$$
   Hence the cone variance acquires a **universal, UV-cutoff-independent subleading $\ln\ell$ term** (with $\ell = \ln(L/a)$):
   $$\operatorname{Var} Q_{\mathrm{cone}} \supset -\frac{C_{J,0}\pi}{64}\!\left(\oint \kappa_g^2\,dt\right)\!\left[\ell^2 - \frac{3}{100}\frac{\ell}{\ln(\mu a)} + \frac{3}{100}\ln\ell + O(1)\right].$$
   For a circular cone of half-angle $\alpha = \pi/4$, the leading $\ell^2$ coefficient is $-5.59725750244879\times 10^{-4}$ and the universal $\ln\ell$ coefficient is $-1.67917725073464\times 10^{-5}$ (ratio $3/100$).
3. **3-loop beta-function invariance:** Including the exact 3-loop $O(N)$ term $\beta(\tilde{u}) = -\frac{N+8}{3}\tilde{u}^2 + \frac{3N+14}{3}\tilde{u}^3$ shifts $U(t)^2$ at order $\ln(t)/t^3$. SymPy proves $\int_{t_0}^T (T - t)\frac{\ln t}{t^3}\,dt = \frac{2\ln t_0 + 1}{4 t_0^2} T - \frac{\ln t_0 + 1}{t_0} + O(\ln T / T)$, contributing only a UV shift of $\ell$ and $O(1)$—**zero** shift of the universal $c_2 = 3/100$ coefficient of $\ln\ell$. Verified by exact bisection+Newton integration of the 3-loop implicit flow at $N=2$ ($b_0=10/3$, $b_1=20/3$, $U(2)=0.08$): the extracted coefficient converges to `0.0300842` at $T = 1000$ ($0.28\%$ residual from $O(\ln T/T)$). Independent ISO C++17 quadrature matches the 2-loop cone integral to `3.79e-16`.

### 2.2 Exact 3D spherical spinon Lindhard function and transverse gauge bound

For the spinon–rotor density interaction $\mathcal{L}_{bf} = \lambda|\psi_\sigma|^2|\phi|^2$ ([Podolsky et al. `arXiv:0811.2218v2`, Eq. (1)](https://arxiv.org/abs/0811.2218)), the exact 3D spherical Lindhard polarization is $\pi_f^{(3\mathrm{D})}(q, i\omega) = 1 - x\arctan(1/x)$ per spin ($x = |\omega|/(v_F q)$), expanding as $1 - \frac{\pi}{2}x + x^2 - x^4/3 + O(x^6)$ for $x \ll 1$ and $1/(3x^2) - 1/(5x^4) + O(x^{-6})$ for $x \gg 1$. (Note that `0811.2218v2` text prints $2 - |\omega_n|/(v_F q)$, carrying over the 2D slope $-1$ rather than the spin-summed 3D slope $-\pi$.) Along $z=1$ scaling rays ($\omega = c q\cot\psi$, $\eta = v_F/c$), the 4D Euclidean $S^3$-averaged 1-loop bubble weight
$$I_{\mathrm{bub}}(\eta) = \frac{4}{\pi}\int_0^{\pi/2}\sin^2\psi\,\bigl[1 - x\arctan(1/x)\bigr]\,d\psi = \frac{\eta}{1 + \eta}$$
matches $\eta/(1+\eta)$ to all 24 printed digits across $\eta \in [0.1, 10]$ (with $I_{\mathrm{bub}}(1) = 1/2$ confirmed in C++17 to `1e-15`), confirming that the spinon-mediated quartic stays bounded and strictly positive along $z=1$ rays. For the transverse $z=3$ Landau-damped gauge propagator, $J(k) = \frac{1}{\pi}\int_0^1 \frac{d\omega}{k^2 + \omega/k} = \frac{k}{\pi}\ln(1 + k^{-3}) \sim \frac{3k}{\pi}\ln(1/k)$ (ratio `1.000000000000036` at $k = 10^{-4}$), consistent with analytic $\delta\Sigma_b(q,\omega)$ corrections from derivative current vertices.

---

## Theorem 3 — Physical 3D Coulomb marginal screening, phase crossovers, and finite-temperature scaling

Script: `scripts/prove_theorem_3.py` $\to$ `data/results_t3.json`. Independent cross-check: `cpp/crosscheck.cpp`.

### 3.1 Unscreened 3D Coulomb interaction: instantaneous Coulomb ($v < c_{\mathrm{light}}$) vs. Lorentz-invariant scalar QED ($v = c_{\mathrm{light}}$)

Because spinons are electrically neutral, the physical 3D Coulomb interaction $V(q) = e^2/(\varepsilon_0 q^2)$ (Heaviside–Lorentz units) couples only to the charged rotor. **Crucially, the asymptotic scaling depends qualitatively on whether the boson velocity $v$ lies below the speed of light $c_{\mathrm{light}}$** (the condensed-matter regime with instantaneous Coulomb interaction) **or equals $c_{\mathrm{light}}$** (Lorentz-invariant scalar QED):

#### (A) Instantaneous Coulomb ($v < c_{\mathrm{light}}$; condensed-matter 3D Mott transition)

With $\alpha = e^2/(4\pi\varepsilon_0 v)$, one-loop Coulomb exchange renormalizes the boson velocity at the **same order** as dielectric screening (the exact bosonic analogue of 3D Dirac semimetals, [Throckmorton et al., `arXiv:1505.05154`, Eqs. (4)–(5)](https://arxiv.org/abs/1505.05154)). From the Euclidean action $S = \int d\tau\,d^3x\,[|(\partial_\tau + ie\varphi)\phi|^2 + v^2|\nabla\phi|^2 + \frac{\varepsilon_0}{2}|\nabla\varphi|^2]$, the 1-loop self-energy gives $\Sigma_{\mathrm{Coul}}(\omega, 0) = +\frac{\alpha}{\pi}\omega^2\ln(\Lambda/Q)$ and $\Sigma_{\mathrm{Coul}}(0, k) = -\frac{\alpha}{3\pi}v^2 k^2\ln(\Lambda/Q)$ (SymPy-verified $S^2$ angular average $\langle \frac{1}{2}(1 - (\hat{q}\cdot\hat{k})^2)\rangle = 1/3$). Together with 1-loop vacuum polarization $\Pi_{00}(q,0) = \frac{q^2}{24\pi^2 v}\ln(\Lambda/q)$ (1/4 of a 4-component Dirac fermion):
$$\frac{d\ln v}{d\ln(1/Q)} = +\frac{2\alpha}{3\pi}, \qquad \frac{d\ln\varepsilon}{d\ln(1/Q)} = +\frac{\alpha}{6\pi}, \qquad \frac{d\alpha}{d\ln(1/Q)} = -\frac{5}{6\pi}\alpha^2.$$
(Including transverse photon exchange yields $\Sigma_{\mathrm{trans}}(0, k) = +\frac{8\alpha}{3\pi}\frac{v^2}{c_{\mathrm{light}}(v + c_{\mathrm{light}})} v^2 k^2\ln(\Lambda/Q)$ and hence $\frac{d\ln v}{d\ln(1/Q)} = \frac{2\alpha}{3\pi}\frac{(c_{\mathrm{light}}-v)(c_{\mathrm{light}}+2v)}{c_{\mathrm{light}}(c_{\mathrm{light}}+v)}$, which vanishes identically at $v = c_{\mathrm{light}}$, restoring exact 4D $O(4)$ Lorentz invariance!)

With $t = \ln(\Lambda/Q)$ and $\Gamma \equiv \frac{5\alpha_0}{6\pi}$, the exact 1-loop RG solution is
$$\alpha(t) = \frac{\alpha_0}{1 + \Gamma t}, \qquad v(t) = v_0(1 + \Gamma t)^{4/5}, \qquad \varepsilon(t) = \varepsilon_0(1 + \Gamma t)^{1/5},$$
so $\varepsilon(t) v(t) = \varepsilon_0 v_0(1 + \Gamma t)$. Substituting into $\chi(\omega, q) = \frac{\varepsilon_0 q^2}{e^2}[1 - \varepsilon_0/\varepsilon(\omega, q)]$ with $Q^2 = q^2 + \omega^2/v(Q)^2$ yields the 1-loop RG-improved equal-time electric structure factor (notice $d\omega \propto v(q)\,q \propto (1+\Gamma t)^{4/5}$ times $\frac{d}{dt}(1+\Gamma t)^{-1/5} \propto (1+\Gamma t)^{-6/5}$ gives exponent $-2/5$, **not** $-2$!):
$$S_e^{\mathrm{inst}}(q) \sim -\frac{|q|^3}{48\pi^2\,\bigl[1 + \Gamma\ln(\Lambda/|q|)\bigr]^{2/5}}.$$
(Verified numerically in `scripts/prove_theorem_3.py` via exact fixed-point solution of $Q^2 = q^2 + \omega^2/v(Q)^2$ at $\Gamma = 0.2$: multiplying the normalized ratio by $(1+\Gamma\ln(1/q))^{2/5}$ converges `1.0392 -> 1.0248 -> 1.0162 -> 1.0113` across $q = 10^{-3}, 10^{-6}, 10^{-10}, 10^{-15}$, whereas $(1+\Gamma\ln(1/q))^2$ diverges `4.17 -> 8.54 -> 16.02 -> 27.65`; ISO C++17 at $q = 10^{-3}$ gives `1.03918501010088`.) Integrating in real space ($t = \ln(r/a)$, $\ell = \ln(L/a)$) shows that in the instantaneous-Coulomb regime ($v(t) \ll c_{\mathrm{light}}$), the Lorentz-invariant saturation and cone $\ln^2\to\ln$ claims **do not hold**:
- **Polyhedral vertex ($D_3$) and smooth sphere ($-\pi^2/3$):** **do not saturate** — they diverge sub-logarithmically as
  $$\int_0^\ell \frac{dt}{(1 + \Gamma t)^{2/5}} = \frac{5}{3\Gamma}\Bigl[(1 + \Gamma\ell)^{3/5} - 1\Bigr] \sim \frac{5}{3}\Gamma^{-2/5}\,\bigl[\ln(L/a)\bigr]^{3/5}$$
  (explicitly $e$- and UV-cutoff-dependent; higher-loop and short-distance corrections remain undetermined).
- **Circular cone:** grows as **$\ell^{8/5}$** (neither $\ln L$ nor $\ln\ln L$):
  $$\int_0^\ell \frac{(\ell - t)\,dt}{(1 + \Gamma t)^{2/5}} = \frac{25}{24\Gamma^2}(1 + \Gamma\ell)^{8/5} - \frac{5}{3\Gamma^2}(1 + \Gamma\ell) + \frac{5}{8\Gamma^2} \sim \frac{25}{24}\Gamma^{-2/5}\,\bigl[\ln(L/a)\bigr]^{8/5}.$$
- **Relativistic crossover:** $v(t)$ reaches $c_{\mathrm{light}}$ only at $\ell_{\mathrm{rel}} = \Gamma^{-1}[(c_{\mathrm{light}}/v_0)^{5/4} - 1]$, above which magnetic/retarded exchange arrests velocity flow and Case (B) takes over.

#### (B) Lorentz-invariant scalar QED ($v = c_{\mathrm{light}}$ only, or $L \gg L_{\mathrm{rel}} = a e^{\ell_{\mathrm{rel}}}$)

**Only** when the boson and photon velocities are equal ($v = c_{\mathrm{light}} \equiv c$, so $dv/dt = 0$ identically), the interaction reduces to $V(q) X_b(q,\omega) = \frac{\alpha_b}{6\pi}\ln\frac{\Lambda}{\sqrt{q^2 + \omega^2/c^2}}$ with $\alpha_b = e^2/(4\pi\varepsilon_0 c)$ and $\gamma = \alpha_b/(6\pi)$. Because $\frac{d}{dB}[B/(1 + g_L B)] = (1 + g_L B)^{-2}$, the equal-time electric structure factor acquires a **squared** logarithmic suppression:
$$S_e^{\mathrm{Lorentz}}(q) \sim -\frac{|q|^3}{48\pi^2\,\bigl[1 + \gamma\ln(\Lambda/|q|)\bigr]^2}.$$
Verified via 80-dps `mpmath` frequency integration of $[F(q) - F(2q)]/q$ (at $g_L = 0.05$, multiplying by $(1 + \gamma\ln(1/q))^2$ converges `1.1512 -> 1.1036 -> 1.0717 -> 1.0518 -> 1.0406` toward $1$, whereas the naive linear power fails). Including the neutral spinon Schur complement preserves this asymptote (`ratio_with_spinon_over_bare_coul = 0.9999998566706955` at $q = 10^{-6}$).

Integrating $r^{-1}[1 + c_0 + \gamma\ln(r/a)]^{-2}$ — where rescaling the UV cutoff $\Lambda \to s\Lambda$ introduces the explicitly $e^2$-dependent shift $c_0 = \gamma\ln s = \frac{e^2}{24\pi^2\varepsilon_0 c}\ln s$ — gives, **exclusively for Lorentz-invariant scalar QED ($v = c_{\mathrm{light}}$)**:
- **Any polyhedral vertex ($D_3$):** saturates to a finite constant (no $\ln(L/a)$ divergence), whose **leading weak-coupling ($\alpha_b \ll 1$) 1-loop RPA expression** is
  $$\operatorname{Var}(e Q_A)\big|_{\mathrm{vertex}} \longrightarrow \frac{6\varepsilon_0 c}{\pi^2} D_3\cdot\frac{1}{1 + \frac{e^2}{24\pi^2\varepsilon_0 c}\ln s} = \frac{6\varepsilon_0 c}{\pi^2} D_3\left[1 - \frac{e^2}{24\pi^2\varepsilon_0 c}\ln s + O(e^4)\right],$$
  which is **not** strictly universal or exactly charge-independent because it acquires $e^2$- and cutoff-dependent shifts under $\Lambda \to s\Lambda$ (plus undetermined finite-$\alpha_b$, higher-loop, and short-distance corrections).
- **Smooth sphere ($D_3 = -\pi^2/3$):** likewise saturates to a finite constant with leading weak-coupling 1-loop RPA value $-2\varepsilon_0 c / \bigl[1 + \frac{e^2}{24\pi^2\varepsilon_0 c}\ln s\bigr]$ (not strictly universal or exactly charge-independent).
- **Circular cone:** the double logarithm $\ln^2(L/a)$ collapses to a **single logarithm**:
  $$\operatorname{Var}(e Q_A)\big|_{\mathrm{cone}} \supset -\frac{3\varepsilon_0 c}{8}\frac{\cos^2\alpha}{\sin\alpha}\cdot\frac{1}{1 + \frac{e^2}{24\pi^2\varepsilon_0 c}\ln s}\ln\!\left(\frac{L}{a}\right) + \frac{9\pi^2\varepsilon_0^2 c^2}{e^2}\frac{\cos^2\alpha}{\sin\alpha}\ln\ln\!\left(\frac{L}{a}\right).$$
  The single-log coefficient is a **leading weak-coupling term** carrying the same $e^2$- and cutoff-dependent factor $(1 + c_0)^{-1}$ (plus undetermined finite-$\alpha_b$ corrections), whereas the subleading $\ln\ln(L/a)$ coefficient $+\frac{9\pi^2\varepsilon_0^2 c^2}{e^2}\frac{\cos^2\alpha}{\sin\alpha}$ is **strictly independent of $s$** under $\Lambda \to s\Lambda$ (since $\ln(1 + \frac{\gamma\ell}{1+c_0}) = \ln\ell + \ln(\frac{\gamma}{1+c_0}) + O(1/\ell)$) and invariant under the 2-loop scalar-QED $\beta(\alpha)$ running term $\int(\ell - t)\frac{\ln t}{t^3}\,dt$ (verified symbolically in SymPy and numerically at $\gamma = 0.1$: for $s = 0.5, 1, 2, 10$, $(1+c_0)^{-1} = 1.0745, 1.0000, 0.9352, 0.8128$ while the extracted $\ln\ln\ell$ coefficient remains $0.99994, 0.99994, 0.99993, 0.99992 \to 1$).

### 3.2 Mott-insulator, Fermi-liquid, and finite-temperature crossovers

- **Mott insulator ($m_b = \xi^{-1} > 0$):** From $S_b(r; m_b)/S_b(r; 0) = \frac{z^3}{2} K_1(z) K_2(z)$ ($z = m_b r$, Wu et al. Eq. (B16)), $Y_3(L, \xi)/C_{J,0}$ saturates to $\ln(\xi/a) + c_{\mathrm{Mott}}$ with certified $c_{\mathrm{Mott}} = -0.134068484341587551189\ldots$ (at $L/\xi = 10$, `-0.13406849477`).
- **Fermi-liquid metal ($\rho_s > 0$):** Combining Goldstone $X_b = \rho_s/(1+x^2)$ and spinon $X_f = N_0\pi_f^{(3\mathrm{D})}(x)$ in the Ioffe–Larkin rule turns on the $L^2\ln L$ term continuously: $S(k)/(N_0|k|) \to \rho_s/(2 N_0)$ near the QCP (`0.000498894` vs `0.0005` at $\rho_s/N_0 = 0.001$) and approaches the Widom free-fermion value $1/4$ deep in the metal (`0.236745` at $\rho_s/N_0 = 10$).
- **Finite temperature ($T > 0$, $c = 1$):** Exact imaginary-time image summation (verified against `mp.nsum` to **`6.59e-83`**) yields
  $$S_b(r; T) = -\frac{1}{4\pi^4 r^6}\,\Phi_T\!\left(\frac{\pi T r}{c}\right), \qquad \Phi_T(x) = \frac{x^4\cosh^2 x}{\sinh^4 x}.$$
  Remarkably, $\Phi_T(x) = 1 + \frac{x^2}{3} - \frac{4x^4}{45} + \frac{x^6}{945} + O(x^8)$ first **rises above $1$** (peaking near `1.3629` at $x \approx 1.5$) before exponential thermal screening $\Phi_T(x) \sim 4x^4 e^{-2x}$. The corner moment saturates at $Y_3(L, T)/C_{J,0} = \ln(c/(\pi T a)) + c_T$ with $c_T = 1.7412146043531851666\ldots$ (C++17: `1.74121460435319`), and the thermal cone constant is $c_{T,\mathrm{cone}} = -0.9374487521043905666\ldots$.

---

## Theorem 4 — General $k$-valent convex polyhedral vertices, right simplex, all five Platonic solids, and $n$-gonal pyramid $\to$ circular cone crossover

Script: `scripts/prove_theorem_4.py` $\to$ `data/results_t4.json`. Independent cross-check: `cpp/crosscheck.cpp`.

### 4.1 Exact general $k$-valent convex vertex theorem

At an arbitrary $k$-valent convex polyhedral vertex ($k \ge 3$) with cyclically ordered outward unit normals $n_0,\dots,n_{k-1}$, moving each supporting plane inward by $r b_i$ ($b_i = (\omega\cdot n_i)_+$) produces a scale-invariant face polygon $P_i(1) = \{s \in \mathbb{R}^2 : \hat{u}_{ij}\cdot s \le -h_{ij}\;\forall j\neq i\}$ contained inside the shifted 2-edge wedge $W_i(1)$ spanned by the adjacent planes $j = i\pm 1$. Computing the exact difference area gives
$$D_3(v) = \frac{1}{3}\int_{S^2}\sum_{i=0}^{k-1} b_i\left[\frac{h_{i,i-1} h_{i,i+1}}{\sin\alpha_i} + \frac{h_{i,i-1}^2 + h_{i,i+1}^2}{2}\cot\alpha_i - \operatorname{Area}\bigl(W_i(1)\setminus P_i(1)\bigr)\right]d\Omega.$$
For $k=3$, $W_i(1)\setminus P_i(1) = \emptyset$, reducing identically to `#9781` Eq. (3). For $k \ge 4$, the non-negative clipping term $\operatorname{Area}(W_i(1)\setminus P_i(1)) \ge 0$ strictly lowers $D_3$, geometrically explaining why higher-valent vertices turn negative.

### 4.2 Exact right-angled simplex closed form

Using generalized anisotropic Gaussian integration by parts on $T(n_1,n_2,n_3) = \int_{S^2} b_1 b_2 b_3\,d\Omega$ (verified to `1e-70` at orthogonal and regular-tetrahedral Gram entries), the right-angled simplex $\{x_i \ge 0, \sum x_i \le 1\}$ (given only numerically as `3.95943275` in `#9781`) evaluates in exact closed form to:
$$D_3^{\text{right simplex}} = \frac{1}{2} + \frac{\sqrt{3}\,\pi}{6} + \frac{13\pi}{16} = 3.9594437131588159315\ldots$$
(matching `#9781`'s order-384 quadrature to `1.10e-5`).

### 4.3 All five Platonic solids vs. smooth sphere (non-monotonic sign flip)

| Solid | Vertices $V$ | Valence $k$ | $D_3$ (order 384) | $D_3 / V$ | C++17 (order 192) | Naive no-cut bound | Attribution |
|---|---:|---:|---:|---:|---:|---:|---|
| Tetrahedron | 4 | 3 | `+2.767248353` | `+0.691812` | — | `+2.767248` | Exact $\frac{1}{2}+\frac{5\sqrt{3}\pi}{12}$ (`#9781`) |
| Cube | 8 | 3 | `+0.999988815` | `+0.124999` | — | `+0.999989` | Exact $1$ (Wu et al.) |
| **Octahedron** | **6** | **4** | **`-0.327794579`** | **`-0.054632`** | **`-0.327812`** | `+1.000000` | **NEW ($k=4$ formula)** |
| **Dodecahedron** | **20** | **3** | **`+0.189055777`** | **`+0.009453`** | **`+0.189064`** | `+0.189056` | **NEW ($k=3$ formula)** |
| **Icosahedron** | **12** | **5** | **`-1.223674288`** | **`-0.101973`** | **`-1.223672`** | `+0.699168` | **NEW ($k=5$ formula)** |
| Sphere | — | smooth | `-3.289868134` | — | — | — | Exact $-\pi^2/3$ (Herviou / Liang et al.) |

All trihedral Platonic solids ($k=3$) have **positive** $D_3$, whereas both higher-valent Platonic solids ($k=4$ octahedron and $k=5$ icosahedron) are **strictly negative** due to the non-adjacent half-plane clipping term.

### 4.4 Regular $n$-gonal pyramid $\to$ circular cone crossover, $C_3$ flat-limit audit, elliptical cone, and rounding

- **$n$-gonal polyhedral cone ($n = 3,\dots,32$):** The apex coefficient obeys $D_3^{\mathrm{apex}}(n,\alpha) = -\frac{\pi^2\cos^2\alpha}{16\sin\alpha}\ln n + c_0(\alpha) + O(n^{-2})$, showing how polygonal facet spacing $\Delta\phi = 2\pi/n$ acts as the UV cutoff upgrading $\ln(L/a)$ to $\ln^2(L/a)$. Observed $n=16\to 32$ slopes match exact circular-cone slopes to `2.38%` ($\alpha=\pi/6$: `-0.9473` vs `-0.9253`), `1.84%` ($\alpha=\pi/4$: `-0.4442` vs `-0.4362`), and `1.46%` ($\alpha=\pi/3$: `-0.1807` vs `-0.1781`).
- **$C_3$-symmetric trihedral corner & audit of `arXiv:2510.25840v2` SM Eq. (C13):** Scanning equal face angle $\phi$ reveals a **sign crossing** between $\phi = 112^\circ$ (`+0.000856`) and $\phi = 113^\circ$ (`-0.000417`). In the flat limit $\delta = 2\pi/3 - \phi \to 0^+$ (tilt $a \to 0$, $\delta = \frac{\sqrt{3}}{4} a^2$), SymPy proves the exact polar-cap contribution $\mathrm{cap}/a^2 = -\frac{\sqrt{3}\pi}{16} = -0.3400873808$, and equatorial strip quadrature gives $\mathrm{strip}/a^2 = +0.31066869$ ($n_\phi = 1200$), yielding $D_3(\delta)/\delta \to -0.0679396$ (C++17: `-0.0679386`). With $C_D = \theta^2 C_J$, SM Eq. (C13) implies $+2\bigl(\frac{21}{16\sqrt{3}} + \frac{\pi}{9}\bigr) = +2.213676$ — **opposite sign and `32.58x` larger magnitude** (we also note an `I_same` typo in the Eq. (C11) LHS label, which should read `I_diff`).
- **Elliptical cone & UV rounding:** Exact geodesic-curvature integrals satisfy the $S^2$ isoperimetric inequality (aspect ratio $b/a = 1, 1.5, 2, 3, 5$ yields ratio `1.000, 1.210, 1.684, 3.150, 7.841` relative to the geometric-mean circular cone). Rounding a dihedral edge of interior angle $\beta$ to fillet radius $R_e$ yields $-\frac{C_J\pi}{32}(\pi-\beta)(L_e/R_e)\ln(R_e/a)$ (zero $\ln L_e$ per unit length); rounding a circular cone tip to cap radius $R_c$ splits the double logarithm into $-\frac{C_J\pi^2\cos^2\alpha}{32\sin\alpha}[\ln^2(L/R_c) + 2\ln(L/R_c)\ln(R_c/a)] - \frac{C_J\pi^2}{6}(1-\sin\alpha)\ln(R_c/a)$.

---

## Theorem 5 — Reconciliation of Herviou–Le Hur–Mora (`arXiv:1809.08252`) Eqs. (77)–(81) and Wu et al. Eq. (E13)

Script: `scripts/prove_theorem_5.py` $\to$ `data/results_t5.json`. Independent cross-check: `cpp/crosscheck.cpp`.

Directly resolving the wedge discrepancy flagged on the `PC-1712` check report:
1. **Sphere (Eq. (77) & App. D3b Eq. (D18)):** Exact derivative and 60-dps verification confirm Eq. (D18) evaluates $+\int_{A^2}(r^2+\varepsilon^2)^{-3} = \frac{\pi^3}{3}(R/\varepsilon)^3 - \pi^2(R/\varepsilon)^2 + \frac{\pi^2}{3}\ln(2R/\varepsilon) + \frac{\pi^2}{36} + O(\varepsilon^2/R^2)$ (C++17 diff at $R/\varepsilon=100$: `3.701e-5`). Multiplying by $q_e/(4\pi^4)$ gives $+q_e/(12\pi^2)$, the **opposite sign** from $\operatorname{Var} Q_A = -\int_{A\times A^c}$ (`-pi^2/3 C_J`, Liang et al. SM Eq. (A13)).
2. **Cylinder (Eq. (78)):** Exact match in magnitude ($q_e l/(64\pi^2 R)$) to Liang et al. SM Eq. (A17) ($-\pi^2 L/(16 R) C_J$), opposite sign.
3. **Infinite vs. capped dihedral wedge (Eq. (79) vs. Wu et al. Eq. (E13)):** Along an infinite (periodic) straight wedge of length $L_w$, $\int_{-\infty}^\infty (\rho^2 + a^2)^{-3}\,da = \frac{3\pi}{8\rho^5}$, and the radial integral $\int_0^L \frac{r^4}{(r^2+\varepsilon^2)^3}\,dr = \frac{3\pi}{16\varepsilon} - \frac{1}{L} + O(\varepsilon^2/L^3)$ has **identically zero** $\ln(L/\varepsilon)$ coefficient (pure $L_w/\varepsilon$ linear term). For the capped finite-wedge partition $\mathcal{W}_3$, $\int_{-\infty}^\infty \frac{-|a|}{(\rho^2+a^2)^3}\,da = -\frac{1}{2\rho^4}$ reproduces Wu et al. Eq. (E13)'s **$L_w$-independent** logarithm $+C_J[1 + (\pi/2 - \psi)\cot\psi]\ln L$. Herviou et al. Eq. (79), $-\frac{1}{48\pi^4}[1+(\pi-\psi)\cot\psi]$, therefore disagrees in four distinct ways: it omits $q_e$, switches sign relative to Eqs. (77)–(78), uses denominator $48\pi^4$ instead of $4\pi^4$ (ratio **`-12.0`** at $\psi=\pi/2$), and uses $(\pi-\psi)$ instead of $(\pi/2-\psi)$.
4. **Circular cone (Eq. (80)):** $-\frac{q_e}{128\pi^2}\cos\psi\cot\psi\log^2 l$ matches Estienne et al. (`2102.06223`, where $(\ln|\partial A|)^2 = 4\ln^2 l$) and `#9781` with the **true $\operatorname{Var} Q_A$ sign** — an internal sign flip relative to Herviou Eqs. (77)–(78) and (81).
5. **Parallelepiped (Eq. (81)):** $-\frac{1}{4\pi^4}[1 + (\pi/2 - \psi)\cot\psi]$ matches Wu et al. Eq. (12) in magnitude with opposite sign and omitted $q_e$.

---

## Primary-source audit summary (`data/audit_report.json`)

Generated dynamically by `scripts/audit_literature.py` (zero hardcoded booleans): `16` `checked_by_calculation` entries (`7` flagged, surfacing genuine discrepancies in `2510.25840v2` SM Eq. (B3), `2510.25840v2` SM Eq. (C13), `1809.08252` Eqs. (77), (78), (79), (81), and `0811.2218v2` 2D-vs-3D Lindhard slope) plus `13` `manual_reading_only` entries spanning all fetched open primary PDFs (including `arXiv:1505.05154`), Crossref DOI `10.1103/dflw-rksw`, and accepted Physics Commons submission `#9781`.
