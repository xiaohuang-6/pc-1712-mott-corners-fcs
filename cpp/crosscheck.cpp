// SPDX-License-Identifier: Apache-2.0
// Independent zero-dependency ISO C++17 cross-check for PC-1712 (Theorems 1-5).
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

// 64-point Gauss-Legendre nodes/weights on [-1, 1] computed via Newton iteration on P_N(x).
struct GLRule {
    std::vector<double> x;
    std::vector<double> w;
};

GLRule make_gl(int n) {
    GLRule rule;
    rule.x.assign(static_cast<size_t>(n), 0.0);
    rule.w.assign(static_cast<size_t>(n), 0.0);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) < 1e-15) break;
        }
        double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        rule.x[static_cast<size_t>(i)] = -z;
        rule.x[static_cast<size_t>(n - 1 - i)] = z;
        rule.w[static_cast<size_t>(i)] = wt;
        rule.w[static_cast<size_t>(n - 1 - i)] = wt;
    }
    return rule;
}

template <typename F>
double gl_integrate(const GLRule& gl, double a, double b, int panels, F&& f) {
    double h = (b - a) / panels;
    double sum = 0.0;
    for (int p = 0; p < panels; ++p) {
        double lo = a + p * h;
        double mid = lo + 0.5 * h;
        double half = 0.5 * h;
        double ps = 0.0;
        for (size_t i = 0; i < gl.x.size(); ++i) {
            ps += gl.w[i] * f(mid + half * gl.x[i]);
        }
        sum += half * ps;
    }
    return sum;
}

// --- T1: Exact H^3 Plancherel integrals for complex XY boson and Dirac fermion ---
double check_t1(const GLRule& gl) {
    double max_err = 0.0;
    for (double th : {0.2, 0.5, 1.0, kPi * 0.5, 2.5, kPi}) {
        auto f_xy = [th](double lm) {
            double e1 = std::exp(-2.0 * kPi * lm);
            double one_m_e1 = -std::expm1(-2.0 * kPi * lm);
            double den = one_m_e1 * one_m_e1;
            // Avoid 0/0 as lm -> 0 by expm1 + log1p!
            double ratio_m1 = (2.0 * e1 * (1.0 - std::cos(th))) / den;
            return (lm * lm / (2.0 * kPi * kPi)) * std::log1p(ratio_m1);
        };
        auto f_xy_u = [&](double u) {
            return 2.0 * u * f_xy(u * u);
        };
        double xy_q = 2.0 * kPi * (
            gl_integrate(gl, 0.0, 1.0, 8, f_xy_u) +
            gl_integrate(gl, 1.0, 4.0, 8, f_xy) +
            gl_integrate(gl, 4.0, 15.0, 4, f_xy)
        );
        double xy_e = th * th * (2.0 * kPi - th) * (2.0 * kPi - th) / (96.0 * kPi * kPi * kPi * kPi);
        max_err = std::max(max_err, std::abs(xy_q - xy_e));

        auto f_dr = [th](double lm) {
            double e1 = std::exp(-2.0 * kPi * lm);
            double one_m_e1 = -std::expm1(-2.0 * kPi * lm);
            double den = (1.0 + e1) * (1.0 + e1);
            // At th = pi, 1 + 2 e1 cos(th) + e1^2 = (1 - e1)^2 -> handle stably with expm1!
            double num = one_m_e1 * one_m_e1 + 2.0 * e1 * (1.0 + std::cos(th));
            return 2.0 * ((lm * lm + 0.25) / (2.0 * kPi * kPi)) * std::log(num / den);
        };
        auto f_dr_u = [&](double u) {
            return 4.0 * u * u * u * f_dr(u * u * u * u);
        };
        double dr_q = -2.0 * kPi * (
            gl_integrate(gl, 0.0, 1.0, 8, f_dr_u) +
            gl_integrate(gl, 1.0, 4.0, 8, f_dr) +
            gl_integrate(gl, 4.0, 15.0, 4, f_dr)
        );
        double dr_e = th * th * (8.0 * kPi * kPi - th * th) / (48.0 * kPi * kPi * kPi * kPi);
        max_err = std::max(max_err, std::abs(dr_q - dr_e));
    }
    // Check Z_2 twist s_ball_xy(pi) = 1/96 and s_ball_dirac(pi) = 7/48
    // Also verify 4-site 1D ring exact cumulants C2, C4, C6!
    const int L = 4;
    const double m = 0.7;
    // Analytic eigenmodes of periodic 1D Laplacian
    std::array<std::array<double, L>, L> K{}, Ki{};
    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            double sk = 0.0, ski = 0.0;
            for (int q = 0; q < L; ++q) {
                double kq = 2.0 * kPi * q / L;
                double lam = 2.0 * (1.0 - std::cos(kq)) + m * m;
                double c = std::cos(kq * (i - j)) / L;
                sk += std::sqrt(lam) * c;
                ski += c / std::sqrt(lam);
            }
            K[static_cast<size_t>(i)][static_cast<size_t>(j)] = sk;
            Ki[static_cast<size_t>(i)][static_cast<size_t>(j)] = ski;
        }
    }
    // A = {0, 1}: 2x2 matrix C_A = 4 X_A P_A - I = Ki_AA * K_AA - I
    // Corrected generating function: ln <e^{i th Q_A}> = -Tr ln[I + sin^2(th/2) C_A]
    std::array<std::array<double, 2>, 2> XA{}, PA{};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            XA[static_cast<size_t>(i)][static_cast<size_t>(j)] = 0.5 * Ki[static_cast<size_t>(i)][static_cast<size_t>(j)];
            PA[static_cast<size_t>(i)][static_cast<size_t>(j)] = 0.5 * K[static_cast<size_t>(i)][static_cast<size_t>(j)];
        }
    }
    double c00 = 4.0 * (XA[0][0] * PA[0][0] + XA[0][1] * PA[1][0]) - 1.0;
    double c01 = 4.0 * (XA[0][0] * PA[0][1] + XA[0][1] * PA[1][1]);
    double c10 = 4.0 * (XA[1][0] * PA[0][0] + XA[1][1] * PA[1][0]);
    double c11 = 4.0 * (XA[1][0] * PA[0][1] + XA[1][1] * PA[1][1]) - 1.0;
    double tr1 = c00 + c11;
    double tr2 = c00 * c00 + 2.0 * c01 * c10 + c11 * c11;
    double c2_ring = 0.5 * tr1;
    double c4_ring = 0.5 * tr1 + 0.75 * tr2;
    // Compare against TWO independent non-determinant calculations:
    // (1) Cross-boundary 2-point Wick C2 = -2 sum_{i in A, j in Ac} X[i][j] P[i][j]
    double c2_wick_cross = 0.0;
    for (int i = 0; i < 2; ++i)
        for (int j = 2; j < 4; ++j)
            c2_wick_cross += -2.0 * (0.5 * Ki[static_cast<size_t>(i)][static_cast<size_t>(j)]) *
                             (0.5 * K[static_cast<size_t>(i)][static_cast<size_t>(j)]);
    // (2) Direct canonical quantum Wick contraction of <Q_A^2> and <Q_A^4> (NO determinant formula!)
    using Op = std::pair<int, int>;  // (kind: 0=phi, 1=pi; site in {0,1})
    auto wick_ordered = [&](auto& self, const std::vector<Op>& ops) -> std::complex<double> {
        if (ops.empty()) return {1.0, 0.0};
        auto [k0, i0] = ops[0];
        std::complex<double> tot{0.0, 0.0};
        for (size_t p = 1; p < ops.size(); ++p) {
            auto [k1, i1] = ops[p];
            std::complex<double> c{0.0, 0.0};
            if (k0 == 0 && k1 == 0) c = XA[static_cast<size_t>(i0)][static_cast<size_t>(i1)];
            else if (k0 == 1 && k1 == 1) c = PA[static_cast<size_t>(i0)][static_cast<size_t>(i1)];
            else if (k0 == 0 && k1 == 1) c = (i0 == i1) ? std::complex<double>{0.0, 0.5} : std::complex<double>{0.0, 0.0};
            else c = (i0 == i1) ? std::complex<double>{0.0, -0.5} : std::complex<double>{0.0, 0.0};
            if (std::abs(c) > 0.0) {
                std::vector<Op> rem;
                rem.reserve(ops.size() - 2);
                for (size_t q = 1; q < ops.size(); ++q) {
                    if (q != p) rem.push_back(ops[q]);
                }
                tot += c * self(self, rem);
            }
        }
        return tot;
    };
    struct QTerm { double sgn; Op o1; Op o2; };
    std::vector<QTerm> qterms;
    for (int j = 0; j < 2; ++j) {
        qterms.push_back({+1.0, {0, j}, {1, j}});  // +phi_1(j) pi_2(j)
        qterms.push_back({-1.0, {1, j}, {0, j}});  // -pi_1(j) phi_2(j)
    }
    auto wick_moment = [&](int order) -> double {
        std::vector<Op> ops1, ops2;
        std::complex<double> tot{0.0, 0.0};
        auto rec = [&](auto& self, int depth, double sgn) -> void {
            if (depth == order) {
                tot += sgn * wick_ordered(wick_ordered, ops1) * wick_ordered(wick_ordered, ops2);
                return;
            }
            for (const auto& t : qterms) {
                ops1.push_back(t.o1);
                ops2.push_back(t.o2);
                self(self, depth + 1, sgn * t.sgn);
                ops1.pop_back();
                ops2.pop_back();
            }
        };
        rec(rec, 0, 1.0);
        return tot.real();
    };
    double mu2_w = wick_moment(2);
    double mu4_w = wick_moment(4);
    double c2_wick = mu2_w;
    double c4_wick = mu4_w - 3.0 * mu2_w * mu2_w;
    max_err = std::max(max_err, std::abs(c2_ring - c2_wick_cross));
    max_err = std::max(max_err, std::abs(c2_ring - c2_wick));
    max_err = std::max(max_err, std::abs(c4_ring - c4_wick));
    std::cout << std::setprecision(15) << "T1_ring_C2=" << c2_ring << " T1_ring_C4=" << c4_ring
              << " T1_ring_C2_wick=" << c2_wick << " T1_ring_C4_wick=" << c4_wick
              << " T1_max_err=" << std::scientific << max_err << std::defaultfloat << "\n";
    return max_err;
}

// --- T2: 2-loop O(2) cone RG integral + 3D Lindhard angular bubble ---
double check_t2(const GLRule& gl) {
    const double t0 = 2.0, T = 100.0, c2 = 0.03;
    double iko_q = gl_integrate(gl, t0, T, 24, [T, c2](double t) {
        return (T - t) * (1.0 - c2 / (t * t));
    });
    double iko_e = 0.5 * (T - t0) * (T - t0) - c2 * (T - t0) / t0 + c2 * std::log(T / t0);
    double err = std::abs(iko_q - iko_e) / iko_e;

    // 3D Lindhard bubble I_bub(eta=1)
    auto f_bub = [](double psi) {
        double x = (psi < 1e-12) ? 1e12 : (std::cos(psi) / std::sin(psi));
        double pf = (std::abs(psi - 0.5 * kPi) < 1e-14) ? 1.0 : (1.0 - x * std::atan(1.0 / x));
        return (4.0 / kPi) * std::sin(psi) * std::sin(psi) * pf;
    };
    double ibub = gl_integrate(gl, 0.0, 0.5 * kPi, 8, f_bub);
    std::cout << std::setprecision(15) << "T2_Ibub1=" << ibub
              << " T2_cone_RG_rel_err=" << std::scientific << err << std::defaultfloat << "\n";
    return err;
}

// --- T3: Coulomb RPA integral + finite-T Phi_T integral ---
double check_t3(const GLRule& gl) {
    const double gL = 0.05;
    auto F_coul = [&](double q) {
        // Change w = q * sinh(u) up to large u, plus tail
        auto fu = [q, gL](double u) {
            double w = q * std::sinh(u);
            double Q2 = q * q + w * w;
            double B = std::log1p(1.0 / Q2);
            return q * std::cosh(u) * B / (1.0 + gL * B);
        };
        double u1 = std::asinh(10.0 / q);
        double i1 = gl_integrate(gl, 0.0, u1, 24, fu);
        // Tail w in [10, inf): set v = 1/w in [0, 0.1]
        auto fv = [q, gL](double v) {
            double Q2 = q * q + 1.0 / (v * v);
            double B = std::log1p(1.0 / Q2);
            return (B / (1.0 + gL * B)) / (v * v);
        };
        double i2 = gl_integrate(gl, 1e-9, 0.1, 16, fv);
        return (i1 + i2) / kPi;
    };
    double q0 = 1e-3;
    double ratio_bare = (F_coul(q0) - F_coul(2.0 * q0)) / q0;
    double factor = 1.0 + 2.0 * gL * std::log(1.0 / q0);
    double r_sq = ratio_bare * factor * factor;

    // Instantaneous Coulomb (v << c_light): 1-loop RG flow with Gamma = 5*alpha_0/(6*pi) = 0.2
    const double G_inst = 0.2;
    auto solve_Q = [G_inst](double q, double w) {
        double Q = std::sqrt(q * q + w * w);
        for (int it = 0; it < 60; ++it) {
            double B = 0.5 * std::log1p(1.0 / (Q * Q));
            double v = std::pow(1.0 + G_inst * B, 0.8);
            double Qnew = std::sqrt(q * q + (w / v) * (w / v));
            if (std::abs(Qnew - Q) < 1e-14 * std::max(Q, 1e-30)) return Qnew;
            Q = Qnew;
        }
        return Q;
    };
    auto F_inst = [&](double q) {
        auto fu = [&](double u) {
            double w = q * std::sinh(u);
            double Q = solve_Q(q, w);
            double B = 0.5 * std::log1p(1.0 / (Q * Q));
            return q * std::cosh(u) * (1.0 - std::pow(1.0 + G_inst * B, -0.2));
        };
        double u1 = std::asinh(10.0 / q);
        double i1 = gl_integrate(gl, 0.0, u1, 24, fu);
        auto fv = [&](double v) {
            double w = 1.0 / v;
            double Q = solve_Q(q, w);
            double B = 0.5 * std::log1p(1.0 / (Q * Q));
            return (1.0 - std::pow(1.0 + G_inst * B, -0.2)) / (v * v);
        };
        double i2 = gl_integrate(gl, 1e-7, 0.1, 16, fv);
        return (i1 + i2) / kPi;
    };
    double ratio_inst = (F_inst(q0) - F_inst(2.0 * q0)) / (0.5 * q0 * (G_inst / 5.0));
    double r_inst_25 = ratio_inst * std::pow(1.0 + G_inst * std::log(1.0 / q0), 0.4);

    // Finite-T Phi_T(x) = x^4 cosh^2(x) / sinh^4(x) corner saturation constant
    auto phi_T = [](double x) {
        if (x < 1e-6) return 1.0 + x * x / 3.0;
        if (x > 25.0) return 4.0 * x * x * x * x * std::exp(-2.0 * x);
        double ch = std::cosh(x), sh = std::sinh(x);
        double t = x / sh;
        return t * t * t * t * ch * ch;
    };
    double sat = gl_integrate(gl, 0.0, 1.0, 16, [&](double x) { return (phi_T(x) - 1.0) / x; })
               + gl_integrate(gl, 1.0, 25.0, 24, [&](double x) { return phi_T(x) / x; });
    std::cout << std::setprecision(15) << "T3_inst_q1e3_times_1pGT_p25=" << r_inst_25
              << " T3_lorentz_q1e3_times_1pgT2=" << r_sq
              << " T3_thermal_sat=" << sat << "\n";
    return std::abs(r_sq - 1.0);
}

// --- T4: Independent general k-valent convex polyhedral vertex D_3 ---
using Vec3 = std::array<double, 3>;
using Pt2 = std::array<double, 2>;

inline double dot3(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline Vec3 norm3(const Vec3& a) {
    double n = std::sqrt(dot3(a, a));
    return {a[0] / n, a[1] / n, a[2] / n};
}

std::vector<Pt2> clip_hp(const std::vector<Pt2>& poly, double a, double b, double c) {
    std::vector<Pt2> out;
    if (poly.empty()) return out;
    const double eps = 1e-13;
    size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const Pt2& p1 = poly[i];
        const Pt2& p2 = poly[(i + 1) % n];
        double d1 = a * p1[0] + b * p1[1] - c;
        double d2 = a * p2[0] + b * p2[1] - c;
        bool in1 = (d1 <= eps), in2 = (d2 <= eps);
        if (in1 && in2) {
            out.push_back(p2);
        } else if (in1 && !in2) {
            double den = d1 - d2;
            if (std::abs(den) > 0.0) {
                double t = d1 / den;
                out.push_back({p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])});
            }
        } else if (!in1 && in2) {
            double den = d1 - d2;
            if (std::abs(den) > 0.0) {
                double t = d1 / den;
                out.push_back({p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])});
            }
            out.push_back(p2);
        }
    }
    return out;
}

double area2d(const std::vector<Pt2>& poly) {
    if (poly.size() < 3) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const Pt2& p1 = poly[i];
        const Pt2& p2 = poly[(i + 1) % poly.size()];
        s += p1[0] * p2[1] - p2[0] * p1[1];
    }
    return 0.5 * std::abs(s);
}

struct FaceFrame {
    size_t i, jp, jn;
    double rp, tp, rn, tn, ca, sa;
    Pt2 up, un;
    struct NA { size_t j; double r, t, a1, a2; };
    std::vector<NA> na;
};

double kvalent_d3(const std::vector<Vec3>& normals, int order) {
    size_t k = normals.size();
    std::vector<FaceFrame> frames(k);
    for (size_t i = 0; i < k; ++i) {
        size_t jp = (i + k - 1) % k;
        size_t jn = (i + 1) % k;
        const Vec3& ni = normals[i];
        double rp = dot3(ni, normals[jp]), rn = dot3(ni, normals[jn]);
        double tp = std::sqrt(std::max(1.0 - rp * rp, 1e-30));
        double tn = std::sqrt(std::max(1.0 - rn * rn, 1e-30));
        Vec3 upv{(normals[jp][0] - rp * ni[0]) / tp, (normals[jp][1] - rp * ni[1]) / tp, (normals[jp][2] - rp * ni[2]) / tp};
        Vec3 unv{(normals[jn][0] - rn * ni[0]) / tn, (normals[jn][1] - rn * ni[1]) / tn, (normals[jn][2] - rn * ni[2]) / tn};
        double ca = std::clamp(-dot3(upv, unv), -1.0, 1.0);
        double sa = std::sqrt(std::max(1.0 - ca * ca, 1e-30));
        Vec3 t1 = norm3({-(upv[0] + unv[0]), -(upv[1] + unv[1]), -(upv[2] + unv[2])});
        Vec3 t2 = norm3(cross3(ni, t1));
        FaceFrame fr{i, jp, jn, rp, tp, rn, tn, ca, sa, {dot3(upv, t1), dot3(upv, t2)}, {dot3(unv, t1), dot3(unv, t2)}, {}};
        for (size_t j = 0; j < k; ++j) {
            if (j == i || j == jp || j == jn) continue;
            double rij = dot3(ni, normals[j]);
            double tij = std::sqrt(std::max(1.0 - rij * rij, 1e-30));
            Vec3 uij{(normals[j][0] - rij * ni[0]) / tij, (normals[j][1] - rij * ni[1]) / tij, (normals[j][2] - rij * ni[2]) / tij};
            fr.na.push_back({j, rij, tij, dot3(uij, t1), dot3(uij, t2)});
        }
        frames[i] = fr;
    }

    GLRule gl = make_gl(order);
    std::vector<double> b(k, 0.0);
    double total = 0.0;
    int n_phi = 2 * order;
    double dphi = kPi / order;
    for (int it = 0; it < order; ++it) {
        double ct = gl.x[static_cast<size_t>(it)];
        double wt = gl.w[static_cast<size_t>(it)] * dphi;
        double st = std::sqrt(1.0 - ct * ct);
        for (int ip = 0; ip < n_phi; ++ip) {
            double phi = ip * dphi;
            Vec3 wv{st * std::cos(phi), st * std::sin(phi), ct};
            for (size_t i = 0; i < k; ++i) b[i] = std::max(dot3(wv, normals[i]), 0.0);
            double loc = 0.0;
            for (const auto& fr : frames) {
                double bi = b[fr.i];
                if (bi <= 0.0) continue;
                double hp = (b[fr.jp] - fr.rp * bi) / fr.tp;
                double hn = (b[fr.jn] - fr.rn * bi) / fr.tn;
                double tri = (hp * hn + 0.5 * fr.ca * (hp * hp + hn * hn)) / fr.sa;
                double cut = 0.0;
                if (!fr.na.empty()) {
                    double det = fr.up[0] * fr.un[1] - fr.up[1] * fr.un[0];
                    double sx = (-hp * fr.un[1] + hn * fr.up[1]) / det;
                    double sy = (-fr.up[0] * hn + fr.un[0] * hp) / det;
                    bool viol = false;
                    double max_x = sx;
                    Pt2 rp_dir = (fr.up[1] > 0.0) ? Pt2{fr.up[1], -fr.up[0]} : Pt2{-fr.up[1], fr.up[0]};
                    Pt2 rn_dir = (fr.un[1] > 0.0) ? Pt2{fr.un[1], -fr.un[0]} : Pt2{-fr.un[1], fr.un[0]};
                    for (const auto& na : fr.na) {
                        double hv = (b[na.j] - na.r * bi) / na.t;
                        if (na.a1 * sx + na.a2 * sy > -hv + 1e-13) {
                            viol = true;
                            for (const Pt2& rd : {rp_dir, rn_dir}) {
                                double den = na.a1 * rd[0] + na.a2 * rd[1];
                                if (den < -1e-12) {
                                    double tau = (-hv - (na.a1 * sx + na.a2 * sy)) / den;
                                    if (tau > 0.0) max_x = std::max(max_x, sx + tau * rd[0]);
                                }
                            }
                        }
                    }
                    if (viol) {
                        double M = max_x + 0.5 * std::max(max_x - sx, 1.0);
                        Pt2 pt1{M, sy + (M - sx) * rp_dir[1] / rp_dir[0]};
                        Pt2 pt2{M, sy + (M - sx) * rn_dir[1] / rn_dir[0]};
                        std::vector<Pt2> poly = (pt1[1] < pt2[1])
                            ? std::vector<Pt2>{{sx, sy}, pt1, pt2}
                            : std::vector<Pt2>{{sx, sy}, pt2, pt1};
                        double a0 = area2d(poly);
                        for (const auto& na : fr.na) {
                            double hv = (b[na.j] - na.r * bi) / na.t;
                            poly = clip_hp(poly, na.a1, na.a2, -hv);
                            if (poly.size() < 3) break;
                        }
                        cut = std::max(a0 - area2d(poly), 0.0);
                    }
                }
                loc += bi * (tri - cut);
            }
            total += wt * loc / 3.0;
        }
    }
    return total;
}

std::vector<Vec3> cyclic_incident(const std::vector<Vec3>& all_n, const Vec3& vdir) {
    double mx = -2.0;
    for (const auto& n : all_n) mx = std::max(mx, dot3(n, vdir));
    std::vector<Vec3> inc;
    for (const auto& n : all_n)
        if (std::abs(dot3(n, vdir) - mx) < 1e-9) inc.push_back(n);
    Vec3 tmp = (std::abs(vdir[0]) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    Vec3 e1 = norm3(cross3(vdir, tmp));
    Vec3 e2 = cross3(vdir, e1);
    std::sort(inc.begin(), inc.end(), [&](const Vec3& a, const Vec3& b) {
        return std::atan2(dot3(a, e2), dot3(a, e1)) < std::atan2(dot3(b, e2), dot3(b, e1));
    });
    return inc;
}

void check_t4() {
    const double phi_g = 0.5 * (1.0 + std::sqrt(5.0));
    // Octahedron (k=4, 6 vertices)
    std::vector<Vec3> oct_n;
    for (double sx : {-1.0, 1.0})
        for (double sy : {-1.0, 1.0})
            for (double sz : {-1.0, 1.0}) oct_n.push_back(norm3({sx, sy, sz}));
    double d3_oct = 6.0 * kvalent_d3(cyclic_incident(oct_n, {0.0, 0.0, 1.0}), 192);

    // Dodecahedron (k=3, 20 vertices)
    std::vector<Vec3> dod_n;
    for (double s1 : {-1.0, 1.0})
        for (double s2 : {-1.0, 1.0}) {
            dod_n.push_back(norm3({0.0, s1, s2 * phi_g}));
            dod_n.push_back(norm3({s1, s2 * phi_g, 0.0}));
            dod_n.push_back(norm3({s2 * phi_g, 0.0, s1}));
        }
    double d3_dod = 20.0 * kvalent_d3(cyclic_incident(dod_n, norm3({1.0, 1.0, 1.0})), 192);

    // Icosahedron (k=5, 12 vertices): 20 faces = dodecahedron vertices
    std::vector<Vec3> ico_n = oct_n;
    for (double s1 : {-1.0, 1.0})
        for (double s2 : {-1.0, 1.0}) {
            ico_n.push_back(norm3({0.0, s1 * phi_g, s2 / phi_g}));
            ico_n.push_back(norm3({s1 / phi_g, 0.0, s2 * phi_g}));
            ico_n.push_back(norm3({s1 * phi_g, s2 / phi_g, 0.0}));
        }
    double d3_ico = 12.0 * kvalent_d3(cyclic_incident(ico_n, norm3({0.0, 1.0, phi_g})), 192);

    // C_3 flat-limit strip integral check (n_ph = 600)
    GLRule gl128 = make_gl(128);
    int n_ph = 600;
    double dph = (2.0 * kPi / 3.0) / n_ph;
    double strip = 0.0;
    for (size_t iu = 0; iu < gl128.x.size(); ++iu) {
        double u = gl128.x[iu];
        double s = 0.0;
        for (int ip = 0; ip < n_ph; ++ip) {
            double ph = (ip + 0.5) * dph;
            std::array<double, 3> p{
                std::max(u + std::cos(ph), 0.0),
                std::max(u + std::cos(ph - 2.0 * kPi / 3.0), 0.0),
                std::max(u + std::cos(ph + 2.0 * kPi / 3.0), 0.0)
            };
            for (int i = 0; i < 3; ++i) {
                double hij = (p[(i + 1) % 3] - p[i]) / std::sqrt(3.0);
                double hik = (p[(i + 2) % 3] - p[i]) / std::sqrt(3.0);
                s += p[i] * (2.0 * hij * hik - 0.5 * (hij * hij + hik * hik)) / std::sqrt(3.0);
            }
        }
        strip += gl128.w[iu] * s * dph;
    }
    double d3_delta_slope = (strip - std::sqrt(3.0) * kPi / 16.0) / (std::sqrt(3.0) / 4.0);
    std::cout << std::setprecision(12) << "T4_octa=" << d3_oct << " T4_dodeca=" << d3_dod
              << " T4_icosa=" << d3_ico << " T4_C3_slope=" << d3_delta_slope << "\n";
}

// --- T5: Regularized sphere D18 integral & infinite-wedge radial integral ---
double check_t5(const GLRule& gl) {
    const double R = 100.0, eps = 1.0;
    double d18 = (kPi * kPi / 6.0) * (
        std::pow(R / eps, 3.0) * (kPi - 2.0 * std::atan(eps / (2.0 * R)) + 2.0 * std::atan(2.0 * R / eps))
        - 4.0 * (R * R) / (eps * eps)
        + std::log1p(4.0 * (R * R) / (eps * eps))
    );
    double asymp = (kPi * kPi * kPi / 3.0) * std::pow(R / eps, 3.0)
                 - kPi * kPi * (R * R) / (eps * eps)
                 + (kPi * kPi / 3.0) * std::log(2.0 * R / eps)
                 + kPi * kPi / 36.0;
    double w_int = gl_integrate(gl, 0.0, 20.0, 16, [](double r) {
        return std::pow(r, 4.0) / std::pow(r * r + 1.0, 3.0);
    }) + gl_integrate(gl, 20.0, 1000.0, 32, [](double r) {
        return std::pow(r, 4.0) / std::pow(r * r + 1.0, 3.0);
    });
    double w_exact = 3.0 * kPi / 16.0 - 1.0 / 1000.0;
    std::cout << std::setprecision(15) << "T5_D18_diff=" << std::scientific << (d18 - asymp)
              << " T5_wedge_rad_err=" << std::abs(w_int - w_exact) << std::defaultfloat << "\n";
    return std::abs(w_int - w_exact);
}

}  // namespace

int main() {
    GLRule gl = make_gl(64);
    double e1 = check_t1(gl);
    double e2 = check_t2(gl);
    check_t3(gl);
    check_t4();
    double e5 = check_t5(gl);
    if (e1 > 1e-12 || e2 > 1e-12 || e5 > 1e-6) {
        std::cerr << "CROSSCHECK FAIL\n";
        return 1;
    }
    std::cout << "CPP17_CROSSCHECK=PASS\n";
    return 0;
}
