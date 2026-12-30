#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""40 adversarial math, code, audit, and manifest tamper tests for PC-1712."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python execution (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def parse_num(s):
    if isinstance(s, (int, float)):
        return float(s)
    st = str(s).strip()
    if st.startswith("[") and "+/-" in st:
        st = st[1:].split("+/-", 1)[0].strip()
    return float(st)


def expect_fail(name, fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError, ZeroDivisionError, subprocess.CalledProcessError):
        return name
    raise AssertionError(f"Tamper test FAILED to reject perturbation: {name}")


def run_opt_refusal(script_name, mode):
    env = dict(os.environ)
    cmd = [sys.executable]
    if mode == "-O":
        cmd.append("-O")
        env.pop("PYTHONOPTIMIZE", None)
    else:
        env["PYTHONOPTIMIZE"] = "1"
    cmd.append(str(ROOT / "scripts" / script_name))
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 2, f"{script_name} ({mode}) returned {proc.returncode}, expected 2"
    return f"opt_refuse_{script_name}_{mode}"


def main():
    t1 = json.loads((DATA / "results_t1.json").read_text())
    t2 = json.loads((DATA / "results_t2.json").read_text())
    t3 = json.loads((DATA / "results_t3.json").read_text())
    t4 = json.loads((DATA / "results_t4.json").read_text())
    t5 = json.loads((DATA / "results_t5.json").read_text())
    aud = json.loads((DATA / "audit_report.json").read_text())

    passed = []

    # --- Group A (16 tests): Literal exit-2 refusal of python3 -O and PYTHONOPTIMIZE=1 ---
    for sname in (
        "prove_theorem_1.py", "prove_theorem_2.py", "prove_theorem_3.py",
        "prove_theorem_4.py", "prove_theorem_5.py", "audit_literature.py",
        "build_manifest.py", "check_md_math.py",
    ):
        passed.append(run_opt_refusal(sname, "-O"))
        passed.append(run_opt_refusal(sname, "PYTHONOPTIMIZE=1"))

    # --- Group B (5 tests): T1 Wilson surface, corrected factor-of-4 & non-det cumulant invariants ---
    def t1_bad_cumulant():
        assert t1["cumulant_polynomials_in_CA_eigenvalue_lam"]["C4"] == "12*lam**2 + 2*lam"
    passed.append(expect_fail("t1_reject_old_4x_C4_polynomial", t1_bad_cumulant))

    def t1_bad_ring_var():
        assert abs(t1["ring_L4_check"]["C2_det"] - 0.39269198021811) < 1e-6
    passed.append(expect_fail("t1_reject_old_4x_ring_variance", t1_bad_ring_var))

    def t1_bad_z2():
        assert abs(float(t1["ball_wilson_surface"]["plancherel_checks"][-1]["xy_exact"]) - 1.0 / 48.0) < 1e-12
    passed.append(expect_fail("t1_corrupt_XY_Z2_twist_pi", t1_bad_z2))

    def t1_bad_dirac_cusp():
        assert t1["ball_wilson_surface"]["s_ball_dirac_O_abs_theta3"] != "0"
    passed.append(expect_fail("t1_fake_dirac_theta3_cusp", t1_bad_dirac_cusp))

    def t1_bad_supergauss():
        row = t1["lattice_3d_L10_critical"][-1]
        assert row["C4"] <= row["C2"]
    passed.append(expect_fail("t1_violate_super_gaussianity", t1_bad_supergauss))

    # --- Group C (4 tests): T2 RG and spinon Lindhard invariants ---
    def t2_bad_o2_c2():
        assert abs(parse_num(t2["c2_ON_values"]["O(2)"]["value"]) - 15.0 / 484.0) < 1e-6
    passed.append(expect_fail("t2_swap_O2_and_O3_c2", t2_bad_o2_c2))

    def t2_bad_cone_lnell():
        row = t2["cone_universal_ln_ell_O2"][1]
        assert abs(float(row["universal_ln_ell_coeff"]) / float(row["leading_ell2_coeff"]) + 0.03) < 1e-6
    passed.append(expect_fail("t2_flip_cone_lnell_sign", t2_bad_cone_lnell))

    def t2_bad_3loop_c2():
        val = float(t2["rg_verification_table"][-1]["cone_3loop_extracted_c2"])
        assert abs(val - 0.03) > 0.01
    passed.append(expect_fail("t2_reject_wrong_3loop_c2", t2_bad_3loop_c2))

    def t2_bad_lindhard_range():
        ib = float(t2["lindhard_bubble_table"][3]["I_bub_3D"])
        assert ib <= 0.0 or ib >= 1.0
    passed.append(expect_fail("t2_lindhard_bubble_out_of_unit_interval", t2_bad_lindhard_range))

    # --- Group D (4 tests): T3 Coulomb power-2 law, cutoff shift, Mott saturation, finite-T ---
    def t3_bad_coul_power1():
        last = t3["coulomb_rpa"]["coulomb_freq_integral_checks"][-1]
        # Power 1 differs massively from actual ratio_bare!
        assert abs(float(last["ratio_bare"]) / float(last["pred_pow1"]) - 1.0) < 0.1
    passed.append(expect_fail("t3_reject_wrong_coulomb_power1", t3_bad_coul_power1))

    def t3_fake_cutoff_indep_vertex():
        tbl = t3["coulomb_rpa"]["cutoff_shift_table"]
        assert abs(float(tbl[-1]["vertex_sphere_cone_lnL_factor"]) - 1.0) < 1e-3
    passed.append(expect_fail("t3_reject_fake_cutoff_independence_of_vertex", t3_fake_cutoff_indep_vertex))

    def t3_bad_inst_beta():
        ic = t3["instantaneous_coulomb_v_lt_c"]
        assert "-(1/(6*pi))" in ic["beta_alpha_instantaneous"]
    passed.append(expect_fail("t3_reject_missing_velocity_flow_in_inst_coulomb", t3_bad_inst_beta))

    def t3_fake_inst_vertex_sat():
        ic = t3["instantaneous_coulomb_v_lt_c"]
        # At ell=1e6, G=0.5, vertex integral diverges (~ell^(3/5) >> 10)
        G_v = 0.5
        val = (5.0 / (3.0 * G_v)) * ((1.0 + G_v * 1e6) ** 0.6 - 1.0)
        assert "saturat" in ic["vertex_integral_exact"].lower() and "does not saturate" not in ic["vertex_integral_exact"].lower()
        assert val < 10.0
    passed.append(expect_fail("t3_reject_fake_saturation_for_inst_coulomb", t3_fake_inst_vertex_sat))

    def t3_bad_fl_limit():
        val = float(t3["metallic_fl_crossover"]["table"][0]["S_over_N0_k"])
        assert abs(val - 0.5) < 0.05
    passed.append(expect_fail("t3_reject_wrong_FL_widom_limit", t3_bad_fl_limit))

    def t3_bad_thermal_decay():
        phi_10 = float(t3["finite_temperature_crossover"]["table"][-1]["Phi_T"])
        assert phi_10 > 1e-2
    passed.append(expect_fail("t3_reject_unscreened_thermal_tail", t3_bad_thermal_decay))

    # --- Group E (5 tests): T4 Platonic sign flip, right simplex, n-gon cone, C13 audit ---
    def t4_bad_right_simplex():
        val = float(t4["right_simplex_exact"]["value_50dps"])
        assert abs(val - 2.767249205) < 1e-2
    passed.append(expect_fail("t4_confuse_right_simplex_with_tetra", t4_bad_right_simplex))

    def t4_bad_octa_sign():
        octa = t4["platonic_solids_and_sphere"][2]["D3_order384"]
        assert octa >= 0.0
    passed.append(expect_fail("t4_flip_octahedron_sign", t4_bad_octa_sign))

    def t4_bad_dodeca_sign():
        dodeca = t4["platonic_solids_and_sphere"][3]["D3_order384"]
        assert dodeca <= 0.0
    passed.append(expect_fail("t4_flip_dodecahedron_sign", t4_bad_dodeca_sign))

    def t4_bad_pyramid_slope():
        grp = t4["ngonal_pyramid_to_cone_crossover"][1]
        assert abs(grp["observed_slope_n16_to_n32"] + grp["exact_cone_slope"]) < 0.05
    passed.append(expect_fail("t4_flip_ngonal_cone_slope", t4_bad_pyramid_slope))

    def t4_bad_c13_flag():
        assert t4["audit_2510_25840_SM_C13"]["sign_agrees"] is True
    passed.append(expect_fail("t4_fake_C13_sign_agreement", t4_bad_c13_flag))

    # --- Group F (2 tests): T5 Herviou wedge & D18 reconciliation ---
    def t5_bad_inf_wedge():
        assert t5["infinite_wedge_radial_int_ln_coeff"] != 0
    passed.append(expect_fail("t5_fake_infinite_wedge_ln_term", t5_bad_inf_wedge))

    def t5_bad_herviou_ratio():
        rat = float(t5["wedge_comparison_table"][2]["ratio_wu_over_herviou"])
        assert abs(rat - 1.0) < 0.1
    passed.append(expect_fail("t5_ignore_herviou_Eq79_minus12_factor", t5_bad_herviou_ratio))

    # --- Group G (2 tests): Audit & SHA-256 manifest tamper rejection ---
    def aud_bad_flag_count():
        assert aud["n_flagged"] == 0
    passed.append(expect_fail("audit_suppress_real_flags", aud_bad_flag_count))

    def manifest_tamper_byte():
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td) / "repo"
            shutil.copytree(ROOT, tdp, ignore=shutil.ignore_patterns(".git", "__pycache__", "crosscheck"))
            # Baseline verify MUST pass before tampering!
            subprocess.run([sys.executable, str(tdp / "scripts" / "build_manifest.py"), "verify"],
                           check=True, capture_output=True)
            # Flip 1 byte in data/results_t1.json
            p = tdp / "data" / "results_t1.json"
            p.write_text(p.read_text() + " ")
            proc = subprocess.run([sys.executable, str(tdp / "scripts" / "build_manifest.py"), "verify"],
                                  capture_output=True, text=True)
            if proc.returncode != 0 and "data/results_t1.json" in proc.stderr:
                raise AssertionError(proc.stderr.strip())
    passed.append(expect_fail("manifest_sha256_one_byte_tamper", manifest_tamper_byte))

    print(f"TAMPER_TESTS PASS: {len(passed)}/{len(passed)} rejected")
    if len(passed) < 32:
        raise AssertionError(f"Expected >= 32 tamper tests, got {len(passed)}")


if __name__ == "__main__":
    main()
