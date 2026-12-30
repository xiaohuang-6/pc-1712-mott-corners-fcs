#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== [1/8] Refuse optimized Python (-O / PYTHONOPTIMIZE=1) ==="
check_refuse() {
  local rc=0
  "$@" >/dev/null 2>&1 || rc=$?
  if [[ "$rc" -ne 2 ]]; then
    echo "FAIL: expected exit 2 for '$*', got $rc" >&2
    exit 1
  fi
}
check_refuse python3 -O scripts/prove_theorem_1.py
check_refuse env PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_1.py

echo "=== [2/8] Run Theorems 1-5 (certified SymPy + Arb + mpmath + NumPy/SciPy) ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py

echo "=== [3/8] Run dynamic primary-source literature audit ==="
python3 -B scripts/audit_literature.py

echo "=== [4/8] Compile & run zero-warning ISO C++17 cross-check ==="
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck -lm
./cpp/crosscheck
rm -f cpp/crosscheck

echo "=== [5/8] Generate PNG figures ==="
python3 -B scripts/make_figures.py

echo "=== [6/8] Verify SHA-256 manifest ==="
python3 -B scripts/build_manifest.py verify

echo "=== [7/8] Run 40 adversarial tamper tests ==="
python3 -B scripts/tamper_tests.py

echo "=== [8/8] Markdown math, hygiene, PYC_COUNT, and LEAK_HITS ==="
python3 -B scripts/check_md_math.py
PYC_COUNT="$(find "$ROOT" -name '*.pyc' -o -name '*.pyo' | wc -l | tr -d ' ')"
echo "PYC_COUNT=${PYC_COUNT}"
if [[ "$PYC_COUNT" -ne 0 ]]; then
  echo "FAIL: PYC_COUNT=${PYC_COUNT}" >&2
  exit 1
fi
echo "VERIFY_SH=PASS"
