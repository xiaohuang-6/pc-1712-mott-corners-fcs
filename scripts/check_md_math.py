#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check markdown math delimiters, heading hygiene, and leak patterns."""
import os
import re
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python execution (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parent.parent
LEAK_PATTERNS = [
    r"/pscratch/",
    r"/global/homes/",
    r"/home/",
    r"answer_keys",
    r"openphysics\.support",
    r"OPENPHYSICS-BENCH CANARY",
]


def check_md(path):
    txt = path.read_text()
    # Strip fenced code blocks before counting $ delimiters
    stripped = re.sub(r"```.*?```", "", txt, flags=re.S)
    stripped = re.sub(r"`[^`\n]+`", "", stripped)
    # Count $$ and lone $
    dd = stripped.count("$$")
    if dd % 2 != 0:
        raise AssertionError(f"{path.name}: unbalanced $$ count={dd}")
    no_dd = stripped.replace("$$", "")
    # Ignore escaped \$
    no_esc = no_dd.replace(r"\$", "")
    sing = no_esc.count("$")
    if sing % 2 != 0:
        raise AssertionError(f"{path.name}: unbalanced $ count={sing}")
    if re.search(r"> ```math", txt):
        raise AssertionError(f"{path.name}: forbidden '> ```math' block")
    if re.search(r"^[ \t]+### ", txt, flags=re.M):
        raise AssertionError(f"{path.name}: forbidden nested '[ \\t]+### '")
    for pat in LEAK_PATTERNS:
        if re.search(pat, txt):
            raise AssertionError(f"{path.name}: leak pattern matched: {pat}")


def main():
    checked = 0
    for name in ("README.md", "proof.md", "log.md"):
        p = ROOT / name
        if p.exists():
            check_md(p)
            checked += 1
    # Check for leaks across all tracked text files
    leak_hits = 0
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        if p.suffix in {".png", ".jpg", ".pdf", ".pyc"} or p.name == "crosscheck":
            continue
        if p.name == "check_md_math.py":
            continue
        txt = p.read_text(errors="ignore")
        for pat in LEAK_PATTERNS:
            if re.search(pat, txt):
                sys.stderr.write(f"LEAK HIT in {p.relative_to(ROOT)}: {pat}\n")
                leak_hits += 1
    if leak_hits:
        sys.exit(1)
    print(f"MD_MATH_AND_LEAK_CHECK PASS: {checked} markdown files, LEAK_HITS=0")


if __name__ == "__main__":
    main()
