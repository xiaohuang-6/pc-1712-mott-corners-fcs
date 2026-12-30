#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build or verify SHA-256 manifest.json for the PC-1712 repository."""
import hashlib
import json
import os
import sys
from pathlib import Path

if not __debug__ or sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python execution (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "manifest.json"
EXCLUDE = {"manifest.json", ".git", "__pycache__"}


def iter_files():
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDE for part in rel.parts):
            continue
        if p.suffix in {".pyc", ".pyo"}:
            continue
        if p.name == "crosscheck" and rel.parts[0] == "cpp":
            continue
        yield rel, p


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    entries = {rel.as_posix(): sha256_file(p) for rel, p in iter_files()}
    if mode == "build":
        MANIFEST.write_text(json.dumps({"files": entries, "count": len(entries)}, indent=2, sort_keys=True) + "\n")
        print(f"MANIFEST BUILT: {len(entries)} files")
    elif mode == "verify":
        data = json.loads(MANIFEST.read_text())
        expected = data["files"]
        missing = sorted(set(expected) - set(entries))
        extra = sorted(set(entries) - set(expected))
        changed = sorted(k for k in set(expected) & set(entries) if expected[k] != entries[k])
        if missing or extra or changed:
            sys.stderr.write(f"MANIFEST FAIL: missing={missing} extra={extra} changed={changed}\n")
            sys.exit(1)
        print(f"MANIFEST PASS: {len(entries)} files verified")
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
