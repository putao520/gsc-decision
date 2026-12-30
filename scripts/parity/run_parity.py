#!/usr/bin/env python3
"""Run Python-reference golden determinism check and Rust library replay test.

Task 5.1 / REQ-COMPAT-GOLDEN-1 / REQ-COMPAT-ERRORS-2 / REQ-COMPAT-PACK-3.
Pure stdlib wrapper around `generate_golden.py` and `cargo test --jobs 1`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR = REPO_ROOT / "scripts" / "parity" / "generate_golden.py"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help="regenerate golden/cases.json from the reference before replaying",
    )
    parser.add_argument(
        "--jobs",
        default=os.environ.get("CARGO_JOBS", "1"),
        help="cargo --jobs value (default CARGO_JOBS or 1)",
    )
    args = parser.parse_args()

    gen_args = [sys.executable, str(GENERATOR)]
    if not args.update:
        gen_args.append("--check")
    subprocess.run(gen_args, cwd=str(REPO_ROOT), check=True)

    cargo_cmd = [
        "cargo",
        "test",
        "-p",
        "gsc-decision-core",
        "--test",
        "parity_replay",
        "--jobs",
        str(args.jobs),
        "--",
        "--nocapture",
    ]
    env = os.environ.copy()
    env.setdefault("CARGO_JOBS", str(args.jobs))
    completed = subprocess.run(cargo_cmd, cwd=str(REPO_ROOT), env=env, check=False)
    if completed.returncode != 0:
        print(f"cargo parity replay failed with exit code {completed.returncode}", file=sys.stderr)
        return completed.returncode
    print("parity replay OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
