#!/usr/bin/env bash
# Wave-end / CI verification script for gsc-decision (task 1.2, REQ-LIB-EMBED-1).
# Usage:
#   scripts/ci/verify.sh                 # full verification including criterion bench gate
#   scripts/ci/verify.sh --skip-bench    # skip criterion run + baseline gate while debugging
# Environment:
#   CARGO_HOME     optional Cargo cache directory (passed through when set)
#   CARGO_JOBS     Cargo parallelism for clippy (default: 1)
#   BENCH_GATE     set to 1 to explicitly request the benchmark gate (default on)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

export RUSTC_WRAPPER=
export CARGO_BUILD_RUSTC_WRAPPER=
if [[ -n "${CARGO_HOME:-}" ]]; then
    export CARGO_HOME
fi
export CARGO_JOBS="${CARGO_JOBS:-1}"

CONSUMER_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"

SKIP_BENCH=0
for arg in "$@"; do
    case "$arg" in
        --skip-bench)
            SKIP_BENCH=1
            ;;
        -h|--help)
            sed -n '2,11p' "${BASH_SOURCE[0]}"
            exit 0
            ;;
        *)
            echo "verify.sh: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

run_step() {
    local label="$1"
    shift
    echo
    echo "=== [verify] $label ==="
    "$@"
}

run_step "1/14 derivation chain check" python3 scripts/check_derivation.py

run_step "2/14 test coverage map check" python3 scripts/check_test_coverage.py

echo
echo "=== [verify] 3/14 openspec validate rust-high-perf-decision-engine ==="
if ! command -v openspec >/dev/null 2>&1; then
    echo "ERROR: 'openspec' CLI not found in PATH; cannot validate rust-high-perf-decision-engine." >&2
    exit 1
fi
openspec validate rust-high-perf-decision-engine

run_step "4/14 cargo fmt --all --check" cargo fmt --all --check

run_step "5/14 clippy workspace all-features" \
    cargo clippy --workspace --all-targets --all-features --jobs "$CARGO_JOBS" -- -D warnings
run_step "6/14 clippy core default features" \
    cargo clippy -p gsc-decision-core --all-targets --jobs "$CARGO_JOBS" -- -D warnings

run_step "7/14 default feature dependency tree contract" \
    python3 -c '
import subprocess, sys

proc = subprocess.run(
    ["cargo", "tree", "-p", "gsc-decision-core", "-e", "normal", "--edges", "normal", "--prefix", "none"],
    capture_output=True, text=True,
)
if proc.returncode != 0:
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)

forbidden_exact = {"axum", "cudarc", "cutile", "hiprc", "mlx", "reqwest"}
forbidden_families = ("hyper", "tokio")
bad_lines = []
for raw in proc.stdout.splitlines():
    parts = raw.strip().split()
    if not parts:
        continue
    pkg = parts[0].split("@", 1)[0]
    if pkg in forbidden_exact or any(pkg == fam or pkg.startswith(fam + "-") for fam in forbidden_families):
        bad_lines.append((pkg, raw))

if bad_lines:
    print("ERROR: forbidden crates in default normal dependency tree of gsc-decision-core:", file=sys.stderr)
    for pkg, raw in bad_lines:
        print(f"  {pkg}: {raw}", file=sys.stderr)
    sys.exit(1)
print("default normal dependency tree OK (no axum/hyper/cudarc/cutile/hiprc/mlx/tokio/reqwest)")
'

run_step "8/14 cargo test workspace all-targets all-features" \
    cargo test --workspace --all-targets --all-features --jobs 1
run_step "9/14 cargo test workspace lib default features" \
    cargo test --workspace --lib --jobs 1

run_step "10/14 external consumer embed-consumer tests" \
    env CARGO_TARGET_DIR="$CONSUMER_TARGET_DIR" \
    cargo test --manifest-path tests-consumer/embed-consumer/Cargo.toml --jobs 1
run_step "11/14 external consumer backend-matrix tests" \
    env CARGO_TARGET_DIR="$CONSUMER_TARGET_DIR" \
    cargo test --manifest-path tests-consumer/backend-matrix/Cargo.toml --jobs 1

run_step "12/14 Python golden parity replay" python3 scripts/parity/run_parity.py

if [[ "$SKIP_BENCH" -eq 1 ]]; then
    echo
    echo "=== [verify] 13-14/14 benchmark steps SKIPPED via --skip-bench ==="
else
    run_step "13/14 criterion benchmarks" cargo bench --workspace --jobs 1
    run_step "14/14 benchmark regression gate" python3 scripts/ci/check_bench_regression.py
fi

echo
echo "=== [verify] ALL VERIFICATION STEPS PASSED ==="
