#!/usr/bin/env bash
# Run Cargo/mbx with local `laminar-core` and `laminar-runtime` path patches automatically
# applied, restoring `Cargo.lock` on exit if it was clean before invocation.
#
# Usage:
#   scripts/dev-cargo.sh <cargo-subcommand> [args...]
#
# Examples:
#   scripts/dev-cargo.sh check --workspace --all-targets
#   scripts/dev-cargo.sh test --release -p siphon-runtime --test e2e_simulator -- --test-threads=1
#
# Environment overrides:
#   LAMINAR_DIR=../laminar   Path to local laminar checkout (relative to repo root or absolute)
set -euo pipefail

if [ $# -lt 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
    sed -n '2,13p' "$0"
    exit $([ $# -lt 1 ] && echo 2 || echo 0)
fi

root=$(cd "$(dirname "$0")/.." && pwd)
raw_laminar="${LAMINAR_DIR:-$root/../laminar}"
case "$raw_laminar" in
    /*) laminar_dir="$raw_laminar" ;;
    *) laminar_dir="$root/$raw_laminar" ;;
esac

if [ ! -d "$laminar_dir/crates/laminar-core" ] || [ ! -d "$laminar_dir/crates/laminar-runtime" ]; then
    echo "local laminar checkout not found at: $laminar_dir" >&2
    exit 1
fi
laminar_dir=$(cd "$laminar_dir" && pwd)

if [ -x "$HOME/.cargo/bin/mbx" ]; then
    cargo_bin="$HOME/.cargo/bin/mbx"
elif command -v mbx >/dev/null 2>&1; then
    cargo_bin=$(command -v mbx)
else
    cargo_bin="cargo"
fi

lock_was_clean=0
if git -C "$root" rev-parse --git-dir >/dev/null 2>&1 \
    && [ -f "$root/Cargo.lock" ] \
    && git -C "$root" diff --quiet -- Cargo.lock 2>/dev/null; then
    lock_was_clean=1
fi

restore_lock() {
    if [ "$lock_was_clean" -eq 1 ]; then
        git -C "$root" checkout -- Cargo.lock 2>/dev/null || true
    fi
}
trap restore_lock EXIT

subcmd=$1
shift

exec_status=0
(
    cd "$root"
    "$cargo_bin" "$subcmd" \
        --config "patch.\"https://github.com/hxyulin/laminar.git\".laminar-core.path=\"$laminar_dir/crates/laminar-core\"" \
        --config "patch.\"https://github.com/hxyulin/laminar.git\".laminar-runtime.path=\"$laminar_dir/crates/laminar-runtime\"" \
        "$@"
) || exec_status=$?

exit "$exec_status"
