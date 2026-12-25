#!/usr/bin/env bash
# Bump `laminar-core` and `laminar-runtime` git `rev` pins in workspace `Cargo.toml`,
# update `Cargo.lock`, and run `cargo check --workspace --all-targets`.
#
# Usage:
#   scripts/bump-laminar.sh [rev]
#
# If `[rev]` is omitted, reads `git -C "${LAMINAR_DIR:-../laminar}" rev-parse HEAD`.
set -euo pipefail

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,8p' "$0"
    exit 0
fi

root=$(cd "$(dirname "$0")/.." && pwd)
if [ $# -ge 1 ]; then
    new_rev=$1
else
    raw_laminar="${LAMINAR_DIR:-$root/../laminar}"
    case "$raw_laminar" in
        /*) laminar_dir="$raw_laminar" ;;
        *) laminar_dir="$root/$raw_laminar" ;;
    esac
    new_rev=$(git -C "$laminar_dir" rev-parse HEAD)
fi

if ! [[ "$new_rev" =~ ^[0-9a-fA-F]{7,40}$ ]]; then
    echo "invalid laminar git rev: $new_rev" >&2
    exit 2
fi

cargo_toml="$root/Cargo.toml"
old_rev=$(grep -E '^laminar-core\s*=' "$cargo_toml" | sed -E 's/.*rev = "([^"]+)".*/\1/' || true)
echo "[bump-laminar] Cargo.toml rev: ${old_rev:-unknown} -> $new_rev"

tmp_toml="${cargo_toml}.tmp.$$"
awk -v rev="$new_rev" '
    /^laminar-(core|runtime)[[:space:]]*=/ {
        sub(/rev = "[0-9a-fA-F]+"/, "rev = \"" rev "\"")
    }
    { print }
' "$cargo_toml" > "$tmp_toml"
mv -f "$tmp_toml" "$cargo_toml"

updated_count=$(grep -cE "^laminar-(core|runtime)[[:space:]]*=.*rev = \"${new_rev}\"" "$cargo_toml" || true)
if [ "$updated_count" -ne 2 ]; then
    echo "expected 2 updated laminar dependency lines in $cargo_toml, found $updated_count" >&2
    exit 1
fi

cd "$root"
echo "[bump-laminar] updating Cargo.lock ..."
cargo update -p laminar-core -p laminar-runtime

echo "[bump-laminar] verifying workspace build ..."
cargo check --workspace --all-targets
echo "[bump-laminar] done ($new_rev)"
