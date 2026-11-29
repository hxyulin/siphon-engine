#!/usr/bin/env bash
# Sync this workspace to a Linux CUDA host and run a command there in the pixi environment.
# Safe when the remote login shell is fish or lacks ~/.pixi/bin on non-interactive PATH.
#
# usage: scripts/remote.sh [--no-sync] [--lock <lockfile>] <ssh-host> <remote-dir> <command...>
# example: scripts/remote.sh gpu-box dev/siphon cargo test -p siphon-cuda -- --test-threads=1
# example: scripts/remote.sh --lock /tmp/gpu.lock gpu-box dev/siphon target/release/bench "$MODEL"
set -euo pipefail

sync=1
lockfile=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-sync)
            sync=0
            shift
            ;;
        --lock)
            lockfile=${2:?--lock requires a path}
            shift 2
            ;;
        -h|--help)
            sed -n '2,8p' "$0"
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "unknown option: $1" >&2
            sed -n '2,8p' "$0" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [ $# -lt 3 ]; then
    sed -n '2,8p' "$0" >&2
    exit 2
fi
host=$1 dir=$2
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)

if [ "$sync" -eq 1 ]; then
    rsync -az --delete \
        --exclude /target --exclude /target-sm89 --exclude /target-c0 --exclude .pixi --exclude /.git \
        --exclude /reference/.venv --exclude /reference/out --exclude /quickbench/.venv \
        --exclude /experiments --exclude /releases --exclude /.claude \
        "$root/" "$host:$dir/"
fi

# The copy holds no .git, so the build reads the commit from here.
commit=$(git -C "$root" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
if [ -n "$(git -C "$root" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    commit=$commit-dirty
fi

# Forward relevant build/test env vars if set locally.
env_exports="export SIPHON_COMMIT=$(printf %q "$commit")"
for var in SIPHON_CUDA_ARCH SIPHON_CLUSTER16 SIPHON_FAST_MATH SIPHON_MODEL SIPHON_DFLASH SIPHON_CAPTURE \
           SIPHON_CAPTURES SIPHON_TAPS SIPHON_NO_MEGAKERNEL SIPHON_KV_POOL_GIB \
           SIPHON_EXACT_BATCH_ATTN CARGO_TARGET_DIR RUSTFLAGS; do
    if [ -n "${!var+x}" ]; then
        env_exports="$env_exports; export $var=$(printf %q "${!var}")"
    fi
done

quoted_cmd=$(printf '%q ' "$@")
quoted_dir=$(printf %q "$dir")
if [ -n "$lockfile" ]; then
    exec_line="exec flock $(printf %q "$lockfile") pixi run $quoted_cmd"
else
    exec_line="exec pixi run $quoted_cmd"
fi

# Run via `bash -s` so remote fish/zsh login shells never misparse bash syntax.
ssh -o BatchMode=yes "$host" 'bash -s' <<EOF
set -euo pipefail
export PATH="\$HOME/.pixi/bin:\$HOME/.cargo/bin:\$PATH"
$env_exports
cd $quoted_dir
$exec_line
EOF
