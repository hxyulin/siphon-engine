#!/usr/bin/env bash
# Sync this workspace to a Linux CUDA host and run a command there in the pixi environment.
# Safe when the remote login shell is fish or lacks ~/.pixi/bin on non-interactive PATH.
#
# usage: scripts/remote.sh [--checkout | --no-sync] [--lock <lockfile>] <ssh-host> <remote-dir> <command...>
# --checkout runs in an existing remote Git worktree without syncing local files.
# example: scripts/remote.sh gpu-box dev/siphon cargo test -p siphon-cuda -- --test-threads=1
# example: scripts/remote.sh --lock /tmp/gpu.lock gpu-box dev/siphon target/release/bench "$MODEL"
set -euo pipefail

mode=sync
lockfile=""
while [ $# -gt 0 ]; do
    case "$1" in
        --checkout|--no-sync)
            if [ "$mode" != sync ]; then
                echo "use only one of --checkout and --no-sync" >&2
                exit 2
            fi
            mode=${1#--}
            shift
            ;;
        --lock)
            lockfile=${2:?--lock requires a path}
            shift 2
            ;;
        -h|--help)
            sed -n '2,9p' "$0"
            exit 0
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "unknown option: $1" >&2
            sed -n '2,9p' "$0" >&2
            exit 2
            ;;
        *)
            break
            ;;
    esac
done

if [ $# -lt 3 ]; then
    sed -n '2,9p' "$0" >&2
    exit 2
fi
host=$1 dir=$2
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
quoted_dir=$(printf '%q' "$dir")

if [ "$mode" = sync ]; then
    # Interpolate the quoted local argument. Escaped expressions run on the host.
    # shellcheck disable=SC2087
    ssh -o BatchMode=yes "$host" 'bash -s' <<EOF
set -euo pipefail
dir=$quoted_dir
probe=\$dir
while [ ! -d "\$probe" ]; do
    probe=\$(dirname -- "\$probe")
done
if [ -e "\$dir/.git" ] || [ -L "\$dir/.git" ] ||
    git -C "\$probe" rev-parse --git-dir >/dev/null 2>&1; then
    echo "refusing to sync into a Git checkout: \$dir (use --checkout)" >&2
    exit 2
fi
EOF
    rsync -az --delete \
        --exclude /target --exclude /target-sm89 --exclude /target-c0 --exclude .pixi --exclude /.git \
        --exclude /reference/.venv --exclude /reference/out --exclude /quickbench/.venv \
        --exclude /experiments --exclude /releases --exclude /.claude \
        "$root/" "$host:$dir/"
fi

# A mirror has no Git metadata. A real checkout gets its build identity remotely.
env_exports=""
if [ "$mode" != checkout ]; then
    commit=$(git -C "$root" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
    if [ -n "$(git -C "$root" status --porcelain 2>/dev/null)" ]; then
        commit=$commit-dirty
    fi
    env_exports="export SIPHON_COMMIT=$(printf %q "$commit")"
fi

# Forward relevant build/test env vars if set locally.
for var in SIPHON_CUDA_ARCH SIPHON_CLUSTER16 SIPHON_FAST_MATH SIPHON_MODEL SIPHON_DFLASH SIPHON_CAPTURE \
           SIPHON_CAPTURES SIPHON_TAPS SIPHON_NO_MEGAKERNEL SIPHON_KV_POOL_GIB \
           SIPHON_EXACT_BATCH_ATTN CARGO_TARGET_DIR RUSTFLAGS; do
    if [ -n "${!var+x}" ]; then
        env_exports="${env_exports:+$env_exports; }export $var=$(printf %q "${!var}")"
    fi
done

quoted_cmd=$(printf '%q ' "$@")
if [ -n "$lockfile" ]; then
    exec_line="exec flock $(printf %q "$lockfile") pixi run $quoted_cmd"
else
    exec_line="exec pixi run $quoted_cmd"
fi

# Run via `bash -s` so remote fish/zsh login shells never misparse bash syntax.
# shellcheck disable=SC2087
ssh -o BatchMode=yes "$host" 'bash -s' <<EOF
set -euo pipefail
export PATH="\$HOME/.pixi/bin:\$HOME/.cargo/bin:\$PATH"
$env_exports
cd $quoted_dir
if [ "$mode" = checkout ]; then
    if [ ! -f .git ] && [ ! -d .git ]; then
        printf '%s\n' "--checkout requires the root of a remote Git worktree: \$PWD" >&2
        exit 2
    fi
    commit=\$(git rev-parse --short=12 HEAD)
    if [ -n "\$(git status --porcelain)" ]; then
        commit=\$commit-dirty
    fi
    export SIPHON_COMMIT=\$commit
fi
$exec_line
EOF
