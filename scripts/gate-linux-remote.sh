#!/usr/bin/env bash
# Run from a PCAlina worktree: bash scripts/gate-linux-remote.sh [commit]
# Send only committed sources. Keep the report and per-step logs in local tmp/.
set -euo pipefail

if [[ $# -gt 1 || ${1:-} == -* ]]; then
    echo "usage: bash scripts/gate-linux-remote.sh [commit]"
    [[ $# == 1 && $1 == --help ]] && exit 0
    exit 2
fi
cd "$(git rev-parse --show-toplevel)"
commit=$(git rev-parse --verify "${1:-HEAD}^{commit}")
common_dir=$(git rev-parse --path-format=absolute --git-common-dir)
helpers="$(dirname "$common_dir")/.dev/ssh"
ssh_athlon() { bash "$helpers/athlon.sh" "$1"; }
for helper in athlon.sh athlon-cp.sh; do
    [[ -f "$helpers/$helper" ]] || { echo "missing $helpers/$helper" >&2; exit 2; }
done

mkdir -p tmp
out=$(mktemp -d tmp/gate-linux-remote.XXXXXXXX)
echo "Athlon gate: $commit; local logs: $out"
archive="$out/tree.tar.gz"
reserved=0

cleanup() {
    local rc=$?
    rm -f -- "$archive"
    if [ "$reserved" = 1 ]; then
        ssh_athlon 'cd ~/lavx-scratch/gate && flock -x -w 60 . nice -n 19 rm -rf -- ~/lavx-scratch/gate' || rc=1
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
git archive --format=tar.gz -o "$archive" "$commit"

# Atomically reserve the tree. The directory lock also protects a remote
# process still exiting after the local SSH session is interrupted.
ssh_athlon 'umask 077; mkdir -p ~/lavx-scratch && mkdir ~/lavx-scratch/gate'
reserved=1
bash "$helpers/athlon-cp.sh" "$archive" lavx-scratch/gate/tree.tar.gz
rc=0
ssh_athlon "export GATE_SOURCE_COMMIT=$commit
"'set -eu
    cd ~/lavx-scratch/gate
    exec 9<.
    flock -x -n 9
    nice -n 19 tar -xzf tree.tar.gz
    rm tree.tar.gz
    mkdir -p tmp/cache
    export CC=gcc CXX=g++ TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp/cache" PYTHON=python3
    export GATE_BUILD_TIMEOUT=7200 GATE_TEST_TIMEOUT=180
    gcc --version | head -1
    qemu-x86_64 --version | head -1
    exec nice -n 19 bash scripts/gate.sh --athlon --jobs 2' | tee "$out/gate.log" || rc=$?

# Retrieve diagnostics on build, scan and test failures before releasing the reservation.
ssh_athlon 'cd ~/lavx-scratch/gate && nice -n 19 tar -czf - tmp/gate' | tar -xz -C "$out" --strip-components=2 || rc=1
exit "$rc"
