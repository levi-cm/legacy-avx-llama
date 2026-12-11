#!/usr/bin/env bash
# lane-cleanup.sh - free disk: delete build outputs of lane worktrees whose PR is merged or closed (PCAlina, orchestrator).
#
#   scripts/lane-cleanup.sh [--dry-run] [--root DIR]
#
# A lane worktree (T3 delegated task, default root C:/Users/alina/.t3/worktrees/legacy-avx-llama/t3-*) keeps its own
# .dev/build-* (~0.5 GB) and tmp/ (gate logs, models) after the lane finishes. ~80 of them filled C: on 2026-12-11.
# This deletes ONLY `.dev/build-*` and `tmp/` of a worktree when its branch has a merged or closed PR on origin, or the
# branch's commits are already on origin/main. Sources, git state and the worktree itself are never touched.
# Worktrees with a process still running inside them are skipped.

set -u
ROOT=C:/Users/alina/.t3/worktrees/legacy-avx-llama
DRY=0
while [ $# -gt 0 ]; do
    case $1 in
        --dry-run) DRY=1 ;;
        --root) ROOT=$2; shift ;;
        *) echo "usage: $0 [--dry-run] [--root DIR]"; exit 2 ;;
    esac
    shift
done
REPO=$(cd "$(dirname "$0")/.." && pwd)
git -C "$REPO" fetch -q origin 2>/dev/null

# branch -> PR state (MERGED / CLOSED / OPEN) for all task branches, one REST call per page
declare -A STATE
page=1
while :; do
    rows=$(gh api "repos/levi-cm/legacy-avx-llama/pulls?state=all&per_page=100&page=$page" \
        --jq '.[] | "\(.head.ref) \(if .merged_at then "MERGED" else (.state|ascii_upcase) end)"' 2>/dev/null) || break
    [ -n "$rows" ] || break
    while read -r ref st; do
        # keep OPEN if any PR of the branch is still open
        [ "${STATE[$ref]:-}" = OPEN ] || STATE[$ref]=$st
    done <<< "$rows"
    page=$((page + 1))
done

# worktrees with live processes (Windows: match the command line)
busy=""
if command -v powershell >/dev/null 2>&1; then
    busy=$(powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -like '*worktrees*legacy-avx-llama*' -and \$_.Name -notin @('powershell.exe','bash.exe') } | ForEach-Object { \$_.CommandLine }" 2>/dev/null)
fi

freed=0; n=0
for w in "$ROOT"/t3-*; do
    [ -d "$w" ] || continue
    id=$(basename "$w")
    b=$(git -C "$w" branch --show-current 2>/dev/null)
    st=""
    [ -n "$b" ] && st=${STATE[$b]:-}
    # never touch a worktree with uncommitted work (a running lane, or one that died mid-task)
    if [ -n "$(git -C "$w" status --porcelain 2>/dev/null | head -1)" ]; then continue; fi
    done_lane=0
    case $st in MERGED|CLOSED) done_lane=1 ;; esac
    if [ $done_lane = 0 ] && [ -z "$st" ] && [ -n "$b" ]; then
        # no PR: only when all commits are on origin/main and nothing changed in the worktree for 12 h (a lane that
        # just started also has no commits yet)
        if [ -z "$(git -C "$w" log --oneline origin/main..HEAD 2>/dev/null | head -1)" ] &&            [ -z "$(find "$w" -maxdepth 3 -path "$w/.dev" -prune -o -path "$w/tmp" -prune -o -newermt '-12 hours' -print 2>/dev/null | head -1)" ]; then
            done_lane=1
        fi
    fi
    [ $done_lane = 1 ] || continue
    if printf '%s' "$busy" | grep -q "$id"; then echo "skip (busy) $id $b"; continue; fi
    for d in "$w"/.dev/build-* "$w"/tmp; do
        [ -e "$d" ] || continue
        mb=$(du -sm "$d" 2>/dev/null | cut -f1)
        if [ $DRY = 1 ]; then echo "would delete $d (${mb:-?} MB, $b ${st:-on-main})"
        else rm -rf "$d" && freed=$((freed + ${mb:-0})) && n=$((n + 1)); fi
    done
done
[ $DRY = 1 ] || echo "lane-cleanup: removed $n dirs, ~$((freed / 1024)) GB"
df -h "$ROOT" | tail -1
