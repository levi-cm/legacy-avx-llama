#!/usr/bin/env bash
# kit/lib/serving.sh — the kit's serving defaults (task 042), shared by kit/run.sh (stage 8) and
# kit/serve.sh (the one command that starts llama-server on the target box).
#
# Why here: the owner runs `bash kit/serve.sh /models/model.gguf` ONCE with whatever the kit wrote
# into kit/server.env, so the preset values must be the recommended ones:
#
#   * `-np 3` and 128K context per slot (D1: 1-3 streams, D2: 128K-256K must stay fast) - see
#     docs/research/multi-stream-serving.md section 7/8. One decode step batches one token of every
#     active slot into one ubatch: 1.65x (DSV4.1 d26) / 1.38x (GLM-5.3 q4k) aggregate TG, and an
#     idle slot costs nothing. Do not add --no-cont-batching: the gain only exists because the
#     slots are batched.
#   * speculative decoding only when a drafter exists, with the start values of
#     docs/research/spec-decoding-snb.md section 4: DSpark n_max 3 / p_min 0.5 for deepseek41,
#     MTP n_max 2 / p_min 0.5 for a glm-dsa model that carries NextN blocks. n-gram drafting stays
#     off: it only helps repetitive output and loses at long drafts.
#   * `slots x (1 + n_max) <= GGML_CPU_BATCH_INVARIANT_N` (16, ggml/src/ggml-cpu/ggml-cpu-impl.h).
#     Above that bound a verification batch is no longer bit-identical to n = 1 decode (task 031
#     section 1), and the multi-stream step relies on the same bound. The kit clamps n_max down
#     (never the stream count) and says so; if nothing fits, speculation stays off.
#   * the model family comes from the GGUF *header* only (kit/lib/gguf_info.py), so a 500 GB
#     DSV4.1 Flash GGUF is never read into memory just to pick flags. Unknown architectures get no
#     speculation but keep the 3-stream default.
#   * D27 (API key via the environment, LAN bind) and the q8_0 KV default (D8) are untouched.
#
# Only definitions and constants live here; sourcing has no side effects. Bash 3.2-compatible on
# purpose (the box may have an old shell); arrays are used the way kit/serve.sh already does.
#
# shellcheck disable=SC2034  # the SERVING_* globals are this file's interface: run.sh/serve.sh read
# them after sourcing it, which shellcheck cannot see.

SERVING_LIB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# D1: at most 3 parallel streams; D2: 128K per stream is the floor.
SERVING_SLOTS_DEFAULT=3
SERVING_CTX_PER_SLOT_DEFAULT=131072

# GGML_CPU_BATCH_INVARIANT_N (ggml/src/ggml-cpu/ggml-cpu-impl.h, task 031): a matmul of at most this
# many columns never leaves the per-column vec_dot/kernel path, i.e. a verification batch of this
# size is bit-identical to an n = 1 decode.
SERVING_BATCH_INVARIANT_N=16

# Start values from docs/research/spec-decoding-snb.md section 4 ("Proposed defaults").
SERVING_DSPARK_N_MAX=3
SERVING_DSPARK_P_MIN=0.5
SERVING_MTP_N_MAX=2
SERVING_MTP_P_MIN=0.5

# Prompt-processing batch (task 039, PR #34): GLM-5.3's prefill is its critical path and a 2048-row
# ubatch models +15 / +13 / +12 % at 8K / 128K / 256K. DSV4.1 gains ~0.5 % there, so it keeps the
# 512-row ubatch - which also keeps its attention mask buffer small (the mask is [n_kv, n_ub] f16,
# i.e. 1 GB at 256K context with a 2048-row ubatch).
SERVING_GLM_UBATCH=2048
SERVING_GLM_BATCH=2048

# KV cache cost per token, docs/research/multi-stream-serving.md section 7 (decimal KB):
# DSV4.1 1.06 KB/token (890 + 170 B), GLM-5.3 50.3 KB/token (47616 + 2688 B).
SERVING_KV_KB_DSV41=1.06
SERVING_KV_KB_GLM53=50.3

# serving_py — a python3 (the GGUF header reader is stdlib-only), or nothing.
serving_py() { command -v python3 2>/dev/null || command -v python 2>/dev/null || true; }

# serving_gguf_value FILE KEY — one header field, rc != 0 when it cannot be read.
serving_gguf_value() {
    local file=$1 key=$2 py out val
    py=$(serving_py)
    [ -n "$py" ] || return 1
    out=$("$py" "$SERVING_LIB/gguf_info.py" "$file" 2>/dev/null) || return 1
    val=$(printf '%s\n' "$out" | sed -n "s/^${key}=//p" | head -1)
    val=${val%$'\r'}
    [ -n "$val" ] || return 1
    printf '%s\n' "$val"
}

# serving_model_info FILE — read the GGUF header into SERVING_* globals. rc != 0 when the header is
# not readable (missing python3, truncated download, not a GGUF); the caller then serves without
# speculation instead of guessing.
serving_model_info() {
    local file=$1 py out line key val
    SERVING_INFO_OK=0
    SERVING_ARCH="?"
    SERVING_NAME=""
    SERVING_NEXTN=0
    SERVING_BLOCK_COUNT=0
    SERVING_MTP_TENSOR=0
    SERVING_FAMILY="other"
    [ -n "$file" ] && [ -f "$file" ] || return 1
    py=$(serving_py)
    [ -n "$py" ] || return 1
    out=$("$py" "$SERVING_LIB/gguf_info.py" "$file" 2>/dev/null) || return 1
    while IFS= read -r line; do
        key=${line%%=*}
        val=${line#*=}
        val=${val%$'\r'}   # a CRLF-writing python would otherwise poison every value
        case $key in
            arch)        SERVING_ARCH=$val ;;
            name)        SERVING_NAME=$val ;;
            nextn)       SERVING_NEXTN=${val:-0} ;;
            block_count) SERVING_BLOCK_COUNT=${val:-0} ;;
            mtp_tensor)  SERVING_MTP_TENSOR=${val:-0} ;;
            family)      SERVING_FAMILY=${val:-other} ;;
        esac
    done <<<"$out"
    SERVING_INFO_OK=1
    return 0
}

# serving_n_max_for SLOTS N_MAX — the largest draft length that keeps slots x (1 + n_max) <= 16.
serving_n_max_for() {
    local slots=$1 req=$2 eff
    case $slots in ''|*[!0-9]*) printf '0'; return 0 ;; esac
    [ "$slots" -ge 1 ] || { printf '0'; return 0; }
    eff=$(( SERVING_BATCH_INVARIANT_N / slots - 1 ))
    [ "$eff" -gt "$req" ] && eff=$req
    [ "$eff" -lt 0 ] && eff=0
    printf '%d' "$eff"
}

# serving_find_draft MODEL — a DSpark drafter shipped next to the target model. rc 0 + path on
# stdout when exactly one matches, 1 when none, 2 when several (the operator then picks with
# --draft / LLAMA_DRAFT; serving the wrong drafter is worse than serving without one).
serving_find_draft() {
    local model=$1 dir matches count
    dir=$(dirname "$model")
    [ -d "$dir" ] || return 1
    matches=$(find "$dir" -maxdepth 1 -type f -iname '*dspark*.gguf' 2>/dev/null | sort)
    count=$(printf '%s\n' "$matches" | grep -c . || true)
    case ${count:-0} in
        1) printf '%s\n' "$matches"; return 0 ;;
        0) return 1 ;;
        *) return 2 ;;
    esac
}

# serving_plan MODEL SLOTS [DRAFT] — decide the speculation preset for the model whose header was
# read by serving_model_info (call it first; its SERVING_* values are the input).
#
# Sets:
#   SERVING_SPEC_KIND  none | dspark | mtp
#   SERVING_N_MAX_REQ  the preset's n_max before the clamp
#   SERVING_N_MAX      the n_max actually passed (0 = off)
#   SERVING_DRAFT      the drafter actually used ("" for MTP / off)
#   SERVING_SPEC       argv array: --spec-type ... (empty when off)
#   SERVING_NOTES      argv array of human-readable decisions (logged by the caller)
serving_plan() {
    local model=$1 slots=$2 draft=${3:-} req=0 pmin=0 eff=0 found="" rc=0 arch=""
    SERVING_SPEC=()
    SERVING_NOTES=()
    SERVING_SPEC_KIND=none
    SERVING_N_MAX_REQ=0
    SERVING_N_MAX=0
    SERVING_DRAFT=""

    if [ "${SERVING_INFO_OK:-0}" != 1 ]; then
        SERVING_NOTES+=("model header not readable: no speculative decoding, streams default kept")
        [ -n "$draft" ] && SERVING_NOTES+=("the given drafter $draft is not passed")
        return 0
    fi
    if [ -n "$draft" ] && [ "$SERVING_FAMILY" != deepseek41 ]; then
        SERVING_NOTES+=("drafter $draft ignored: family '$SERVING_FAMILY' has no DSpark preset")
        draft=""
    fi

    case $SERVING_FAMILY in
        deepseek41)
            if [ -z "$draft" ]; then
                found=$(serving_find_draft "$model") || rc=$?
                if [ "$rc" -eq 0 ]; then
                    draft=$found
                    SERVING_NOTES+=("DSpark drafter found next to the model: $draft")
                elif [ "$rc" -eq 2 ]; then
                    SERVING_NOTES+=("several *dspark*.gguf next to the model: pick one with --draft; speculation off")
                else
                    SERVING_NOTES+=("no DSpark drafter next to the model and none given (--draft): speculation off")
                fi
            fi
            if [ -z "$draft" ]; then return 0; fi
            if [ ! -f "$draft" ]; then
                SERVING_NOTES+=("drafter not found: $draft - speculation off")
                return 0
            fi
            # --spec-type draft-dspark requires a DFlash draft model (common/speculative.cpp)
            arch=$(serving_gguf_value "$draft" arch) || arch=""
            if [ "$arch" != dflash ]; then
                SERVING_NOTES+=("drafter $draft is arch '${arch:-unreadable}', not 'dflash': speculation off")
                return 0
            fi
            SERVING_SPEC_KIND=dspark
            SERVING_DRAFT=$draft
            req=$SERVING_DSPARK_N_MAX
            pmin=$SERVING_DSPARK_P_MIN
            ;;
        glm-dsa)
            if [ "$SERVING_NEXTN" -le 0 ] && [ "$SERVING_MTP_TENSOR" != 1 ]; then
                SERVING_NOTES+=("glm-dsa GGUF without MTP/NextN blocks: speculation off")
                return 0
            fi
            SERVING_SPEC_KIND=mtp
            req=$SERVING_MTP_N_MAX
            pmin=$SERVING_MTP_P_MIN
            ;;
        *)
            SERVING_NOTES+=("arch '$SERVING_ARCH' has no speculation preset: speculation off, $slots streams kept")
            if [ "$SERVING_NEXTN" -gt 0 ] || [ "$SERVING_MTP_TENSOR" = 1 ]; then
                SERVING_NOTES+=("it does carry MTP blocks: opt in with --spec-type draft-mtp in LLAMA_EXTRA_ARGS")
            fi
            return 0
            ;;
    esac

    SERVING_N_MAX_REQ=$req
    eff=$(serving_n_max_for "$slots" "$req")
    if [ "$eff" -lt 1 ]; then
        SERVING_NOTES+=("speculation off: $slots slots x (1 + 0) does not fit slots x (1 + n_max) <= $SERVING_BATCH_INVARIANT_N")
        SERVING_SPEC_KIND=none
        return 0
    fi
    SERVING_N_MAX=$eff
    if [ "$eff" -ne "$req" ]; then
        SERVING_NOTES+=("--spec-draft-n-max clamped $req -> $eff: $slots slots x (1 + $eff) = $((slots * (1 + eff))) <= $SERVING_BATCH_INVARIANT_N")
    else
        SERVING_NOTES+=("--spec-draft-n-max $eff: $slots slots x (1 + $eff) = $((slots * (1 + eff))) <= $SERVING_BATCH_INVARIANT_N")
    fi
    if [ "$SERVING_SPEC_KIND" = dspark ]; then
        SERVING_SPEC=(--spec-type draft-dspark -md "$SERVING_DRAFT"
                      --spec-draft-n-max "$eff" --spec-draft-p-min "$pmin")
    else
        SERVING_SPEC=(--spec-type draft-mtp
                      --spec-draft-n-max "$eff" --spec-draft-p-min "$pmin")
    fi
    return 0
}

# serving_batch_args FAMILY — prompt-processing batch for the family (task 039). Sets
#   SERVING_UBATCH / SERVING_BATCH_SIZE  the values to pass (-ub / -b), empty = server defaults
#   SERVING_BATCH                        argv array (-ub N -b N), empty = pass nothing
# glm-dsa gets ubatch 2048 (prefill is its critical path); DSV4.1 and unknown archs keep the
# server defaults (512 / 2048), which are already what llama-server uses.
serving_batch_args() {
    local family=$1
    SERVING_UBATCH=""
    SERVING_BATCH_SIZE=""
    SERVING_BATCH=()
    case $family in
        glm-dsa)
            SERVING_UBATCH=$SERVING_GLM_UBATCH
            SERVING_BATCH_SIZE=$SERVING_GLM_BATCH
            SERVING_BATCH=(-ub "$SERVING_UBATCH" -b "$SERVING_BATCH_SIZE")
            ;;
    esac
    return 0
}

# serving_batch_note — one line describing serving_batch_args (logs and server.md).
serving_batch_note() {
    if [ -n "${SERVING_UBATCH:-}" ]; then
        printf -- '-ub %s -b %s: GLM prefill is the critical path, a 2048-row ubatch models +12-15 %% (task 039)' \
            "$SERVING_UBATCH" "$SERVING_BATCH_SIZE"
    else
        printf '%s' "server defaults (-ub 512 -b 2048); the 2048-row ubatch only pays for GLM prefill (task 039)"
    fi
}

# serving_kv_gb TOKENS KB_PER_TOKEN — decimal GB, two decimals (the units of #30's table: KB = 1000 B).
serving_kv_gb() {
    awk -v t="$1" -v kb="$2" 'BEGIN {
        g = t * kb * 1000 / 1e9
        if (g > 0 && g < 0.005) printf "< 0.01"; else printf "%.2f", g
    }'
}

# serving_kv_note FAMILY SLOTS CTX_PER_SLOT — the KV RAM cost of the configured context, from
# docs/research/multi-stream-serving.md section 7 (the figure of the model's family first; for an
# unknown family both known figures, so the owner can pick). The string starts with "~", callers
# prefix "KV".
serving_kv_note() {
    local fam=$1 slots=$2 per=$3 tokens dsv glm
    tokens=$((slots * per))
    dsv=$(serving_kv_gb "$tokens" "$SERVING_KV_KB_DSV41")
    glm=$(serving_kv_gb "$tokens" "$SERVING_KV_KB_GLM53")
    case $fam in
        deepseek41)
            printf '~ %s GB (deepseek41, %s KB/token) for %d tokens (%d x %d)' \
                "$dsv" "$SERVING_KV_KB_DSV41" "$tokens" "$slots" "$per" ;;
        glm-dsa)
            printf '~ %s GB (glm-dsa, %s KB/token) for %d tokens (%d x %d)' \
                "$glm" "$SERVING_KV_KB_GLM53" "$tokens" "$slots" "$per" ;;
        *)
            printf '~ %s GB (if deepseek41, %s KB/token) or ~ %s GB (if glm-dsa, %s KB/token) for %d tokens (%d x %d)' \
                "$dsv" "$SERVING_KV_KB_DSV41" "$glm" "$SERVING_KV_KB_GLM53" "$tokens" "$slots" "$per" ;;
    esac
}

# serving_spec_note — one line describing what serving_plan decided (for logs and server.md).
serving_spec_note() {
    case ${SERVING_SPEC_KIND:-none} in
        dspark) printf '%s (drafter %s)' "--spec-type draft-dspark -md <draft> --spec-draft-n-max ${SERVING_N_MAX} --spec-draft-p-min ${SERVING_DSPARK_P_MIN}" "$SERVING_DRAFT" ;;
        mtp)    printf '%s' "--spec-type draft-mtp --spec-draft-n-max ${SERVING_N_MAX} --spec-draft-p-min ${SERVING_MTP_P_MIN} (MTP blocks inside the model)" ;;
        *)      printf '%s' "off" ;;
    esac
}
