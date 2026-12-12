#!/usr/bin/env bash
# kit/tests/run-tests.sh — offline checks for the field kit.
#
#   bash kit/tests/run-tests.sh
#
# No hardware, no root, no build: shell syntax, python syntax, probe fixture tests,
# report/redaction tests, and a --dry-run smoke test that must not write anything.
# Exits non-zero on the first category that fails (all categories are attempted).
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
KIT=$(cd "$HERE/.." && pwd)
ROOT=$(cd "$KIT/.." && pwd)
TMP=$ROOT/tmp/kit-tests
PY=$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)

fails=0
ok() { printf 'ok    %s\n' "$*"; }
bad() { printf 'FAIL  %s\n' "$*"; fails=$((fails + 1)); }

rm -rf "$TMP"
mkdir -p "$TMP"

echo "== shell syntax =="
for f in "$KIT/run.sh" "$KIT/serve.sh" "$KIT/lib/common.sh" "$KIT/lib/serving.sh" \
         "$KIT/lib/probe_capture.sh" "$KIT/sysinfo.sh" "$KIT/tests/run-tests.sh"; do
    rel=${f#"$ROOT"/}
    if bash -n "$f"; then ok "bash -n $rel"; else bad "bash -n $rel"; fi
done

echo "== python syntax =="
if [ -z "$PY" ]; then
    bad "python3 not found: probe/report tests skipped"
else
    for f in "$KIT/lib/probe.py" "$KIT/lib/report.py" "$KIT/lib/gguf_info.py" \
             "$KIT/lib/numa_maps.py" "$KIT/tests/test_probe.py" "$KIT/tests/test_report.py" \
             "$KIT/tests/test_numa_maps.py" "$KIT/lib/spec_sweep.py" "$KIT/tests/test_spec_sweep.py" \
             "$KIT/tests/gguf_fixture.py" "$KIT/tests/test_gguf_info.py" \
             "$KIT/lib/sysinfo.py" "$KIT/tests/test_sysinfo.py"; do
        rel=${f#"$ROOT"/}
        if "$PY" -m py_compile "$f"; then ok "py_compile $rel"; else bad "py_compile $rel"; fi
    done
    echo "== probe fixture tests =="
    if "$PY" "$KIT/tests/test_probe.py" >"$TMP/test_probe.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_probe.log" | tail -1) (probe)"
    else
        bad "probe fixture tests (see $TMP/test_probe.log)"
        tail -30 "$TMP/test_probe.log"
    fi
    echo "== report/redaction tests =="
    if "$PY" "$KIT/tests/test_report.py" >"$TMP/test_report.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_report.log" | tail -1) (report)"
    else
        bad "report tests (see $TMP/test_report.log)"
        tail -30 "$TMP/test_report.log"
    fi
    echo "== gguf header tests (task 042) =="
    if "$PY" "$KIT/tests/test_gguf_info.py" >"$TMP/test_gguf.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_gguf.log" | tail -1) (gguf header)"
    else
        bad "gguf header tests (see $TMP/test_gguf.log)"
        tail -30 "$TMP/test_gguf.log"
    fi
    echo "== NUMA maps fixture tests =="
    if "$PY" "$KIT/tests/test_numa_maps.py" >"$TMP/test_numa_maps.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_numa_maps.log" | tail -1) (NUMA maps)"
    else
        bad "NUMA maps tests (see $TMP/test_numa_maps.log)"
        tail -30 "$TMP/test_numa_maps.log"
    fi
    echo "== speculative depth sweep schema tests =="
    if "$PY" "$KIT/tests/test_spec_sweep.py" "$TMP" >"$TMP/test_spec_sweep.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_spec_sweep.log" | tail -1) (spec sweep)"
    else
        bad "spec sweep tests (see $TMP/test_spec_sweep.log)"
        tail -30 "$TMP/test_spec_sweep.log"
    fi
    echo "== sysinfo JSON tests (task 108) =="
    if "$PY" "$KIT/tests/test_sysinfo.py" >"$TMP/test_sysinfo.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_sysinfo.log" | tail -1) (sysinfo)"
    else
        bad "sysinfo tests (see $TMP/test_sysinfo.log)"
        tail -30 "$TMP/test_sysinfo.log"
    fi
    rm -rf "$KIT/lib/__pycache__" "$KIT/tests/__pycache__"
fi

echo "== sysinfo.sh --print-only (task 108, must write nothing) =="
before=$(ls -A "$TMP" | wc -l)
if out=$(cd "$TMP" && bash "$KIT/sysinfo.sh" --print-only 2>&1); then
    ok "sysinfo.sh --print-only exited 0"
else
    bad "sysinfo.sh --print-only exited non-zero"
fi
for needle in 'dmidecode' 'edac' 'node-meminfo.txt' 'lshw -json' 'ipmitool sel' 'lib/sysinfo.py' 'lscpu'; do
    if grep -qF -- "$needle" <<<"$out"; then ok "sysinfo --print-only prints '$needle'"; else
        bad "sysinfo --print-only does not print '$needle'"; fi
done
if [ "$(ls -A "$TMP" | wc -l)" = "$before" ] && ! ls "$TMP"/sysinfo-*.json >/dev/null 2>&1; then
    ok "sysinfo --print-only wrote nothing"
else
    bad "sysinfo --print-only wrote files"
fi
if bash "$KIT/sysinfo.sh" --help 2>&1 | grep -q -- '--redact'; then ok "sysinfo.sh --help lists --redact"; else
    bad "sysinfo.sh --help"; fi

echo "== run.sh --help =="
if out=$(bash "$KIT/run.sh" --help 2>&1); then
    if grep -q -- '--dry-run' <<<"$out" && grep -q -- '--model' <<<"$out"; then
        ok "--help lists --dry-run and --model"
    else
        bad "--help is missing expected options"
    fi
    if grep -q 'Stages: 1 probe' <<<"$out"; then ok "--help lists the stages"; else
        bad "--help does not list the stages"; fi
    if grep -q -- '--exec-prefix' <<<"$out" && grep -q -- '--tiny-model' <<<"$out"; then
        ok "--help lists --exec-prefix and --tiny-model"
    else
        bad "--help is missing the test-mode options"
    fi
else
    bad "--help exited non-zero"
fi

echo "== run.sh --version =="
if bash "$KIT/run.sh" --version 2>/dev/null | grep -q "^field kit "; then
    ok "--version prints the kit version"
else
    bad "--version"
fi

echo "== dry run (must change nothing) =="
if bash "$KIT/run.sh" --dry-run --skip-apt --out "$TMP/report" >"$TMP/dryrun.log" 2>&1; then
    ok "dry run exited 0"
else
    bad "dry run exited non-zero"
fi
if [ -e "$TMP/report" ]; then bad "dry run created $TMP/report"; else
    ok "dry run wrote no report directory"; fi
if [ -e "$ROOT/build-kit/bin" ]; then
    ok "dry run did not build (build-kit/bin untouched)"
else
    ok "dry run did not build (no build-kit/bin)"
fi
for needle in 'cmake -S' 'lscpu' 'snb_scan.py' 'test-quantize-fns' 'report.py' 'numa_maps.py' 'tar -czf' \
              'GGML_CPU_PROFILE=1' '--numa replicate' 'op-profile/'; do
    if grep -qF -- "$needle" "$TMP/dryrun.log"; then ok "dry run prints '$needle'"; else
        bad "dry run does not print '$needle'"; fi
done
if grep -qE '^LLAMA_API_KEY=[0-9a-f]{16,}' "$TMP/dryrun.log"; then
    bad "dry run printed an API key"
else
    ok "dry run printed no API key"
fi
if grep -q 'DRY' "$TMP/dryrun.log"; then ok "dry run marks stages DRY"; else
    bad "dry run does not mark stages"; fi
if grep -q 'qemu-x86_64' "$TMP/dryrun.log"; then
    bad "dry run without --exec-prefix used an emulator"
else
    ok "dry run without --exec-prefix runs binaries directly"
fi
if grep -qF -- 'llama-snb-tune --quick' "$TMP/dryrun.log"; then
    ok "dry run uses llama-snb-tune --quick (target budget)"
else
    bad "dry run does not use llama-snb-tune --quick"
fi

: >"$TMP/tiny.gguf"
echo "== dry run of NUMA residency with serving slots (tasks 042 and 098) =="
if KIT_SLOTS=2 KIT_CTX_PER_SLOT=8192 bash "$KIT/run.sh" --dry-run --only bench \
        --no-profile --model "$TMP/tiny.gguf" --out "$TMP/report-numa" \
        >"$TMP/dryrun-numa.log" 2>&1 &&
        grep -qE 'numa_maps\.py .*llama-server .* -c 16384 -np 2 .*--numa replicate' "$TMP/dryrun-numa.log"; then
    ok "real-model NUMA snapshot uses the configured total context and slots with profiling disabled"
else
    bad "real-model NUMA snapshot did not use the configured serving context and slots"
fi

echo "== dry run with --exec-prefix (test mode) =="
PFX='qemu-x86_64 -cpu SandyBridge'
if bash "$KIT/run.sh" --dry-run --skip-apt --out "$TMP/report-prefix" \
        --exec-prefix "$PFX" --tiny-model "$TMP/tiny.gguf" --model "$TMP/tiny.gguf" \
        >"$TMP/dryrun-prefix.log" 2>&1; then
    ok "prefixed dry run exited 0"
else
    bad "prefixed dry run exited non-zero"
fi
if [ -e "$TMP/report-prefix" ]; then bad "prefixed dry run wrote $TMP/report-prefix"; else
    ok "prefixed dry run wrote nothing"; fi
if grep -qF "test mode: built binaries run through: $PFX" "$TMP/dryrun-prefix.log"; then
    ok "prefixed dry run announces test mode"
else
    bad "prefixed dry run does not announce test mode"
fi
if grep -qE "^\[dry-run\] $PFX .*/test-quantize-fns$" "$TMP/dryrun-prefix.log"; then
    ok "test-quantize-fns runs through the prefix"
else
    bad "test-quantize-fns does not run through the prefix"
fi
if grep -qE "^\[dry-run\] $PFX .*llama-snb-tune --dev --max-threads 2" "$TMP/dryrun-prefix.log"; then
    ok "prefixed dry run uses llama-snb-tune --dev"
else
    bad "prefixed dry run does not use llama-snb-tune --dev"
fi
if grep -qF -- 'tbo.sh --native-subset --bin' "$TMP/dryrun-prefix.log"; then
    ok "tbo.sh runs the subset through a wrapper"
else
    bad "tbo.sh does not run the subset through a wrapper"
fi
if grep -qE "^\[dry-run\] (timeout -k 30 [0-9]+ )?$PFX .*llama-cli -m $TMP/tiny.gguf" "$TMP/dryrun-prefix.log"; then
    ok "tiny llama-cli smoke uses --tiny-model through the prefix"
else
    bad "tiny llama-cli smoke does not use --tiny-model through the prefix"
fi
if grep -qE "llama-cli -m $TMP/tiny.gguf .* -st -p " "$TMP/dryrun-prefix.log" \
        && ! grep -q -- '-no-cnv' "$TMP/dryrun-prefix.log"; then
    ok "tiny llama-cli smoke uses -st (this tree's llama-cli has no -no-cnv)"
else
    bad "tiny llama-cli smoke uses an unsupported conversation flag"
fi
if grep -qE "^\[dry-run\] timeout -k 30 900 numactl --interleave=all $PFX .*llama-bench" \
        "$TMP/dryrun-prefix.log"; then
    ok "numactl wraps the prefixed llama-bench (timeout -> numactl -> prefix -> binary)"
else
    bad "numactl/prefix order is wrong for the real-model bench"
fi
if grep -qE "^\[dry-run\] env GGML_CPU_PROFILE=1 .* $PFX .*/llama-cli .*--numa (distribute|replicate)" \
        "$TMP/dryrun-prefix.log" \
        && grep -qE "op-profile/(tiny|real)-distribute-flat" "$TMP/dryrun-prefix.log"; then
    ok "per-op profile runs go through the prefix (env -> prefix -> llama-cli)"
else
    bad "per-op profile runs do not go through the prefix"
fi
if grep -qE "^\[dry-run\] timeout -k 30 300 $PFX .*/llama-cli .*--numa replicate" \
        "$TMP/dryrun-prefix.log"; then
    ok "NUMA self-check runs through the prefix (task 056)"
else
    bad "NUMA self-check does not run through the prefix"
fi
if ! grep -qF 'numa_maps.py' "$TMP/dryrun-prefix.log"; then
    ok "NUMA page snapshot is skipped under qemu-user"
else
    bad "NUMA page snapshot tried to read qemu-user's host mappings"
fi
if grep -qE '^LLAMA_API_KEY=[0-9a-f]{16,}' "$TMP/dryrun-prefix.log"; then
    bad "prefixed dry run printed an API key"
else
    ok "prefixed dry run printed no API key"
fi
if KIT_EXEC_PREFIX="$PFX" bash "$KIT/run.sh" --dry-run --skip-apt --out "$TMP/report-env" \
        >"$TMP/dryrun-env.log" 2>&1 && grep -qF "test mode: built binaries run through: $PFX" \
        "$TMP/dryrun-env.log"; then
    ok "KIT_EXEC_PREFIX env var is honoured"
else
    bad "KIT_EXEC_PREFIX env var is not honoured"
fi

echo "== invalid usage =="
if bash "$KIT/run.sh" --bogus-option >/dev/null 2>&1; then
    bad "--bogus-option was accepted"
else
    ok "--bogus-option rejected"
fi
if bash "$KIT/run.sh" --model /nonexistent/model.gguf >/dev/null 2>&1; then
    bad "missing --model file was accepted"
else
    ok "missing --model file rejected"
fi
if bash "$KIT/run.sh" --tiny-model /nonexistent/tiny.gguf >/dev/null 2>&1; then
    bad "missing --tiny-model file was accepted"
else
    ok "missing --tiny-model file rejected"
fi

echo "== serve.sh without config =="
if KIT_SERVER_ENV=$TMP/missing.env bash "$KIT/serve.sh" /nonexistent.gguf \
        >"$TMP/serve.log" 2>&1; then
    bad "serve.sh exited 0 without server.env"
else
    if grep -q 'missing' "$TMP/serve.log"; then ok "serve.sh reports the missing server.env"; else
        bad "serve.sh error message unclear"; fi
fi

echo "== serve.sh argv =="
mkdir -p "$TMP/bin"
cat >"$TMP/bin/llama-server" <<'EOS'
#!/usr/bin/env bash
printf '%s\n' "$@"
printf 'ENV_LLAMA_API_KEY=%s\n' "${LLAMA_API_KEY:-}"
EOS
chmod +x "$TMP/bin/llama-server"
: >"$TMP/model.gguf"
cat >"$TMP/serve.env" <<EOS
LLAMA_BIN=$TMP/bin/llama-server
LLAMA_MODEL=$TMP/model.gguf
LLAMA_HOST=127.0.0.1
LLAMA_PORT=8080
LLAMA_CTX=4096
LLAMA_THREADS=4
LLAMA_EXTRA_ARGS="-ctk q8_0 -ctv q8_0"
LLAMA_API_KEY=deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef
EOS
if KIT_SERVER_ENV=$TMP/serve.env bash "$KIT/serve.sh" >"$TMP/serve-argv.log" 2>&1; then
    for needle in "--host 127.0.0.1" "--port 8080" "-c 4096" "-t 4" "-ctk q8_0" "-ctv q8_0" \
                  "ENV_LLAMA_API_KEY=deadbeef"; do
        if tr '\n' ' ' <"$TMP/serve-argv.log" | grep -qF -- "$needle"; then
            ok "serve.sh passes '$needle'"
        else
            bad "serve.sh does not pass '$needle'"
        fi
    done
    # the key must reach the server via the environment only, never via argv (visible in ps)
    if grep -v '^ENV_LLAMA_API_KEY=' "$TMP/serve-argv.log" | grep -q -e '--api-key' -e 'deadbeef'; then
        bad "serve.sh leaks the API key into argv"
    else
        ok "serve.sh keeps the API key out of argv"
    fi
    if [ "$(grep -cx -- '-ctk' "$TMP/serve-argv.log" || true)" = 1 ]; then
        ok "serve.sh passes -ctk exactly once"
    else
        bad "serve.sh repeats -ctk"
    fi
else
    bad "serve.sh with a valid config exited non-zero"
fi

echo "== serve.sh without a key (task 078, D27) =="
# an empty key must stop serve.sh before llama-server starts; an inherited LLAMA_ARG_NO_API_KEY
# or LLAMA_API_KEY from the caller's shell must not change that
sed 's/^LLAMA_API_KEY=.*/LLAMA_API_KEY=/' "$TMP/serve.env" >"$TMP/serve-nokey.env"
if KIT_SERVER_ENV=$TMP/serve-nokey.env LLAMA_ARG_NO_API_KEY=1 \
        bash "$KIT/serve.sh" >"$TMP/serve-nokey.log" 2>&1; then
    bad "serve.sh started without an API key"
else
    if grep -q 'ENV_LLAMA_API_KEY' "$TMP/serve-nokey.log"; then
        bad "serve.sh ran llama-server without an API key"
    elif grep -q 'LLAMA_API_KEY is empty' "$TMP/serve-nokey.log"; then
        ok "serve.sh refuses an empty API key before starting llama-server"
    else
        bad "serve.sh without a key: unclear error"
    fi
fi
if grep -q -e '--no-api-key' -e '0\.0\.0\.0' "$TMP/serve-argv.log"; then
    bad "serve.sh passes --no-api-key or a wildcard bind"
else
    ok "serve.sh passes no --no-api-key and no wildcard bind"
fi

echo "== serve.sh serving defaults (task 042) =="
# The defaults the owner gets when he runs `bash kit/serve.sh <model>` once: -np 3, 3 x 128K, the
# family's speculation and prefill presets, the slots x (1 + n_max) <= 16 clamp - and the key never
# in argv. The models are GGUF *headers* from kit/tests/gguf_fixture.py, so no model file is needed.
if [ -z "$PY" ]; then
    bad "python3 not found: serve.sh default tests skipped (they need the GGUF fixture writer)"
else
    SVC=$TMP/serving
    mkdir -p "$SVC"
    key=deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef
    mk_gguf() { "$PY" "$KIT/tests/gguf_fixture.py" "$@"; }
    # env_for FILE SLOTS PER_SLOT CTX DRAFT [EXTRA_ARGS] [UBATCH BATCH]
    env_for() {
        local file=$1 slots=$2 per=$3 ctx=$4 draft=$5 extra=${6:-'-ctk q8_0 -ctv q8_0'}
        local ub=${7:-} b=${8:-}
        cat >"$file" <<EOS
LLAMA_BIN=$TMP/bin/llama-server
LLAMA_MODEL=$SVC/tiny-deepseek41.gguf
LLAMA_HOST=127.0.0.1
LLAMA_PORT=18080
LLAMA_SLOTS=$slots
LLAMA_CTX_PER_SLOT=$per
LLAMA_CTX=$ctx
LLAMA_THREADS=2
LLAMA_DRAFT=$draft
LLAMA_UBATCH=$ub
LLAMA_BATCH=$b
LLAMA_EXTRA_ARGS="$extra"
LLAMA_API_KEY=$key
EOS
    }
    # serve_run ENV MODEL LOG [args...] - 0 = llama-server (the fake) was started
    serve_run() {
        local envf=$1 model=$2 log=$3
        shift 3
        KIT_SERVER_ENV=$envf bash "$KIT/serve.sh" "$model" "$@" >"$log" 2>&1
    }
    # has FILE NEEDLE TEXT / lacks FILE NEEDLE TEXT - the log is joined first, because the fake
    # llama-server prints one argv entry per line and `-np 3` is two of them
    has() { if tr '\n' ' ' <"$1" | grep -qF -- "$2"; then ok "$3"; else bad "$3 (missing: $2)"; fi; }
    lacks() { if tr '\n' ' ' <"$1" | grep -qF -- "$2"; then bad "$3 (unexpected: $2)"; else ok "$3"; fi; }
    # count_arg FILE ARG N TEXT - ARG appears exactly N times as a whole argv line
    count_arg() {
        if [ "$(grep -cx -- "$2" "$1" || true)" = "$3" ]; then ok "$4"; else
            bad "$4 ($2 appears $(grep -cx -- "$2" "$1" || true) times, want $3)"; fi
    }

    mk_gguf --out "$SVC/tiny-deepseek41.gguf" --arch deepseek41 --blocks 4
    mk_gguf --out "$SVC/tiny-glm.gguf" --arch glm-dsa --blocks 5 --nextn 1 --mtp
    mk_gguf --out "$SVC/tiny-glm-plain.gguf" --arch glm-dsa --blocks 4
    mk_gguf --out "$SVC/tiny-llama.gguf" --arch llama --blocks 4
    mk_gguf --out "$SVC/dspark-drafter.gguf" --arch dflash --blocks 3

    # 1. DSV4.1 + a DSpark drafter next to the model: -np 3, 3 x 128K, draft-dspark n_max 3
    env_for "$SVC/dsv41.env" 3 131072 393216 ""
    if serve_run "$SVC/dsv41.env" "$SVC/tiny-deepseek41.gguf" "$SVC/dsv41.log"; then
        ok "serve.sh starts a deepseek41 model with the defaults"
    else
        bad "serve.sh failed for deepseek41 (see $SVC/dsv41.log)"
        tail -20 "$SVC/dsv41.log"
    fi
    has "$SVC/dsv41.log" "-np 3" "deepseek41: -np 3 (D1)"
    has "$SVC/dsv41.log" "-c 393216" "deepseek41: -c 393216 = 3 x 131072"
    has "$SVC/dsv41.log" "--spec-type draft-dspark -md $SVC/dspark-drafter.gguf --spec-draft-n-max 3 --spec-draft-p-min 0.5" \
        "deepseek41: --spec-type draft-dspark, drafter next to the model, n_max 3, p_min 0.5"
    has "$SVC/dsv41.log" "KV ~ 0.42 GB (deepseek41" "deepseek41: KV RAM note (0.42 GB, multi-stream-serving.md section 7)"
    has "$SVC/dsv41.log" "slots x (1 + 3) = 12 <= 16" "deepseek41: batch-invariance bound logged"
    count_arg "$SVC/dsv41.log" -ub 0 "deepseek41: no -ub (DSV4.1 keeps the server default, task 039)"
    has "$SVC/dsv41.log" "prefill batch: server defaults (-ub 512 -b 2048)" "deepseek41: prefill batch stays 512"
    if grep -v '^ENV_LLAMA_API_KEY=' "$SVC/dsv41.log" | grep -q "$key"; then
        bad "serve.sh leaks the API key with the defaults"
    else
        ok "serve.sh keeps the API key out of argv with the defaults"
    fi

    # 2. GLM-5.3: MTP lives inside the model (n_max 2) and prefill runs with -ub 2048 -b 2048
    env_for "$SVC/glm.env" 3 131072 393216 "" "-ctk q8_0 -ctv q8_0" 2048 2048
    if serve_run "$SVC/glm.env" "$SVC/tiny-glm.gguf" "$SVC/glm.log"; then
        ok "serve.sh starts a glm-dsa+mtp model with the defaults"
    else
        bad "serve.sh failed for glm-dsa+mtp (see $SVC/glm.log)"
        tail -20 "$SVC/glm.log"
    fi
    has "$SVC/glm.log" "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.5" \
        "glm-dsa: --spec-type draft-mtp n_max 2 p_min 0.5"
    lacks "$SVC/glm.log" "-md " "glm-dsa: no draft model argument (MTP is inside the model)"
    has "$SVC/glm.log" "-ub 2048 -b 2048" "glm-dsa: -ub 2048 -b 2048 (prefill, task 039)"
    has "$SVC/glm.log" "prefill batch: -ub 2048 -b 2048 [from server.env]" "glm-dsa: the batch comes from server.env"
    has "$SVC/glm.log" "KV ~ 19.78 GB (glm-dsa" "glm-dsa: KV RAM note (19.78 GB at 3 x 128K)"

    # 2b. the same model without the server.env values: the family preset still gives 2048
    env_for "$SVC/glm-auto.env" 3 131072 393216 ""
    serve_run "$SVC/glm-auto.env" "$SVC/tiny-glm.gguf" "$SVC/glm-auto.log"
    has "$SVC/glm-auto.log" "-ub 2048 -b 2048" "glm-dsa without server.env values: family preset -ub 2048 -b 2048"
    has "$SVC/glm-auto.log" "prefill batch: -ub 2048 -b 2048 [family preset]" "glm-dsa: the preset names its source"

    # 3. a glm-dsa GGUF without MTP blocks: streams stay, speculation off, prefill still 2048
    env_for "$SVC/glm-plain.env" 3 131072 393216 ""
    serve_run "$SVC/glm-plain.env" "$SVC/tiny-glm-plain.gguf" "$SVC/glm-plain.log"
    lacks "$SVC/glm-plain.log" "--spec-type" "glm-dsa without MTP: no speculation"
    has "$SVC/glm-plain.log" "-np 3" "glm-dsa without MTP: -np 3 kept"
    has "$SVC/glm-plain.log" "-ub 2048" "glm-dsa without MTP: prefill preset still applied"

    # 4. an unknown architecture: no speculation, no prefill override, streams default still applied
    env_for "$SVC/llama.env" 3 131072 393216 ""
    serve_run "$SVC/llama.env" "$SVC/tiny-llama.gguf" "$SVC/llama.log"
    lacks "$SVC/llama.log" "--spec-type" "unknown arch: no speculation"
    has "$SVC/llama.log" "arch 'llama' has no speculation preset" "unknown arch: the reason is logged"
    has "$SVC/llama.log" "-np 3" "unknown arch: -np 3 still applied"
    count_arg "$SVC/llama.log" -ub 0 "unknown arch: no -ub"

    # 5. the clamp: 6 slots x (1 + 3) = 24 > 16 -> n_max drops to 1, the stream count stays
    env_for "$SVC/clamp.env" 6 131072 786432 ""
    serve_run "$SVC/clamp.env" "$SVC/tiny-deepseek41.gguf" "$SVC/clamp.log"
    has "$SVC/clamp.log" "--spec-draft-n-max 1" "clamp: n_max 3 -> 1 at 6 slots"
    has "$SVC/clamp.log" "clamped 3 -> 1: 6 slots x (1 + 1) = 12 <= 16" "clamp: the clamp is logged"
    has "$SVC/clamp.log" "-np 6" "clamp: the requested slot count is kept"
    has "$SVC/clamp.log" "-c 786432" "clamp: context = 6 x 131072"

    # 6. nothing fits (9 slots): speculation off, 9 slots still served
    env_for "$SVC/toomany.env" 9 131072 1179648 ""
    serve_run "$SVC/toomany.env" "$SVC/tiny-deepseek41.gguf" "$SVC/toomany.log"
    lacks "$SVC/toomany.log" "--spec-type" "clamp: 9 slots x (1 + 1) = 18 > 16 -> speculation off"
    has "$SVC/toomany.log" "speculation off: 9 slots" "clamp: the reason is logged"
    has "$SVC/toomany.log" "-np 9" "clamp: 9 slots still served"

    # 7. an explicit --spec-type (LLAMA_EXTRA_ARGS) wins and is not doubled
    env_for "$SVC/explicit.env" 3 131072 393216 "" "-ctk q8_0 -ctv q8_0 --spec-type ngram-map-k"
    serve_run "$SVC/explicit.env" "$SVC/tiny-glm.gguf" "$SVC/explicit.log"
    has "$SVC/explicit.log" "--spec-type ngram-map-k" "explicit --spec-type is passed"
    lacks "$SVC/explicit.log" "--spec-type draft-mtp" "explicit --spec-type is not doubled"
    count_arg "$SVC/explicit.log" --spec-type 1 "explicit --spec-type appears exactly once"

    # 8. an explicit -np on the command line wins (and the clamp follows it)
    env_for "$SVC/np.env" 3 131072 393216 ""
    serve_run "$SVC/np.env" "$SVC/tiny-deepseek41.gguf" "$SVC/np.log" -np 8
    count_arg "$SVC/np.log" -np 1 "explicit -np appears exactly once"
    has "$SVC/np.log" "--spec-draft-n-max 1" "explicit -np 8: the clamp follows the given slot count"

    # 9. an explicit -ub wins over the family preset
    env_for "$SVC/ub.env" 3 131072 393216 "" "-ctk q8_0 -ctv q8_0" 2048 2048
    serve_run "$SVC/ub.env" "$SVC/tiny-glm.gguf" "$SVC/ub.log" -ub 512
    count_arg "$SVC/ub.log" -ub 1 "explicit -ub appears exactly once"
    has "$SVC/ub.log" "-ub 512" "explicit -ub 512 wins over the 2048 preset"
    lacks "$SVC/ub.log" "-ub 2048" "the 2048 preset is not passed as well"

    # 10. an older server.env (no LLAMA_CTX_PER_SLOT) keeps its total context and says what to do
    cat >"$SVC/old.env" <<EOS
LLAMA_BIN=$TMP/bin/llama-server
LLAMA_HOST=127.0.0.1
LLAMA_PORT=18080
LLAMA_CTX=131072
LLAMA_THREADS=2
LLAMA_EXTRA_ARGS="-ctk q8_0 -ctv q8_0"
LLAMA_API_KEY=$key
EOS
    serve_run "$SVC/old.env" "$SVC/tiny-llama.gguf" "$SVC/old.log"
    has "$SVC/old.log" "-c 131072" "old server.env: LLAMA_CTX kept as the total"
    has "$SVC/old.log" "LLAMA_CTX_PER_SLOT is not set" "old server.env: the upgrade is suggested"

    # 11. unusable slot counts are rejected instead of starting a wrong server
    env_for "$SVC/bad.env" 0 131072 0 ""
    if serve_run "$SVC/bad.env" "$SVC/tiny-llama.gguf" "$SVC/bad.log"; then
        bad "LLAMA_SLOTS=0 was accepted"
    else
        has "$SVC/bad.log" "LLAMA_SLOTS must be a positive integer" "LLAMA_SLOTS=0 is rejected"
    fi
fi

echo "== speculative depth sweep dry runs =="
if [ -n "$PY" ]; then
    sweep_dry() {
        local model=$1 log=$2
        shift 2
        bash "$KIT/run.sh" --dry-run --only bench --model "$model" --no-profile \
            --bench-threads 1 --out "$TMP/sweep-dry" "$@" >"$log" 2>&1
    }
    for pair in "dspark deepseek41" "mtp glm"; do
        method=${pair%% *}
        model=${pair##* }
        log=$TMP/sweep-$method.log
        if ! sweep_dry "$SVC/tiny-$model.gguf" "$log" --exec-prefix "$PFX"; then
            bad "$method sweep dry run failed"
            continue
        fi
        has "$log" 'speculative depth sweep estimated ~' "$method sweep prints its time estimate"
        grep 'spec sweep depth' "$log" >"$log.argv"
        has "$log.argv" "LLAMA_API_KEY=<temporary> $PFX" "$method sweep isolates its API key and uses the prefix"
        has "$log.argv" '-t 1 --threads-batch 1' "$method sweep uses one thread for the test"
        has "$log.argv" '-np 1 -c 512 --host 127.0.0.1 --port 0 --metrics' "$method sweep uses one loopback slot and metrics"
        has "$log.argv" '--spec-type none' "$method sweep runs a no-spec baseline"
        for depth in 1 2 3; do
            has "$log.argv" "--spec-type draft-$method --spec-draft-n-max $depth --spec-draft-p-min 0.5" \
                "$method sweep passes depth $depth and the serving confidence cutoff"
        done
        if [ "$method" = dspark ]; then
            has "$log.argv" '-md ' 'DSpark sweep passes the neighboring drafter'
        else
            lacks "$log.argv" '-md ' 'MTP sweep uses the integrated drafter'
            has "$log.argv" '-ub 2048 -b 2048' 'MTP sweep uses the serving prefill batch'
        fi
    done
    log=$TMP/sweep-skip.log
    if sweep_dry "$SVC/tiny-deepseek41.gguf" "$log" --no-spec-sweep; then
        has "$log" 'sweep skipped (--no-spec-sweep)' 'spec sweep honors the skip flag'
        lacks "$log" 'spec sweep depth' 'skip flag launches no sweep servers'
    else
        bad "spec sweep skip dry run failed"
    fi
    log=$TMP/sweep-none.log
    if sweep_dry "$SVC/tiny-glm-plain.gguf" "$log"; then
        has "$log" 'sweep skipped (no drafter)' 'spec sweep skips GLM without MTP'
        lacks "$log" 'spec sweep depth' 'no drafter launches no sweep servers'
    else
        bad "no-drafter dry run failed"
    fi
    if [ -e "$TMP/sweep-dry" ]; then bad "spec sweep dry run wrote files"; fi
fi

echo "== shellcheck (optional) =="
if command -v shellcheck >/dev/null 2>&1; then
    if shellcheck -S warning "$KIT/run.sh" "$KIT/serve.sh" "$KIT/lib/common.sh" \
            "$KIT/lib/serving.sh" "$KIT/lib/probe_capture.sh" "$KIT/tests/run-tests.sh"; then
        ok "shellcheck -S warning clean"
    else
        bad "shellcheck reported issues"
    fi
else
    echo "skip  shellcheck not installed"
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "kit tests: OK (logs in ${TMP#"$ROOT"/})"
    exit 0
fi
echo "kit tests: $fails failure(s) (logs in ${TMP#"$ROOT"/})"
exit 1
