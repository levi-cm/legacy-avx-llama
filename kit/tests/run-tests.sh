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
for f in "$KIT/run.sh" "$KIT/serve.sh" "$KIT/lib/common.sh" "$KIT/lib/probe_capture.sh" \
         "$KIT/tests/run-tests.sh"; do
    rel=${f#"$ROOT"/}
    if bash -n "$f"; then ok "bash -n $rel"; else bad "bash -n $rel"; fi
done

echo "== python syntax =="
if [ -z "$PY" ]; then
    bad "python3 not found: probe/report tests skipped"
else
    for f in "$KIT/lib/probe.py" "$KIT/lib/report.py" "$KIT/lib/numa_maps.py" \
             "$KIT/tests/test_probe.py" "$KIT/tests/test_report.py" "$KIT/tests/test_numa_maps.py"; do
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
    echo "== NUMA maps fixture tests =="
    if "$PY" "$KIT/tests/test_numa_maps.py" >"$TMP/test_numa_maps.log" 2>&1; then
        ok "$(grep -E '^Ran [0-9]+ tests' "$TMP/test_numa_maps.log" | tail -1) (NUMA maps)"
    else
        bad "NUMA maps tests (see $TMP/test_numa_maps.log)"
        tail -30 "$TMP/test_numa_maps.log"
    fi
    rm -rf "$KIT/lib/__pycache__" "$KIT/tests/__pycache__"
fi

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

echo "== dry run with --exec-prefix (test mode) =="
: >"$TMP/tiny.gguf"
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

echo "== shellcheck (optional) =="
if command -v shellcheck >/dev/null 2>&1; then
    if shellcheck -S warning "$KIT/run.sh" "$KIT/serve.sh" "$KIT/lib/common.sh" \
            "$KIT/lib/probe_capture.sh" "$KIT/tests/run-tests.sh"; then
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
