# Field kit (v1) — build, test and report on the target box

This folder is the **one script** the owner of the 4× Xeon E5-4650 (Cisco C420 M3) box runs.
It probes the machine, installs the build dependencies, builds this llama.cpp fork with
Sandy-Bridge flags, checks that no instruction newer than AVX1 sneaked in, runs the CPU
tests, benchmarks a model if you give it one, prepares a server config with an API key,
and writes a report you can paste into a GitHub issue.

You need: Debian 12/13 or Ubuntu 22.04/24.04 (x86-64), an account that can `sudo`, ~3 GB
free disk, and 30–60 minutes. No prior shell knowledge is required for the default run.

## Quick start

```bash
git clone https://github.com/levi-cm/legacy-avx-llama.git
cd legacy-avx-llama
bash kit/run.sh --yes
```

`--yes` only means "yes, install the apt packages". When it is done it prints the two files
that matter:

* `report/REPORT.md` — read it, then **paste it into a new issue** in the private repo
  (`levi-cm/legacy-avx-llama`). The issue title should be `Field report: <machine>`.
* `report/report.tar.gz` — **attach it to the same issue** (logs, raw probe data, bench
  results). It does not contain the API key.

Nothing is written outside the checkout except the apt packages. If you want to see what the
script would do first, run it once with `--dry-run` — it prints every command and changes
nothing.

## What it does

| # | stage | what happens | rough time |
|---|---|---|---|
| 1 | probe | CPU flags, NUMA topology and distances, DIMM speed, BIOS/board, kernel knobs (numa_balancing, THP, governor, C-states), RAM/disk. Flags known-bad settings with the BIOS/kernel fix. | < 1 min |
| 2 | deps | `apt-get install build-essential cmake git python3 python3-numpy numactl` (skipped without `--yes`, or with `--skip-apt`) | 1–5 min |
| 3 | build | cmake Release, `-march=sandybridge`, `GGML_NATIVE=OFF`, AVX2/FMA/F16C/BMI2/AVX-512 off, into `build-kit/` | 5–20 min |
| 4 | scan | `docs/toolchain/snb_scan.py` over every built binary: rejects AVX2/FMA/F16C/BMI/LZCNT/AVX-512 | < 1 min |
| 5 | tests | `test-quantize-fns` + `scripts/tbo.sh --native-subset` (CPU backend vs its own reference implementation) + `scripts/gate.sh --quick` as a cross-check | 5–15 min |
| 6 | tune | `llama-snb-tune --quick` → `report/profile.json` (`--dev` under an exec prefix); says "not available in this version" until that tool lands | 0–5 min |
| 7 | bench | tiny-model smoke test (`--tiny-model PATH` or `scripts/tiny-models/gen_tiny.py`); with `--model`: `llama-bench` TG/PP for several thread counts and NUMA modes; then a short decode run with the per-op profiler for every {`--numa distribute`, `--numa replicate`} x {barrier flat, hier} combination → `report/op-profile/` | 3–25 min |
| 8 | server | generates an API key, writes `kit/server.env` (mode 600) and `report/server.md`. **Never starts the server.** | < 1 s |
| 9 | report | redacts host name/IP/serials, writes `report/REPORT.md` + `report.tar.gz` | < 1 s |

A stage that fails does not stop the kit; the report says which stage failed and why. Only a
failed **build** stops the chain (there is nothing left to test).

## Benchmarking a real model (optional but very useful)

```bash
bash kit/run.sh --yes --model /models/DeepSeek-V4.1-Flash-Q4.gguf
```

That runs `llama-bench` (prompt processing + token generation) for `nproc/8, nproc/4,
nproc/2, nproc` threads, once normally, once with `numactl --interleave=all`, and once bound
to CPU/memory node 0. Each run has a hard time limit (`--bench-timeout`, default 900 s).
These are real numbers from the real box — that is exactly what we cannot measure anywhere
else.

Stage 7 then profiles a short decode run (`--profile-tokens`, default 32) with `GGML_CPU_PROFILE=1`
for `--numa distribute` and `--numa replicate`, each with `GGML_BARRIER=flat` and `hier`, at the
tuned thread count (from `report/profile.json`, else the largest `--bench-threads` entry). Each run
writes `report/op-profile/<tag>-<numa>-<barrier>.json|.md`: time and achieved GB/s per op and
weight type, the barrier/idle share and the straggler share, per layer role. `REPORT.md` gets a
summary; `tools/costmodel/calibrate.py` compares a profile with the cost model. `--no-profile`
skips these runs.

### What to send back for calibration

- Run the kit natively on the E5-4650 box with `--model` pointing to the GGUF you want to measure.
  Use the default redaction and leave per-op profiling enabled. For a repeat run, use `--out`
  with a fresh directory so the archive contains measurements from that run.
- Paste `report/REPORT.md` into the private field-report issue and attach the complete
  `report/report.tar.gz` from the same run. The calibrator needs `kit-run.txt`, `probe.json`,
  `profile.json`, and the raw `op-profile/*.json` files. The archive also carries the unprofiled
  `bench/*.md` results and NUMA self-checks for interpreting the comparison.
- In the issue, identify the exact GGUF release and quantization, and mention any BIOS or NUMA
  settings you changed for the run. Keep `kit/server.env` private.

See the [cost model calibration workflow](../tools/costmodel/README.md#calibrating-from-the-field-kit-task-088)
for the commands that consume the archive.

## Starting the server afterwards

```bash
bash kit/serve.sh /models/your-model.gguf
```

`kit/serve.sh` reads `kit/server.env` (generated by stage 8: LAN bind address, port 8080,
API key, `-ctk q8_0 -ctv q8_0`, 128K context, D2) and starts `llama-server`. Clients must send
`Authorization: Bearer <key from kit/server.env>`. The API key is never printed into
`REPORT.md` or the archive — keep `kit/server.env` private (it is git-ignored).

### What the server exposes on the LAN (task 078)

| setting | kit default | what it means |
|---|---|---|
| bind | the box's LAN IPv4, port 8080 (never `0.0.0.0`) | without a key llama-server refuses any non-loopback bind |
| key | 64 hex digits (`openssl rand -hex 32`), `kit/server.env` mode 600, passed in the environment | compared in constant time; never in argv, `/props` or the report; the server log shows only its last 4 characters |
| routes without the key | `/health`, `/v1/health`, the web UI's static files | everything else needs the key, unknown paths too (401, not 404) |
| off unless you add the flag | `/metrics`, `POST /props`, slot save/restore, tools/MCP/CORS proxy, `--connect` tunnel, router mode | |
| on for every key holder | `GET /slots` (shows the prompts in flight), `GET /props` (model path, chat template) | `--no-slots` hides `/slots` |
| slots / context | 4 slots (server default), one 128K KV pool shared by them | one request may use all 128K |
| longest prompt | the context (128K): a longer prompt is rejected before any prefill | a full 128K prefill takes hours on the box |
| longest answer | **no cap**: a request's `max_tokens` wins over `-n`; generation stops when the context is full | one runaway request can generate for ~4 h and fill the KV pool the other slots need |
| client disconnect | stops the request | except streams with `X-Conversation-Id` (resumable): those run to the end; `DELETE /v1/stream?conv_id=…` stops them |
| `n_probs` / `logprobs` | **no cap** (up to the vocabulary per token) | large values cost RAM per generated token |
| HTTP | 3600 s read/write timeout, request body ≤ 100 MB, CORS `*` | a browser page cannot use the API without the key |

Anyone who has the key can keep the box busy for hours. Give the key only to your own clients, keep the
port closed to the internet (no port forwarding) and limit it to your LAN subnet in the firewall. To
change the key: `bash kit/run.sh --only server --new-key`, then restart `kit/serve.sh`.

## Privacy

By default the kit redacts, in every file under `report/`:

* the host name,
* private IPv4 addresses (10.x, 192.168.x, 172.16–31.x) and the box's own LAN address,
* MAC addresses,
* serial numbers, asset tags, UUIDs,
* the generated API key.

Use `--no-redact` if you need the raw values locally (then do not post the report publicly).

## Options

```
--yes                 install apt packages without asking
--model PATH          benchmark this GGUF in stage 7
--tiny-model PATH     tiny GGUF for the stage-7 smoke test (no generator needed)
--exec-prefix CMD     TEST-ONLY: run every built binary through CMD (e.g. a QEMU prefix)
--skip-apt            never touch the package manager
--out DIR             report directory (default: report/)
--dry-run             print every command, change nothing
--no-redact           keep host names/IPs/serials in the report
--new-key             regenerate kit/server.env even if it exists
--only LIST           run only these stages (names or numbers, e.g. --only probe,report)
--skip LIST           skip these stages
--jobs N              build parallelism (default: nproc)
--test-jobs N         test-backend-ops workers (default: 4)
--build-timeout SEC   default 3600
--test-timeout SEC    default 1800
--bench-timeout SEC   default 900 per llama-bench run
--bench-threads LIST  default: nproc/8,nproc/4,nproc/2,nproc
--bench-preset P      quick (pp512/tg32) or full (pp4096/tg128)
--profile-tokens N    decode tokens per per-op profile run (default: 32)
--no-profile          skip the per-op profile runs
--no-sudo             never use sudo (dmidecode and apt are skipped)
```

## For us (developers)

### Test mode: running the kit where the CPU is not Sandy Bridge

The target box runs the built binaries natively. A dev box that lacks AVX (or builds for the
target but cannot execute AVX1) can rehearse the *whole* kit by putting an emulator in front of
every built binary:

```bash
KIT_EXEC_PREFIX="qemu-x86_64 -cpu SandyBridge" bash kit/run.sh --skip-apt --yes \
    --tiny-model /path/tiny.gguf --model /path/small.gguf
```

or `--exec-prefix "qemu-x86_64 -cpu SandyBridge"` (same thing, on the command line). The
prefix defaults to empty, so the real-box behaviour is unchanged. In this mode:

* `test-quantize-fns`, `llama-snb-tune`, `llama-cli` and `llama-bench` are executed through the
  prefix; `scripts/tbo.sh` gets a wrapper as `--bin` so its `test-backend-ops` runs through it too;
* `uname`/`lscpu`/`/proc` still describe the *host*: the probe reports a missing AVX as **info**
  (it is expected here), not as a blocker, and the report marks the run as TEST MODE;
* `llama-snb-tune` switches to `--dev --max-threads 2` (tiny buffers) because emulated wall
  times are meaningless;
* `scripts/gate.sh` is called with `--no-oracle` (its own oracle would bypass the prefix); the
  ISA scan still runs on the real binaries.

Do **not** use numbers from such a run as target performance (AGENTS.md, D30).

### Files
* `kit/run.sh` — stages, logging (`report/logs/NN-stage.log`), `report/status.tsv`,
  `report/commands.log` (every command, copy-pasteable).
* `kit/lib/probe_capture.sh` — stage 1a: read-only capture, one file per fact.
  `kit/lib/probe.py` — stage 1b: parsing + the known-bad-setting rules from
  `docs/research/target-hardware.md` §2.4/§5. Pure function of a raw directory, so the
  committed fixtures under `kit/tests/fixtures/` test it without hardware.
* `kit/lib/report.py` — stage 9: redaction pass, then `REPORT.md`.
* `kit/serve.sh` — the only thing that starts `llama-server`; reads `kit/server.env`.
* `bash kit/tests/run-tests.sh` — shell/python syntax, 41 unit tests (fixtures + redaction +
  exec-prefix rendering), `--dry-run` smoke tests (plain and `--exec-prefix`) that must write
  nothing. No hardware and no build needed.

Not in v1 (detected and reported as "not available"): KLD/perplexity quality checks and any
NUMA placement plan. The tiny-model smoke test needs either `--tiny-model PATH` or the task-003
generator `scripts/tiny-models/gen_tiny.py`; `scripts/tbo.sh` and `scripts/gate.sh` are used when
present in the tree.
