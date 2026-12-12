# Field kit (v1) — build, test and report on the target box

This folder is the **one script** the owner of the 4× Xeon E5-4650 (Cisco C420 M3) box runs.
It probes the machine, installs the build dependencies, builds this llama.cpp fork with
Sandy-Bridge flags, checks that no instruction newer than AVX1 sneaked in, runs the CPU
tests, benchmarks a model if you give it one, prepares a server config with an API key,
and writes a report you can paste into a GitHub issue.

You need: Debian 12/13 or Ubuntu 22.04/24.04 (x86-64), an account that can `sudo`, ~3 GB
free disk, and 30–60 minutes. No prior shell knowledge is required for the default run.

For the first run on the four-socket box, follow the [owner's first-run guide](../docs/OWNER-RUN.md).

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

## System information (JSON)

`sudo bash kit/sysinfo.sh` saves the full system and RAM configuration as one JSON file
(`sysinfo-<host>-<time>.json`, or `--out FILE`). It only reads and needs about a minute:

* **RAM:** every DIMM slot with all its DMI fields (size, type, rank, rated and configured speed,
  voltage, manufacturer, part and serial number), empty slots, memory arrays (ECC type, maximum
  capacity), per-NUMA-node memory and huge pages, EDAC corrected/uncorrected error counters per DIMM.
* **System:** CPU (lscpu, microcode, vulnerabilities, frequency/turbo, caches), NUMA distances, BIOS,
  board and chassis (full `dmidecode`, `lshw`), kernel knobs and `vm.*` sysctls, BMC sensors and event
  log (`ipmitool`), `lm-sensors`, hardware lines from the kernel log, disks, PCI devices, toolchain.
* **Checks:** the kit's known-bad-setting rules (stage 1), plus ECC errors, mixed DIMM speeds or
  parts and BMC memory/thermal events.
* `raw` keeps every captured file verbatim; `availability` says which tool was missing or needed root.

It does not collect network configuration. Without root, the DIMM, `lshw`, IPMI and kernel-log parts
are marked as skipped. The file keeps serial numbers and the host name; `--redact` replaces them
(same rules as the report). `--print-only` lists the commands and writes nothing.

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
| 8 | server | generates an API key, writes `kit/server.env` (mode 600) and `report/server.md`, including the serving defaults (slots, context per slot, KV RAM, speculation + prefill preset for the model family). **Never starts the server.** | < 1 s |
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

For DeepSeek V4.1 with a DSpark drafter or GLM with MTP blocks, stage 7 also measures
draft depths 1, 2 and 3 against a no-spec baseline. Each depth runs three fixed
prompts at 128 greedy generated tokens per prompt in one slot. The kit uses the serving
thread counts unless `--bench-threads` is set, in which case it uses the last entry.
The sweep uses an authenticated loopback server and stops it after each depth.
`--bench-timeout` limits each depth, including the model load. See the estimated added
time with `--dry-run` or opt out with `--no-spec-sweep`. `REPORT.md` shows the acceptance
rate, accepted tokens per verification step, decode throughput and speedup. The report
archive includes `spec-sweep.json` with the raw totals.

Stage 7 also checks real page placement. It loads the primary `--model` in replicate
mode with Q8 KV and the configured slot count and context budget (3 × 128K by
default), or uses the tiny smoke model at context 512. The kit runs a NUMA plan dry
run and then starts a temporary, authenticated loopback server on an ephemeral
port. After loading, it captures `/proc/<pid>/maps`, `/proc/<pid>/numa_maps` and,
when installed, `numastat -p`, then stops the server.

The NUMA page residency table in `REPORT.md` lists the plan's bytes, confirmed
resident pages and off-plan pages by tensor class and Linux node. The counts use base
pages and can include resident huge-page padding. Shared VMAs can limit attribution.
The report shows how many additional pages may be involved when it cannot assign
them to a class and node. Raw evidence is in `report/numa-maps/`. This check runs
independently of `--no-profile` and is skipped with `--exec-prefix` because
qemu-user exposes the emulator's host mappings.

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

`kit/serve.sh` reads `kit/server.env` (generated by stage 8) and starts `llama-server` with the
recommended defaults. Clients must send `Authorization: Bearer <key from kit/server.env>`. The API
key is never printed into `REPORT.md` or the archive, and never passed on the command line — keep
`kit/server.env` private (it is git-ignored).

### What the defaults are (task 042)

The owner runs the server once, so the kit writes the values the research recommends:

| setting | value | why |
|---|---|---|
| parallel slots (`-np`) | **3** | D1: 1–3 parallel streams, 80 % single. One decode step batches one token of every active slot into one ubatch (1.65× aggregate TG on DSV4.1 d26, 1.38× on GLM-5.3 q4k by the cost model) and an idle slot costs nothing |
| context | **3 × 131072 = 393216**, i.e. 128K per stream | D2: 128K–256K must stay fast. `KIT_CTX_PER_SLOT=262144` for 256K per stream |
| KV cache | **`-ctk q8_0 -ctv q8_0`** | D8: the only lossy default this fork allows |
| KV RAM at 3 × 128K | **0.42 GB** (DeepSeek V4.1, 1.06 KB/token) / **19.78 GB** (GLM-5.3, 50.3 KB/token) | `docs/research/multi-stream-serving.md` §7; the figure for your model is in `report/server.md` |
| speculation, DeepSeek V4.1 + DSpark drafter | `--spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-p-min 0.5` | `docs/research/spec-decoding-snb.md` §4: best d = 2–3, `p_min` cuts uncertain draft tails |
| speculation, GLM-5.3 (MTP inside the model) | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.5` | same §4: d = 2 never loses at acceptance ≥ 0.6 |
| n-gram drafting | **off** | only worth it for repetitive output (code edits, quoting the prompt); long drafts lose |
| prompt-processing batch, GLM-5.3 | **`-ub 2048 -b 2048`** | task 039: GLM prefill is its critical path, a 2048-row ubatch models +12–15 % at 8K–256K. DSV4.1 gains ~0.5 % and keeps `-ub 512`. The attention mask is `[n_kv, n_ub]` f16 — 1 GB at 256K context with a 2048 ubatch |
| losslessness guard | `slots × (1 + n_max) ≤ 16` | `GGML_CPU_BATCH_INVARIANT_N` (task 031 §1): a verification batch above it is no longer bit-identical to 1-token decode. The kit clamps `n_max` down (never the stream count) and logs it |

How the kit picks the preset, at start-up, from the model you hand it:

* the **family comes from the GGUF header only** (`general.architecture`: `deepseek41`, `glm-dsa`, or
  anything else → no speculation, no prefill override). No tensor data is read, so a 500 GB model is
  not touched;
* GLM uses MTP only if the file really carries NextN/MTP blocks (`nextn_predict_layers` metadata or
  the `blk.<n-1>.nextn.eh_proj.weight` tensor, the same rule as `llama-server`);
* DeepSeek V4.1 uses DSpark only if a drafter is available: `--draft /path/dspark.gguf` when the kit
  ran, `LLAMA_DRAFT` in `kit/server.env`, or a `*dspark*.gguf` file next to the model;
* an explicit `-np`, `-c`, `-ub`, `-b`, `--spec-type` or `-md` on the `serve.sh` command line (or in
  `LLAMA_EXTRA_ARGS`) wins over the computed value — nothing is passed twice.

`serve.sh` prints what it decided before starting (`serve: ...` lines): slot count × context,
family/arch, the speculation preset or the reason it is off, the clamp, the prefill batch, and the
KV RAM note.

### Changing the defaults

Edit `kit/server.env` (all values are plain variables) or re-run the server stage:

```bash
# 2 streams x 256K, explicit drafter:
KIT_SLOTS=2 KIT_CTX_PER_SLOT=262144 bash kit/run.sh --only server \
    --model /models/your-model.gguf --draft /models/dspark.gguf
# then:
bash kit/serve.sh /models/your-model.gguf
```

`LLAMA_SLOTS`, `LLAMA_CTX_PER_SLOT`, `LLAMA_DRAFT`, `LLAMA_UBATCH`, `LLAMA_BATCH` and
`LLAMA_EXTRA_ARGS` in `kit/server.env` are the knobs; `LLAMA_CTX` (total) is only used when
`LLAMA_CTX_PER_SLOT` is absent (an old `server.env` keeps working and says how to upgrade). Note
(task 036 §6): while two or three slots are active in the same step, a step differs from
single-stream arithmetic by a few float ulps, so fully loaded greedy output is not guaranteed to be
token-identical to serving the requests one at a time. Do **not** add `--no-cont-batching`: the
multi-stream gain only exists because slots batch.

### What the server exposes on the LAN (task 078)

| setting | kit default | what it means |
|---|---|---|
| bind | the box's LAN IPv4, port 8080 (never `0.0.0.0`) | without a key llama-server refuses any non-loopback bind |
| key | 64 hex digits (`openssl rand -hex 32`), `kit/server.env` mode 600, passed in the environment | compared in constant time; never in argv, `/props` or the report; the server log shows only its last 4 characters |
| routes without the key | `/health`, `/v1/health`, the web UI's static files | everything else needs the key, unknown paths too (401, not 404) |
| off unless you add the flag | `/metrics`, `POST /props`, slot save/restore, tools/MCP/CORS proxy, `--connect` tunnel, router mode | |
| off unless you add `--slots` (task 079) | `GET /slots` | when on: token counts, sampling settings and state per slot, never the prompt or the generated text |
| on for every key holder | `GET /props` (model path, chat template) | |
| slots / context | 3 slots × 128K each (`-np 3`, `-c 393216`, D1/D2) | an idle slot costs nothing; concurrent requests no longer split one pool |
| longest prompt | the context (128K): a longer prompt is rejected before any prefill | a full 128K prefill takes hours on the box |
| longest answer | `-n` is a hard cap (task 079): a request's `max_tokens` / `n_predict` can only lower it. The kit passes no `-n` (= `-1`, no cap), so an answer stops at the context end | without `-n` one runaway request can generate for ~4 h and fill the KV pool the other slots need: add e.g. `-n 16384` to `LLAMA_EXTRA_ARGS` in `kit/server.env` |
| client disconnect | stops the request | except streams with `X-Conversation-Id` (resumable): those run to the end; `DELETE /v1/stream?conv_id=…` stops them |
| `n_probs` / `logprobs` / `top_logprobs` | capped at 20 per token (`--n-probs-max 20`, task 079); a larger request is clamped, not rejected | `--n-probs-max N` in `LLAMA_EXTRA_ARGS` raises it |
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
--draft PATH          DSpark drafter GGUF for stages 7 and 8
                      (default: a *dspark*.gguf next to --model, or none)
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
--bench-timeout SEC   default 900 per llama-bench run, sweep depth or NUMA snapshot
--bench-threads LIST  default: nproc/8,nproc/4,nproc/2,nproc
--bench-preset P      quick (pp512/tg32) or full (pp4096/tg128)
--no-spec-sweep       skip the speculative depth sweep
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
* `kit/lib/serving.sh` — the serving defaults both `run.sh` (stage 8) and `serve.sh` use: the
  family → speculation/prefill preset table, the `slots × (1 + n_max) ≤ 16` clamp, the KV RAM note
  (tasks 042, 039). `kit/lib/gguf_info.py` reads a GGUF *header* (metadata + tensor table, no tensor
  data, stdlib only) and prints `arch/name/nextn/block_count/mtp_tensor/family`.
* `kit/lib/probe_capture.sh` — stage 1a: read-only capture, one file per fact.
  `kit/lib/probe.py` — stage 1b: parsing + the known-bad-setting rules from
  `docs/research/target-hardware.md` §2.4/§5. Pure function of a raw directory, so the
  committed fixtures under `kit/tests/fixtures/` test it without hardware.
* `kit/lib/report.py` — stage 9: redaction pass, then `REPORT.md`.
* `kit/sysinfo.sh` + `kit/lib/sysinfo.py` — standalone system/RAM JSON (task 108); reuses the stage 1
  capture and parser, and `kit/tests/test_sysinfo.py` tests it on fixtures.
* `kit/serve.sh` — starts the configured server using `kit/server.env`.
* `bash kit/tests/run-tests.sh` — shell/Python syntax, fixture tests for probes, redaction,
  exec-prefix rendering and GGUF headers, offline checks of the server arguments and API-key
  handling, and plain and prefixed dry runs that must write nothing. No hardware or build needed.

Not in v1 (detected and reported as "not available"): KLD/perplexity quality checks and any
NUMA placement plan. The tiny-model smoke test needs either `--tiny-model PATH` or the task-003
generator `scripts/tiny-models/gen_tiny.py`; `scripts/tbo.sh` and `scripts/gate.sh` are used when
present in the tree.
