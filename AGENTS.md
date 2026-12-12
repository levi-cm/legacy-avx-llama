# AGENTS.md

Rules for every coding agent on this repo (Claude, Codex, Pi/DeepSeek). Read fully before work.

## What this is
CPU-only llama.cpp fork for ONE machine class: 4 × Xeon E5-4650 (Sandy Bridge-EP), 4 NUMA nodes,
DDR3-1333, Linux. Goal: fastest batch-1 token generation + good prompt processing for big MoE
models (DeepSeek V4.1 Flash first, GLM-5.3), without quality loss. Background: `docs/research/`,
owner decisions: `docs/DECISIONS.md`, upstream rules: `UPSTREAM.md`.

## Theoretical speed (modelled, not measured)
These numbers come from `tools/costmodel.py` and `docs/research/perf-budget-v3.md` (2026-12-12). **Nothing here has
been measured on the target.** Quote them only as "modelled, unconfirmed until a run on the real hardware".

| Token generation, 128K context, 32 threads | This fork | Stock llama.cpp, pages interleaved over all sockets | Stock, weights on one socket |
|---|---|---|---|
| DeepSeek V4.1 Flash | 7.77 t/s | 5.19 t/s → fork **≈ 1.5×** | ≈ 2.3 t/s → **≈ 3.3×** |
| GLM-5.3 (Q4_K class) | 3.78 t/s | 2.83 t/s → fork **≈ 1.3×** | ≈ 1.3 t/s → **≈ 3×** |

- **Range: about 1.3× to 3× faster token generation than stock llama.cpp,** depending on how stock is started.
- The interleaved column is the cost model's `naive` placement (`numactl --interleave=all`). It is a lower bound for the
  fork's advantage, because it gives stock this fork's kernel speed and cheaper synchronization.
- The one-socket column is hand arithmetic, not a cost-model run: bytes per token ÷ one socket's ~30 GB/s.
- Share of the memory-bandwidth ceiling: DeepSeek 83–85 %, GLM 74–83 %.
- Prompt processing against stock is not modelled. A larger gap is expected but unquantified; a guess is ≥ 2×.
  The fork's modelled prompt speed: DeepSeek 75–80 t/s, GLM 15–20 t/s.
- Speculative decoding (DSpark, DeepSeek) adds 1.27–1.43× on top, depending on acceptance. GLM MTP adds 1.02–1.07×.
- GGUF tensor types without a tuned SNB kernel, e.g. Q5_K, run on the regular path. Mixed quants such as `Q4_K_XL` then
  gain less than these presets.

## Hard rules
- **Public repo** (owner decision D37, 2026-12-12). Never push to an upstream remote (ggml-org/llama.cpp,
  ik_llama.cpp, ...). Never commit secrets, real API keys, host credentials or personal data. Tests use fake keys only.
- **Sandy Bridge ISA only:** AVX (256-bit float), SSE4.2, SSSE3, POPCNT, AES, PCLMUL.
  Forbidden in target code: AVX2, FMA, F16C, BMI1/2, LZCNT, MOVBE, AVX-512, AMX, VNNI.
  Integer SIMD is 128-bit only. No fp16 conversion instructions → use bf16/fp32 scales.
  Every target (Linux) binary must pass `docs/toolchain/snb_scan.py` (forbidden-instruction scan).
- **No performance claims from dev hardware.** Dev machines (Zen/Haswell/…) only give relative
  numbers for the same kernel. Target speed comes from uiCA / llvm-mca `-mcpu=sandybridge`,
  port-0 budgets and the roofline numbers in `docs/research/target-hardware.md`.
- **Correctness first:** each kernel has a scalar reference + test; tests must pass under an ISA
  oracle (Intel SDE `-snb` on Intel/Windows hosts, `qemu-x86_64 -cpu SandyBridge` on Linux).
  Quality changes need a KLD/perplexity check vs. the reference path.
- **Lossless by default.** Only KV cache Q8 is an allowed lossy default. Quant floor is Q4.
- **No new AVX2/AVX-512/GPU paths.** Don't keep non-x86 arch code alive for its own sake.
- **Small scoped changes:** one task → one branch → one PR. Report exactly what you ran + output.

## Merge gate (auto-merge when all pass) — run `bash scripts/gate.sh`
1. Build with SNB flags (README) succeeds, no new warnings in touched files.
2. `snb_scan.py` clean on Linux (target) builds. On MSVC dev builds, hits from runtime-dispatched
   CRT/STL code (`__isa_available`-guarded AVX2, e.g. `msvcprt.lib` vector algorithms) are WARN and
   SDE `-snb` decides; hits inside project objects still fail.
3. Unit/kernel tests pass under the ISA oracle (incl. `scripts/tbo.sh --sde-subset`).
4. Quality check (KLD vs reference) for anything touching numerics.
5. Reviewed by the orchestrator (Opus).

## Dev hosts
- **PCAlina** (Windows, main dev): repo at `C:\Users\alina\levi-cm-projects\legacy-avx-llama`.
  Must never be restarted; nothing that needs a reboot (no WSL install). Other projects run here
  too: builds `-j4` max, `timeout` long commands, clean up processes.
  - **Load cap (D35, 2026-12-11, until the owner raises it):** this project's total sustained load stays at
    about 8 of the 12 cores or less, leaving at least 4 cores and 4 GB RAM free for other projects.
    - Only one compile at a time, at `-j4`.
    - Only one full `scripts/gate.sh` run (or stacked gate train) at a time. Lanes do not run the full gate:
      the orchestrator does.
    - Before starting a build or gate, check the load. If it is high (Windows: CPU busy above ~75 %, i.e.
      load1 above 9), wait for the current job to finish; don't poll.
  - Builds: only via `scripts/snb-build.sh` (machine-wide lock: 1 compile, `-j4`; `SNB_BUILD_SLOTS` default 1).
  - Test/oracle/model runs: via `scripts/oracle-run.sh [--sde] -- <prog>` (machine-wide lock: 2 runs at once).
    - Never point `SNB_RUN_SLOT_ROOT` / `SNB_SLOT_ROOT` at a private directory to get around the shared locks.
    - The plain files `.dev/build-slots/slot2` and `.dev/run-slots/slot3`/`slot4` stop older copies of the
      scripts from using more slots. Don't delete them.
  - Models (D29): only random-weight tiny same-arch GGUFs or real models well under 1B
    (≈100–500M preferred). Nothing heavier.
  - Threads (D29): every model run, test or benchmark uses 1–2 threads (`-t 1`/`-t 2`,
    `--threads-batch 2`, test-backend-ops single-threaded) so other agents keep working.
  - Intel SDE (ISA oracle): `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\sde-external-10.13.1-2026-07-28-win\sde.exe -snb -- prog`.
  - Python with numpy (tiny-model fixture generators): PCAlina's default `python` has no numpy. Use the
    project-local venv `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\pyenv\Scripts\python.exe`
    (Python 3.12 with numpy, pyyaml, tqdm and requests = the gguf-py deps; the gate's serving-determinism step picks it up automatically; recreate: `py -3.12 -m venv .dev/pyenv` + `pip install numpy pyyaml tqdm requests`). Don't `pip install`
    into the system Pythons.
- **DESKTOP-PBJLEUE WSL Debian:** Linux + NUMA code paths (fake NUMA / qemu `-numa`). Stop
  anything you started there when done.
- **Athlon X4 (Linux):** QEMU SandyBridge ISA oracle + uiCA cost model. Weak CPU: `nice`, `-j2`.

## Resource rules (all hosts)
- Cap output (`| head -200`), no unbounded searches of home dirs or agent history stores
  (`~/.claude`, `~/.codex`, `~/.pi`, `~/.local/share/opencode`, `~/.t3`).
- No polling loops, no daemons left running, no system changes (drivers, services, PATH).
- Temp files in `tmp/` inside your worktree (gitignored). Dev models: < 4B params only.
