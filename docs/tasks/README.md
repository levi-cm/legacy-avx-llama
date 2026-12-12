# Task specs and lane protocol

One task = one spec file `docs/tasks/NNN-<slug>.md` = one lane = one branch `task/NNN-<slug>` = one PR.
Every lane reads `AGENTS.md`, `docs/DECISIONS.md` (D1–D30, binding), `docs/PLAN.md` and its spec first.

## Lane protocol (all tasks)

1. **Scope.** Do exactly the spec. Anything else you find goes into the PR body under "Follow-ups"; don't fix it.
2. **Worktree.** You work in your own git worktree. Create the branch `task/NNN-<slug>` from the commit
   you start on. Temp files go to `tmp/` inside your worktree (gitignored). Never edit the main checkout
   `C:\Users\alina\levi-cm-projects\legacy-avx-llama` (you may *read* its `.dev/` tools and the shared
   model dir `.dev/models/`).
3. **Builds on PCAlina** (Windows, MSVC): only via `bash scripts/snb-build.sh <build-dir> <targets...>`
   from your worktree, with `<build-dir>` = `.dev/build-snb` inside your worktree. The script holds a
   machine-wide lock (**D35: 1 compile at a time**, `-j4`). It may wait for the slot. Do code reading and analysis
   while you wait, don't start other compilers in parallel. Build only the targets you need.
   Linux cross builds: `C:\rust\zig\zig.exe cc -target x86_64-linux-gnu -march=sandybridge` (counts
   as a compile: hold a slot by running it through the same lock, or keep it to single files).
4. **Load limits (D29).** Every model run, test or benchmark on PCAlina: 1–2 threads (`-t 1`/`-t 2`,
   `--threads-batch 2`, `test-backend-ops` single-threaded). Models: only random-weight tiny same-arch
   GGUFs or real models well under 1B (100–500M preferred). Always wrap long commands in `timeout`.
   Kill every process you started before you finish.
   **Run lock:** every test / SDE / model run goes through
   `bash scripts/oracle-run.sh [--sde] [--timeout SEC] -- <prog> [args]` (machine-wide: **D35: 2 runs at once**; never point
   `SNB_RUN_SLOT_ROOT` at a private dir to get around it;
   `--sde` = under SDE `-snb`). Example: `bash scripts/oracle-run.sh --sde -- .dev/build-snb/bin/test-backend-ops.exe -b CPU -o MUL_MAT -p "type_a=mxfp4"`.
5. **Never (D30):** download or run big models (DSV4.1 Flash, GLM-5.3, anything > 1B); optimize
   disk→RAM streaming / mmap paging / partial offload; claim speed from PCAlina timings. Target speed
   comes only from uiCA / llvm-mca `-mcpu=sandybridge`, port-0 budgets and roofline/bytes-per-token
   models (`docs/research/target-hardware.md`).
6. **MSVC trap:** `/arch:AVX` silently compiles AVX2 intrinsics (e.g. `_mm256_cvtepu16_epi32`, `_mm256_and_si256`)
   into `vpmovzxwd ymm` / `vpand ymm` — no error, no warning (seen in #16). Only SDE `-snb` and the scan catch it:
   run your new code under SDE, keep all integer SIMD 128-bit.
6a. **Bytes rule (memory-bound TG).** Token generation on the target is memory-bound. A weight layout may not add bytes
   per weight for compute's sake: repacks are **byte-neutral** (same bpw as the GGUF type, e.g. keep fp16 block scales
   and convert them per block with `ggml_snb_f16_to_f32_x4` from `simd-fp16-snb.h`, keep packed sub-block scales and
   unpack in the loop) as long as the kernel keeps ≥ 1.5× compute margin over the memory bound (uiCA weights/cycle vs
   the needed rate at 30 GB/s/socket on 8 cores). Any byte increase needs the TG cost from `tools/costmodel.py` in the PR
   and orchestrator approval (cap +3 %). (Seen in #25: +5.6 % bytes = ≈ −5 % GLM TG for no TG gain.)
6b. **Repacks must not slow prompt processing.** A repacked weight can only be read by its repack kernels, so a repack
   format also takes over PP. Show by uiCA that PP at n = 512 is not slower than the plain path (e.g. llamafile tinyBLAS /
   tiled K-quant GEMM) — or ship the repack with its PP GEMM. Keep 5 ≤ n ≤ 16 on the per-column path (spec-decoding batch
   invariance, #27 `GGML_CPU_BATCH_INVARIANT_N`). (Seen in #34: #32's Q8_0 PP loop at 4.44 MAC/cycle.)
7. **ISA oracle on PCAlina:** Intel SDE
   `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\sde-external-10.13.1-2026-07-28-win\sde.exe -snb -- <prog> <args>`.
   Check the exit code. SDE prints a message and stops on an instruction SNB lacks.
   The gate's `tbo.sh --sde-subset` uses small representative repack shapes (task 061), plus
   the dedicated per-format kernel and MXFP4 fused-GLU tests. For changes to a repack layout,
   kernel or dispatch, also run the full repack shape set (not part of the routine gate):
   `bash scripts/oracle-run.sh --timeout 4200 -- bash scripts/tbo.sh --sde-full-repack`.
   The existing `--native-full` remains the unfiltered native numerics suite.
8. **Linux oracle (Athlon X4, Void Linux, weak + shared CPU):** `bash C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/ssh/athlon.sh '<posix script>'`
   runs a script there, `.dev/ssh/athlon-cp.sh <local> <remote>` copies a file. It has gcc, clang,
   cmake, `qemu-x86_64` (always `-cpu SandyBridge`; without it QEMU runs AVX2 fine). Its own CPU has no
   AVX, so AVX binaries run **only** under qemu there. Rules: `nice -n 19`, `-j2`, work only in
   `~/lavx-scratch/<task-id>/`, delete it when done, leave nothing running.
9. **Git/PR.** Commit in small logical commits with clear messages. Never run interactive git (an editor blocks your lane
   forever): always `git commit -m ...`, `git merge --no-edit`, `GIT_EDITOR=true git rebase --continue`. Push your branch to `origin` (credentials: the repo-local gh helper, account levi-cm) and open a PR
   against `main` with `gh pr create`. **Do not merge.** The orchestrator runs the gate, reviews and merges.
   **D35 (PCAlina load cap):** lanes do not run the full `scripts/gate.sh`; run the targeted tests for your change
   (and `tbo.sh` filtered to your ops) through `oracle-run.sh`. The orchestrator runs one full gate at a time.
   Never push to any other remote, never change repo visibility.
10. **PR body = report.** Sections: Summary · Files · Commands run (exact, with trimmed output and exit
   codes) · Oracle results (SDE/QEMU, scan, tests, KLD if numerics) · Budget/model numbers if any ·
   Open questions · Follow-ups. Say plainly what you could not run or verify.
10b. **Disk:** when done, delete your `.dev/build-*` and `tmp/` (PCAlina ran out of disk with ~80 lane build dirs).
11. **Finish** with one line: `PR <url>, head <sha>, gate: <what you ran and its result>`.

## Shared resources

| what | where |
|---|---|
| SDE | `.dev/sde-external-10.13.1-2026-07-28-win/sde.exe` (main checkout) |
| baseline SNB build (main @ M0) | `.dev/build-snb-msvc/bin` (main checkout; read-only for lanes) |
| shared tiny models (random weights, 5 archs × f32/q8_0/q4_0/iq4_nl/q4_k/mxfp4-moe) | `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\tiny\` + `MANIFEST.json` (sha256, params, seed, generator commit). Regenerate: `scripts/tiny-models/gen_tiny.py --probe-bin .dev/build-snb/bin --quantize-bin .dev/build-snb/bin` |
| shared real model (SmolLM2-135M-Instruct, Q8_0 + F16) | `.dev/models/real/` (URL + sha256 in `scripts/tiny-models/real-models.json`) |
| KLD harness (ref build vs test build) | `scripts/kld.sh`; fixed corpus `scripts/tiny-models/kld-text.txt`; details + noise floor in `scripts/tiny-models/README.md` |
| build slots | `.dev/build-slots/` (managed by `scripts/snb-build.sh`) |
| run slots | `.dev/run-slots/` (managed by `scripts/oracle-run.sh`, 2 slots under D35; `slot3`/`slot4` are reserve files) |
| Athlon ssh helpers | `.dev/ssh/athlon.sh`, `.dev/ssh/athlon-cp.sh` |

Quick checks that need no big download (all `-t 1`, seconds each):

```bash
# bit-exactness of a build against itself (expect mean KLD 0, top-1 100 %)
scripts/kld.sh --ref-bin .dev/build-ref/bin --test-bin .dev/build-ref/bin \
    --model ../.dev/models/tiny/tiny-llama-f32-q8_0.gguf --mode bitexact
# numerics of the SNB build vs the scalar reference build (float path: expect ~0)
scripts/kld.sh --ref-bin .dev/build-ref/bin --test-bin .dev/build-snb/bin \
    --model ../.dev/models/tiny/tiny-deepseek41-f32.gguf --mode numerics
# prompt-prefix reuse end to end (append, checkpoint, cache-ram, slot file, --cache-reuse);
# ~2 min per model, servers on loopback, 5/5 cases must pass (task 049)
scripts/oracle-run.sh -- python scripts/prefix-cache-check.py \
    --model ../.dev/models/tiny/tiny-deepseek41-f32-q8_0.gguf
```

The model dir is shared, so lanes must not write there except through the generator
(`C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\` is the one path outside a lane's
worktree a lane may write to, see `docs/tasks/003-tiny-models-kld.md`).

## Task index

| # | slug | wave | depends on | status |
|---|---|---|---|---|
| 001 | gate-scripts | A | – | merged #14 |
| 002 | costmodel | A | – | merged #2 |
| 003 | tiny-models-kld | A | – | merged #37 |
| 004 | fp16-free-audit | A | – | merged #6 |
| 005 | engram-mxfp8 | A | – | merged #7 |
| 006 | topology-autotune-skeleton | A | – | merged #1 |
| 007 | backend-ops-ref-gate | A+ | (001 for wiring) | merged #11 |
| 008 | mxfp4-tg-kernel | B | (003 for KLD) — Opus lane | merged #8 |
| 009 | hier-barrier | B | – | merged #19 |
| 010 | numa-placement-planner | B | (006 schema) | merged #12 |
| 011 | field-kit-v1 | B | (001/006/007 optional) | merged #4 |
| 012 | op-inventory | B | (002/003 optional) | merged #3 |
| 013 | server-defaults | B | – | merged #5 |
| 014 | bf16-snb-paths | B | – | merged #9 |
| 015 | numa-exec | B | (010 plan) — Opus lane | merged #18 |
| 016 | indexer-fused | B | (012 findings) | merged #16 |
| 017 | avx1-tiny-ops | B | (012 findings) | merged #13 |
| 018 | src1-pack-reuse | B | (012 findings) | merged #23 |
| 019 | avx1-src1-quantizers | B | (012 findings) | merged #15 |
| 020 | q8_0-tg-kernel | B | (008 repack framework; coordinate) | merged #32 |
| 021 | costmodel-v2 | B | (002, 012, 004) | merged #10 |
| 022 | fused-moe-gate-up | B/M2 | (008) — Opus lane | merged #17 |
| 023 | backend-ops-repack-mode | B | (008) | merged #24 |
| 024 | numa-planner-v2 | B | (010, 021) | merged #22 |
| 025 | q4_K-tg-kernel | B | (008; 019 for q8_K) | merged #25 |
| 026 | fa-q8_0-decode | B | (013 q8_0 KV default) | merged #28 |
| 027 | scan-object-attribution | B | (001) | merged #70 |
| 028 | tiny-ops-round2 | B | (017) | merged #20 |
| 029 | kit-e2e-qemu | B | (011, 001, 007) | merged #65 |
| 030 | mxfp4-pp-gemm | M3 | (008) | merged #21 |
| 031 | spec-decoding-snb | M4 | (008, 017) — Opus lane | merged #27 |
| 032 | expert-row-shard | M2 | (015, 017, 008) — Opus lane | merged #29 |
| 033 | autotune-apply | M1 | (006, 015, 009) | merged #26 |
| 034 | q6_K-tg-kernel | B | (025 pattern, 019) | merged #31 |
| 035 | iq4-q4_0-tg-kernels | M1 | (008 pattern) | merged #33 |
| 036 | multi-stream-serving | B | (008, 013) | merged #30 |
| 037 | glm-dsa-long-context | B | (016, 026) | merged #35 |
| 038 | op-profile-for-kit | B/M5 | (011, 029, 033) | merged #36 |
| 039 | long-prefill | M3 | — Opus lane | merged #34 |
| 040 | numa-aware-repack | M2 | (018, 029, 008, 032) — Opus lane | merged #42 |
| 041 | fa-decode-kv-split | M3 | (026) | merged #66 |
| 042 | kit-serving-defaults | M1 kit | (027, 030, 011) | merged #85 |
| 043 | q8_0-pp-gemm | M3 | (032, 034) | merged #69 |
| 045 | iq4-q4_0-pp-gemm | M3 | (035) | merged #39 |
| 046 | fa-prefill-residual | invest. | (039) | merged #51 (path ON) |
| 048 | indexer-prefill-gemm | M3 | (016, 039) | merged #50 |
| 049 | prefix-cache | B | (039) | merged #38 |
| 050 | dsv41-drift | M1 check | — Opus | merged #43 |
| 051 | expert-prefetch | M2 | (029) — Opus | merged #40 (no code) |
| 055 | kv-placement | M2 | (018, 029, 041) — Opus | landed via #62 |
| 056 | numa-review | M2 | (018, 019, 026, 029) — Opus | merged #63 |
| 058 | upstream-scan | B | — Opus | merged #41 |
| 059 | mhc-mix-fusion | M2 | (050, 013/020) — Codex | merged #47 |
| 060 | r4-numa-opt-in | M2 | (040 #42, 025, 033, 045) — Codex | merged #49 |
| 061 | tbo-subset-trim | infra | (011, 023) — Codex | merged #44 |
| 062 | mla-kshift | B | (049) — Codex | merged #46 |
| 063 | router-topk-fusion | M2 | (017, 022, 028) — Codex | stopped (< 1 %, #48) |
| 064 | perf-budget-audit | analysis | (002, 021, all merged) — Codex | merged #48 |
| 065 | kernel-margin-audit | analysis | (008…045) — Codex | merged #45 |
| 066 | rmsnorm-quant-fusion | M2 | (018, 019) — Codex | stopped (< 1 %, #48) |
| 067 | numa-plan-at-load | M2 | (010, 024, 040 #42) — Codex | merged #53 |
| 068 | q4k-pp-gemm | M3 | (025, 045) — Codex | merged #58 |
| 069 | q6k-numa-opt-in | M2 | (034, 060) — Codex | merged #54 |
| 070 | indexer-tg-tiling | M2 | (016, 065) — Codex | merged #55 |
| 071 | numa-spec-invariance | M1/M2 | (031, 040, 060) — Codex | merged #60 |
| 072 | engram-mxfp8-e2e | M1 | (005, 003) — Codex | merged #52 |
| 073 | perf-budget-v2 | analysis | (064, all merged) — Codex | merged #56 |
| 074 | fa-edge-review | review | (026, 039, 037, 046) — Codex | merged #97 |
| 075 | mmid-edge-review | review | (008…060, 034) — Codex | merged #59 |
| 076 | numa-plan-kv-engram | M2 | (055 #57, 067 #53) — Opus | merged #62 |
| 077 | graph-reference-review | review | (all graph/fusion work) — Opus | merged #67 |
| 078 | server-lan-review | review | (011, 013, 036, 042) — Opus | merged #64 |
| 079 | server-request-limits | serving | (078 #64) — Opus | merged #71 |
| 080 | glm-latent-norm-eps | model | (077 #67) — Opus | merged #72 |
| 081 | q8_0-r4-3d-wo-a | M3 | (020 #32, 043 #69, 040 #42) — Opus | merged #73 |
| 082 | fa-decode-vacc | M2 | — Astra | merged #75 |
| 083 | q4k-gemv-gcc | M2 | — Astra | merged #86 |
| 084 | glm-mtp-indexer | M2 | — Astra | merged #92 |
| 085 | threadpool-stress | M2 | — Astra | merged #76 |
| 086 | kv-long-context | M2 | — Astra | merged #89 |
| 087 | linux-gate-athlon | infra | — Astra | merged #84 |
| 088 | kit-calibration | analysis | — Astra | merged #82 |
| 089 | gate-wall-time | infra | — Astra | closed #83 (moot under D35) |
| 090 | upstream-scan-2 | infra | — Astra | merged #80 |
| 091 | glm-prefill-sparse | M3 | — Astra | merged #90 |
| 092 | ht-thread-policy | analysis | — Astra | merged #81 |
| 093 | serving-determinism | M2 | — Astra | merged #88 |
| 094 | drafter-numa | M2 | — Astra | merged #78 |
| 095 | owner-run-guide | docs | — Astra | merged #91 |
| 096 | mxfp4-gemv-gcc | M2 | — Sol | closed #77 (< 1 %) |
| 097 | margin-audit-2 | analysis | — Sol | merged #74 |
| 098 | kit-numa-maps | M2 | — Sol | merged #79 |
| 099 | gate-coverage-map | M2 | — Sol | merged #87 |
| 100 | perf-budget-v3 | analysis | — Sol (D36 medium) | merged #93 |
| 101 | numa-local-output-head | M2 | (053, 062) — Sol | merged #94 |
| 102 | fa-decode-shared-sparse-setup | M2 | (066, 075) — Sol | merged #95 |
| 103 | q8_0-r4-pp-schedule | M3 | (043, 081) — Sol | merged #96 |
| 104 | fa-disabled-sink-empty-row | correctness | (074 #97) — Sol | merged #98 |
| 105 | kit-spec-depth-bench | M2 kit | (085, 088, 093) — Sol | merged #99 |
| 106 | fa-prefill-dequant-reuse | M3 | (034, 051, 090) — Sol | stopped < 1 % (#100, analysis) |
| 107 | indexer-inclusive-rates | M3 | (050, 055) — GPT 6.3 Astra | stopped < 1 % (#101, analysis) |
| 108 | kit-sysinfo | M2 | (kit stage 1) — orchestrator | merged #102 |
| 109 | public-readme | docs | (D37) — orchestrator | merged #103 |

Oracle note: `test-backend-ops -b CPU` compares the CPU backend against its own reference mode
(`use_ref`). Without `-b CPU` it skips CPU and tests nothing. Under SDE always filter with `-o`/`-p`.

Repacked kernels (task 023): `test-backend-ops -b CPU --repack -o MUL_MAT,MUL_MAT_ID -p 'type_a=mxfp4'`
(env `GGML_TEST_REPACK=1`) allocates the MUL_MAT/MUL_MAT_ID src0 weights in the CPU extra (repack) buffer
types, like the model loader, and compares them against the plain buffer + `use_ref` reference. The run prints
how many cases really ran repacked and why the others did not, and fails when a type with a repack path got no
repacked case. `GGML_TEST_REPACK_VERBOSE=1` prints the decision per node. Wire it into `scripts/tbo.sh` when
task 007 lands.

Repack formats and NUMA placement (task 040, `docs/research/numa-repack-design.md`): a new SNB repack format must also
work under `--numa replicate`, where its weights live in the NUMA buffer types (`CPU_NUMA_REPL_PACKED` replicas of the
repacked bytes for dense weights, `CPU_NUMA_SHARD` node row ranges for routed experts) instead of its own buffer type.
To plug in:
1. the format's `extra_buffer_type` implements `layout_traits(t)` (= the traits its `init_tensor` installs for `t`);
2. its `tensor_traits` implement `layout_name()`, `repack(t, data, size)` (GGUF layout → `t->data`), `repacked_size(t)`
   and `layout_supports_op(op)` (its `supports_op` minus "src0 is in my buffer"; refuse `view_offs != 0` when rows are
   interleaved);
3. every kernel reads the weight via `ggml_cpu_src_data(params, src0)` → `numa_repl_ok() { return true; }`;
4. MUL_MAT_ID kernels split rows with `ggml_cpu_mmid_work_init` and read experts with `ggml_cpu_mmid_expert_data`, the
   layout keeps row r at `r * nb01` (row interleave divides 64) → `numa_shard_ok() { return true; }`;
5. add the type to `tests/test-numa-repack.cpp` (probe row + bit-identical vs the format's own buffer + poison) and
   show logits byte-identical off vs `GGML_NUMA_FAKE_NODES=2 --numa replicate` in the PR.
A format that skips 3–4 still works: its weights stay x1 in its own buffer type (no node-local copies). Never add a
"step aside under NUMA" guard to `supports_op` (that was #32's stopgap). `GGML_NUMA_TRACE=1` logs each placed weight's
buffer type + layout and, at exit, which buffer type / layout ran which op; `GGML_NUMA_REPACK=0` = placement without
repacked layouts (A/B escape hatch).
