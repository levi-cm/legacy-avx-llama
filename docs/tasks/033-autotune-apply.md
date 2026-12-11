# 033 — Autotune v1: kernel/thread measurements in `llama-snb-tune --quick` + the engine applies the profile

M1 (D6, D13) · branch `task/033-autotune-apply` · builds on #1 (`llama-snb-tune`, profile schema v1), #18 (`--numa replicate`),
#19 (hierarchical barrier), #8 (MXFP4 kernel).

## Why
D13: M1 = "… basic kernels + autotune". `llama-snb-tune --quick` (#1) measures topology, BW, latency and barrier cost and
writes a profile JSON — but nothing reads it, and it does not measure the choices the engine actually has to make on the
target: threads per node (8 cores → 4/6/8), hyperthreading on/off for TG (memory-bound GEMV often prefers 1 thread/core on
SNB, PP may like HT), NUMA mode (`distribute` vs `replicate`), barrier mode (`flat` vs `hier`), prefetch distance for the
#8 kernel (lane note: 1 KB untested on the target).

## Work
1. **Measurements (`--quick`, ≤ 5 min on the target, D6)** added to `tools/snb-tune/`: a TG micro-benchmark that runs the
   real SNB kernels on synthetic weights placed per node (MXFP4 R4 GEMV from #8; Q8_0 / Q4_K repack kernels if merged,
   else the plain `vec_dot`) for threads-per-node ∈ {4, 6, 8, 8×HT} and reports weights/s and GB/s per node; barrier
   flat vs hier at the chosen thread count (reuse #1's microbench or call the engine's `ggml_barrier` through a tiny graph);
   prefetch distance sweep if the kernel exposes it (env/param; else list as follow-up). Schema v2 = v1 + a `tuning`
   section (`threads_per_node`, `ht_tg`, `ht_pp`, `numa_mode`, `barrier`, `prefetch`, measured numbers, timestamp), JSON
   Schema + `PROFILE.md` updated, v1 files still accepted.
2. **Engine applies it**: `--tune-profile FILE` (common arg, also env `LLAMA_TUNE_PROFILE`) for llama-cli/-server/-bench;
   when given (and when the kit's default location exists), sets `-t`/`-tb`, the NUMA strategy, `GGML_BARRIER`, CPU pinning
   per node (cores, HT siblings from the topology section) unless the user passed explicit flags (explicit flags win; log
   what was applied and why). Dev/Windows: profile with 1 node → nothing NUMA-specific applied.
3. **Kit**: `kit/run.sh` tune stage writes the profile to the kit's default location and `kit/serve.sh` passes
   `--tune-profile` (coordinate with lane 029, which is editing the kit: keep kit edits minimal and rebase).

## Oracle / proof
- Fixture tests: profile v1 and v2 parse; the engine-side policy function (pure: profile + user flags → settings) unit-tested
  on the 4-node target fixture and the 1-node fixture (`tools/snb-tune/tests/fixtures`).
- SDE: `llama-snb-tune --dev --max-threads 2` (new sections present, JSON validates) and `llama-cli --tune-profile <dev
  profile> -t 1 …` on a tiny model (`.dev/models/tiny/`) under SDE via `bash scripts/oracle-run.sh --sde -- ...`.
- QEMU on the Athlon (`.dev/ssh/athlon.sh`, nice, `~/lavx-scratch/033/`, delete after): `--dev` run under
  `qemu-x86_64 -cpu SandyBridge`; target-runtime estimate of `--quick` (arithmetic from loop sizes + target BW) ≤ 5 min.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock; note: builds are `GGML_OPENMP=OFF` now so the
  engine's own threadpool runs), runs via `scripts/oracle-run.sh` (lock), ≤ 2 threads on PCAlina. No dev-hardware number is a
  target claim (D30); the micro-benchmarks only produce numbers when run on the target.

## Done when
`--quick` measures the engine's real choices, the profile v2 is applied by the engine and the kit, tests green.
