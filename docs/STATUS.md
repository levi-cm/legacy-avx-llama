# STATUS

Updated by the orchestrator on every merge. Plan: `docs/PLAN.md`. Tasks: `docs/tasks/`.

## M1 — done (2026-12-11)

D13: runs correctly on the target, AVX1-clean, NUMA-aware load, basic kernels + autotune. What that means today:

- **Correctness**: every kernel has a scalar reference + test under Intel SDE `-snb` (gate, ~33 steps incl. `tbo.sh --sde-subset`
  597 cases); speculative decoding bit-exact for verify batches ≤ 16 tokens on 1/2/4 (fake) NUMA nodes for every format (#27, #59,
  #60); graphs checked against the published DSV4.1 / GLM-5.3 reference code node by node (#67, 1 GLM bug fixed); quality = equal
  distance to the F32 truth (`kld-truth.sh`) for every numerics change; Engram MXFP8 end to end (#52).
- **AVX1-clean**: MSVC gate scan + SDE; Linux: `linux-syntax-check` gate step (#68 class) and the kit's ELF scan (one reviewed
  exception: dr_flac `rep bsr` in libmtmd).
- **NUMA-aware load** (`--numa replicate`): dense replicas (packed for every SNB R4 format), routed experts row-sharded, KV caches
  replicated, Engram table row-split, all planned at load with a per-node RAM check before allocation (#18, #29, #42, #49, #54, #53,
  #62); restricted runs (numactl/taskset/cgroups) handled, `NUMA-CHECK` self-checks in the kit report (#63).
- **Kernels** (byte-neutral R4 repacks, AVX1 float + 128-bit int): MXFP4, Q8_0, Q4_K, Q6_K, Q4_0, IQ4_NL, IQ4_XS for TG and PP;
  FA decode (heads-as-columns + KV-range split) and prefill paths, sparse DSA column walk, fused indexer + prefill tile, mHC fusion.
- **Autotune** (#26) + **field kit** (#4, #36, #65: probe → build → scan → tests → tune → bench → server → report, rehearsed end to
  end on Linux under QEMU SandyBridge on the Athlon).
- **Modelled target speed** (D30, `docs/research/perf-budget-v2.md`, before #55/#58/#66/#69): TG @128K/32T DSV4.1 d26 8.43 t/s (91 % of
  the byte ideal), GLM-5.3 q4k 3.79 t/s (75 %); cold PP @128K 62 / 13.6 t/s. Merged since: +4 % GLM TG (#66), +1.4 % (#55), +2 % (#54),
  +14 % GLM PP (#58); #69 (+30 % DS PP) in the gate.
- **Next for the owner**: run the kit on the box (`kit/README.md`); its report calibrates the cost model. Open choices: server answer
  cap / `n_probs` cap / `--no-slots` (#64), GLM latent-norm eps 1e-5 vs 1e-6 (#67, references disagree).

## Milestone: M0 (setup) → M1

### Done
- 2026-12-12 · **109 merged (#103), D37: the repo is going public** (owner) so testers with the target hardware can run the kit.
  - The README opens with a visual summary: badges, target, what's inside, a NUMA diagram, a status table and a 3-command try-it.
  - AGENTS.md gains the note "Theoretical speed (modelled, not measured)": about 1.3× to 3× token generation vs stock llama.cpp.
  - The guides drop the private-repo wording.
  - Pre-publication scan of all branches: no secrets. Windows paths/host name of the dev PC remain in docs and history (owner's call).
- 2026-12-12 · **108 merged (#102)**, owner request. `sudo bash kit/sysinfo.sh` saves the full system and RAM configuration as one
  JSON file. It is read-only and records:
  - every DIMM slot with all DMI fields, empty slots, ECC type, per-node memory and EDAC CE/UE counters per DIMM;
  - full dmidecode/lshw, the CPU, NUMA and kernel knobs, IPMI sensors and event log, hardware lines from dmesg, disks, PCI and
    the toolchain;
  - the probe checks plus ECC, DIMM-mix and BMC-event checks, and every raw capture.
  `--redact` makes a shareable copy. It is step 2 of `docs/OWNER-RUN.md`. Kit tests: 152 ok. Real run on the Athlon without root.
  **Branch audit (owner request):** every merged PR's branch matches what was merged, and there are 0 open PRs. All other
  unmerged branches are either pre-rebase copies of merged work or deliberate stops (055 via #62; 063, 066 and 096 < 1 %;
  089 moot). main holds everything to test on the box. The 9 local-only branches were pushed as `archive/local-*` backups.
- 2026-12-12 · **107 stopped under the 1 % rule (#101, analysis only, merged)**, GPT 6.3 Astra. Inclusive DSA indexer loops (FP32 dot +
  conversion + weighted-ReLU epilogue), GLM at 128K: PP +0.53 % (GCC prototype) / +0.64 % (hand schedule), TG +0.28 % / +0.51 %; both
  below 1 %. Kernels unchanged; 6 cost-model sensitivities and `docs/research/indexer-inclusive-rates.md`. **The v3 small-lever list is
  now exhausted**: the remaining items are below 1 % (FA prefill reuse, indexer, router/RMSNorm) or 0 % for the presets (Q6_K PP 6b).
  The one large open lever, draft depth selection (+5–6 % in some acceptance tiers), waits on the kit's spec sweep (#99) from the box.
- 2026-12-12 · **106 stopped under the 1 % rule (#100, analysis only, merged)**. Sharing the decoded Q8_0 K/V tile across the two
  32-head FA prefill units plus the measured KQ schedule (128 MAC / 17.50 cycles, GCC uiCA) models +0.48 % GLM PP at 128K/U512, and
  reuse alone +0.56 % (ceiling was +1.62 %). Kernel unchanged; the cost model keeps both as sensitivities
  (`docs/research/fa-prefill-dequant-reuse.md`). Owner Q-20261212-10: keep going through the small levers, 1 worker; GPT sub-agents
  now run on `gpt-6.3-astra` only (owner rule 2026-12-12). Next: 107 (indexer PP + TG, an inclusive static proof first).
- 2026-12-12 · **104 merged (#98)** (Sol): FA returns exact zeros for a fully masked row with a disabled (−inf) sink in the per-row, Q8_0
  heads-as-columns (incl. split-KV merge) and Q8_0 prefill paths; rows with visible keys unchanged (tiny DSV4.1 / GLM logits
  byte-identical). The three former xfail cases are in the SDE subset (624 cases). Gate on main + #98 PASS.
- 2026-12-12 · **105 merged (#99)** (Sol): with a drafter present (DSpark next to a `deepseek41` model, or GLM with MTP blocks) the kit's
  bench stage sweeps draft depth 1/2/3 against a no-spec baseline. It uses `llama-server`, 1 slot, 3 fixed prompts (`kit/prompts/`), greedy, 128
  tokens each; per-request timings are cross-checked with the server's draft counters. Per depth it reports acceptance, accepted
  tokens per verify and tokens/s in REPORT.md and `spec-sweep.json`; `--no-spec-sweep` skips it. Calibration prints the depth the cost
  model would pick at 4K/32K/128K; serving defaults unchanged until box data exists. Kit tests 138 ok, 7 calibration tests, selftest
  PASS (Python + kit only, no compiled change).
- 2026-12-12 · **074 merged (#97)** (Sol, rebased; supersedes #61). Adds 27 FA edge cases (chunk boundaries, empty and overflowing
  sparse lists, a broadcast mask across split-KV chunks, the 65 536 list cap, the prefill n = 16/17 threshold) and FLASH_ATTN_EXT shape
  contracts in `ggml.c` (V head broadcast, V/mask extents; all 30 tiny models build). Gate on main + #97 PASS. Follow-up: task 104 —
  a disabled (−inf) sink on a row with no visible key gives NaN in 3 paths (opt-in xfail tests).
- 2026-12-12 · **Backlog clear: 0 open PRs.** Closed: #83 (089 gate wall time, moot under D35's 2 run slots; branch kept) and #77 (096
  MXFP4 GCC spills, < 1 % end to end; branch kept). **Sol paused** until Codex usage is back on the D36 line (93 % left 3 h after the
  refill; on track again ≈ 10:00). Queued: 104 (FA disabled-sink empty row). Speculative-depth selection (v3 lever 2) waits for field
  acceptance data from the kit run on the box.
- 2026-12-12 · **Train C merged: 084 (#92), 085 (#76), 093 (#88), 098 (#79)** (Sol; 093/098/085 rebased by Sol lanes after #71/#84/#85).
  Gate on main + all four PASS (after two fixes to the new serving-determinism step: it needs a numpy + pyyaml Python,
  now `.dev/pyenv` on PCAlina, AGENTS.md; SDE limit 300 s). Every other step passed in all three runs.
  - **084**: GLM MTP drafts use DSA top-k selection + sparse FA like the reference (`llama_set_mtp_draft_step` marks a draft
    round; the first step's top-k is reused by later steps of the same round). Trunk logits byte-identical to main (4 096 values),
    spec vs plain decode the same 96 tokens incl. a 2-accept/1-reject round, graph-ref incl. the MTP block. Model: KV read per
    draft token at 256K 160.4 MB → 36.9 MB (fresh selection) / 1.25 MB (reused).
  - **085**: reusable threadpool generation/completion fix; `test-threadpool-stress` (64 rounds × 4 barrier configs, bit-identical) in
    the gate (`--short`), built/scanned on the Athlon.
  - **093**: gate step `serving-determinism`: 3 slots, DSpark, checkpoint reuse, 2 fake NUMA nodes under SDE — every response
    token-identical to its cold single-slot reference; shared `scripts/server_test_utils.py`.
  - **098**: the field kit reads `/proc/PID/numa_maps` and reports page residency against the load plan (QEMU 4-node replay: 0
    off-plan pages, all 512 injected redirects detected).
- 2026-12-12 · **Train D merged: 101 (#94), 102 (#95)** (Sol). Gate on main + both PASS (numa-plan/repl/shard/repack/kv, numa-spec,
  graph-ref, serving-determinism).
  - **101**: `output.weight` under `--numa replicate` is row-split by node (each node owns and computes a vocab row range, single
    copy, 0 extra RAM; Q8_0 / Q6_K / F16 / F32); interleave fallback when the split exceeds a node's budget; tied embeddings keep
    the shared interleaved table. Logits byte-identical NUMA off vs 2/4 fake nodes (SDE). Model: +3.78 % DSV4.1 / +2.01 % GLM TG at
    128K/32T. Physical Linux placement is checked by the kit's numa_maps report (#79) on the box.
  - **102**: GLM split-KV decode builds each sparse visible-column list once per (query, 512-row chunk) and shares it across head
    blocks; Q packed once per head. Chunk grid, merge and #75 flush order unchanged (logits byte-identical). Model: −2.67 ms/token,
    +1.02 % GLM TG at 128K/32T.
- 2026-12-12 · **103 merged (#96)** (Sol; gate on main + #96 PASS): Q8_0 R4 PP tile 75.75 → 68.00 cycles / 512 MAC = the p0 bound, +4.83 % DSV4.1 PP
  modelled; GCC QEMU 30 120 PP outputs bit-identical, SmolLM2 truth ratio 1.000, MSVC loop unchanged). No new lanes for now: the
  remaining v3 levers are ≤ ~1 % / low confidence, and spec-depth selection needs field acceptance data (kit run on the box).
- 2026-12-11 · **Athlon GCC gate on main 6666475 PASS** (`scripts/gate-linux-remote.sh`, first real run after #84): GCC build 33 min
  (nice, -j2), 48 ELF binaries scan-clean, QEMU SandyBridge subset PASS (backend-ops CPU-ref MUL_MAT, fp16/bf16/mxfp8/mxfp4-glu, tiny
  ops, numa-plan/repl, tune-profile, llama-cli/bench/server smoke); model-backed suites are PCAlina-only by design.
- 2026-12-11 · **100 merged (#93)** (Sol), perf budget v3 (`docs/research/perf-budget-v3.md`): 128K/32T DSV4.1 7.77 t/s TG (v2 7.96: the
  model now charges the interleaved output head over QPI, +4.69 ms) and 75.0 t/s PP (+20.8 %, #69/#73); GLM-5.3 3.78 t/s TG (+2.4 %) and
  15.8 t/s PP at U2048 (+16.3 %). Next levers → tasks 101 (node-local output head, +3.78 % DS / +2.01 % GLM TG, running), 102 (shared
  sparse FA decode setup, GLM ≤ +2.42 % TG) and 103 (Q8_0 R4 PP schedule, +3.45 % DS PP) queued behind D36 pacing (Codex usage ahead of
  the line); speculative-depth selection needs field acceptance data first.
- 2026-12-11 · **Train C gate failed on the new `serving-determinism` step (#88)**: its DSpark fixture generator needs numpy and PCAlina's
  default python (3.15) has none (the lane had used a private `tmp/python`). Fixed on #88 (3e3d09e): the step uses `.dev/pyenv`
  (project-local Python 3.12 + numpy, documented in AGENTS.md) and a 300 s SDE limit. Everything else in the train passed (threadpool
  stress, spec invariance, graph-ref 12/12, numa-spec, server-lan 108). Re-gating with #79 (098) added.
- 2026-12-11 · **Train B merged: 083 (#86), 091 (#90), 086 (#89), 099 (#87)**. All four are Sol lanes that died on the
  503; the orchestrator opened the PRs. Gate on main + all four PASS (SDE subset, graph-ref 12/12, numa-spec,
  server-lan 108, linux-syntax).
  - **083**: GCC Q4_K R4 four-column GEMV split into low- and high-nibble passes, with no vector spills. GCC uiCA
    459 → 396 cycles per 4×256 weights (−14 %); vector stack stores 260 → 0. MSVC keeps its old loop: the split loop was
    worse there (426 vs 497).
  - **091**: GLM sparse prefill shares one column list per hinted mask row across head blocks. At 8K prefix with a
    127-row ubatch, the default Q8 path scans 1.08 M instead of 2.15 M mask cells, and the per-row fallback 1.07 M
    instead of 68.7 M. The accumulation order is unchanged (logits byte-identical).
  - **086**: long-context KV regressions to position 16 382 on DSV4.1, GLM-DSA and plain Q8_0 KV (checkpoint replay,
    sequence isolation, ubatch equivalence), plus the NUMA KV test at the 512-row chunk grid and the 65 536-column limit.
  - **099**: `docs/research/gate-coverage.md` maps every gate step to the kernels and paths it covers; `tbo.sh` and
    test-backend-ops cases fill the gaps it found.
- 2026-12-11 · **079 merged (#71)** (Opus), server request limits on by default:
  - `-n` is a hard cap; a request's `max_tokens` / `n_predict` can only lower it (`-n -1` keeps the old behaviour);
  - `--n-probs-max` (default 20) clamps `n_probs` / `logprobs`;
  - `GET /slots` is off by default (501); with `--slots` it shows counts, settings and state, never prompt or text,
    even with `LLAMA_SERVER_SLOTS_DEBUG`.

  `server-lan-check` covers it. Rebased by the orchestrator onto #85 and #80 (kit README/serve.sh and UPSTREAM.md
  conflicts resolved).
- 2026-12-11 · **087 merged (#84)** (Astra → Sol), GCC gate on the Athlon:
  - `scripts/gate-linux-remote.sh` sends a commit to the Athlon;
  - `gate.sh --athlon` builds and ELF-scans every target with GCC and runs a bounded QEMU SandyBridge subset;
  - the dr_flac `lzcnt` exception is now also in `libmtmd.so`;
  - GCC warning fixes: non-const `ggml_compute_params *` instead of casting const away, and `offsetof` in the barrier
    assert.

  It merged with #75's FA test kept. Gate: train A = main + #71 + #84, on PCAlina, PASS (608/608 SDE subset,
  server-lan-check, graph-ref, numa-spec). The post-merge Athlon run is in progress.
- 2026-12-11 · **090 merged (#80)** (Sol), upstream scan 2 (`d317870..64812a7`). It picked:
  - router `/models/unload?wait=1` (sync wait);
  - the `bilge` pre-tokenizer (llama3 split without contractions);
  - LFM2 embedding outputs (skip the LM head for pooled or dense-projected embeddings).

  It deferred Cohere Transcribe 2.0 and skipped Vulkan, macOS CI and LFM3 Hexagon. Gate on #80 + main PASS after a
  clean rebuild (the first run linked against the truncated lib from the outage).
- 2026-12-11 · **082 merged (#75)** (Astra), Q8_0 FA decode with 4 V rows per pass. The VKQ accumulators stay in
  registers across 4 consecutive keys until the next softmax rescale. The add order is unchanged, so logits are
  bit-identical to main on both tiny models (3 093 decode cases). GCC uiCA per key × 32 V values went from 35.2 → 29.5
  cycles (4 heads) and 64.0 → 49.5 (8 heads); MSVC from 35.6 → 33.0 and 64 → 55. VKQ stores per key went from 16 → 4
  (4 heads). Gate on #75 + main PASS.
- 2026-12-11 · **095 merged (#91)**, owner first-run guide `docs/OWNER-RUN.md` (linked from README and kit README).
  `server.env` now quotes paths with `%q`. Kit tests OK.
- 2026-12-11 · **D35 / D36**:
  - D35 is the PCAlina load cap: ≤ ~8 of 12 cores; 1 compile; 2 run slots; 1 gate at a time, run by the orchestrator;
    lanes run targeted tests only. Reserve files block older script copies.
  - D36 (owner): Codex is back. Sol lanes run at medium / priority, ≤ 4 at once, paced to last until 2026-12-18.
    Running: 084 v3 (MTP indexer), 098 rebase (#79), 093 rebase (#88), 085 rebase (#76).
- 2026-12-11 · **Gatekeeping after the outage**: Codex lanes are down, so the orchestrator gates the pushed branches in
  stacked trains on main. Train A is main + #71 (079 server request limits, rebased onto #85 with the kit conflicts resolved)
  + #84 (087 Athlon GCC gate). Train B is train A + #75 (082) + #80 (090) + #86 (083) + #89 (086) + #87 (099) + #90 (091).
  #75 and #80 are also gated on their own.
- 2026-12-11 · **PCAlina went down unexpectedly at 21:19:18**. The event log shows Kernel-Power 41 with bugcheck 0 and no
  planned restart (no event 1074); the power button was pressed 15 s later. The outage killed every lane, build and gate.
  One gate build dir was left with a truncated `llama-common.lib` (1.6 KB instead of 31 MB) and failed to link
  (`common_log_*` unresolved), so it was rebuilt from scratch; the lanes' build dirs were checked and are fine.
  After the restart, all 8 resumed Codex Sol lanes died with `503 account_policy_unavailable: no account satisfies
  account policy`, on the default tier as well. Their work was all pushed. Their orphaned gate processes were killed,
  and the orchestrator opened PRs #86–#90 for them.
- 2026-12-11 · **042 merged (#85)** (DeepSeek work, rebased by Sol, then finished by the orchestrator). The kit serving
  defaults are now:
  - `-np 3` with 128K per slot;
  - DSpark (`deepseek41`, n_max 3) or MTP (`glm-dsa` with NextN, n_max 2) speculation, but only when a drafter exists;
  - the family read from the GGUF header only;
  - `slots × (1 + n_max) ≤ 16`, clamped and logged;
  - GLM `-ub/-b 2048`;
  - D27/D8 unchanged.

  Checks: kit tests OK. Real `kit/serve.sh` starts on current main with tiny DSV4.1+DSpark, GLM-MTP and llama models all
  passed: drafter or MTP context loaded, 401 without the key, completion OK.
- 2026-12-11 · **088 merged (#82)** (Sol), kit calibration. Docs and Python only. A native kit report becomes a calibrated
  `target.json`: per-socket and aggregate read bandwidth, SLIT-classified remote reads, and the hierarchical barrier µs,
  while unmeasured constants keep their priors. `costmodel.py --target` is new. Checks: 6 calibration tests OK (exact
  round trip from the M1 model); `--m1-budget` byte-identical to main; selftest PASS.
- 2026-12-11 · **092 merged (#81)** (Sol), HT thread policy. The cost model now covers #66's FA decode KV split. TG and PP
  at 32 vs 64 threads tie in the model (DSV4.1 128K TG 7.96 t/s, GLM-5.3 3.69 t/s), so the default stays at physical
  cores. The tuner already measures 8 vs 16 threads per node and uses HT only above +2 % (TG) / +5 % (PP). Docs and model
  only.
- 2026-12-11 · **094 merged (#78)** (Astra; resumed after a provider error): the NUMA load plan covers speculative-decoding drafters —
  DSpark (second model) is budgeted against the target already occupying each node (metadata-only retry can make the draft's dense
  weights single-copy interleaved; refusal before allocation if it doesn't fit), GLM's embedded NextN/MTP shares the target's weight plan
  and reserves a second KV cache (dry-run KV charge 917 504 → 1 081 344 B/node on tiny). `scripts/numa-drafter-check.py`; spec decoding
  bit-identical with NUMA on 2/4 fake nodes (176 rows). Gate on #78 + main PASS (608/608 SDE, numa-spec-invariance PASS with 300 s limit).
- 2026-12-11 · **097 merged (#74)**, kernel margin audit round 2 (docs + tools, Sol): TG batch 1 ≥ 1.5× on GCC for every format
  (IQ4_XS 1.54×); MSVC IQ4_NL 1.40× / IQ4_XS 1.24× (dev compiler only). Every batch-4 row < 1.5× (compute-limited, as #45). **Q6_K R4
  PP at n = 512 is 0.87× (GCC) / 0.84× (MSVC) of the plain tiled path → protocol 6b breach of #31**; negligible for GLM-5.3 today (Q6_K
  tensors ≈ 0.003 ms/prompt token, #56) → follow-up: Q6_K PP GEMM like #58. Q8_0 and Q4_K PP GEMMs clear the plain path. Docs/tools only
  (no compiled change): merged without a gate (its gate run timed out waiting for a run slot).
- 2026-12-11 · **Main gate `numa-spec-invariance` failure explained**: the script gave each SDE process 30 s; on the loaded PCAlina
  the 4-node run exceeded it and the step exited 1 (same as #78's first gate run, whose retry passed with all rows identical). Limit
  raised to 300 s with env overrides (52f5948). Not a numerics break.
- 2026-12-11 · **User request: many Astra lanes** — 14 lanes on Codex `gpt-6.2-astra`, reasoning xhigh, serviceTier priority (fast),
  tasks 082–095 (FA decode V accumulators, Q4_K GCC spills, GLM MTP indexer, threadpool stress, long-context KV tests, Linux gate on the
  Athlon, kit calibration, gate wall time, upstream scan 2, GLM sparse prefill, HT policy, serving determinism, drafter NUMA plan, owner run
  guide). PCAlina limits unchanged (≤ 2 builds, ≤ 4 runs, 1–2 threads).
- 2026-12-11 · **027 merged (#70)**: merge-gate item 2 enforced on Windows — `snb_scan.py --objs BUILD_DIR` scans the project's own
  objects with per-function attribution (dumpbin COMDAT symbols); new gate stage `scan-objects` FAILs on any hit not in the reviewed
  `docs/toolchain/scan-allow.txt` (`object:function:mnemonic # reason`); the binary scan stays WARN and says why (CRT/STL only).
  `/arch:AVX` now on every MSVC target. Finding: `/arch:AVX` does not remove the hits — MSVC vectorizes AVX2 bodies behind
  `__isa_available` checks and embeds `wmemcmp/wmemchr` helpers; all 98 sites disassembled, runtime-guarded, allow-listed (vpsravd
  in iq2/iq3 init, dr_flac lzcnt, STL tzcnt, wmem*). Classifier fix: `zmm` inside mangled `@ZMMM@` gave 52 bogus AVX-512 hits.
  Planted AVX2 object → gate FAIL with attribution. Gate on #70 + main PASS; post-merge main gate running (checks #73's new objects).
- 2026-12-11 · **081 merged (#73)** (Opus; Sol lane started without tools): DSV4.1's grouped 3-D `wo_a` on Q8_0 R4 (TG, 5–16 verify,
  PP GEMM; `CPU_NUMA_REPL_PACKED` under NUMA), byte-neutral (slices keep their GGUF offsets), per-slice bit-identical to the 2-D R4
  path, broadcast like mainline, permuted src1 read by stride in the pack. `numa-repl.cpp`: a layout that cannot run the op at all no
  longer blocks standard-layout expert shards (Q8_0 experts stay sharded). Logits byte-identical NUMA off vs 2 fake nodes; truth
  ratio 1.022 vs a `wo_a`-plain reference. Gate on #73 + main PASS (608/608 SDE).
- 2026-12-11 · **080 merged (#72)** (Opus; Sol refused it): GLM-5.3 MLA latent norms (`q_a_layernorm`, `kv_a_layernorm`) now eps 1e-6 per the
  planning-thread rule — `config.json` has only `rms_norm_eps` 1e-5 and no latent field, the transformers `modeling_glm_moe_dsa.py`
  builds both norms with the class default 1e-6 (vLLM passes `rms_norm_eps`, as we did). GGUF override via the existing
  `<arch>.attention.latent_norm_rms_epsilon`; converter writes it only for a dedicated config field. graph-ref-check: new `glm-latvar`
  variant + `latent_eps_1e5` planted fault (old code fails 12/28 there; 4.7e-6 rel on normal activations); DSV4.1 nodes byte-identical.
  Caveat: the transformers file credits the HF team, publisher authorship not confirmed. Gate on #72 + main PASS.
- 2026-12-11 · **043 merged (#69)** (DeepSeek lane hung → Sol finished on main): Q8_0 R4 PP GEMM, 4-column tile for n > 16 (batch
  invariance kept), weights via `ggml_cpu_src_data` (NUMA). GCC model **6.76 MAC/c** (llvm-mca 7.53) vs plain tinyBLAS 4.83 and the
  R4 per-column 4.62 → protocol 6b met (target ≥ 6; stretch 8 above the 7.53 p0 bound of exact int8 widening). Truth check SmolLM2
  Q8_0 ctx 512: ratio 1.000. #56: ≈ +30 % DSV4.1 prefill. DSV4.1's 3-D grouped `wo_a` still runs the plain path (follow-up).
- 2026-12-11 · **Planning-thread defaults after M1**: (1) server limits secure by default → task 079; (2) GLM latent-norm eps from the
  publisher (config.json, else their modeling code → 1e-6) → task 080; (3) disk: `snb-build.sh` refuses below 30 GB free, `scripts/
  lane-cleanup.sh` deletes build dirs of merged/closed lanes (run after merges) — cd06607; (4) continue post-M1 work, callbacks only for
  owner decisions, blockers or M2.
- 2026-12-11 · **029 merged (#65)**, M1's last blocker: field kit end to end on Linux under `qemu-x86_64 -cpu SandyBridge` on the Athlon —
  9/9 stages ran (`--exec-prefix`/`KIT_EXEC_PREFIX`, TEST MODE marking; tbo native subset 941/941; tune, bench, server, report with 0
  redaction leaks). Fixed in the kit: test timeouts, duplicated gate scan, `-no-cnv` → `-st`, non-executable scripts on fresh clones,
  `python3-numpy`. Found **#68: main did not compile on Linux** (#62's Engram row-range `numa_mbind_range` call vs #63's new signature, in
  the Linux-only path) → fixed on main (4529675) + new gate step `linux-syntax-check` (zig, 26 files). Kit scan: reviewed dr_flac
  `lzcnt` in libmtmd now WARN instead of FAIL (7c9fdc5). Kit tests on #65 + main OK.
- 2026-12-11 · **PCAlina C: was 100 % full (0 bytes free)**: ~80 finished lane worktrees kept their build dirs + tmp (~0.7 GB each).
  Orchestrator deleted `.dev/build-*` and `tmp/` of finished lanes only (sources/git untouched) and old main-checkout artefacts →
  44 GB free. Lanes should delete their build dir when done (protocol follow-up).
- 2026-12-11 · **077 merged (#67)**, DSV4.1 / GLM-5.3 graphs vs the reference modeling code (Opus): **GLM-5.3 bug fixed** — the indexer
  key LayerNorm ran with eps 0 (`f_norm_eps` never set; reference `nn.LayerNorm(128, eps=1e-6)`, as deepseek32): low-variance keys
  blown up ~9×, a constant key divides by zero. DSV4.1: no semantic differences (mHC pre-mix lag, no q-norm / hash routing / hc_head,
  compressor, compressed RoPE at j·ratio, router /(Σ+1e-20)·1.5, SwiGLU clamp, Engram hash + gate, sinks, inverse RoPE, grouped
  out-proj all match). New gate step `graph-ref-check` (tiny models at the real config, every node recomputed from the reference
  formulas under SDE; 11 planted faults caught in the gate, 24/24 in the full run). Open: GLM MTP layer uses dense attention (acceptance /
  long-context cost only); latent-norm eps 1e-5 vs HF 1e-6 (references disagree). Gate on #67 + main PASS (orchestrator merged gate.sh).
- 2026-12-11 · **Lane health check**: 043 had hung 6.5 h in an interactive `git rebase --continue` (vim) despite protocol item 9, 042 had a
  leaked `llama-server` running 8.3 h; both killed. 043's DeepSeek lane cancelled, its 3 commits pushed as `task/043-q8_0-pp-gemm` and
  handed to a Sol lane (rebase onto main + #42/#59 rules + 6b proof).
- 2026-12-11 · **041 merged (#66)**: FA decode on shared q8_0 K/V (#28's heads-as-columns kernel) — head block from the L1 budget only
  (8 on the target, was 2 at 32 threads → every shared row dotted 32×); work unit = (batch, KV head, head block, KV chunk) with
  per-chunk M/S/VKQ partials and one AVX1 LSE merge after a barrier. Split only when head blocks don't fill the threads
  (`max_units < nth`, a function of shape + thread count, not n_q → batch-invariant), on an absolute 512-row grid; 1–2-thread runs are
  bit-identical to before. Orchestrator truth check (decode path, ubatch 1, SmolLM2-135M Q8_0, forced `GGML_FA_HC_CHUNKS=8` vs
  default): 0.00305 vs 0.00303 mean KLD vs F32 (ratio 1.007) → shipped. #56: ≈ +4 % GLM-5.3 TG @128K. Gate on #66 + main PASS.
- 2026-12-11 · **078 merged (#64)**, server LAN review (Opus, D27): API key enforced on 52 of 55 routes (only `/health`, `/v1/health`,
  web UI statics open; unknown paths and the `/v1/realtime` WebSocket need it), checked before the body is read; key only in the env
  (not argv, `/props`, `/slots`, `/models`; log shows the last 4 chars). **Fixed:** key compare is now constant-time over every key
  (was `std::find` / `==`, timing-recoverable on the LAN); `--host 127.example.com` no longer counts as loopback (only 127.x.x.x
  literals). `scripts/server-lan-check.py` gate step (routes read from `server.cpp`; 82 checks under SDE); kit test: `serve.sh` refuses an
  empty key; kit defaults table in `kit/README.md`. **Open for the owner (M1 report):** a request's `max_tokens` overrides `-n` (one
  request can generate to the 128K limit ≈ 4 h); no `n_probs` cap; `GET /slots` shows in-flight prompts to key holders.
- 2026-12-11 · **056 merged (#63)**, NUMA multi-socket review (Opus): thread→node mapping, pinning, shards and barrier groups are
  consistent (ith % nodes, per-node CPU lists, HT siblings fine). **Fixed for restricted runs** (numactl / taskset / cgroups): threads
  were pinned to whole nodes regardless (the kit's "node0" bench actually ran on 4 nodes), CPU-less nodes got replicas/rows/barrier
  groups, the main thread was reset to all CPUs after each graph, profile threads clamped to the total not the allowed CPUs;
  llama-snb-tune's per-node bandwidth buffers all landed on one node when binding failed. Engine node k → sysfs node via
  `ggml_backend_cpu_numa_node_id()` inside `numa_mbind_range` (covers #62's KV / Engram rows too). New `NUMA-CHECK OK/WARN/FAIL`
  self-checks (thread placement, sampled page placement via `move_pages`, MPOL_BIND OOM warning, leftover test env, uneven splits) in
  stderr + the kit's `report/numa-check.log` and REPORT.md table. QEMU 4-node + memory-only node guest: 448/448 pages on their node,
  8/8 threads pinned; `taskset -c 0-3` uses nodes 0–1 only. Gate on #63 + main (incl. #62) PASS + `numa-load-check.sh` PASS.
- 2026-12-11 · **076 merged (#62)**, supersedes #57 (055, closed): one NUMA placement policy under `--numa replicate` — **KV caches
  replicated per node** (`CPU_NUMA_KV`, all cache classes incl. DSA indexer / DSV4 SWA + compressed + indexer + compressor state;
  writes fan out; `GGML_NUMA_REPL_KV=0` off), **Engram/PLE table row-split** (`CPU_NUMA_ROWS`, rows fetched on their node; required:
  one node would need 283 GB), everything else as #53; the plan charges both (`engram-rows=`, `kv=` in the dry run); memory report
  counts replicas per node. Fixed on the way: a q8_0 Engram table landed in `CPU_SNB_Q8_0` instead of the row split; #53's KV
  estimate was low for DSV4 (229 vs 337 KB on tiny) → exact KV bytes measured and re-checked before allocation. Logits byte-identical
  NUMA off vs 2/4 fake nodes (18 comparisons); 4-node Linux guest `numa_maps` shows KV copies + table ranges bound per node.
  Plan @128K: DSV4.1 131.1 / GLM-5.3 118.4 of 243.2 GB per node. Gate on #62 + main PASS + `numa-load-check.sh` PASS.
- 2026-12-11 · **071 merged (#60)**: gate test `numa-spec-invariance` — speculative verify batches n = 1..16 bit-identical to n = 1 on 2 and
  4 fake NUMA nodes for every SNB R4 format (MXFP4, Q8_0, Q4_K, Q4_0, IQ4_NL, IQ4_XS, Q6_K; mixed fixture generated in the gate), plus
  a real 2-node SandyBridge QEMU run. Gate on #60 + main (incl. #58) PASS.
- 2026-12-11 · **070 merged (#55)** after re-gating: decode lightning-indexer 6-row × 2-head tiling, bit-identical (180/180), 1.20–1.27×
  per row (GCC model) ≈ 1.4 % GLM-5.3 TG @128K per #56. `GGML_INDEXER_TG_TILE=0` restores #16's loop. Gate on #55 + main PASS.
- 2026-12-11 · **068 merged (#58)**: Q4_K R4 8-column PP GEMM (AVX1), dispatch only above n = 16 (MUL_MAT and, with the orchestrator's
  8bde286, MUL_MAT_ID by token batch per the 075 rule). GCC-modelled PP 1.28× vs #25's 4-column path (#56: ≈ +14 % GLM PP). Truth
  check vs F32: ratio 1.000 (tiny glm-dsa) / 0.998 (tiny llama). Gate on #58 + main PASS (597/597).
- 2026-12-11 · **#55 (070) reopened**: with #56's faster GLM baseline (263.8 ms/token @128K, indexer 22.2 ms) its 1.2× indexer is ≈ 1.4 %
  GLM TG — above the 1 % rule I closed it under (computed on #48's 416 ms). Re-gating on main.
- 2026-12-11 · **075 merged (#59)** (Sol review; run killed by OpenAI's filter, orchestrator rebased, gated, opened the PR): MUL_MAT_ID
  **spec-decoding invariance bug fixed** — MXFP4 R4 (unfused + fused gate/up) and Q4_0/IQ4 R4 chose the paired-column GEMM by
  per-expert columns (`cne1 > 4` / `> 16`), so a ≤ 16-token verify batch with > 4 tokens on one expert (or duplicate ids) summed in a
  different order than n = 1; now GEMM only when the token batch `ne12 > GGML_CPU_BATCH_INVARIANT_N`. Fused MXFP4 path: id −1 rows
  zeroed after the barrier (GLU may reuse src1 storage; #41 follow-up). Plain path: id range `GGML_ASSERT`. Tests: `test-numa-shard`
  (+dup ids, unused experts, uneven shards, n ≤ 16 invariance under shards), `test-src1-pack-reuse`, test-backend-ops. Gate PASS 597/597.
- 2026-12-11 · **067 merged (#53)**: `--numa replicate` now plans placement at load (dense replicas, packed when the layout supports
  it; expert row-shards; single-copy tables interleaved; x1 fallback), using the real allocation sizes, and **refuses before any
  allocation** when a node's planned bytes exceed its free RAM − 5 % − a KV reserve. Weights are resident under the plan (lazy off).
  `--numa-plan-dry-run` prints the plan; env switches override and log. Dry-run DSV4.1 d26 131 GB/node, GLM-5.3 q4k 112 GB/node
  (of ≈ 243 GB). Logits byte-identical vs the old env policy (fake 1/2/4, SDE, QEMU `-numa` smoke). Orchestrator fixed the #52 test
  expectation for the resident Engram table (60f69c1). Gate on #53 + main PASS (585/585 SDE). #57 (055) reconciles via task 076.
- 2026-12-11 · `src/CMakeLists.txt`: `POSITION_INDEPENDENT_CODE` for the numa-plan / tune-profile static cores (af04dfe): Linux
  shared-library builds failed to link (lane 055). Not re-verified on Linux yet (Athlon busy with 029).
- 2026-12-11 · **073 merged (#56)**: `docs/research/perf-budget-v2.md` + cost model matched to main (#42/#49/#31/#35/#47/#50/#51/#45).
  **Modelled (D30): DSV4.1 d26 8.43 t/s TG @128K/32T (91 % of the 9.31 byte ideal), GLM-5.3 q4k 3.79 t/s (75 %, was 2.40 before
  #49); cold PP @128K: 62.1 / 13.6 t/s → TTFT 35 min / 2.7 h.** 64 threads (HT) is slower in the model (FA head split). Next levers:
  PP 043 (+30 % DS), 068 (+14 % GLM); TG 041 (+4 % GLM), Q6_K head replicas (#54, +2 % GLM, merged). Workload: DSpark d2–3 +41–43 %
  DS TG at 0.7 acceptance, MTP d1 +18 % GLM; 2–3 streams +46–73 % aggregate DS. TG is now mostly DRAM-bound by design.
- 2026-12-11 · **070 closed unmerged (#55)**, 1 % rule: decode indexer 6-row × 2-head tiling is bit-identical (180/180) but only 1.20×
  (Q8_0) / 1.27× (F16, GCC) per row — #16's dot was already near the 8 MAC/c FP peak — ≈ 0.9 % GLM / 0.45 % DS TG at 128K per #48.
  Branch `task/070-indexer-tg-tiling` kept; revive if the kit's op profile shows the indexer above the model.
- 2026-12-11 · **#53 (067) gate on PR + main caught an interaction** with #52: under `--numa replicate` #53 makes every weight resident
  (lazy loading off, single-copy tensors interleaved), so #52's NUMA phase no longer saw lazy prefetch. Design accepted (no page
  faults on Engram rows; DSV4.1 plan 131 GB/node of ≈ 243 GB); test expectation fixed on the #53 branch (60f69c1), re-gating.
- 2026-12-11 · **046 merged (#51) — #34's SNB FA prefill path back ON by default.** Lane: per-node diff to the per-row path is fp32
  ordering noise (max 7.7e-7 abs / 3.8e-7 rel over 131 072 elements; ≤ 1.6e-7 over all test-backend-ops FA nodes). The M1 "further
  from f32 KV" result was a random-weight tiny-model artefact: there a ±5e-4 random perturbation of one FA node already "beats" main
  and more noise scores better. Orchestrator same-build check on a real model vs the F32 truth (`kld-truth.sh`, SmolLM2-135M Q8_0,
  ctx 512, 8 chunks): **ON 0.002820 vs OFF 0.002879 mean KLD (ratio 0.98), top-1 95.93 vs 95.83 %** → default ON (979813d),
  `GGML_FA_PREFILL_SNB=0` = off. Path needs ≥ 17 query rows (> `GGML_CPU_BATCH_INVARIANT_N`), so spec decoding stays lossless
  (`test-spec-batch-invariance` PASS). Adds env-gated debug hooks (`GGML_FA_PREFILL_SNB_CHECK=1` etc., off by default). #48's
  largest PP lever: +31 % DSV4.1 / +87 % GLM-5.3 prefill (modelled). Gate on #51 + flip + main PASS.
- 2026-12-11 · **069 merged (#54)**: Q6_K R4 opts in to #42's NUMA layout interface (node replicas + expert row-shards, own kernels);
  SDE fake NUMA 2/4, logits byte-identical NUMA off vs on. Every SNB R4 format is now NUMA-aware. Lane gate PASS; file-disjoint
  from main since its base (#50, #52), merged without a re-gate.
- 2026-12-11 · **072 merged (#52)**: DSV4.1 Engram MXFP8 end-to-end proof on tiny `deepseek41` — typed MXFP8, Unsloth-style mislabeled
  F8_E4M3 (33-byte blocks) and an F32 table give bit-identical gathered rows + logits (384 values / 24 576 logits), NUMA off and
  `GGML_NUMA_FAKE_NODES=2 --numa replicate`; the table stays single-copy (`CPU_Mapped`, lazy + prefetch); truncated / odd-size /
  odd-width tables fail cleanly. `test-engram-mxfp8` in the gate (fixtures from `scripts/tiny-models/gen_engram_tiny.py`, stdlib).
  Sol lane's run was stopped by OpenAI's content filter after its tests passed; orchestrator gated (main + 072 + #50 PASS) and opened #52.
- 2026-12-11 · **048 merged (#50)**: indexer **prefill** tile — 8 query rows walk the visible K rows once, each 4-row K block converted
  once; #16's per-output arithmetic kept (bit-exact: 372/372 dual-path memcmp, byte-identical logits on 3 tiny models); decode loop
  moved verbatim into `ggml_indexer_row_scan()`. llvm-mca 5.65 → 7.0 MAC/cycle; −1.3…−2.6 % of the 128K–256K prompt token.
- 2026-12-11 · **060 merged (#49)**: Q4_K R4 and Q4_0 / IQ4_NL / IQ4_XS R4 opt in to #42's NUMA layout interface (node replicas for
  dense, row-shards for experts, own kernels incl. #39's PP GEMM); logits byte-identical NUMA off vs on (6 comparisons), SDE + QEMU.
  This is #48's top TG lever for GLM-5.3 (+55 % modelled). Q6_K → task 069. Gated with #35 (combo PASS, SDE 576/576).
- 2026-12-11 · **037 merged (#35)**: GLM-DSA long-context decode — FA now walks the sparse mask's finite columns (per-thread column
  list from `ggml_flash_attn_ext_set_n_kv_max`'s hint, ascending order → bit-identical) instead of all KV cells: 654 M → 20 M loop
  iterations/token at 128K (32×), attention+indexer bytes 1.82 GB → 0.54 GB/token. Bit-identical logits over 4K + 16K decode steps.
- 2026-12-11 · **059 merged (#47)**: `GGML_OP_DSV4_HC_MIX` — one CPU node per DSV4.1 mHC mixes chain (F32 RMSNorm → `hc_fn` GEMV →
  pre/post affine + exact sigmoid/scale + Sinkhorn), packed `[24, n_tokens]` output with strided views; small batches keep the original
  dot order (48 half-accumulator jobs/token, bit-exact ≤ 16 tokens), large batches token-local (≤ 2e-5 vs the GEMM-based unfused path).
  640 fewer modelled TG barriers/token (≈ 1 % DS TG per #48). `LLAMA_DSV4_HC_MIX=0` / probe fallback; non-F32 `hc_fn` bypasses.
  Truth check: fused vs unfused equally far from F32 (1.000× / 1.010×). Gate on #47 + main PASS (`dsv4_hc_mix` tbo group 9 cases).
- 2026-12-11 · **063 and 066 stopped** (orchestrator, 1 % rule): #48 puts router top-k fusion at 0.34 % / 0.16 % TG and RMSNorm→pack
  fusion at 0.04 % / 0.02 % (DSV4.1 / GLM-5.3). Lanes cancelled; their orphaned SDE/perplexity runs killed, run slots freed.
- 2026-12-11 · **064 merged (#48)**: `docs/research/perf-budget-m1.md` + `costmodel.py --m1-budget`, reconciled with the merged code
  (file:line per lever). **TG @128K/32T: DSV4.1 8.37 t/s (90 % of the byte ideal), GLM-5.3 2.40 t/s (47 %)** — GLM is QPI-bound
  because Q4_K weights were ×1 under NUMA (→ 060 = +55 % GLM TG, now #49). **PP @128K: DSV4.1 45.7 t/s (TTFT 48 min), GLM 7.9 t/s
  (4.6 h)**. Ranked levers: 060 (+55 % GLM TG), 046 FA-prefill fix (+31 % DS / +87 % GLM PP), 043 Q8 PP GEMM (+23 % DS PP), 041
  (+5 % GLM TG), indexer 2× (+1–3 %); fusions < 1 % (059 0.97 %, 063, 066 → stopped). Workload levers: DSpark d=2–3 +41–43 % DS TG
  at 0.7 acceptance, MTP d=1 +18 % GLM; 2–3 streams +46–73 % aggregate DS. n = 4 batches compute-limited (#45).
- 2026-12-11 · **034 merged (#31)**: Q6_K R4 byte-neutral (840 B / 4-row group), TG 4-row GEMV 4.27 w/c (2.7× over memory bound),
  PP 2-row × 4-column per-column path 6.3 MAC/c vs 4.83 plain (6b), dup-id row map. KLD numerics A/B on SmolLM2-135M Q6_K: 0.005
  (over budget) but **distance to the F32 truth equal** (`kld-truth.sh`: 0.004569 vs 0.004612, ratio 0.991) → noise, not a bug.
  Orchestrator added Q6_K to the 061 `snb_gate` cases. Gated in the main + #42 + #44 + #31 combo (PASS).
- 2026-12-11 · **062 merged (#46)**: `--cache-reuse` cannot be exact by re-rotating K: a moved chunk keeps the causal history of the
  dropped tokens (state dump: layer 0 equal, layer 1 latent already off; tiny-llama/qwen3moe drift 3–5 nats too). Fixed a real
  shift bug (delta RoPE re-applied the YaRN magnitude `attn_factor`; `src/llama-kv-cache-shift.h`), `test-mla-kshift` (24 cases, SDE).
  MLA/low-rank-KV, DSA indexer and DSV4 caches refuse the shift. **Orchestrator review edit:** dropped the lane's extra Llama/Qwen3MoE
  refusal — non-target archs keep mainline's opt-in approximate `--cache-reuse`; only the target families are fail-closed.
  Gate on #46 + edit + main PASS.
- 2026-12-11 · **061 merged (#44)**: gate SDE subset uses compact `snb_gate=1` test-backend-ops cases per repack format (every
  dispatch width, tails, batched src1, row tiling, MUL_MAT_ID broadcast/per-slot/dup ids) instead of all upstream shapes:
  884 s → 343 s (lane), six planted faults caught; `tbo.sh --sde-full-repack` runs the old all-shapes set. Orchestrator added
  n = 21/23 cases (#39's GEMM 4-/6-column tiles). Gated in one combo run main + #42 + #44 + #31 (SDE 576/576 PASS).
- 2026-12-11 · **040 merged (#42)**: NUMA-aware repacked layouts. Layout interface in `traits.h` (`layout_traits`, `repack`,
  `layout_supports_op`, `numa_repl_ok`); `CPU_NUMA_REPL_PACKED` (one repacked copy per node, offered before the repack buffers);
  `CPU_NUMA_SHARD` uses the same lookup. MXFP4 R4 (dense + sharded/replicated experts + fused MoE) and Q8_0 R4 opt in; #32's guard
  removed. `test-numa-repack` (placement, per-node bytes, bit-identical, poison) native/SDE/QEMU 4 nodes; logits byte-identical NUMA
  off vs on. Costmodel DSV4.1 d26: 9.24 t/s flat / 8.84 hier (vs 8.02…5.56 "kernel wins" before). Switches `GGML_NUMA_REPACK=0`,
  `GGML_NUMA_TRACE=1`. Gate on #42 + main PASS. Plus **loader fix 33b16bf**: F32 Engram/PLE tables accepted again (#7's check used
  `to_float`, which F32 lacks); `tiny-deepseek41-f32.gguf` loads (llama-bench on the gated build).
- 2026-12-11 · **065 merged (#45)**, analysis: one compute-margin table for every SNB kernel (GCC 14 `-march=sandybridge`, uiCA +
  llvm-mca on the Athlon; MSVC half not run — PCAlina saturated). **n = 1 TG passes 1.5× everywhere** (MXFP4 2.94, Q8_0 3.92, Q4_K 3.17,
  Q4_0 2.70, IQ4_NL 1.81; IQ4_XS 1.59 provisional, full super-block not scored). **n = 4 is compute-limited on the target** (unique-weight
  margin 0.55–1.21) → spec-decoding verification (#27) and multi-stream (#30) batches cost more than one token's bytes; 064 steered to
  model it. **Q8_0 PP fails 6b** (4.62 vs tinyBLAS 4.83 MAC/c, 0.96×) → task 043. FA V-MAD decode is p4-store bound, indexer compute
  bound by 32-head reuse (048/041). Q6_K not scored (034 unmerged at its base).
- 2026-12-11 · **050 merged (#43)**: the DSV4.1 SNB-vs-ref KLD of 0.075 (vs 0.0048 floor) is **not a bug**: #5's q8_0 KV default (kld.sh
  inherits it; #37's floor was f16 KV) + #32's dense Q8_0 reduction order. f16 KV + repack off reproduces 0.004773 / 95.238 % top-1
  exactly. Against an F32-truth run SNB and ref are equally far on all 10 model/quant pairs (ratio 0.93–1.02). Divergence starts at
  layer-0 FA (1.4e-7 rel), grows through int8 rounding flips, then indexer top-k / MoE routing flips on random weights. Adds
  `LLAMA_DEBUG_DUMP_DIR` (per-node f32 dumps, off by default), `scripts/tiny-models/cmp-dump.py`, **`scripts/kld-truth.sh`** (the
  right SNB-vs-ref check on quantized random models) and the 5 × 3 M1 table in `scripts/tiny-models/README.md`. Lane note "FA prefill
  SNB still on by default" was a stale-base read: main has it opt-in since c1428aa. Found: `tiny-deepseek41-f32.gguf` no longer loaded
  (#7's Engram check rejected F32, which has no `to_float`) → orchestrator fix b1481db, gated with #42.
- 2026-12-11 · **045 merged (#39)**: PP GEMM for the Q4_0 / IQ4_NL / IQ4_XS R4 repacks (8-column tile, AVX1 float + 128-bit int, no
  layout change), only for n > 16 (5..16 keep #33's GEMV order, #27). Q4_0 chains 8 `pmaddubsw` in int16 exactly (8·2·15·127 =
  30 480). uiCA cyc/(weight·col) at n = 512: Q4_0 0.0872 vs GEMV 0.1099, IQ4_NL 0.1515 vs 0.1589, IQ4_XS 0.1770 vs 0.2002 (all far
  below plain `vec_dot`). 402/402 under SDE; 750 real GEMM calls proven. Gate on #39 + main PASS.
- 2026-12-11 · ops.cpp TOP_K_MASK f16 fill guarded by `__AVX__` (e8fe9fb): gcc/clang builds without AVX failed to compile (lane 040).
- 2026-12-11 · **058 merged (#41)**: upstream scan `39e0748..d317870` (6 commits): nothing touches DSV4/GLM-DSA, KV caches, the
  loader, MXFP4/MXFP8, spec decoding or ggml-cpu. Picked (each with `upstream: <sha>`): MiniCPM-V separator positions, d1 media prep
  (mtmd), server service mode honours `--models-max`/`--models-memory-margin` (reproduced HTTP 500 on main, 200 with the fix), and
  the CONV_2D short-row tests only (Hexagon kernel removed here). Upstream MXFP8 PR still open. Lane gate PASS; file-disjoint from
  main since its base, merged without a re-gate.
- 2026-12-11 · **051 merged (#40)**, docs + model only: expert prefetch right after the router's top-k is **not implemented**.
  `tools/costmodel/expert_prefetch.py` (selftest) gives a TG gain ceiling of ≤ 0.48 % (DSV4.1 d26 8.84 → 8.88 t/s, GLM-5.3 q4k
  4.88 → 4.90), below the spec's 1 % stop rule. Reasons: 191–216 KiB contiguous slices per thread already carry in-loop prefetch, so
  only ~1 KiB per slice starts cold; top-k → expert op is only 6–7 hier barriers (≈ 9 µs/layer); gate/up streams 18.8–28.3 MB/node
  before `down`, so the 20 MB L3 evicts any early `down` prefetch. Orchestrator re-ran the model on main: same numbers.
  Follow-ups: barrier-time prefetch for every weight op (model only if fusion stalls); sharded Q4_K/IQ4/Q8_0 experts → task 060.
- 2026-12-11 · **049 merged (#38)**: prompt-prefix reuse is lossless for the DSV4.1 and GLM-DSA caches on tiny models
  (`scripts/prefix-cache-check.py`, `docs/research/prefix-cache.md`). Found: `--cache-reuse` K-shift corrupted MLA/DSA caches →
  `llama_kv_cache_dsa::get_can_shift()` now returns false, the server warns and re-prefills. Gate on #38 + main PASS.
- 2026-12-10 · Base import (mainline 39e0748, GPU backends removed), research, PLAN v1, decisions D1–D30.
- 2026-12-10 · First SNB-flag MSVC build on PCAlina (`.dev/build-snb-msvc`, 200/200, exit 0).
  Under SDE `-snb`: `llama-cli --version` exit 0, `test-quantize-fns` exit 0 (~9 s).
- 2026-12-10 · `scripts/snb-build.sh`: SNB/ref-profile MSVC build with a machine-wide 2-slot lock (`-j4`).
- 2026-12-10 · Linux baseline (planning thread, `f5827e4`): mainline builds clean with gcc `-march=sandybridge`;
  `docs/toolchain/scan-isa.sh` clean on 3.76M insns except 48 `lzcnt` in `libmtmd.so` (dr_flac `rep bsr`,
  CPUID-guarded → whitelisted false positive). ik_llama can't be configured for SNB (3 blockers) →
  port ideas, not code. See `docs/research/build-baseline.md`.
- 2026-12-11 · **M1 quality check (orchestrator) — #34's FA prefill path made OPT-IN.** KLD SNB main vs scalar ref build was far above
  the 003 floor (deepseek41 q8_0 0.46, glm-dsa 0.49). Decomposition: (A) with `GGML_FA_PREFILL_SNB=0` glm/qwen return near their floors,
  **deepseek41 stays at 0.075 (floor 0.0048) → task 050**; (B) same-build test vs f32-KV: #34's path ON is **further** from f32 KV than OFF
  (deepseek41 0.367 vs 0.231, glm 1.079 vs 1.059, qwen3moe 0.373 vs 0.245) — contradicts the "closer to exact" acceptance → default OFF,
  `GGML_FA_PREFILL_SNB=1` opts in, task 046 investigates; the modelled 24–62 % prefill gain waits for that fix. Full gate PASS.
- 2026-12-11 · **033 merged (#26)**: **autotune v1 applied** — `llama-snb-tune --quick` adds a TG micro-benchmark on synthetic weights in
  the MXFP4 R4 layout (threads/node × HT), barrier flat vs hier at the chosen count, prefetch sweep → profile schema v2 (`tuning`
  section; v1 still accepted). `src/llama-tune-profile.{h,cpp}` + `--tune-profile`/`LLAMA_TUNE_PROFILE` (llama-cli/-server/-bench):
  sets threads (TG/PP), NUMA mode, barrier, pinning, `GGML_MXFP4_SNB_PREFETCH`; explicit flags win. Kit: tune stage writes
  `kit/profile.json`, `serve.sh` passes it. `--quick` ≈ 2 min on the target (arithmetic). Full gate + kit tests on #26 + main PASS.
- 2026-12-11 · **025 merged (#25)** (after 025b rework): Q4_K R4 repack **byte-neutral** (576 B per 4-row × 256 = 4 × block_q4_K;
  fp16 d/dmin and packed 6-bit scales kept, unpacked in registers), uiCA 7.88 weights/cycle (3.4× margin); **PP at n = 512 10.65
  MAC/cycle vs 6.42 for the plain tiled Q4_K GEMM** (protocol 6b met — task 044 not needed); batch invariance proven; duplicate-id row
  map sizing; 128/128 under SDE; KLD at the noise floor. Gate: all SDE groups PASS, but `tbo.sh --sde-subset` hit its 600 s budget
  (repack groups grew: IQ4 218 s, Q4_K 159 s) → the 4 skipped groups run by hand on the same build (GLU 6/6, ARGSORT/TOP_K 635/635, SCALE
  15/15, CONT 91/91); gate budget raised to 1800 s.
- 2026-12-11 · **038 merged (#36)**: opt-in per-node profiler (`ggml-profile.{h,cpp}`, `GGML_CPU_PROFILE`): time, thread-0 work,
  straggler, barrier/idle gap, weight bytes actually read (MUL_MAT_ID: deduped active experts) → per (op,type,role) JSON + md with the
  build config; kit stage 7 runs it for {distribute, replicate} × {flat, hier}; `tools/costmodel/calibrate.py` compares a real profile
  with the model. Logits byte-identical off/on. Full gate + kit tests on #36 + main PASS.
- 2026-12-11 · **003 merged (#37)** (finished by the orchestrator): `scripts/tiny-models/gen_tiny.py` (5 archs, random weights,
  peaked logits; models in `.dev/models/tiny/`, used by every lane) + `scripts/kld.sh` (KLD/top-1 harness, numerics / bitexact /
  cross-isa modes, optional SDE). The lane hung ~6 h in an interactive `git rebase --continue` (editor) → cancelled, vim killed,
  orchestrator merged main, fixed **bitexact** (llama-perplexity's 16-bit log-prob storage gives −1e-6 / 3.5e-5 on identical runs →
  bitexact = identical PPL + 100 % top-1 + KLD within that floor; ref-vs-ref PASS, older build FAIL). Noise-floor table (SNB vs SSE2
  scalar build) in PR #37: random tiny models are chaotic — read A/B KLDs against it. **M1 KLD-gate dependency closed.**
- 2026-12-11 · **039 merged (#34)** (Opus lane): long-prompt prefill model (`docs/research/prefill-snb.md`, `tools/costmodel.py
  --prefill`) — **attention dominates long prompts** on main (GLM-5.3: largest single cost at every length; per-row q8_0 FA path ≈ 580
  SNB cycles per head × visible key). New `fa-prefill-snb.h`: ≤ 32 heads sharing a K/V row processed together (one mask scan + one
  dequant per row, two small fp32 GEMMs, heads in lanes), only for ≥ 17 query rows (verify batches keep decode arithmetic),
  `GGML_FA_PREFILL_SNB=0` opt-out. Modelled per prompt token: DSV4.1 8K 19.4 → 15.6 ms, 256K 24.6 → 18.1 ms (128K: 47.8 → 36.6 min);
  GLM 8K 131 → 88 ms, 256K 182 → 112 ms (128K: 5.8 → 3.7 h). **Orchestrator decision:** fp32 Q (not q8_0-rounded) accepted as default —
  error vs exact attention 3e-7 vs main's 3e-3; reference path = exact. Next levers → protocol 6b + tasks 043 (Q8_0 PP GEMM), 044
  (Q4_K PP GEMM with #25), ubatch 2048 for GLM (kit, task 042). Full gate on #34 + main PASS (twice, after #33 conflict).
- 2026-12-11 · **Hotfix `3da0ce3`** (orchestrator, found by lane 035): SNB MXFP4 R4 MUL_MAT_ID (#8) and fused gate/up (#17) sized the
  per-expert row map `n_tokens` — ggml allows duplicate expert ids per token row → **buffer overflow**; now `n_ids × n_tokens`
  (like ggml-cpu.c). MXFP4 added to test-backend-ops' duplicate-id cases: unfixed 0/4 (ERR 0.12–0.14), fixed 4/4 under SDE. Gate PASS.
- 2026-12-11 · **026 merged (#28)**: FA decode on q8_0 K/V with heads-as-columns (`fa-q8_0-hc.h`): fp16 block scales via #6 converter,
  one K row × H quantized Q rows, fused V mad (no F32 scratch), n_q 1..4; dispatch only q8_0 K+V, rk2 ≥ 2. KLD 0 / PPL identical vs
  main; 112/112 SDE FA cases; uiCA 5.0–6.0 MAC/cycle. Gap: head block follows thread count (32 threads → h = 2, rows read 32×) →
  KV-range split follow-up.
- 2026-12-11 · **035 merged (#33)**: Q4_0 / IQ4_NL / IQ4_XS R4 repack + AVX1 GEMV, byte-neutral (fp16 scales widened in registers,
  bit-identical to GGML_CPU_FP16_TO_FP32); uiCA n=1 6.67 / 4.57 / 4.15 weights/cycle (1.7–2.8× margin); IQ4 is p15-bound (signed codebook
  → psignb). 312/312 unit cases incl. duplicate ids; tbo `--repack` groups for the three formats. Follow-up (protocol 6b): PP GEMM for these
  formats (n > 4 currently chunked GEMV). Orchestrator merged main (list conflicts) + full gate PASS.
- 2026-12-11 · **036 merged (#30)**: 1–3 streams — decode graphs for 1 vs 3 slots node-for-node identical, every node keeps its
  path, only columns scale; no kernel fix needed (4-columns == 1-column bitwise test added). Cost model `--streams`: aggregate
  1.65× (DSV4.1 d26) / 1.38× (GLM q4k) at 3 streams (extra streams bring their own experts). Concurrent vs sequential differ by
  1–3 ulps once sequences share a batch (shared-KV attention; per-sequence greedy still valid) → follow-up. `GGML_KERNEL_PATH`
  trace (off by default). Orchestrator merged main (costmodel: streams × rows policy; test conflicts) + full gate PASS.
- 2026-12-11 · **020 merged (#32)**: Q8_0 R4 repack + GEMV (`CPU_SNB_Q8_0`), **byte-neutral** (fp16 d converted in registers,
  protocol 6a), uiCA 5.1 weights/cycle (4.2× margin), KLD 0.0038/0.0050 = fp32 order noise (exact reference ≤ 3.3e-8).
  **Orchestrator guard:** the buffer type steps aside under `--numa replicate` (otherwise dense Q8_0 ≈ 45 % of DSV4.1 bytes would
  lose node replication); composing both = task 040. Full gate on #32 + main PASS.
- 2026-12-11 · **032 merged (#29)** (Opus lane): **M2 core** — with `--numa replicate`, routed experts row-sharded by node
  (`CPU_NUMA_SHARD`: node k holds rows R_k of every expert, stored contiguously per node → ≈ 480 mbinds for DSV4.1 instead of
  ≈ 184 000); generic / tiled K-quant / SNB MXFP4 R4 (incl. #21 GEMM) / fused gate+up MUL_MAT_ID kernels all use one row-split
  hook; no new barriers, no reduce. `GGML_NUMA_SHARD_EXPERTS=0` → #18 behaviour. Logits byte-identical 19/19 (+ QEMU 4 fake
  nodes 7/7), `test-numa-shard` 25/25 under SDE incl. poison check, native `numa_maps` bind:0. Modelled @128K hier barrier:
  DSV4.1 d26 **8.84 t/s @ 133 GB/node** (×2 least-loaded: 7.80 @ 205 GB), GLM q4k 4.88 (4.16); cross-socket weight bytes
  3.38 GB → ~10 MB/token vs #18 alone. Orchestrator merged main (costmodel conflict with #27's `--spec`) + full gate PASS.
- 2026-12-11 · **031 merged (#27)** (Opus lane): speculative decoding made **lossless** on CPU/SNB. Root cause: verify batches
  (n ≥ 2) took llamafile tinyBLAS / tiled K-quant GEMM with a different reduction order than n = 1 decode (logits differed up to
  2.9e-6; DSpark/self-draft greedy diverged at token 16). Fix: `GGML_CPU_BATCH_INVARIANT_N = 16` — matmuls with ≤ 16 tokens stay
  on the per-column path; drafts capped at 15. DSpark, MTP, n-gram (+ self-draft 43–90 % accepted) token-identical to non-spec
  (256 tokens, native + SDE). `test-spec-batch-invariance` (n = 2–16 bit-identical, n = 17 differs → confirms boundary) in gate;
  orchestrator re-checked on an all-MXFP4 dense model with repack active (n = 2–16 identical). Modelled gain (independent
  expert choice, worst case): DSV4.1+DSpark 1.19–1.25× @0.7 / 1.47–1.58× @0.85 acceptance; GLM+MTP 1.12–1.32×; 1.66× at the
  published 98.3 % MTP acceptance. Proposed defaults (not applied): DSV4.1 `--spec-draft-n-max 3 --spec-draft-p-min 0.5`, GLM
  n_max 2 (4 after Q4_K/Q6_K kernels + measured acceptance ≥ 0.9), n-gram off, streams × (1+n_max) ≤ 16. Full gate on #27 + main PASS.
- 2026-12-11 · **018 merged (#23)**: packed-src1 reuse — a matmul packs its activation into one of 4 dedicated slots
  (in front of wdata) with a key (src1 ptr/type/vec_dot_type/ne/nb); later matmuls with the identical src1 skip the
  re-quantization **and** the publishing barrier; keys dropped when a node writes into the src1 range; never with use_ref or
  `GGML_SRC1_PACK_REUSE=0`. Per batch-1 token: packs 63 → 40 (DSV4.1 q8_0), 52 → 34 (GLM q4_K); pack barriers −28…−41 %.
  Lane's oracle found + fixed two real bugs (tiled MUL_MAT_ID read the pack from wdata; slot after the work buffer got
  wiped by CONV_2D's memset). Logits byte-identical on 6 tiny models; full gate on #23 + main PASS; test-src1-pack-reuse
  under SDE PASS (digest 8fe309de04a6688b), now in gate.sh.
- 2026-12-11 · **030 merged (#21)**: MXFP4 PP GEMM on the R4 layout (decode once, 8 columns per pass, 2 columns per ymm
  accumulator); > 4 columns → GEMM, else #8's GEMV. Honest size: +10 % on the expert GEMM, +4.9 % modelled DSV4.1 PP (MXFP4
  decode is already cheap; the §5.2 ceiling needs per-256 activation scales + int16 weight scales, +5.9 % bytes → follow-up).
  **Gate caught an interaction:** with #21 the fused gate/up (#17) and unfused MUL_MAT_ID diverged for > 4 tokens/expert
  (different reduction order, ulp up to 18 019, nmse ~3e-15) → orchestrator made the fused path use the same GEMM/GEMV column
  chunking: bit-identical again, fused PP gets the GEMM. Full gate on #21 + main + fix PASS.
- 2026-12-11 · **023 merged (#24)**: `test-backend-ops --repack` (or `GGML_TEST_REPACK=1`): src0 weights in the CPU extra
  (repack) buffer types like the model loader, reference graph on plain buffers + use_ref; fails if a type with a repack path
  got no repacked case. MXFP4: MUL_MAT 92/92 (53 repacked), MUL_MAT_ID 99/99 (98 repacked) under SDE; a planted sign flip
  passes the old mode and fails `--repack` (39/92). Wired into `tbo.sh --sde-subset` (repack groups) by the orchestrator.
- 2026-12-11 · **024 merged (#22)**: NUMA planner v2 — expert replicas r (holders `{(e+shift+j) mod N}`: byte/traffic
  balance by construction, replica pairs on 1-hop QPI edges), r chosen largest-layer-first under the budget with per-layer
  degrade, `--expert-replicas 1` = v1 exactly; plan schema 2 (holders/owner/per-layer E[max]). E[max] matches costmodel v2 to
  6 decimals. Target @128K, r=2 least-loaded: DSV4.1 204.6 GB/node (84.7 %), GLM 224.4 GB/node (97.8 % — tight; degrades at
  256K+). This is the fallback; the M2 path is row-sharded experts (×1 RAM, task 032) → planner needs an `expert-rows` policy.
- 2026-12-11 · **028 merged (#20)**: ROPE/ROPE_BACK f32 bit-exact AVX1 (split cos/sin cache, cache only for the `n_rot`
  pairs read — an MLA [576,64] row did 288 rope_yarn calls for 32), SUM_ROWS/NORM vectorized (ggml_float accumulators,
  order-only change), TOP_K_MASK + DSV4_HC_COMB (Sinkhorn) bit-exact, ARGSORT per-thread work buffer (plan size added).
  SDE: 788/788 f32 + 617/617 ROPE cases; model md5 identical vector vs scalar on 4 tiny models; KLD ≤ 2e-6. Left scalar
  with reasons: SWIGLU_CLAMP/sigmoid/softplus (expf exactness), router fusion.
- 2026-12-11 · **009 merged (#19)**: hierarchical NUMA-aware `ggml_barrier` (per-node 128 B arrive/epoch lines,
  4-way root, epoch sense reversal robust to changing active-thread counts, groups = `ith % n_nodes` = #18's pinning);
  `GGML_BARRIER=flat|hier` (default hier when > 1 node), `GGML_BARRIER_FAKE_NODES` for tests; flat path = mainline code.
  Modelled flat 4.3/8.1 µs vs hier 1.3/1.7 µs at 32/64 threads → 12–26 ms saved per DSV4.1 token. **Finding:** with the
  default `GGML_OPENMP=ON` (Linux *and* our MSVC builds) `ggml_barrier` is `#pragma omp barrier` — the engine's threadpool
  never ran → all builds now `GGML_OPENMP=OFF` (`190832c`); full gate on main with OpenMP off PASS (17 tests under SDE)
  + `test-numa-repl` / `test-barrier-hier` under SDE PASS; both added to gate.sh.
- 2026-12-11 · **015 merged (#18)** (Opus lane): NUMA execution design **B** (`docs/research/numa-exec-design.md`):
  meta-backend design A rejected (CPU graph_compute is blocking, meta backend launches devices serially → 4 nodes would
  run one after another, ≈ 2.3 t/s; plus 80 all-reduces/token). New opt-in `--numa replicate`: `CPU_NUMA_REPL` buffer type
  with one copy of each dense weight per node (mbind on Linux; `GGML_NUMA_FAKE_NODES=N` for testing), threads read
  MUL_MAT / MUL_MAT_ID / GET_ROWS src0 from their node's copy (O(1) lookup); experts single-copy unless
  `GGML_NUMA_REPL_EXPERTS=1`; tensors > 4 GiB never copied (Engram). Logits byte-identical flag off/on on 9 models
  (native, SDE, QEMU 4 fake nodes × 4 threads); gate PASS; native mbind shows `bind:0`. Modelled DSV4.1 d26: cross-socket
  weight bytes 9.63 → 3.38 GB/token, 5.1 → 6.6–8.9 t/s. **M2 decision:** experts row-sharded by node (PLAN §2.1) → task 032.
- 2026-12-11 · **022 merged (#17)** (Opus lane): MoE gate+up+SwiGLU(/clamp) fused on CPU for SNB MXFP4 repacked experts —
  design (b): `ggml_cpu_try_fuse_ops` recognises MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU, packs the activation once, runs
  008's kernel into per-thread scratch, applies SwiGLU there; no loader/graph change. 0 ulp vs unfused (SDE + QEMU),
  identical PPL. Per DSV4.1 MoE layer 3 → 1 nodes, 5 → 2 barriers. Opt-outs `GGML_CPU_DISABLE_MOE_FUSION=1`,
  `GGML_CPU_DISABLE_FUSION=1`, `--no-repack`. **Orchestrator fix from the lane's finding:** `build_moe_ffn` applied the
  SwiGLU clamp only `if (gate_exps)` → merged `gate_up_exps` GGUFs of DSV4/clamp archs silently lost the clamp; now `has_gate`.
- 2026-12-11 · **016 merged (#16)**: fused lightning-indexer kernel (4 K rows in L1 × 2 heads per pass, exact in-register
  f16/bf16/q8_0 conversion, masked rows skipped; old path via `use_ref` / `GGML_INDEXER_REF=1`); 348/348 under SDE, KLD
  ≤ 1e-6, top-1 100 %. uiCA: f16 K 1696 → 907, q8_0 K 1280 → 747 cycles per 128-wide row → GLM-5.3 @128K ≈ 50 → 27
  ms/token (≈ 7 % of a token). The win is cycles; the F32 scratch was L1 traffic, not DRAM (spec corrected by the lane).
  SDE caught two AVX2 intrinsics MSVC `/arch:AVX` accepted silently → protocol item 6.
- 2026-12-11 · **First full gate on main** (`9fd90df`, all merged work through #14): `bash scripts/gate.sh` → PASS —
  build 301 s, scan WARN (MSVC runtime-dispatched AVX2 only), 15 tests PASS under SDE `-snb` incl. `tbo.sh --sde-subset`
  (125 s) and the new unit tests, smoke runs of llama-cli/bench/server. gate.sh now runs tbo + the new tests.
- 2026-12-11 · **019 merged (#15)**: AVX1 `quantize_row_q8_K` (was the only scalar activation packer), bit-exact vs
  `_ref` on 451 adversarial/fuzz cases under SDE; uiCA 2 259 → 238 cycles per 256-block (≈ 9.5×); logits byte-identical;
  inventory `docs/research/activation-quantizers.md`.
- 2026-12-11 · **001 merged (#14)**: `scripts/gate.sh` (+ `gate.ps1`): build → scan → oracle tests → summary;
  `snb_scan.py` rewritten (objdump / llvm-objdump / dumpbin backends, corrected denylist verified against SDE+QEMU,
  `--self-test` 75/75). Windows gate PASS, Linux `--quick` gate PASS on the Athlon (qemu SandyBridge). Policy: MSVC
  scan hits = WARN (CRT/STL `__isa_available`-dispatched AVX2 in every C++ binary), Linux = FAIL; AGENTS.md merge
  gate updated; object-level attribution → task 027. Orchestrator wired `tbo.sh --sde-subset` + the new unit tests
  (fp16/bf16/mxfp8/mxfp4-repack/tiny-ops/numa-plan) into gate.sh.
- 2026-12-11 · **017 merged (#13)**: AVX1 binary ops, exact unary ops, DSV4_HC_PRE/POST, RMS_NORM sum (8 double
  accumulators), ARGSORT via (key,idx) pairs (same permutation); `GGML_CPU_DISABLE_SNB_VEC=1` switch; model md5 identical
  on 4 tiny models, KLD −1e-6; 1620/1620 test-backend-ops for touched ops.
- 2026-12-11 · **007 merged (#11)**: `scripts/tbo.sh` — `--sde-subset` (18 op/type groups under SDE: 261/261 OK
  in 134 s) and `--native-full` (`-b CPU -j 2`: 27 642 OK / 0 FAIL / 3 110 unsupported, none on the M1 path, in
  25 min). Run it under `scripts/oracle-run.sh`. Gate wiring waits for 001's gate.sh.
- 2026-12-11 · **021 merged (#10)**: cost model v2 — expert replicas r × routing (owner / least-loaded /
  local-first), per-token sync term (op-inventory counts, flat vs hier barrier), per-type compute ceilings.
  Orchestrator re-derived E[max]: owner 2.807 (DSV4.1) / 3.512 (GLM), r=2 least-loaded 2.086 — match.
  **Recommended target config:** dense replicated, experts ×2 least-loaded, hierarchical barrier, fp32 scales →
  DSV4.1 d26 ≈ 7.8 t/s (205 GB/node), GLM q4k ≈ 4.2 t/s (216 GB/node); compute ceilings 39.6 → 55.9 t/s (DSV4.1)
  after fp32-scale repack — TG stays memory-bound.
- 2026-12-11 · **010 merged (#12)**: NUMA placement planner (`src/llama-numa-plan.{h,cpp}`, `llama-numa-plan` tool,
  `tests/test-numa-plan.cpp`, `docs/research/numa-plan.md`). DSV4.1 native on 4×256 GB: replicate 9.9 GB dense,
  shard experts + Engram rows → 132 GB/node (55 %), 3.2 GB local reads/node/token, 15 MB cross-node/token.
- 2026-12-11 · **014 merged (#9)**: bf16 on SNB, bit-exact — `ggml_vec_dot_bf16` AVX1 widen via `punpck{l,h}wd`
  (no p0 uops besides vmulps; uiCA 28 → 14 cycles / 32 elements), AVX1 `ggml_cpu_bf16_to_fp32` /
  `ggml_cpu_fp32_to_bf16` (RNE + NaN rules identical), SET_ROWS/CPY bf16 vectorized; BF16 SmolLM2 logits
  byte-identical; test-backend-ops bf16 MUL_MAT 241/241, GET_ROWS, CPY, SET_ROWS green under SDE.
- 2026-12-11 · **008 merged (#8)** (Opus lane): MXFP4 TG path for SNB — repack at load into 4-row
  interleave (`GGML_REPACK_MXFP4_R4_SNB`, AVX1-without-AVX2 builds only, rows % 4 == 0, MUL_MAT + MUL_MAT_ID),
  E8M0 scale kept as 1 byte (4.25 bpw, no traffic increase), GEMV for 1–4 columns (larger batches in chunks of 4).
  uiCA SNB: 7.71 weights/cycle (1 col) vs old 3.52; p0 3.75 uops/32 weights; target needs 2.43 → 3.2× headroom.
  Integer dots bit-identical; float reduction order differs (KLD ≤ 7.4e-5 on tiny qwen3moe/deepseek41 vs
  `--no-repack`, full 003 KLD pending). New `tests/test-mxfp4-repack.cpp` (test-backend-ops never uses the repack
  buffer). Accepted: scale bytes 0/1 (values < 2e-37) decode to 0. Orchestrator resolved a CMakeLists conflict
  with #7 and re-ran test-mxfp4-repack 102/102, test-mxfp8, test-quantize-fns under SDE on the merged tree.
- 2026-12-11 · **005 merged (#7)**: DSV4.1 Engram MXFP8 bug fixed. Root cause (real file header, range
  request only): Unsloth's `…-engram-MXFP8.gguf` labels `per_layer_token_embd.weight` as F8_E4M3 (type 43) but
  stores 33-byte MXFP8 blocks ([E8M0][32×E4M3]); being the only tensor in its shard, no bounds check fires and
  get_rows reads 256-byte strides over 264-byte rows. Fix: `GGML_TYPE_MXFP8 = 44` (same id as open upstream
  #33316; scalar dequant, GET_ROWS, gguf-py), loader re-types F8_E4M3 tensors whose stored size is exactly
  33/32× (logged), `deepseek41` validates the Engram table (hard error on mismatch). Proof: test-mxfp8 bit-exact
  vs Python reference under SDE; tiny gemma4 e2e KLD 0 / top-1 100 % vs unfixed KLD 1.06 / 84.6 %.
- 2026-12-11 · **004 merged (#6)**: `docs/research/fp16-audit.md` + `simd-fp16-snb.h` (branch-free SNB fp16↔fp32,
  bit-exact on all 2^16 / 2^32 inputs natively and under SDE; wired into `GGML_F32Cx8/Cx4_LOAD/STORE`,
  `ggml_vec_dot_f16_f32`, new AVX1 `ggml_vec_mad_f16_f32`); logits byte-identical to baseline. 8 lanes =
  10.3 cycles (uiCA) vs 4-cycle budget — kept exact (lossless default). **Key finding:** per-block fp16 scale
  lookups in quantized vec_dot ≈ 13–18 % of DSV4.1 TG cycles → repack with fp32 scales (task 020 for Q8_0).
- 2026-12-11 · **011 merged (#4)**: field kit v1 `kit/run.sh` (probe → deps → build → ISA scan → tests → tune →
  bench → server config → redacted `REPORT.md` + tarball), `kit/serve.sh`, owner README, 38 unit tests on 5
  machine fixtures; Athlon probe/report run with 0 key / 0 hostname leaks. **Review fixes:** API key moved
  out of `llama-server` argv (env only, test added); default ctx 16K → 128K (D2). Build/test/tune/bench stages
  only dry-run-verified (no Linux toolchain here).
- 2026-12-11 · **013 merged (#5)**: server refuses non-loopback binds without a key (`--no-api-key` escape),
  `--api-key-file` handles CRLF/BOM, KV cache default `q8_0` (flash-attn auto); PPL q8_0 60.0398 vs f16 60.0445
  on SmolLM2-135M. Note: q8_0 KV is now the default for every tool (perplexity/KLD runs included).
- 2026-12-11 · **012 merged (#3)**: `docs/research/op-inventory.md` + env-gated `LLAMA_OP_DUMP` graph dump
  (off by default, bit-identical). Per token: DSV4.1 ≈ 3.4k computed nodes / ≈ 4.0k barriers, GLM ≈ 4.1k / 5.1k;
  ≈ 78 % of nodes run scalar code; every matmul re-packs the same activation. **Review fix:** the lane's
  barrier cost (200 cycles) was far too low for 4 sockets; corrected model: flat mainline barrier ≈ 13–38 %
  of token time, hierarchical ≈ 3–5 % → task 009 is a real TG lever. Byte levers: indexer F32 staging
  (≈ 1.4 GB/token GLM @128K → task 016), mHC F32 weights (−78…115 MB), comp_k F32 casts (−40 MB).
- 2026-12-11 · `scripts/oracle-run.sh`: machine-wide run lock (≤ 4 test/SDE/model runs at once), in AGENTS.md
  and the lane protocol (Defender + many SDE runs had PCAlina at 100 % CPU).
- 2026-12-10 · **002 merged (#2)**: `tools/costmodel.py` (+ `tools/costmodel/target.json`, configs). Selftest 53/53
  vs models.md. Target TG ceilings (120 GB/s, batch 1, sparse KV):

  | model | profile | GB/token | ideal | replicate | shard | naive | RAM 1× |
  |---|---|---:|---:|---:|---:|---:|---:|
  | DSV4.1 | native | 13.02 | 9.21 | 9.14 | 7.25 | 5.11 | 501 GB |
  | DSV4.1 | d26 | 12.82 | 9.35 | 9.28 | 7.34 | 5.19 | 501 GB |
  | DSV4.1 | q4k | 9.49 | 12.62 | 12.49 | 9.08 | 7.01 | 515 GB |
  | GLM-5.3 | q8 | 42.93 | 2.79 | 2.77 | 2.04 | 1.55 | 791 GB |
  | GLM-5.3 | q4k | 23.08 | 5.10 | 5.05 | 3.74 | 2.83 | 420 GB |

  PP ceiling (batch 512, int8 realistic): DSV4.1 ≈ 40 t/s, GLM ≈ 14 t/s. No profile fits ×4 replication
  → PLAN §2.1 corrected. Doc fixes found: gate biases are [384] vectors (models.md §1.2/1.3 shape text),
  index-K scan is 18.9 MB/token at 128K over all 8 sources (not 4.4 MB).
- 2026-12-10 · **006 merged (#1)**: `llama-snb-tune` (tools/snb-tune): sysfs topology, BW/latency/barrier
  microbenches, profile schema v1 (`tools/snb-tune/PROFILE.md`), 4-node + 1-node sysfs fixtures, ctest
  `snb-tune-profile`. SDE `-snb` + QEMU SandyBridge exit 0. Target `--quick` estimate ≈ 13–15 s, 352 MiB/node.
  Unverified until the box: mbind/THP behaviour, real wall time.
- 2026-12-10 · Wave A task specs 001–006 + lane protocol (`docs/tasks/README.md`).

### Running (Pi DeepSeek / Claude Opus / Codex lanes)
| task | lane | PR | state |
|---|---|---|---|
| 001 gate-scripts | pi | #14 | **merged** |
| 002 costmodel | pi | #2 | **merged** |
| 003 tiny-models-kld | pi → orchestrator | #37 | **merged** |
| 004 fp16-free-audit | pi | #6 | **merged** |
| 005 engram-mxfp8 | pi | #7 | **merged** |
| 006 topology-autotune-skeleton | pi | #1 | **merged** |
| 007 backend-ops-ref-gate | pi | #11 | **merged** |
| 008 mxfp4-tg-kernel (Opus) | claude | #8 | **merged** |
| 009 hier-barrier | pi | #19 | **merged** |
| 010 numa-placement-planner | pi | #12 | **merged** |
| 011 field-kit-v1 | pi | #4 | **merged** |
| 012 op-inventory | pi | #3 | **merged** |
| 013 server-defaults | pi | #5 | **merged** |
| 014 bf16-snb-paths | pi | #9 | **merged** |
| 015 numa-exec (Opus) | claude | #18 | **merged** |
| 016 indexer-fused | pi | #16 | **merged** |
| 017 avx1-tiny-ops | pi | #13 | **merged** |
| 018 src1-pack-reuse | pi | #23 | **merged** |
| 019 avx1-src1-quantizers | pi | #15 | **merged** |
| 020 q8_0-tg-kernel | pi | #32 | **merged** |
| 021 costmodel-v2 | pi | #10 | **merged** |
| 022 fused-moe-gate-up (Opus) | claude | #17 | **merged** |
| 023 backend-ops-repack-mode | pi | #24 | **merged** |
| 024 numa-planner-v2 | pi | #22 | **merged** |
| 025 q4_K-tg-kernel | pi (+025b rework) | #25 | **merged** |
| 026 fa-q8_0-decode | pi | #28 | **merged** |
| 027 scan-object-attribution | pi | #70 | **merged** |
| 028 tiny-ops-round2 | pi | #20 | **merged** |
| 029 kit-e2e-qemu | pi | #65 | **merged** (M1) |
| 030 mxfp4-pp-gemm | pi | #21 | **merged** |
| 031 spec-decoding-snb (Opus) | claude | #27 | **merged** |
| 032 expert-row-shard (Opus) | claude | #29 | **merged** |
| 033 autotune-apply | pi | #26 | **merged** |
| 034 q6_K-tg-kernel | pi | #31 | **merged** |
| 035 iq4-q4_0-tg-kernels | pi | #33 | **merged** |
| 036 multi-stream-serving | pi | #30 | **merged** |
| 037 glm-dsa-long-context | pi | #35 | **merged** |
| 038 op-profile-for-kit | pi | #36 | **merged** |
| 039 long-prefill (Opus) | claude | #34 | **merged** |
| 040 numa-aware-repack (Opus) | claude | #42 | **merged** |
| 041 fa-decode-kv-split | pi | #66 | **merged** |
| 042 kit-serving-defaults | – | – | starting |
| 043 q8_0-pp-gemm | pi → codex | #69 | **merged** |
| 045 iq4-q4_0-pp-gemm | pi | #39 | **merged** |
| 046 fa-prefill-residual | pi | #51 | **merged** (path ON by default) |
| 048 indexer-prefill-gemm | pi | #50 | **merged** |
| 049 prefix-cache | pi | #38 | **merged** |
| 050 dsv41-drift (Opus) | claude | #43 | **merged** (not a bug) |
| 051 expert-prefetch (Opus) | claude | #40 | **merged** (docs/model; no code) |
| 055 kv-placement (Opus) | claude | #57 | closed, landed via #62 |
| 076 numa-plan-kv-engram (Opus) | claude | #62 | **merged** |
| 077 graph-reference-review (Opus) | claude | #67 | **merged** |
| 078 server-lan-review (Opus) | claude | #64 | **merged** |
| 082 fa-decode-vacc (Astra xhigh, priority) | codex | – | running |
| 083 q4k-gemv-gcc (Astra xhigh, priority) | codex | – | running |
| 084 glm-mtp-indexer (Astra xhigh, priority) | codex | – | running |
| 085 threadpool-stress (Astra xhigh, priority) | codex | – | running |
| 086 kv-long-context (Astra xhigh, priority) | codex | – | running |
| 087 linux-gate-athlon (Astra xhigh, priority) | codex | – | running |
| 088 kit-calibration (Astra xhigh, priority) | codex | – | running |
| 089 gate-wall-time (Astra xhigh, priority) | codex | – | running |
| 090 upstream-scan-2 (Astra xhigh, priority) | codex | – | running |
| 091 glm-prefill-sparse (Astra xhigh, priority) | codex | – | running |
| 092 ht-thread-policy (Astra xhigh, priority) | codex | – | running |
| 093 serving-determinism (Astra xhigh, priority) | codex | – | running |
| 094 drafter-numa (Astra xhigh, priority) | codex | – | running |
| 095 owner-run-guide (Astra xhigh, priority) | codex | – | running |
| 056 numa-review (Opus) | claude | #63 | **merged** |
| 058 upstream-scan (Opus) | claude | #41 | **merged** |
| 059 mhc-mix-fusion (Codex) | codex | #47 | **merged** |
| 060 r4-numa-opt-in (Sol) | codex | #49 | **merged** |
| 061 tbo-subset-trim (Codex) | codex | #44 | **merged** |
| 062 mla-kshift (Codex) | codex | #46 | **merged** (review edit) |
| 063 router-topk-fusion (Codex) | codex | – | **stopped** (< 1 %, #48) |
| 064 perf-budget-audit (Codex) | codex | #48 | **merged** |
| 065 kernel-margin-audit (Codex) | codex | #45 | **merged** |
| 066 rmsnorm-quant-fusion (Codex) | codex | – | **stopped** (< 1 %, #48) |
| 067 numa-plan-at-load (Sol) | codex | #53 | **merged** |
| 068 q4k-pp-gemm (Sol) | codex | #58 | **merged** |
| 069 q6k-numa-opt-in (Sol) | codex | #54 | **merged** |
| 070 indexer-tg-tiling (Sol) | codex | #55 | **merged** |
| 071 numa-spec-invariance (Sol) | codex | #60 | **merged** |
| 072 engram-mxfp8-e2e (Sol) | codex → orchestrator | #52 | **merged** |
| 073 perf-budget-v2 (Sol) | codex | #56 | **merged** |
| 074 fa-edge-review (Sol) | codex | – | starting |
| 075 mmid-edge-review (Sol → orchestrator) | codex | #59 | **merged** |

### Next (Wave B candidates, spec after the gate + KLD harness land)
- Q8_0 TG kernel (after 008 lands the SNB repack framework), expert sharding + per-node expert execution
  (after 015's design), fused MoE up/gate, IQ4_NL/Q4_0 kernels.

### Known facts / gotchas
- `test-backend-ops` without `-b CPU` skips CPU and tests nothing. `-b CPU` compares against the CPU
  `use_ref` reference path: a real oracle, but slow under SDE (MUL_MAT alone > 10 min) → filtered subsets (007).
- PCAlina has no objdump; `snb_scan.py` needs a dumpbin backend (task 001). Linux/ELF gate scanner:
  `docs/toolchain/scan-isa.sh` (whitelist the dr_flac `lzcnt` hits in libmtmd).
- `snb_scan.py` denylist has false positives (`vpcmpeqb`/`vpinsrb`/`vpextrb` xmm are AVX1-legal) and gaps (task 001).
- Linux oracle: Athlon X4 (qemu `-cpu SandyBridge`, gcc/clang/cmake) via `.dev/ssh/athlon.sh`; it is
  shared and loaded (~5 on 4 cores) → `nice`, `-j2`.

### Follow-ups queued (from reviews)
- #45 (065): MSVC half of the margin audit (current head, dumpbin) when PCAlina has room; full IQ4_XS super-block score; n = 4 kernels
  are p0-bound (no byte increases allowed: 6a) — only worth work if 064 ranks spec/multi-stream high.
- #43 (050): q8_0 KV (D8 default) vs f32 KV on the tiny MoE/DSA models is large (glm-dsa 0.735, qwen3moe 0.148, deepseek41 0.124,
  llama 3e-4) — random-weight routing/indexer flips, so it says little about real models; check D8 on a real small MoE (< 1B) if one
  exists in the allowed size range.
- #42 (040): Q4_K / Q4_0 / IQ4 / Q6_K repacks don't opt in to NUMA yet → task 060 (GLM-5.3 depends on it: 5.10…3.49 vs 5.03 t/s);
  DSV4.1 `wo_a` (3-D Q8_0) runs the plain kernel (#32's kernel is 2-D only).
- #41 (058): fused MoE gate/up+GLU (`repack.cpp`, `compute_forward_mmid_glu`) zeroes dst rows of expert id `-1` before the barrier;
  if dst ever aliased src1 that would race with the src1 pack. No `-1` ids are produced in `src/` today → move the zeroing after the
  barrier when the code is next touched.
- tbo.sh SDE subset: trim the per-format `--repack` groups to representative shapes (TG n=1/4, verify n=16, PP n=17/512, one MUL_MAT_ID
  with dup) so the subset stays well under budget as formats are added.
- Lanes must never run interactive git (`rebase --continue`, `commit` without `-m`/`--no-edit`): protocol note added after 003's hang.
- #34 (039, prefill): Q4_K PP GEMM on #25's layout must land with/before #25 (task 044 after 025b); ubatch 2048 for GLM (+12–15 %);
  indexer as GEMM (+4–6 % @256K); prefix-cache reuse check on tiny DSV4.1/GLM; unexplained deepseek41 KLD residual 0.038 with Q-rounding
  emulation (new FA prefill vs main) — investigate. FA decode heads-as-columns KV-range split (#28 follow-up).
- **Repack × NUMA (task 040):** SNB repack buffer types are registered before the NUMA ones → on the target a weight gets either
  its SNB kernel or node-local placement. #32 (Q8_0) gets a guard stepping aside under `--numa replicate`; 040 makes them compose.
- #25 (Q4_K repack, 025): changes required — 4.75 bpw (+5.6 % bytes, ≈ −5 % GLM TG on a memory-bound target) → byte-neutral
  rework (fp16 d/dmin via SNB converter, packed 6-bit scales unpacked in-loop) by lane 025b. Protocol item 6a (bytes rule).
- Planner: add `expert-rows` placement (node i holds rows R_i of every expert, ×1 RAM) for task 032's executor; call the
  planner at model load (#18 follow-up).
- NUMA (#18): call the 010 planner at load instead of env policy; explicit placement of single-copy weights + KV; replicas of
  repacked layouts; per-node RAM budget check; thread→node mapping with `--cpu-mask`; costmodel v2 barrier footnote assumes
  015 removes the ~4 000 barriers/token — under design B it doesn't (009's hierarchical barrier is what counts).
- costmodel: `index_scan_macs()` is 32× low (lane 016); MSVC memory-operand folding in the indexer loop (hand asm / R=6 → ~512 cycles/row).
- NUMA planner v2: expert replication factor r=2 with least-loaded routing (costmodel v2 recommendation; 109 GB/node
  free under the ×1 plan). Costmodel: r=4 row reports row-split semantics (E[max] 1.50); also model r=2 with experts
  split across both holders.
- MXFP4 (#8): `test-backend-ops` mode that places weights in the repack buffer (fits 007); dedicated MXFP4 PP kernel;
  up/gate quantize the same input twice (018 covers); prefetch distance + HT on the target; NUMA placement of
  repacked experts (015); activation scratch 5 B/value (≈ 18 MB at ubatch 512, K=7168).
- **Scanner whitelist (MSVC):** baseline `ggml-cpu.dll` has `vpcmpeqb ymm`, `vpmovmskb ymm`, `vpmaskmovd ymm`,
  `vpand ymm`, `tzcnt` at 0x1800D9290–0x1800D92F4 (dumpbin). Orchestrator checked: they sit behind
  `mov eax,[__isa_enabled]; test al,20h; je` = MSVC STL vectorized-algorithm runtime dispatch
  (`__isa_enabled & 1<<__ISA_AVAILABLE_AVX2`), never taken on SNB (SDE never trapped). Whitelist that
  function in the dumpbin backend of snb_scan.py (task 001), like dr_flac's lzcnt on Linux. Not a target bug.
- snb_scan.py: legal 128-bit forms (e.g. `vpmulld xmm`) flagged → 996 false hits on the generic repack object (lane 008).
- Engram MXFP8: end-to-end proof on a tiny `deepseek41` with an MXFP8 Engram table once 003 lands (#7 used gemma4).
- fp16 converter: exact fast path — movemask check "all 8 lanes normal" → 3.5-cycle normals path, else full path.
- snb_scan.py reports 97 pre-existing heuristic hits on the baseline MSVC binaries (seen by lane 004) → triage in 001.
- kit: `LLAMA_THREADS` = all CPUs incl. HT until the tune stage writes a profile; wire 001 gate / 006 tune /
  007 tbo / 003 tiny models into the kit when they land; `--allow-non-snb` dev flag (kit PR open question).
- Lanes started before 2026-12-11 don't know `scripts/oracle-run.sh`; check their SDE usage in review.

### Open questions / needs
- Opus (claudeAgent) lanes fail to start intermittently ("Claude Code process exited with code 2 before it
  started": 015 1st try, 022 1st try); a retry has worked so far. If it persists, report to the planning thread.
- ~~D26 file size~~ answered 2026-12-11: V4.1 Flash ≈ 500 GB (D26 amended). Placement note D26-note: experts row-sharded
  (task 032) instead of ×2 — flagged to the planning thread, owner may overrule.
- PBJLEUE WSL has only other projects' distros (asg-build, sweep-build, cliproxy-test; Debian 12, 4 cores,
  5 GB). No dedicated distro for this repo. Fake-NUMA (`numa=fake=4`) also needs a custom WSL kernel
  cmdline. Until decided, NUMA logic is tested with sysfs fixtures + QEMU on the Athlon.
