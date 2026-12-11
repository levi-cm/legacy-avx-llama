# 068 — Q4_K R4 prompt-processing GEMM (8-column tile, decode once per weight block)

M3 · branch `task/068-q4k-pp-gemm` · builds on #25 (Q4_K R4 byte-neutral repack, 4-column chunks), #39 (task 045: the same move for
Q4_0/IQ4: `gemm_*_r4_snb`, dispatch only for n > `GGML_CPU_BATCH_INVARIANT_N`), #45 (kernel margins), #48 (perf budget).

## Why
GLM-5.3 q4k prefill at 128K is ≈ 7.9 t/s (#48, `docs/research/perf-budget-m1.md`): dense Q4_K weights 16.8 ms + routed experts 22.9 ms
of 127 ms per prompt token are **compute-bound** on the Q4_K R4 4-column chunk path. #45 measured that path on the target compiler
(GCC 14 `-march=sandybridge`): 8.92 MAC/cycle at n = 4 with spills (load ports 430 / p4 260 / p0 371 per 459-cycle iteration); clang's
older number was 10.65. #39 showed an 8-column tile that decodes a 4-row block once and reuses it over 8 columns reaches 11.5 MAC/c
for Q4_0. Same idea for Q4_K: the 6-bit scales/mins unpack and nibble split amortized over 8 columns.

## Work
1. `gemm_q4_K_r4_snb<NCP>` in `ggml/src/ggml-cpu/arch/x86/repack.cpp`: 4-row R4 block decoded once (scales/mins, nibbles), reused for
   2..8 columns, AVX1 float + 128-bit integer only, q8_K activations (bsums for the mins term as today). Keep the register live set
   small enough that **GCC** does not spill (check the GCC loop on the Athlon, not only MSVC).
2. Dispatch like #39: only for n > `GGML_CPU_BATCH_INVARIANT_N` (16); 5..16 keep #25's path (spec-decoding batch invariance, #27);
   odd tail column on the GEMV. MUL_MAT and MUL_MAT_ID (dup-id row map sizing per hotfix 3da0ce3). No layout or byte change (6a).
3. Must compose with #42/#49's NUMA opt-in: weights via `ggml_cpu_src_data` / `ggml_cpu_mmid_expert_data`, row ranges unchanged.

## Oracle / proof
- `tests/test-q4k-repack.cpp` extended (n = 17/18/19/21/23/32/33/64/512, MUL_MAT_ID broadcast/per-slot/dup ids, odd tails) and prove
  real GEMM calls happen (as #39 did); under SDE via `bash scripts/oracle-run.sh --sde -- ...`, 1 and 2 threads.
- uiCA `-arch SNB` + llvm-mca `-mcpu=sandybridge` on the **GCC** loop (Athlon, `nice -n 19`, `~/lavx-scratch/068/`, delete when done)
  and the MSVC loop: MAC/cycle at n = 512 vs #25's path (protocol 6b) and vs #45's numbers.
- KLD: `scripts/kld-truth.sh` main build vs PR build on tiny `glm-dsa` q4_k and `llama` q4_k (and a real < 500 M model quantized to
  Q4_K if one is in `.dev/models/real/`): not farther from the F32 truth. `test-spec-batch-invariance` PASS.
- `bash scripts/gate.sh` PASS (the 061 `snb_gate` cases already cover n = 17/19/21/23/64 for q4_K). Builds via `scripts/snb-build.sh`
  (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
Q4_K PP runs an 8-column GEMM above n = 16 at ≥ 1.2× #25's GCC MAC/cycle, batch invariance intact, gate green.
