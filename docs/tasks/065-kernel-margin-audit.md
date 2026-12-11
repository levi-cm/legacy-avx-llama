# 065 — Audit the compute margin of every SNB TG/PP kernel on the target (uiCA/llvm-mca), with HT and 8 threads per socket

Analysis + small fixes only if a kernel fails · branch `task/065-kernel-margin-audit` · covers #8/#21 (MXFP4), #17 (fused gate/up),
#25 (Q4_K), #32 (Q8_0), #33/#39 (Q4_0/IQ4), 034 (Q6_K, if merged), #28 (FA q8_0 decode), #16 (indexer).

## Why
Protocol 6a lets repacks stay byte-neutral only while each kernel keeps **≥ 1.5× compute margin** over the memory bound
(30 GB/s/socket on 8 cores at 2.7 GHz, `docs/research/target-hardware.md`). Each lane measured its own kernel, in its own session,
with its own assumptions (some per-column, some per 4-column block, some with HT, some not; #39 found a 13 % disagreement with #33's
published IQ4_XS number). M1 needs one consistent table.

## Work
1. For each kernel's inner loop (TG GEMV at n = 1 and n = 4; PP GEMM at n = 512 where it exists): extract the hot loop from the
   **MSVC SNB build** (dumpbin, the binary that runs under SDE) **and** a gcc `-march=sandybridge -O3` build (the target compiler: Athlon,
   `.dev/ssh/athlon.sh`, `nice`, `-j2`), run uiCA `-arch SNB` (and llvm-mca `-mcpu=sandybridge` as a cross-check) on both.
2. Convert to weights/cycle/core and to the required rate at the memory bound (bytes/weight of the format × 30 GB/s / 8 cores /
   2.7 GHz); margin = achieved / required. Add the HT case (two threads share ports: half the per-thread throughput, check the
   per-core sum still ≥ 1.5×) and the turbo-off case.
3. Note compiler differences (MSVC vs gcc codegen: memory-operand folding, spills) that change the margin by > 10 %.
4. Any kernel under 1.5× (or under 1.0× for PP vs the plain path, protocol 6b): file a follow-up with the port-0 bottleneck; fix
   in this task only if the fix is local and < ~50 lines (then the full kernel oracles apply).

## Oracle / proof
- `docs/research/kernel-margins.md`: one table (format × path × compiler × HT), the uiCA/llvm-mca commands and the extracted loops
  (or their addresses + a script that extracts them: `tools/` script welcome).
- Athlon: work only in `~/lavx-scratch/065/`, delete it when done, `nice -n 19`, `-j2`, nothing left running.
- If you change code: `bash scripts/gate.sh` PASS; builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock).

## Done when
Every SNB kernel on the TG/PP path has a consistent margin number on the target compiler, with the < 1.5× cases listed as tasks.
