# 027 — Make merge-gate item 2 enforceable on Windows: scan project objects, not just linked DLLs

Wave B · branch `task/027-scan-object-attribution` · follow-up of #14 (task 001, F1/F2).

## Why
On MSVC builds `snb_scan.py` can never be clean on the final DLL/EXE: the CRT/STL (`msvcprt.lib` vector algorithms,
`__isa_available`-guarded AVX2) is linked into every C++ binary (baseline 585 hits in 11/14 binaries, none in our
kernels). So `scripts/gate.sh` reports Windows scan hits as WARN and lets SDE decide. AGENTS.md (merge gate item 2)
says hits **inside project objects** must still fail — the gate can't tell them apart yet.

## Work
1. In `snb_scan.py` (dumpbin backend) and `scripts/gate.sh`: scan the **project object files** (`*.obj` under the
   build dir for the ggml / ggml-base / ggml-cpu / llama / common / tools targets) instead of, or in addition to, the
   linked binaries; attribute each hit to its `.obj` (and function symbol when dumpbin gives it).
2. Policy: any hit in a project `.obj` = FAIL (except an explicit, reviewed allow-list file
   `docs/toolchain/scan-allow.txt` with `object:function:mnemonic` + reason, e.g. a compiler-generated
   `__isa_available`-guarded block inside our own TU — #14 found `vpsravd xmm` in `ggml-quants.c.obj` that disappears
   with `/arch:AVX`: check whether that TU is built without `/arch:AVX` and fix the flag instead of allow-listing).
   Hits only in CRT/STL (`msvcprt.lib` objects, not ours) = WARN as today. Keep `--strict-scan`.
3. Linux path unchanged (ELF scan of final binaries is already clean; dr_flac `lzcnt` whitelist stays).
4. Show the result on current `main`: list of project objects scanned, hits (expected: zero after the flag fix),
   CRT-only hits WARN.

## Oracle / proof
`python docs/toolchain/snb_scan.py --self-test` still passes; a planted object (compile one probe from
`docs/toolchain/probes/avx2_int.c` into the project build dir) makes the gate FAIL with attribution; full
`bash scripts/gate.sh` on your branch → PASS (or a real project hit found and fixed). Builds via
`scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock).

## Done when
Gate item 2 is enforced on Windows for project code, allow-list (if any) reviewed in the PR, gate PASS on main.
