# 001 — Gate scripts (`scripts/gate.sh`) + Windows-capable `snb_scan.py`

Wave A · branch `task/001-gate-scripts` · PLAN §3 M0 exit criterion, merge gate D22.

## Goal
One command that answers "is this tree mergeable from the ISA side?" on PCAlina (Windows, Git Bash) and
on Linux (Athlon/WSL): SNB-flag build → forbidden-instruction scan of every built binary → unit/kernel
tests under the ISA oracle → one summary table, non-zero exit on any failure.

## Facts you start from (verified by the orchestrator, 2026-12-10)
- `bash scripts/snb-build.sh .dev/build-snb test-quantize-fns` works on PCAlina (MSVC, `/arch:AVX`, lock).
- `sde.exe -snb -- test-quantize-fns.exe` → exit 0 in ~9 s. `llama-cli --version` under SDE → exit 0.
- `test-backend-ops` **skips the CPU backend** ("Skipping CPU backend", exit 0) because it compares
  each backend against CPU and there is no other backend. So today it tests nothing. Don't count it
  as a pass. (A reference-backend fix is a separate later task; just report it as SKIPPED.)
- PCAlina has **no objdump/llvm-objdump**. It has `dumpbin.exe` (MSVC, inside `vcvars64.bat` env:
  `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`).
- `docs/toolchain/snb_scan.py` only parses `objdump -d -M intel` output.

## Work
1. **`docs/toolchain/snb_scan.py`**
   - Disassembler backends: `objdump` → `llvm-objdump` → `dumpbin /disasm:nobytes` (auto-detect;
     `--disasm=` override). On Windows, run dumpbin through `vcvars64.bat` or locate it under the VS
     install via `vswhere`/known path. Parse dumpbin's Intel-syntax lines.
   - Denylist fixes, verified against `docs/toolchain/snb-instructions.csv` / Intel SDM:
     - false positives: `vpcmpeqb`, `vpinsrb`, `vpextrb` with **xmm** operands are AVX1-legal (move them
       to the ymm-only set, not the prefix denylist).
     - missing: `vinserti128`, `vextracti128`, `vperm2i128`, `vbroadcasti128`, `vgatherdps/qps/dpd/qpd`,
       `movbe`, `adcx`, `adox`, `rdrand` (Ivy Bridge), `rdseed`, TSX (`xbegin`, `xend`, `xabort`, `xtest`),
       SHA (`sha1*`, `sha256*`), GFNI (`gf2p8*`), VAES/VPCLMULQDQ ymm forms, `clflushopt`, `clwb`,
       AVX-VNNI (`vpdpbusd*`, `vpdpwssd*`), `vcvtne*bf16*`, AMX (`tile*`, `ldtilecfg`).
   - `--self-test`: tiny probe sources under `docs/toolchain/probes/` (one legal AVX1 file, one each
     using AVX2, FMA, F16C, BMI2, xmm `vpcmpeqb`), compiled with MSVC (`/arch:AVX`, `/arch:AVX2`) or
     zig cc; expected verdicts asserted. Keep it fast.
   - Keep exit codes 0/1/2. Print per-binary hit counts and the first 20 hits with the function symbol if
     the disassembler gives it.
2. **`scripts/gate.sh`** (bash; Git Bash on Windows, bash on Linux)
   - `gate.sh [--build-dir DIR] [--skip-build] [--quick]`.
   - Windows: build via `scripts/snb-build.sh` (targets: `test-quantize-fns test-tiled-mulmat
     test-backend-ops llama-cli llama-bench llama-server llama-perplexity llama-quantize` plus any
     other `tests/` targets that are fast and CPU-relevant). Linux: cmake with `-march=sandybridge`
     (gcc or clang) and the same `GGML_*` flags as `snb-build.sh`, `-j2` and `nice` on the Athlon.
   - Scan every `.exe`/`.dll` (Windows) or ELF executable/`.so` (Linux) in `bin/`.
   - Tests under the oracle: SDE `-snb` on Windows, `qemu-x86_64 -cpu SandyBridge` on Linux. Always
     single-threaded where a thread flag exists. `timeout` each test. Record exit codes, never parse
     "OK" text alone. `test-backend-ops` → report SKIPPED with the reason (see facts).
   - Output: summary table (step, result, seconds) on stdout and `tmp/gate/<timestamp>/summary.md`
     with logs per step. Exit 0 only if build + scan + all tests pass.
   - `--quick` = scan + `test-quantize-fns` only (for kernel lanes iterating).
3. `scripts/gate.ps1`: thin wrapper that runs `gate.sh` via Git Bash (`C:\Program Files\Git\bin\bash.exe`
   or `bash` on PATH) and passes the exit code through. Nothing else.
4. Docs: a short "Gate" section in `README.md` (how to run, what it checks, how long it takes).

## Oracle / proof required in the PR
- `python docs/toolchain/snb_scan.py --self-test` output (all verdicts as expected).
- Full `bash scripts/gate.sh` run on PCAlina against your branch: summary table + exit code.
- Linux: at least the scan + `test-quantize-fns` under `qemu-x86_64 -cpu SandyBridge` on the Athlon
  (via `.dev/ssh/athlon.sh`, build there with `nice -n 19 cmake ... -j2`, scratch dir
  `~/lavx-scratch/001/`, delete afterwards). If the Athlon build takes too long (> 60 min), cross-build
  with zig on PCAlina inside the build lock and copy the binaries over instead; say which you did.
- Report scan results for the current baseline binaries (`.dev/build-snb-msvc/bin` in the main checkout):
  hits or clean. If MSVC emits any forbidden instruction in our DLLs, list the functions. Do not fix
  kernels here; list them as follow-ups.

## Budget
No perf budget. Gate wall time on PCAlina (excluding build): target < 10 min for the full run.

## Done when
`gate.sh` exits 0 on a clean tree on PCAlina and fails (non-zero, clear message) when you plant a
forbidden instruction (prove it with the self-test probes, not by editing kernels), the Linux path ran at
least once, and the PR body has the outputs above.

## Addendum (orchestrator, after f5827e4)
`docs/toolchain/scan-isa.sh` (objdump/ELF, from the planning thread) is the Linux counterpart of
`snb_scan.py`; the Linux gate path uses it. Baseline on Linux gcc `-march=sandybridge`: clean on 3.76M
instructions except 48 `lzcnt` in `libmtmd.so` = known false positive (`rep bsr` = `lzcnt` encoding in
dr_flac's CPUID-guarded CLZ; executes as BSR on SNB). Whitelist exactly that (file + function), don't
fail on it. See `docs/research/build-baseline.md`.
