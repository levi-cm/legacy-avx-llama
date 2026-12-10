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
   machine-wide lock (≤2 compiles at once, `-j4`). It may wait for a slot. Do code reading and analysis
   while you wait, don't start other compilers in parallel. Build only the targets you need.
   Linux cross builds: `C:\rust\zig\zig.exe cc -target x86_64-linux-gnu -march=sandybridge` (counts
   as a compile: hold a slot by running it through the same lock, or keep it to single files).
4. **Load limits (D29).** Every model run, test or benchmark on PCAlina: 1–2 threads (`-t 1`/`-t 2`,
   `--threads-batch 2`, `test-backend-ops` single-threaded). Models: only random-weight tiny same-arch
   GGUFs or real models well under 1B (100–500M preferred). Always wrap long commands in `timeout`.
   Kill every process you started before you finish.
5. **Never (D30):** download or run big models (DSV4.1 Flash, GLM-5.3, anything > 1B); optimize
   disk→RAM streaming / mmap paging / partial offload; claim speed from PCAlina timings. Target speed
   comes only from uiCA / llvm-mca `-mcpu=sandybridge`, port-0 budgets and roofline/bytes-per-token
   models (`docs/research/target-hardware.md`).
6. **ISA oracle on PCAlina:** Intel SDE
   `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\sde-external-10.13.1-2026-07-28-win\sde.exe -snb -- <prog> <args>`.
   Check the exit code. SDE prints a message and stops on an instruction SNB lacks.
7. **Linux oracle (Athlon X4, Void Linux, weak + shared CPU):** `bash C:/Users/alina/levi-cm-projects/legacy-avx-llama/.dev/ssh/athlon.sh '<posix script>'`
   runs a script there, `.dev/ssh/athlon-cp.sh <local> <remote>` copies a file. It has gcc, clang,
   cmake, `qemu-x86_64` (always `-cpu SandyBridge`; without it QEMU runs AVX2 fine). Its own CPU has no
   AVX, so AVX binaries run **only** under qemu there. Rules: `nice -n 19`, `-j2`, work only in
   `~/lavx-scratch/<task-id>/`, delete it when done, leave nothing running.
8. **Git/PR.** Commit in small logical commits with clear messages. Push your branch to `origin` (credentials: the repo-local gh helper, account levi-cm) and open a PR
   against `main` with `gh pr create`. **Do not merge.** The orchestrator runs the gate, reviews and merges.
   Never push to any other remote, never change repo visibility.
9. **PR body = report.** Sections: Summary · Files · Commands run (exact, with trimmed output and exit
   codes) · Oracle results (SDE/QEMU, scan, tests, KLD if numerics) · Budget/model numbers if any ·
   Open questions · Follow-ups. Say plainly what you could not run or verify.
10. **Finish** with one line: `PR <url>, head <sha>, gate: <what you ran and its result>`.

## Shared resources

| what | where |
|---|---|
| SDE | `.dev/sde-external-10.13.1-2026-07-28-win/sde.exe` (main checkout) |
| baseline SNB build (main @ M0) | `.dev/build-snb-msvc/bin` (main checkout; read-only for lanes) |
| shared tiny models (random weights, 5 archs × f32/q8_0/q4_0/iq4_nl/q4_k/mxfp4-moe) | `C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\tiny\` + `MANIFEST.json` (sha256, params, seed, generator commit). Regenerate: `scripts/tiny-models/gen_tiny.py --probe-bin .dev/build-snb/bin --quantize-bin .dev/build-snb/bin` |
| shared real model (SmolLM2-135M-Instruct, Q8_0 + F16) | `.dev/models/real/` (URL + sha256 in `scripts/tiny-models/real-models.json`) |
| KLD harness (ref build vs test build) | `scripts/kld.sh`; fixed corpus `scripts/tiny-models/kld-text.txt`; details + noise floor in `scripts/tiny-models/README.md` |
| build slots | `.dev/build-slots/` (managed by `scripts/snb-build.sh`) |
| Athlon ssh helpers | `.dev/ssh/athlon.sh`, `.dev/ssh/athlon-cp.sh` |

Quick checks that need no big download (all `-t 1`, seconds each):

```bash
# bit-exactness of a build against itself (expect mean KLD 0, top-1 100 %)
scripts/kld.sh --ref-bin .dev/build-ref/bin --test-bin .dev/build-ref/bin \
    --model ../.dev/models/tiny/tiny-llama-f32-q8_0.gguf --mode bitexact
# numerics of the SNB build vs the scalar reference build (float path: expect ~0)
scripts/kld.sh --ref-bin .dev/build-ref/bin --test-bin .dev/build-snb/bin \
    --model ../.dev/models/tiny/tiny-deepseek41-f32.gguf --mode numerics
```

The model dir is shared, so lanes must not write there except through the generator
(`C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\` is the one path outside a lane's
worktree a lane may write to, see `docs/tasks/003-tiny-models-kld.md`).

## Task index

| # | slug | wave | depends on | status |
|---|---|---|---|---|
| 001 | gate-scripts | A | – | open |
| 002 | costmodel | A | – | open |
| 003 | tiny-models-kld | A | – | open |
| 004 | fp16-free-audit | A | – (gate 001 for merge) | open |
| 005 | engram-mxfp8 | A | – | open |
| 006 | topology-autotune-skeleton | A | – | open |
