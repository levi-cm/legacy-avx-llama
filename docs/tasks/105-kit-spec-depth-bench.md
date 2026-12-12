# 105 — Field kit: measure speculative acceptance and speed per draft depth (data for v3 lever 2)

M2 · kit · branch `task/105-kit-spec-depth-bench` · Sol lane (D36 medium) · from #93 (`docs/research/perf-budget-v3.md`, lever 2)

## Why
Perf budget v3's largest remaining lever is the choice of draft depth. The gain depends on acceptance:
- DSpark d2 vs the shipped d3 is +6.36 % at acceptance 0.50 but −1.5 % at 0.70.
- GLM MTP d1 vs the shipped d2 is +5.08 % at 0.70, while d2 wins at 0.85.

Acceptance is a property of the real model and real text, so only the box can supply it. Today the kit (`kit/run.sh` bench stage, #85
serving defaults) never measures it. The owner's first kit run should bring back the numbers needed to set the defaults.

## Work
1. In the kit's bench stage, add a bounded **speculative depth sweep**. It runs only when a drafter is available: DSpark next to a
   `deepseek41` model, or a `glm-dsa` model with NextN blocks; use `kit/lib/serving.sh` / `gguf_info.py` to detect it.
   - Run a fixed prompt set: 3 short prompts in the repo, e.g. code, prose and Q&A, under `kit/prompts/`.
   - Use greedy decoding with a fixed token budget, e.g. 128 generated tokens per prompt, at the serving thread count.
   - Sweep DSpark depth 1/2/3, MTP depth 1/2/3, plus a no-spec baseline.
   - Use the existing `llama-server` or `llama-speculative`-style tooling of this tree. Pick whichever reports drafted, accepted and
     timing counters, and read its code to confirm what it prints.
2. Report per depth: acceptance rate, accepted tokens per verify step, tokens/s, and speedup vs the no-spec baseline. Add this as a
   table in `report/REPORT.md` and as JSON in the report archive.
   - Keep the total sweep time bounded: estimate it in the dry run and print it.
   - Add `--no-spec-sweep` to skip the sweep.
   - Respect the 3-slot × (1 + n_max) ≤ 16 invariant: the sweep uses 1 slot.
3. Feed `tools/costmodel/calibrate.py` (#82): when the report has the sweep, print the depth the model would pick per context tier.
   Print only; changing defaults is a later, data-driven step.

## Oracle / proof
- `bash kit/tests/run-tests.sh` covers the dry-run argv/env for each family, the skip flag, the no-drafter case and the JSON schema.
- A real run on PCAlina with the tiny DSpark and MTP models (`scripts/tiny-models/gen_spec_tiny.py`, `-t 1`, through
  `scripts/oracle-run.sh`) produces the table. Random-weight models give meaningless acceptance; the run only proves the plumbing.
- A calibration test where a fixture report yields the expected depth choice.

## Rules
Lane protocol `docs/tasks/README.md` items 1–11. Under D35:
- build only what you need via `scripts/snb-build.sh` (1 slot);
- run everything via `scripts/oracle-run.sh` (2 slots), at 1–2 threads with tiny models;
- no full `scripts/gate.sh`;
- Python with numpy is in `.dev/pyenv`.
