# 002 — Baseline perf model `tools/costmodel.py`

Wave A · branch `task/002-costmodel` · PLAN §5 A2. Pure Python, **no compile needed**.

## Goal
A reproducible bytes/FLOPs-per-token and roofline model for DeepSeek V4.1 Flash and GLM-5.3 (and any
GGUF arch with standard tensor names), so every later kernel/NUMA PR can state "this saves X GB/token
→ Y tok/s modelled on the target". It is the project's only source of target speed numbers (D30).

## Inputs (no big downloads, D30)
- Shapes from **either** a HF `config.json` (fetch only the JSON from huggingface.co; commit copies under
  `tools/costmodel/configs/`) **or** a GGUF file's header (metadata + tensor infos only; use `gguf-py`
  from this repo, `gguf-py/gguf`). A header-only file is fine: HTTP range-request the first N MB of a
  public GGUF (stop as soon as the tensor-info table is parsed, ≤ 64 MB per file, keep it out of git,
  put it in `tmp/`). Never download tensor data.
- Quant profile: per tensor-class type map, built-in presets:
  `native` (DSV4.1: FP8 attn/shared, MXFP4 experts, BF16 embed/head/gate) ·
  `d26` (DSV4.1: MXFP4 routed experts, Q8_0 everything else, D26 = first target) ·
  `q8` · `q4k` (Q4_K + Q6_K head) · `iq2` (2.5 bpw routed) · or `--types attn=q8_0,experts=mxfp4,...`.
  Bits/weight per ggml type from `gguf-py/gguf/constants.py` `GGML_QUANT_SIZES` (don't hardcode).
- Target numbers from `docs/research/target-hardware.md` ("Numbers the plan should use"): 30 GB/s per
  socket realistic, 120 GB/s total, remote ~4 GB/s per 8 threads, 2.9 GHz, FP32 371 GFLOPS/socket,
  int8 ~186 GMAC/s/socket realistic, barrier ~1–1.5 µs. Keep them in one `target.json` with sources.

## Output
`python tools/costmodel.py --model dsv41 --profile d26 [--ctx 131072] [--numa replicate|shard|naive] [--json]`
1. Per-component table (per layer and total): params/token, bytes/token, FLOPs/token for attention
   (incl. low-rank parts), shared expert, routed experts (top-k), router/gate, mHC (DSV4.1), Engram
   (wkv + 48 random rows), indexer, head; KV-cache bytes read per token at `--ctx` (dense fallback and
   sparse/top-k paths both shown).
2. Roofline TG tok/s: `min(BW / bytes_per_token, compute bound)` for: all-local ideal (120 GB/s),
   `replicate` (every node reads its local copy; per-node split of expert bytes), `shard` (routed
   experts split across 4 nodes, activations cross QPI; include QPI bytes/token and a per-layer reduce +
   barrier cost: layers × ops × barrier µs), `naive` (interleaved pages, 1/4 local, rest remote BW).
3. PP estimate at batch 512: FLOPs/token vs int8 realistic / FP32 peak → tok/s ceiling.
4. RAM footprint: model bytes at the profile, ×4 for full replication, vs 1 TB × 95 % (D20).
5. `--json` for machine use; markdown otherwise.

## Oracle / validation
- `python tools/costmodel.py --selftest`: asserts against the hand numbers in `docs/research/models.md`
  §1.4 / §2.4 (DSV4.1 active ≈ 16.0B params, ≈ 9.5 GB/token at Q4_K, ≈ 13.0 GB native; GLM-5.3 ≈ 40.3B,
  ≈ 23.1 GB at Q4_K, KV 89.9 KB/token BF16) within ±3 %. If your numbers disagree with the docs by more,
  find out who is wrong and say so in the PR (with the tensor list that explains it). Don't fudge.
- Also validate on a tiny real GGUF header (any public < 500M model, header only) that the GGUF path and
  the config path agree for the same model.
- Python 3.12+, stdlib + `numpy` only (gguf-py's deps are fine). Run with `python -I` only if it still
  imports gguf-py via an explicit `sys.path` insert of the repo's `gguf-py`.

## Files
`tools/costmodel.py`, `tools/costmodel/target.json`, `tools/costmodel/configs/*.json`,
`tools/costmodel/README.md` (how to use, every assumption with its source), append a "Model numbers"
section to `docs/STATUS.md` only via the PR body (orchestrator copies it).

## Done when
Selftest passes; PR body contains the full markdown output for `dsv41` × {native, d26, q4k} and
`glm53` × {q8, q4k} at ctx 8K and 128K, with `replicate` vs `shard` vs `naive` TG ceilings, and a
short list of which assumptions dominate the result.
