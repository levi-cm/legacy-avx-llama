# 080 — GLM-5.3 MLA latent-norm eps: take it from the publisher, not from the general RMS eps

Model · branch `task/080-glm-latent-norm-eps` · follow-up of #67 (task 077, `docs/research/graph-reference-review.md` difference #4).

## Why
GLM-5.3's `q_a_layernorm` / `kv_a_layernorm` (the MLA latent RMSNorms) run with the model-wide `rms_norm_eps` = 1e-5 here
(`build_norm` → `hparams.f_norm_rms_eps`, `src/models/glm-dsa.cpp` ~259, 365, 580, 620), as vLLM does. The publisher's own modeling
code (transformers GLM-MoE-DSA, contributed by the publisher) constructs those two norms without passing `config.rms_norm_eps`, so they
use the class default 1e-6. Planning-thread rule (2026-12-11): use the value from the publisher's official HF `config.json` (written into
GGUF metadata by the converter); if `config.json` has no field for it, use the publisher's own modeling code. `config.json` has no
latent-norm field → **1e-6**. Effect on outputs is tiny (latent variance ≫ 1e-5), but it is the reference.

## Work
1. Read the publisher's modeling code (public, code only — no weights, D30) and confirm which norms use `config.rms_norm_eps` and which
   use the default; cite file + line in the PR.
2. Add an hparam for the latent-norm eps (GGUF key `<arch>.attention.latent_norm_epsilon` if present, else 1e-6 for `glm-dsa`; other
   archs unchanged) and use it at the four latent-norm call sites (trunk + MTP graph). Teach `conversion/` to write the key only if a
   future `config.json` carries a dedicated field (don't invent one).
3. Update `scripts/tiny-models/graph-ref-check.py` (#67) to expect 1e-6 for GLM's latent norms (and add a planted fault that uses 1e-5).
4. Document the decision and the vLLM/HF disagreement in `docs/research/graph-reference-review.md` (difference #4 → resolved).

## Oracle / proof
- `bash scripts/graph-ref-check.sh` (full run) PASS incl. the new planted fault; DSV4.1 results unchanged.
- `bash scripts/gate.sh` PASS. Builds via `scripts/snb-build.sh` (lock); runs via `scripts/oracle-run.sh` (lock), 1–2 threads (D29).

## Done when
GLM latent norms use 1e-6 (or the GGUF value when present), the reference check expects it, the doc records the rule.
