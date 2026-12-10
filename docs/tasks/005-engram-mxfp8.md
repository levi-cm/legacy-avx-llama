# 005 — Fix: DSV4.1 Engram MXFP8 table misread as F8_E4M3

Wave A · branch `task/005-engram-mxfp8` · known upstream bug (UPSTREAM.md, models.md §1.6), must be
fixed before M1.

## Background
DeepSeek V4.1 Flash has an Engram n-gram memory (`per_layer_token_embd.weight`, see
`src/models/deepseek41.cpp` ~:149-164, loaded `TENSOR_READ_LAZY`; external file via `--ple FNAME`,
`common/arg.cpp` ~:3052, split handling `src/llama-model-loader.cpp` ~:660-700). Unsloth ships the table
as a separate GGUF in **MXFP8** (202.8 GB, "lossless": FP8 E4M3 values + E8M0 (ue8m0) shared scale per
32-element block). Upstream builds b12233+ read it as plain `GGML_TYPE_F8_E4M3` (43), i.e. without
the block scales → wrong rows → bad output, silently.

## Goal
The Engram table in MXFP8 (and the other Unsloth Engram variants: Q6_K, Q5_K, IQ4_NL, and BF16 from
mainline's converter) is decoded exactly, and a misread can never be silent again.

## Work
1. **Find the real on-disk format.** Without downloading tensor data (D30): HTTP range-request only the
   GGUF header of the Unsloth Engram MXFP8 file (huggingface.co, repo
   `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`; list files via the HF API; ≤ 64 MB per header, in `tmp/`,
   not in git). Parse it with this repo's `gguf-py`. Record: tensor names, ggml type ids, shapes, byte
   sizes, any metadata keys about the format (e.g. a type id that isn't in our `ggml.h`, a companion
   scale tensor, or a key that says MXFP8). Also fetch the first few KB of tensor data of one row block
   only if needed to confirm the layout (state the byte range you fetched).
2. **Root-cause** in our tree: which code path maps the file's type/layout to `F8_E4M3` (loader type
   check, gguf type table, `--ple` split loader, or the get_rows/dequant used by the Engram lookup in
   the graph). Write it down with file:line in the PR.
3. **Fix**, choosing the smallest correct design:
   - If the file uses a distinct type id/layout: add proper support (e.g. a `GGML_TYPE_MXFP8` block type
     = 32 × E4M3 + 1 × E8M0, with scalar `dequantize_row`, `get_rows` support on CPU, and gguf-py
     constants), or decode it via existing types if it maps exactly.
   - If it is F8_E4M3 values + a separate scale tensor: apply the scales in the Engram lookup.
   - In all cases: **fail loudly** at load if the Engram tensor's type/size is not one we decode
     correctly (size mismatch vs expected bytes = hard error, not a warning).
   - Only CPU paths. Don't add AVX2 code. Use the existing E8M0 helpers (MXFP4 uses E8M0 too, see
     `ggml/src/ggml-quants.c` and `ggml-common.h`).
   - Upstream may have fixed this after 39e0748; don't cherry-pick blindly, but if you find the upstream
     fix (github.com/ggml-org/llama.cpp PRs/issues mentioning MXFP8 Engram), say so and follow
     UPSTREAM.md's cherry-pick method if it applies cleanly.
4. **Python reference decoder** `scripts/mxfp8_ref.py`: decode MXFP8 blocks with numpy from the spec
   (OCP MX spec: E4M3 with bias 7, max 448, NaN = S.1111.111, no inf; E8M0 = 2^(e-127), 0xFF = NaN).

## Oracle / proof
- `tests/test-mxfp8.cpp` (or extend `test-quantize-fns` if that fits better): exhaustive over all 256
  E4M3 codes × a set of E8M0 scales (incl. 0, 1, 127, 254, 255): C dequant == Python reference
  bit-for-bit (dump from the test, compare in the PR run), plus `get_rows` on a small random tensor.
  Run under SDE `-snb`, exit 0.
- Tiny end-to-end: a tiny `deepseek41` GGUF with an MXFP8 Engram table, built either by task 003's
  generator (if merged) or by a small script of yours (`gguf-py`), with a BF16 copy of the same table as
  the reference: logits from MXFP8 table == logits from BF16 table within KLD ≤ 1e-6 (the values are
  exactly representable). Show the misread on the unfixed baseline (`.dev/build-snb-msvc/bin`, main
  checkout) produces a large KLD → proves the test catches the bug. If the tiny-model route is blocked
  by missing pieces, say exactly what, and deliver the unit-level proof.
- Runs: `-t 1`. Nothing bigger than the tiny model (D29/D30).

## Done when
Root cause documented, fix + loud failure in place, unit test bit-exact under SDE, end-to-end proof (or
documented blocker), `UPSTREAM.md` "Known upstream issue" updated to "fixed in <commit>".
