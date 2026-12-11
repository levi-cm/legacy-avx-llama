#!/usr/bin/env python3
"""Tiny random-weight GGUFs for the speculative-decoding lossless checks (task 031).

Two outputs, both derived from the task-003 tiny models (MANIFEST.json in the shared model dir):

  glm-mtp   tiny-glm-dsa-f32.gguf + one NextN/MTP block (blk.<n_layer>, `nextn_predict_layers = 1`),
            i.e. the GLM-5.3 layout: a full glm_dsa decoder block (DSA + MLA + sigmoid MoE + shared expert)
            plus `nextn.eh_proj/enorm/hnorm/shared_head_norm`. Token embeddings and the LM head are
            the trunk's (the real checkpoint has no separate ones either).
  dspark    a `dflash`-arch DSpark drafter for tiny-deepseek41-f32.gguf in the DeepSeek-V4.1 layout of
            conversion/deepseek41.py DeepseekV41DSparkModel: `--stages` full DSV4 blocks (single-pass
            mHC, MLA-style single-KV attention with sinks, sqrtsoftplus MoE + shared expert), fc /
            enc.output_norm over the target features of `target_layers`, a Markov head
            (markov_w1/markov_w2) and a confidence head (conf_proj). Token embeddings and the LM head
            are the target's (shared at runtime through ctx_other), exactly like the real 7.98 GB
            Unsloth drafter.

Weights: same init as scripts/tiny-models/gen_tiny.py (task 003): matrices N(0, 1/sqrt(fan_in)),
norms 1 + 0.02 N(0,1), router N(0, 2/sqrt(n_embd)), biases/sinks N(0, 0.05), hc scales
1 + 0.05 N(0,1); one deterministic stream per tensor (SeedSequence([seed, crc32(name)])).
The trunk tensors of glm-mtp are copied bit for bit from the source file.

  gen_spec_tiny.py --src-dir DIR --out-dir DIR [--seed 1234] [--stages 3] [--block-size 5]
                   [--target-layers 1,2,3] [--what glm-mtp,dspark]

Needs numpy + gguf-py (repo copy). Output files are < 50 MB (D29).
"""

from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf.constants import ExpertGatingFuncType, GGUFValueType  # noqa: E402

DEFAULT_DIR = Path(r"C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\tiny")


def rng_for(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(name.encode())]))


def init_tensor(seed: int, name: str, ne: list[int], n_embd: int) -> np.ndarray:
    """ne = ggml order (ne[0] = fan-in); returns a float32 array of numpy shape reversed(ne)."""
    r = rng_for(seed, name)
    shape = tuple(reversed(ne))
    base = name.split(".")[-2] if name.endswith((".weight", ".bias")) else name
    if name.endswith(".bias") or "sinks" in name or base.endswith("_base"):
        a = r.normal(0.0, 0.05, shape)
    elif "norm" in base:
        a = 1.0 + 0.02 * r.normal(0.0, 1.0, shape)
    elif base.endswith("_scale"):
        a = 1.0 + 0.05 * r.normal(0.0, 1.0, shape)
    elif base == "ffn_gate_inp":
        a = r.normal(0.0, 2.0 / np.sqrt(n_embd), shape)
    else:
        a = r.normal(0.0, 1.0 / np.sqrt(ne[0]), shape)
    return a.astype(np.float32)


def copy_kv(reader: gguf.GGUFReader, writer: gguf.GGUFWriter, src_arch: str, dst_arch: str,
            override: dict, skip_prefixes: tuple[str, ...] = ()) -> None:
    """Copy every metadata key (renaming the arch prefix), applying `override` {key: (value, vtype, subtype)}."""
    done = set()
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        if any(key.startswith(p) for p in skip_prefixes):
            continue
        new_key = dst_arch + key[len(src_arch):] if key.startswith(src_arch + ".") else key
        if new_key in override:
            continue
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            sub = field.types[1] if len(field.types) > 1 else GGUFValueType.INT32
            writer.add_key_value(new_key, field.contents(), vtype, sub_type=sub)
        else:
            writer.add_key_value(new_key, field.contents(), vtype)
        done.add(new_key)
    for key, (val, vtype, sub) in override.items():
        if sub is None:
            writer.add_key_value(key, val, vtype)
        else:
            writer.add_key_value(key, val, vtype, sub_type=sub)


def field(reader: gguf.GGUFReader, key: str):
    f = reader.fields.get(key)
    return None if f is None else f.contents()


# --------------------------------------------------------------------------------------------------
# GLM-5.3 style MTP block on top of tiny-glm-dsa
# --------------------------------------------------------------------------------------------------

def gen_glm_mtp(src: Path, out: Path, seed: int, share_trunk_indexer: bool = False) -> None:
    r = gguf.GGUFReader(str(src))
    arch = field(r, "general.architecture")
    assert arch == "glm-dsa", arch
    n_layer = int(field(r, f"{arch}.block_count"))
    n_embd = int(field(r, f"{arch}.embedding_length"))
    il = n_layer  # the NextN block

    w = gguf.GGUFWriter(str(out), arch)
    U32, BOOL, STR = GGUFValueType.UINT32, GGUFValueType.BOOL, GGUFValueType.STRING
    copy_kv(r, w, arch, arch, {
        f"{arch}.block_count":                          (n_layer + 1, U32, None),
        f"{arch}.nextn_predict_layers":                 (1, U32, None),
        f"{arch}.attention.indexer.share_for_mtp_iteration": (True, BOOL, None),
        "general.name":                                 (f"tiny-glm-dsa-mtp-{seed}", STR, None),
    })

    tensors = {t.name: t for t in r.tensors}
    for t in r.tensors:
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)

    # Copy the MoE block's shapes and initialize independent MTP weights.
    prefix = f"blk.{n_layer - 1}."
    for name, t in tensors.items():
        if not name.startswith(prefix) or ".indexer." in name:
            continue
        new = f"blk.{il}." + name[len(prefix):]
        ne = [int(x) for x in t.shape]
        w.add_tensor(new, init_tensor(seed, new, ne, n_embd))
    if not share_trunk_indexer:
        # The last trunk layer can share an indexer and have no indexer tensors of its own.
        indexer_layer = max(int(name.split(".")[1]) for name in tensors if name.endswith(".indexer.attn_k.weight"))
        prefix = f"blk.{indexer_layer}.indexer."
        for name, t in tensors.items():
            if name.startswith(prefix):
                new = f"blk.{il}.indexer." + name[len(prefix):]
                w.add_tensor(new, init_tensor(seed, new, [int(x) for x in t.shape], n_embd))
    for name, ne in ((f"blk.{il}.nextn.eh_proj.weight", [2 * n_embd, n_embd]),
                     (f"blk.{il}.nextn.enorm.weight", [n_embd]),
                     (f"blk.{il}.nextn.hnorm.weight", [n_embd]),
                     (f"blk.{il}.nextn.shared_head_norm.weight", [n_embd])):
        w.add_tensor(name, init_tensor(seed, name, ne, n_embd))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# --------------------------------------------------------------------------------------------------
# DeepSeek-V4.1 DSpark drafter (arch dflash) for tiny-deepseek41
# --------------------------------------------------------------------------------------------------

def gen_dspark(src: Path, out: Path, seed: int, n_stage: int, block_size: int, target_layers: list[int],
               n_expert: int, n_expert_used: int, n_ff_exp: int, q_lora: int, markov_rank: int,
               swa: int) -> None:
    r = gguf.GGUFReader(str(src))
    tarch = field(r, "general.architecture")
    assert tarch == "deepseek41", tarch
    g = lambda k: field(r, f"{tarch}.{k}")  # noqa: E731
    n_embd = int(g("embedding_length"))
    n_head = int(g("attention.head_count"))
    n_vocab = len(r.fields["tokenizer.ggml.tokens"].data)
    hd = None
    for t in r.tensors:
        if t.name == "blk.0.attn_kv.weight":
            hd = int(t.shape[1])
    assert hd is not None
    o_groups = int(g("attention.output_group_count"))
    o_lora = int(g("attention.output_lora_rank"))
    hc = int(g("hyper_connection.count"))
    hc_dim, hc_mix = hc * n_embd, (2 + hc) * hc
    assert max(target_layers) < int(g("block_count"))

    arch = "dflash"
    A = lambda k: f"{arch}.{k}"  # noqa: E731
    U32, F32, BOOL, STR, ARR = (GGUFValueType.UINT32, GGUFValueType.FLOAT32, GGUFValueType.BOOL,
                                GGUFValueType.STRING, GGUFValueType.ARRAY)
    w = gguf.GGUFWriter(str(out), arch)
    kv = {
        "general.name":                          (f"tiny-dspark-dsv41-{seed}", STR, None),
        "general.file_type":                     (0, U32, None),
        A("block_count"):                        (n_stage, U32, None),
        A("context_length"):                     (int(g("context_length")), U32, None),
        A("embedding_length"):                   (n_embd, U32, None),
        A("feed_forward_length"):                (n_ff_exp, U32, None),
        A("attention.head_count"):               (n_head, U32, None),
        A("attention.head_count_kv"):            (1, U32, None),
        A("attention.key_length"):               (hd, U32, None),
        A("attention.value_length"):             (hd, U32, None),
        A("rope.dimension_count"):               (int(g("rope.dimension_count")), U32, None),
        A("rope.freq_base"):                     (float(g("rope.freq_base")), F32, None),
        A("attention.layer_norm_rms_epsilon"):   (float(g("attention.layer_norm_rms_epsilon")), F32, None),
        A("attention.q_lora_rank"):              (q_lora, U32, None),
        A("attention.sliding_window"):           (swa, U32, None),
        A("expert_count"):                       (n_expert, U32, None),
        A("expert_used_count"):                  (n_expert_used, U32, None),
        A("expert_feed_forward_length"):         (n_ff_exp, U32, None),
        A("expert_shared_count"):                (1, U32, None),
        A("expert_weights_scale"):               (float(g("expert_weights_scale")), F32, None),
        A("expert_weights_norm"):                (True, BOOL, None),
        A("expert_gating_func"):                 (int(ExpertGatingFuncType.SQRTSOFTPLUS), U32, None),
        A("swiglu_clamp_exp"):                   ([10.0] * n_stage, ARR, F32),
        A("swiglu_clamp_shexp"):                 ([10.0] * n_stage, ARR, F32),
        A("attention.output_group_count"):       (o_groups, U32, None),
        A("attention.output_lora_rank"):         (o_lora, U32, None),
        A("attention.compress_ratios"):          ([0] * n_stage, ARR, U32),
        A("hyper_connection.count"):             (hc, U32, None),
        A("hyper_connection.sinkhorn_iterations"): (int(g("hyper_connection.sinkhorn_iterations")), U32, None),
        A("hyper_connection.epsilon"):           (float(g("hyper_connection.epsilon")), F32, None),
        A("hyper_connection.single_pass"):       (True, BOOL, None),
        A("block_size"):                         (block_size, U32, None),
        A("target_layers"):                      (target_layers, ARR, GGUFValueType.INT32),
        A("sample_from_anchor"):                 (True, BOOL, None),
        A("has_confidence_head"):                (True, BOOL, None),
        "tokenizer.ggml.mask_token_id":          (n_vocab - 3, U32, None),
    }
    for k, (val, vtype, sub) in kv.items():
        if sub is None:
            w.add_key_value(k, val, vtype)
        else:
            w.add_key_value(k, val, vtype, sub_type=sub)
    # same tokenizer as the target (common_speculative_are_compatible compares the vocabs)
    for key, fld in r.fields.items():
        if not key.startswith("tokenizer.") or key in kv:
            continue
        vtype = fld.types[0]
        if vtype == GGUFValueType.ARRAY:
            w.add_key_value(key, fld.contents(), vtype, sub_type=fld.types[1])
        else:
            w.add_key_value(key, fld.contents(), vtype)

    tensors: list[tuple[str, list[int]]] = [
        ("fc.weight",              [len(target_layers) * n_embd, n_embd]),
        ("enc.output_norm.weight", [n_embd]),
        ("output_norm.weight",     [n_embd]),
        ("markov_w1.weight",       [markov_rank, n_vocab]),
        ("markov_w2.weight",       [markov_rank, n_vocab]),
        ("conf_proj.weight",       [n_embd + markov_rank, 1]),
    ]
    for i in range(n_stage):
        b = f"blk.{i}."
        tensors += [
            (b + "attn_norm.weight",       [n_embd]),
            (b + "attn_sinks.weight",      [n_head]),
            (b + "attn_q_a.weight",        [n_embd, q_lora]),
            (b + "attn_q_a_norm.weight",   [q_lora]),
            (b + "attn_q_b.weight",        [q_lora, n_head * hd]),
            (b + "attn_kv.weight",         [n_embd, hd]),
            (b + "attn_kv_a_norm.weight",  [hd]),
            (b + "attn_output_a.weight",   [n_head * hd // o_groups, o_lora, o_groups]),
            (b + "attn_output_b.weight",   [o_groups * o_lora, n_embd]),
            (b + "hc_attn_fn.weight",      [hc_dim, hc_mix]),
            (b + "hc_attn_base.weight",    [hc_mix]),
            (b + "hc_attn_scale.weight",   [3]),
            (b + "hc_ffn_fn.weight",       [hc_dim, hc_mix]),
            (b + "hc_ffn_base.weight",     [hc_mix]),
            (b + "hc_ffn_scale.weight",    [3]),
            (b + "ffn_gate_inp.weight",    [n_embd, n_expert]),
            (b + "exp_probs_b.bias",       [n_expert]),
            (b + "ffn_norm.weight",        [n_embd]),
            (b + "ffn_gate_exps.weight",   [n_embd, n_ff_exp, n_expert]),
            (b + "ffn_down_exps.weight",   [n_ff_exp, n_embd, n_expert]),
            (b + "ffn_up_exps.weight",     [n_embd, n_ff_exp, n_expert]),
            (b + "ffn_gate_shexp.weight",  [n_embd, n_ff_exp]),
            (b + "ffn_down_shexp.weight",  [n_ff_exp, n_embd]),
            (b + "ffn_up_shexp.weight",    [n_embd, n_ff_exp]),
        ]
    for name, ne in tensors:
        w.add_tensor(name, init_tensor(seed, name, ne, n_embd))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--what", default="glm-mtp,dspark")
    ap.add_argument("--glm-mtp-share-trunk-indexer", action="store_true", help="omit MTP indexer weights")
    ap.add_argument("--stages", type=int, default=3, help="DSpark stages (DSV4.1: 3)")
    ap.add_argument("--block-size", type=int, default=5, help="DSpark block size (DSV4.1 dspark_block_size: 5)")
    ap.add_argument("--target-layers", default="1,2,3")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    what = set(args.what.split(","))
    if "glm-mtp" in what:
        out = args.out_dir / "tiny-glm-dsa-mtp-f32.gguf"
        gen_glm_mtp(args.src_dir / "tiny-glm-dsa-f32.gguf", out, args.seed, args.glm_mtp_share_trunk_indexer)
        print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")
    if "dspark" in what:
        out = args.out_dir / "tiny-dspark-dsv41-f32.gguf"
        gen_dspark(args.src_dir / "tiny-deepseek41-f32.gguf", out, args.seed, args.stages, args.block_size,
                   [int(x) for x in args.target_layers.split(",")], n_expert=8, n_expert_used=2, n_ff_exp=256,
                   q_lora=128, markov_rank=16, swa=32)
        print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
