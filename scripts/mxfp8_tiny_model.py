#!/usr/bin/env python3
"""Tiny gemma4 model with a per-layer (Engram-style) embedding table, for the MXFP8 fix test (task 005).

DeepSeek-V4.1-Flash's Engram table cannot be built on a dev machine (202 GB, D30), and a tiny
`deepseek41` GGUF is the deliverable of task 003 (not merged). gemma4 has the same kind of per-layer
token embedding table (`per_layer_token_embd.weight`: gathered with GET_ROWS and projected into the
residual stream on every layer), so it exercises exactly the loader + GET_ROWS path that the MXFP8 fix
touches, in a few MB.

Everything except the table is identical in the written files, so any logit difference comes from the
table. The table holds exact E4M3 codes with an E8M0 scale of 1.0, so the BF16 copy and the MXFP8 copy
are bit-identical in value:

  tiny-gemma4-bf16.gguf        table as BF16 (reference)
  tiny-gemma4-mxfp8.gguf       table as GGML_TYPE_MXFP8 (type 44, correctly labelled)
  tiny-gemma4-mislabeled.gguf  table labelled F8_E4M3 (type 43) but stored as MXFP8: the layout of the
                               Unsloth Engram file that older builds silently misread
  tiny-gemma4-misread-f32.gguf the values a build that trusts the F8_E4M3 label reads from that file
                               (rows at a 32-value stride, scales dropped), as F32: what the bug does
  engram-mxfp8-ple.gguf        only that mislabeled table, to attach with --ple

usage: python scripts/mxfp8_tiny_model.py --out DIR
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

import gguf  # noqa: E402

ARCH = "gemma4"

# 2 layers (one sliding-window, one full attention), small dense FFN, no MoE
N_LAYER     = 2
N_EMBD      = 64
N_HEAD      = 2
N_HEAD_KV   = 1
N_EMBD_HEAD = 32
N_FF        = 128
N_PER_LAYER = 32   # embedding_length_per_layer_input; table row width = N_PER_LAYER*N_LAYER = 64
N_SWA       = 8
ROPE_DIM    = N_EMBD_HEAD
CTX         = 256

# E4M3 codes for the table: finite values of both signs, both zeroes, and the largest magnitudes
E4M3_CODES = np.array([
    0x00, 0x80, 0x38, 0xB8, 0x40, 0xC0, 0x48, 0xC8, 0x50, 0xD0, 0x30, 0xB0, 0x78, 0xF8, 0x7E, 0xFE,
], dtype=np.uint8)


def e4m3_to_fp32(bits: np.ndarray) -> np.ndarray:
    """OCP E4M3 -> fp32 (exact; the same decode as scripts/mxfp8_ref.py)."""
    b = np.asarray(bits, dtype=np.uint8)
    sign = np.where(b & 0x80, np.float32(-1.0), np.float32(1.0))
    mag = b & np.uint8(0x7F)
    exp = (mag >> np.uint8(3)).astype(np.int32)
    man = (mag & np.uint8(0x07)).astype(np.float32)
    val = np.where(
        exp == 0,
        man * np.float32(2.0 ** -9),
        (np.float32(1.0) + man * np.float32(0.125)) * np.exp2(exp - 7).astype(np.float32),
    )
    return (sign * val).astype(np.float32, copy=False)


# code <-> value tables for the exact (finite) E4M3 values
_ALL_CODES = np.arange(256, dtype=np.uint8)
_ALL_VALUES = e4m3_to_fp32(_ALL_CODES)
_FINITE = ~np.isnan(_ALL_VALUES)
_CODES = _ALL_CODES[_FINITE]
_VALUES = _ALL_VALUES[_FINITE]
_ORDER = np.argsort(_VALUES)
_VALUES_SORTED = _VALUES[_ORDER]
_CODES_SORTED = _CODES[_ORDER]


def value_to_code(values: np.ndarray) -> np.ndarray:
    """Exact E4M3 code for each fp32 value (they must be E4M3-representable)."""
    flat = np.asarray(values, dtype=np.float32).ravel()
    idx = np.searchsorted(_VALUES_SORTED, flat)
    idx = np.clip(idx, 0, _VALUES_SORTED.size - 1)
    if not np.all(_VALUES_SORTED[idx] == flat):
        raise ValueError("value is not exactly representable in E4M3")
    return _CODES_SORTED[idx].astype(np.uint8)


def mxfp8_bytes(values: np.ndarray) -> np.ndarray:
    """(rows, width) exact E4M3 values with scale 1.0 -> (rows, width/32*33) uint8 MXFP8 blocks."""
    rows, width = values.shape
    assert width % 32 == 0
    codes = value_to_code(values).reshape(rows, width // 32, 32)
    # one E8M0 scale byte (127 = 1.0) + 32 E4M3 values per block, as in the Unsloth Engram file
    out = np.zeros((rows, width // 32, 33), dtype=np.uint8)
    out[:, :, 0] = 127
    out[:, :, 1:] = codes
    return out.reshape(rows, width // 32 * 33)


def read_tokenizer(path: Path) -> tuple[list[tuple[str, object, gguf.GGUFValueType, gguf.GGUFValueType | None]], int]:
    """The tokenizer.* keys of a shipped vocab GGUF: (key, value, type, sub_type), vocab size."""
    reader = gguf.GGUFReader(str(path))
    keys = []
    n_vocab = 0
    for field in reader.fields.values():
        if not field.name.startswith("tokenizer."):
            continue
        val_type = field.types[0]
        if val_type == gguf.GGUFValueType.ARRAY:
            keys.append((field.name, field.contents(), val_type, field.types[-1]))
        else:
            keys.append((field.name, field.contents(), val_type, None))
        if field.name == "tokenizer.ggml.tokens":
            n_vocab = len(field.data)
    if n_vocab == 0:
        raise ValueError(f"{path}: no tokenizer.ggml.tokens")
    return keys, n_vocab


def write_model(path: Path, tokenizer: list, n_vocab: int, rng: np.random.Generator, table_mode: str) -> None:
    """table_mode: 'bf16' | 'mxfp8' | 'mislabeled'"""
    w = gguf.GGUFWriter(str(path), ARCH, use_temp_file=False)

    w.add_block_count(N_LAYER)
    w.add_context_length(CTX)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_key_length(N_EMBD_HEAD)
    w.add_value_length(N_EMBD_HEAD)
    w.add_key_length_swa(N_EMBD_HEAD)
    w.add_value_length_swa(N_EMBD_HEAD)
    w.add_sliding_window(N_SWA)
    w.add_sliding_window_pattern([True, False])
    w.add_layer_norm_rms_eps(1e-6)
    w.add_shared_kv_layers(0)
    w.add_embedding_length_per_layer_input(N_PER_LAYER)
    w.add_rope_dimension_count(ROPE_DIM)
    w.add_rope_freq_base(10000.0)
    w.add_vocab_size(n_vocab)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    for key, value, val_type, sub_type in tokenizer:
        w.add_key_value(key, value, val_type, sub_type)

    def rand(*shape: int, scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def mat(ne0: int, ne1: int, scale: float = 0.08) -> np.ndarray:
        # gguf-py writes the numpy shape reversed: an array of shape (ne[1], ne[0]) is a tensor (ne[0], ne[1])
        return rand(ne1, ne0, scale=scale)

    def norm(n: int) -> np.ndarray:
        return (1.0 + rng.standard_normal(n) * 0.02).astype(np.float32)

    w.add_tensor("token_embd.weight", mat(N_EMBD, n_vocab, scale=0.3))
    w.add_tensor("output_norm.weight", norm(N_EMBD))

    values = e4m3_to_fp32(rng.choice(E4M3_CODES, size=(n_vocab, N_PER_LAYER * N_LAYER)))

    w.add_tensor("per_layer_model_proj.weight", mat(N_EMBD, N_PER_LAYER * N_LAYER))
    w.add_tensor("per_layer_proj_norm.weight", norm(N_PER_LAYER))

    for il in range(N_LAYER):
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "attn_q.weight", mat(N_EMBD, N_EMBD_HEAD * N_HEAD))
        w.add_tensor(p + "attn_k.weight", mat(N_EMBD, N_EMBD_HEAD * N_HEAD_KV))
        w.add_tensor(p + "attn_v.weight", mat(N_EMBD, N_EMBD_HEAD * N_HEAD_KV))
        w.add_tensor(p + "attn_output.weight", mat(N_EMBD_HEAD * N_HEAD, N_EMBD))
        w.add_tensor(p + "attn_q_norm.weight", norm(N_EMBD_HEAD))
        w.add_tensor(p + "attn_k_norm.weight", norm(N_EMBD_HEAD))
        w.add_tensor(p + "post_attention_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "ffn_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "ffn_gate.weight", mat(N_EMBD, N_FF))
        w.add_tensor(p + "ffn_up.weight", mat(N_EMBD, N_FF))
        w.add_tensor(p + "ffn_down.weight", mat(N_FF, N_EMBD))
        w.add_tensor(p + "post_ffw_norm.weight", norm(N_EMBD))
        w.add_tensor(p + "inp_gate.weight", mat(N_EMBD, N_PER_LAYER))
        w.add_tensor(p + "proj.weight", mat(N_PER_LAYER, N_EMBD))
        w.add_tensor(p + "post_norm.weight", norm(N_EMBD))

    # full attention layers use proportional rope frequencies; the tensor has no layer prefix
    w.add_tensor("rope_freqs.weight", rand(N_EMBD_HEAD // 2))

    # the table goes last: with 33 bytes per 32 values its data is 3.1 % larger than its declared type,
    # and GGUF only accepts that for the last tensor of a file (as in the single-tensor Unsloth file)
    name = "per_layer_token_embd.weight"
    if table_mode == "bf16":
        w.add_tensor(name, values)  # exact E4M3 values, written as F32: a trivial reference
    elif table_mode == "mxfp8":
        w.add_tensor(name, mxfp8_bytes(values), raw_dtype=gguf.GGMLQuantizationType.MXFP8)
    elif table_mode == "mislabeled":
        w.add_tensor(name, mxfp8_bytes(values), raw_shape=values.shape,
                     raw_dtype=gguf.GGMLQuantizationType.F8_E4M3)
    elif table_mode == "misread":
        # what a build that trusts the F8_E4M3 label reads from the mislabeled file: rows at a 64-byte
        # stride over 66-byte rows, scales dropped. Written as F32 so such a build can run it at all.
        blob = mxfp8_bytes(values).tobytes()
        width = values.shape[1]
        codes = np.frombuffer(blob[:values.shape[0] * width], dtype=np.uint8)
        w.add_tensor(name, e4m3_to_fp32(codes.reshape(values.shape)))
    else:
        raise ValueError(table_mode)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_ple_table(path: Path, rng: np.random.Generator, n_vocab: int) -> None:
    """The mislabeled table alone, as an extra shard for --ple (one tensor, like the Unsloth file).

    The values are the same as the table inside tiny-gemma4-bf16.gguf, so replacing one with the other
    must not change a single logit."""
    w = gguf.GGUFWriter(str(path), ARCH, use_temp_file=False)
    rng.standard_normal((n_vocab, N_EMBD))            # token_embd
    rng.standard_normal(N_EMBD)                       # output_norm
    values = e4m3_to_fp32(rng.choice(E4M3_CODES, size=(n_vocab, N_PER_LAYER * N_LAYER)))
    w.add_tensor("per_layer_token_embd.weight", mxfp8_bytes(values), raw_shape=values.shape,
                 raw_dtype=gguf.GGMLQuantizationType.F8_E4M3)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--vocab", default=str(Path(__file__).resolve().parent.parent / "models/ggml-vocab-llama-spm.gguf"))
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tokenizer, n_vocab = read_tokenizer(Path(args.vocab))

    for mode, name in (("bf16", "tiny-gemma4-bf16.gguf"),
                       ("mxfp8", "tiny-gemma4-mxfp8.gguf"),
                       ("mislabeled", "tiny-gemma4-mislabeled.gguf"),
                       ("misread", "tiny-gemma4-misread-f32.gguf")):
        # the same rng state for every file, so only the table encoding differs
        write_model(out / name, tokenizer, n_vocab, np.random.default_rng(args.seed), mode)
        print(f"wrote {out / name} ({os.path.getsize(out / name)} bytes)")

    write_ple_table(out / "engram-mxfp8-ple.gguf", np.random.default_rng(args.seed), n_vocab)
    print(f"wrote {out / 'engram-mxfp8-ple.gguf'} ({os.path.getsize(out / 'engram-mxfp8-ple.gguf')} bytes)")

    table_rows, table_cols = n_vocab, N_PER_LAYER * N_LAYER
    print(f"vocab {n_vocab}, gemma4, {N_LAYER} layers, table {table_rows} x {table_cols} "
          f"(BF16 {table_rows*table_cols*2} B, MXFP8 {table_rows*table_cols//32*33} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
