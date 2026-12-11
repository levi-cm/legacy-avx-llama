#!/usr/bin/env python3
"""Generate structurally faithful, random-weight tiny GGUFs for the architectures we optimize.

The point is a fast numerics oracle on a dev box (D29): every tensor the runtime *loads* for an
architecture exists with the shape the loader expects, every metadata key the loader requires is
present, and the code paths of the architecture (MLA, MoE router, DSA/CSA indexer, hyper-connections,
Engram/PLE) are actually executed.  Only the dimensions are tiny, so a model is a few MB and a KLD
run takes seconds.

  gen_tiny.py --out DIR [--arch all|llama|qwen3moe|deepseek2|deepseek41|glm-dsa]
              [--seed N] [--n-vocab N] [--gen-only]
              [--quantize-bin DIR] [--quants q8_0,q4_0,iq4_nl,q4_k,mxfp4-moe]
              [--probe-bin DIR]

Written by `scripts/tiny-models/gen_tiny.py`; the GGUF files are *not* in git (they live in the
shared model dir, see docs/tasks/003-tiny-models-kld.md) but MANIFEST.json describes them.

Weight init (documented on purpose, KLD numbers are only meaningful if the logits are peaked):
  * normal matrices: N(0, gain/sqrt(fan_in))            (gain 1.0)
  * output (head):   N(0, head_gain/sqrt(n_embd))       (head_gain 3.0 -> peaked logits)
  * token_embd:      N(0, emb_std)                      (emb_std 0.5)
  * norms:           1 + 0.02*N(0,1)                    (RMSNorm weights around 1)
  * router/gate_inp: N(0, 2/sqrt(n_embd))               (so tokens route to different experts)
  * biases/sinks:    N(0, 0.05), hyper-connection scale: 1 + 0.05*N(0,1)
Every tensor gets its own deterministic stream: SeedSequence([seed, crc32(tensor_name)]), so
regenerating with the same --seed reproduces the file bit for bit (see MANIFEST sha256).

Tokenizer: the first --n-vocab tokens of models/ggml-vocab-llama-bpe.gguf (Llama-3 byte-level BPE,
so the first 256 ids are the byte symbols and *any* text round-trips), with the merges filtered to
those whose two halves and result survive the truncation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf.constants import (  # noqa: E402
    MODEL_ARCH,
    MODEL_TENSOR,
    TENSOR_NAMES,
    ExpertGatingFuncType,
    GGUFValueType,
    TokenType,
)

SOURCE_VOCAB = REPO_ROOT / "models" / "ggml-vocab-llama-bpe.gguf"
DEFAULT_OUT = Path(r"C:\Users\alina\levi-cm-projects\legacy-avx-llama\.dev\models\tiny")

ARCHS = ("llama", "qwen3moe", "deepseek2", "deepseek41", "glm-dsa")

# Engram bucket counts (prime, distinct per head); the real model uses primes near the compressed
# vocabulary size, tiny models just need a few hundred rows per head
_PRIMES = (251, 257, 263, 269, 271, 277, 281, 283)


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------

def log(msg: str) -> None:
    print(msg, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True)
        head = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except Exception:  # pragma: no cover - dev convenience only
        return "unknown"


# --------------------------------------------------------------------------------------------------
# tokenizer: a truncated real byte-level BPE
# --------------------------------------------------------------------------------------------------

class TinyVocab:
    def __init__(self, tokens: list[str], types: list[int], merges: list[str],
                 bos: int, eos: int, pre: str | None, model: str) -> None:
        self.tokens = tokens
        self.types = types
        self.merges = merges
        self.bos = bos
        self.eos = eos
        self.pre = pre
        self.model = model


def load_truncated_vocab(n_vocab: int, src: Path = SOURCE_VOCAB) -> TinyVocab:
    """First n_vocab-2 ids of the Llama-3 BPE vocab plus a BOS/EOS control token."""
    if not src.is_file():
        raise SystemExit(f"vocab source not found: {src}")
    reader = gguf.GGUFReader(str(src))
    f = reader.fields
    all_tokens = f["tokenizer.ggml.tokens"].contents()
    all_types = f["tokenizer.ggml.token_type"].contents() if "tokenizer.ggml.token_type" in f else None
    all_merges = f["tokenizer.ggml.merges"].contents() if "tokenizer.ggml.merges" in f else []
    pre = f["tokenizer.ggml.pre"].contents() if "tokenizer.ggml.pre" in f else None
    model = f["tokenizer.ggml.model"].contents() if "tokenizer.ggml.model" in f else "gpt2"

    n_keep = n_vocab - 2                 # two slots for <|bos|>/<|eos|>
    if n_keep < 256:
        raise SystemExit("--n-vocab must be >= 258 (256 byte symbols + bos/eos)")
    keep_tokens = all_tokens[:n_keep]
    keep_types = (all_types[:n_keep] if all_types is not None
                  else [int(TokenType.NORMAL)] * n_keep)
    keep_set = set(keep_tokens)

    merges = []
    for merge in all_merges:
        parts = merge.split(" ")
        if len(parts) != 2:
            continue
        if parts[0] in keep_set and parts[1] in keep_set and (parts[0] + parts[1]) in keep_set:
            merges.append(merge)

    tokens = list(keep_tokens) + ["<|bos|>", "<|eos|>"]
    types = list(keep_types) + [int(TokenType.CONTROL), int(TokenType.CONTROL)]
    return TinyVocab(tokens, types, merges, bos=n_keep, eos=n_keep + 1, pre=pre, model=model)


# --------------------------------------------------------------------------------------------------
# model builder
# --------------------------------------------------------------------------------------------------

class Builder:
    """Collects metadata keys and tensor descriptions, then writes the GGUF."""

    def __init__(self, arch: str, name: str, seed: int, vocab: TinyVocab, init: dict) -> None:
        self.arch = arch
        self.name = name
        self.seed = seed
        self.vocab = vocab
        self.init = init
        self.kv: list[tuple[str, object]] = []
        self.tensors: list[tuple[str, tuple[int, ...], str]] = []

    # -- metadata ---------------------------------------------------------------------------------
    def key(self, key: str, value: object) -> None:
        self.kv.append((key, value))

    def key_u64_array(self, key: str, values: list[int]) -> None:
        """Multipliers/offsets can exceed INT32; the loader reads them as uint64 arrays."""
        self.kv.append((key, ("u64", values)))

    def key_i32_array(self, key: str, values: list[int]) -> None:
        self.kv.append((key, ("i32", values)))

    # -- tensors ----------------------------------------------------------------------------------
    def t(self, tkey: MODEL_TENSOR, ne: tuple[int, ...], kind: str = "mat", bid: int | None = None,
          suffix: str = ".weight", name: str | None = None) -> None:
        if name is None:
            name = TENSOR_NAMES[tkey].format(bid=bid) + suffix
        self.tensors.append((name, tuple(ne), kind))

    def gen(self, name: str, ne: tuple[int, ...], kind: str) -> np.ndarray:
        # GGUF stores ne[] reversed relative to ggml's ne[0] (innermost) order
        shape = tuple(reversed(ne))
        n = int(np.prod(shape))
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, zlib.crc32(name.encode())]))
        fan_in = max(1, ne[0])
        if kind == "emb":
            a = rng.standard_normal(shape) * self.init["emb_std"]
        elif kind == "head":
            a = rng.standard_normal(shape) * (self.init["head_gain"] / math.sqrt(fan_in))
        elif kind == "mat":
            a = rng.standard_normal(shape) * (self.init["gain"] / math.sqrt(fan_in))
        elif kind == "gate":
            a = rng.standard_normal(shape) * (self.init["gate_gain"] / math.sqrt(fan_in))
        elif kind == "norm":
            a = 1.0 + 0.02 * rng.standard_normal(shape)
        elif kind == "scale":
            a = 1.0 + 0.05 * rng.standard_normal(shape)
        elif kind == "bias":
            a = 0.05 * rng.standard_normal(shape)
        elif kind == "sink":
            a = 0.1 * rng.standard_normal(shape)
        elif kind == "zero":
            a = np.zeros(shape)
        else:
            raise ValueError(f"unknown init kind {kind}")
        return np.ascontiguousarray(a, dtype=np.float32)

    # -- write ------------------------------------------------------------------------------------
    def write(self, path: Path) -> int:
        w = gguf.GGUFWriter(str(path), self.arch)
        w.add_name(self.name)
        w.add_file_type(gguf.LlamaFileType.ALL_F32)
        for key, value in self.kv:
            if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
                kind, seq = value
                vtype = {"u64": GGUFValueType.UINT64, "i32": GGUFValueType.INT32}[kind]
                w.add_key_value(key, [int(v) for v in seq], GGUFValueType.ARRAY, vtype)
            elif isinstance(value, bool):
                w.add_bool(key, value)
            elif isinstance(value, int):
                w.add_uint32(key, value)
            elif isinstance(value, float):
                w.add_float32(key, value)
            elif isinstance(value, str):
                w.add_string(key, value)
            elif isinstance(value, (list, tuple)):
                seq = list(value)
                if seq and all(isinstance(v, str) for v in seq):
                    w.add_array(key, seq)
                elif seq and all(isinstance(v, bool) for v in seq):
                    w.add_array(key, [int(v) for v in seq])
                elif seq and all(isinstance(v, float) for v in seq):
                    w.add_array(key, [float(v) for v in seq])
                else:
                    w.add_array(key, [int(v) for v in seq])
            else:
                raise ValueError(f"cannot write metadata {key}={value!r}")

        # tokenizer
        w.add_tokenizer_model(self.vocab.model)
        if self.vocab.pre:
            w.add_tokenizer_pre(self.vocab.pre)
        w.add_token_list(self.vocab.tokens)
        if self.vocab.merges:
            w.add_token_merges(self.vocab.merges)
        w.add_token_types(self.vocab.types)
        w.add_bos_token_id(self.vocab.bos)
        w.add_eos_token_id(self.vocab.eos)
        w.add_add_bos_token(True)
        w.add_add_eos_token(False)
        if self.arch in ("deepseek2", "deepseek41", "glm-dsa"):
            # these arch loaders read the vocabulary size from the token list / key
            w.add_uint32(f"{self.arch}.vocab_size", len(self.vocab.tokens))

        n_params = 0
        for name, ne, kind in self.tensors:
            arr = self.gen(name, ne, kind)
            w.add_tensor(name, arr)
            n_params += arr.size
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return n_params


# --------------------------------------------------------------------------------------------------
# architecture definitions
# --------------------------------------------------------------------------------------------------

def build_llama(b: Builder, c: dict) -> None:
    arch, V = b.arch, b.vocab
    E, L, H, KV, HD, FF = c["n_embd"], c["n_layer"], c["n_head"], c["n_head_kv"], c["n_head_dim"], c["n_ff"]
    b.key(f"{arch}.block_count", L)
    b.key(f"{arch}.context_length", c["n_ctx"])
    b.key(f"{arch}.embedding_length", E)
    b.key(f"{arch}.feed_forward_length", FF)
    b.key(f"{arch}.attention.head_count", H)
    b.key(f"{arch}.attention.head_count_kv", KV)
    b.key(f"{arch}.attention.key_length", HD)
    b.key(f"{arch}.attention.value_length", HD)
    b.key(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    b.key(f"{arch}.rope.dimension_count", HD)
    b.key(f"{arch}.rope.freq_base", 10000.0)

    b.t(MODEL_TENSOR.TOKEN_EMBD, (E, len(V.tokens)), "emb")
    b.t(MODEL_TENSOR.OUTPUT_NORM, (E,), "norm")
    b.t(MODEL_TENSOR.OUTPUT, (E, len(V.tokens)), "head")
    for i in range(L):
        b.t(MODEL_TENSOR.ATTN_NORM, (E,), "norm", i)
        b.t(MODEL_TENSOR.ATTN_Q, (E, H * HD), "mat", i)
        b.t(MODEL_TENSOR.ATTN_K, (E, KV * HD), "mat", i)
        b.t(MODEL_TENSOR.ATTN_V, (E, KV * HD), "mat", i)
        b.t(MODEL_TENSOR.ATTN_OUT, (H * HD, E), "mat", i)
        b.t(MODEL_TENSOR.FFN_NORM, (E,), "norm", i)
        b.t(MODEL_TENSOR.FFN_GATE, (E, FF), "mat", i)
        b.t(MODEL_TENSOR.FFN_DOWN, (FF, E), "mat", i)
        b.t(MODEL_TENSOR.FFN_UP, (E, FF), "mat", i)


def _moe_keys(b: Builder, c: dict) -> None:
    arch = b.arch
    b.key(f"{arch}.expert_count", c["n_expert"])
    b.key(f"{arch}.expert_used_count", c["n_expert_used"])
    b.key(f"{arch}.expert_feed_forward_length", c["n_ff_exp"])
    b.key(f"{arch}.expert_shared_count", c["n_expert_shared"])


def _moe_tensors(b: Builder, c: dict, i: int) -> None:
    """Routed experts (+ shared expert and the routing bias when the arch has them)."""
    E, EFF, NE, NSH = c["n_embd"], c["n_ff_exp"], c["n_expert"], c["n_expert_shared"]
    b.t(MODEL_TENSOR.FFN_GATE_INP, (E, NE), "gate", i)
    if c.get("expert_bias", True):
        b.t(MODEL_TENSOR.FFN_EXP_PROBS_B, (NE,), "bias", i, suffix=".bias")
    b.t(MODEL_TENSOR.FFN_GATE_EXP, (E, EFF, NE), "mat", i)
    b.t(MODEL_TENSOR.FFN_DOWN_EXP, (EFF, E, NE), "mat", i)
    b.t(MODEL_TENSOR.FFN_UP_EXP, (E, EFF, NE), "mat", i)
    if NSH > 0:
        b.t(MODEL_TENSOR.FFN_GATE_SHEXP, (E, EFF * NSH), "mat", i)
        b.t(MODEL_TENSOR.FFN_DOWN_SHEXP, (EFF * NSH, E), "mat", i)
        b.t(MODEL_TENSOR.FFN_UP_SHEXP, (E, EFF * NSH), "mat", i)


def build_qwen3moe(b: Builder, c: dict) -> None:
    arch, V = b.arch, b.vocab
    E, L, H, KV, HD, FF = c["n_embd"], c["n_layer"], c["n_head"], c["n_head_kv"], c["n_head_dim"], c["n_ff"]
    b.key(f"{arch}.block_count", L)
    b.key(f"{arch}.context_length", c["n_ctx"])
    b.key(f"{arch}.embedding_length", E)
    b.key(f"{arch}.feed_forward_length", FF)
    b.key(f"{arch}.attention.head_count", H)
    b.key(f"{arch}.attention.head_count_kv", KV)
    b.key(f"{arch}.attention.key_length", HD)
    b.key(f"{arch}.attention.value_length", HD)
    b.key(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    b.key(f"{arch}.rope.dimension_count", HD)
    b.key(f"{arch}.rope.freq_base", 1000000.0)
    _moe_keys(b, c)

    b.t(MODEL_TENSOR.TOKEN_EMBD, (E, len(V.tokens)), "emb")
    b.t(MODEL_TENSOR.OUTPUT_NORM, (E,), "norm")
    b.t(MODEL_TENSOR.OUTPUT, (E, len(V.tokens)), "head")
    for i in range(L):
        b.t(MODEL_TENSOR.ATTN_NORM, (E,), "norm", i)
        b.t(MODEL_TENSOR.ATTN_Q, (E, H * HD), "mat", i)
        b.t(MODEL_TENSOR.ATTN_K, (E, KV * HD), "mat", i)
        b.t(MODEL_TENSOR.ATTN_V, (E, KV * HD), "mat", i)
        b.t(MODEL_TENSOR.ATTN_OUT, (H * HD, E), "mat", i)
        b.t(MODEL_TENSOR.ATTN_Q_NORM, (HD,), "norm", i)
        b.t(MODEL_TENSOR.ATTN_K_NORM, (HD,), "norm", i)
        b.t(MODEL_TENSOR.FFN_NORM, (E,), "norm", i)
        _moe_tensors(b, c, i)


def _mla_keys(b: Builder, c: dict) -> None:
    arch = b.arch
    b.key(f"{arch}.attention.q_lora_rank", c["q_lora_rank"])
    b.key(f"{arch}.attention.kv_lora_rank", c["kv_lora_rank"])
    # MLA keeps the compressed latent (+ rope part) in the KV cache: key_length is that row,
    # key_length_mla/value_length_mla are the per-head sizes after wv_b decompression
    b.key(f"{arch}.attention.key_length", c["kv_lora_rank"] + c["n_rot"])
    b.key(f"{arch}.attention.value_length", c["kv_lora_rank"])
    b.key(f"{arch}.attention.key_length_mla", c["n_head_dim_k"])
    b.key(f"{arch}.attention.value_length_mla", c["n_head_dim_v"])
    b.key(f"{arch}.rope.dimension_count", c["n_rot"])
    b.key(f"{arch}.rope.freq_base", 10000.0)


def _mla_tensors(b: Builder, c: dict, i: int) -> None:
    E = c["n_embd"]
    H = c["n_head"]
    HDK, HDV = c["n_head_dim_k"], c["n_head_dim_v"]
    QL, KVL = c["q_lora_rank"], c["kv_lora_rank"]
    NOPE = HDK - c["n_rot"]
    b.t(MODEL_TENSOR.ATTN_Q_A, (E, QL), "mat", i)
    b.t(MODEL_TENSOR.ATTN_Q_A_NORM, (QL,), "norm", i)
    b.t(MODEL_TENSOR.ATTN_Q_B, (QL, H * HDK), "mat", i)
    b.t(MODEL_TENSOR.ATTN_KV_A_MQA, (E, KVL + c["n_rot"]), "mat", i)
    b.t(MODEL_TENSOR.ATTN_KV_A_NORM, (KVL,), "norm", i)
    b.t(MODEL_TENSOR.ATTN_K_B, (NOPE, KVL, H), "mat", i)
    b.t(MODEL_TENSOR.ATTN_V_B, (KVL, HDV, H), "mat", i)
    b.t(MODEL_TENSOR.ATTN_OUT, (H * HDV, E), "mat", i)


def build_deepseek2(b: Builder, c: dict) -> None:
    arch, V = b.arch, b.vocab
    E, L, H, FF = c["n_embd"], c["n_layer"], c["n_head"], c["n_ff"]
    b.key(f"{arch}.block_count", L)
    b.key(f"{arch}.context_length", c["n_ctx"])
    b.key(f"{arch}.embedding_length", E)
    b.key(f"{arch}.feed_forward_length", FF)
    b.key(f"{arch}.attention.head_count", H)
    b.key(f"{arch}.attention.head_count_kv", 1)
    b.key(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    b.key(f"{arch}.leading_dense_block_count", c["n_dense_lead"])
    b.key(f"{arch}.expert_weights_scale", 1.0)
    b.key(f"{arch}.expert_weights_norm", True)
    b.key(f"{arch}.expert_gating_func", int(ExpertGatingFuncType.SOFTMAX))
    _mla_keys(b, c)
    _moe_keys(b, c)

    b.t(MODEL_TENSOR.TOKEN_EMBD, (E, len(V.tokens)), "emb")
    b.t(MODEL_TENSOR.OUTPUT_NORM, (E,), "norm")
    b.t(MODEL_TENSOR.OUTPUT, (E, len(V.tokens)), "head")
    for i in range(L):
        b.t(MODEL_TENSOR.ATTN_NORM, (E,), "norm", i)
        _mla_tensors(b, c, i)
        b.t(MODEL_TENSOR.FFN_NORM, (E,), "norm", i)
        if i < c["n_dense_lead"]:
            b.t(MODEL_TENSOR.FFN_GATE, (E, FF), "mat", i)
            b.t(MODEL_TENSOR.FFN_DOWN, (FF, E), "mat", i)
            b.t(MODEL_TENSOR.FFN_UP, (E, FF), "mat", i)
        else:
            _moe_tensors(b, c, i)


def build_glm_dsa(b: Builder, c: dict) -> None:
    """GLM-5.x: MLA + DSA lightning indexer + MoE with dense lead layers."""
    arch, V = b.arch, b.vocab
    E, L, H, FF = c["n_embd"], c["n_layer"], c["n_head"], c["n_ff"]
    IDXH, IDXD, IDXK = c["idx_head"], c["idx_head_size"], c["idx_top_k"]
    b.key(f"{arch}.block_count", L)
    b.key(f"{arch}.context_length", c["n_ctx"])
    b.key(f"{arch}.embedding_length", E)
    b.key(f"{arch}.feed_forward_length", FF)
    b.key(f"{arch}.attention.head_count", H)
    b.key(f"{arch}.attention.head_count_kv", 1)
    b.key(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    b.key(f"{arch}.leading_dense_block_count", c["n_dense_lead"])
    b.key(f"{arch}.expert_weights_scale", 1.0)
    b.key(f"{arch}.expert_weights_norm", True)
    b.key(f"{arch}.expert_gating_func", int(ExpertGatingFuncType.SIGMOID))
    b.key(f"{arch}.attention.indexer.head_count", IDXH)
    b.key(f"{arch}.attention.indexer.key_length", IDXD)
    b.key(f"{arch}.attention.indexer.top_k", IDXK)
    b.key(f"{arch}.attention.indexer.types", c["idx_types"])
    _mla_keys(b, c)
    _moe_keys(b, c)

    b.t(MODEL_TENSOR.TOKEN_EMBD, (E, len(V.tokens)), "emb")
    b.t(MODEL_TENSOR.OUTPUT_NORM, (E,), "norm")
    b.t(MODEL_TENSOR.OUTPUT, (E, len(V.tokens)), "head")
    for i in range(L):
        b.t(MODEL_TENSOR.ATTN_NORM, (E,), "norm", i)
        _mla_tensors(b, c, i)
        b.t(MODEL_TENSOR.FFN_NORM, (E,), "norm", i)
        if i < c["n_dense_lead"]:
            b.t(MODEL_TENSOR.FFN_GATE, (E, FF), "mat", i)
            b.t(MODEL_TENSOR.FFN_DOWN, (FF, E), "mat", i)
            b.t(MODEL_TENSOR.FFN_UP, (E, FF), "mat", i)
        else:
            _moe_tensors(b, c, i)
        # light DSA indexer; a "shared" layer (type 0) reuses the previous full layer's top-k
        if c["idx_types"][i]:
            b.t(MODEL_TENSOR.INDEXER_ATTN_Q_B, (c["q_lora_rank"], IDXH * IDXD), "mat", i)
            b.t(MODEL_TENSOR.INDEXER_PROJ, (E, IDXH), "mat", i)
            b.t(MODEL_TENSOR.INDEXER_ATTN_K, (E, IDXD), "mat", i)
            b.t(MODEL_TENSOR.INDEXER_K_NORM, (IDXD,), "norm", i)
            b.t(MODEL_TENSOR.INDEXER_K_NORM, (IDXD,), "bias", i, suffix=".bias")


def build_deepseek41(b: Builder, c: dict) -> None:
    """DeepSeek V4.1 Flash: CSA/HCA compressed attention, mHC, sqrtsoftplus MoE with bias,
    Engram/PLE n-gram tables, and the DSA-style indexer on the compressed (CSA) layers."""
    arch, V = b.arch, b.vocab
    E, L, H = c["n_embd"], c["n_layer"], c["n_head"]
    HDK = c["kv_lora_rank"] + c["n_rot"]        # hparams.n_embd_head_k() == key_length for this arch
    QL, KVL = c["q_lora_rank"], c["kv_lora_rank"]
    EFF, NE, NSH = c["n_ff_exp"], c["n_expert"], c["n_expert_shared"]
    HC = c["hc_mult"]
    HCD, HCM = HC * E, (2 + HC) * HC
    OG, OL = c["o_groups"], c["o_lora_rank"]
    IDXH, IDXD, IDXK = c["idx_head"], c["idx_head_size"], c["idx_top_k"]
    ratios = c["compress_ratios"]
    kv_src = c["kv_source_layers"]
    idx_src = c["indexer_source_layers"]
    ple_layers = c["ple_layers"]

    b.key(f"{arch}.block_count", L)
    b.key(f"{arch}.context_length", c["n_ctx"])
    b.key(f"{arch}.embedding_length", E)
    b.key(f"{arch}.embedding_length_out", E)          # V4.1 has no hc_head
    b.key(f"{arch}.feed_forward_length", c["n_ff"])
    b.key(f"{arch}.attention.head_count", H)
    b.key(f"{arch}.attention.head_count_kv", 1)
    b.key(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
    b.key(f"{arch}.attention.sliding_window", c["n_swa"])
    b.key(f"{arch}.attention.q_lora_rank", QL)
    b.key(f"{arch}.attention.kv_lora_rank", KVL)
    b.key(f"{arch}.rope.dimension_count", c["n_rot"])
    b.key(f"{arch}.rope.freq_base", 10000.0)
    b.key(f"{arch}.attention.indexer.head_count", IDXH)
    b.key(f"{arch}.attention.indexer.key_length", IDXD)
    b.key(f"{arch}.attention.indexer.top_k", IDXK)
    b.key(f"{arch}.attention.output_group_count", OG)
    b.key(f"{arch}.attention.output_lora_rank", OL)
    b.key(f"{arch}.attention.compress_ratios", ratios)
    b.key(f"{arch}.attention.compress_rope_freq_base", 10000.0)
    b.key(f"{arch}.hyper_connection.count", HC)
    b.key(f"{arch}.hyper_connection.sinkhorn_iterations", c["hc_sinkhorn_iters"])
    b.key(f"{arch}.hyper_connection.epsilon", c["hc_eps"])
    b.key(f"{arch}.hash_layer_count", 0)
    b.key(f"{arch}.attention.kv_source_layers", kv_src)
    b.key(f"{arch}.attention.indexer.source_layers", idx_src)
    b.key(f"{arch}.expert_weights_scale", 1.0)
    b.key(f"{arch}.expert_weights_norm", True)
    b.key(f"{arch}.expert_gating_func", int(ExpertGatingFuncType.SQRTSOFTPLUS))
    b.key(f"{arch}.swiglu_clamp_exp", [c["swiglu_clamp"]] * L)
    b.key(f"{arch}.swiglu_clamp_shexp", [c["swiglu_clamp"]] * L)
    _moe_keys(b, c)

    # Engram / PLE: one module per listed layer, n_cols = (ngram-1)*heads_per_ngram buckets
    ngram, hpn, phead_dim = c["ple_ngram"], c["ple_heads_per_ngram"], c["ple_head_dim"]
    n_cols = (ngram - 1) * hpn
    if ple_layers:
        primes = [[_PRIMES[(e * n_cols + k) % len(_PRIMES)] for k in range(n_cols)]
                  for e in range(len(ple_layers))]
        sizes = [p for layer in primes for p in layer]
        offsets = [sum(sizes[:k]) for k in range(len(sizes))]
        mults = [[2 * (10007 * li + 1) + 1 for _ in range(ngram)] for li in ple_layers]
        n_rows = max(o + s for o, s in zip(offsets, sizes))
        b.key(f"{arch}.ple.layers", ple_layers)
        b.key(f"{arch}.ple.ngram_size", ngram)
        b.key(f"{arch}.ple.heads_per_ngram", hpn)
        b.key(f"{arch}.embedding_length_per_layer_input", phead_dim)
        b.key_u64_array(f"{arch}.ple.layer_multipliers", [m for row in mults for m in row])
        b.key_u64_array(f"{arch}.ple.head_offsets", offsets)
        b.key_u64_array(f"{arch}.ple.head_vocab_sizes", sizes)
        b.key(f"{arch}.engram.pad_token_id", V.bos)
        # identity token map: the runtime only needs a dense id -> compressed id table
        b.key_i32_array(f"{arch}.engram.token_map", list(range(len(V.tokens))))

    b.t(MODEL_TENSOR.TOKEN_EMBD, (E, len(V.tokens)), "emb")
    b.t(MODEL_TENSOR.OUTPUT_NORM, (E,), "norm")
    b.t(MODEL_TENSOR.OUTPUT, (E, len(V.tokens)), "head")
    if ple_layers:
        b.t(MODEL_TENSOR.PER_LAYER_TOKEN_EMBD, (phead_dim, n_rows), "emb")

    for i in range(L):
        b.t(MODEL_TENSOR.ATTN_NORM, (E,), "norm", i)
        b.t(MODEL_TENSOR.ATTN_SINKS, (H,), "sink", i)
        b.t(MODEL_TENSOR.ATTN_Q_A, (E, QL), "mat", i)
        b.t(MODEL_TENSOR.ATTN_Q_A_NORM, (QL,), "norm", i)
        b.t(MODEL_TENSOR.ATTN_Q_B, (QL, H * HDK), "mat", i)
        b.t(MODEL_TENSOR.ATTN_KV, (E, HDK), "mat", i)
        b.t(MODEL_TENSOR.ATTN_KV_NORM, (HDK,), "norm", i)
        # wo_a is stored as (rows, o_lora_rank*o_groups) and reshaped to 3D by the loader
        b.t(MODEL_TENSOR.ATTN_OUT_A, (H * HDK // OG, OL, OG), "mat", i)
        b.t(MODEL_TENSOR.ATTN_OUT_B, (OG * OL, E), "mat", i)
        b.t(MODEL_TENSOR.HC_ATTN_FN, (HCD, HCM), "mat", i)
        b.t(MODEL_TENSOR.HC_ATTN_BASE, (HCM,), "bias", i)
        b.t(MODEL_TENSOR.HC_ATTN_SCALE, (3,), "scale", i)
        b.t(MODEL_TENSOR.HC_FFN_FN, (HCD, HCM), "mat", i)
        b.t(MODEL_TENSOR.HC_FFN_BASE, (HCM,), "bias", i)
        b.t(MODEL_TENSOR.HC_FFN_SCALE, (3,), "scale", i)
        if i in kv_src:
            b.t(MODEL_TENSOR.ATTN_COMPRESSOR_WKV, (E, HDK), "mat", i)
            b.t(MODEL_TENSOR.ATTN_COMPRESSOR_NORM, (HDK,), "norm", i)
            if ratios[i] > 1:
                b.t(MODEL_TENSOR.ATTN_COMPRESSOR_WGATE, (E, HDK), "mat", i)
            b.t(MODEL_TENSOR.INDEXER_ATTN_K, (HDK, IDXD), "mat", i)
            b.t(MODEL_TENSOR.INDEXER_K_NORM, (IDXD,), "norm", i)
        if i in idx_src:
            b.t(MODEL_TENSOR.INDEXER_ATTN_Q_B, (QL, IDXH * IDXD), "mat", i)
            b.t(MODEL_TENSOR.INDEXER_PROJ, (E, IDXH), "mat", i)
        if ple_layers and i in ple_layers:
            b.t(MODEL_TENSOR.ENGRAM_KV, (hpn * phead_dim, E * (HC + 1)), "mat", i)
            b.t(MODEL_TENSOR.ENGRAM_GATE, (E, HC), "mat", i)
        b.t(MODEL_TENSOR.FFN_NORM, (E,), "norm", i)
        b.t(MODEL_TENSOR.FFN_GATE_INP, (E, NE), "gate", i)
        b.t(MODEL_TENSOR.FFN_EXP_PROBS_B, (NE,), "bias", i, suffix=".bias")
        b.t(MODEL_TENSOR.FFN_GATE_EXP, (E, EFF, NE), "mat", i)
        b.t(MODEL_TENSOR.FFN_DOWN_EXP, (EFF, E, NE), "mat", i)
        b.t(MODEL_TENSOR.FFN_UP_EXP, (E, EFF, NE), "mat", i)
        b.t(MODEL_TENSOR.FFN_GATE_SHEXP, (E, EFF * NSH), "mat", i)
        b.t(MODEL_TENSOR.FFN_DOWN_SHEXP, (EFF * NSH, E), "mat", i)
        b.t(MODEL_TENSOR.FFN_UP_SHEXP, (E, EFF * NSH), "mat", i)


def configs(args: argparse.Namespace) -> dict[str, dict]:
    """Tiny but structurally faithful shapes.  Multiples of 256 where K-quants need it (Q4_K row
    length), head-dim relations as in the real configs (nope = head_dim - rope_dim)."""
    n_embd = 256
    n_head = 4
    hd = 64
    # rope dim of the MLA/kv-latent models: the runtime builds a Hadamard rotation of size
    # max(64, ...) for the lightning indexer, and requires indexer_head_size == key_length, so the
    # MLA key_length (kv_lora_rank + n_rot) is 64 here.
    n_rot = 32
    n_ff = 512
    n_ff_exp = 256
    q_lora = 256
    n_expert = 8
    n_expert_used = 1          # real ratios are 6/384 (DSV4.1) and 8/256 (GLM-5.3) -> top-1 of 8 here
    n_dense_lead = 1
    n_ctx = 512
    idx = dict(idx_head=2, idx_head_size=64, idx_top_k=8)

    out: dict[str, dict] = {}

    out["llama"] = dict(n_embd=n_embd, n_layer=4, n_head=n_head, n_head_kv=2, n_head_dim=hd,
                        n_ff=n_ff, n_ctx=n_ctx)

    out["qwen3moe"] = dict(n_embd=n_embd, n_layer=4, n_head=n_head, n_head_kv=2, n_head_dim=hd,
                           n_ff=n_ff, n_ctx=n_ctx, n_ff_exp=n_ff_exp, n_expert=n_expert,
                           n_expert_used=n_expert_used, n_expert_shared=0, expert_bias=False)

    # MLA: per-head key size after decompression = nope(64) + rope(16); the cache row is
    # kv_lora_rank(32) + rope(16); values decompress to 64 per head
    n_lora_kv, nope, v_mla = 32, 64, 64
    mla = dict(n_embd=n_embd, n_layer=4, n_head=n_head, n_head_dim_k=nope + n_rot, n_head_dim_v=v_mla,
               n_rot=n_rot, q_lora_rank=q_lora, kv_lora_rank=n_lora_kv, n_ff=n_ff, n_ctx=n_ctx)
    out["deepseek2"] = dict(mla, n_dense_lead=n_dense_lead, n_ff_exp=n_ff_exp, n_expert=n_expert,
                            n_expert_used=n_expert_used, n_expert_shared=1)

    out["glm-dsa"] = dict(mla, n_dense_lead=n_dense_lead, n_ff_exp=n_ff_exp, n_expert=n_expert,
                          n_expert_used=n_expert_used, n_expert_shared=1, **idx,
                          idx_types=[1, 0, 1, 0])

    out["deepseek41"] = dict(
        n_embd=n_embd, n_layer=4, n_head=n_head, n_head_dim_k=nope + n_rot, n_head_dim_v=v_mla, n_rot=n_rot,
        q_lora_rank=q_lora, kv_lora_rank=n_lora_kv, n_ff=n_ff, n_ctx=n_ctx,
        n_ff_exp=n_ff_exp, n_expert=n_expert, n_expert_used=n_expert_used, n_expert_shared=1,
        n_swa=2048, o_groups=2, o_lora_rank=32, hc_mult=4, hc_sinkhorn_iters=2, hc_eps=1e-6,
        swiglu_clamp=10.0, compress_ratios=[0, 1, 0, 2], kv_source_layers=[1, 3],
        indexer_source_layers=[1, 3], ple_layers=[2], ple_ngram=2, ple_heads_per_ngram=2,
        ple_head_dim=32, **idx)

    # note: at least one compressed layer is mandatory - GGUF cannot hold the empty
    # kv_source_layers/indexer.source_layers arrays the deepseek41 loader requires
    if not args.dsv41_engram:
        out["deepseek41"]["ple_layers"] = []
    return out


# --------------------------------------------------------------------------------------------------
# quantization
# --------------------------------------------------------------------------------------------------

# llama-quantize takes its options before the three positionals (<in> <out> <type>)
QUANT_ARGS: dict[str, list[str]] = {
    "q8_0": [],
    "q4_0": [],
    "iq4_nl": [],
    "q4_k": [],
    # D26 shape: MXFP4 routed experts, Q8_0 everywhere else
    "mxfp4-moe": ["--token-embedding-type", "q8_0",
                  "--tensor-type", r"\.ffn_(gate|down|up)_exps\.weight=mxfp4"],
}
QUANT_TYPE = {"q8_0": "q8_0", "q4_0": "q4_0", "iq4_nl": "iq4_nl", "q4_k": "q4_k",
              "mxfp4-moe": "q8_0"}


def run_quantize(bin_dir: Path, base: Path, out: Path, quants: list[str]) -> list[Path]:
    exe = bin_dir / "llama-quantize.exe"
    if not exe.is_file():
        exe = bin_dir / "llama-quantize"
    if not exe.is_file():
        raise SystemExit(f"llama-quantize not found in {bin_dir}")
    made = []
    for q in quants:
        if q not in QUANT_ARGS:
            raise SystemExit(f"unknown quant {q!r} (known: {', '.join(QUANT_ARGS)})")
        dst = out.with_name(out.stem + f"-{q}.gguf")
        cmd = [str(exe)] + QUANT_ARGS[q] + [str(base), str(dst), QUANT_TYPE[q]]
        log(f"  quantize -> {dst.name}: {' '.join(cmd[1:])}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"  !! llama-quantize failed (rc={r.returncode}) for {q}")
            log("\n".join((r.stdout + r.stderr).strip().splitlines()[-12:]))
            continue
        warn = [ln for ln in (r.stdout + r.stderr).splitlines() if "falling back" in ln or "unsupported" in ln]
        for ln in warn[:8]:
            log(f"     {ln.strip()}")
        made.append(dst)
    return made


# --------------------------------------------------------------------------------------------------
# peakedness probe: decode the uint16 log-prob rows of a --save-all-logits file
# --------------------------------------------------------------------------------------------------

def probe_max_prob(bin_dir: Path, model: Path, text: Path, ctx: int, chunks: int, threads: int) -> dict:
    exe = bin_dir / "llama-perplexity.exe"
    if not exe.is_file():
        exe = bin_dir / "llama-perplexity"
    if not exe.is_file():
        return {"error": f"llama-perplexity not found in {bin_dir}"}
    tmp = model.with_suffix(".probe.bin")
    cmd = [str(exe), "-m", str(model), "-f", str(text), "-c", str(ctx), "--chunks", str(chunks),
           "-t", str(threads), "--threads-batch", str(min(2, threads)),
           "--save-all-logits", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not tmp.is_file():
        return {"error": f"probe run failed rc={r.returncode}"}
    try:
        with open(tmp, "rb") as f:
            assert f.read(8) == b"_logits_"
            n_ctx = int(np.fromfile(f, dtype=np.int32, count=1)[0])
            n_vocab = int(np.fromfile(f, dtype=np.int32, count=1)[0])
            n_chunk = int(np.fromfile(f, dtype=np.int32, count=1)[0])
            f.seek(n_chunk * n_ctx * 4, 1)
            nv = 2 * ((n_vocab + 1) // 2) + 4
            nrows = n_ctx - 1 - n_ctx // 2
            probs = []
            for _ in range(n_chunk):
                buf = np.fromfile(f, dtype=np.uint16, count=nrows * nv)
                if buf.size != nrows * nv:
                    break
                rows = buf.reshape(nrows, nv)
                head = rows[:, :4].copy().view(np.float32)
                scale, minlp = head[:, 0], head[:, 1]
                maxu = rows[:, 4:4 + n_vocab].max(axis=1).astype(np.float64)
                logp = minlp + scale * maxu
                probs.append(np.exp(logp))
            allp = np.concatenate(probs) if probs else np.array([0.0])
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "mean_max_prob": float(allp.mean()),
        "p10_max_prob": float(np.percentile(allp, 10)),
        "min_max_prob": float(allp.min()),
        "rows": int(allp.size),
        "ctx": int(n_ctx),
        "chunks": int(n_chunk),
    }


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arch", default="all", help=f"all|{('|'.join(ARCHS))}")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-vocab", type=int, default=4096)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--head-gain", type=float, default=4.0)
    ap.add_argument("--emb-std", type=float, default=0.5)
    ap.add_argument("--gate-gain", type=float, default=2.0)
    ap.add_argument("--quantize-bin", type=Path, default=None, help="DIR with llama-quantize")
    ap.add_argument("--quants", default="q8_0,q4_0,iq4_nl,q4_k,mxfp4-moe")
    ap.add_argument("--probe-bin", type=Path, default=None, help="DIR with llama-perplexity (peakedness probe)")
    ap.add_argument("--probe-text", type=Path, default=Path(__file__).with_name("kld-text.txt"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--dsv41-engram", dest="dsv41_engram", action="store_true", default=True,
                    help="give the tiny deepseek41 model an Engram/PLE layer (layer 2)")
    ap.add_argument("--no-dsv41-engram", dest="dsv41_engram", action="store_false")
    args = ap.parse_args()

    archs = list(ARCHS) if args.arch == "all" else [args.arch]
    for a in archs:
        if a not in ARCHS:
            raise SystemExit(f"unknown arch {a!r}")

    args.out.mkdir(parents=True, exist_ok=True)
    vocab = load_truncated_vocab(args.n_vocab)
    log(f"vocab: {len(vocab.tokens)} tokens, {len(vocab.merges)} merges, model={vocab.model}, pre={vocab.pre}")

    init = dict(gain=args.gain, head_gain=args.head_gain, emb_std=args.emb_std,
                gate_gain=args.gate_gain)
    cfgs = configs(args)
    commit = git_commit()
    quants = [q.strip() for q in args.quants.split(",") if q.strip()]

    manifest: dict = {
        "manifest_version": 1,
        "generator": "scripts/tiny-models/gen_tiny.py",
        "generator_commit": commit,
        "seed": args.seed,
        "vocab_size": len(vocab.tokens),
        "vocab_source": str(SOURCE_VOCAB.relative_to(REPO_ROOT)).replace("\\", "/"),
        "init": init,
        "models": [],
    }
    manifest_path = args.out / "MANIFEST.json"
    if manifest_path.is_file():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if old.get("manifest_version") == 1:
                manifest["models"] = [m for m in old.get("models", [])
                                      if m.get("arch") not in archs]
        except Exception:
            pass

    rc = 0
    for arch in archs:
        cfg = cfgs[arch]
        log(f"\n=== {arch} ===")
        b = Builder(arch, f"tiny-{arch}-{args.seed}", args.seed, vocab, init)
        BUILDER = {
            "llama": build_llama,
            "qwen3moe": build_qwen3moe,
            "deepseek2": build_deepseek2,
            "glm-dsa": build_glm_dsa,
            "deepseek41": build_deepseek41,
        }[arch]
        BUILDER(b, cfg)
        out = args.out / f"tiny-{arch}-f32.gguf"
        t0 = time.time()
        n_params = b.write(out)
        log(f"  wrote {out.name}: {n_params/1e6:.2f}M params, {out.stat().st_size/1e6:.1f} MB, "
            f"{time.time()-t0:.1f}s")

        entry = {
            "arch": arch,
            "file": out.name,
            "sha256": sha256_file(out),
            "params": n_params,
            "size_bytes": out.stat().st_size,
            "seed": args.seed,
            "quant": "f32",
            "generator_commit": commit,
            "config": {k: v for k, v in cfg.items()},
        }
        if args.probe_bin is not None and args.probe_text.is_file():
            p = probe_max_prob(args.probe_bin, out, args.probe_text, 128, 2, args.threads)
            entry["peakedness"] = p
            if "mean_max_prob" in p:
                log(f"  mean max prob: {p['mean_max_prob']:.3f} over {p['rows']} rows")
            else:
                log(f"  probe: {p}")
        manifest["models"].append(entry)

        if args.quantize_bin is not None:
            for qpath in run_quantize(args.quantize_bin, out, out, quants):
                q = qpath.stem[len(out.stem):].lstrip("-")
                manifest["models"].append({
                    "arch": arch, "file": qpath.name, "sha256": sha256_file(qpath),
                    "params": n_params, "size_bytes": qpath.stat().st_size,
                    "seed": args.seed, "quant": q, "generator_commit": commit,
                })
                log(f"  {qpath.name}: {qpath.stat().st_size/1e6:.1f} MB")

    manifest["models"].sort(key=lambda m: (m["arch"], m["quant"]))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"\nmanifest -> {manifest_path} ({len(manifest['models'])} files)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
