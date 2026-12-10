#!/usr/bin/env python3
"""costmodel.py - bytes/FLOPs-per-token and roofline model for the target box.

This is the project's only source of *target* speed numbers (D30): it takes shapes from a
model config / GGUF header, applies a quant profile, and divides by the target machine's
roofline constants (`tools/costmodel/target.json`, from `docs/research/target-hardware.md`).
Nothing here is measured on dev hardware.

Usage
-----
    python tools/costmodel.py --model dsv41 --profile native --ctx 131072
    python tools/costmodel.py --model glm53 --profile q4k --ctx 8192 --json
    python tools/costmodel.py --model dsv41 --types attn=q8_0,experts=mxfp4
    python tools/costmodel.py --gguf tmp/some-model.gguf --ctx 32768
    python tools/costmodel.py --selftest            # assert against docs/research/models.md

Conventions
-----------
* M = 10^6, B = 10^9, GB = 10^9 bytes (decimal, like docs/research/models.md).
* "params/token" = logical weight parameters that a decode step must read (1 MAC each).
  For packed 4-bit weights this is the *logical* count (2 weights per stored byte).
* "bytes/token" = bytes actually read from DRAM per generated token, including the
  quantisation scales of the chosen ggml type (bits/weight comes from
  `gguf-py/gguf/constants.py::GGML_QUANT_SIZES`, parsed with `ast` - never hardcoded).
* FLOPs = 2 x MACs.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CM_DIR = Path(__file__).resolve().parent / "costmodel"
TARGET_JSON = CM_DIR / "target.json"
CONFIG_DIR = CM_DIR / "configs"
QUANT_CONSTANTS = REPO_ROOT / "gguf-py" / "gguf" / "constants.py"

MB = 1e6
GB = 1e9


# --------------------------------------------------------------------------------------
# ggml type table (bits per weight) - parsed from gguf-py, never hardcoded
# --------------------------------------------------------------------------------------

_QUANT_SIZES: dict[str, tuple[int, int]] | None = None

# Synthetic entries that are not ggml types but appear in shipped checkpoints:
#   fp8_blk32  : FP8 E4M3 weights + one FP8-E8M0 scale per 32x32 block (DSV4.1 attention/shared)
#   fp8_blk128 : FP8 E4M3 weights + one FP32 scale per 128x128 block     (GLM-5.3)
#   fp8        : plain FP8 E4M3, no scales
#   mxfp8      : FP8 E4M3 + one E8M0 scale per 32 values                  (DSV4.1 Engram table)
#   fp4_blk16  : FP4 E2M1 + one E4M3 scale per 16 values                  (DSV4.1 KV cache)
# (bits, comment)
SYNTHETIC_TYPES: dict[str, tuple[float, str]] = {
    "fp8_blk32":  (8.0 + 8 / 1024, "FP8 E4M3 + E8M0 scale per 32x32 block (8.0078 bpw)"),
    "fp8_blk128": (8.0 + 32 / 16384, "FP8 E4M3 + F32 scale per 128x128 block (8.0020 bpw)"),
    "fp8":        (8.0, "FP8 E4M3, unscaled"),
    "mxfp8":      (8.0 + 8 * 8 / 256, "FP8 E4M3 + E8M0 scale per 32 values (8.25 bpw)"),
    "fp4_blk16":  (4.0 + 8 / 16, "FP4 E2M1 + E4M3 scale per 16 values (4.5 bpw)"),
    "bpw2_5":     (2.5, "nominal 2.5 bpw (no such ggml type; for comparing to the 2.5 bpw column "
                        "of docs/research/models.md; nearest real types IQ2_XS 2.3125 / IQ2_S 2.5625)"),
}


def quant_sizes() -> dict[str, tuple[int, int]]:
    """{type name: (block_size, bytes_per_block)} from gguf-py/gguf/constants.py."""
    global _QUANT_SIZES
    if _QUANT_SIZES is not None:
        return _QUANT_SIZES
    tree = ast.parse(QUANT_CONSTANTS.read_text(encoding="utf-8"))
    module_ints: dict[str, int] = {}
    for node in tree.body:
        target = value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        if target and value is not None:
            v = _eval_int(value, module_ints)
            if v is not None:
                module_ints[target] = v
    table: dict[str, tuple[int, int]] | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id == "GGML_QUANT_SIZES" and isinstance(node.value, ast.Dict):
            table = {}
            for k, v in zip(node.value.keys, node.value.values):
                name = _enum_member_name(k)
                sizes = _eval_tuple(v, module_ints)
                if name and sizes:
                    table[name] = sizes
    if not table:
        sys.exit(f"could not parse GGML_QUANT_SIZES from {QUANT_CONSTANTS}")
    _QUANT_SIZES = table
    return table


def _eval_int(node: ast.expr, ints: dict[str, int]) -> int | None:
    """Tiny integer-expression evaluator (constants, names, // and + - *)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return ints.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_int(node.operand, ints)
        return None if v is None else -v
    if isinstance(node, ast.BinOp):
        a, b = _eval_int(node.left, ints), _eval_int(node.right, ints)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.FloorDiv) and b:
            return a // b
    return None


def _enum_member_name(node: ast.expr) -> str | None:
    # GGMLQuantizationType.Q4_K
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == "GGMLQuantizationType":
            return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _eval_tuple(node: ast.expr, ints: dict[str, int]) -> tuple[int, int] | None:
    if not isinstance(node, ast.Tuple) or len(node.elts) != 2:
        return None
    a = _eval_int(node.elts[0], ints)
    b = _eval_int(node.elts[1], ints)
    if a is None or b is None:
        return None
    return (a, b)


def type_bits(name: str) -> float:
    """bits per weight (including scales) for a ggml type name or a synthetic type."""
    n = name.lower()
    if n in SYNTHETIC_TYPES:
        return SYNTHETIC_TYPES[n][0]
    table = quant_sizes()
    for k, (block, size) in table.items():
        if k.lower() == n:
            return 8.0 * size / block
    raise SystemExit(f"unknown quant type {name!r}; known: "
                     + ", ".join(sorted([k.lower() for k in table] + list(SYNTHETIC_TYPES))))


def type_label(name: str) -> str:
    n = name.lower()
    if n in SYNTHETIC_TYPES:
        return f"{n} ({SYNTHETIC_TYPES[n][0]:.4f} bpw)"
    return f"{n} ({type_bits(n):.4f} bpw)"


# --------------------------------------------------------------------------------------
# model description
# --------------------------------------------------------------------------------------

@dataclass
class Comp:
    """One cost component, aggregated over the whole model for one generated token."""
    key: str
    label: str
    cls: str                # quant class -> type name from the profile
    params: float           # logical weights read per token (1 MAC each)
    extra_macs: float = 0.0  # MACs not covered by `params` (attention core, indexer scan)
    store_params: float | None = None   # weights that must exist in RAM (default: params)
    random_bytes: float = 0.0           # uncached random reads per token (Engram rows)
    note: str = ""

    def store(self) -> float:
        return self.params if self.store_params is None else self.store_params


class KvSpec:
    """KV-cache / positional-read model. One method per quantity, all in elements."""

    kind = "dense"

    def __init__(self, n_layers: int, latent_dim: int, kv_store_elems_per_token: float,
                 index_store_elems_per_token: float = 0.0):
        self.n_layers = n_layers
        self.latent_dim = latent_dim
        self.kv_store_elems = kv_store_elems_per_token
        self.index_store_elems = index_store_elems_per_token

    # positions read by *each* layer (dense fallback / sparse path)
    def positions_dense(self, ctx: int) -> float:
        return float(ctx)

    def positions_sparse(self, ctx: int) -> float:
        return float(ctx)

    def kv_read_elems(self, ctx: int, path: str) -> float:
        pos = self.positions_dense(ctx) if path == "dense" else self.positions_sparse(ctx)
        return self.n_layers * pos * self.latent_dim

    def index_read_elems(self, ctx: int) -> float:
        return 0.0

    def index_scan_macs(self, ctx: int) -> float:
        return 0.0

    def attn_macs(self, ctx: int, path: str, macs_per_position: float) -> float:
        pos = self.positions_dense(ctx) if path == "dense" else self.positions_sparse(ctx)
        return self.n_layers * pos * macs_per_position

    def swa_fixed_elems(self) -> float:
        return 0.0

    def describe(self) -> list[str]:
        return []


class DsV41Kv(KvSpec):
    """DSV4.1 'CSA2': one 512-d latent KV head, SWA window 128, compressed global latents
    (2.5 per token: 3 ratio-2 sources at 0.5 + 1 ratio-1 source), only 4 layers store KV."""

    kind = "csa2"

    def __init__(self, n_layers: int, latent_dim: int, latents_per_token: float, swa_window: int,
                 index_topk: int, index_head_dim: int, index_sources: list[tuple[float, int | None]],
                 index_elems_per_token: float):
        super().__init__(n_layers, latent_dim, latents_per_token * latent_dim,
                         index_elems_per_token)
        self.latents_per_token = latents_per_token
        self.swa_window = swa_window
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_sources = index_sources      # (compress_ratio, candidate_pool_cap)

    def global_latents(self, ctx: int) -> float:
        return self.latents_per_token * ctx

    def positions_dense(self, ctx: int) -> float:
        return self.swa_window + self.global_latents(ctx)

    def positions_sparse(self, ctx: int) -> float:
        return self.swa_window + min(self.index_topk, self.global_latents(ctx))

    def index_read_elems(self, ctx: int) -> float:
        tot = 0.0
        for ratio, cap in self.index_sources:
            pool = ctx / ratio
            if cap is not None:
                pool = min(pool, cap)
            tot += pool * self.index_head_dim
        return tot

    def index_scan_macs(self, ctx: int) -> float:
        # 32 heads x 128 dims scoring pass over the same pools (DS-cfg index_n_heads/head_dim)
        return self.index_read_elems(ctx)

    def swa_fixed_elems(self) -> float:
        return self.n_layers * self.swa_window * self.latent_dim

    def describe(self) -> list[str]:
        return [
            f"KV shared by all {self.n_layers} layers: 4 source layers store "
            f"{self.latents_per_token:g} latent(s) of {self.latent_dim} dims per token",
            f"SWA window {self.swa_window} per layer, read by every layer "
            f"({self.swa_fixed_elems() / 1e6:.2f}M elements constant per sequence)",
            f"sparse path = SWA {self.swa_window} + top-{self.index_topk} global latents",
        ]


class Glm53Kv(KvSpec):
    """GLM-5.3 MLA: per-layer latent (512 kv_lora + 64 rope), DSA top-k indexer."""

    kind = "mla_dsa"

    def __init__(self, n_layers: int, latent_dim: int, index_layers: int, index_topk: int,
                 index_head_dim: int):
        super().__init__(n_layers, latent_dim, n_layers * latent_dim,
                         index_layers * index_head_dim)
        self.index_layers = index_layers
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim

    def positions_sparse(self, ctx: int) -> float:
        return float(min(self.index_topk, ctx))

    def index_read_elems(self, ctx: int) -> float:
        return self.index_layers * ctx * self.index_head_dim

    def index_scan_macs(self, ctx: int) -> float:
        return self.index_read_elems(ctx)

    def describe(self) -> list[str]:
        return [
            f"MLA latent {self.latent_dim} dims ({self.latent_dim - 64} kv_lora + 64 rope) "
            f"x {self.n_layers} layers per token",
            f"sparse path = DSA top-{self.index_topk}; {self.index_layers} indexer layers scan "
            f"the whole prefix",
        ]


@dataclass
class Model:
    key: str
    name: str
    arch: str
    source: str
    n_layers: int
    n_moe_layers: int
    n_dense_layers: int
    hidden: int
    vocab: int
    comps: list[Comp]
    kv: KvSpec
    native_types: dict[str, str]
    engram_table_rows: float = 0.0
    engram_table_row_elems: float = 0.0
    notes: list[str] = field(default_factory=list)
    topk: int = 0                 # routed experts used per token
    n_experts: int = 0            # routed experts in the model
    attn_macs_per_position: float = 0.0   # QK + PV MACs per attended position, per layer
    extra: dict = field(default_factory=dict)

    # ---- helpers -------------------------------------------------------------
    def comp(self, key: str) -> Comp | None:
        for c in self.comps:
            if c.key == key:
                return c
        return None

    def total_store_params(self) -> float:
        return sum(c.store() for c in self.comps)

    def headroom(self) -> list[str]:
        return self.notes


# --------------------------------------------------------------------------------------
# HF config -> Model
# --------------------------------------------------------------------------------------

def ds_v41_from_config(cfg: dict, source: str, key: str = "dsv41") -> Model:
    tc = cfg.get("text_config", cfg)
    h = int(tc["hidden_size"])
    nl = int(tc["num_hidden_layers"])
    vocab = int(tc["vocab_size"])
    heads = int(tc["num_attention_heads"])
    head_dim = int(tc["head_dim"])
    q_lora = int(tc["q_lora_rank"])
    o_lora = int(tc["o_lora_rank"])
    o_groups = int(tc["o_groups"])
    kv_lat = int(tc["num_key_value_heads"]) * head_dim
    moe_i = int(tc["moe_intermediate_size"])
    n_routed = int(tc["n_routed_experts"])
    n_shared = int(tc["n_shared_experts"])
    topk = int(tc["num_experts_per_tok"])
    hc_mult = int(tc.get("hc_mult", 4))
    swa = int(tc.get("sliding_window", 0) or 0)
    index_topk = int(tc.get("index_topk", 0) or 0)
    index_heads = int(tc.get("index_n_heads", 32))
    index_hd = int(tc.get("index_head_dim", 128))
    kv_sources = list(tc.get("kv_source_layer_ids", []))
    idx_sources = list(tc.get("index_source_layer_ids", []))
    ratios = list(tc.get("compress_ratios", []))[:nl]
    cand_src = tc.get("candidate_source_layer_id")
    cand_pool = None
    if cand_src is not None:
        cand_pool = int(tc.get("candidate_topk_blocks", 0)) * int(tc.get("candidate_block_size", 0))
    engram_layers = list(tc.get("engram_layer_ids", []))
    engram_rows = list(tc.get("engram_num_embeddings", []))
    engram_nheads = int(tc.get("engram_n_heads", 8))
    engram_hd = int(tc.get("engram_head_dim", 256))
    tie = bool(tc.get("tie_word_embeddings", False))

    # attention (all per layer); wo_a is 8 block-diagonal groups: (o_groups*o_lora) x (o_groups*head_dim)
    attn = (h * q_lora                                  # wq_a [1280,5120]
            + q_lora * heads * head_dim                 # wq_b [32768,1280]
            + h * kv_lat                                # wkv  [512,5120]
            + (o_groups * head_dim) * (o_groups * o_lora)   # wo_a [8192,4096]
            + (o_groups * o_lora) * h)                  # wo_b [5120,8192]
    shared = n_shared * 3 * moe_i * h
    expert = 3 * moe_i * h                              # logical params (2 weights/byte packed)
    gate = n_routed * h                                 # BF16 router matrix
    mhc = 2 * 24 * hc_mult * h                          # hc_attn_fn + hc_ffn_fn [24, hc_mult*h]
    misc = 2 * h + q_lora + kv_lat + heads              # norms + attn_sink (BF16, 2 per layer)

    # compressor (only kv-source layers) and indexer (only index-source layers), from DS-hdr
    n_compress = len(kv_sources)
    compressor = n_compress * 2 * h * kv_lat            # wkv + wgate, BF16
    n_index = len(idx_sources)
    indexer = n_index * (q_lora * index_heads * index_hd        # wq_b [4096,1280] (FP8)
                         + kv_lat * index_hd                     # wk   [128,512]  (BF16)
                         + h * index_heads)                      # weights_proj [32,5120] (BF16)
    # engram: wkv [25600,6144] per engram layer (FP8, 32x32 blocks) + 48 random rows/token
    engram_wkv = sum(25600 * 6144 for _ in engram_layers)
    engram_rows_per_token = 48           # DS-rep: 8 heads x 6 n-gram rows (docs/research/models.md 1.4)
    engram_row_bytes = engram_nheads * engram_hd        # 256 B payload per row (256 values)

    comps = [
        Comp("attn", "attention (q_a/q_b/wkv/wo_a/wo_b)", "attn", attn * nl,
             note="low-rank Q (1280) and grouped low-rank O (1024 x 8 groups)"),
        Comp("compressor", "KV compressor (wkv+wgate, 4 source layers)", "attn", compressor,
             note="BF16 in the checkpoint; only layers 2/8/14/20"),
        Comp("indexer_w", "indexer weights (8 source layers)", "indexer", indexer,
             note="wq_b FP8 + wk/weights_proj BF16"),
        Comp("indexer_scan", "indexer scan (score pass)", "indexer", 0.0,
             note="MACs/bytes depend on ctx"),
        Comp("shared", "shared expert", "shared", shared * nl),
        Comp("experts", "routed experts (top-k)", "experts", topk * expert * nl,
             store_params=n_routed * expert * nl,
             note=f"{topk} of {n_routed} per layer"),
        Comp("gate", "router / gate (BF16)", "gate", gate * nl),
        Comp("mhc", "mHC hyper-connections (F32)", "mhc", mhc * nl,
             note="hc_attn_fn + hc_ffn_fn [24,20480] F32 each, 3.93 MB/layer"),
        Comp("misc", "norms, attn_sink", "misc", misc * nl),
        Comp("engram_wkv", "Engram wkv (2 layers)", "engram", engram_wkv),
        Comp("engram_rows", "Engram table rows (random)", "engram_table", 0.0,
             random_bytes=engram_rows_per_token * engram_row_bytes,
             note=f"{engram_rows_per_token} rows x {engram_row_bytes} B per token, random access"),
        Comp("head", "lm_head / output", "head", vocab * h,
             store_params=0 if tie else vocab * h),
        Comp("embed", "token embedding (lookup)", "embed", 0.0, store_params=vocab * h),
    ]

    # compress ratio per *layer* decides the indexer candidate pool
    idx_spec: list[tuple[float, int | None]] = []
    for layer in idx_sources:
        r = ratios[layer] if layer < len(ratios) else 1
        ratio = 1.0 if r in (0, 1) else float(r)
        cap = cand_pool if (cand_src is not None and layer >= int(cand_src)) else None
        idx_spec.append((ratio, cap))
    latents_per_token = sum(1.0 / (1.0 if ratios[i] in (0, 1) else ratios[i]) for i in kv_sources)
    kv = DsV41Kv(nl, kv_lat, latents_per_token, swa, index_topk, index_hd, idx_spec,
                 latents_per_token * index_hd)

    native = {
        "attn": "fp8_blk32", "shared": "fp8_blk32", "experts": "mxfp4", "dense_ffn": "fp8_blk32",
        "indexer": "fp8_blk32", "engram": "fp8_blk32", "engram_table": "mxfp8",
        "gate": "bf16", "mhc": "f32", "misc": "bf16", "head": "bf16", "embed": "bf16",
        "kv": "fp4_blk16", "kv_index": "mxfp4", "kv_swa": "fp8",
    }
    notes = [
        "DSV4.1 attention sets compress_ratio 0/2/1 per layer; layer 0-1 have no compressed KV",
        "engram row count per token (48) is from docs/research/models.md 1.4 (DS-rep)",
        "compressor + indexer are per-source-layer, not per-layer",
        "Engram wkv shape [25600, 6144] is taken from the safetensors header (models.md 1.3)",
    ]
    return Model(key, "DeepSeek-V4.1-Flash-1017", tc.get("model_type", "deepseek_v41"), source,
                 nl, nl, 0, h, vocab, comps, kv, native,
                 engram_table_rows=float(sum(engram_rows)),
                 engram_table_row_elems=float(engram_hd), notes=notes,
                 topk=topk, n_experts=n_routed,
                 attn_macs_per_position=float(heads * (kv_lat + kv_lat)))


def glm53_from_config(cfg: dict, source: str, key: str = "glm53") -> Model:
    h = int(cfg["hidden_size"])
    nl = int(cfg["num_hidden_layers"])
    vocab = int(cfg["vocab_size"])
    heads = int(cfg["num_attention_heads"])
    q_lora = int(cfg["q_lora_rank"])
    kv_lora = int(cfg["kv_lora_rank"])
    rope = int(cfg["qk_rope_head_dim"])
    nope = int(cfg["qk_nope_head_dim"])
    v_head = int(cfg["v_head_dim"])
    moe_i = int(cfg["moe_intermediate_size"])
    dense_i = int(cfg["intermediate_size"])
    n_routed = int(cfg["n_routed_experts"])
    n_shared = int(cfg["n_shared_experts"])
    topk = int(cfg["num_experts_per_tok"])
    index_topk = int(cfg["index_topk"])
    index_heads = int(cfg["index_n_heads"])
    index_hd = int(cfg["index_head_dim"])
    tie = bool(cfg.get("tie_word_embeddings", False))
    mlp_types = list(cfg.get("mlp_layer_types", []))[:nl]
    idx_types = list(cfg.get("indexer_types", []))[:nl]
    dense_layers = sum(1 for t in mlp_types if t == "dense") if mlp_types else int(cfg.get("first_k_dense_replace", 0))
    index_layers = sum(1 for t in idx_types if t == "full") if idx_types else 0
    if index_layers == 0:
        index_layers = nl  # assume every layer runs its own indexer if the config does not say
    moe_layers = nl - dense_layers

    attn = (h * q_lora                            # q_a  [2048,6144]
            + q_lora * heads * (nope + rope)      # q_b  [16384,2048]
            + h * (kv_lora + rope)                # kv_a [576,6144]
            + kv_lora * heads * (nope + v_head)   # kv_b [28672,512]
            + heads * v_head * h)                 # o    [6144,16384]
    dense_ffn = 3 * dense_i * h
    shared = n_shared * 3 * moe_i * h
    expert = 3 * moe_i * h
    gate = n_routed * h
    misc = 2 * h + q_lora + kv_lora + 2 * index_hd       # norms (BF16)
    indexer = index_layers * (q_lora * index_heads * index_hd   # wq_b [4096,2048]
                              + h * index_hd                    # wk   [128,6144]
                              + h * index_heads)                # weights_proj [32,6144]

    comps = [
        Comp("attn", "attention (MLA q_a/q_b/kv_a/kv_b/o)", "attn", attn * nl,
             note="MLA 64 heads, qk 192 nope + 64 rope, v 256"),
        Comp("dense_ffn", f"dense FFN ({dense_layers} layers)", "dense_ffn", dense_ffn * dense_layers),
        Comp("shared", f"shared expert ({moe_layers} MoE layers)", "shared", shared * moe_layers),
        Comp("experts", "routed experts (top-k)", "experts", topk * expert * moe_layers,
             store_params=n_routed * expert * moe_layers, note=f"{topk} of {n_routed} per layer"),
        Comp("gate", "router / gate (BF16)", "gate", gate * moe_layers),
        Comp("indexer_w", "indexer weights", "indexer", indexer),
        Comp("indexer_scan", "indexer scan (score pass)", "indexer", 0.0,
             note="MACs/bytes depend on ctx"),
        Comp("misc", "norms", "misc", misc * nl),
        Comp("head", "lm_head / output", "head", vocab * h, store_params=0 if tie else vocab * h),
        Comp("embed", "token embedding (lookup)", "embed", 0.0, store_params=vocab * h),
    ]
    kv = Glm53Kv(nl, kv_lora + rope, index_layers, index_topk, index_hd)
    native = {
        "attn": "fp8_blk128", "shared": "fp8_blk128", "experts": "fp8_blk128",
        "dense_ffn": "fp8_blk128", "indexer": "fp8_blk128", "gate": "bf16", "mhc": "f32",
        "misc": "bf16", "head": "bf16", "embed": "bf16", "engram_table": "mxfp8",
        "kv": "fp8", "kv_index": "fp8", "kv_swa": "fp8",
    }
    notes = [
        "GLM-5.3 MLA: attention reads the 576-d latent per selected position (absorbed-MLA form)",
        "3 dense layers (0-2) carry a 12288-wide FFN, the other 75 are MoE",
        f"{index_layers} layers run the DSA indexer (IndexShare x4); the rest reuse its top-k",
    ]
    return Model(key, "GLM-5.3", cfg.get("model_type", "glm_moe_dsa"), source, nl,
                 moe_layers, dense_layers, h, vocab, comps, kv, native, notes=notes,
                 topk=topk, n_experts=n_routed,
                 attn_macs_per_position=float(heads * (kv_lora + rope + kv_lora)))


def generic_hf_from_config(cfg: dict, source: str, key: str = "generic") -> Model:
    """llama/qwen/mistral-style dense or MoE HF config (GQA attention, no sparse index)."""
    h = int(cfg["hidden_size"])
    nl = int(cfg["num_hidden_layers"])
    vocab = int(cfg["vocab_size"])
    heads = int(cfg["num_attention_heads"])
    kv_heads = int(cfg.get("num_key_value_heads", heads))
    head_dim = int(cfg.get("head_dim") or (h // heads))
    inter = int(cfg.get("intermediate_size", 4 * h))
    tie = bool(cfg.get("tie_word_embeddings", False))
    n_routed = int(cfg.get("n_routed_experts") or cfg.get("num_experts") or 0)
    topk = int(cfg.get("num_experts_per_tok") or cfg.get("num_experts_per_ckpt") or 0)
    moe_i = int(cfg.get("moe_intermediate_size") or inter)
    first_dense = int(cfg.get("first_k_dense_replace", 0)) if n_routed else nl
    dense_layers = min(first_dense, nl) if n_routed else nl
    moe_layers = nl - dense_layers
    n_shared = int(cfg.get("n_shared_experts") or 0)

    attn = (h * heads * head_dim + 2 * h * kv_heads * head_dim + heads * head_dim * h)
    dense_ffn = 3 * inter * h
    shared = n_shared * 3 * moe_i * h
    expert = 3 * moe_i * h
    gate = n_routed * h
    misc = 2 * h
    comps = [
        Comp("attn", "attention", "attn", attn * nl),
        Comp("dense_ffn", "dense FFN", "dense_ffn", dense_ffn * dense_layers),
        Comp("shared", "shared expert", "shared", shared * moe_layers),
        Comp("experts", "routed experts (top-k)", "experts", topk * expert * moe_layers,
             store_params=n_routed * expert * moe_layers),
        Comp("gate", "router / gate", "gate", gate * moe_layers),
        Comp("misc", "norms", "misc", misc * nl),
        Comp("head", "lm_head / output", "head", vocab * h, store_params=0 if tie else vocab * h),
        Comp("embed", "token embedding (lookup)", "embed", 0.0, store_params=vocab * h),
    ]
    kv = KvSpec(nl, kv_heads * head_dim * 2, nl * kv_heads * head_dim * 2)
    native = {k: "bf16" for k in ("attn", "shared", "experts", "dense_ffn", "indexer", "gate",
                                 "mhc", "misc", "head", "embed", "engram_table")}
    native["kv"] = "f16"
    native["kv_index"] = "f16"
    native["kv_swa"] = "f16"
    notes = [f"generic HF arch {cfg.get('model_type')!r}: GQA attention, dense KV, no sparse index"]
    return Model(key, cfg.get("model_type", "generic"), cfg.get("model_type", "generic"), source,
                 nl, moe_layers, dense_layers, h, vocab, comps, kv, native, notes=notes,
                 topk=topk, n_experts=n_routed,
                 attn_macs_per_position=float(heads * (head_dim + head_dim)))


# --------------------------------------------------------------------------------------
# GGUF -> Model  (metadata + tensor infos only)
# --------------------------------------------------------------------------------------

GGUF_CLASS_PATTERNS: list[tuple[str, str]] = [
    # (regex, class)  - checked in order, first match wins; names are ggml/GGUF canonical
    (r"\.attn_q_a(_norm)?\.", "attn"), (r"\.attn_q_b\.", "attn"),
    (r"\.attn_kv_a_mqa\.", "attn"), (r"\.attn_kv_a_norm\.", "attn"),
    (r"\.attn_k_b\.", "attn"), (r"\.attn_v_b\.", "attn"),
    (r"\.attn_[qkv]_norm\.", "misc"), (r"\.attn_q\.", "attn"), (r"\.attn_k\.", "attn"),
    (r"\.attn_v\.", "attn"), (r"\.attn_output\.", "attn"), (r"\.attn_", "attn"),
    (r"\.attn_norm\.", "misc"), (r"\.attn_post_norm\.", "misc"),
    (r"\.ffn_gate_inp\.", "gate"), (r"\.ffn_gate_tid\.", "gate"),
    (r"\.ffn_.*_exps\.", "experts"), (r"\.ffn_.*_shexp\.", "shared"),
    (r"\.ffn_(gate|up|down)\.", "dense_ffn"), (r"\.ffn_norm\.", "misc"),
    (r"\.hc_", "mhc"), (r"\.engram_", "engram"), (r"\.indexer_", "indexer"),
    (r"norm", "misc"),          # catch-all: any remaining *norm* tensor
    (r"^token_embd\.", "embed"), (r"^output\.", "head"), (r"^output_norm\.", "misc"),
]

MLA_MARKERS = (".attn_kv_a_mqa.", ".attn_k_b.", ".attn_v_b.", ".attn_q_a.")


def _classify_gguf(name: str) -> str:
    import re
    for pat, cls in GGUF_CLASS_PATTERNS:
        if re.search(pat, name):
            return cls
    return "other"


def gguf_from_header(path: Path, key: str = "gguf") -> Model:
    import re
    try:
        sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
        import gguf  # noqa: F401  (needs numpy + pyyaml)
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "reading a GGUF needs gguf-py plus numpy and pyyaml:\n"
            f"  {exc}\n"
            "  e.g.  python -m venv tmp/venv && tmp/venv/Scripts/pip install numpy pyyaml\n"
            "        tmp/venv/Scripts/python tools/costmodel.py --gguf <file> ...")

    reader, padded = _open_gguf(gguf, path)
    fields = reader.fields
    arch_f = fields.get("general.architecture")
    arch = arch_f.contents() if arch_f is not None else "unknown"

    def meta(name: str, default=None):
        f = fields.get(f"{arch}.{name}")
        if f is None:
            return default
        v = f.contents()
        return v

    if any(any(m in t.name for m in MLA_MARKERS) for t in reader.tensors):
        raise SystemExit(
            "this GGUF uses MLA/CSA tensors (DeepSeek/GLM style). The GGUF path only models "
            "dense GQA archs; use the committed config.json path (--model dsv41 / glm53) for "
            "those models.")

    n_layers = int(meta("block_count", 0))
    h = int(meta("embedding_length", 0))
    n_heads = int(meta("attention.head_count", 0))
    n_kv_heads = int(meta("attention.head_count_kv", n_heads) or n_heads)
    n_expert = int(meta("expert_count", 0) or 0)
    n_used = int(meta("expert_used_count", 0) or 0)
    n_shared = int(meta("expert_shared_count", 0) or 0)
    k_len = int(meta("attention.key_length", 0) or 0)
    v_len = int(meta("attention.value_length", 0) or 0)
    head_dim = k_len or (h // n_heads if n_heads else 0)
    k_dim = k_len or head_dim
    v_dim = v_len or head_dim

    # tensor -> (class, layer, params, type)
    per_layer: dict[str, dict[str, float]] = {}
    types_per_class: dict[str, dict[str, float]] = {}   # class -> {type: numel}
    vocab = 0
    heads_p: float | None = None
    embed_p = 0.0
    other = []
    for t in reader.tensors:
        numel = 1
        for d in t.shape:
            numel *= int(d)
        cls = _classify_gguf(t.name)
        m = re.match(r"blk\.(\d+)\.", t.name)
        layer = int(m.group(1)) if m else -1
        if cls == "experts" and n_expert == 0:
            # stacked expert tensor: last dim is the expert count
            n_expert = int(t.shape[-1]) if t.shape else 1
        if cls == "other":
            other.append(f"{t.name} {list(t.shape)} {t.tensor_type.name}")
            continue
        by_type = types_per_class.setdefault(cls, {})
        by_type[t.tensor_type.name.lower()] = by_type.get(t.tensor_type.name.lower(), 0.0) + numel
        if cls == "embed" and layer < 0:
            embed_p = numel
            vocab = int(max(int(x) for x in t.shape))
        if cls == "head" and layer < 0:
            heads_p = numel
        per_layer.setdefault(str(layer), {})
        per_layer[str(layer)][cls] = per_layer[str(layer)].get(cls, 0.0) + numel

    # fold per-layer totals (expert tensors cover all experts of a layer)
    agg: dict[str, float] = {}
    dense_layers = moe_layers = 0
    for layer_s, d in per_layer.items():
        if layer_s == "-1":
            for cls, v in d.items():
                agg[cls] = agg.get(cls, 0.0) + v
            continue
        n_exp_layer = d.get("experts", 0.0)
        if n_exp_layer and n_expert:
            per_expert = n_exp_layer / n_expert
            used = n_used or n_expert
            agg["experts"] = agg.get("experts", 0.0) + per_expert * used
            agg.setdefault("_experts_store", 0.0)
            agg["_experts_store"] += n_exp_layer
            moe_layers += 1
        else:
            dense_layers += 1
        for cls, v in d.items():
            if cls == "experts":
                continue
            agg[cls] = agg.get(cls, 0.0) + v

    comps: list[Comp] = []
    labels = {
        "attn": "attention", "dense_ffn": "dense FFN", "shared": "shared expert",
        "experts": "routed experts (top-k)", "gate": "router / gate", "mhc": "mHC",
        "engram": "Engram", "indexer": "indexer(s)", "misc": "norms", "embed": "embedding",
        "head": "lm_head / output",
    }
    for cls in ("attn", "dense_ffn", "shared", "experts", "gate", "mhc", "engram", "indexer", "misc"):
        params = agg.get(cls, 0.0)
        if params <= 0:
            continue
        c = Comp(cls, labels.get(cls, cls), cls, params)
        if cls == "experts":
            c.store_params = agg.get("_experts_store", params)
        comps.append(c)
    # head: traffic = output.weight, or the embedding matrix again when tied
    comps.append(Comp("head", labels["head"], "head", heads_p if heads_p is not None else embed_p,
                      store_params=heads_p or 0.0))
    comps.append(Comp("embed", labels["embed"], "embed", 0.0, store_params=embed_p))

    kv = KvSpec(n_layers, n_kv_heads * (k_dim + v_dim), n_layers * n_kv_heads * (k_dim + v_dim))
    native: dict[str, str] = {}
    for cls, by_type in types_per_class.items():
        # the type carrying the most elements wins (mixed classes exist in K-quant files)
        native[cls] = max(by_type.items(), key=lambda kv: kv[1])[0]
    native.setdefault("kv", "f16")
    native.setdefault("kv_index", "f16")
    native.setdefault("kv_swa", "f16")
    native["head"] = native.get("head", native.get("embed", "f16"))
    if heads_p is None:
        native["head"] = native.get("embed", "f16")

    notes = [f"GGUF header: {len(reader.tensors)} tensors, arch {arch!r}"]
    if n_expert:
        notes.append(f"MoE: {n_used} of {n_expert} experts per token"
                     + (f", {n_shared} shared" if n_shared else ""))
    if other:
        notes.append(f"{len(other)} unclassified tensor(s) ignored, e.g. {other[:3]}")
    if padded:
        notes.append(f"header-only stub padded to {_gguf_required_size(path):,} B for gguf-py "
                     f"(no tensor data was read)")
    tie = heads_p is None
    if tie:
        notes.append("no output.weight: embeddings are tied, head re-reads the embedding matrix")

    m = Model(key, arch, arch, f"gguf:{path.name}", n_layers, moe_layers, dense_layers, h,
              vocab, comps, kv, native, notes=notes, topk=n_used, n_experts=n_expert,
              attn_macs_per_position=float(n_heads * (k_dim + v_dim)))
    m.extra = {"n_expert": n_expert, "n_used": n_used, "n_heads": n_heads,
               "n_kv_heads": n_kv_heads, "head_dim": k_dim, "tensors": len(reader.tensors)}
    return m


GGUF_MAGIC = 0x46554747
GGUF_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class _Truncated(Exception):
    """Raised when the fetched GGUF chunk ends inside the header."""


def _gguf_layout(buf: bytes) -> tuple[int, int, list[tuple[int, int]]]:
    """Minimal GGUF header walk -> (tensor_info_end, data_offset, [(offset, n_bytes)]).

    Only used to (a) size the padding of a header-only stub, (b) find where the header ends when
    range-fetching one. All shapes come from gguf-py, never from here.
    """
    import struct

    off = 0

    def u(fmt: str):
        nonlocal off
        n = struct.calcsize(fmt)
        if off + n > len(buf):
            raise _Truncated
        v = struct.unpack_from(fmt, buf, off)[0]
        off += n
        return v

    def skip_string():
        nonlocal off
        n = u("<Q")
        off += n

    def skip_value(t: int):
        nonlocal off
        if t in GGUF_SCALAR_SIZE:
            off += GGUF_SCALAR_SIZE[t]
        elif t == 8:
            skip_string()
        elif t == 9:
            et = u("<I")
            n = u("<Q")
            if et in GGUF_SCALAR_SIZE:
                off += GGUF_SCALAR_SIZE[et] * n
            else:
                for _ in range(n):
                    skip_value(et)
        else:
            raise ValueError(f"bad GGUF value type {t}")
        if off > len(buf):
            raise _Truncated

    if u("<I") != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version = u("<I")
    if version < 2:
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors = u("<Q")
    n_kv = u("<Q")
    alignment = 32
    for _ in range(n_kv):
        klen = u("<Q")
        if off + klen > len(buf):
            raise _Truncated
        key = buf[off:off + klen].decode("utf-8", "replace")
        off += klen
        t = u("<I")
        if key == "general.alignment" and t in GGUF_SCALAR_SIZE:
            if off + 4 > len(buf):
                raise _Truncated
            alignment = struct.unpack_from("<I", buf, off)[0]
        skip_value(t)
    infos_raw = []
    for _ in range(n_tensors):
        klen = u("<Q")
        if off + klen > len(buf):
            raise _Truncated
        off += klen
        n_dims = u("<I")
        numel = 1
        for _ in range(n_dims):
            numel *= u("<Q")
        ggml_type = u("<I")
        rel_off = u("<Q")
        infos_raw.append((numel, ggml_type, rel_off))
    info_end = off
    pad = off % alignment
    if pad:
        off += alignment - pad
    data_offset = off
    sizes = quant_sizes()
    by_id = _type_by_id()
    infos = []
    for numel, ggml_type, rel_off in infos_raw:
        name = by_id.get(ggml_type)
        if name is None or name not in sizes:
            raise ValueError(f"unknown ggml type id {ggml_type}")
        block, size = sizes[name]
        infos.append((data_offset + rel_off, numel * size // block))
    return info_end, data_offset, infos


def _gguf_required_size(path: Path) -> int:
    _, data_offset, infos = _gguf_layout(path.read_bytes())
    return max((o + n for o, n in infos), default=data_offset)


def fetch_gguf_header(repo_file: str, out: Path, max_mb: int = 64) -> int:
    """Range-fetch just the GGUF header of a public repo file and write it to `out`.

    Grows the range until the tensor-info table parses, never past `max_mb` (D30), and stops as
    soon as the table is done - no tensor data is kept.
    """
    import urllib.request
    parts = repo_file.split("/", 2)
    if len(parts) < 3 or not parts[2]:
        raise SystemExit("expected <user>/<repo>/<path/to/file.gguf>")
    url = f"https://huggingface.co/{parts[0]}/{parts[1]}/resolve/main/{parts[2]}"
    mb = 1
    while True:
        req = urllib.request.Request(
            url, headers={"Range": f"bytes=0-{mb * 1024 * 1024 - 1}",
                          "User-Agent": "legacy-avx-llama-costmodel/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                buf = r.read()
        except Exception as exc:
            raise SystemExit(f"fetch failed: {exc}")
        try:
            info_end, _, infos = _gguf_layout(buf)
            break
        except _Truncated:
            if mb >= max_mb:
                raise SystemExit(f"GGUF header not parsed within {max_mb} MB")
            mb = min(mb * 2, max_mb)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf[:info_end])
    print(f"fetched {len(buf):,} B, header ends at {info_end:,} B "
          f"({len(infos)} tensors) -> {out} ({out.stat().st_size:,} B)", file=sys.stderr)
    return 0


def _open_gguf(gguf_mod, path: Path):
    """Open a GGUF; if it is a header-only stub, pad a temporary copy so gguf-py accepts it."""
    try:
        return gguf_mod.GGUFReader(str(path)), False
    except ValueError as exc:
        if "exceeds file size" not in str(exc):
            raise
    needed = _gguf_required_size(path)
    cap = 8 * GB
    if needed > cap:
        raise SystemExit(
            f"{path} is a header-only stub that would need {needed / GB:.1f} GB of padding; "
            "too big for the stub path (cap 8 GB). Use the real file or the config path.")
    tmpdir = REPO_ROOT / "tmp"
    tmpdir.mkdir(exist_ok=True)
    pad = tmpdir / (path.stem + ".padded.gguf")
    with open(pad, "wb") as f:
        f.write(path.read_bytes())
        f.truncate(needed)
    return gguf_mod.GGUFReader(str(pad)), True


def _type_by_id() -> dict[int, str]:
    """{ggml type id: name} from the explicit values in GGMLQuantizationType."""
    tree = ast.parse(QUANT_CONSTANTS.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "GGMLQuantizationType":
            out: dict[int, str] = {}
            for stmt in node.body:
                if not isinstance(stmt, ast.Assign) or not isinstance(stmt.targets[0], ast.Name):
                    continue
                v = stmt.value
                if isinstance(v, ast.Constant) and isinstance(v.value, int):
                    out[v.value] = stmt.targets[0].id
            if out:
                return out
    raise ValueError("GGMLQuantizationType not found")


# --------------------------------------------------------------------------------------
# quant profiles
# --------------------------------------------------------------------------------------

PRESETS = ("native", "d26", "q8", "q4k", "iq2", "actual", "bf16")

Q8 = {"attn": "q8_0", "shared": "q8_0", "experts": "q8_0", "dense_ffn": "q8_0",
      "indexer": "q8_0", "engram": "q8_0", "head": "q8_0", "misc": "bf16",
      "engram_table": "mxfp8"}
Q4K = {"attn": "q4_k", "shared": "q4_k", "experts": "q4_k", "dense_ffn": "q4_k",
       "indexer": "q4_k", "engram": "q4_k", "head": "q6_k", "misc": "bf16",
       "engram_table": "mxfp8"}
IQ2 = {"attn": "iq2_s", "shared": "iq2_s", "experts": "iq2_s", "dense_ffn": "iq2_s",
       "indexer": "iq2_s", "engram": "iq2_s", "head": "q4_k", "misc": "bf16",
       "engram_table": "iq4_nl"}
D26 = {"attn": "q8_0", "shared": "q8_0", "experts": "mxfp4", "dense_ffn": "q8_0",
       "indexer": "q8_0", "engram": "q8_0", "head": "q8_0", "misc": "bf16",
       "engram_table": "mxfp8"}


def build_profile(model: Model, preset: str, overrides: dict[str, str], kv: str | None,
                  engram_table: str | None) -> dict[str, str]:
    if preset == "native":
        p = dict(model.native_types)
    elif preset == "d26":
        p = dict(model.native_types)
        p.update({k: v for k, v in D26.items() if k in p or k in
                  ("attn", "shared", "experts", "dense_ffn", "indexer", "engram", "head", "misc")})
        # gate/mHC stay at the checkpoint dtype (they are 0.3 GB at most and lossy to quantise)
        for keep in ("gate", "mhc"):
            if keep in model.native_types:
                p[keep] = model.native_types[keep]
    elif preset == "q8":
        p = dict(model.native_types)
        p.update({k: v for k, v in Q8.items() if k in model.native_types})
    elif preset == "q4k":
        p = dict(model.native_types)
        p.update({k: v for k, v in Q4K.items() if k in model.native_types})
    elif preset == "iq2":
        p = dict(model.native_types)
        p.update({k: v for k, v in IQ2.items() if k in model.native_types})
    elif preset == "bf16":
        p = {k: "bf16" for k in model.native_types}
        p["mhc"] = "f32"
        p["kv"] = "f16"
        p["kv_index"] = "f16"
        p["kv_swa"] = "f16"
        p["engram_table"] = "mxfp8"
    elif preset == "actual":
        p = dict(model.native_types)
    else:
        raise SystemExit(f"unknown profile {preset!r}")
    p.update({k.strip(): v.strip() for k, v in overrides.items()})
    if kv:
        p["kv"] = kv
        p["kv_index"] = kv
        p["kv_swa"] = kv
    if engram_table:
        p["engram_table"] = engram_table
    for k, v in p.items():
        type_bits(v)  # validate early with a good message
    return p


# --------------------------------------------------------------------------------------
# cost computation
# --------------------------------------------------------------------------------------

@dataclass
class Cost:
    model: Model
    profile: dict[str, str]
    ctx: int
    path: str
    profile_name: str = ""
    rows: list[dict] = field(default_factory=list)
    totals: dict = field(default_factory=dict)
    kv: dict = field(default_factory=dict)
    ram: dict = field(default_factory=dict)

    def bits(self, cls: str) -> float:
        return type_bits(self.profile.get(cls, "bf16"))


def compute_cost(model: Model, profile: dict[str, str], ctx: int, path: str,
                 batch: int = 512) -> Cost:
    c = Cost(model, profile, ctx, path)
    # --- per-component ---------------------------------------------------------
    kv_spec = model.kv
    pos = kv_spec.positions_dense(ctx) if path == "dense" else kv_spec.positions_sparse(ctx)
    kv_elems = kv_spec.kv_read_elems(ctx, path)
    idx_elems = kv_spec.index_read_elems(ctx)
    kv_bits = c.bits("kv")
    idx_bits = c.bits("kv_index")

    # attention-core / indexer MACs are assigned to their components
    attn_core_macs = kv_spec.n_layers * pos * model.attn_macs_per_position
    idx_scan_macs = kv_spec.index_scan_macs(ctx)

    for comp in model.comps:
        b = comp.params * c.bits(comp.cls) / 8
        macs = comp.params
        extra = comp.extra_macs
        if comp.key == "indexer_scan":
            b = idx_elems * idx_bits / 8
            extra = idx_scan_macs
            cls = "kv_index"
        else:
            cls = comp.cls
        row = {
            "key": comp.key, "label": comp.label, "cls": cls,
            "params": comp.params, "macs": macs + extra, "bytes": b,
            "bits": c.bits(cls), "note": comp.note,
        }
        c.rows.append(row)
    # attention core: bytes (KV) + macs, stored as its own row
    c.rows.append({
        "key": "attn_core", "label": f"attention core ({path} path)", "cls": "kv",
        "params": 0.0, "macs": attn_core_macs,
        "bytes": kv_elems * kv_bits / 8,
        "bits": kv_bits, "note": f"{pos:,.0f} positions/layer at ctx={ctx}"})
    # engram rows are random access: no matmul, counted as bytes only (Comp.random_bytes)
    random_bytes = sum(comp.random_bytes for comp in model.comps)

    weight_bytes = sum(r["bytes"] for r in c.rows
                       if r["key"] not in ("attn_core", "indexer_scan"))
    kv_bytes = kv_elems * kv_bits / 8 + idx_elems * idx_bits / 8
    total_macs = sum(r["macs"] for r in c.rows)
    total_bytes = weight_bytes + kv_bytes + random_bytes

    active_params = sum(r["params"] for r in c.rows)
    expert_bytes = next((r["bytes"] for r in c.rows if r["key"] == "experts"), 0.0)

    c.totals = {
        "active_params": active_params,
        "flops": 2 * total_macs,
        "macs": total_macs,
        "weight_bytes": weight_bytes,
        "kv_bytes": kv_bytes,
        "random_bytes": random_bytes,
        "weights_plus_kv": weight_bytes + kv_bytes,
        "bytes_per_token": total_bytes,
        "expert_bytes": expert_bytes,
        "dense_weight_bytes": weight_bytes - expert_bytes,
        "attn_core_macs": attn_core_macs,
        "index_scan_macs": idx_scan_macs,
        "positions_per_layer": pos,
    }

    # --- KV cache -------------------------------------------------------------
    kv_store_bytes_per_token = (kv_spec.kv_store_elems * kv_bits
                                + kv_spec.index_store_elems * idx_bits) / 8
    swa_bytes = kv_spec.swa_fixed_elems() * c.bits("kv_swa") / 8
    cache_bytes = ctx * kv_store_bytes_per_token + swa_bytes
    dense_pos = kv_spec.positions_dense(ctx)
    sparse_pos = kv_spec.positions_sparse(ctx)
    c.kv = {
        "ctx": ctx,
        "store_bytes_per_token": kv_store_bytes_per_token,
        "mla_store_bytes_per_token": kv_spec.kv_store_elems * kv_bits / 8,
        "index_store_bytes_per_token": kv_spec.index_store_elems * idx_bits / 8,
        "swa_bytes_fixed": swa_bytes,
        "swa_bits": c.bits("kv_swa"),
        "cache_bytes_at_ctx": cache_bytes,
        "positions_dense_per_layer": dense_pos,
        "positions_sparse_per_layer": sparse_pos,
        "read_bytes_dense_kv": kv_spec.kv_read_elems(ctx, "dense") * kv_bits / 8,
        "read_bytes_sparse_kv": kv_spec.kv_read_elems(ctx, "sparse") * kv_bits / 8,
        "read_bytes_dense": kv_spec.kv_read_elems(ctx, "dense") * kv_bits / 8
                            + idx_elems * idx_bits / 8,
        "read_bytes_sparse": kv_spec.kv_read_elems(ctx, "sparse") * kv_bits / 8
                             + idx_elems * idx_bits / 8,
        "index_read_bytes": idx_elems * idx_bits / 8,
        "index_read_elems": idx_elems,
        "kv_bits": kv_bits,
        "index_bits": idx_bits,
        "notes": kv_spec.describe(),
    }

    # --- RAM footprint --------------------------------------------------------
    store_by_class: dict[str, float] = {}
    for comp in model.comps:
        store_by_class[comp.cls] = store_by_class.get(comp.cls, 0.0) + comp.store()
    table_elems = model.engram_table_rows * model.engram_table_row_elems
    table_bytes = table_elems * c.bits("engram_table") / 8
    weight_store = sum(v * c.bits(k) / 8 for k, v in store_by_class.items())
    c.ram = {
        "store_params_by_class": store_by_class,
        "total_params": model.total_store_params() + table_elems,
        "weight_bytes": weight_store,
        "engram_table_bytes": table_bytes,
        "model_bytes": weight_store + table_bytes,
        "kv_bytes_at_ctx": cache_bytes,
        "total_bytes_at_ctx": weight_store + table_bytes + cache_bytes,
    }
    return c


def expected_max_experts(k: int, nodes: int) -> float:
    """E[max #experts on one node] when k experts are drawn uniformly into `nodes` nodes."""
    if k <= 0 or nodes <= 1:
        return float(k)
    p = 1.0 / nodes
    # P(a given node gets <= j)
    def cdf(j: int) -> float:
        return sum(math.comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(j + 1))
    e = 0.0
    for j in range(k):
        e += 1.0 - cdf(j) ** nodes
    return e


def tg_placements(cost: Cost, target: dict, placements: list[str]) -> list[dict]:
    nodes = int(target["machine"]["nodes"])
    bw_node = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9
    bw_tot = float(target["memory"]["bw_total_gbps"]) * 1e9
    barrier_us = float(target["sync"]["barrier_us"])
    qpi_bw = float(target["remote"]["bw_8thread_one_hop_gbps"]) * 1e9
    src_bw = float(target["remote"]["bw_all_cores_serving_one_node_gbps"]) * 1e9
    hidden = cost.model.hidden
    L = cost.model.n_layers
    B = cost.totals["weight_bytes"] + cost.totals["random_bytes"]
    K = cost.totals["kv_bytes"]
    E = cost.totals["expert_bytes"]
    D = B - E
    tot = B + K
    int8 = float(target["compute"]["int8_gmacs_total_realistic"]) * 1e9
    macs = cost.totals["macs"]
    compute_tps = int8 / macs if macs else float("inf")

    out = []
    for pl in placements:
        syncs_per_layer = {"ideal": 0, "replicate": 2, "shard": 3, "naive": 2}[pl]
        barrier = syncs_per_layer * L * barrier_us * 1e-6      # seconds
        qpi_bytes = 0.0
        if pl == "ideal":
            per_node = tot / nodes
            t_mem = tot / bw_tot
            detail = "all reads local, perfect split, no sync"
        elif pl == "replicate":
            # full copy on every node: everything row-split evenly -> no expert imbalance
            per_node = tot / nodes
            # activation broadcast + partial reduce: hidden fp32 per op, both directions
            qpi_bytes = syncs_per_layer * L * 2 * hidden * 4
            t_mem = per_node / bw_node
            detail = f"full copy per node ({nodes}x RAM), row-split, all reads local"
        elif pl == "shard":
            topk = cost.model.topk or 1
            e_max = expected_max_experts(topk, nodes)
            per_expert = E / topk
            per_node = (D + K) / nodes + e_max * per_expert
            # MoE all-reduce + attention/ffn partial reduce
            qpi_bytes = (2 * L * 2 * hidden * 4) + L * nodes * hidden * 4
            t_mem = per_node / bw_node
            detail = (f"experts partitioned by id ({nodes} owners), dense replicated + row-split; "
                      f"expected worst node holds {e_max:.2f} of {topk} active experts")
        elif pl == "naive":
            # pages interleaved over all nodes: 1/nodes local, rest remote
            remote_total = tot * (nodes - 1) / nodes
            per_source = remote_total / nodes
            t_local = (tot / nodes) / bw_tot
            t_remote = per_source / src_bw
            t_mem = max(t_local, t_remote)
            qpi_bytes = remote_total
            per_node = tot / nodes
            detail = (f"interleaved pages: 1/{nodes} local @{bw_tot / 1e9:.0f} GB/s, "
                      f"{nodes - 1}/{nodes} remote @{src_bw / 1e9:.1f} GB/s per source node")
        else:
            raise SystemExit(f"unknown placement {pl!r}")
        t_qpi = qpi_bytes / qpi_bw if qpi_bytes else 0.0
        t_total = t_mem + barrier + (t_qpi if pl in ("replicate", "shard") else 0.0)
        tps = 1.0 / t_total if t_total else float("inf")
        out.append({
            "placement": pl,
            "bytes_per_node": per_node,
            "bytes_per_token": tot,
            "qpi_bytes_per_token": qpi_bytes,
            "barrier_us_per_token": barrier * 1e6,
            "memory_time_s": t_mem,
            "memory_tps": 1.0 / t_mem if t_mem else None,
            "compute_tps": compute_tps,
            "tps": min(tps, compute_tps),
            "bound": "memory" if tps <= compute_tps else "compute",
            "detail": detail,
        })
    return out


def pp_estimate(cost: Cost, target: dict, batch: int) -> dict:
    kv_spec = cost.model.kv
    ctx = cost.ctx
    # appending `batch` tokens to a context of `ctx`: causal mask -> average position
    base_pos = (kv_spec.positions_sparse(ctx) if cost.path == "sparse"
                else kv_spec.positions_dense(ctx))
    pos_avg = base_pos + batch / 2
    attn_macs = kv_spec.n_layers * pos_avg * cost.model.attn_macs_per_position
    weight_macs = cost.totals["active_params"]
    macs_per_token = weight_macs + attn_macs + (kv_spec.index_scan_macs(ctx) if cost.path == "sparse" else 0)
    int8 = float(target["compute"]["int8_gmacs_total_realistic"]) * 1e9
    fp32 = float(target["compute"]["fp32_macs_per_socket"]) * 1e9 * int(target["machine"]["nodes"])
    weight_bytes_per_token = (cost.totals["weight_bytes"] + cost.totals["random_bytes"]) / batch
    kv_bytes_per_token = cost.totals["kv_bytes"] * (pos_avg / base_pos) if base_pos else 0.0
    bytes_per_token = weight_bytes_per_token + kv_bytes_per_token
    return {
        "batch": batch,
        "positions_avg": pos_avg,
        "macs_per_token": macs_per_token,
        "flops_per_token": 2 * macs_per_token,
        "int8_gmacs": int8,
        "fp32_macs": fp32,
        "ceiling_int8": int8 / macs_per_token if macs_per_token else None,
        "ceiling_fp32": fp32 / macs_per_token if macs_per_token else None,
        "weight_bytes_per_token": weight_bytes_per_token,
        "kv_bytes_per_token": kv_bytes_per_token,
        "bytes_per_token": bytes_per_token,
        "bandwidth_ceiling": (float(target["memory"]["bw_total_gbps"]) * 1e9
                              / bytes_per_token if bytes_per_token else None),
    }


# --------------------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------------------

def human(n: float, unit: str = "", nd: int = 1) -> str:
    for div, pre in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            return f"{n / div:,.{nd}f} {pre}{unit}"
    return f"{n:,.{nd}f} {unit}"


def fmt_bytes(n: float) -> str:
    return human(n, "B", 2)


def fmt_params(n: float) -> str:
    for div, pre in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(n) >= div:
            return f"{n / div:,.2f} {pre}"
    return f"{n:,.0f}"


def render_markdown(cost: Cost, target: dict, placements: list[dict], pp: dict) -> str:
    m = cost.model
    out: list[str] = []
    w = out.append
    w(f"## {m.name} - {m.key} - profile `{cost.profile_name}` - ctx {cost.ctx:,} - "
      f"{cost.path} KV path")
    w("")
    w(f"arch `{m.arch}`, {m.n_layers} layers "
      f"({m.n_moe_layers} MoE, {m.n_dense_layers} dense), hidden {m.hidden}, "
      f"vocab {m.vocab}, source `{m.source}`")
    w("")
    w("### 1. Per-component cost per generated token")
    w("")
    w("| component | class | type | params/token | GFLOP/token | bytes/token |")
    w("|---|---|---:|---:|---:|---:|")
    for r in cost.rows:
        random_b = sum(c.random_bytes for c in m.comps if c.key == r["key"])
        if not r["params"] and not r["bytes"] and not random_b:
            continue
        b = r["bytes"] + random_b
        w(f"| {r['label']} | {r['cls']} | {cost.profile.get(r['cls'], '-')} | "
          f"{fmt_params(r['params']) if r['params'] else '-'} | "
          f"{r['macs'] * 2 / GB:,.2f} | {fmt_bytes(b) if b else '-'} |")
    w(f"| **total** | | | **{fmt_params(cost.totals['active_params'])}** | "
      f"**{cost.totals['flops'] / GB:,.2f}** | "
      f"**{fmt_bytes(cost.totals['bytes_per_token'])}** |")
    w("")
    w(f"active params/token **{cost.totals['active_params'] / 1e9:.3f} B**, "
      f"weights {fmt_bytes(cost.totals['weight_bytes'])}/token, "
      f"KV+index reads {fmt_bytes(cost.totals['kv_bytes'])}/token, "
      f"random {fmt_bytes(cost.totals['random_bytes'])}/token")
    w("")
    w(_per_layer_line(cost))
    w("")

    kv = cost.kv
    w("### 2. KV cache")
    w("")
    w(f"| quantity | value |")
    w("|---|---:|")
    w(f"| storage per token (main KV) | {fmt_bytes(kv['mla_store_bytes_per_token'])} |")
    w(f"| storage per token (index K) | {fmt_bytes(kv['index_store_bytes_per_token'])} |")
    if kv["swa_bytes_fixed"]:
        w(f"| SWA ring per sequence (constant) | {fmt_bytes(kv['swa_bytes_fixed'])} |")
    w(f"| cache total at ctx {cost.ctx:,} | {fmt_bytes(kv['cache_bytes_at_ctx'])} |")
    w(f"| positions/layer, dense fallback | {kv['positions_dense_per_layer']:,.0f} |")
    w(f"| positions/layer, sparse/top-k path | {kv['positions_sparse_per_layer']:,.0f} |")
    w(f"| **KV bytes read/token, dense fallback** | **{fmt_bytes(kv['read_bytes_dense'])}** |")
    w(f"| **KV bytes read/token, sparse path** | **{fmt_bytes(kv['read_bytes_sparse'])}** |")
    w(f"| index K scanned/token | {fmt_bytes(kv['index_read_bytes'])} "
      f"({kv['index_read_elems'] / 1e6:,.1f}M elements) |")
    w("")
    for n in kv["notes"]:
        w(f"- {n}")
    w("")

    w("### 3. TG roofline (batch 1, target machine)")
    w("")
    w("| placement | bytes/node/token | cross-socket B/token | barrier | memory t/s | "
      "compute t/s | **TG t/s** | bound |")
    w("|---|---:|---:|---:|---:|---:|---:|---|")
    for p in placements:
        w(f"| {p['placement']} | {fmt_bytes(p['bytes_per_node'])} | "
          f"{fmt_bytes(p['qpi_bytes_per_token']) if p['qpi_bytes_per_token'] else '-'} | "
          f"{p['barrier_us_per_token']:.0f} us | {p['memory_tps']:.2f} | "
          f"{p['compute_tps']:.1f} | **{p['tps']:.2f}** | {p['bound']} |")
    w("")
    for p in placements:
        w(f"- `{p['placement']}`: {p['detail']}")
    w("")

    w(f"### 4. PP estimate (batch {pp['batch']})")
    w("")
    w("| quantity | value |")
    w("|---|---:|")
    w(f"| MACs/token (weights + attention + indexer) | {pp['macs_per_token'] / 1e9:,.2f} G |")
    w(f"| FLOPs/token | {pp['flops_per_token'] / 1e9:,.2f} G |")
    w(f"| ceiling, int8 realistic ({pp['int8_gmacs'] / 1e9:,.0f} GMAC/s) | "
      f"{pp['ceiling_int8']:.1f} tok/s |")
    w(f"| ceiling, FP32 peak ({pp['fp32_macs'] / 1e9:,.0f} GMAC/s) | "
      f"{pp['ceiling_fp32']:.1f} tok/s |")
    w(f"| bytes/token at PP (weights/{pp['batch']} + KV) | {fmt_bytes(pp['bytes_per_token'])} |")
    w(f"| bandwidth ceiling at that rate | {pp['bandwidth_ceiling']:.1f} tok/s |")
    w("")

    ram = cost.ram
    budget = float(target["ram"]["total_gb"]) * GB * float(target["ram"]["usable_frac"])
    w("### 5. RAM footprint")
    w("")
    w("| quantity | value |")
    w("|---|---:|")
    w(f"| total params (all experts, incl. embedding) | {fmt_params(ram['total_params'])} |")
    w(f"| weights at this profile | {ram['weight_bytes'] / GB:,.1f} GB |")
    w(f"| Engram table ({m.engram_table_rows / 1e6:,.1f}M rows, "
      f"{cost.profile.get('engram_table')}) | {ram['engram_table_bytes'] / GB:,.1f} GB |")
    w(f"| KV cache at ctx {cost.ctx:,} | {ram['kv_bytes_at_ctx'] / GB:,.2f} GB |")
    w(f"| **model total** | **{ram['model_bytes'] / GB:,.1f} GB** |")
    w(f"| total incl. KV | {ram['total_bytes_at_ctx'] / GB:,.1f} GB |")
    w(f"| x{target['machine']['nodes']} full replication | "
      f"{ram['model_bytes'] * target['machine']['nodes'] / GB:,.1f} GB "
      f"({'FITS' if ram['model_bytes'] * target['machine']['nodes'] <= budget else 'DOES NOT FIT'}"
      f" in {budget / GB:,.0f} GB usable) |")
    w(f"| single copy vs budget | "
      f"{'FITS' if ram['model_bytes'] <= budget else 'DOES NOT FIT'} |")
    w("")
    if m.notes:
        w("### Notes")
        w("")
        for n in m.notes:
            w(f"- {n}")
        w("")
    return "\n".join(out)


def _per_layer_line(cost: Cost) -> str:
    """One line of per-layer bytes, the form later kernel/NUMA PRs quote."""
    m = cost.model
    by_key = {r["key"]: r for r in cost.rows}

    def per(key: str, n: int) -> float:
        r = by_key.get(key)
        return (r["bytes"] / n) if (r and r["bytes"] and n) else 0.0

    moe_n = m.n_moe_layers
    if moe_n:
        layers = {"attn": m.n_layers, "mhc": m.n_layers, "shared": moe_n, "experts": moe_n,
                  "gate": moe_n}
        parts = [f"{name} {per(key, layers[key]) / MB:,.1f} MB" for key, name in
                 (("attn", "attention"), ("shared", "shared"), ("experts", "routed"),
                  ("gate", "gate"), ("mhc", "mHC"))]
        total = sum(per(k, layers[k]) for k in ("attn", "shared", "experts", "gate", "mhc"))
        line = (f"per MoE layer: " + ", ".join(parts)
                + f" -> **{total / MB:,.1f} MB/layer** x {moe_n} MoE layers")
        if m.n_dense_layers:
            dense = per("attn", m.n_layers) + per("dense_ffn", m.n_dense_layers)
            line += f"; dense layer: {dense / MB:,.1f} MB x {m.n_dense_layers}"
        return line
    total = sum(per(k, m.n_layers) for k in ("attn", "dense_ffn", "misc"))
    head = per("head", 1)
    return (f"per layer: {total / MB:,.1f} MB x {m.n_layers} layers"
            + (f" (+ head {head / MB:,.1f} MB per token)" if head else ""))


def to_json(cost: Cost, target: dict, placements: list[dict], pp: dict) -> dict:
    return {
        "model": {
            "key": cost.model.key, "name": cost.model.name, "arch": cost.model.arch,
            "source": cost.model.source, "layers": cost.model.n_layers,
            "moe_layers": cost.model.n_moe_layers, "hidden": cost.model.hidden,
            "vocab": cost.model.vocab,
        },
        "profile": cost.profile,
        "ctx": cost.ctx,
        "kv_path": cost.path,
        "components": [
            {k: r[k] for k in ("key", "label", "cls", "params", "macs", "bytes", "bits", "note")}
            for r in cost.rows
        ],
        "totals": cost.totals,
        "kv": cost.kv,
        "tg": placements,
        "pp": pp,
        "ram": {k: v for k, v in cost.ram.items() if k != "store_params_by_class"},
        "target": target,
        "notes": cost.model.notes,
    }


# --------------------------------------------------------------------------------------
# selftest: assert against the hand numbers in docs/research/models.md
# --------------------------------------------------------------------------------------

def _row_bytes(cost: Cost, key: str) -> float:
    for r in cost.rows:
        if r["key"] == key:
            return r["bytes"]
    return 0.0


def _case(model: str, profile: str, ctx: int = 131072, path: str = "sparse", **kw):
    m = load_model(model, None, None)
    preset, overrides, kv = kw.get("preset", profile), kw.get("types", {}), kw.get("kvtype")
    p = build_profile(m, preset, overrides, kv, None)
    return compute_cost(m, p, ctx, path)


def selftest(args) -> int:
    target = load_target()
    cases: dict[tuple[str, str], Cost] = {}
    for profile in ("native", "q8", "q4k", "iq2", "d26"):
        for key in ("dsv41", "glm53"):
            cases[(key, profile)] = _case(key, profile)

    def ds(profile):
        return cases[("dsv41", profile)]

    def gl(profile):
        return cases[("glm53", profile)]

    checks: list[tuple[str, float, float, float, str]] = []   # label, got, want, tol, ref

    def add(label, got, want, tol, ref):
        checks.append((label, got, want, tol, ref))

    # --- DSV4.1: docs/research/models.md 1.4 -------------------------------------
    add("dsv41 active params/token", ds("native").totals["active_params"], 16.0e9, 0.03, "models.md 1.4")
    add("dsv41 native weights/token", ds("native").totals["weight_bytes"], 13.0 * GB, 0.03, "models.md 1.4")
    add("dsv41 Q8_0 weights/token", ds("q8").totals["weight_bytes"], 17.3 * GB, 0.03, "models.md 1.4")
    add("dsv41 Q4_K weights/token", ds("q4k").totals["weight_bytes"], 9.5 * GB, 0.03, "models.md 1.4")
    add("dsv41 IQ2-class weights/token", ds("iq2").totals["weight_bytes"], 5.5 * GB, 0.03, "models.md 1.4")
    add("dsv41 native attn/layer", _row_bytes(ds("native"), "attn") / 40, 127e6, 0.03, "models.md 1.4")
    add("dsv41 Q8_0 attn/layer", _row_bytes(ds("q8"), "attn") / 40, 134.5e6, 0.03, "models.md 1.4")
    add("dsv41 Q4_K attn/layer", _row_bytes(ds("q4k"), "attn") / 40, 71.2e6, 0.03, "models.md 1.4")
    add("dsv41 Q4_K shared/layer", _row_bytes(ds("q4k"), "shared") / 40, 19.9e6, 0.03, "models.md 1.4")
    add("dsv41 Q4_K routed/layer", _row_bytes(ds("q4k"), "experts") / 40, 119.4e6, 0.03, "models.md 1.4")
    add("dsv41 native routed/layer", _row_bytes(ds("native"), "experts") / 40, 112.8e6, 0.03, "models.md 1.4")
    add("dsv41 Q8_0 routed/layer", _row_bytes(ds("q8"), "experts") / 40, 225.6e6, 0.03, "models.md 1.4")
    add("dsv41 native gate+mHC/layer",
        (_row_bytes(ds("native"), "gate") + _row_bytes(ds("native"), "mhc")) / 40, 7.8e6, 0.03,
        "models.md 1.4")
    add("dsv41 native head", _row_bytes(ds("native"), "head"), 1.32e9, 0.03, "models.md 1.4")
    add("dsv41 Q4_K head", _row_bytes(ds("q4k"), "head"), 0.54e9, 0.03, "models.md 1.4")
    add("dsv41 native engram wkv", _row_bytes(ds("native"), "engram_wkv"), 0.31e9, 0.03, "models.md 1.4")
    add("dsv41 Q4_K engram wkv", _row_bytes(ds("q4k"), "engram_wkv"), 0.18e9, 0.03, "models.md 1.4")
    add("dsv41 native per-layer x40", (ds("native").totals["bytes_per_token"]
                                      - _row_bytes(ds("native"), "head")
                                      - _row_bytes(ds("native"), "engram_wkv")
                                      - ds("native").totals["kv_bytes"]), 11.3e9, 0.03, "models.md 1.4")
    add("dsv41 Q8+MXFP4 experts", ds("d26").totals["weight_bytes"], 12.6 * GB, 0.03, "models.md 1.4")
    # KV (models.md 1.5)
    kv16 = _case("dsv41", "native", kvtype="f16")
    add("dsv41 KV main F16 B/token", kv16.kv["mla_store_bytes_per_token"], 2560, 0.03, "models.md 1.5")
    add("dsv41 KV index F16 B/token", kv16.kv["index_store_bytes_per_token"], 640, 0.03, "models.md 1.5")
    add("dsv41 KV main native B/token", ds("native").kv["mla_store_bytes_per_token"], 720, 0.03,
        "models.md 1.5")
    add("dsv41 KV index native B/token", ds("native").kv["index_store_bytes_per_token"], 170, 0.03,
        "models.md 1.5")
    add("dsv41 SWA ring F16", kv16.kv["swa_bytes_fixed"], 5.2e6, 0.05, "models.md 1.5")
    add("dsv41 KV cache at 1M (native)",
        _case("dsv41", "native", ctx=1048576).kv["cache_bytes_at_ctx"], 0.9 * GB, 0.05, "models.md 1.5")

    # --- GLM-5.3: docs/research/models.md 2.4 -----------------------------------
    add("glm53 active params/token", gl("native").totals["active_params"], 40.3e9, 0.03, "models.md 2.4")
    add("glm53 native weights/token", gl("native").totals["weight_bytes"], 41.5 * GB, 0.03, "models.md 2.4")
    add("glm53 Q8_0 weights/token", gl("q8").totals["weight_bytes"], 42.9 * GB, 0.03, "models.md 2.4")
    add("glm53 Q4_K weights/token", gl("q4k").totals["weight_bytes"], 23.1 * GB, 0.03, "models.md 2.4")
    add("glm53 IQ2-class weights/token", gl("iq2").totals["weight_bytes"], 13.3 * GB, 0.03, "models.md 2.4")
    add("glm53 native attn/layer", _row_bytes(gl("native"), "attn") / 78, 165.6e6, 0.03, "models.md 2.4")
    add("glm53 Q4_K attn/layer", _row_bytes(gl("q4k"), "attn") / 78, 92.8e6, 0.03, "models.md 2.4")
    add("glm53 native shared/layer", _row_bytes(gl("native"), "shared") / 75, 37.9e6, 0.03, "models.md 2.4")
    add("glm53 native routed/layer", _row_bytes(gl("native"), "experts") / 75, 303e6, 0.03, "models.md 2.4")
    add("glm53 Q4_K routed/layer", _row_bytes(gl("q4k"), "experts") / 75, 169.9e6, 0.03, "models.md 2.4")
    add("glm53 native gate/layer", _row_bytes(gl("native"), "gate") / 75, 3.1e6, 0.03, "models.md 2.4")
    add("glm53 native MoE layer total", sum(_row_bytes(gl("native"), k) for k in
                                           ("attn", "shared", "experts", "gate")) / 75,
        510e6, 0.03, "models.md 2.4")
    add("glm53 native x75 MoE layers",
        _row_bytes(gl("native"), "attn") / 78 * 75
        + sum(_row_bytes(gl("native"), k) for k in ("shared", "experts", "gate")),
        38.2e9, 0.03, "models.md 2.4")
    add("glm53 native dense layers (3)", _row_bytes(gl("native"), "dense_ffn")
        + _row_bytes(gl("native"), "attn") * 3 / 78, 1.18e9, 0.03, "models.md 2.4")
    add("glm53 native head", _row_bytes(gl("native"), "head"), 1.90e9, 0.03, "models.md 2.4")
    add("glm53 Q4_K head", _row_bytes(gl("q4k"), "head"), 0.78e9, 0.03, "models.md 2.4")
    mix_q8 = _case("glm53", "q8", types={"experts": "bpw2_5"}).totals["weight_bytes"]
    mix_q4 = _case("glm53", "q4k", types={"experts": "bpw2_5"}).totals["weight_bytes"]
    add("glm53 Q8+2.5bpw mix", mix_q8, 25.7 * GB, 0.03, "models.md 2.4")
    add("glm53 Q4+2.5bpw mix", mix_q4, 17.2 * GB, 0.03, "models.md 2.4")
    # models.md's own column arithmetic for those two rows (42.9/23.1 with routed swapped to 2.5 bpw)
    routed_25 = 8 * 37.75e6 * 75 * 2.5 / 8
    add("glm53 mix Q8, doc column arithmetic",
        mix_q8, 42.9 * GB - _row_bytes(gl("q8"), "experts") + routed_25, 0.02, "models.md 2.4 (derived)")
    add("glm53 mix Q4, doc column arithmetic",
        mix_q4, 23.1 * GB - _row_bytes(gl("q4k"), "experts") + routed_25, 0.02, "models.md 2.4 (derived)")
    add("glm53 Q8+2.5bpw mix @ IQ2_S (real type)",
        _case("glm53", "q8", types={"experts": "iq2_s"}).totals["weight_bytes"], 25.7 * GB, 0.04,
        "models.md 2.4 (info: +2.5% from IQ2_S 2.5625 bpw)")
    # KV / attention (models.md 2.5)
    bf16 = _case("glm53", "native", kvtype="f16")
    add("glm53 KV MLA B/token (bf16)", bf16.kv["mla_store_bytes_per_token"], 89.9e3, 0.03, "models.md 2.5")
    add("glm53 index K B/token (bf16)", bf16.kv["index_store_bytes_per_token"], 5.4e3, 0.03,
        "models.md 2.5")
    add("glm53 KV cache at 128K (bf16, MLA+index)", bf16.kv["cache_bytes_at_ctx"], 12.1 * GB, 0.05,
        "models.md 2.5")
    add("glm53 dense KV read at 128K", bf16.kv["read_bytes_dense_kv"], 11.8 * GB, 0.05, "models.md 2.5")
    add("glm53 sparse KV read at 128K", bf16.kv["read_bytes_sparse_kv"], 184e6, 0.03, "models.md 2.5")
    add("glm53 index scan at 128K (fp8)", _case("glm53", "native").kv["index_read_bytes"], 350e6, 0.05,
        "models.md 2.5")
    add("glm53 sparse attention GFLOP at 128K",
        _case("glm53", "native").totals["attn_core_macs"] * 2 / GB, 22.0, 0.05, "models.md 2.5")

    # --- report -----------------------------------------------------------------
    print(f"selftest: asserting costmodel against docs/research/models.md hand numbers "
          f"(tolerance per row)\n")
    print(f"{'check':44s} {'costmodel':>14s} {'models.md':>14s} {'delta':>8s}  result  ref")
    print("-" * 118)
    fails = 0
    for label, got, want, tol, ref in checks:
        delta = (got - want) / want if want else 0.0
        ok = abs(delta) <= tol
        fails += 0 if ok else 1
        print(f"{label:44s} {got:14.4g} {want:14.4g} {delta * 100:7.2f}%  "
              f"{'PASS' if ok else 'FAIL':6s}  {ref}")
    print("-" * 118)
    print(f"{len(checks) - fails}/{len(checks)} checks passed "
          f"(tolerances: {sorted({c[3] for c in checks})})")

    # --- structural checks ------------------------------------------------------
    structural = []
    for key in ("dsv41", "glm53"):
        c = cases[(key, "native")]
        ram = c.ram
        structural.append((f"{key}: single copy fits 1 TB x 95%",
                           ram["model_bytes"] <= 1024 * GB * 0.95))
        structural.append((f"{key}: replication does not fit (DRAM budget is the shard driver)",
                           ram["model_bytes"] * 4 > 1024 * GB * 0.95))
        structural.append((f"{key}: sparse KV read << weight bytes at 128K",
                           c.kv["read_bytes_sparse"] < c.totals["weight_bytes"] / 4))
        tgs = tg_placements(c, target, ["ideal", "replicate", "shard", "naive"])
        structural.append((f"{key}: ideal > shard > naive (TG ordering)",
                           tgs[0]["tps"] > tgs[2]["tps"] > tgs[3]["tps"]))
    ds_c = cases[("dsv41", "native")]
    structural.append(("dsv41: 2.5 latents/token KV sharing",
                       abs(ds_c.model.kv.latents_per_token - 2.5) < 1e-9))
    noz = _case("dsv41", "q4k", ctx=8192)
    structural.append(("dsv41: all components non-negative at ctx 8K",
                       all(r["bytes"] >= 0 and r["macs"] >= 0 for r in noz.rows)))
    print()
    for label, ok in structural:
        print(f"{'structural':44s} {'':>14s} {'':>14s} {'':>8s}  "
              f"{'PASS' if ok else 'FAIL':6s}  {label}")
        fails += 0 if ok else 1

    # --- GGUF path cross-check ---------------------------------------------------
    print()
    gguf_files = sorted((REPO_ROOT / "tmp").glob("*.gguf")) if (REPO_ROOT / "tmp").exists() else []
    if gguf_files:
        for p in gguf_files:
            if p.name.endswith(".padded.gguf"):
                continue
            try:
                gm = gguf_from_header(p, "gguf")
            except SystemExit as exc:
                print(f"GGUF cross-check {p.name}: SKIPPED\n  {str(exc).splitlines()[0]}")
                continue
            cfg = CONFIG_DIR / "qwen2.5-0.5b-instruct.json"
            if cfg.exists() and "qwen" in p.name.lower():
                cm = load_model(None, cfg, "qwen")
                gp = build_profile(gm, "actual", {}, None, None)
                cp = build_profile(cm, "bf16", {}, None, None)
                gc = compute_cost(gm, gp, 8192, "dense")
                cc = compute_cost(cm, cp, 8192, "dense")
                rows = [
                    ("attn params", sum(r["params"] for r in gc.rows if r["key"] == "attn"),
                     sum(r["params"] for r in cc.rows if r["key"] == "attn")),
                    ("ffn params", sum(r["params"] for r in gc.rows if r["key"] == "dense_ffn"),
                     sum(r["params"] for r in cc.rows if r["key"] == "dense_ffn")),
                    ("mlp+attn+norms params", gc.totals["active_params"], cc.totals["active_params"]),
                    ("embed storage", gc.ram["store_params_by_class"].get("embed", 0),
                     cc.ram["store_params_by_class"].get("embed", 0)),
                    ("head params (tied)", sum(r["params"] for r in gc.rows if r["key"] == "head"),
                     sum(r["params"] for r in cc.rows if r["key"] == "head")),
                    ("KV B/token (f16)", gc.kv["store_bytes_per_token"], cc.kv["store_bytes_per_token"]),
                ]
                print(f"GGUF vs config cross-check ({p.name} vs {cfg.name}):")
                for label, g, c in rows:
                    d = (g - c) / c if c else (0.0 if g == c else 1.0)
                    ok = abs(d) <= 0.01
                    fails += 0 if ok else 1
                    print(f"  {label:28s} gguf {g:14.6g}  config {c:14.6g}  {d * 100:6.3f}%  "
                          f"{'PASS' if ok else 'FAIL'}")
            else:
                print(f"GGUF cross-check {p.name}: no matching config, read {len(gm.comps)} "
                      f"components ({gm.n_layers} layers, hidden {gm.hidden})")
    else:
        print("GGUF cross-check: SKIPPED (no tmp/*.gguf header). See tools/costmodel/README.md "
              "for the 6 MB range-request recipe.")
    print()
    print("RESULT:", "PASS" if fails == 0 else f"FAIL ({fails} check(s))")
    return 0 if fails == 0 else 1


# --------------------------------------------------------------------------------------
# loading helpers / CLI
# --------------------------------------------------------------------------------------

MODEL_ALIASES = {
    "dsv41": "deepseek-v4.1-flash-1017.json",
    "dsv4": "deepseek-v4.1-flash-1017.json",
    "deepseek": "deepseek-v4.1-flash-1017.json",
    "glm53": "glm-5.3.json",
    "glm": "glm-5.3.json",
    "qwen05": "qwen2.5-0.5b-instruct.json",
}


def load_target() -> dict:
    return json.loads(TARGET_JSON.read_text(encoding="utf-8"))


def load_model(model: str | None, config: Path | None, key: str | None = None) -> Model:
    if config is not None:
        cfg = json.loads(Path(config).read_text(encoding="utf-8"))
        src = f"config:{Path(config).name}"
        return _model_from_cfg(cfg, src, key or Path(config).stem)
    if model is None:
        raise SystemExit("need --model or --config or --gguf")
    if Path(model).exists():
        return load_model(None, Path(model))
    name = MODEL_ALIASES.get(model.lower())
    if name is None:
        raise SystemExit(f"unknown model {model!r}; try one of {sorted(MODEL_ALIASES)} "
                         f"or --config <hf config.json>")
    return load_model(None, CONFIG_DIR / name, model)


def _model_from_cfg(cfg: dict, src: str, key: str) -> Model:
    mt = str(cfg.get("model_type", ""))
    archs = " ".join(cfg.get("architectures", []))
    if mt == "deepseek_v41" or "DeepseekV41" in archs:
        return ds_v41_from_config(cfg, src, "dsv41")
    if mt == "glm_moe_dsa" or "GlmMoeDsa" in archs:
        return glm53_from_config(cfg, src, "glm53")
    return generic_hf_from_config(cfg, src, key)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="dsv41 | glm53 | path to an HF config.json")
    ap.add_argument("--config", type=Path, help="explicit HF config.json")
    ap.add_argument("--gguf", type=Path, help="GGUF file (or header-only stub) to read shapes from")
    ap.add_argument("--profile", default=None,
                    help=f"quant preset: {', '.join(PRESETS)} (default: native, or actual for --gguf)")
    ap.add_argument("--types", default="",
                    help='per-class overrides, e.g. "attn=q8_0,experts=mxfp4"')
    ap.add_argument("--ctx", type=int, default=None, help="context length in tokens (default 131072)")
    ap.add_argument("--kv", default=None,
                    help="KV cache type: f16, bf16, q8_0, fp8, fp4_blk16 ...")
    ap.add_argument("--engram-table", default=None, help="Engram table type: mxfp8, q6_k, q5_k, iq4_nl")
    ap.add_argument("--numa", default="ideal,replicate,shard,naive",
                    help="placements to report (comma separated) or 'all'")
    ap.add_argument("--batch", type=int, default=None, help="PP batch size (default 512)")
    ap.add_argument("--kv-path", default="sparse", choices=["sparse", "dense"],
                    help="KV read path for the component table (default sparse)")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--selftest", action="store_true", help="assert against docs/research/models.md")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--fetch-gguf-header", metavar="USER/REPO/FILE.gguf",
                    help="download only a public GGUF's header into tmp/ and exit "
                         "(stop as soon as the tensor-info table is parsed, <= 64 MB)")
    args = ap.parse_args(argv)

    if args.list_models:
        for k, v in MODEL_ALIASES.items():
            print(f"{k:10s} {CONFIG_DIR / v}")
        return 0
    if args.selftest:
        return selftest(args)
    if args.fetch_gguf_header:
        out = REPO_ROOT / "tmp" / (args.fetch_gguf_header.rsplit("/", 1)[-1] + ".header.gguf")
        rc = fetch_gguf_header(args.fetch_gguf_header, out)
        print(f"now: python tools/costmodel.py --gguf {out.relative_to(REPO_ROOT)} --ctx 8192")
        return rc

    target = load_target()
    ctx = args.ctx if args.ctx is not None else int(target["defaults"]["ctx"])
    batch = args.batch if args.batch is not None else int(target["defaults"]["pp_batch"])
    overrides = {}
    for part in filter(None, (p.strip() for p in args.types.split(","))):
        if "=" not in part:
            raise SystemExit(f"--types item {part!r} is not cls=type")
        k, v = part.split("=", 1)
        overrides[k.strip()] = v.strip()

    if args.gguf:
        model = gguf_from_header(args.gguf)
        preset = args.profile or "actual"
    else:
        model = load_model(args.model, args.config)
        preset = args.profile or "native"

    valid = set(model.native_types) | {"kv", "kv_index", "kv_swa", "engram_table"}
    unknown = sorted(set(overrides) - valid)
    if unknown:
        raise SystemExit(f"--types: unknown class(es) {unknown}; valid: {', '.join(sorted(valid))}")
    profile = build_profile(model, preset, overrides, args.kv, args.engram_table)
    kv_path = args.kv_path
    if model.kv.kind == "dense" and args.kv_path == "sparse":
        kv_path = "dense"        # no sparse indexer in this arch
    cost = compute_cost(model, profile, ctx, kv_path, batch)
    cost.profile_name = preset if not overrides else preset + "+" + ",".join(
        f"{k}={v}" for k, v in overrides.items())  # type: ignore[assignment]

    pl = args.numa.split(",") if args.numa != "all" else ["ideal", "replicate", "shard", "naive"]
    placements = tg_placements(cost, target, [p.strip() for p in pl])
    pp = pp_estimate(cost, target, batch)

    if args.json:
        print(json.dumps(to_json(cost, target, placements, pp), indent=2, default=float))
    else:
        print(render_markdown(cost, target, placements, pp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
