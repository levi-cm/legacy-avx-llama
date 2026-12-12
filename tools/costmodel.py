#!/usr/bin/env python3
"""costmodel.py - bytes/FLOPs-per-token, roofline, NUMA-sync and compute model for the target box.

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
    python tools/costmodel.py --selftest            # assert against docs/research + brute force

v2 (task 021): expert replication x routing, per-token sync, per-type compute
----------------------------------------------------------------------------
    python tools/costmodel.py --model dsv41 --profile d26 --ctx 131072
        # sections 6-8: r=1/2/4 x {owner,least-loaded,local-first}, barrier budget, compute/type
    python tools/costmodel.py --model dsv41 --profile d26 --scenarios
        # the item-4 grid: {r} x {routing} x {flat,hier} x {fp16 LUT,fp32 scales}
    python tools/costmodel.py --model dsv41 --profile d26 --expert-replicas 2 \\
        --routing least-loaded --barrier hier --scales fp32 --src1-pack-reuse --tiny-node-fusion
    python tools/costmodel.py --model dsv41 --profile d26 --no-v2
        # exactly v1's report (regression check)

Conventions
-----------
* M = 10^6, B = 10^9, GB = 10^9 bytes (decimal, like docs/research/models.md).
* "params/token" = logical weight parameters that a decode step must read (1 MAC each).
  For packed 4-bit weights this is the *logical* count (2 weights per stored byte).
* "bytes/token" = bytes actually read from DRAM per generated token, including the
  quantisation scales of the chosen ggml type (bits/weight comes from
  `gguf-py/gguf/constants.py::GGML_QUANT_SIZES`, parsed with `ast` - never hardcoded).
* FLOPs = 2 x MACs.
* "E[max]" = expectation of the busiest node's load, per layer (expert count).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from collections import Counter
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
    moe_inter: int = 0            # routed expert intermediate size (SwiGLU width; task 032 cross-node term)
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
                 topk=topk, n_experts=n_routed, moe_inter=moe_i,
                 attn_macs_per_position=float(heads * (kv_lat + kv_lat)),
                 extra={"cfg": tc, "spec": {
                     # DSpark drafter (task 031): num_nextn stages = full DSV4 blocks with their own small MoE
                     "method": "dspark",
                     "stages": int(tc.get("num_nextn_predict_layers", 0) or 0),
                     "n_experts": int(tc.get("dspark_n_routed_experts", 0) or 0),
                     "topk": int(tc.get("dspark_num_experts_per_tok", 0) or 0),
                     "moe_inter": moe_i,
                     "markov_rank": int(tc.get("dspark_markov_rank", 0) or 0),
                     "block_size": int(tc.get("dspark_block_size", 0) or 0),
                     "n_target_layers": len(tc.get("dspark_target_layer_ids", []) or []),
                 }})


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
                 topk=topk, n_experts=n_routed, moe_inter=moe_i,
                 attn_macs_per_position=float(heads * (kv_lora + rope + kv_lora)),
                 extra={"cfg": cfg, "spec": {
                     # MTP (task 031): num_nextn_predict_layers full MoE decoder blocks + eh_proj, shared head
                     "method": "mtp",
                     "layers": int(cfg.get("num_nextn_predict_layers", 0) or 0),
                 }})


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
                 topk=topk, n_experts=n_routed, moe_inter=moe_i,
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
              moe_inter=int(meta("expert_feed_forward_length", 0) or 0),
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


def independence_approx_max(k: int, nodes: int) -> float:
    """E[max #experts on one node] assuming the per-node counts are INDEPENDENT.

    This is what v1 used (`expected_max_experts`). It is ~7.5 % too low for the target shapes: the
    counts sum to k, so they are negatively correlated and P(all nodes <= j) > cdf(j)**nodes.
    Kept only so the report/selftest can show the size of the error (task 021).
    """
    if k <= 0 or nodes <= 1:
        return float(k)
    p = 1.0 / nodes

    def cdf(j: int) -> float:
        return sum(math.comb(k, i) * p ** i * (1 - p) ** (k - i) for i in range(j + 1))
    return sum(1.0 - cdf(j) ** nodes for j in range(k))


# --------------------------------------------------------------------------------------
# expert placement + routing (task 021 item 1)
# --------------------------------------------------------------------------------------

ROUTING_POLICIES = ("owner", "least-loaded", "local-first")


def holder_sets(n_experts: int, nodes: int, replicas: int) -> list[tuple[int, ...]]:
    """Nodes holding a copy of each expert, r distinct nodes each, balanced.

    Placement rule (deterministic, no load statistics needed): expert `e`'s primary node is
    `e % nodes`; replicas add the next nodes round-robin, so every node holds exactly
    `r * n_experts / nodes` experts for r = 1..nodes. Expert ids are spread over the nodes, so a
    routing prior that favours low expert ids (Zipf) does not unbalance the placement by itself.
    """
    r = max(1, min(int(replicas), nodes))
    return [tuple((e + i) % nodes for i in range(r)) for e in range(n_experts)]


def holder_classes(n_experts: int, nodes: int, replicas: int) -> list[tuple[tuple[int, ...], int]]:
    """[(holder set, how many experts have it)] for the balanced placement above."""
    classes: dict[tuple[int, ...], int] = {}
    for hs in holder_sets(n_experts, nodes, replicas):
        classes[hs] = classes.get(hs, 0) + 1
    return list(classes.items())


@dataclass
class LoadEstimate:
    """E[max #active experts on one node] per layer, plus how it was obtained."""
    mean: float
    ci95: float = 0.0            # half-width, Monte-Carlo only
    method: str = "exact"        # exact | exact-sequence | divisible | mc
    samples: int = 0
    seed: int = 0

    def describe(self) -> str:
        if self.method == "exact":
            return "exact"
        if self.method == "exact-sequence":
            return "exact (enumerated)"
        if self.method == "divisible":
            return "exact (row-split)"
        return f"MC {self.samples:,} samples, seed {self.seed}, 95% CI +-{self.ci95:.4f}"


def exact_policy_max_load(n_experts: int, topk: int, nodes: int, replicas: int,
                          policy: str = "owner") -> float | None:
    """Exact E[max node load] for uniform routing, ANY routing policy.

    The greedy/least-loaded outcome depends on the *order* of the active experts, not just on their
    holder classes, and a token draws `topk` distinct experts from `nodes` equal-size holder
    classes. So enumerate every class sequence (nodes**topk of them, <= 4**8 = 65 536 here) with
    its exact hypergeometric probability prod_j (n_{c_j} - used_{c_j}) / (E - j), replay the
    policy on it, and average the max load. `local-first` is averaged over the token's home node.
    Returns None when the enumeration would be too big (then the caller falls back to MC).
    """
    if topk <= 0 or nodes <= 1:
        return float(topk)
    classes = holder_classes(n_experts, nodes, replicas)
    C = len(classes)
    if nodes ** topk > 2_000_000:
        return None
    counts = [n for _, n in classes]
    holders = [hs for hs, _ in classes]
    homes = [0] if policy != "local-first" else list(range(nodes))
    acc = 0.0
    loads = [0] * nodes

    def step(c: int, home: int) -> int:
        """Which node takes one more expert of class c; returns its index."""
        h = holders[c]
        if policy == "owner":
            return h[0]
        if policy == "local-first":
            return home if home in h else h[0]
        best = h[0]
        bl = loads[best]
        for n in h[1:]:
            if loads[n] < bl:
                best, bl = n, loads[n]
        return best

    def rec(j: int, used: list[int], prob: float, home: int) -> None:
        nonlocal acc
        if j == topk:
            acc += prob * max(loads)
            return
        denom = n_experts - j
        for c in range(C):
            avail = counts[c] - used[c]
            if avail <= 0:
                continue
            n = step(c, home)
            used[c] += 1
            loads[n] += 1
            rec(j + 1, used, prob * avail / denom, home)
            loads[n] -= 1
            used[c] -= 1

    for home in homes:
        for n in range(nodes):
            loads[n] = 0
        rec(0, [0] * C, 1.0 / len(homes), home)
    return acc


def exact_owner_max_load(n_experts: int, topk: int, nodes: int, replicas: int) -> float:
    """Exact E[max node load] for the `owner` policy under uniform routing.

    A token draws `topk` DISTINCT experts (that is what top-k routing does) from a balanced
    layout, so the class counts are multivariate-hypergeometric. We enumerate the count vectors
    over holder classes - C(topk + C - 1, C - 1) of them, C <= 6 here - and weigh each by
    prod_c C(n_c, k_c) / C(E, topk). Owners are the primary nodes, so this also covers any r:
    replication alone cannot move load between nodes.
    """
    if topk <= 0 or nodes <= 1:
        return float(topk)
    classes = holder_classes(n_experts, nodes, replicas)
    counts = [n for _, n in classes]
    owners = [hs[0] for hs, _ in classes]
    total = math.comb(n_experts, topk)
    acc = 0.0

    def rec(i: int, left: int, loads: list[int], weight: float) -> None:
        nonlocal acc
        if i == len(classes) - 1:
            if left > counts[i]:
                return
            loads[owners[i]] += left
            acc += weight * math.comb(counts[i], left) * max(loads)
            loads[owners[i]] -= left
            return
        rest = sum(counts[i + 1:])
        for kc in range(0, min(left, counts[i]) + 1):
            if left - kc > rest:
                continue
            loads[owners[i]] += kc
            rec(i + 1, left - kc, loads, weight * math.comb(counts[i], kc))
            loads[owners[i]] -= kc

    rec(0, topk, [0] * nodes, 1.0)
    return acc / total


def expected_max_experts(k: int, nodes: int, n_experts: int = 0, replicas: int = 1) -> float:
    """E[max #experts on one node] per layer, uniform routing, balanced placement (exact)."""
    if n_experts <= 0:
        # no population size given: multinomial occupancy (the old v1 model), still exact
        return _exact_multinomial_max(k, nodes)
    return exact_owner_max_load(n_experts, k, nodes, replicas)


def _exact_multinomial_max(k: int, nodes: int) -> float:
    """Exact E[max of a multinomial(k; 1/nodes each)] by enumerating the count vectors."""
    acc = 0.0

    def rec(i: int, left: int, vec: list[int]) -> None:
        nonlocal acc
        if i == nodes - 1:
            v = vec + [left]
            w = math.factorial(k)
            for c in v:
                w /= math.factorial(c)
            acc += w * (1.0 / nodes) ** k * max(v)
            return
        for c in range(left + 1):
            rec(i + 1, left - c, vec + [c])

    rec(0, k, [])
    return acc


_LOAD_CACHE: dict[tuple, LoadEstimate] = {}


def mc_max_load(n_experts: int, topk: int, nodes: int, replicas: int, policy: str,
                prior: str = "uniform", zipf: float = 1.0, samples: int = 100_000,
                seed: int = 1) -> LoadEstimate:
    """Seeded Monte-Carlo E[max node load] per layer, with a 95 % CI (+-1.96 sd/sqrt n).

    Policies (all per token, all on whole experts - one expert is never split between nodes
    unless r == nodes, see `max_load_per_layer`):
      owner        each active expert always runs on its primary node (replication unused)
      least-loaded each active expert runs on the least-loaded of its holders, greedy in draw
                   order (all experts of a layer have the same size, so descending-size order
                   is the draw order); ties -> the first holder
      local-first  the token's home node (round-robin over tokens in the model) takes the
                   experts it holds a copy of, the rest go to their primary node
    Priors: uniform, or Zipf s over expert id (w_e = 1/(e+1)^s), sampled without replacement.
    """
    if policy not in ROUTING_POLICIES:
        raise SystemExit(f"unknown routing policy {policy!r}; try {ROUTING_POLICIES}")
    samples = max(1, int(samples))
    # `owner` only ever reads the primary node, so the replica count cannot change the answer;
    # keying on r would just re-simulate the same thing for r = 1, 2, 4.
    eff_r = 1 if policy == "owner" else int(replicas)
    key = (int(n_experts), int(topk), int(nodes), eff_r, policy, prior,
           round(float(zipf), 6), int(samples), int(seed))
    if key in _LOAD_CACHE:
        return _LOAD_CACHE[key]
    import random
    rng = random.Random(seed)
    holders = holder_sets(n_experts, nodes, eff_r)
    prim = [h[0] for h in holders]
    if prior == "uniform":
        sampler = None
    elif prior == "zipf":
        w = [1.0 / (i + 1) ** zipf for i in range(n_experts)]
        acc, cdf = 0.0, []
        for x in w:
            acc += x
            cdf.append(acc)
        inv = [x / acc for x in cdf]
        import bisect

        def sampler() -> list[int]:
            got: list[int] = []
            seen: set[int] = set()
            while len(got) < topk:
                e = bisect.bisect_left(inv, rng.random())
                if e >= n_experts:
                    e = n_experts - 1
                if e in seen:
                    continue
                seen.add(e)
                got.append(e)
            return got
    else:
        raise SystemExit(f"unknown routing prior {prior!r}; try uniform or zipf")

    tot = tot2 = 0.0
    loads = [0] * nodes
    rng_range = range(n_experts)
    for t in range(samples):
        act = sampler() if sampler else rng.sample(rng_range, topk)
        for n in range(nodes):
            loads[n] = 0
        if policy == "owner":
            for e in act:
                loads[prim[e]] += 1
        elif policy == "least-loaded":
            if eff_r == 2:
                for e in act:
                    a, b = holders[e]
                    la, lb = loads[a], loads[b]
                    if la <= lb:
                        loads[a] = la + 1
                    else:
                        loads[b] = lb + 1
            else:
                for e in act:
                    h = holders[e]
                    best = h[0]
                    bl = loads[best]
                    for n in h[1:]:
                        if loads[n] < bl:
                            best, bl = n, loads[n]
                    loads[best] = bl + 1
        else:  # local-first
            home = t % nodes
            for e in act:
                if home in holders[e]:
                    loads[home] += 1
                else:
                    loads[prim[e]] += 1
        m = loads[0]
        for n in range(1, nodes):
            if loads[n] > m:
                m = loads[n]
        tot += m
        tot2 += m * m
    mean = tot / samples
    var = max(0.0, tot2 / samples - mean * mean)
    est = LoadEstimate(mean, 1.96 * math.sqrt(var / samples), "mc", samples, seed)
    _LOAD_CACHE[key] = est
    return est


def max_load_per_layer(n_experts: int, topk: int, nodes: int, replicas: int,
                       policy: str = "owner", prior: str = "uniform", zipf: float = 1.0,
                       samples: int = 100_000, seed: int = 1) -> LoadEstimate:
    """E[max node load] per layer with the cheapest method that is exact for the case.

    * r == nodes + least-loaded  -> every node holds every expert, so the natural implementation
                                    splits each expert's rows: max load = topk/nodes exactly
                                    (this is v1's `replicate`)
    * uniform prior              -> exact, either from the holder-class count vectors (`owner`) or
                                    by enumerating the class sequences (`least-loaded`,
                                    `local-first`)
    * Zipf prior                 -> seeded Monte-Carlo with a 95 % CI (the sequence probability
                                    depends on which experts were used, not only on how many of
                                    each class, so it does not factorise)
    """
    if topk <= 0 or nodes <= 1:
        return LoadEstimate(float(topk), method="exact")
    if topk > n_experts:
        raise SystemExit(f"top-k {topk} > {n_experts} experts")
    if policy not in ROUTING_POLICIES:
        raise SystemExit(f"unknown routing policy {policy!r}; try {ROUTING_POLICIES}")
    r = max(1, min(int(replicas), nodes))
    if r == 1:
        policy = "owner"       # one holder per expert: every policy routes to it
    if policy == "least-loaded" and r == nodes:
        return LoadEstimate(topk / nodes, method="divisible")
    if prior == "uniform":
        if policy == "owner":
            return LoadEstimate(exact_owner_max_load(n_experts, topk, nodes, r), method="exact")
        ex = exact_policy_max_load(n_experts, topk, nodes, r, policy)
        if ex is not None:
            return LoadEstimate(ex, method="exact-sequence")
    return mc_max_load(n_experts, topk, nodes, r, policy, prior, zipf, samples, seed)


def swiglu_act_bytes(cost: Cost) -> float:
    """fp32 SwiGLU activation per token over all MoE layers: what `down` reads per layer (top-k x moe_inter x 4 B).

    Task 032 (`expert_rows`): node k computes rows R_k of gate/up, so it produces 1/N of each SwiGLU vector;
    `down` (split by its output rows) reads the whole vector on every node -> (N-1)/N of it crosses QPI per node.
    """
    m = cost.model
    inter = m.moe_inter
    if not inter and m.topk and m.hidden:
        c = m.comp("experts")
        layers = m.n_moe_layers or m.n_layers
        if c is not None and layers:
            inter = int(c.params / (layers * m.topk * 3 * m.hidden))
    return float((m.n_moe_layers or m.n_layers) * (m.topk or 0) * inter * 4)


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
        syncs_per_layer = {"ideal": 0, "replicate": 2, "shard": 3, "naive": 2, "repl_dense": 2,
                           "expert_rows": 2, "dense_x1": 2}[pl]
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
            e_max = expected_max_experts(topk, nodes, cost.model.n_experts, 1)
            per_expert = E / topk
            per_node = (D + K) / nodes + e_max * per_expert
            # MoE all-reduce + attention/ffn partial reduce
            qpi_bytes = (2 * L * 2 * hidden * 4) + L * nodes * hidden * 4
            t_mem = per_node / bw_node
            detail = (f"experts partitioned by id ({nodes} owners), dense replicated + row-split; "
                      f"expected worst node holds {e_max:.2f} of {topk} active experts")
        elif pl == "repl_dense":
            # task 015 prototype: dense weights + KV-path reads local (one replica per node, each
            # node reads its share of every dense matmul from its own copy); routed experts x1 with
            # interleaved pages -> 1/nodes of the expert bytes local, the rest remote.
            # DRAM of a node serves its dense share + all reads of the expert pages it holds
            # (local and remote); remote reads are limited per source like `naive`.
            dram_per_node = (D + K) / nodes + E / nodes
            remote_total = E * (nodes - 1) / nodes
            per_source = remote_total / nodes
            t_local = dram_per_node / bw_node
            t_remote = per_source / src_bw
            t_mem = max(t_local, t_remote)
            # pessimistic bound: the same cores stream local and remote bytes back to back
            t_serial = ((D + K) / nodes + E / nodes / nodes) / bw_node + t_remote
            qpi_bytes = remote_total
            per_node = tot / nodes
            detail = (f"dense replicated x{nodes} (local), experts x1 interleaved: "
                      f"{(nodes - 1)}/{nodes} of {E / 1e9:.2f} GB expert bytes remote; "
                      f"overlap model (local DRAM vs remote serving, max); no-overlap bound "
                      f"{1.0 / (t_serial + barrier):.2f} t/s")
        elif pl == "expert_rows":
            # task 032: dense replicated (as repl_dense) + routed experts x1 row-sharded by node: node k holds
            # rows R_k of every expert and its threads compute exactly those -> every weight byte is read from
            # local DRAM and the split is balanced by construction (same bytes/node as `replicate`, x1 RAM).
            # Cross-node: the activation broadcasts of `replicate` plus the SwiGLU vector `down` reads on every
            # node ((N-1)/N of it remote). The nodes read in parallel over their own links, so the QPI time is
            # the per-node share; the serialized total is in the detail line.
            per_node = tot / nodes
            t_mem = per_node / bw_node
            act = swiglu_act_bytes(cost)
            base_qpi = syncs_per_layer * L * 2 * hidden * 4
            qpi_bytes = base_qpi + act * (nodes - 1)
            t_qpi_rows = (base_qpi + act * (nodes - 1) / nodes) / qpi_bw
            detail = (f"dense replicated x{nodes} + experts x1 row-sharded by node (node k: rows R_k of every "
                      f"expert), all reads local, balanced; SwiGLU {act / 1e6:.2f} MB/token, "
                      f"{act * (nodes - 1) / 1e6:.2f} MB/token cross-socket (serialized QPI bound "
                      f"{1.0 / (t_mem + barrier + qpi_bytes / qpi_bw):.2f} t/s)")
        elif pl == "dense_x1":
            # task 040 "either/or" baseline, kernel side: routed experts row-sharded (as expert_rows, local), but
            # the dense weights stay x1 in a repack buffer (SNB kernel, no replicas) on interleaved pages ->
            # (N-1)/N of the dense bytes remote. Mirror of repl_dense with dense and experts swapped: a node's
            # DRAM serves its expert rows + KV share + all reads of the dense pages it holds; remote reads are
            # limited per source like `naive`. (The other branch, placement wins with the plain fp16-LUT kernel,
            # is expert_rows with --scales lut: same bytes, the kernel moves only compute.)
            dram_per_node = (E + K) / nodes + D / nodes
            remote_total = D * (nodes - 1) / nodes
            per_source = remote_total / nodes
            t_local = dram_per_node / bw_node
            t_remote = per_source / src_bw
            t_mem = max(t_local, t_remote)
            t_serial = ((E + K) / nodes + D / nodes / nodes) / bw_node + t_remote
            act = swiglu_act_bytes(cost)
            qpi_bytes = remote_total + act * (nodes - 1)
            per_node = tot / nodes
            detail = (f"experts x1 row-sharded (local) + dense x1 repacked, interleaved: {(nodes - 1)}/{nodes} of "
                      f"{D / 1e9:.2f} GB dense bytes remote; overlap model (max); no-overlap bound "
                      f"{1.0 / (t_serial + barrier):.2f} t/s")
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
        if pl == "expert_rows":
            t_qpi = t_qpi_rows
        t_total = t_mem + barrier + (t_qpi if pl in ("replicate", "shard", "expert_rows") else 0.0)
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


# --------------------------------------------------------------------------------------
# task 055: NUMA placement of the KV cache and the single-copy tables
# --------------------------------------------------------------------------------------

KV_PLACEMENTS = ("x1", "interleave", "replicate", "kv_range")


def kv_placement(cost: Cost, target: dict, base_ms: float, skew: float = 1.0) -> list[dict]:
    """Per-token time of the KV/indexer reads + writes under each placement, and TG t/s when it replaces the
    balanced-local KV term that the TG models (v1 `expert_rows`, v2 `rows`) assume.

    x1         : the whole cache on one node (first touch by the thread that clears/loads it, today's default)
    interleave : pages interleaved over the nodes (`numactl --interleave=all`)
    replicate  : one copy per node (task 055 CPU_NUMA_KV): every read local, every write x N
    kv_range   : positions split by node, a node's threads read only its range (needs the FA/indexer split to
                 follow node ranges; sparse selections are unbalanced: `skew` = busiest node's share x N of the
                 selected rows, 1 = perfectly balanced, N = all selected rows on one node)
    base_ms    : the TG step time (ms) of the model that already counts the KV as balanced and local
    """
    N = int(target["machine"]["nodes"])
    bw = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9
    src = float(target["remote"]["bw_all_cores_serving_one_node_gbps"]) * 1e9
    hop = float(target["remote"]["bw_8thread_one_hop_gbps"]) * 1e9
    K = cost.totals["kv_bytes"]                         # KV + indexer bytes read per token
    W = cost.kv["store_bytes_per_token"]                # bytes written per token (all layers)
    cache = cost.kv["cache_bytes_at_ctx"]
    t_local = K / N / bw                                # what the TG models assume
    rows = []
    for pl in KV_PLACEMENTS:
        if pl == "x1":
            t = max(K / bw, K * (N - 1) / N / src)      # one node's DRAM / its links serve every reader
            ram = cache
            note = "all reads from one node: its DRAM and its serving links are the bottleneck"
        elif pl == "interleave":
            remote_per_reader = K / N * (N - 1) / N      # a node's threads read (N-1)/N of their share remotely
            t = max(K / N / bw, remote_per_reader / hop, K / N * (N - 1) / N / src)
            ram = cache
            note = "1/N local; remote share limited by 8-thread one-hop reads"
        elif pl == "replicate":
            t = t_local + W * (N - 1) / hop             # remote writes of the other copies, by the writing thread
            ram = cache * N
            note = f"all reads local; writes x{N} ({W * (N - 1) / 1e3:.1f} KB/token remote)"
        else:
            # the indexer scan reads every position (balanced by construction), the selected rows follow `skew`
            idx = cost.kv["index_read_bytes"] if cost.path == "sparse" else 0.0
            t = (idx / N + (K - idx) / N * skew) / bw
            ram = cache
            note = (f"reads local, busiest node {skew:.2f}x the mean (sparse selections follow recency); "
                    "needs a node-aware FA/indexer split, not bit-identical (partials merged per node)")
        ms = base_ms - t_local * 1e3 + t * 1e3
        rows.append({"placement": pl, "kv_ms": t * 1e3, "tg_ms": ms, "tps": 1e3 / ms,
                     # busiest node: x1 holds the whole cache on one node, replicate a full copy on every node
                     "ram_per_node": cache if pl in ("x1", "replicate") else cache / N,
                     "ram_total": ram, "note": note})
    return rows


def render_kv_placement(target: dict, ctxs=(8192, 131072), paths=("sparse", "dense")) -> str:
    """docs/research/kv-placement.md tables: DSV4.1 d26 and GLM-5.3 q4k, ctx 8K / 128K, sparse and dense path."""
    sync, comp = load_sync(), load_compute()
    out = ["| model | ctx | KV path | KV+index read/token | cache | placement | KV ms/token | TG t/s | KV RAM/node | note |",
           "|---|---:|---|---:|---:|---|---:|---:|---:|---|"]
    N = int(target["machine"]["nodes"])
    for key, preset in (("dsv41", "d26"), ("glm53", "q4k")):
        model = load_model(key, None)
        profile = build_profile(model, preset, {}, None, None)
        for ctx in ctxs:
            for path in paths:
                cost = compute_cost(model, profile, ctx, path)
                sb = sync_budget(sync, target, model, mode="hier")
                cp = compute_profile(cost, target, comp, "lut")
                base = tg_placement_v2(cost, target, sb, cp, replicas=1, policy="rows", samples=20_000, seed=1)
                skew = float(N)   # worst case for kv_range: every selected row on the newest node
                for r in kv_placement(cost, target, base["total_ms"], skew=skew if path == "sparse" else 1.0):
                    out.append(f"| {key} {preset} | {ctx // 1024}K | {path} | {cost.totals['kv_bytes'] / 1e6:,.1f} MB "
                               f"| {cost.kv['cache_bytes_at_ctx'] / 1e9:.2f} GB | {r['placement']} | {r['kv_ms']:.2f} "
                               f"| {r['tps']:.2f} | {r['ram_per_node'] / 1e9:.2f} GB | {r['note']} |")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# v2 configs: sync budget (item 2) and per-type compute cost (item 3)
# --------------------------------------------------------------------------------------

SYNC_JSON = CM_DIR / "sync.json"
COMPUTE_JSON = CM_DIR / "compute.json"
SCENARIOS_JSON = CM_DIR / "scenarios.json"

BARRIER_MODES = ("hier", "flat", "none")
SCALE_MODES = ("lut", "fp32")


def load_sync() -> dict:
    return json.loads(SYNC_JSON.read_text(encoding="utf-8"))


def load_compute() -> dict:
    return json.loads(COMPUTE_JSON.read_text(encoding="utf-8"))


def parse_streams(spec: str) -> tuple[int, ...]:
    """`--streams`: '' -> (), 'all' -> (1, 2, 3), '1,2,3' -> (1, 2, 3). D1: 1-3 parallel streams."""
    spec = (spec or "").strip().lower()
    if not spec:
        return ()
    if spec == "all":
        return (1, 2, 3)
    out: list[int] = []
    for part in spec.replace(" ", "").split(","):
        n = int(part)
        if n < 1:
            raise SystemExit("--streams values must be >= 1")
        out.append(n)
    return tuple(sorted(set(out)))


def load_scenarios() -> dict:
    return json.loads(SCENARIOS_JSON.read_text(encoding="utf-8"))


@dataclass
class SyncBudget:
    """Per-token barrier budget for one model under one barrier policy (sync.json)."""
    key: str
    mode: str
    threads: int
    node_barriers: int = 0
    pack_barriers: int = 0
    split_end: int = 0
    total_barriers: int = 0
    us_per_barrier: float = 0.0
    total_us: float = 0.0
    modelled: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def ms(self) -> float:
        return self.total_us * 1e-3

    def describe(self) -> str:
        if not self.modelled:
            return "(no barrier inventory for this arch)"
        return (f"{self.total_barriers:,} barriers x {self.us_per_barrier:.2f} us "
                f"({self.mode}, {self.threads} thr)")


def barrier_cost_us(sync: dict, mode: str, threads: int, target: dict) -> float:
    """Cost of one barrier. flat = threads x line handoff (one serialized hop per arrival);
    hier = the 4-socket hierarchical barrier from target.json (1.25 us)."""
    if mode == "none":
        return 0.0
    if mode == "flat":
        ns = float(sync["cost"]["flat"]["line_handoff_ns"])
        return threads * ns * 1e-3
    if mode == "hier":
        return float(target["sync"]["barrier_us"])
    raise SystemExit(f"unknown barrier mode {mode!r}; try {BARRIER_MODES}")


def sync_budget(sync: dict, target: dict, model, mode: str = "hier", threads: int | None = None,
                pack_reuse: bool = False, tiny_fusion: bool = False,
                fusion_divisor: int | None = None, counts: tuple[int, int] | None = None
                ) -> SyncBudget:
    """Barriers per token from docs/research/op-inventory.md, costed with target.json.

    Reductions available today (both are separate tasks): `pack_reuse` = task 018's shared src1
    pack (removes the pack barriers that only exist to publish a re-packed activation),
    `tiny_fusion` = dividing the whole count by `tiny_node_fusion_divisor` (op-inventory §7's
    'hierarchical + tiny-node fusion (/3 nodes)' row).
    """
    key = model.key if isinstance(model, Model) else str(model)
    n_expected = model.n_layers if isinstance(model, Model) else 0
    if threads is None:
        threads = int(sync["cost"]["flat"]["threads_default"])
    entry = sync["counts"].get(key)
    if counts is not None:
        node, pack, split, n_layers = int(counts[0]), int(counts[1]), 1, n_expected
        sources = "--sync-counts (caller supplied)"
    elif entry is None:
        return SyncBudget(key, mode, threads, modelled=False,
                          notes=[f"no barrier inventory for model key {key!r} in sync.json"])
    else:
        node = int(entry["node_barriers"])
        pack = int(entry["pack_barriers"])
        split = int(entry["split_end_barriers"])
        n_layers = int(entry["layers"])
        sources = entry["src"]
    notes: list[str] = []
    if pack_reuse:
        after = int(entry["pack_barriers_after_reuse"]) if entry else pack
        notes.append(f"src1 pack reuse (task 018): pack barriers {pack:,} -> {after:,}")
        pack = after
    total = node + pack + split
    if tiny_fusion:
        div = max(1, int(fusion_divisor or sync["options"]["tiny_node_fusion_divisor"]))
        before = total
        total = int(round(total / div))
        notes.append(f"tiny-node fusion: all barriers /{div} ({before:,} -> {total:,}), "
                     f"op-inventory §7")
    us = barrier_cost_us(sync, mode, threads, target)
    return SyncBudget(key, mode, threads, node, pack, split, total, us, total * us,
                      modelled=True, notes=notes + [sources])


def type_cycles(compute: dict, type_name: str, scales: str = "lut") -> dict:
    """cycles/32 weights + scale-LUT lookups for a ggml type, in 'lut' or 'fp32' scale mode."""
    if scales not in SCALE_MODES:
        raise SystemExit(f"unknown scale mode {scales!r}; try {SCALE_MODES}")
    t = type_name.lower()
    entry = compute["types"].get(t)
    fallback = False
    if entry is None:
        bits = type_bits(t)
        by_bits = compute["family_default"]["by_bits"]
        best = min(by_bits, key=lambda b: abs(float(b) - bits))
        entry = {
            "block": 32,
            "today": {"cycles_per_32w": float(by_bits[best]),
                      "scale_lookups_per_32w": 1.0 if bits <= 8 else 0.0},
            "repacked": {"cycles_per_32w": float(by_bits[best]),
                         "scale_lookups_per_32w": 0.0},
            "derivation": f"family default for {bits:.2f} bpw",
            "src": ["tools/costmodel/compute.json family_default"],
            "assumed": True,
        }
        fallback = True
    mode = "today" if scales == "lut" else "repacked"
    c = entry[mode]
    return {
        "type": t,
        "block": int(entry["block"]),
        "cycles_per_32w": float(c["cycles_per_32w"]),
        "scale_lookups_per_32w": float(c["scale_lookups_per_32w"]),
        "lut_cycles_per_32w": float(c["scale_lookups_per_32w"])
                              * float(compute["scale_lut"]["cycles_per_lookup"]),
        "src": entry["src"],
        "derivation": entry["derivation"],
        "assumed": bool(entry.get("assumed", True)) or fallback,
        "fallback": fallback,
    }


def compute_profile(cost: Cost, target: dict, compute: dict, scales: str = "lut") -> dict:
    """Cycles/token for the TG weight stream on SNB, per type and in total (item 3).

    Weight cycles: bytes/token x (cycles per 32 weights)/32, i.e. one pass over every weight the
    token reads. Non-weight MACs (attention core, indexer scan) are costed at the int8-realistic
    8 MAC/clk/core (target-hardware.md §4), which is also v1's compute ceiling.
    """
    clock = float(compute["machine"]["clock_ghz"])
    cores = int(target["machine"]["nodes"]) * int(compute["machine"]["cores_per_socket"])
    c_mac = float(compute["mac_cost"]["cycles_per_mac"])
    per_type: dict[str, dict] = {}
    total_cycles = 0.0
    total_lut = 0.0
    total_lookups = 0.0
    mac_cycles = 0.0
    for row in cost.rows:
        if not row["params"] and not row["macs"]:
            continue
        tc = type_cycles(compute, cost.profile.get(row["cls"], "bf16"), scales)
        w_cycles = row["params"] * tc["cycles_per_32w"] / 32.0
        extra_macs = max(0.0, row["macs"] - row["params"])
        m_cycles = extra_macs * c_mac
        lut_cycles = row["params"] * tc["lut_cycles_per_32w"] / 32.0
        lookups = row["params"] * tc["scale_lookups_per_32w"] / 32.0
        key = tc["type"]
        agg = per_type.setdefault(key, {
            "type": key, "classes": [], "block": tc["block"],
            "cycles_per_32w": tc["cycles_per_32w"],
            "scale_lookups_per_32w": tc["scale_lookups_per_32w"],
            "weights": 0.0, "cycles": 0.0, "lut_cycles": 0.0, "mac_cycles": 0.0,
            "lookups": 0.0,
            "assumed": tc["assumed"], "fallback": tc["fallback"], "src": tc["src"],
            "derivation": tc["derivation"],
        })
        if row["cls"] not in agg["classes"]:
            agg["classes"].append(row["cls"])
        agg["weights"] += row["params"]
        agg["cycles"] += w_cycles
        agg["lut_cycles"] += lut_cycles
        agg["lookups"] += lookups
        agg["mac_cycles"] += m_cycles
        total_cycles += w_cycles + m_cycles
        total_lut += lut_cycles
        total_lookups += lookups
        mac_cycles += m_cycles
    for agg in per_type.values():
        agg["share"] = (agg["cycles"] + agg["mac_cycles"]) / total_cycles if total_cycles else 0.0
    bw_core = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9 / \
        int(compute["machine"]["cores_per_socket"])
    for agg in per_type.values():
        bpw = type_bits(agg["type"]) / 8.0
        c32 = agg["cycles_per_32w"] + agg["scale_lookups_per_32w"] * \
            float(compute["scale_lut"]["cycles_per_lookup"])
        agg["weights_per_cycle"] = 32.0 / c32 if c32 else float("inf")
        agg["needed_weights_per_cycle"] = bw_core / bpw / (clock * 1e9) if bpw else 0.0
        agg["headroom"] = (agg["weights_per_cycle"] / agg["needed_weights_per_cycle"]
                          if agg["needed_weights_per_cycle"] else float("inf"))
        agg["per_core_bound"] = "compute" if agg["headroom"] < 1.0 else "memory"
    return {
        "scales": scales,
        "clock_ghz": clock,
        "cores": cores,
        "mac_cycles_per_token": mac_cycles,
        "cycles_per_token": total_cycles,
        "lut_cycles_per_token": total_lut,
        "scale_lookups_per_token": total_lookups,
        "lut_share": (total_lut / total_cycles) if total_cycles else 0.0,
        "lut_ms_per_token": total_lut / cores / (clock * 1e9) * 1e3,
        "compute_ms_per_token": total_cycles / cores / (clock * 1e9) * 1e3,
        "compute_tps": (cores * clock * 1e9 / total_cycles) if total_cycles else None,
        "types": sorted(per_type.values(), key=lambda a: -a["share"]),
    }


# --------------------------------------------------------------------------------------
# v2 placement: replicate-dense + routed experts x r, policy, sync, compute (item 4)
# --------------------------------------------------------------------------------------

def expert_union(n_experts: int, topk: int, streams: int) -> float:
    """Expected number of *distinct* routed experts one layer activates for `streams` tokens.

    Every token draws `topk` distinct experts uniformly from `n_experts`. The decode step reads the
    weights of an expert once for all of its token columns (SNB GEMV, n <= 4 columns:
    kernel-mxfp4-tg.md §3), so this - not `streams x topk` - is the routed-expert weight traffic.
    streams = 1 gives exactly `topk`; monotone in `streams`, saturating at `n_experts`.
    """
    if n_experts <= 0 or topk <= 0 or streams <= 0:
        return float(topk)
    p_miss = (n_experts - min(topk, n_experts)) / n_experts
    return n_experts * (1.0 - p_miss ** streams)


# #45 exact SNB loop cycles per distinct weight, independent of clock.
# Q6_K full two-pair GCC trace (#74; ggml/src/ggml-cpu/arch/x86/repack.cpp:6975).
BATCH4_CYCLES = {"mxfp4": 102.75/256, "q8_0": 81.25/128,
                 "q4_k": 459.25/1024, "q4_0": 112.50/256,
                 "iq4_nl": 162.75/256, "iq4_xs": 89.25/128,
                 "q6_k": 824.25/1024}


def invariant_weight_cycles(typ: str, cols: float, target: dict, compute: dict) -> float:
    """Cycles per unique weight for a small invariant batch (not per MAC).

    #45 measures n=4. Interpolate n=1..4, and repeat four-column GEMV tiles
    for n>4 (no PP GEMM on verify batches). Fractional columns estimate a
    mean expert occupancy; actual distribution/retile costs are field inputs.
    """
    if typ not in BATCH4_CYCLES:
        tc = type_cycles(compute, typ, "lut")
        return cols*(tc["cycles_per_32w"]+tc["lut_cycles_per_32w"])/32
    c1 = 1/M1_R4_TG[typ]
    c4 = BATCH4_CYCLES[typ]
    def integral(n):
        q,r=divmod(n,4)
        return q*c4 + (c1 + (r-1)*(c4-c1)/3 if r else 0)
    lo = math.floor(cols)
    return integral(lo) + (cols-lo)*(integral(lo+1)-integral(lo))


def invariant_batch_roofline(cost: Cost, target: dict, n: int, union: float,
                              expert_node: float, kv_copies: int) -> dict:
    """Sum per-op max(memory, compute) for one small batch. Idealized historical placement.

    `expert_node` is the expected busiest node's expert count and `union` is
    total distinct experts; their ratio also sets the compute load. Independent
    streams read KV n times, same-sequence verify can reuse KV across queries.
    """
    nodes=target["machine"]["nodes"]
    clock=target["machine"]["clock_ghz_all_core"]*1e9
    C=nodes*target["machine"]["cores_per_socket"]*clock
    bw=target["memory"]["bw_local_per_socket_gbps"]*1e9*nodes
    compute=load_compute()
    ops=[]
    for row in cost.rows:
        typ=cost.profile.get(row["cls"],"bf16")
        key=row["key"]
        if key=="experts" and union:
            distinct=row["params"]*union/cost.model.topk
            # slowest node expresses load in equivalent all-node weights
            distinct*=expert_node*nodes/union
            b=distinct*type_bits(typ)/8
            cols=n*cost.model.topk/union
            cyc=distinct*invariant_weight_cycles(typ,cols,target,compute)
        elif row["params"]:
            b=row["bytes"]
            cyc=row["params"]*invariant_weight_cycles(typ,n,target,compute)
        else:
            b=row["bytes"]*kv_copies
            # Preserve actual indexer 32-head dot cost and FA rate for Q8 cache.
            macs=row["macs"]
            rate=8.0
            if key=="indexer_scan" and cost.model.extra.get("cfg"):
                macs*=cost.model.extra["cfg"].get("index_n_heads",32)
                rate=INDEXER_TG_RATE
            elif key=="attn_core":
                rate=5.0
            cyc=n*macs/rate
        a,btime=cyc/C,b/bw
        ops.append(dict(key=key,t_comp=a,t_mem=btime,t=max(a,btime)))
    random=cost.totals["random_bytes"]*n/bw
    return dict(t=sum(o["t"] for o in ops)+random,t_comp=sum(o["t_comp"] for o in ops),
                t_mem=sum(o["t_mem"] for o in ops)+random,components=ops)


def tg_placement_v2(cost: Cost, target: dict, sync: SyncBudget | None, comp: dict | None,
                    replicas: int = 1, policy: str = "owner", prior: str = "uniform",
                    zipf: float = 1.0, samples: int = 100_000, seed: int = 1,
                    ram_budget_bytes: float | None = None, streams: int = 1,
                    use_batch_roofline: bool = False) -> dict:
    """TG for 'every node holds the dense weights (row-split) + each expert on `replicas`
    nodes', with the routing policy, the per-token sync budget and the per-type compute cost.

    Token time = slowest node's local DRAM time + cross-socket activation time + sync time; the
    barrier is a hard serialization point (task 021 spec: 'no overlap across a barrier'), so the
    sync term is ADDED, not max()'d. Compute is compared against that total, not against memory
    alone, so a row can be sync-bound, memory-bound or compute-bound.

    `streams` = tokens of different sequences decoded in ONE ubatch (task 036, D1: 1-3 parallel
    streams). Such a step reads the dense weights once, the KV/indexer/random bytes once per
    stream, and the routed experts once per *distinct* active expert (expert_union). FLOPs scale
    with `streams` (every token column runs its own dot products), so compute cost grows by task 065 invariant-GEMV per-op rates while memory time improves. A single-stream
    historical placement row remains available; the stream grid uses the same per-op roof for n=1.
    """
    nodes = int(target["machine"]["nodes"])
    bw_node = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9
    qpi_bw = float(target["remote"]["bw_8thread_one_hop_gbps"]) * 1e9
    hidden = cost.model.hidden
    L = cost.model.n_layers
    B = cost.totals["weight_bytes"] + cost.totals["random_bytes"]
    K = cost.totals["kv_bytes"]
    R = cost.totals["random_bytes"]
    E = cost.totals["expert_bytes"]
    D = B - E
    topk = cost.model.topk or 1
    per_expert = E / topk
    if policy == "rows":
        # task 032: experts x1 row-sharded by node - every node computes 1/N of the rows of every active
        # expert from local DRAM: E[max] = topk / N exactly, no routing, no imbalance
        if replicas != 1:
            raise SystemExit("routing 'rows' (experts row-sharded by node) is an x1 placement: replicas must be 1")
        est = LoadEstimate(topk / nodes, method="divisible")
    else:
        est = max_load_per_layer(cost.model.n_experts or topk, topk, nodes, replicas, policy,
                                 prior, zipf, samples, seed)
    # task 036: with `streams` tokens in one decode step only the *distinct* active experts are read.
    # streams = 1 keeps E[max] exactly as computed; for streams > 1 the per-node count is the union
    # spread evenly with the one-token imbalance factor held constant, i.e. it deliberately does NOT
    # claim the better balance that more draws per step would give. Row-sharded experts (032) have no
    # imbalance: every node reads 1/N of the rows of each distinct active expert.
    n_uniq = expert_union(cost.model.n_experts or topk, topk, streams) if topk else 0.0
    if streams == 1:
        e_load = est.mean
    elif policy == "rows":
        e_load = n_uniq / nodes
    else:
        e_load = n_uniq / nodes * (est.mean * nodes / topk)
    per_node = (D + streams * K + (streams-1)*R) / nodes + e_load * per_expert
    qpi_bytes = streams * ((2 * L * 2 * hidden * 4) + L * nodes * hidden * 4)
    t_mem = per_node / bw_node
    t_qpi = qpi_bytes / qpi_bw
    if policy == "rows":
        # no expert all-reduce (each node's rows are complete outputs); instead `down` reads the SwiGLU vector
        # on every node, (N-1)/N of it remote, in parallel over the nodes' links (see swiglu_act_bytes)
        act = swiglu_act_bytes(cost)
        qpi_bytes = streams * ((2 * L * 2 * hidden * 4) + act * (nodes - 1))
        t_qpi = streams * ((2 * L * 2 * hidden * 4) + act * (nodes - 1) / nodes) / qpi_bw
    t_sync = (sync.ms / 1e3) if (sync is not None and sync.modelled) else 0.0
    t_total = t_mem + t_qpi + t_sync
    batch_roof = None
    if (streams > 1 or use_batch_roofline) and comp:
        batch_roof = invariant_batch_roofline(cost,target,streams,n_uniq,e_load,streams)
        t_total = batch_roof["t"] + t_qpi + t_sync
    # FLOPs grow with the number of token columns, so the *step* compute time grows and the
    # aggregate compute ceiling is the one-token one (a step of `streams` tokens does the work of
    # `streams` tokens; only the bytes are amortized).
    compute_tps = (streams/batch_roof["t_comp"] if batch_roof and batch_roof["t_comp"] else (comp["compute_tps"] if comp else None))
    tps_step = 1.0 / t_total if t_total else float("inf")
    tps_agg = streams * tps_step
    if compute_tps and batch_roof is None:
        tps_step = min(tps_step, compute_tps / streams)
        tps_agg = min(tps_agg, compute_tps)
    tps = tps_agg
    bound = "memory"
    if batch_roof is not None and batch_roof["t"] > batch_roof["t_mem"]:
        bound = "mixed compute/memory"
    elif compute_tps and compute_tps / streams < 1.0 / t_total:
        bound = "compute"
    elif t_sync > t_mem:
        bound = "sync"

    cls_store = cost.ram["store_params_by_class"]
    expert_store = cls_store.get("experts", 0.0) * type_bits(cost.profile.get("experts", "bf16")) / 8
    model_bytes = cost.ram["model_bytes"]
    table = cost.ram["engram_table_bytes"]
    dense_store = model_bytes - table - expert_store
    kv_store = cost.ram["kv_bytes_at_ctx"]
    budget = ram_budget_bytes if ram_budget_bytes is not None else \
        float(target["ram"]["total_gb"]) * GB * float(target["ram"]["usable_frac"]) / nodes
    ram_per_node = (dense_store + replicas * expert_store / nodes + table / nodes
                    + kv_store / nodes)
    return {
        "placement": "expert-rows" if policy == "rows" else "repl-dense",
        "batch_roofline": batch_roof,
        "streams": streams,
        "expert_replicas": replicas,
        "routing": policy,
        "prior": prior if prior == "uniform" else f"zipf s={zipf:g}",
        "e_max_per_layer": est.mean,
        "experts_per_layer": n_uniq,
        "e_max_ci": est.ci95,
        "e_max_method": est.describe(),
        "bytes_per_node": per_node,
        "bytes_dense_per_node": (D + streams * K + (streams-1)*R) / nodes,
        "bytes_experts_per_node": e_load * per_expert,
        "qpi_bytes_per_token": qpi_bytes,
        "sync_ms": t_sync * 1e3,
        "sync_modelled": bool(sync is not None and sync.modelled),
        "memory_ms": t_mem * 1e3,
        "memory_tps": 1.0 / (t_mem + t_qpi) if (t_mem + t_qpi) else None,
        "total_ms": t_total * 1e3,
        "compute_tps": compute_tps,
        "tg_tps": tps,
        "tps_step": tps_step,
        "tps_per_stream": tps_agg / streams if streams else None,
        "bound": bound,
        "ram_per_node_bytes": ram_per_node,
        "ram_total_bytes": ram_per_node * nodes,
        "ram_budget_bytes": budget,
        "ram_fits": ram_per_node <= budget,
        "dense_store_bytes": dense_store,
        "expert_store_bytes": expert_store,
        "engram_table_bytes": table,
        "kv_store_bytes": kv_store,
        "notes": [],
    }


def scenario_table(spec: dict, target: dict, sync: dict, comp: dict, *,
                   models: list[tuple[str, str]] | None = None, ctxs: list[int] | None = None,
                   replicas: list[int] | None = None, routing: list[str] | None = None,
                   barriers: list[str] | None = None, scales: list[str] | None = None,
                   samples: int | None = None, seed: int | None = None) -> list[dict]:
    """The item-4 grid: {repl-dense + experts r} x routing x barrier x scales, per model+ctx.

    Cheap to run because (a) the per-model cost objects are built once, (b) E[max] is exact for
    uniform+owner and memoised for every Monte-Carlo call, (c) nothing is simulated per row.
    """
    opts = spec.get("options", {})
    samples = int(samples if samples is not None else opts.get("mc_samples", 100_000))
    seed = int(seed if seed is not None else opts.get("seed", 1))
    models = models or [(m["key"], m["profile"]) for m in spec["models"]]
    ctxs = ctxs or [int(c) for c in spec["ctx"]]
    replicas = replicas or [int(r) for r in spec["replicas"]]
    routing = routing or list(spec["routing"])
    barriers = barriers or list(spec["barrier"])
    scales = scales or list(spec["scales"])
    rows: list[dict] = []
    for key, preset in models:
        model = load_model(key, None, None)
        profile = build_profile(model, preset, {}, None, None)
        for ctx in ctxs:
            kv_path = "sparse" if model.kv.kind != "dense" else "dense"
            cost = compute_cost(model, profile, ctx, kv_path)
            cost.profile_name = preset
            for r in replicas:
                for pol in routing:
                    if pol == "rows" and r != 1:
                        continue  # row-sharded experts are an x1 placement
                    base = None
                    for bar in barriers:
                        for sc in scales:
                            sb = sync_budget(sync, target, model, mode=bar,
                                             threads=int(opts.get("threads", 32)),
                                             pack_reuse=bool(opts.get("src1_pack_reuse")),
                                             tiny_fusion=bool(opts.get("tiny_node_fusion")))
                            cp = compute_profile(cost, target, comp, sc)
                            row = tg_placement_v2(cost, target, sb, cp, replicas=r, policy=pol,
                                                  prior=opts.get("prior", "uniform"),
                                                  samples=samples, seed=seed)
                            row.update({"model": model.key, "profile": preset, "ctx": ctx,
                                        "barrier": bar, "scales": sc})
                            if base is None:
                                base = row
                            rows.append(row)
    # mark the recommendation per (model, profile, ctx): fastest total time that fits RAM
    by_group: dict[tuple, list[dict]] = {}
    for row in rows:
        by_group.setdefault((row["model"], row["profile"], row["ctx"]), []).append(row)
    for group in by_group.values():
        fitting = [r for r in group if r["ram_fits"]]
        if not fitting:
            continue
        # fastest total time; ties (they happen when the fp16-LUT vs fp32 scale axis does not
        # move the memory-bound TG) go to fewer replicas, then the repacked kernel and the
        # hierarchical barrier, i.e. to the configuration the plan actually intends to build.
        best = min(fitting, key=lambda r: (round(r["total_ms"], 3), r["expert_replicas"],
                                           r["routing"] != "least-loaded",
                                           r["scales"] != "fp32", r["barrier"] != "hier"))
        best["recommended"] = True
    return rows


def render_scenarios(rows: list[dict], target: dict) -> str:
    """Markdown for the item-4 grid: one row per (model, ctx, r, routing), 4 TG columns."""
    out: list[str] = []
    w = out.append
    w("## Scenario table (task 021 item 4)")
    w("")
    w("TG t/s for {replicate dense + routed experts x r} x {owner, least-loaded, rows (x1 row-sharded "
      "by node, task 032)} x "
      "{flat barrier, hierarchical barrier} x {fp16-scale LUT, fp32 repacked scales}. "
      "`bound` is from the hier+fp32 column (best kernel); `sync` is the flat-barrier share "
      "of the token. `*` = fastest configuration whose RAM/node fits (see scenarios.json for "
      "the rule). Nothing here is measured (D30).")
    w("")
    combos = [(b, s) for b in ("flat", "hier") for s in ("lut", "fp32")]
    by_group: dict[tuple, list[dict]] = {}
    for row in rows:
        by_group.setdefault((row["model"], row["ctx"]), []).append(row)
    for (model, ctx), group in by_group.items():
        prof = group[0].get("profile", "")
        w(f"### {model} - profile `{prof}` - ctx {ctx:,}")
        w("")
        head = "| r | routing | E[max] | RAM/node | fits | bytes/node | mem t/s | "
        head += " | ".join(f"{b}+{s}" for b, s in combos) + " | sync | bound |"
        w(head)
        w("|---:|---|---:|---:|:--:|---:|---:|" + "---:|" * (len(combos) + 2))
        first = group[0]
        seen: dict[tuple, dict] = {}
        for row in group:
            seen[(row["expert_replicas"], row["routing"], row["barrier"], row["scales"])] = row
        lookup = seen
        rvals = sorted({r["expert_replicas"] for r in group})
        pols = [p for p in ("owner", "least-loaded", "rows") if any(r["routing"] == p for r in group)]
        for r in rvals:
            for pol in pols:
                ref = lookup.get((r, pol, "hier", "fp32")) or lookup.get((r, pol, "flat", "lut"))
                if ref is None:
                    continue
                cells = []
                for b, s in combos:
                    row = lookup.get((r, pol, b, s))
                    cells.append(f"{row['tg_tps']:.2f}" if row else "-")
                flat = lookup.get((r, pol, "flat", "fp32"))
                sync_pct = ((flat["sync_ms"] / flat["total_ms"] * 100) if flat else 0.0)
                mark = "*" if any(lookup.get((r, pol, b, s), {}).get("recommended")
                                  for b, s in combos) else ""
                w(f"| {r}{mark} | {pol} | {ref['e_max_per_layer']:.2f} | "
                  f"{ref['ram_per_node_bytes'] / GB:,.0f} GB | "
                  f"{'yes' if ref['ram_fits'] else 'NO'} | "
                  f"{fmt_bytes(ref['bytes_per_node'])} | {ref['memory_tps']:.2f} | "
                  + " | ".join(cells)
                  + f" | {sync_pct:.0f} % | {ref['bound']} |")
        w("")
        lut_row = next((r for r in group if r["scales"] == "lut"), first)
        fp32_row = next((r for r in group if r["scales"] == "fp32"), first)
        ceil_lut = lut_row["compute_tps"] or 0.0
        ceil_fp32 = fp32_row["compute_tps"] or 0.0
        w(f"- compute ceiling (32 cores, 2.9 GHz): {ceil_lut:.1f} t/s with fp16-scale LUTs, "
          f"{ceil_fp32:.1f} t/s after the D4 repack with fp32 scales. The scales axis moves "
          f"compute only, so the lut/fp32 columns differ only when compute binds.")
        fits_note = []
        if first["engram_table_bytes"]:
            fits_note.append(f"Engram table {first['engram_table_bytes'] / GB:,.0f} GB stored once "
                             f"(sharded {first['engram_table_bytes'] / GB / target['machine']['nodes']:,.0f} "
                             f"GB/node); a x4 copy would not fit")
        if any(not r["ram_fits"] for r in group):
            fits_note.append("NO = RAM/node exceeds "
                             f"{first['ram_budget_bytes'] / GB:,.0f} GB (1 TB x 95 % / 4, D20)")
        for n in fits_note:
            w(f"- {n}")
        for row in group:
            if row.get("recommended"):
                w(f"- **RECOMMENDED**: experts x{row['expert_replicas']}, "
                  f"{'row-sharded by node' if row['routing'] == 'rows' else row['routing']}, "
                  f"{row['barrier']} barrier, {row['scales']} scales -> "
                  f"**{row['tg_tps']:.2f} TG t/s**, {row['total_ms']:.1f} ms/token, "
                  f"{row['ram_per_node_bytes'] / GB:,.0f} GB RAM/node, bound {row['bound']}")
        w("")
    return "\n".join(out)


# --------------------------------------------------------------------------------------
# Speculative decoding (task 031): verification batch + drafter -> t/s
# --------------------------------------------------------------------------------------

SPEC_METHODS = ("auto", "dspark", "mtp", "ngram")


def expected_union(n_experts: int, topk: int, n_tokens: float) -> float:
    """E[# distinct experts] of one layer when n_tokens tokens each pick topk distinct experts,
    uniformly and independently of each other (an upper bound: adjacent tokens of real text share
    experts more often than chance, which only makes the verify batch cheaper)."""
    if n_tokens <= 0 or n_experts <= 0:
        return 0.0
    return n_experts * (1.0 - (1.0 - topk / n_experts) ** n_tokens)


def union_max_load(n_experts: int, topk: int, n_tokens: float, nodes: int, replicas: int,
                   policy: str, samples: int, seed: int, reuse: float = 0.0) -> tuple[float, float]:
    """(E[distinct experts], E[max node load]) for the expert union of a verification batch.

    `reuse` in [0, 1] blends independent routing (0) with fully shared experts (1):
    union = reuse * topk + (1 - reuse) * expected_union(...) - a sensitivity knob for the
    token-to-token expert locality of real text, which is not known for these models (measure it
    with the field kit). The union size is random; this is the mean-field version: E[max] at the
    two integer union sizes around E[union], linearly interpolated (n_tokens = 1 -> exactly the
    batch-1 value)."""
    u = reuse * topk + (1.0 - reuse) * expected_union(n_experts, topk, n_tokens)
    if policy == "rows":
        if replicas != 1:
            raise SystemExit("rows routing requires one expert copy")
        return u, u/nodes
    lo = max(1, min(n_experts, int(math.floor(u + 1e-9))))
    frac = u - lo
    e_lo = max_load_per_layer(n_experts, lo, nodes, replicas, policy, "uniform", 1.0,
                              samples, seed).mean
    if frac <= 1e-9 or lo >= n_experts:
        return u, e_lo
    e_hi = max_load_per_layer(n_experts, lo + 1, nodes, replicas, policy, "uniform", 1.0,
                              samples, seed).mean
    return u, e_lo * (1.0 - frac) + e_hi * frac


def expected_tokens_per_step(n_draft: int, alpha: float) -> float:
    """E[tokens emitted per verify step] with draft length n_draft and per-position acceptance
    alpha (i.i.d.; the first rejected draft ends the step, the target's own token always counts):
    1 + a + a^2 + ... + a^d."""
    if n_draft <= 0:
        return 1.0
    if alpha >= 1.0:
        return float(n_draft + 1)
    return (1.0 - alpha ** (n_draft + 1)) / (1.0 - alpha)


def _per_layer(model: Model, key: str, layers: int) -> float:
    c = model.comp(key)
    return (c.params / layers) if (c is not None and layers) else 0.0


def spec_verify_step(cost: Cost, target: dict, sync: SyncBudget | None, comp: dict | None,
                     n: int, replicas: int, policy: str, samples: int, seed: int,
                     reuse: float = 0.0) -> dict:
    """One target forward over a verification batch of n = 1 + n_draft tokens.

    Same per-node accounting as tg_placement_v2 (dense row-split over the nodes, routed experts
    on `replicas` nodes with `policy`), with the batch terms:
      * dense weights + head: read ONCE per step - the SNB GEMV paths read a weight once for all
        n columns (MXFP4 R4: 1 call for n <= 4, 4-column chunks over L2 row tiles above; Q8_0 /
        K-quant vec_dot: 16x16 row/column tiles from L1/L2 - and since task 031 no small batch
        leaves those paths, GGML_CPU_BATCH_INVARIANT_N);
      * routed experts: the union of the n tokens' top-k per layer (expected_union), placed with
        the same E[max node load] machinery;
      * KV / indexer-scan bytes: once per step. Both kernels split the KV rows of a layer over
        the threads and loop the n queries over the same per-thread slice (FA; the fused
        lightning indexer, ops.cpp), and a slice (GLM-5.3 at 128K: 16 MB index K per full layer
        / 32 threads = 0.5 MB; selected latents 2048 x 576 B = 1.2 MB per layer) stays in the
        2.5 MB/core L3 share between the queries. Engram rows (random, per token): n x;
      * cross-socket activation exchange: n x;
      * barriers: once per step (one graph, the barrier count does not depend on n);
      * compute: per-op invariant GEMV rates from task 065 for every n, summed competing rooflines.
    """
    nodes = int(target["machine"]["nodes"])
    bw_node = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9
    qpi_bw = float(target["remote"]["bw_8thread_one_hop_gbps"]) * 1e9
    model = cost.model
    L = model.n_layers
    R = cost.totals["random_bytes"]
    E = cost.totals["expert_bytes"]
    D = cost.totals["weight_bytes"] - E
    K = cost.totals["kv_bytes"]
    topk = model.topk or 1
    per_expert = E / topk
    u, emax = union_max_load(model.n_experts or topk, topk, n, nodes, replicas, policy,
                             samples, seed, reuse)
    per_node = (D + K + n * R) / nodes + emax * per_expert
    qpi_bytes = n * ((2 * L * 2 * model.hidden * 4) + L * nodes * model.hidden * 4)
    t_mem = per_node / bw_node
    t_qpi = qpi_bytes / qpi_bw
    if policy == "rows":
        t_qpi = n*(2*L*2*model.hidden*4 + swiglu_act_bytes(cost)*(nodes-1)/nodes)/qpi_bw
    t_sync = (sync.ms / 1e3) if (sync is not None and sync.modelled) else 0.0
    t_comp = n / comp["compute_tps"] if (comp and comp.get("compute_tps")) else 0.0
    roof = None
    if comp:
        roof = invariant_batch_roofline(cost,target,n,u,emax,1)
        t_comp = roof["t_comp"]
        t = roof["t"] + t_qpi + t_sync
    else:
        t = max(t_mem + t_qpi + t_sync, t_comp)
    return {"batch_roofline": roof, "n": n, "union_experts": u, "e_max": emax, "bytes_per_node": per_node,
            "bytes_total": D + K + n * R + u * per_expert,
            "t_mem": t_mem, "t_qpi": t_qpi, "t_sync": t_sync, "t_comp": t_comp, "t": t,
            "bound": "mixed compute/memory" if roof is not None and roof["t"] > roof["t_mem"] else ("compute" if t_comp > t_mem + t_qpi + t_sync else "memory+sync")}


def spec_draft_step(cost: Cost, target: dict, sync: SyncBudget | None, comp: dict | None,
                    method: str, n_draft: int, accepted: float, replicas: int, policy: str,
                    samples: int, seed: int, reuse: float = 0.0) -> dict:
    """Drafter work per verify step (bytes, time). Weights at the target profile's types.

    dspark (DSV4.1): one forward over a block of n_draft + 1 positions through `stages` full DSV4
      blocks (attention + shared expert + top-3 of 128 MXFP4 experts each + router + mHC), the
      target's LM head on every block position (shared tensor, read once), the Markov head
      (markov_w2 [rank x vocab], one GEMV per chained block position, 33 MB at Q8_0 - re-read per
      position, it does not fit L3), plus the fc injection of the accepted target features. The
      drafter is small (7.98 GB at Q8_0 + MXFP4), so it is modelled fully replicated (x4) and
      row-split like the dense target weights.
    mtp (GLM-5.3): n_draft sequential passes through the NextN block (a full MoE decoder layer +
      eh_proj) and the shared LM head; the first pass also catches up the accepted tokens
      (1 + accepted columns, weights read once). NextN experts live with the target experts
      (`replicas`, `policy`).
    ngram: no model work (CPU hash lookups).
    """
    zero = {"bytes_total": 0.0, "bytes_per_node": 0.0, "t": 0.0, "t_mem": 0.0, "t_sync": 0.0,
            "t_qpi": 0.0, "t_comp": 0.0, "passes": 0}
    if method == "ngram" or n_draft <= 0:
        return zero
    nodes = int(target["machine"]["nodes"])
    bw_node = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9
    qpi_bw = float(target["remote"]["bw_8thread_one_hop_gbps"]) * 1e9
    model = cost.model
    sp = model.extra.get("spec", {})
    h, vocab, L = model.hidden, model.vocab, model.n_layers
    bits = cost.bits
    head = model.vocab * h * bits("head") / 8
    t_sync_layer = ((sync.ms / 1e3) / L) if (sync is not None and sync.modelled) else 0.0
    qpi_layer_col = (2 * 2 * h * 4) + nodes * h * 4

    cc = load_compute()
    C = nodes*target["machine"]["cores_per_socket"]*target["machine"]["clock_ghz_all_core"]*1e9
    def wop(cls, params, cols):
        typ=cost.profile.get(cls,"bf16")
        return (params*bits(cls)/8,params*invariant_weight_cycles(typ,cols,target,cc))

    def pass_time(dense_bytes: float, expert_bytes_node: float, layers: float, cols: float,
                  ops: list[tuple[float,float]]) -> tuple[float, float, float, float, float, float]:
        per_node = dense_bytes / nodes + expert_bytes_node
        t_mem = per_node / bw_node
        t_qpi = cols * layers * qpi_layer_col / qpi_bw
        t_sync = layers * t_sync_layer
        t_comp = sum(cyc/C for _,cyc in ops)
        t_ops = sum(max(b/(nodes*bw_node),cyc/C) for b,cyc in ops)
        return per_node, t_mem, t_qpi, t_sync, t_ops+t_qpi+t_sync, t_comp

    if method == "dspark":
        st = int(sp.get("stages") or 3)
        de, dk = int(sp.get("n_experts") or 128), int(sp.get("topk") or 3)
        expert = 3 * int(sp.get("moe_inter") or 2304) * h
        rank = int(sp.get("markov_rank") or 256)
        ntl = int(sp.get("n_target_layers") or 3)
        cols = n_draft + 1
        attn_l = _per_layer(model, "attn", L)
        shared_l = _per_layer(model, "shared", L)
        mhc_l = _per_layer(model, "mhc", L)
        dense = (st * (attn_l * bits("attn") + shared_l * bits("shared") + de * h * bits("gate")
                       + mhc_l * bits("mhc"))
                 + ntl * h * h * bits("attn")            # fc over the injected target features
                 + cols * rank * vocab * bits("attn")) / 8 + head  # markov_w2 per position + head
        u = reuse * dk + (1.0 - reuse) * expected_union(de, dk, cols)
        ex_total = st * u * expert * bits("experts") / 8
        ex_node = ex_total / nodes                      # x4 replicated: least-loaded splits evenly
        ops=[wop("attn",st*attn_l+ntl*h*h,cols),wop("shared",st*shared_l,cols),
             wop("gate",st*de*h,cols),wop("mhc",st*mhc_l,cols),
             wop("attn",cols*rank*vocab,1),wop("head",vocab*h,cols),
             wop("experts",st*u*expert,cols*dk/u)]
        per_node, t_mem, t_qpi, t_sync, t, t_comp = pass_time(dense, ex_node, st + 1, cols, ops)
        return {"bytes_total": dense + ex_total, "bytes_per_node": per_node, "t": t,
                "t_mem": t_mem, "t_qpi": t_qpi, "t_sync": t_sync, "passes": 1,
                "t_comp": t_comp}
    if method == "mtp":
        topk = model.topk or 1
        moe_l = model.n_moe_layers or L
        attn_l = _per_layer(model, "attn", L)
        shared_l = _per_layer(model, "shared", moe_l)
        gate_l = _per_layer(model, "gate", moe_l)
        expert = (cost.totals["expert_bytes"] / topk) / moe_l          # bytes of one expert
        dense_layer = (attn_l * bits("attn") + shared_l * bits("shared") + gate_l * bits("gate")
                       + 2 * h * h * bits("attn")) / 8                  # + eh_proj [2h, h]
        # Current NextN uses dense MLA (src/models/glm-dsa.cpp:506,572,668).
        # Charge one layer per pass, sharing a KV read across catch-up queries.
        # Use the serial query decode proxy for compute in this small batch.
        fa_bytes = fa_cycles = 0.0
        if model.kv.kind == "mla_dsa" and cost.profile["kv"] == "q8_0":
            rows = 256 * math.ceil(cost.ctx / 256)
            cfg = model.extra["cfg"]
            width = model.kv.latent_dim
            cores = nodes * target["machine"]["cores_per_socket"]
            grid = decode_fa_grid(cfg["num_attention_heads"], width, cfg["kv_lora_rank"],
                                  cores, cores, [(rows, rows)], False, load_prefill()["attention"]["old"])
            fa_bytes = rows * width * bits("kv") / 8
            fa_cycles = cores * (grid["walk_core_cycles"] + grid["merge_core_cycles"])
        tot = dict(zero)
        for i in range(n_draft):
            cols = (1.0 + accepted) if i == 0 else 1.0
            u, emax = union_max_load(model.n_experts or topk, topk, cols, nodes, replicas,
                                     policy, samples, seed, reuse)
            dense = dense_layer + head + fa_bytes
            ex_params=emax*nodes*expert/(bits("experts")/8)
            ops=[wop("attn",attn_l+2*h*h,cols),wop("shared",shared_l,cols),
                 wop("gate",gate_l,cols),wop("head",vocab*h,1),
                 wop("experts",ex_params,cols*topk/u), (fa_bytes, cols * fa_cycles)]
            per_node, t_mem, t_qpi, t_sync, t, t_comp = pass_time(dense, emax * expert, 2, cols, ops)
            tot["bytes_total"] += dense + u * expert
            tot["bytes_per_node"] += per_node
            for k_, v_ in (("t", t), ("t_mem", t_mem), ("t_qpi", t_qpi), ("t_sync", t_sync), ("t_comp",t_comp)):
                tot[k_] += v_
            tot["passes"] += 1
            tot["dense_fa_ms"] = tot.get("dense_fa_ms", 0.0) + 1000 * max(fa_bytes / (nodes * bw_node), cols * fa_cycles / C)
        return tot
    raise SystemExit(f"unknown spec method {method!r}; try {SPEC_METHODS}")


def spec_tg(cost: Cost, target: dict, sync: SyncBudget | None, comp: dict | None,
            method: str, n_draft: int, alpha: float, replicas: int = 2,
            policy: str = "least-loaded", samples: int = 20_000, seed: int = 1,
            reuse: float = 0.0) -> dict:
    """t/s of speculative decoding = E[tokens/step] / (verify(1 + n_draft) + draft)."""
    if method == "auto":
        method = cost.model.extra.get("spec", {}).get("method", "ngram")
    acc_tokens = expected_tokens_per_step(n_draft, alpha)
    ver = spec_verify_step(cost, target, sync, comp, 1 + n_draft, replicas, policy, samples, seed,
                           reuse)
    dra = spec_draft_step(cost, target, sync, comp, method, n_draft, acc_tokens - 1.0,
                          replicas, policy, samples, seed, reuse)
    base = spec_verify_step(cost, target, sync, comp, 1, replicas, policy, samples, seed)
    t_step = ver["t"] + dra["t"]
    tps = acc_tokens / t_step
    return {"method": method, "n_draft": n_draft, "alpha": alpha, "expert_reuse": reuse,
            "tokens_per_step": acc_tokens, "verify": ver, "draft": dra,
            "t_step_ms": t_step * 1e3, "tps": tps, "base_tps": 1.0 / base["t"],
            "speedup": tps * base["t"],
            "bytes_per_token": (ver["bytes_total"] + dra["bytes_total"]) / acc_tokens,
            "base_bytes_per_token": base["bytes_total"]}


def spec_break_even(cost: Cost, target: dict, sync, comp, method: str, n_draft: int,
                    replicas: int, policy: str, samples: int, seed: int,
                    reuse: float = 0.0) -> float | None:
    """Smallest per-position acceptance at which speculation is not slower than batch-1."""
    lo, hi = 0.0, 1.0
    f = lambda a: spec_tg(cost, target, sync, comp, method, n_draft, a, replicas, policy,  # noqa: E731
                          samples, seed, reuse)["speedup"] - 1.0
    if f(hi) < 0:
        return None
    if f(lo) >= 0:
        return 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if f(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return hi


def _recommended_setup(model_key: str, preset: str, ctx: int, target: dict):
    """The historical all-local placement comparison, using runtime Q8 KV."""
    model = load_model(model_key, None, None)
    profile = build_profile(model, preset, {}, "q8_0", None)
    kv_path = "sparse" if model.kv.kind != "dense" else "dense"
    cost = compute_cost(model, profile, ctx, kv_path)
    cost.profile_name = preset
    sync = sync_budget(load_sync(), target, model, mode="hier")
    comp = compute_profile(cost, target, load_compute(), "fp32")
    return cost, sync, comp


SPEC_GRID = (
    # (model, profile, method, n_draft list, acceptance list)
    ("dsv41", "d26", "dspark", (1, 2, 3, 4, 5), (0.5, 0.7, 0.85)),
    ("glm53", "q4k", "mtp", (1, 2, 3, 4), (0.5, 0.7, 0.85, 0.98)),
    ("dsv41", "d26", "ngram", (2, 4, 8), (0.3, 0.5, 0.7)),
)


def spec_op_ratios(compute: dict, target: dict, scales: str = "lut", n_max: int = 5) -> list[dict]:
    """Per-op cost(n)/cost(1) on one SNB core for the verification batch, n = 1..n_max.

    Weight-streaming ops: time(n) = max(memory, n x compute) per 32 weights, memory = the
    per-core DRAM share (30 GB/s/socket / 8 cores), compute = compute.json cycles/32 w per column
    (MXFP4 R4: the uiCA per-call numbers of kernel-mxfp4-tg.md §4, 4-column calls + remainder).
    """
    clock = float(compute["machine"]["clock_ghz"]) * 1e9
    bpc = float(target["memory"]["bw_local_per_socket_gbps"]) * 1e9 / \
        int(compute["machine"]["cores_per_socket"]) / clock          # bytes/cycle/core
    # MXFP4 R4 SNB kernel, uiCA cycles per 256 weights for a call with 1..4 columns (§4 table)
    mx = {1: 33.20, 2: 54.00, 3: 78.25, 4: 103.00}

    def mx_cycles(n: int) -> float:
        c, left = 0.0, n
        while left > 0:
            k = min(4, left)
            c += mx[k]
            left -= k
        return c / 8.0                                             # per 32 weights

    rows = []

    def add(op: str, typ: str, ncols_fn, note: str, cyc_fn=None) -> None:
        bits = type_bits(typ)
        mem = 32 * bits / 8 / bpc
        tc = type_cycles(compute, typ, scales)
        c1 = tc["cycles_per_32w"] + tc["lut_cycles_per_32w"]
        r = {"op": op, "type": typ, "mem_cyc_32w": mem, "note": note, "ratios": []}
        if typ in BATCH4_CYCLES:
            cyc_fn = lambda cols: 32*invariant_weight_cycles(typ,cols,target,compute)
        base = max(mem, cyc_fn(1) if cyc_fn else c1)
        for n in range(1, n_max + 1):
            cols = ncols_fn(n)
            comp_c = cyc_fn(cols) if cyc_fn else cols * c1
            r["ratios"].append(max(mem, comp_c) / base)
        rows.append(r)

    ident = lambda n: n  # noqa: E731
    add("dense GEMV (attn, shared expert, head, indexer wq_b) - R4", "q8_0", ident,
        "weights once from DRAM, task 065 invariant R4 cycles")
    add("routed experts, 1 column per expert (typical)", "mxfp4", lambda n: 1,
        "tokens rarely share an expert: bytes scale with the expert union, see the MoE row",
        cyc_fn=lambda c: mx_cycles(c))
    add("MXFP4 R4 GEMV, all n columns on one weight (shared expert as MXFP4, worst case)",
        "mxfp4", ident, "n <= 4: one call; n = 5: 4 + 1 columns, 2nd pass from L2",
        cyc_fn=lambda c: mx_cycles(c))
    add("dense GEMV - R4", "q4_k", ident, "GLM q4k; task 065 invariant R4 cycles")
    add("LM head GEMV - R4", "q6_k", ident, "GLM q4k head")
    add("router / gate GEMV - vec_dot", "bf16", ident, "")
    add("mHC hc_*_fn GEMV - vec_dot", "f32", ident, "DSV4.1")
    return rows


def render_spec(target: dict, samples: int, seed: int, ctxs: tuple[int, ...] = (8192, 131072),
                grid=SPEC_GRID, reuses: tuple[float, ...] = (0.0, 0.5)) -> str:
    out: list[str] = []
    w = out.append
    comp = load_compute()
    w("## Speculative decoding (task 031)")
    w("")
    w("Projected all-local D26-note placement: dense x4 row-split, routed experts x1 `rows`, "
      "hierarchical barrier, Q8 runtime KV; invariant-GEMV rates from task 065. Acceptance `a` = per-position probability "
      "that a draft token is accepted (i.i.d.), E[tokens/step] = 1 + a + ... + a^d. Verify step "
      "= one target forward over n = 1 + d tokens (spec_verify_step), drafter per step = "
      "spec_draft_step. Expert union per layer = uniform independent routing (upper bound).")
    w("")
    for model_key, preset, method, drafts, alphas in grid:
        for ctx in ctxs:
            cost, sync, cp = _recommended_setup(model_key, preset, ctx, target)
            base = spec_tg(cost, target, sync, cp, method, 0, 0.0, 1, "rows", samples=samples, seed=seed)
            for reuse in reuses:
                w(f"### {model_key} `{preset}` + {method}, ctx {ctx:,}, expert reuse {reuse:g}: "
                  f"batch-1 {base['base_tps']:.2f} t/s ({base['base_bytes_per_token'] / GB:.2f} "
                  f"GB/token)")
                w("")
                w("| d | n | experts/layer | verify ms | draft ms | " +
                  " | ".join(f"a={a:g}: t/s (x)" for a in alphas) + " | break-even a |")
                w("|---:|---:|---:|---:|---:|" + "---:|" * len(alphas) + "---:|")
                for d in drafts:
                    cells = []
                    r0 = None
                    for a in alphas:
                        r = spec_tg(cost, target, sync, cp, method, d, a, 1, "rows", samples=samples,
                                    seed=seed, reuse=reuse)
                        r0 = r0 or r
                        cells.append(f"{r['tps']:.2f} ({r['speedup']:.2f}x)")
                    be = spec_break_even(cost, target, sync, cp, method, d, 1, "rows",
                                         samples, seed, reuse)
                    w(f"| {d} | {d + 1} | {r0['verify']['union_experts']:.1f} | "
                      f"{r0['verify']['t'] * 1e3:.1f} | {r0['draft']['t'] * 1e3:.1f} | "
                      + " | ".join(cells) + f" | {'-' if be is None else f'{be:.2f}'} |")
                w("")
    w("### Per-op cost(n)/cost(1) on one SNB core (time per weight, memory vs compute)")
    w("")
    for scales in ("lut", "fp32"):
        rows = spec_op_ratios(comp, target, scales)
        w(f"`--scales {scales}` ({'today' if scales == 'lut' else 'after the D4 repack'}):")
        w("")
        w("| op | type | DRAM cyc/32 w | n=1 | n=2 | n=3 | n=4 | n=5 | note |")
        w("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            w(f"| {r['op']} | {r['type']} | {r['mem_cyc_32w']:.1f} | " +
              " | ".join(f"{x:.2f}" for x in r["ratios"]) + f" | {r['note']} |")
        w("")
    nodes = int(target["machine"]["nodes"])
    w("Routed-expert bytes of the slowest node per MoE layer, E[max node load](n) / E[max](1) "
      "(experts x2, least-loaded; union of the n tokens' top-k):")
    w("")
    w("| model | experts, top-k | expert reuse | n=1 | n=2 | n=3 | n=4 | n=5 | n=6 |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, ne, k in (("dsv41", 384, 6), ("glm53", 256, 8), ("dsv41 DSpark stage", 128, 3)):
        for reuse in reuses:
            reps = nodes if "DSpark" in name else 2
            e1 = union_max_load(ne, k, 1, nodes, reps, "least-loaded", samples, seed, reuse)[1]
            cells = [union_max_load(ne, k, n, nodes, reps, "least-loaded", samples, seed,
                                    reuse)[1] / e1 for n in range(1, 7)]
            w(f"| {name} | {ne}, {k} | {reuse:g} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")
    w("")
    w("Not weight-bound, per verify step: FA decode and the fused lightning indexer read each "
      "KV / index-K slice once and loop the n queries over it (compute x n, bytes x 1); barriers "
      "x 1 (one graph); activation exchange, element-wise ops, Engram rows x n.")
    return "\n".join(out)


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


def render_markdown(cost: Cost, target: dict, placements: list[dict], pp: dict,
                    v2: list[str] | None = None) -> str:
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
    if v2:
        out.extend(v2)
        out.append("")
    if m.notes:
        w("### Notes")
        w("")
        for n in m.notes:
            w(f"- {n}")
        w("")
    return "\n".join(out)


def render_v2(cost: Cost, target: dict, sync: dict, comp: dict, *,
              replicas: tuple[int, ...] = (1, 2, 4),
              routing: tuple[str, ...] = ("owner", "least-loaded", "local-first"),
              barrier: str = "hier", threads: int = 32, scales: str = "lut",
              zipf_values: tuple[float, ...] = (0.5, 1.0), samples: int = 100_000,
              seed: int = 1, pack_reuse: bool = False, tiny_fusion: bool = False,
              fusion_divisor: int | None = None, counts: tuple[int, int] | None = None,
              streams: tuple[int, ...] = (), info: dict | None = None) -> list[str]:
    """Sections 6-8: expert placement/routing, sync budget, per-type compute (task 021)."""
    m = cost.model
    nodes = int(target["machine"]["nodes"])
    budget_node = float(target["ram"]["total_gb"]) * GB * float(target["ram"]["usable_frac"]) / nodes
    out: list[str] = []
    w = out.append
    sb: dict[str, SyncBudget] = {}
    for mode in ("none", "hier", "flat"):
        sb[mode] = sync_budget(sync, target, m, mode=mode, threads=threads,
                               pack_reuse=pack_reuse, tiny_fusion=tiny_fusion,
                               fusion_divisor=fusion_divisor, counts=counts)
    cp = compute_profile(cost, target, comp, scales)
    topk = m.topk or 1
    rows: dict[tuple, dict] = {}
    # task 036 section 9: the streams table uses the same configuration section 6 recommends
    rec = (replicas[-1], "least-loaded")

    # ---- 6. expert placement + routing ------------------------------------------
    w("### 6. Expert placement and routing (v2)")
    w("")
    if not topk or not m.n_experts:
        w("Not a MoE model - nothing to place.")
        w("")
    else:
        w(f"{m.n_experts} routed experts, top-{topk} per token, {nodes} nodes. Dense weights + KV are "
          f"replicated and row-split (`/ {nodes}` each); each expert sits whole on `r` nodes "
          f"(primary = expert id % {nodes}, replicas on the next nodes), so a node holds "
          f"`r x experts / {nodes}`.")
        w("")
        w("| r | routing | E[max] node load/layer | method | experts B/node | mem t/s | "
          f"+hier | +flat({threads} thr) | bound | RAM/node | fits |")
        w("|---:|---|---:|---|---:|---:|---:|---:|---|---:|:--:|")
        # task 032: `rows` = experts x1 row-sharded by node (every node computes R_k of every expert)
        def pols_for(r: int) -> list[str]:
            return list(routing) + (["rows"] if r == 1 else [])

        for r in replicas:
            for pol in pols_for(r):
                for mode in ("none", "hier", "flat"):
                    rows[(r, pol, mode)] = tg_placement_v2(
                        cost, target, sb[mode], cp, replicas=r, policy=pol, samples=samples,
                        seed=seed, ram_budget_bytes=budget_node)
        best = min((rows[(r, p, barrier)] for r in replicas for p in pols_for(r)
                    if rows[(r, p, barrier)]["ram_fits"]), key=lambda x: -x["tg_tps"],
                   default=None)
        if best is not None:
            rec = (best["expert_replicas"], best["routing"])
        for r in replicas:
            for pol in pols_for(r):
                a = rows[(r, pol, "hier")]
                mark = "*" if best is not None and a is best else ""
                w(f"| {r}{mark} | {pol} | {a['e_max_per_layer']:.2f} | {a['e_max_method']} | "
                  f"{a['bytes_experts_per_node'] / GB:,.2f} GB | {a['memory_tps']:.2f} | "
                  f"{a['tg_tps']:.2f} | {rows[(r, pol, 'flat')]['tg_tps']:.2f} | "
                  f"{a['bound']} | {a['ram_per_node_bytes'] / GB:,.0f} GB | "
                  f"{'yes' if a['ram_fits'] else 'NO'} |")
        w("")
        w(f"E[max] is the expectation of the busiest node's *expert count* per layer; bytes/node = "
          f"(dense + KV)/{nodes} + E[max] x (top-{topk} expert bytes). `owner` = every expert on its "
          f"primary node (replication unused), `least-loaded` = least-loaded holder, greedy; "
          f"`local-first` = the token's home node takes the experts it holds; `rows` (task 032) = "
          f"experts x1, node k holds and computes rows R_k of every expert (E[max] = top-k/{nodes} by "
          f"construction, `down` reads the SwiGLU vector across nodes). `*` = best feasible "
          f"(hier barrier, `{scales}` scales); RAM budget {budget_node / GB:,.0f} GB/node.")
        w("")
        if best is not None:
            w(f"**Recommended target configuration: experts x{best['expert_replicas']} + "
              f"`{best['routing']}` routing + {barrier} barrier + {scales} scales -> "
              f"{best['tg_tps']:.2f} TG t/s** ({best['total_ms']:.1f} ms/token, "
              f"{best['bytes_per_node'] / GB:,.2f} GB/node, bound {best['bound']}).")
            w("")

        # prior sensitivity
        w(f"Routing-prior sensitivity: E[max] node load/layer, {samples:,}-sample seeded MC "
          f"(95 % CI half-width shown for MC rows; `exact` rows are closed-form).")
        w("")
        w("| r | routing | uniform | Zipf s=0.5 | Zipf s=1.0 |")
        w("|---:|---|---:|---:|---:|")
        for r in replicas:
            for pol in ("owner", "least-loaded"):
                cells = []
                for prior, z in [("uniform", 1.0)] + [("zipf", s) for s in zipf_values]:
                    est = max_load_per_layer(m.n_experts, topk, nodes, r, pol, prior, z,
                                             samples, seed)
                    cells.append(f"{est.mean:.3f}" +
                                 (f" +-{est.ci95:.3f}" if est.ci95 else " (exact)"))
                w(f"| {r} | {pol} | " + " | ".join(cells) + " |")
        w("")
        w("- The placement spreads expert ids over the nodes, so a Zipf prior that favours low ids "
          "does **not** add node imbalance on its own; what changes is the *variance* of the per-token "
          "load. With a very skewed prior the drawn set becomes near-deterministic (the same few hot "
          "experts), which *lowers* E[max] for `owner` but makes it a constant, systematic imbalance "
          "instead of noise. A placement that co-locates hot experts would be strictly worse - the "
          "planner (task 010) must keep them spread.")
        w("- No expert-frequency statistics are published for either model (models.md §1.8/§2.8), so "
          "uniform is the default prior and Zipf is the sensitivity.")
        w("- `local-first` looks worse here because it fills the home node first; its benefit (the "
          "activation does not cross QPI for those experts) is only the fixed activation term in "
          "`qpi_bytes_per_token`, not a second-order model.")
        w("")

    # ---- 7. sync ---------------------------------------------------------------
    w("### 7. Sync budget (v2, per token)")
    w("")
    main_sb = sb[barrier]
    if not main_sb.modelled:
        w(f"Not modelled: {main_sb.describe()}. Pass `--sync-counts NODE,PACK` if you know them.")
        w("")
    else:
        variants = [("mainline", False, False), ("+ src1 pack reuse (018)", True, False),
                    ("+ tiny-node fusion", False, True), ("+ both", True, True)]
        w("| variant | barriers/token | hier | flat(32 thr) | flat(64 thr) |")
        w("|---|---:|---:|---:|---:|")
        for label, pr, tf in variants:
            h = sync_budget(sync, target, m, "hier", threads, pr, tf, fusion_divisor, counts)
            f32 = sync_budget(sync, target, m, "flat", 32, pr, tf, fusion_divisor, counts)
            f64 = sync_budget(sync, target, m, "flat", 64, pr, tf, fusion_divisor, counts)
            w(f"| {label} | {h.total_barriers:,} | {h.ms:.2f} ms | {f32.ms:.2f} ms | {f64.ms:.2f} ms |")
        w("")
        mem_ms = None
        if topk:
            mem_ms = tg_placement_v2(cost, target, sb["none"], cp, replicas=1, policy="owner",
                                     samples=samples, seed=seed)["memory_ms"]
        if mem_ms:
            w(f"For reference the memory time of the r=1/owner placement is {mem_ms:.1f} ms/token; "
              f"the barrier time is added to it (a barrier is a serialization point, no overlap - "
              f"task 021 spec).")
            w("")
        w(f"- Barrier counts: docs/research/op-inventory.md §7 (mainline `ggml_barrier` calls with one "
          f"thread pool over 4 sockets); `flat(N) = N x {sync['cost']['flat']['line_handoff_ns']} ns` "
          f"= {barrier_cost_us(sync, 'flat', 32, target):.2f} us at 32 threads, "
          f"{barrier_cost_us(sync, 'flat', 64, target):.2f} us at 64; `hier` = "
          f"{target['sync']['barrier_us']} us (target sync.barrier_us).")
        w(f"- Reductions: src1 pack reuse removes the pack barriers that exist only to publish a "
          f"re-packed activation (task 018); tiny-node fusion divides the whole count by K "
          f"(default {sync['options']['tiny_node_fusion_divisor']}, op-inventory §7 row "
          f"'hierarchical + tiny-node fusion (/3 nodes)').")
        w("- Not modelled: load imbalance at a barrier (op-inventory §7 says the slowest thread sets "
          "the pace but gives no number), and the per-node worker-group design of task 015, which "
          "replaces these 4 000 counts with <= layers cross-node reduces per token.")
        w("")

    # ---- 8. compute ------------------------------------------------------------
    w(f"### 8. Compute per type (v2, TG on one SNB core, scales={scales})")
    w("")
    w("| type | class | block | cycles/32 w | scale LUTs/32 w | weights/cycle | "
      "needed w/cycle | headroom | cycles/token | share |")
    w("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for a in cp["types"]:
        tag = "" if not a["assumed"] else " (assumed)"
        w(f"| {a['type']}{tag} | {', '.join(a['classes'])} | {a['block']} | {a['cycles_per_32w']:.2f} | "
          f"{a['scale_lookups_per_32w']:.2f} | {a['weights_per_cycle']:.1f} | "
          f"{a['needed_weights_per_cycle']:.2f} | {a['headroom']:.2f}x | "
          f"{a['cycles'] + a['mac_cycles']:,.3g} | {a['share'] * 100:.1f} % |")
    w("")
    w(f"**{cp['cycles_per_token'] / 1e9:,.2f} G core-cycles/token** on {cp['cores']} cores at "
      f"{cp['clock_ghz']:g} GHz -> compute ceiling **{cp['compute_tps']:.1f} t/s**; "
      f"fp16-scale LUTs are {cp['scale_lookups_per_token'] / 1e6:,.0f} M lookups = "
      f"{cp['lut_ms_per_token']:.1f} ms of the {cp['compute_ms_per_token']:.1f} ms compute "
      f"({cp['lut_share'] * 100:.1f} % of the compute cycles). fp16-audit §4 quotes 0.5-1.1 G "
      f"lookups/token and 13-18 % of the *whole token's* core-cycle budget for DSV4.1 at d26; the "
      f"share above is of the compute cycles only, so the two percentages are not comparable.")
    w("")
    bound_types = [a for a in cp["types"] if a["per_core_bound"] == "compute"]
    socket_bw = target["memory"]["bw_local_per_socket_gbps"]
    per_core_txt = (f"every type in this profile can keep a core fed at {socket_bw:g} GB/s/socket"
                    if not bound_types else
                    "per-core compute-bound on: "
                    + ", ".join(f"{a['type']} ({a['headroom']:.2f}x)" for a in bound_types))
    w(f"- `needed w/cycle` = {socket_bw:g} GB/s/socket / 8 cores / (bits/8) / 2.9 GHz, i.e. the rate a core "
      f"must consume weights at to stay memory-bound; `headroom` = achievable/needed. "
      f"{per_core_txt}.")
    w("- cycles/32 w are static uop counts of the AVX1 branches in this tree over the SNB port table "
      "(per-row derivation in `tools/costmodel/compute.json`), or uiCA/llvm-mca figures quoted from "
      "fp16-audit §6.3 where they exist; rows tagged (assumed) are my arithmetic, not a measurement. "
      "No dev-hardware timing is used anywhere (D30).")
    w("")

    # ---- 9. 1..n parallel streams (task 036, D1) -------------------------------
    if len(streams) > 1:
        w("### 9. Parallel streams in one decode step (task 036, D1)")
        w("")
        rec_reps, rec_policy = rec
        if info is not None:
            info["streams_config"] = {"expert_replicas": rec_reps, "routing": rec_policy}
        rows_s = [tg_placement_v2(cost, target, sb[barrier], cp, replicas=rec_reps,
                                  policy=rec_policy, samples=samples, seed=seed,
                                  streams=s, use_batch_roofline=True) for s in streams]
        base = rows_s[0]["tg_tps"] or float("inf")
        w(f"`llama-server -np N` batches one token of every active slot into a single ubatch, so a"
          f" decode step of `s` streams reads the dense weights once, the KV/indexer/Engram bytes"
          f" `s` times and the routed experts once per *distinct* active expert")
        w(f"(`{cost.model.n_experts or 0}` experts, top-`{topk}`: "
          + ", ".join(f"s={s}: {expert_union(cost.model.n_experts or topk, topk, s):.2f}" for s in streams)
          + f" of at most {topk * max(streams)}). FLOPs are per token column and do not amortize, so the"
          f" per-op compute is charged at the invariant-GEMV batch rates (task 065).")
        w("")
        w("| streams | experts/layer | bytes/node/step | mem t/s (step) | sync share | "
          "aggregate t/s | per-stream t/s | vs 1 stream | bound |")
        w("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for s, a in zip(streams, rows_s):
            w(f"| {s} | {a['experts_per_layer']:.2f} | {a['bytes_per_node'] / GB:,.2f} GB | "
              f"{a['memory_tps']:.2f} | {a['sync_ms'] / (a['total_ms'] or 1) * 100:.0f} % | "
              f"**{a['tg_tps']:.2f}** | {a['tps_per_stream']:.2f} | {a['tg_tps'] / base:.2f}x | "
              f"{a['bound']} |")
        w("")
        w(f"Experts x{rec_reps} + `{rec_policy}`, {barrier} barrier, {scales} scales, ctx "
          f"{cost.ctx:,} - the configuration section 6 recommends. `bytes/node/step` is the slowest"
          f" node's DRAM read for one step of `s` tokens, `mem t/s (step)` is `1/`memory time (i.e."
          f" `s x` the per-stream rate), `aggregate t/s` adds the QPI and barrier time and is the"
          f" number to compare with the sum of `s` single-stream requests.")
        w("")
        w(f"- The per-node expert count for `s > 1` spreads the `s`-token union evenly and holds the"
          f" one-token imbalance factor (`{rows_s[0]['e_max_per_layer']:.2f}` of "
          f"`{topk}/{nodes}`) constant, i.e. it does **not** claim the better balance more draws would"
          f" bring - a conservative choice, stated rather than modelled.")
        w("- Modelled as one ubatch: the SNB GEMV kernels read each weight once for up to 4 columns"
          " (kernel-mxfp4-tg.md §3), which is what makes the dense part amortize; quant types without"
          " such a kernel (Q8_0, Q4_K, ... - tasks 020/025/034/035) still re-read per column, so the"
          " real gain for those types is smaller than this table (they are the non-expert bytes).")
        w("- Assumes the server really batches the slots (continuous batching, `-np N`, equal decode"
          " rate) and that attention/KV reads for `s` streams are `s x` - true per token, and the"
          " reason the aggregate saturates below `s x`.")
        w("")

    return out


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


def to_json(cost: Cost, target: dict, placements: list[dict], pp: dict,
            v2: dict | None = None) -> dict:
    out = {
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
    if v2:
        out.update(v2)
    return out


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


def selftest_v2(target: dict, structural: list[tuple[str, bool]]) -> int:
    """Task-021 checks: expert replication/routing, sync term, per-type compute.

    Returns the number of failures. Numeric rows are printed with the same
    got/want/delta layout as the v1 table in `selftest`.
    """
    sync = load_sync()
    comp = load_compute()
    nodes = int(target["machine"]["nodes"])
    mc_samples = 20_000          # CI ~ 1/sqrt(n); 1e5 is the default for published numbers
    fails = 0

    def table(rows: list[tuple[str, float, float, float, str]], title: str) -> None:
        nonlocal fails
        print()
        print(title)
        print("-" * 118)
        for label, got, want, tol, ref in rows:
            delta = (got - want) / want if want else 0.0
            ok = abs(delta) <= tol
            fails += 0 if ok else 1
            print(f"{label:58s} {got:13.4g} {want:13.4g} {delta * 100:7.2f}%  "
                  f"{'PASS' if ok else 'FAIL':6s}  {ref}")

    def brute(E: int, K: int, holders: list[tuple[int, ...]]) -> float:
        import itertools
        tot, cnt = 0.0, 0
        for act in itertools.combinations(range(E), K):
            loads = [0] * nodes
            for e in act:
                loads[holders[e][0]] += 1
            tot += max(loads)
            cnt += 1
        return tot / cnt

    # --- item 1: expert replication + routing ------------------------------------
    rows: list[tuple[str, float, float, float, str]] = []
    bs = holder_sets(8, nodes, 1)
    rows.append(("E=8 K=3 r=1 owner, brute force", exact_owner_max_load(8, 3, nodes, 1),
                 brute(8, 3, bs), 1e-9, "task 021 selftest (56 subsets)"))
    bs16 = holder_sets(16, nodes, 1)
    rows.append(("E=16 K=4 r=1 owner, brute force", exact_owner_max_load(16, 4, nodes, 1),
                 brute(16, 4, bs16), 1e-9, "task 021 selftest (1820 subsets)"))
    rows.append(("E=384 K=6 r=1 owner", exact_owner_max_load(384, 6, nodes, 1),
                 independence_approx_max(6, nodes), 0.10,
                 "v1's closed form (independent nodes); ~7-8 % low by construction"))
    rows.append(("E=256 K=8 r=1 owner", exact_owner_max_load(256, 8, nodes, 1),
                 independence_approx_max(8, nodes), 0.10, "same, GLM-5.3 shape"))
    ex2 = max_load_per_layer(384, 6, nodes, 2, "least-loaded")
    mc2 = mc_max_load(384, 6, nodes, 2, "least-loaded", samples=mc_samples, seed=7)
    rows.append(("E=384 K=6 r=2 least-loaded: MC vs exact", mc2.mean, ex2.mean,
                 max(4 * mc2.ci95 / ex2.mean, 1e-9), f"exact enumeration vs MC {mc_samples:,}"))
    ex8 = max_load_per_layer(256, 8, nodes, 2, "least-loaded")
    mc8 = mc_max_load(256, 8, nodes, 2, "least-loaded", samples=mc_samples, seed=7)
    rows.append(("E=256 K=8 r=2 least-loaded: MC vs exact", mc8.mean, ex8.mean,
                 max(4 * mc8.ci95 / ex8.mean, 1e-9), f"exact enumeration vs MC {mc_samples:,}"))
    table(rows, "v2 item 1: expert placement / routing (E[max] node load per layer)")

    structural.append(("MC is deterministic for a fixed seed",
                       abs(mc_max_load(384, 6, nodes, 2, "least-loaded", samples=5000,
                                       seed=3).mean
                           - mc_max_load(384, 6, nodes, 2, "least-loaded", samples=5000,
                                         seed=3).mean) < 1e-12))
    structural.append(("r=4 least-loaded == topk/nodes (row-split = v1 `replicate`)",
                       abs(max_load_per_layer(384, 6, nodes, 4, "least-loaded").mean
                           - 6 / nodes) < 1e-12
                       and abs(max_load_per_layer(256, 8, nodes, 4, "least-loaded").mean
                               - 8 / nodes) < 1e-12))
    structural.append(("r=1: every policy routes to the single holder",
                       all(abs(max_load_per_layer(384, 6, nodes, 1, p).mean
                               - exact_owner_max_load(384, 6, nodes, 1)) < 1e-12
                           for p in ROUTING_POLICIES)))
    structural.append(("owner: replication alone buys nothing (same E[max] for r=1,2,4)",
                       all(abs(max_load_per_layer(384, 6, nodes, r, "owner").mean
                               - exact_owner_max_load(384, 6, nodes, 1)) < 1e-12
                           for r in (1, 2, 4))))
    structural.append(("least-loaded r=2 beats owner and stays >= topk/nodes",
                       6 / nodes <= ex2.mean
                       < max_load_per_layer(384, 6, nodes, 1, "owner").mean))
    structural.append(("local-first r=4 puts every expert on the home node",
                       abs(max_load_per_layer(384, 6, nodes, 4, "local-first").mean - 6) < 1e-12))
    for E, K in ((384, 6), (256, 8)):
        base = max_load_per_layer(E, K, nodes, 2, "least-loaded").mean
        z05 = max_load_per_layer(E, K, nodes, 2, "least-loaded", "zipf", 0.5,
                                 mc_samples, 7).mean
        z10 = max_load_per_layer(E, K, nodes, 2, "least-loaded", "zipf", 1.0,
                                 mc_samples, 7).mean
        structural.append((f"E={E} K={K}: E[max] >= topk/nodes for every prior",
                           min(base, z05, z10) >= K / nodes - 1e-9))
        structural.append((f"E={E} K={K}: Zipf s=0.5/1.0 within 15 % of uniform",
                           abs(z05 / base - 1) < 0.15 and abs(z10 / base - 1) < 0.15))

    # --- placement must reproduce v1 where v1 was right --------------------------
    rows = []
    for key, profile in (("dsv41", "d26"), ("glm53", "q4k")):
        cost = _case(key, profile, ctx=131072)
        v1 = {p["placement"]: p for p in tg_placements(cost, target,
                                                      ["ideal", "replicate", "shard"])}
        sb_none = sync_budget(sync, target, cost.model, mode="none")
        cp_lut = compute_profile(cost, target, comp, "lut")
        v2_shard = tg_placement_v2(cost, target, sb_none, cp_lut, replicas=1, policy="owner")
        v2_rep = tg_placement_v2(cost, target, sb_none, cp_lut, replicas=nodes,
                                 policy="least-loaded")
        rows.append((f"{key}: v2 r=1 owner bytes/node == v1 shard", v2_shard["bytes_per_node"],
                     v1["shard"]["bytes_per_node"], 1e-9, "v1 tg_placements(shard)"))
        rows.append((f"{key}: v2 r=1 owner QPI bytes == v1 shard",
                     v2_shard["qpi_bytes_per_token"], v1["shard"]["qpi_bytes_per_token"],
                     1e-9, "v1 tg_placements(shard)"))
        rows.append((f"{key}: v2 r=4 least-loaded bytes/node == v1 replicate",
                     v2_rep["bytes_per_node"], v1["replicate"]["bytes_per_node"], 1e-9,
                     "v1 tg_placements(replicate)"))
        rows.append((f"{key}: v2 r=4 least-loaded TG vs v1 replicate", v2_rep["tg_tps"],
                     v1["replicate"]["tps"], 0.02,
                     "differs only by the MoE all-reduce QPI term v1 omits"))
        rows.append((f"{key}: v2 r=1 owner memory t/s / v1 shard",
                     (1.0 / (v2_shard["memory_ms"] / 1e3)) / v1["shard"]["memory_tps"], 1.0, 1e-3,
                     "v1 shard memory_tps"))
    table(rows, "v2: the new placement reduces to the v1 placements where it must")

    # --- item 2: sync budget vs op-inventory §7 ---------------------------------
    rows = []
    for key, want_hier, want_flat32, want_fused in (("dsv41", 5.0, 20.0, 1.7),
                                                    ("glm53", 6.4, 26.0, 2.1)):
        model = load_model(key, None, None)
        h = sync_budget(sync, target, model, mode="hier")
        f = sync_budget(sync, target, model, mode="flat", threads=32)
        fu = sync_budget(sync, target, model, mode="hier", tiny_fusion=True)
        rows.append((f"{key}: barriers/token == op-inventory total", h.total_barriers,
                     sync["counts"][key]["node_barriers"] + sync["counts"][key]["pack_barriers"] + 1,
                     1e-9, "op-inventory §7 (1)+(2)+(3)"))
        rows.append((f"{key}: hier sync ms/token", h.ms, want_hier, 0.02, "op-inventory §7 row"))
        rows.append((f"{key}: flat(32 thr) sync ms/token", f.ms, want_flat32, 0.15,
                     "op-inventory §7 (~5 us/barrier; model: 4.48 us = 32 x 140 ns)"))
        rows.append((f"{key}: hier + tiny-node fusion ms/token", fu.ms, want_fused, 0.02,
                     "op-inventory §7 row '(/3 nodes)'"))
    table(rows, "v2 item 2: sync budget vs docs/research/op-inventory.md §7")
    # --- item 4 (task 036): parallel streams in one decode step ------------------
    rows = [
        ("dsv41: distinct experts/layer, 2 streams", expert_union(384, 6, 2), 11.90625, 1e-4,
         "384 x (1 - (378/384)^2)"),
        ("dsv41: distinct experts/layer, 3 streams", expert_union(384, 6, 3), 17.72065, 1e-3,
         "384 x (1 - (378/384)^3)"),
        ("glm53: distinct experts/layer, 3 streams", expert_union(256, 8, 3), 23.24631, 1e-3,
         "256 x (1 - (248/256)^3)"),
    ]
    for key, profile in (("dsv41", "d26"), ("glm53", "q4k")):
        cost = _case(key, profile, ctx=131072)
        sb_none = sync_budget(sync, target, cost.model, mode="none")
        cp_lut = compute_profile(cost, target, comp, "lut")
        one = tg_placement_v2(cost, target, sb_none, cp_lut, replicas=2, policy="least-loaded")
        one_s = tg_placement_v2(cost, target, sb_none, cp_lut, replicas=2, policy="least-loaded",
                                streams=1)
        rows.append((f"{key}: streams=1 == the per-token placement (bytes/node)",
                     one_s["bytes_per_node"], one["bytes_per_node"], 1e-9,
                     "tg_placement_v2 default"))
        rows.append((f"{key}: streams=1 == the per-token placement (TG)",
                     one_s["tg_tps"], one["tg_tps"], 1e-9, "tg_placement_v2 default"))
        s2 = tg_placement_v2(cost, target, sb_none, cp_lut, replicas=2, policy="least-loaded",
                             streams=2)
        s3 = tg_placement_v2(cost, target, sb_none, cp_lut, replicas=2, policy="least-loaded",
                             streams=3)
        structural.append((f"{key}: aggregate TG rises with the number of streams",
                           one["tg_tps"] < s2["tg_tps"] < s3["tg_tps"]))
        structural.append((f"{key}: aggregate TG grows less than linearly (< 3x at 3 streams)",
                           s3["tg_tps"] < 3.0 * one["tg_tps"]))
        structural.append((f"{key}: per-stream TG drops with the number of streams",
                           s3["tps_per_stream"] < s2["tps_per_stream"] < one["tg_tps"]))
        structural.append((f"{key}: only the KV/random term scales with streams",
                           abs((s3["bytes_dense_per_node"] - s2["bytes_dense_per_node"])
                               - (s2["bytes_dense_per_node"] - one["bytes_dense_per_node"])) < 1e-6))
        structural.append((f"{key}: 3-stream expert bytes < 3x one token",
                           s3["bytes_experts_per_node"] < 3.0 * one["bytes_experts_per_node"]))
    table(rows, "task 036: parallel decode streams (distinct experts, streams=1 identity)")

    pr = sync_budget(sync, target, load_model("dsv41", None, None), mode="hier", pack_reuse=True)
    structural.append(("src1 pack reuse removes exactly the pack barriers",
                       pr.total_barriers == 4004 - 588 + 200))

    # --- item 3: compute per type ----------------------------------------------
    d26 = _case("dsv41", "d26", ctx=131072)
    glq4k = _case("glm53", "q4k", ctx=131072)
    cp_d26 = compute_profile(d26, target, comp, "lut")
    cp_glm = compute_profile(glq4k, target, comp, "lut")
    rows = [
        ("dsv41 d26: fp16-scale lookups/token (fp16-audit §4: 0.5-1.1 G)",
         cp_d26["scale_lookups_per_token"] / 1e9, 0.8, 0.40, "fp16-audit §1.3/§4"),
        ("glm53 q4k: fp16-scale lookups/token (fp16-audit §1.3: ~0.3 G)",
         cp_glm["scale_lookups_per_token"] / 1e9, 0.3, 0.35, "fp16-audit §1.3"),
    ]
    # a profile where every type costs 8 weights/cycle must reproduce v1's int8 ceiling
    flat = json.loads(json.dumps(comp))
    for entry in flat["types"].values():
        entry["today"] = {"cycles_per_32w": 4.0, "scale_lookups_per_32w": 0.0}
        entry["repacked"] = {"cycles_per_32w": 4.0, "scale_lookups_per_32w": 0.0}
    flat["family_default"]["by_bits"] = {k: 4.0 for k in flat["family_default"]["by_bits"]}
    v1_compute = tg_placements(_case("dsv41", "d26", ctx=131072), target, ["ideal"])[0]
    rows.append(("8 weights/cycle everywhere == v1's int8 ceiling",
                 compute_profile(_case("dsv41", "d26", ctx=131072), target, flat,
                                 "lut")["compute_tps"],
                 v1_compute["compute_tps"], 0.01, "target.json compute.int8_gmacs_total_realistic"))
    rows.append(("dsv41 d26: compute ceiling t/s (memory-bound profile)",
                 cp_d26["compute_tps"], 39.5, 0.15,
                 "derived from compute.json (see README); cross-checks v1's 41.7 t/s"))
    table(rows, "v2 item 3: per-type compute cost vs docs/research")

    for key, cost in (("dsv41 d26", d26), ("glm53 q4k", glq4k)):
        sb_none = sync_budget(sync, target, cost.model, mode="none")
        cps = compute_profile(cost, target, comp, "fp32")
        cpl = compute_profile(cost, target, comp, "lut")
        rr = [tg_placement_v2(cost, target, sb_none, cps, replicas=r, policy="least-loaded")
              for r in (1, 2, 4)]
        structural.append((f"{key}: RAM/node fits for r=1,2 but not r=4",
                           tuple(x["ram_fits"] for x in rr) == (True, True, False)))
        structural.append((f"{key}: total RAM at r=2 is 0.78-0.88 TB (PLAN §2.1 '~0.8 TB')",
                           0.78 <= rr[1]["ram_total_bytes"] / 1e12 <= 0.88))
        structural.append((f"{key}: TG rises with r for least-loaded",
                           rr[0]["tg_tps"] < rr[1]["tg_tps"] < rr[2]["tg_tps"]))
        structural.append((f"{key}: fp32 scales never make TG worse",
                           cps["compute_tps"] >= cpl["compute_tps"]))
        structural.append((f"{key}: compute is not the bind at this profile",
                           cps["compute_tps"] > 2 * rr[1]["tg_tps"]))
        # task 032: experts x1 row-sharded by node = r=4 least-loaded bytes/node at r=1 RAM, beats x2 least-loaded
        rows_pl = tg_placement_v2(cost, target, sb_none, cps, replicas=1, policy="rows")
        own1 = tg_placement_v2(cost, target, sb_none, cps, replicas=1, policy="owner")
        structural.append((f"{key}: rows bytes/node == r=4 least-loaded (all local, balanced)",
                           abs(rows_pl["bytes_per_node"] - rr[2]["bytes_per_node"]) < 1e-6 * rr[2]["bytes_per_node"]))
        structural.append((f"{key}: rows RAM/node == r=1 (x1 experts)",
                           abs(rows_pl["ram_per_node_bytes"] - own1["ram_per_node_bytes"]) < 1.0))
        structural.append((f"{key}: rows TG > r=2 least-loaded TG", rows_pl["tg_tps"] > rr[1]["tg_tps"]))
        v1r = {p["placement"]: p for p in tg_placements(cost, target, ["replicate", "expert_rows"])}
        structural.append((f"{key}: v1 expert_rows bytes/node == v1 replicate",
                           abs(v1r["expert_rows"]["bytes_per_node"] - v1r["replicate"]["bytes_per_node"]) < 1.0))
        structural.append((f"{key}: SwiGLU activation 1-5 MB/token (top-k x moe_inter x 4 B x MoE layers)",
                           1e6 <= swiglu_act_bytes(cost) <= 5e6))
        # task 040: dense x1 (repacked, interleaved) never beats dense replicated (both experts row-sharded)
        v1d = {p["placement"]: p for p in tg_placements(cost, target, ["expert_rows", "dense_x1"])}
        structural.append((f"{key}: dense_x1 memory t/s <= expert_rows memory t/s (task 040 either/or)",
                           v1d["dense_x1"]["memory_tps"] <= v1d["expert_rows"]["memory_tps"] + 1e-9))
    return fails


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

    structural.extend(prefill_selftest(target))
    structural.extend(m1_selftest(target))
    for typ, expected in BATCH4_CYCLES.items():
        cycles=invariant_weight_cycles(typ,4,target,load_compute())
        structural.append((f"batch4 {typ}: static loop cycles", math.isclose(cycles,expected)))
        structural.append((f"batch4 {typ}: independent of target clock", math.isclose(cycles,invariant_weight_cycles(typ,4,{"machine":{"clock_ghz_all_core":2.7}},load_compute()))))
        structural.append((f"batch8 {typ}: two invariant 4-column tiles", math.isclose(invariant_weight_cycles(typ,8,target,load_compute()),2*cycles)))
    cc,ss,cp=_recommended_setup("dsv41","d26",131072,target)
    batch=spec_verify_step(cc,target,ss,cp,4,1,"rows",2000,1)
    structural.append(("batch4: spec sum per-op rooflines > memory-only", batch["batch_roofline"]["t"]>batch["t_mem"]))
    streams=tg_placement_v2(cc,target,ss,cp,1,"rows",streams=4)
    structural.append(("batch4: streams use separate per-op roofs", streams["batch_roofline"]["t"]>=streams["batch_roofline"]["t_mem"]))
    fails += selftest_v2(target, structural)

    # --- speculative decoding (task 031) -------------------------------------------
    for key, preset, method in (("dsv41", "d26", "dspark"), ("glm53", "q4k", "mtp")):
        cost, sb, cp = _recommended_setup(key, preset, 8192, target)
        v2 = tg_placement_v2(cost, target, sb, cp, replicas=2, policy="least-loaded",use_batch_roofline=True)
        s0 = spec_tg(cost, target, sb, cp, method, 0, 0.0, samples=2000)
        structural.append((f"{key}: spec d=0 == v2 recommended TG ({s0['tps']:.3f} vs {v2['tg_tps']:.3f})",
                           abs(s0["tps"] - v2["tg_tps"]) < 1e-9))
        s1 = spec_tg(cost, target, sb, cp, method, 2, 1.0, samples=2000)
        structural.append((f"{key}: spec a=1 d=2 emits 3 tokens/step and beats batch-1",
                           abs(s1["tokens_per_step"] - 3.0) < 1e-12 and s1["speedup"] > 1.0))
        s2 = spec_tg(cost, target, sb, cp, method, 2, 0.0, samples=2000)
        structural.append((f"{key}: spec a=0 is slower than batch-1 (verify + draft cost)",
                           s2["speedup"] < 1.0))
        s3 = spec_tg(cost, target, sb, cp, method, 2, 0.7, samples=2000, reuse=1.0)
        structural.append((f"{key}: expert reuse 1 -> union = top-k",
                           abs(s3["verify"]["union_experts"] - cost.model.topk) < 1e-9))
    structural.append(("expected_union(384, 6, 1) == 6 and grows with n",
                       abs(expected_union(384, 6, 1) - 6) < 1e-9
                       and expected_union(384, 6, 4) > expected_union(384, 6, 2) > 6))
    structural.append(("E[tokens/step](d=3, a=0.5) = 1.875",
                       abs(expected_tokens_per_step(3, 0.5) - 1.875) < 1e-12))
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


# --------------------------------------------------------------------------------------
# prefill (task 039): long-prompt prompt processing, time per component per prompt token
# --------------------------------------------------------------------------------------

PREFILL_JSON = CM_DIR / "prefill.json"
PREFILL_LENGTHS = (8192, 32768, 131072, 262144)


def load_prefill() -> dict:
    return json.loads(PREFILL_JSON.read_text(encoding="utf-8"))


def _binom_pmf(n: int, p: float) -> list[float]:
    """Binomial(n, p) pmf, computed in log space (n up to a few thousand)."""
    out = []
    lq = math.log1p(-p)
    lp = math.log(p)
    for k in range(n + 1):
        lc = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        out.append(math.exp(lc + k * lp + (n - k) * lq))
    return out


def mxfp4_cycles_per_mac(ncols: int, tab: dict) -> float:
    """cycles per MAC.column of the SNB MXFP4 R4 dispatch (task 030) for one expert with ncols tokens:
    8-column GEMM passes, then 5..7 -> 4-column GEMM + GEMV tail, 1..4 -> GEMV."""
    if ncols <= 0:
        return 0.0
    c = tab
    tot = 0.0
    n8, r = divmod(ncols, 8)
    tot += n8 * 8 * c["gemm8"]
    if r >= 5:
        tot += 4 * c["gemm4"] + (r - 4) * c[str(r - 4)]
    elif r > 0:
        tot += r * c[str(r)]
    return tot / ncols / 1024.0


def expert_columns(ubatch: int, topk: int, n_experts: int) -> dict:
    """Tokens per expert in one ubatch: Binomial(ubatch, topk/E) (a token picks topk distinct experts)."""
    pmf = _binom_pmf(ubatch, topk / n_experts)
    mean = ubatch * topk / n_experts
    return {"pmf": pmf, "mean": mean, "p_used": 1.0 - pmf[0]}


def _avg(f, n_tokens: int, samples: int = 2048) -> float:
    """mean of f(p) over prompt positions p = 0..n_tokens-1 (midpoint sampling)."""
    m = min(samples, n_tokens)
    step = n_tokens / m
    return sum(f(int((i + 0.5) * step)) for i in range(m)) / m


def prefill_model(model: Model, profile: dict[str, str], n_prompt: int, target: dict, pf: dict,
                  ubatch: int | None = None, fa: str = "new", overrides: dict | None = None,
                  *, threads: int | None = None) -> dict:
    """Per-prompt-token time of prefilling an n_prompt-token prompt from an empty cache.

    Every component uses max(compute, DRAM) across the active physical cores, with
    a perfect parallel split, plus barrier and QPI terms per ubatch. 'overrides'
    replaces kernel rates for lever what-ifs (see prefill_levers)."""
    ov = overrides or {}
    U = int(ubatch or pf["ubatch"])
    N = int(n_prompt)
    mach = target["machine"]
    cores = int(mach["nodes"]) * int(mach["cores_per_socket"])
    hz = float(mach["clock_ghz_all_core"]) * 1e9
    C = min(threads if threads is not None else cores, cores) * hz  # #45: siblings share issue ports
    bw = float(target["memory"]["bw_total_gbps"]) * 1e9
    W = pf["weights"]
    A = pf["attention"]
    cfg = model.extra.get("cfg")
    if cfg is None or model.kv.kind not in ("csa2", "mla_dsa"):
        raise SystemExit("--prefill models DSV4.1 (csa2) and GLM-5.3 (mla_dsa) only")

    comps: list[dict] = []

    def add(key, label, cycles, nbytes=0.0, note=""):
        t_c = cycles / C
        t_m = nbytes / bw
        comps.append({"key": key, "label": label, "cycles": cycles, "bytes": nbytes,
                      "ms": 1e3 * max(t_c, t_m), "bound": "memory" if t_m > t_c else "compute",
                      "note": note})

    def rate(name):
        return float(ov.get(name, W[name]["mac_per_cycle"] if "mac_per_cycle" in W.get(name, {}) else 0.0))

    nl = model.n_layers
    heads = int(cfg.get("num_attention_heads", 64))
    if model.kv.kind == "csa2":
        swa = int(cfg.get("sliding_window", 128))
        ratios = list(cfg.get("compress_ratios", []))[:nl]
        kv_src = list(cfg.get("kv_source_layer_ids", []))
        idx_src = list(cfg.get("index_source_layer_ids", []))
        cand = cfg.get("candidate_source_layer_id")
        topk_attn = int(cfg.get("index_topk", 512))
        cand_blocks = int(cfg.get("candidate_topk_blocks", 2048))
        cand_bs = int(cfg.get("candidate_block_size", 8))
        dk = dv = int(cfg.get("head_dim", 512))
        # CED (src/models/deepseek41.cpp: prune after the last KV source layer): layers past it run only
        # for the last n_swa (+ rollback) tokens of the prompt
        l_enc = max(kv_src) + 1 if kv_src else nl
        keep = swa + int(pf.get("keep_window_extra", 0))
        dec_frac = min(1.0, keep / N)
        run_frac = (l_enc + (nl - l_enc) * dec_frac) / nl
        enc_layers = list(range(l_enc))
    else:
        swa = 0
        ratios = [1] * nl
        idx_types = list(cfg.get("indexer_types", []))[:nl]
        idx_src = [i for i, t in enumerate(idx_types) if t == "full"] or list(range(nl))
        cand = None
        topk_attn = int(cfg["index_topk"])
        dk = int(cfg["kv_lora_rank"]) + int(cfg["qk_rope_head_dim"])
        dv = int(cfg["kv_lora_rank"])
        l_enc = nl
        dec_frac = 1.0
        run_frac = 1.0
        enc_layers = list(range(nl))
    idx_heads = int(cfg.get("index_n_heads", 32))
    idx_hd = int(cfg.get("index_head_dim", 128))

    # ---- weight GEMMs ------------------------------------------------------------------
    def layer_frac(comp: Comp) -> float:
        if comp.key in ("head",):
            return 1.0 / N                      # one output row per prompt (server / CLI)
        if model.kv.kind == "csa2":
            if comp.key in ("engram_wkv", "compressor"):
                return 1.0                      # engram layers 1,14 and KV sources 2..20 are encoder layers
            if comp.key == "indexer_w":
                n_in = sum(1 for i in idx_src if i < l_enc)
                return (n_in + (len(idx_src) - n_in) * dec_frac) / max(1, len(idx_src))
            return run_frac
        return 1.0

    by_type: dict[tuple[str, bool], list[float]] = {}
    for comp in model.comps:
        if comp.params <= 0 or comp.key in ("indexer_scan", "embed", "engram_rows", "experts"):
            continue
        t = profile.get(comp.cls, "bf16")
        macs = comp.params * layer_frac(comp)
        group = (t, comp.key == "head")
        by_type.setdefault(group, [0.0, 0.0])
        by_type[group][0] += macs
        by_type[group][1] += macs * type_bits(t) / 8 / (1 if comp.key == "head" else U)
    for (t, head), (macs, nbytes) in sorted(by_type.items(), key=lambda kv: -kv[1][0]):
        key = t if t in W else ("f32" if t in ("bf16", "f32", "f16", "fp8_blk32", "fp8_blk128") else "q8_0")
        r = rate(key)
        if head and t in M1_R4_TG:
            r = M1_R4_TG[t]   # one output row per prompt takes GEMV even at U512
        if key in ("q4_k", "q6_k"):
            # unpack per call, amortized over the ubatch columns of a dense matmul
            cyc = macs / r + macs * float(ov.get(key + "_unpack", W[key]["unpack_cycles_per_weight"])) / U
        else:
            cyc = macs / r
        add("head" if head else "w_" + t, f"output head {t}" if head else f"weights {t} (dense: attention, shared, ...)",
            cyc, nbytes, f"{macs / 1e9:.2f} GMAC/token at {r:.2f} MAC/cycle")

    # ---- routed experts ----------------------------------------------------------------
    ex = model.comp("experts")
    if ex is not None and model.topk:
        et = profile.get("experts")
        cols = expert_columns(U, model.topk, model.n_experts)
        exp_params = ex.params / model.topk / max(1, model.n_moe_layers)   # one expert, one layer
        moe_layers_run = model.n_moe_layers * run_frac
        macs = ex.params * run_frac
        if et == "mxfp4" and "mxfp4_gemm8" not in ov:
            tab = dict(W["mxfp4"]["cycles_per_1024_mac_col"])
            num = sum(p * n * mxfp4_cycles_per_mac(n, tab) for n, p in enumerate(cols["pmf"]) if n)
            cpm = num / cols["mean"]
            note = f"{cols['mean']:.1f} tokens/expert, {1 / cpm:.2f} MAC/cycle effective (GEMV tails incl.)"
        else:
            key = "mxfp4" if et == "mxfp4" else (et if et in W else "q8_0")
            if key == "mxfp4":
                r = float(ov["mxfp4_gemm8"])
            else:
                r = float(ov.get("expert_" + key, rate(key)))
            unpack = float(ov.get("expert_" + key + "_unpack", ov.get(key + "_unpack", W.get(key, {}).get("unpack_cycles_per_weight", 0.0))))                 if key in ("q4_k", "q6_k") else 0.0
            # unpack is per expert call: amortized over that expert's columns
            cpm = 1.0 / r + unpack * cols["p_used"] / cols["mean"]
            if et == "q4_k":
                # repack.cpp:5893,6505: above the invariant batch threshold,
                # each expert still needs >16 columns to take 8-wide GEMM.
                compute = load_compute()
                cycles = 0.0
                for n, prob in enumerate(cols["pmf"]):
                    gemv_cols = n if n <= 16 or U <= 16 else n % 2
                    # Interpolate GEMV n=1..4; model even GEMM tails at the full-tile rate.
                    cycles += prob * (invariant_weight_cycles("q4_k", gemv_cols, target, compute)
                                      + (n - gemv_cols) / r)
                cpm = (cycles + unpack * cols["p_used"]) / cols["mean"]
            note = f"{cols['mean']:.1f} tokens/expert, {1 / cpm:.2f} MAC/cycle effective"
        nbytes = (model.n_experts * cols["p_used"] * exp_params * type_bits(et) / 8 * moe_layers_run) / U
        add("experts", f"routed experts {et} (top-{model.topk} of {model.n_experts})",
            macs * cpm, nbytes, note + f"; every used expert read once per ubatch")

    # ---- attention core (flash attention over the visible keys) ------------------------
    def fa_cost(visible: float, n_kv: float) -> float:
        """cycles for one query row and one layer, all heads"""
        if fa == "old":
            o = A["old"]
            per_vis = (dk / 64) * o["kq_cycles_per_64_mac"] + (dv / 32) * (o["v_dequant_cycles_per_32"] + o["v_mad_cycles_per_32"]) \
                + o["exp_cycles_per_key"] + o["loop_cycles_per_key"]
            return heads * (visible * per_vis + n_kv * o["mask_cycles_per_key"] + dk * o["q_quant_cycles_per_value"])
        o = A["new"]
        units = math.ceil(heads / o["heads_per_unit"])
        per_hv = dk / float(ov.get("fa_kq", o["kq_mac_per_cycle"])) + dv / float(ov.get("fa_pv", o["pv_mac_per_cycle"])) \
            + o["softmax_cycles_per_head_key"]
        deq = dk * o["dequant_cycles_per_value"] * ov.get("fa_dequant_fraction", 1.0)  # V is a view of K
        return heads * visible * per_hv + units * (visible * deq + n_kv * o["mask_cycles_per_8_keys"] / 8) \
            + heads * dk * o["qt_cycles_per_value"]

    def cells(p: int) -> float:
        return float(min(N, (p // U + 1) * U))       # KV cells in the cache when p's ubatch runs

    fa_cyc = 0.0
    fa_visible = 0.0
    mask_bytes = 0.0
    gb = pf["graph_bytes"]
    if model.kv.kind == "csa2":
        n_raw = swa + U
        for il in enc_layers:
            r = ratios[il] if il < len(ratios) else 0
            if r == 0:
                fa_cyc += _avg(lambda p: fa_cost(min(swa, p + 1), n_raw), N)
                fa_visible += _avg(lambda p: min(swa, p+1), N)
            else:
                fa_cyc += _avg(lambda p, r=r: fa_cost(min(swa, p + 1) + min(topk_attn, (p + 1) / r),
                                                     n_raw + cells(p) / r), N)
                fa_visible += _avg(lambda p, r=r: min(swa,p+1)+min(topk_attn,(p+1)/r),N)
                mask_bytes += _avg(lambda p, r=r: gb["dsv41_mask_bytes_per_comp_row"] * cells(p) / r, N)
        # the last `keep` prompt tokens also run the decoder layers (window + top-k, cost ~ constant)
        fa_cyc += dec_frac * sum(fa_cost(swa + topk_attn, n_raw + N / max(1, ratios[il] or 1))
                                 for il in range(l_enc, nl))
        fa_visible += dec_frac * (nl-l_enc)*(swa+topk_attn)
    else:
        fa_visible = nl*_avg(lambda p: min(topk_attn,p+1),N)
        fa_cyc = nl * _avg(lambda p: fa_cost(min(topk_attn, p + 1), cells(p)), N)
        mask_bytes = nl * _avg(lambda p: gb["glm_mask_bytes_per_cell"] * cells(p), N)
    add("fa", f"attention core (flash attn, {'per-row path' if fa == 'old' else 'task-039 path'})", fa_cyc, fa_visible*dk*type_bits(profile["kv"])/8,
        f"{heads} heads, DK {dk} / DV {dv}, top-{topk_attn}")
    add("mask", "attention masks (top-k mask build + concat)", 0.0, mask_bytes,
        "materialized f16 masks per query row and layer")

    # ---- indexer scan + top-k ----------------------------------------------------------
    idx_rate = float(ov.get("indexer", pf["indexer"]["mac_per_cycle"]))
    tk = float(ov.get("top_k", pf["top_k"]["cycles_per_element"]))
    idx_mac = 0.0
    tk_el = 0.0
    sc_bytes = 0.0
    for il in idx_src:
        if il >= l_enc:
            continue
        r = ratios[il] if il < len(ratios) and ratios[il] else 1
        idx_mac += _avg(lambda p, r=r: idx_heads * idx_hd * (p + 1) / r, N)     # fused kernel skips masked rows
        n_sc = _avg(lambda p, r=r: cells(p) / r, N)                              # scored elements per query
        tk_el += n_sc + (n_sc / cand_bs if (cand is not None and il == cand) else 0.0)
        sc_bytes += gb["score_bytes_per_element"] * n_sc
    add("indexer", "indexer score pass (fused lightning indexer)", idx_mac / idx_rate, idx_mac/idx_heads*type_bits(profile["kv_index"])/8,
        f"{idx_mac / 1e9:.3f} GMAC/token at {idx_rate:g} MAC/cycle")
    add("top_k", "indexer top-k (partial sort over the scores)", tk_el * tk, sc_bytes,
        f"{tk_el / 1e3:.0f}k elements/token")

    # ---- sync + QPI per ubatch -----------------------------------------------------------
    sync = load_sync()
    key = model.key if model.key in sync.get("counts", {}) else None
    barriers = None
    if key:
        # per graph evaluation (one ubatch in PP): mainline node + pack barriers, op-inventory sec. 7
        m = sync["counts"][key]
        barriers = float(m.get("node_barriers", 0)) + float(m.get("pack_barriers", 0))
        if key == "dsv41":
            barriers -= MHC_SAVED_BARRIERS  # #47, scale by run_frac below
    if barriers is None:
        barriers = 85.0 * nl
    if model.kv.kind == "csa2" and ov.get("wo_a_r4", True) and profile.get("attn") == "q8_0" and U > 16:
        # #73, snb-q8_0.cpp:79-88: two barriers per slice in PP
        # versus the single pack/compute pass represented by the old inventory.
        barriers += 2 * (int(cfg["o_groups"]) - 1) * nl
    bar_us = float(target["sync"]["barrier_us"])
    add("sync", "barriers (hierarchical, per ubatch)", barriers * run_frac * bar_us * 1e-6 * C / U, 0.0,
        f"{barriers * run_frac:.0f} barriers per ubatch")
    q = pf["qpi"]
    qpi_bytes = q["activation_bytes_per_token_layer_per_hidden"] * model.hidden * nl * run_frac * q["remote_fraction"]
    comps.append({"key": "qpi", "label": "QPI activation exchange (design B, row-sharded)",
                  "cycles": 0.0, "bytes": qpi_bytes, "ms": 1e3 * qpi_bytes / (q["gbps_total"] * 1e9),
                  "bound": "qpi", "note": "assumed, see prefill.json"})

    total = sum(c["ms"] for c in comps)
    crit = max(comps, key=lambda c: c["ms"])
    return {"model": model.key, "n_prompt": N, "ubatch": U, "fa": fa, "components": comps,
            "ms_per_token": total, "tok_s": 1e3 / total, "prompt_s": total * N / 1e3,
            "critical": crit["key"], "run_frac": run_frac, "l_enc": l_enc}


def prefill_levers(model: Model, profile: dict[str, str], target: dict, pf: dict,
                   lengths=PREFILL_LENGTHS, base_fa: str = "new") -> list[dict]:
    """What-if table: each lever = an override of a kernel rate or of ubatch, on top of the base
    (base_fa 'new' = after #51, 'old' = opt-out comparison)."""
    levers = [
        ("fa", "FA prefill on shared q8_0 K/V rows (task 039, this PR)", dict(fa="new"), {}),
        ("q8_pp", "Q8_0 PP GEMM schedule at 7.30 MAC/cycle (#69 p0 ceiling 7.53)", {}, {"q8_0": 7.3}),
        ("mxfp4_v2", "MXFP4 GEMM v2: per-256 act. scales + int16 w-scales (+27 %, +5.9 % TG bytes)", {},
         {"mxfp4_gemm8": 12.6}),
        ("ub2048", "ubatch 512 -> 2048 (more tokens per expert, fewer GEMV tails)", dict(ubatch=2048), {}),
        ("idx_gemm", "indexer prefill at 7.8 MAC/cycle including conversion and reduction", {}, {"indexer": 7.8}),
        ("topk", "top-k by radix select instead of partial_sort", {}, {"top_k": 2.0}),
    ]
    if base_fa == "new":
        levers = levers[1:]
    rows = []
    for N in lengths:
        base = prefill_model(model, profile, N, target, pf, fa=base_fa)
        for key, label, kw, ov in levers:
            args = dict(fa=base_fa)
            args.update(kw)
            alt = prefill_model(model, profile, N, target, pf, overrides=ov, **args)
            rows.append({"lever": key, "label": label, "n_prompt": N,
                         "ms_before": base["ms_per_token"], "ms_after": alt["ms_per_token"],
                         "gain_pct": 100.0 * (base["ms_per_token"] / alt["ms_per_token"] - 1.0),
                         "prompt_s_saved": (base["ms_per_token"] - alt["ms_per_token"]) * N / 1e3})
    return rows


def render_prefill(model: Model, profile_name: str, profile: dict[str, str], target: dict, pf: dict,
                   lengths=PREFILL_LENGTHS, ubatch: int | None = None) -> str:
    out = [f"## prefill: {model.name} - profile `{profile_name}` - ubatch {ubatch or pf['ubatch']}", ""]
    for fa in ("old", "new"):
        res = [prefill_model(model, profile, N, target, pf, ubatch=ubatch, fa=fa) for N in lengths]
        hdr = "| component | " + " | ".join(f"{N // 1024}K" for N in lengths) + " | bound @128K | note |"
        out.append(f"### FA = {'per-row path (opt-out)' if fa == 'old' else 'task-039 path (default after #51)'}: ms per prompt token")
        out.append("")
        out.append(hdr)
        out.append("|---|" + "---:|" * len(lengths) + "---|---|")
        keys = [c["key"] for c in res[0]["components"]]
        i128 = lengths.index(131072) if 131072 in lengths else -1
        for i, k in enumerate(keys):
            c0 = res[0]["components"][i]
            vals = " | ".join(f"{r['components'][i]['ms']:.2f}" for r in res)
            bnd = res[i128]["components"][i]["bound"] if i128 >= 0 else ""
            out.append(f"| {c0['label']} | {vals} | {bnd} | {res[i128]['components'][i]['note']} |")
        out.append("| **total ms/token** | " + " | ".join(f"**{r['ms_per_token']:.2f}**" for r in res) + " | | |")
        out.append("| PP tok/s | " + " | ".join(f"{r['tok_s']:.1f}" for r in res) + " | | |")
        out.append("| whole prompt | " + " | ".join(
            f"{r['prompt_s'] / 60:.1f} min" if r["prompt_s"] >= 120 else f"{r['prompt_s']:.0f} s" for r in res)
            + " | | |")
        out.append("| critical component | " + " | ".join(r["critical"] for r in res) + " | | |")
        out.append("")
    for base_fa, title in (("old", "levers on top of opt-out (FA per-row path)"),
                           ("new", "remaining levers on top of default (task-039 FA path)")):
        rows = prefill_levers(model, profile, target, pf, lengths, base_fa)
        out.append(f"### {title}: modelled gain of the whole prefill")
        out.append("")
        out.append("| lever | " + " | ".join(f"{N // 1024}K" for N in lengths) + " | saved @128K |")
        out.append("|---|" + "---:|" * len(lengths) + "---:|")
        for key in dict.fromkeys(r["lever"] for r in rows):
            rr = [r for r in rows if r["lever"] == key]
            r128 = next((r for r in rr if r["n_prompt"] == 131072), rr[-1])
            out.append(f"| {rr[0]['label']} | " + " | ".join(f"{r['gain_pct']:+.1f} %" for r in rr)
                       + f" | {r128['prompt_s_saved'] / 60:.1f} min |")
        out.append("")
    return "\n".join(out)


def prefill_selftest(target: dict) -> list[tuple[str, bool]]:
    pf = load_prefill()
    checks = []
    ds = load_model("dsv41", None)
    gl = load_model("glm53", None)
    pds = build_profile(ds, "d26", {}, None, None)
    pgl = build_profile(gl, "q4k", {}, None, None)
    # expert column distribution: mean = U*k/E, pmf sums to 1
    c = expert_columns(512, 6, 384)
    checks.append(("prefill: DSV4.1 tokens/expert at ubatch 512 == 8", abs(c["mean"] - 8.0) < 1e-12))
    checks.append(("prefill: binomial pmf sums to 1", abs(sum(c["pmf"]) - 1.0) < 1e-9))
    # MXFP4 dispatch: 8 columns = one GEMM pass, 4 columns = the 4-column GEMV
    tab = pf["weights"]["mxfp4"]["cycles_per_1024_mac_col"]
    checks.append(("prefill: mxfp4 8 cols -> gemm8 rate", abs(mxfp4_cycles_per_mac(8, tab) * 1024 - tab["gemm8"]) < 1e-9))
    checks.append(("prefill: mxfp4 4 cols -> GEMV n=4", abs(mxfp4_cycles_per_mac(4, tab) * 1024 - tab["4"]) < 1e-9))
    for m, p, name in ((ds, pds, "DSV4.1"), (gl, pgl, "GLM-5.3")):
        old = [prefill_model(m, p, N, target, pf, fa="old")["ms_per_token"] for N in PREFILL_LENGTHS]
        new = [prefill_model(m, p, N, target, pf, fa="new")["ms_per_token"] for N in PREFILL_LENGTHS]
        checks.append((f"prefill: {name} new FA path never slower", all(b <= a for a, b in zip(old, new))))
        checks.append((f"prefill: {name} per-token cost grows with the prompt", all(x < y for x, y in zip(old, old[1:]))))
    # CED: DSV4.1 runs 21 of 40 layers on every prompt token at >= 8K
    r = prefill_model(ds, pds, 131072, target, pf)
    checks.append(("prefill: DSV4.1 CED encoder = 21 layers", r["l_enc"] == 21))
    # new FA per (head, visible key) at DK = DV = 512 ~ 512/7.36 + 512/8 + 2.5 cycles
    o = pf["attention"]["new"]
    per = 512 / o["kq_mac_per_cycle"] + 512 / o["pv_mac_per_cycle"] + o["softmax_cycles_per_head_key"]
    checks.append(("prefill: new FA ~136 cycles per (head, key) at 512/512", 130 < per < 140))
    return checks


# --------------------------------------------------------------------------------------
# M1 audit (task 064): execution roofline with per-op serialization, not a global max.
# The older profiles/placement scenarios remain checkpoint-shape comparisons.
# --------------------------------------------------------------------------------------

# #45 exact n=1 loop rates; IQ4_XS excludes super-block epilogue.
M1_R4_TG = {"mxfp4": 256/33.33, "q8_0": 128/25, "q4_k": 1024/131,
             "q4_0": 256/38.4, "iq4_nl": 256/57.25, "iq4_xs": 128/30.83,
             "q6_k": 1024/357.75}  # #74 full GCC block, arch/x86/repack.cpp:6964
INDEXER_TG_RATE = 4096 / 642.33  # #55 Q8_0 whole row, ops.cpp:15153; PP is 7.0
R4_NUMA_TYPES = ("q4_k", "q4_0", "iq4_nl", "iq4_xs", "q6_k")  # #49 + #54, repack.cpp:6595
MHC_SAVED_BARRIERS = 640  # #47, DSV4.1
FA_HC_CHUNK_ROWS = 512  # ggml-cpu/common.h, task 041
FA_HC_PARTIAL_HDR = 8   # floats, including alignment padding
# #75 exact GCC uiCA cycles per one key × 32 V values across the given heads.
# ops.cpp:9741,9851 and fa-q8_0-hc.h:209 dispatch the tail and full group.
FA_V_CYCLES = {4: (35.20, 29.50), 8: (64.0, 49.50)}


def decode_fa_grid(heads, dk, dv, threads, cores, segments, scan_sparse, old, *,
                   sinks=False, share_sparse_setup=False, cores_per_node=8):
    """Batch-1, one shared Q8 KV head. Each segment gives (grid rows, visible rows).

    Spread visible keys uniformly within a segment. Workers take strided items
    (ops.cpp); place the first worker on each physical core before using HT.
    Charge sibling work to the same core, and finish each phase on its slowest core.
    """
    block = min(heads, 8)
    while block > 1 and block * dv > 4096:  # common.h: 16 KiB VKQ budget
        block //= 2
    if block < 2:
        raise ValueError("decode FA model requires the shared-head Q8 kernel")
    units = math.ceil(heads / block)
    rows = sum(length for length, _ in segments)
    chunk_rows = rows if units >= threads else FA_HC_CHUNK_ROWS
    chunks = math.ceil(rows / chunk_rows)
    walk = [0.0] * cores
    prep = [0.0] * cores
    shared = scan_sparse and share_sparse_setup
    shared_q = shared and chunks > 1
    local_bytes = 0
    remote_bytes = 0
    q_readers = [set() for _ in range(units)]
    last_scan = [-1] * threads
    nonempty = 0
    # #45 KQ plus scalar expf/loop proxies; V is charged separately for 4-key groups.
    visible_cycles = dk * 44 / 256 + old["exp_cycles_per_key"] + old["loop_cycles_per_key"]
    v_cycles = 0.0
    # Q quantization, VKQ zeroing and the partial vector store (16 B/store cycle).
    q_cycles = dk * old["q_quant_cycles_per_value"]
    setup_cycles = (0 if shared_q else q_cycles) + 2 * dv * 4 / 16
    mask_cells = rows if shared else 0
    if shared_q:
        for unit in range(units):
            prep[(unit % threads) % cores] += min(block, heads - unit * block) * q_cycles
        # Charge one new read of the source Q, pessimistically from one node.
        remote_bytes += heads * dk * 4 if cores > cores_per_node else 0
    for chunk in range(chunks):
        begin = chunk * chunk_rows
        end = min(rows, begin + chunk_rows)
        offset = 0
        visible = 0.0
        for length, selected in segments:
            overlap = max(0, min(end, offset + length) - max(begin, offset))
            visible += overlap * selected / length
            offset += length
        nonempty += visible > 0
        if shared:
            if units < threads and threads % units == 0:
                # The producer rotates among the workers consuming this chunk.
                groups = threads // units
                owner = (chunk % groups) * units + (chunk // groups) % units
            else:
                owner = chunk % threads
            owner_node = (owner % cores) // cores_per_node
            # GCC 14.2.1 / llvm-mca 21.1.8 on Sandy Bridge: 487 cycles per
            # 200 empty eight-cell iterations, 2302 cycles per 200 emissions.
            # Round up and allow 32 cycles/chunk for setup and publication.
            prep[owner % cores] += 2.5 * math.ceil((end - begin) / 8) + 12 * visible + 32
            list_bytes = 64 * math.ceil(4 * (1 + visible) / 64)
            local_bytes += list_bytes
            # Treat the graph mask as if it were produced on node zero.
            if owner_node != 0:
                remote_bytes += 2 * (end - begin)
        for unit in range(units):
            worker = (chunk * units + unit) % threads
            core = worker % cores
            nh = min(block, heads - unit * block)
            rate_heads = 4 if nh <= 4 else 8
            tail, full = FA_V_CYCLES[rate_heads]
            grouped = 4 * (visible // 4)
            # Use the old one-key loop as the 1..3-key proxy. Softmax
            # rescale flushes may further reduce full-tile coverage.
            v_work = (grouped * full + (visible - grouped) * tail) * (dv / 32) * nh / rate_heads
            v_cycles += v_work
            cycles = nh * (visible * visible_cycles + setup_cycles) + v_work
            if shared:
                local_bytes += list_bytes
                if core // cores_per_node != owner_node:
                    remote_bytes += list_bytes
                if shared_q:
                    q_readers[unit].add(core)
            elif scan_sparse:
                # The per-worker list is cached by (mask row, ic0, ic1).
                if last_scan[worker] != chunk:
                    mask_cells += end - begin
                    cycles += (end - begin) * old["mask_cycles_per_key"]
                    last_scan[worker] = chunk
            else:
                masked = nh * (end - begin - visible)
                mask_cells += masked
                cycles += masked * old["mask_cycles_per_key"]
            walk[core] += cycles

    q_stride = 64 * math.ceil((16 * math.ceil(block * (dk / 32) * 4 / 16) +
                               block * (dk / 32) * 34) / 64) if shared_q else 0
    for unit, readers in enumerate(q_readers):
        source = (unit % threads) % cores
        local_bytes += q_stride * len(readers | {source})
        # Subsequent chunks reuse the same pack in the reader socket's LLC.
        remote_bytes += q_stride * len({c // cores_per_node for c in readers} - {source // cores_per_node})
    list_stride = 64 * math.ceil(4 * (1 + min(chunk_rows, sum(s for _, s in segments))) / 64)

    # Each head has a single ordered reduction. Two AVX multiplies and one
    # 32 B store per eight floats cost two issue cycles on SNB. Include one
    # S check per chunk, accumulator zeroing, scaling and the output copy.
    exp = old["exp_cycles_per_key"]
    per_head = chunks + nonempty * (2 * exp + 2 * dv / 8) + 3 * dv * 4 / 16
    if sinks:
        per_head += exp + dv * 4 / 16  # include the possible sink rescale
    reduce = [0.0] * cores
    for head in range(heads):
        reduce[(head % threads) % cores] += per_head
    return dict(rows=rows, visible=sum(s for _, s in segments), head_block=block,
                units=units, chunk_rows=chunk_rows, chunks=chunks, nonempty_chunks=nonempty,
                items=units * chunks, walk_cores=min(cores, units * chunks),
                mask_cells=round(mask_cells), setup_core_cycles=max(prep),
                setup_scratch_bytes=(63 + chunks * list_stride + units * q_stride) if shared else 0,
                setup_local_bytes=local_bytes, setup_remote_bytes=remote_bytes,
                v_cycles=v_cycles, walk_core_cycles=max(walk), merge_core_cycles=max(reduce),
                partial_bytes=units * block * chunks * (FA_HC_PARTIAL_HDR + dv) * 4,
                partial_write_bytes=units * block * chunks * (2 + dv) * 4,
                partial_read_bytes=heads * (nonempty * (2 + dv) + chunks - nonempty) * 4)


def decode_fa_layers(model, ctx, threads, cores, sparse_fa, old, ubatch, share_sparse_setup=False, cores_per_node=8):
    cfg = model.extra["cfg"]
    heads = cfg["num_attention_heads"]
    dk = model.kv.latent_dim
    if model.kv.kind == "mla_dsa":
        visible = min(ctx, model.kv.index_topk)
        rows = 256 * math.ceil(ctx / 256)  # llama_kv_cache::get_n_kv
        grid = decode_fa_grid(heads, dk, cfg["kv_lora_rank"], threads, cores,
                              [(rows, visible)], sparse_fa and visible < rows, old,
                              share_sparse_setup=share_sparse_setup, cores_per_node=cores_per_node)
        return [dict(layers=model.n_layers, **grid)]

    # DSV4.1: [raw SWA cache | gathered top-k]. Use the full used high-water
    # mark of the padded ring. Place the live window at the end of the raw
    # cache to model the chunk that can contain both raw and gathered rows.
    swa = min(ctx, model.kv.swa_window)
    raw = 256 * math.ceil(min(ctx, model.kv.swa_window + ubatch) / 256)
    ratios = cfg["compress_ratios"][:model.n_layers]
    gathered = Counter(min(ctx // r, model.kv.index_topk) if r else 0 for r in ratios)
    grids = []
    for selected, layers in gathered.items():
        segments = [(raw - swa, 0), (swa, swa)] if raw > swa else [(swa, swa)]
        if selected:
            segments.append((selected, selected))
        grid = decode_fa_grid(heads, dk, dk, threads, cores, segments, False, old, sinks=True)
        grids.append(dict(layers=layers, **grid))
    return grids


def numa_head_is_local(model: Model, profile: dict, enabled: bool) -> bool:
    # Tied embeddings and unsupported layouts keep the single-copy interleaved path.
    return enabled and bool(model.comp("head").store()) and profile["head"] in ("q8_0", "q6_k", "f16", "f32")


def m1_tg(model: Model, preset: str, ctx: int, target: dict, *, threads: int = 32,
          packed_numa: bool = True, r4_numa: bool = True, kv_local: bool = True, head_local: bool = True,
          imbalance_us: float = 0.0,
          barrier_savings: int = 0, index_rate: float | None = None,
          sparse_fa: bool = True, mhc_fused: bool = True, share_sparse_setup: bool = False) -> dict:
    """Target projection under --numa replicate with sufficient RAM for dense and KV replicas.

    DRAM cache reuse of repeated FA loads is unknown: charge between one physical
    read and all head-block reads. Source-node QPI is an interleaved estimate;
    first-touch concentration is reported separately. No HT compute multiplier.
    """
    p = build_profile(model, preset, {}, "q8_0", None)
    head_local = numa_head_is_local(model, p, head_local)
    c = compute_cost(model, p, ctx, "sparse")
    n = target["machine"]["nodes"]
    cores = min(threads, n * target["machine"]["cores_per_socket"])
    C = cores * target["machine"]["clock_ghz_all_core"] * 1e9
    bw = target["memory"]["bw_total_gbps"] * 1e9
    link = target["remote"]["bw_all_cores_serving_one_node_gbps"] * 1e9
    pf, comp = load_prefill(), load_compute()
    idx_heads = model.extra["cfg"].get("index_n_heads", 32)
    grids = decode_fa_layers(model, ctx, threads, cores, sparse_fa, pf["attention"]["old"], pf["ubatch"],
                             share_sparse_setup, target["machine"]["cores_per_socket"])
    components = []

    def add(key, b, cycles, remote_fraction=0.0):
        local = b * (1 - remote_fraction) / n
        remote = b * remote_fraction / n
        dram = 1e3 * b / bw
        qpi = 1e3 * remote / link
        cpu = 1e3 * cycles / C
        # Interleaved source bound, assuming overlap. Serial bound is also given.
        time = max(dram, qpi, cpu)
        components.append(dict(key=key, logical_bytes=b, local_bytes_node=local,
                               remote_bytes_node=remote, dram_ms=dram, qpi_ms=qpi,
                               compute_ms=cpu, ms=time,
                               serial_ms=max(dram+qpi, cpu),
                               bound=max(("DRAM", dram), ("QPI", qpi), ("compute", cpu), key=lambda x: x[1])[0]))

    for row in c.rows:
        key = row["key"]
        typ = p.get(row["cls"], "bf16")
        if key == "attn_core":
            row_bytes = model.kv.latent_dim * type_bits("q8_0") / 8
            b = sum(g["layers"] * g["visible"] * row_bytes for g in grids)
            walk = sum(g["layers"] * g["walk_core_cycles"] for g in grids)
            add(key, b, walk * cores, 0 if kv_local else .75)
            components[-1]["head_block_reads_bytes"] = sum(
                g["layers"] * g["visible"] * g["units"] * row_bytes for g in grids)
            prep = sum(g["layers"] * g["setup_core_cycles"] for g in grids)
            if prep:
                local = sum(g["layers"] * g["setup_local_bytes"] for g in grids)
                remote = sum(g["layers"] * g["setup_remote_bytes"] for g in grids)
                add("fa_shared_setup", local + remote, prep * cores, remote / (local + remote))
                setup = components[-1]
                # Charge coherence serially with setup compute. Concentrate all traffic
                # on one source link and use one socket's bandwidth for local transfers.
                setup["qpi_ms"] = 1e3 * remote / link
                setup["dram_ms"] = 1e3 * local / (bw / n)
                setup["local_bytes_node"] = local
                setup["remote_bytes_node"] = remote
                setup["ms"] = setup["serial_ms"] = setup["compute_ms"] + setup["qpi_ms"] + setup["dram_ms"]
                setup["bound"] = "serial setup"
            merge = sum(g["layers"] * g["merge_core_cycles"] for g in grids)
            add("fa_merge", 0, merge * cores)  # cache-resident partials; cold sensitivity below
        elif key == "indexer_scan":
            # One K-row read, but every head dots it (#16); v2 counted one head.
            elems = c.kv["index_read_elems"]
            if model.kv.kind == "csa2":
                # candidate source itself scores the entire prefix, only consumers capped.
                cfg = model.extra["cfg"]
                source = cfg["candidate_source_layer_id"]
                full = ctx / (cfg["compress_ratios"][source] or 1)
                cap = cfg["candidate_topk_blocks"] * cfg["candidate_block_size"]
                elems += max(0, full-cap)*model.kv.index_head_dim
            macs = elems * idx_heads
            add(key, elems*type_bits("q8_0")/8, macs / (index_rate or INDEXER_TG_RATE),
                0 if kv_local else .75)
        elif row["params"]:
            r4 = typ in M1_R4_TG
            if typ == "q8_0" and not packed_numa:
                r4 = False
            interleaved = not head_local if key == "head" else typ in R4_NUMA_TYPES and not r4_numa
            remote = (n - 1) / n if interleaved else 0.0
            if r4:
                cycles = row["params"] / M1_R4_TG[typ]
            else:
                tc = type_cycles(comp, typ, "lut")
                cycles = row["params"] * (tc["cycles_per_32w"] + tc["lut_cycles_per_32w"]) / 32
            add(key, row["bytes"], cycles, remote)
    # #62 shards the table by row. Charge the row result exchange conservatively
    # at the old remote-byte proxy; residency and fetch/merge timing are separate.
    add("engram_rows", c.totals["random_bytes"], 0, .75)
    idx = next(r for r in components if r["key"] == "indexer_scan")
    scored_rows = idx["logical_bytes"] / (type_bits("q8_0")/8 * model.kv.index_head_dim)
    add("top_k", scored_rows*pf["graph_bytes"]["score_bytes_per_element"],
        scored_rows*pf["top_k"]["cycles_per_element"])
    if model.kv.kind == "mla_dsa":
        add("mask", ctx*model.n_layers*pf["graph_bytes"]["glm_mask_bytes_per_cell"], 0)
    # Pack reuse is real but its ideal distinct-input count is not: #23 tiny
    # graph reductions 28-41%, including the required MMID mapping barrier.
    # Use midpoint 34.5% for eligible generic packs; #17 saves 3 barriers per MXFP4 layer.
    entry = load_sync()["counts"][model.key]
    fused = model.n_moe_layers if p["experts"] == "mxfp4" else 0
    node = entry["node_barriers"] - 2 * fused
    pack = entry["pack_barriers"] - fused
    # R4 extra buffers pack into private wdata, outside the generic slot cache.
    # Before #42 dense Q8_0 is generic; after #42 mostly R4. GLM Q4_K is R4.
    generic_frac = (.15 if packed_numa else .65) if model.key == "dsv41" else .15
    pack = round(pack * (1 - .345*generic_frac))
    # The historical inventory counts graph/pack barriers. FA has a work
    # setup barrier before the walk and #66 adds one before reduction.
    count = max(0, node + pack + entry["split_end_barriers"] + 2 * model.n_layers - barrier_savings
                - (MHC_SAVED_BARRIERS if model.key == "dsv41" and mhc_fused else 0))
    sync_ms = count * target["sync"]["barrier_us"] / 1000
    imbalance_ms = count * imbalance_us / 1000
    # Same activation exchange approximation as v2 rows, independent of weight traffic.
    qpi_ms = 1e3 * (2 * model.n_layers * 2 * model.hidden * 4 + swiglu_act_bytes(c) * (n-1)/n) / (target["remote"]["bw_8thread_one_hop_gbps"] * 1e9)
    total = sum(r["ms"] for r in components) + sync_ms + imbalance_ms + qpi_ms
    serial = sum(r["serial_ms"] for r in components) + sync_ms + imbalance_ms + qpi_ms
    a = next(r for r in components if r["key"] == "attn_core")
    fa_uncached = a["head_block_reads_bytes"]
    writes = sum(g["layers"] * g["partial_write_bytes"] for g in grids)
    reads = sum(g["layers"] * g["partial_read_bytes"] for g in grids)
    fa_worst_ms = max(a["compute_ms"], (fa_uncached + writes)/bw*1e3,
                      fa_uncached*(0 if kv_local else .75)/n/link*1e3)
    reduce = next(r for r in components if r["key"] == "fa_merge")
    cold_merge_ms = max(reduce["ms"], reads/bw*1e3)
    ideal = sum(r["logical_bytes"] for r in components)/bw*1e3
    # #62: GGML_NUMA_REPL_KV defaults on (ggml-cpu/numa-repl.cpp:1412).
    ram = c.ram["engram_table_bytes"]/n+c.ram["kv_bytes_at_ctx"]/(1 if kv_local else n)
    for cls, params in c.ram["store_params_by_class"].items():
        typ = p.get(cls,"bf16")
        one_copy = cls in ("experts", "embed", "head") or (typ in R4_NUMA_TYPES and not r4_numa)
        ram += params * type_bits(typ)/8 / (n if one_copy else 1)
    return dict(model=model.key, ctx=ctx, threads=threads, components=components, ram_bytes_node=ram,
                barriers=count, sync_ms=sync_ms, imbalance_ms=imbalance_ms,
                activation_qpi_ms=qpi_ms, ms=total, tps=1000/total,
                serial_ms=serial, uncached_fa_ms=total+(fa_worst_ms-a["ms"])+(cold_merge_ms-reduce["ms"]),
                ideal_ms=ideal, ideal_tps=1000/ideal, head_block=grids[0]["head_block"], fa_grids=grids,
                first_touch_qpi_ms=sum(r["remote_bytes_node"]*n/link*1e3 for r in components
                                       if r["key"] in ("attn_core", "indexer_scan", "engram_rows")))


def m1_pp(model: Model, preset: str, target: dict, ubatch: int, *, packed_numa=True,
          r4_numa=True, kv_local=True, head_local=True, fa="new", overrides=None,
          ctx=131072, threads=32) -> dict:
    """Use #39's component model, with actual M1 kernel rates and Q8 KV."""
    p = build_profile(model, preset, {}, "q8_0", None)
    ov = {"wo_a_r4": packed_numa}
    if not packed_numa:
        ov["q8_0"] = 4.83
    ov.update(overrides or {})
    result = prefill_model(model, p, ctx, target, load_prefill(), ubatch, fa, ov, threads=threads)
    result["threads"] = threads  # same 32 physical cores; no calibrated HT PP speedup
    n = target["machine"]["nodes"]
    link = target["remote"]["bw_all_cores_serving_one_node_gbps"] * 1e9
    for c in result["components"]:
        remote = 0.75 if model.key == "glm53" and not r4_numa and c["key"] in ("w_q4_k", "experts") else 0
        if c["key"] == "head" and not numa_head_is_local(model, p, head_local):
            remote = (n - 1) / n
        if c["key"] in ("fa", "indexer") and not kv_local:
            remote = .75  # one logical K row/query; cache residency is unmeasured
        if c["key"] == "qpi":
            remote = 1.0
        c["local_bytes_node"] = c["bytes"]*(1-remote)/n
        c["remote_bytes_node"] = c["bytes"]*remote/n
        if remote and c["key"] != "qpi":
            qpi_ms = 1000*c["remote_bytes_node"]/link
            if qpi_ms > c["ms"]:
                c["ms"], c["bound"] = qpi_ms, "QPI"
    result["ms_per_token"] = sum(c["ms"] for c in result["components"])
    result["tok_s"] = 1000/result["ms_per_token"]
    result["prompt_s"] = result["ms_per_token"]*result["n_prompt"]/1000
    return result


def m1_selftest(target: dict) -> list[tuple[str, bool]]:
    ds, gl = load_model("dsv41", None), load_model("glm53", None)
    a = m1_tg(ds, "d26", 131072, target)
    b = m1_tg(gl, "q4k", 131072, target)
    k = next(r for r in b["components"] if r["key"] == "indexer_scan")
    expected = gl.kv.index_read_elems(131072)*gl.extra["cfg"]["index_n_heads"] / INDEXER_TG_RATE / (32*2.9e9)*1000
    pf = load_prefill()
    old = pf["attention"]["old"]
    def grid(rows, threads):
        return decode_fa_grid(64, 576, 512, threads, min(32, threads), [(rows, rows)], False, old)
    one, two = grid(512, 32), grid(513, 32)
    glm_grid, = b["fa_grids"]
    ds_pp = m1_pp(ds, "d26", target, 512)
    gl_pp = m1_pp(gl, "q4k", target, 512)
    def op(budget, key):
        return next(c for c in budget["components"] if c["key"] == key)

    return [("M1: indexer scores all 32 heads at the #55 whole-row rate", math.isclose(k["compute_ms"], expected)),
            ("M1: #75 V cycles include a four-key group and one-key tail",
             grid(5, 32)["v_cycles"] == 8 * 16 * (4 * 49.50 + 64.0) and
             decode_fa_grid(4, 576, 512, 32, 32, [(5, 5)], False, old)["v_cycles"] ==
             16 * (4 * 29.50 + 35.20)),
            ("M1: #73 TG attention uses R4 across all Q8 weights without extra traffic",
             math.isclose(op(a, "attn")["compute_ms"], ds.comp("attn").params / (128/25 * 32 * 2.9e9) * 1000)),
            ("M1: #73 PP adds seven slice pairs of barriers",
             math.isclose(op(ds_pp, "sync")["ms"] -
                          op(m1_pp(ds, "d26", target, 512, overrides={"wo_a_r4": False}), "sync")["ms"],
                          2 * 7 * ds.n_layers * ds_pp["run_frac"] * target["sync"]["barrier_us"] / (1000 * 512))),
            ("M1: #66 split only with fewer units than workers",
             grid(513, 8)["chunks"] == 1 and one["chunks"] == 1 and two["chunks"] == 2),
            ("M1: #66 extra partial per head at row 513",
             two["partial_bytes"] == 2 * one["partial_bytes"] == 2 * 64 * (8 + 512) * 4 and
             two["merge_core_cycles"] - one["merge_core_cycles"] == 2 * (1 + 2 * old["exp_cycles_per_key"] + 2 * 512 / 8)),
            ("M1: padded raw SWA and gathered rows use distinct grids",
             [(g["layers"], g["rows"], g["visible"], g["nonempty_chunks"], g["walk_cores"]) for g in a["fa_grids"]] ==
             [(2, 768, 128, 1, 16), (38, 1280, 640, 2, 24)]),
            ("M1: empty chunks read just S during the merge",
             a["fa_grids"][0]["partial_read_bytes"] == 64 * (2 + 512 + 1) * 4),
            ("M1: GLM scans mask once per head block across all absolute chunks",
             glm_grid["head_block"] == 8 and glm_grid["chunks"] == 256 and
             glm_grid["mask_cells"] == 8 * 131072 and glm_grid["visible"] == 2048),
            ("M1: no extra physical compute or bandwidth at 64 threads",
             all(math.isclose(base["ms"], m1_tg(m, p, 131072, target, threads=64)["ms"])
                 for m, p, base in ((ds, "d26", a), (gl, "q4k", b))) and
             grid(4096, 32)["walk_core_cycles"] == grid(4096, 64)["walk_core_cycles"]),
            ("M1: #62 replicas remove remote KV reads and increase resident bytes",
             all(op(b, key)["remote_bytes_node"] == 0 for key in ("attn_core", "indexer_scan")) and
             m1_tg(gl, "q4k", 131072, target, kv_local=False)["ram_bytes_node"] < b["ram_bytes_node"]),
            ("M1: fused MoE reduces barriers", a["barriers"] < 4004-3*40),
            ("M1: Q8 KV bytes per row", math.isclose(k["logical_bytes"], gl.kv.index_read_elems(131072)*34/32)),
            ("M1: FA cold repetition >= best", a["uncached_fa_ms"] >= a["ms"]),
            ("M1: prefill default is new", prefill_model(ds, build_profile(ds,"d26",{},"q8_0",None),8192,target,load_prefill())["fa"] == "new"),
            ("M1: R4 Q4_K opt-in removes PP remote weight bytes", next(c for c in m1_pp(gl,"q4k",target,512,r4_numa=True)["components"] if c["key"]=="experts")["remote_bytes_node"] == 0),
            ("M1: R4 Q4_K opt-in cannot worsen PP model", m1_pp(gl,"q4k",target,512,r4_numa=True)["prompt_s"] <= m1_pp(gl,"q4k",target,512,r4_numa=False)["prompt_s"]),
            ("M1: #47 saves precisely 640 barriers", m1_tg(ds,"d26",131072,target,mhc_fused=False)["barriers"]-a["barriers"] == 640),
            ("M1: sparse decode saves head scans at 32T", b["ms"] < m1_tg(gl,"q4k",131072,target,sparse_fa=False)["ms"]),
            ("M1: row splitting improves both TG presets by at least 1% at unchanged RAM and logical bytes",
             all(old["ms"] >= 1.01 * new["ms"] and old["ideal_ms"] == new["ideal_ms"] and
                 old["ram_bytes_node"] == new["ram_bytes_node"] and op(old, "head")["remote_bytes_node"] > 0
                 for old, new in ((m1_tg(ds, "d26", 131072, target, head_local=False), a),
                                  (m1_tg(gl, "q4k", 131072, target, head_local=False), b)))),
            ("M1: standalone Q8_0 and Q6_K heads read locally in TG and PP",
             all(op(budget, "head")["remote_bytes_node"] == 0 for budget in (a, b, ds_pp, gl_pp))),
            ("M1: #69/#58 and #74 full-loop rates",
             all(math.isclose(pf["weights"][t]["mac_per_cycle"], macs/cycles)
                 for t, macs, cycles in (("q8_0", 512, 75.75), ("q4_k", 8192, 717), ("q6_k", 4096, 824.25))) and
             math.isclose(op(gl_pp, "head")["cycles"], gl.comp("head").params / (1024/357.75) / 131072)),
            ("M1: #58 expert GEMV fallback matters around 16 columns",
             op(gl_pp, "experts")["cycles"] > op(m1_pp(gl, "q4k", target, 2048), "experts")["cycles"]),
            ("M1: sharing sparse mask/Q setup preserves the grid and saves at least 1% TG",
             m1_tg(gl, "q4k", 131072, target, share_sparse_setup=True)["fa_grids"][0]["mask_cells"] == 131072 and
             m1_tg(gl, "q4k", 131072, target, share_sparse_setup=True)["ms"] <= b["ms"] / 1.01),
            ("M1: dense MTP KV work grows with context",
             m1_workloads("glm53", "q4k", target, ctx=131072)["spec"][0]["dense_draft_fa_ms"] >
             m1_workloads("glm53", "q4k", target, ctx=4096)["spec"][0]["dense_draft_fa_ms"] > 0),
            ("M1: PP HT shares port budget", m1_pp(ds,"d26",target,512,ctx=4096,threads=64)["tok_s"] ==
             m1_pp(ds,"d26",target,512,ctx=4096,threads=32)["tok_s"])]



def m1_levers(model: Model, preset: str, target: dict) -> dict:
    """Independent, non-additive sensitivities at 128K / 32T / U512."""
    def tg(**kw):
        return m1_tg(model, preset, 131072, target, **kw)

    def pp(**kw):
        return m1_pp(model, preset, target, 512, **kw)

    base, prompt = tg(), pp()
    def gain(new, old):
        return 100 * (old / new - 1)

    tg_alts = {
        "output_head_interleaved": tg(head_local=False),
        "fa_shared_sparse_setup": tg(share_sparse_setup=True),
        "indexer_fp32_ceiling": tg(index_rate=8),
        # Task 107, Q8_0, 4096 MAC per key. Charge 16 head pairs per tile
        # plus one conversion. See docs/research/indexer-inclusive-rates.md.
        "indexer_task107_current": tg(index_rate=4096 / (226 * 16 / 6 + 43.5)),
        "indexer_task107_gcc": tg(index_rate=4096 / (141.5 * 16 / 4 + 52)),
        "indexer_task107_asm": tg(index_rate=4096 / (140 * 16 / 4 + 4 * 9.5)),
        "063_router": tg(barrier_savings=8*model.n_layers),
        "066_rmsnorm_pack": tg(barrier_savings=model.n_layers),
        "all_barriers_removed": tg(barrier_savings=base["barriers"]),
    }
    pp_alts = {
        "043_q8_8mac": pp(overrides={"q8_0": 8.0}),
        "q8_7_3mac": pp(overrides={"q8_0": 7.3}),
        "q8_7_53mac": pp(overrides={"q8_0": 512/68}),
        "068_q4k_11mac": pp(overrides={"q4_k": 11.0, "expert_q4_k": 11.0}),
        "indexer_2x": pp(overrides={"indexer": 14.0}),
        "indexer_7_8mac": pp(overrides={"indexer": 7.8}),
        "indexer_fp32_ceiling": pp(overrides={"indexer": 8}),
        # Four keys x two queries per pass, conversion shared by eight queries.
        "indexer_task107_current": pp(overrides={"indexer": 4096 / (4 * 149.5 + 64 / 8)}),
        "indexer_task107_gcc": pp(overrides={"indexer": 4096 / (4 * 138.75 + 52 / 8)}),
        "indexer_task107_asm": pp(overrides={"indexer": 4096 / (4 * 138 + 4 * 9.5 / 8)}),
        "fa_2x_dot": pp(overrides={"fa_kq": 14.72, "fa_pv": 16.0}),
        "fa_fp32_ceiling_and_shared_dequant": pp(overrides={"fa_kq": 8, "fa_dequant_fraction": .5}),
        # Task 106 prototype: 128 MAC per 17.50 cycles (GCC, uiCA SNB).
        # Reuse avoids one of two producers on eligible rows. Keep this as an
        # optimistic sensitivity because the prototype fell below the 1% gate.
        "fa_task106_measured_prototype": pp(overrides={"fa_kq": 128 / 17.50, "fa_dequant_fraction": .5}),
        "fa_task106_reuse_only": pp(overrides={"fa_dequant_fraction": .5}),
        "q6_plain_parity": pp(overrides={"q6_k": 5.68}),
    }
    return {
        "tg_gain_pct": {k: gain(v["ms"], base["ms"]) for k,v in tg_alts.items()},
        "fa_shared_sparse_setup_saved_ms": base["ms"] - tg_alts["fa_shared_sparse_setup"]["ms"],
        "pp_gain_pct": {k: gain(v["ms_per_token"], prompt["ms_per_token"]) for k,v in pp_alts.items()},
        "fa_cache_reuse_gain_pct": gain(base["ms"], base["uncached_fa_ms"]),
        "straggler_gain_pct": gain(tg(imbalance_us=.5)["ms"], base["ms"]),
        "head_row_split_extra_bytes_node": base["ram_bytes_node"] - tg_alts["output_head_interleaved"]["ram_bytes_node"],
    }


def m1_workloads(model_key: str, preset: str, target: dict, ctx: int = 131072) -> dict:
    # All-local workload roofline, distinct from M1 TG (head placement, FA
    # mask scans, sync counts, candidate prefix, and cache overlap uncertain).
    cost, sync, comp = _recommended_setup(model_key, preset, ctx, target)
    method = "dspark" if model_key == "dsv41" else "mtp"
    streams = [tg_placement_v2(cost, target, sync, comp, 1, "rows", streams=n,
                               use_batch_roofline=True) for n in (1,2,3,4)]
    def depth(d, alpha):
        r = spec_tg(cost, target, sync, comp, method, d, alpha, 1, "rows", reuse=.5)
        return {"d": d, "alpha": alpha, "verify_ms": r["verify"]["t"]*1000,
                "draft_ms": r["draft"]["t"]*1000, "dense_draft_fa_ms": r["draft"].get("dense_fa_ms", 0.0),
                "tps": r["tps"], "speedup": r["speedup"]}

    return {"streams": [{"n": n, "aggregate_tps": r["tg_tps"], "each_tps": r["tg_tps"]/n}
                        for n,r in enumerate(streams,1)],
            "spec": [depth(d, .7) for d in (1, 2, 3)],
            "spec_sensitivity": [depth(d, alpha) for alpha in (.5, .85) for d in (1, 2, 3)]}

def load_target(path: Path = TARGET_JSON) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
    ap.add_argument("--target", type=Path, default=TARGET_JSON, help="machine constants (stock or calibrated target.json)")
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
    ap.add_argument("--m1-budget", action="store_true", help="TG/PP budget with the task 092 decode grid")
    ap.add_argument("--selftest", action="store_true", help="assert against docs/research/models.md")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--no-v2", action="store_true",
                    help="omit sections 6-8 so the report is exactly v1's (regression check)")
    # ---- v2 knobs (task 021) ----------------------------------------------------
    ap.add_argument("--expert-replicas", default="all",
                    help="copies of every routed expert, on r distinct nodes (1, 2, 4, or 'all' "
                         "to show every r; default all)")
    ap.add_argument("--routing", default="owner", choices=list(ROUTING_POLICIES) + ["rows"],
                    help="which holder computes an active expert (default owner)")
    ap.add_argument("--prior", default="uniform", choices=["uniform", "zipf"],
                    help="routing prior for E[max] (default uniform)")
    ap.add_argument("--zipf-s", type=float, default=1.0, help="Zipf exponent for --prior zipf")
    ap.add_argument("--barrier", default="hier", choices=list(BARRIER_MODES),
                    help="barrier cost model for the sync term (default hier = 1.25 us)")
    ap.add_argument("--threads", type=int, default=None,
                    help="threads for the flat barrier (default 32; 64 = with HT)")
    ap.add_argument("--scales", default="lut", choices=list(SCALE_MODES),
                    help="fp16-scale LUT (today) or fp32 repacked scales (target)")
    ap.add_argument("--src1-pack-reuse", action="store_true",
                    help="task 018: drop the pack barriers that share src1")
    ap.add_argument("--tiny-node-fusion", nargs="?", type=int, const=3, default=None,
                    metavar="K", help="divide the per-token barrier count by K (default 3)")
    ap.add_argument("--sync-counts", metavar="NODE,PACK",
                    help="barrier counts for a model with no inventory in sync.json")
    ap.add_argument("--streams", default="",
                    help="parallel decode streams to model as ONE ubatch (task 036): "
                         "e.g. 1,2,3 or all. Default: no streams section")
    ap.add_argument("--mc-samples", type=int, default=100_000,
                    help="Monte-Carlo samples for E[max] (default 100000)")
    ap.add_argument("--seed", type=int, default=1, help="RNG seed for Monte-Carlo (default 1)")
    ap.add_argument("--prefill", default=None, metavar="N[,N...]|all",
                    help="task 039: long-prompt prefill model (ms per prompt token per component, levers) "
                         "for a prompt of N tokens; 'all' = 8K,32K,128K,256K")
    ap.add_argument("--ubatch", type=int, default=None, help="ubatch for --prefill (default prefill.json)")
    ap.add_argument("--kv-placement", action="store_true",
                    help="task 055: KV cache placement table (x1 / interleave / replicate / kv_range) for DSV4.1 "
                         "d26 and GLM-5.3 q4k at 8K and 128K, sparse and dense KV path, and exit")
    ap.add_argument("--scenarios", action="store_true",
                    help="print the task-021 item-4 scenario grid (scenarios.json) and exit")
    ap.add_argument("--spec", metavar="D,A",
                    help="speculative decoding (task 031): draft length D, per-position acceptance A "
                         "-> verify + drafter bytes/token and t/s at the task-021 target config "
                         "(experts x1 rows, hier barrier, Q8 KV; all-local projection)")
    ap.add_argument("--spec-method", default="auto", choices=list(SPEC_METHODS),
                    help="drafter for --spec: dspark (DSV4.1), mtp (GLM-5.3), ngram; auto = per model")
    ap.add_argument("--spec-expert-reuse", type=float, default=0.0, metavar="R",
                    help="--spec/--spec-grid: token-to-token expert reuse in [0,1] (0 = independent "
                         "routing, the upper bound on the verify batch's expert union)")
    ap.add_argument("--spec-grid", action="store_true",
                    help="print the task-031 tables: DSpark / MTP / n-gram t/s vs draft length x "
                         "acceptance, break-even acceptance, per-op cost(n)/cost(1)")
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
    if args.m1_budget:
        target = load_target(args.target)
        out = {}
        for key, preset in (("dsv41", "d26"), ("glm53", "q4k")):
            model = load_model(key, None)
            out[key] = {"tg": [m1_tg(model, preset, ctx, target, threads=t)
                                for ctx in (4096,32768,131072) for t in (32,64)],
                        "pp": [m1_pp(model,preset,target,u,ctx=ctx,threads=t)
                               for ctx in (4096,32768,131072) for t in (32,64) for u in (512,2048)],
                        "placement_and_fa_optout_tg": m1_tg(model,preset,131072,target,packed_numa=False,r4_numa=False,kv_local=False,mhc_fused=False,sparse_fa=False),
                        "placement_and_fa_optout_pp": m1_pp(model,preset,target,512,packed_numa=False,r4_numa=False,kv_local=False,fa="old"),
                        "levers": m1_levers(model,preset,target),
                        "workloads_all_local": m1_workloads(key,preset,target),
                        "workloads_short_context": m1_workloads(key,preset,target,ctx=4096)}
        print(json.dumps(out, indent=2))
        return 0
    if args.kv_placement:
        print(render_kv_placement(load_target(args.target)))
        return 0
    if args.scenarios:
        target = load_target(args.target)
        cspec = load_scenarios()
        rows = scenario_table(cspec, target, load_sync(), load_compute(),
                              samples=args.mc_samples, seed=args.seed)
        if args.json:
            print(json.dumps(rows, indent=2, default=float))
        else:
            print(render_scenarios(rows, target))
        return 0
    if args.spec_grid:
        print(render_spec(load_target(args.target), samples=min(args.mc_samples, 20_000), seed=args.seed,
                          reuses=(0.0, args.spec_expert_reuse) if args.spec_expert_reuse else (0.0, 0.5)))
        return 0
    if args.spec:
        target = load_target(args.target)
        try:
            d_s, a_s = args.spec.split(",")
            n_draft, alpha = int(d_s), float(a_s)
        except ValueError:
            raise SystemExit("--spec needs D,A (e.g. 3,0.7)")
        key = args.model or "dsv41"
        preset = args.profile or ("d26" if key == "dsv41" else "q4k")
        ctx = args.ctx if args.ctx is not None else int(target["defaults"]["ctx"])
        cost, sync, cp = _recommended_setup(key, preset, ctx, target)
        r = spec_tg(cost, target, sync, cp, args.spec_method, n_draft, alpha, 1, "rows",
                    samples=min(args.mc_samples, 20_000), seed=args.seed,
                    reuse=args.spec_expert_reuse)
        if args.json:
            print(json.dumps(r, indent=2, default=float))
        else:
            v, dr = r["verify"], r["draft"]
            print(f"{key} {preset} ctx {ctx:,} {r['method']} d={n_draft} a={alpha:g}: "
                  f"{r['tokens_per_step']:.2f} tokens/step, verify n={v['n']} {v['t'] * 1e3:.1f} ms "
                  f"(experts/layer {v['union_experts']:.1f}, E[max] {v['e_max']:.2f}, "
                  f"{v['bytes_per_node'] / GB:.2f} GB/node, sync {v['t_sync'] * 1e3:.1f} ms), "
                  f"draft {dr['t'] * 1e3:.1f} ms ({dr['bytes_total'] / GB:.2f} GB) -> "
                  f"{r['tps']:.2f} t/s vs {r['base_tps']:.2f} batch-1 ({r['speedup']:.2f}x), "
                  f"{r['bytes_per_token'] / GB:.2f} GB/token vs {r['base_bytes_per_token'] / GB:.2f}")
        return 0
    if args.fetch_gguf_header:
        out = REPO_ROOT / "tmp" / (args.fetch_gguf_header.rsplit("/", 1)[-1] + ".header.gguf")
        rc = fetch_gguf_header(args.fetch_gguf_header, out)
        print(f"now: python tools/costmodel.py --gguf {out.relative_to(REPO_ROOT)} --ctx 8192")
        return rc

    target = load_target(args.target)
    if args.prefill:
        pf = load_prefill()
        lengths = PREFILL_LENGTHS if args.prefill == "all" else tuple(
            int(x.lower().replace("k", "")) * (1024 if "k" in x.lower() else 1) for x in args.prefill.split(","))
        model = load_model(args.model or "dsv41", args.config)
        preset = args.profile or ("d26" if model.kv.kind == "csa2" else "q4k")
        profile = build_profile(model, preset, {}, args.kv, args.engram_table)
        if args.json:
            res = {str(N): {fa: prefill_model(model, profile, N, target, pf, ubatch=args.ubatch, fa=fa)
                            for fa in ("old", "new")} for N in lengths}
            res["levers"] = prefill_levers(model, profile, target, pf, lengths)
            res["levers_after_039"] = prefill_levers(model, profile, target, pf, lengths, "new")
            print(json.dumps(res, indent=2, default=float))
        else:
            print(render_prefill(model, preset, profile, target, pf, lengths, args.ubatch))
        return 0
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

    v2_lines: list[str] = []
    v2_json: dict | None = None
    if not args.no_v2:
        sync = load_sync()
        comp = load_compute()
        threads = args.threads if args.threads is not None else int(
            sync["cost"]["flat"]["threads_default"])
        counts = None
        if args.sync_counts:
            parts = [p for p in args.sync_counts.replace(" ", "").split(",") if p]
            if len(parts) != 2:
                raise SystemExit("--sync-counts needs NODE,PACK")
            counts = (int(parts[0]), int(parts[1]))
        reps_arg = str(args.expert_replicas).strip().lower()
        if reps_arg in ("all", ""):
            reps = tuple(r for r in (1, 2, 4) if r <= int(target["machine"]["nodes"]))
        elif reps_arg.isdigit():
            reps = (int(reps_arg),)
        else:
            raise SystemExit("--expert-replicas takes 1, 2, 4 or all")
        streams = parse_streams(args.streams)
        v2_info: dict = {}
        v2_lines = render_v2(cost, target, sync, comp, replicas=reps, barrier=args.barrier,
                             threads=threads, scales=args.scales, samples=args.mc_samples,
                             seed=args.seed, pack_reuse=args.src1_pack_reuse,
                             tiny_fusion=args.tiny_node_fusion is not None,
                             fusion_divisor=args.tiny_node_fusion, counts=counts,
                             streams=streams, info=v2_info)
        sb = sync_budget(sync, target, model, mode=args.barrier, threads=threads,
                         pack_reuse=args.src1_pack_reuse,
                         tiny_fusion=args.tiny_node_fusion is not None,
                         fusion_divisor=args.tiny_node_fusion, counts=counts)
        cp = compute_profile(cost, target, comp, args.scales)
        v2_json = {
            "placement": tg_placement_v2(
                cost, target, sb, cp, replicas=reps[0] if len(reps) == 1 else 1,
                policy=args.routing, prior=args.prior, zipf=args.zipf_s,
                samples=args.mc_samples, seed=args.seed),
            "sync": {"mode": sb.mode, "threads": sb.threads,
                     "total_barriers": sb.total_barriers, "ms": sb.ms,
                     "modelled": sb.modelled, "notes": sb.notes},
            "compute": {k: v for k, v in cp.items() if k != "types"},
            "compute_types": cp["types"],
            "expert_replicas": list(reps),
            "streams": ([tg_placement_v2(cost, target, sb, cp,
                                         replicas=(v2_info["streams_config"]["expert_replicas"]),
                                         policy=v2_info["streams_config"]["routing"],
                                         prior=args.prior, zipf=args.zipf_s,
                                         samples=args.mc_samples, seed=args.seed, streams=n, use_batch_roofline=True)
                         for n in streams] if len(streams) > 1 else []),
            "streams_config": v2_info.get("streams_config", {}),
        }

    if args.json:
        print(json.dumps(to_json(cost, target, placements, pp, v2_json), indent=2,
                         default=float))
    else:
        print(render_markdown(cost, target, placements, pp, v2_lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
