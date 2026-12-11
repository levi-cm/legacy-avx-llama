#!/usr/bin/env python3
"""Graph-vs-reference check for the DSV4.1 (deepseek41) and GLM-5.3 (glm-dsa) graphs (task 077).

Every other oracle in this repo compares our paths with each other (fused vs unfused, SNB vs scalar).
This one recomputes graph nodes from the *published reference formulas* in plain Python (stdlib only,
float64) and compares them with what the engine computed, node by node:

  1. patch  : copy a tiny f32 GGUF and change metadata in place (same value types), e.g. top-3 routing,
              routed scale 1.5/2.5 and 20 Sinkhorn iterations, so the tiny model exercises the real config.
  2. run    : LLAMA_DEBUG_DUMP_DIR=<dir> llama-eval-callback -m <patched> ... (one prompt, one ubatch).
  3. check  : read the dump + the GGUF tensors and recompute each block from the reference formula.

    python scripts/tiny-models/graph-ref-check.py patch IN.gguf OUT.gguf key=value [tensor:NAME*=F ...]
    python scripts/tiny-models/graph-ref-check.py mtp-fixture IN.gguf OUT.gguf [--trunk-indexer]
    python scripts/tiny-models/graph-ref-check.py check MODEL.gguf DUMP_DIR [--mutate=NAME] [--tol=1e-4] [--attn-tol=2e-3]
    python scripts/tiny-models/graph-ref-check.py same DUMP_ONE_UBATCH DUMP_SMALL_UBATCHES [--nodes=a,b] [--tol=1e-3]

Tolerances: --tol for every value check (F32 model: float32 accumulation order, measured <= 3e-7), --attn-tol
for attention outputs (CPU flash attention reads F16 copies of an F32 KV cache: measured <= 3e-4). Quantized
profiles (Q8_0 / MXFP4 weights, q8_0 KV, q8 activations) carry ~1e-2 quantization noise: use 3e-2 for both;
selections (router / indexer top-k, Engram rows) stay exact there.

`--mutate=NAME` plants a known-wrong reference variant (negative control: the check must then FAIL), e.g.
  dsv41: no_hc_lag, sinkhorn_once, sinkhorn_rows_first, no_route_scale, no_bias_select, engram_hash_off_by_one, attn_no_sink,
         attn_neox_rope, attn_no_topk, comp_rope_base, comp_no_softmax, no_clamp,
         idx_no_relu, idx_neox_rope, idx_no_weight_scale
  glm  : idx_no_relu, idx_neox_rope, idx_no_weight_scale, idx_ln_eps0 (compares with eps 0 instead of 1e-6), no_route_scale, attn_neox_rope, attn_no_topk,
         latent_eps_1e5 (MLA q/kv latent RMSNorm with rms_norm_eps 1e-5, as vLLM, instead of the publisher's 1e-6)

References (code read for this check, no weights):
  DSV4.1: huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py, kernel.py, engram.py
  GLM   : transformers models/glm_moe_dsa/modeling_glm_moe_dsa.py (+ DeepSeek-V3.2-Exp inference/model.py)
  MTP   : vLLM 99f51c6364 vllm/model_executor/models/{deepseek_mtp,deepseek_v2}.py
Exit code 0 = every check passed, 1 = a check failed, 2 = usage / missing node.
"""
import array
import math
import os
import random
import shutil
import struct
import sys

# ------------------------------------------------------------------------------------------- GGUF (stdlib)
_FP4 = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)
_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


class Gguf:
    """Minimal GGUF v3 reader: metadata (with byte offsets of scalar values, for in-place patching) and
    F32 tensors."""

    def __init__(self, path):
        self.path = path
        self.kv = {}        # key -> value (python object)
        self.kv_off = {}    # key -> (offset, type) of a scalar value
        self.tensors = {}   # name -> (ne list, type, offset)
        self._cache = {}
        with open(path, 'rb') as f:
            self.buf = f.read()
        b = self.buf
        if b[:4] != b'GGUF':
            raise ValueError(f'{path}: not a GGUF file')
        self.pos = 4
        _ver, n_t, n_kv = self._u('I'), self._u('Q'), self._u('Q')
        for _ in range(n_kv):
            key = self._str()
            t = self._u('I')
            if t in _SCALAR:
                self.kv_off[key] = (self.pos, t)
            self.kv[key] = self._val(t)
        self.tensor_info = self.pos
        for _ in range(n_t):
            name = self._str()
            nd = self._u('I')
            ne = [self._u('Q') for _ in range(nd)]
            tt = self._u('I')
            off = self._u('Q')
            self.tensors[name] = (ne, tt, off)
        align = self.kv.get('general.alignment', 32)
        self.data = (self.pos + align - 1) // align * align

    def _u(self, fmt):
        v = struct.unpack_from('<' + fmt, self.buf, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return v

    def _str(self):
        n = self._u('Q')
        s = self.buf[self.pos:self.pos + n].decode('utf-8', 'replace')
        self.pos += n
        return s

    def _val(self, t):
        if t in _SCALAR:
            return self._u(_SCALAR[t])
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._u('I'), self._u('Q')
            return [self._val(et) for _ in range(n)]
        raise ValueError(f'unknown GGUF value type {t}')

    def f32(self, name):
        """Tensor as floats: F32 as stored, F16 / Q8_0 / MXFP4 dequantized exactly as ggml does."""
        if name in self._cache:
            return self._cache[name]
        ne, tt, off = self.tensors[name]
        n = 1
        for d in ne:
            n *= d
        p = self.data + off
        b = self.buf
        if tt == 0:
            a = array.array('f')
            a.frombytes(b[p:p + 4 * n])
        elif tt == 1:
            a = array.array('f', struct.unpack_from(f'<{n}e', b, p))
        elif tt == 8:   # Q8_0: fp16 d + 32 x int8
            a = array.array('f', bytes(4 * n))
            for i in range(n // 32):
                q = p + 34 * i
                d = struct.unpack_from('<e', b, q)[0]
                vals = struct.unpack_from('<32b', b, q + 2)
                for j in range(32):
                    a[32 * i + j] = d * vals[j]
        elif tt == 39:  # MXFP4: E8M0 (halved) + 16 bytes of e2m1 nibbles (low nibbles = first 16 values)
            a = array.array('f', bytes(4 * n))
            for i in range(n // 32):
                q = p + 17 * i
                e = b[q]
                d = 2.0 ** (e - 128) if e >= 2 else (2.0 ** -128 if e == 0 else 2.0 ** -127)
                for j in range(16):
                    v = b[q + 1 + j]
                    a[32 * i + j] = _FP4[v & 15] * d
                    a[32 * i + j + 16] = _FP4[v >> 4] * d
        else:
            raise ValueError(f'{name}: ggml type {tt} not supported by this checker')
        self._cache[name] = (ne, a)
        return ne, a

    def has(self, name):
        return name in self.tensors


def cmd_patch(argv):
    src, dst, sets = argv[0], argv[1], argv[2:]
    g = Gguf(src)
    shutil.copyfile(src, dst)
    with open(dst, 'r+b') as f:
        for s in sets:
            if s.startswith('tensor:'):
                # tensor:<name>*=<factor>: scale an F32 tensor in the copy (e.g. to reach a regime where an eps matters)
                name, fac = s[len('tensor:'):].split('*=', 1)
                if g.tensors[name][1] != 0:
                    raise SystemExit(f'patch: {name} is not F32')
                ne, a = g.f32(name)
                a = array.array('f', (v * float(fac) for v in a))
                f.seek(g.data + g.tensors[name][2])
                f.write(a.tobytes())
                print(f'patch: {name} *= {fac}')
                continue
            k, v = s.split('=', 1)
            if k not in g.kv_off:
                raise SystemExit(f'patch: {k} is not a scalar key of {src}')
            off, t = g.kv_off[k]
            val = float(v) if _SCALAR[t] in 'fd' else (v.lower() in ('1', 'true') if t == 7 else int(v))
            f.seek(off)
            f.write(struct.pack('<' + _SCALAR[t], val))
            print(f'patch: {k} = {val} (was {g.kv[k]})')
    return 0


def cmd_mtp_fixture(argv):
    """Append one NextN block to the shared random-weight F32 GLM fixture."""
    src, dst = argv[:2]
    g = Gguf(src)
    a = 'glm-dsa'
    il = g.kv[f'{a}.block_count']
    types = g.kv[f'{a}.attention.indexer.types']
    i_moe = il - 1
    i_full = types.index(1)
    E = g.kv[f'{a}.embedding_length']
    align = g.kv.get('general.alignment', 32)
    rng = random.Random(84)
    tensors = {}
    for name in g.tensors:
        if name.startswith(f'blk.{i_moe}.') and '.indexer.' not in name:
            tensors[name.replace(f'blk.{i_moe}.', f'blk.{il}.', 1)] = g.f32(name)
        if '--trunk-indexer' not in argv and name.startswith(f'blk.{i_full}.indexer.'):
            shape, values = g.f32(name)
            # Distinct from every trunk indexer, including the block used as a shape template.
            if name.endswith(('attn_k.weight', 'attn_q_b.weight')):
                values = array.array('f', (rng.gauss(0, 0.1) for _ in values))
            tensors[name.replace(f'blk.{i_full}.', f'blk.{il}.', 1)] = shape, values
    tensors[f'blk.{il}.nextn.eh_proj.weight'] = [2 * E, E], array.array(
        'f', (rng.gauss(0, (2 * E) ** -0.5) for _ in range(2 * E * E)))
    for nextn, source in [('enorm', 'output_norm'), ('hnorm', f'blk.{i_moe}.attn_norm'),
                          ('shared_head_norm', f'blk.{i_moe}.ffn_norm'), ('shared_head_head', 'output')]:
        tensors[f'blk.{il}.nextn.{nextn}.weight'] = g.f32(f'{source}.weight')

    def gguf_str(s):
        return struct.pack('<Q', len(s)) + s.encode('ascii')

    header = bytearray(g.buf[:g.tensor_info])
    n_t, n_kv = struct.unpack_from('<QQ', header, 8)
    struct.pack_into('<QQ', header, 8, n_t + len(tensors), n_kv + 2)
    for key, value in [(f'{a}.block_count', il + 1), (f'{a}.attention.indexer.top_k', 4)]:
        off, t = g.kv_off[key]
        struct.pack_into('<' + _SCALAR[t], header, off, value)
    header += gguf_str(f'{a}.nextn_predict_layers') + struct.pack('<II', 4, 1)
    header += gguf_str(f'{a}.attention.indexer.share_for_mtp_iteration') + struct.pack('<I?', 7, True)
    header += g.buf[g.tensor_info:g.pos]

    data = bytearray(g.buf[g.data:])
    for name, (shape, values) in tensors.items():
        data.extend(bytes(-len(data) % align))
        header += gguf_str(name) + struct.pack(f'<I{len(shape)}QIQ', len(shape), *shape, 0, len(data))
        data.extend(values.tobytes())
    with open(dst, 'wb') as f:
        f.write(header)
        f.write(bytes(-len(header) % align))
        f.write(data)
    print(f'mtp-fixture: appended block {il} with top-4 to {dst}')
    return 0


# ------------------------------------------------------------------------------------------- dump access
class Dump:
    def __init__(self, d, rows=None):
        self.dir = d
        if rows is not None:
            self.rows = rows
            return
        self.rows = []
        for line in open(os.path.join(d, 'index.txt')):
            # "<seq> <name> <op> <ne0> <ne1> <ne2> <ne3>"; names may contain spaces ("x (reshaped)")
            p = line.split()
            self.rows.append((p[0], ' '.join(p[1:-5]), p[-5], [int(x) for x in p[-4:]]))

    def find(self, name, op=None, occ=-1):
        hits = [r for r in self.rows if r[1] == name and (op is None or r[2] == op)]
        if not hits:
            return None
        return hits[occ] if -len(hits) <= occ < len(hits) else None

    def get(self, name, op=None, occ=-1, need=True):
        r = self.find(name, op, occ)
        if r is None:
            if need:
                raise KeyError(f'dump has no node {name!r} (op {op})')
            return None, None
        a = array.array('f')
        with open(os.path.join(self.dir, r[0] + '.f32'), 'rb') as f:
            a.frombytes(f.read())
        return r[3], a

    def count(self, op):
        return sum(1 for r in self.rows if r[2] == op)

    def evals(self):
        begin = 0
        for i, row in enumerate(self.rows):
            if row[1] == 'result_output':
                yield Dump(self.dir, self.rows[begin:i + 1])
                begin = i + 1


# flash attention on CPU reads F16 copies of an F32 KV cache (and q8_0 with the default cache): attention
# outputs carry that rounding (measured 2-3e-4 with F32 cache); every planted attention fault is >= 1e-2
ATTN_TOL = 2e-3

# ------------------------------------------------------------------------------------------- math helpers
def matvec(w, n_in, n_out, x, xo=0):
    """y[o] = sum_i w[o*n_in + i] * x[xo + i] (ggml mul_mat layout, ne = {n_in, n_out})."""
    out = [0.0] * n_out
    for o in range(n_out):
        base = o * n_in
        s = 0.0
        for i in range(n_in):
            s += w[base + i] * x[xo + i]
        out[o] = s
    return out


def rms(x, eps):
    return 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)


def rmsnorm(x, eps, w=None):
    r = rms(x, eps)
    return [v * r * (w[i] if w is not None else 1.0) for i, v in enumerate(x)]


def layernorm(x, eps, w, b):
    m = sum(x) / len(x)
    var = sum((v - m) ** 2 for v in x) / len(x)
    r = 1.0 / math.sqrt(var + eps)
    return [(v - m) * r * w[i] + b[i] for i, v in enumerate(x)]


def sigmoid(v):
    return 1.0 / (1.0 + math.exp(-v)) if v >= 0 else math.exp(v) / (1.0 + math.exp(v))


def softplus(v):
    return v if v > 20.0 else math.log1p(math.exp(v))   # torch: beta 1, threshold 20


def rope_interleaved(x, off, n_rot, pos, base, inverse=False):
    """GPT-J / complex-view RoPE on x[off:off+n_rot], adjacent pairs (2i, 2i+1). Returns a copy."""
    y = list(x)
    for i in range(n_rot // 2):
        th = pos * base ** (-2.0 * i / n_rot)
        c, s = math.cos(th), math.sin(th)
        if inverse:
            s = -s
        a, b = x[off + 2 * i], x[off + 2 * i + 1]
        y[off + 2 * i] = a * c - b * s
        y[off + 2 * i + 1] = a * s + b * c
    return y


def rope_neox(x, off, n_rot, pos, base, inverse=False):
    y = list(x)
    h = n_rot // 2
    for i in range(h):
        th = pos * base ** (-2.0 * i / n_rot)
        c, s = math.cos(th), math.sin(th)
        if inverse:
            s = -s
        a, b = x[off + i], x[off + i + h]
        y[off + i] = a * c - b * s
        y[off + i + h] = a * s + b * c
    return y


def rel_err(a, b):
    num = den = 0.0
    for x, y in zip(a, b):
        num += (x - y) ** 2
        den += y * y
    return math.sqrt(num / den) if den > 0 else math.sqrt(num)


def topk_set(scores, k, tie_eps=1e-6):
    """Indices of the k largest finite-or-not scores; returns (set, ambiguous) where ambiguous means the
    k-th and (k+1)-th score are within tie_eps (selection not determined by the formula)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    sel = set(order[:k])
    amb = k < len(scores) and abs(scores[order[k - 1]] - scores[order[k]]) <= tie_eps * max(1.0, abs(scores[order[k]]))
    return sel, amb


class Report:
    def __init__(self, tol):
        self.tol = tol
        self.fails = 0
        self.n = 0

    def err(self, name, e, tol=None, note=''):
        tol = self.tol if tol is None else tol
        ok = e <= tol
        self.n += 1
        self.fails += 0 if ok else 1
        print(f'  {"PASS" if ok else "FAIL"}  {name:<46} rel err {e:9.2e} (tol {tol:.0e}) {note}')

    def eq(self, name, ok, note=''):
        self.n += 1
        self.fails += 0 if ok else 1
        print(f'  {"PASS" if ok else "FAIL"}  {name:<46} {note}')


def rows_of(ne, a):
    """ne[0]-wide rows of a dumped tensor (all higher dims flattened)."""
    w = ne[0]
    return [a[i * w:(i + 1) * w] for i in range(len(a) // w)]


def recover_tokens(g, dump, emb_name, n_embd):
    _, E = g.f32(emb_name)
    table = {}
    for t in range(len(E) // n_embd):
        table.setdefault(E[t * n_embd:(t + 1) * n_embd].tobytes(), t)
    for r in dump.rows:
        if r[2] == 'GET_ROWS' and r[3][0] == n_embd:
            ne, a = dump.get(r[1], 'GET_ROWS', occ=0)
            ids = [table.get(row.tobytes()) for row in rows_of(ne, a)]
            if all(i is not None for i in ids):
                return ids
    raise KeyError('could not recover the prompt tokens from a token-embedding GET_ROWS node')


# ------------------------------------------------------------------------------------------- DSV4.1
def check_dsv41(g, dump, rep, mut):
    A = 'deepseek41'
    kv = g.kv
    n_layer = kv[f'{A}.block_count']
    E = kv[f'{A}.embedding_length']
    hc = kv[f'{A}.hyper_connection.count']
    iters = kv[f'{A}.hyper_connection.sinkhorn_iterations']
    hc_eps = kv[f'{A}.hyper_connection.epsilon']
    eps = kv[f'{A}.attention.layer_norm_rms_epsilon']
    n_used = kv[f'{A}.expert_used_count']
    w_scale = kv[f'{A}.expert_weights_scale']
    n_head = kv[f'{A}.attention.head_count']
    n_rot = kv[f'{A}.rope.dimension_count']
    base = kv[f'{A}.rope.freq_base']
    ratios = kv[f'{A}.attention.compress_ratios']
    kv_src = kv[f'{A}.attention.kv_source_layers']
    idx_src = kv[f'{A}.attention.indexer.source_layers']
    idx_k = kv[f'{A}.attention.indexer.top_k']
    ple_layers = kv.get(f'{A}.ple.layers', [])
    print(f'dsv41: n_layer {n_layer}, n_embd {E}, hc {hc}, sinkhorn {iters}, top-{n_used} x {w_scale}, '
          f'ratios {ratios}, engram layers {ple_layers}')

    toks = recover_tokens(g, dump, 'token_embd.weight', E)
    nt = len(toks)
    print(f'dsv41: {nt} prompt tokens recovered from the dump')

    def streams(name, op=None, occ=-1):
        ne, a = dump.get(name, op, occ)
        assert ne[0] == E and ne[1] == hc and ne[2] == nt, (name, ne)
        return [[a[(t * hc + j) * E:(t * hc + j + 1) * E] for j in range(hc)] for t in range(nt)]

    def vec_rows(name, op=None, occ=-1, width=E):
        ne, a = dump.get(name, op, occ)
        assert ne[0] == width, (name, ne)
        return rows_of(ne, a)

    # --- reference mHC mixes (model.py Block.hc_mixes + kernel.py hc_split_sinkhorn)
    def ref_mixes(X, fn, scale, base_):
        flat = [v for s in X for v in s]
        r = rms(flat, eps)
        m = [r * v for v in matvec(fn, hc * E, (2 + hc) * hc, flat)]
        pre = [sigmoid(m[j] * scale[0] + base_[j]) + hc_eps for j in range(hc)]
        post = [2.0 * sigmoid(m[hc + j] * scale[1] + base_[hc + j]) for j in range(hc)]
        c = [[m[2 * hc + hc * j + k] * scale[2] + base_[2 * hc + hc * j + k] for k in range(hc)] for j in range(hc)]
        for j in range(hc):  # softmax over k (dim -1), then + eps
            mx = max(c[j])
            ex = [math.exp(v - mx) for v in c[j]]
            s = sum(ex)
            c[j] = [v / s + hc_eps for v in ex]

        def colnorm():
            for k in range(hc):
                s = sum(c[j][k] for j in range(hc)) + hc_eps
                for j in range(hc):
                    c[j][k] /= s

        def rownorm():
            for j in range(hc):
                s = sum(c[j]) + hc_eps
                c[j] = [v / s for v in c[j]]
        if mut == 'sinkhorn_rows_first':
            rownorm()
        else:
            colnorm()
        for _ in range(iters - 1 if mut != 'sinkhorn_once' else 0):
            if mut == 'sinkhorn_rows_first':
                colnorm()
                rownorm()
            else:
                rownorm()
                colnorm()
        return pre, post, c

    def dumped_mixes(il, which):
        # fused HC_MIX packs [pre 4 | post 4 | comb 16 (index 4*src + dst)] per token; else the unfused views
        occ = 0 if which == 'attn' else 1
        r = [x for x in dump.rows if x[1] == f'hc_mix-{il}' and x[2] == 'DSV4_HC_MIX']
        out = []
        if len(r) == 2:
            ne, a = dump.get(f'hc_mix-{il}', 'DSV4_HC_MIX', occ)
            for t in range(nt):
                p = a[t * ne[0]:(t + 1) * ne[0]]
                out.append((list(p[0:hc]), list(p[hc:2 * hc]),
                            [[p[2 * hc + hc * j + k] for k in range(hc)] for j in range(hc)]))
            return out
        _, pre = dump.get(f'hc_pre-{il}', None, occ)
        _, post = dump.get(f'hc_post-{il}', None, occ)
        _, comb = dump.get(f'hc_comb-{il}', None, occ)
        for t in range(nt):
            out.append((list(pre[t * hc:(t + 1) * hc]), list(post[t * hc:(t + 1) * hc]),
                        [[comb[t * hc * hc + k + hc * j] for k in range(hc)] for j in range(hc)]))
        return out

    def mix_err(dm, X, fn, sc, bs):
        num = den = 0.0
        for t in range(nt):
            p, q, c = ref_mixes(X[t], fn, sc, bs)
            dp, dq, dc = dm[t]
            for a, b in zip(p + q + [v for row in c for v in row], dp + dq + [v for row in dc for v in row]):
                num += (a - b) ** 2
                den += a * a
        return math.sqrt(num / den)

    def collapse(X, w):
        return [[sum(w[t][j] * X[t][j][d] for j in range(hc)) for d in range(E)] for t in range(nt)]

    def expand(f, R, post, comb):
        return [[[post[t][k] * f[t][d] + sum(comb[t][j][k] * R[t][j][d] for j in range(hc)) for d in range(E)]
                 for k in range(hc)] for t in range(nt)]

    def flat_err(a, b):
        fa = [v for x in a for y in x for v in (y if isinstance(y, (list, array.array)) else [y])]
        fb = [v for x in b for y in x for v in (y if isinstance(y, (list, array.array)) else [y])]
        return rel_err(fa, fb)

    _, out_norm = g.f32('output_norm.weight')
    X = streams('hc_init')
    # layer 0 collapses with the identity pre-mix (one-hot on stream 0)
    pre_prev = [[1.0] + [0.0] * (hc - 1) for _ in range(nt)]
    for il in range(n_layer):
        print(f'-- layer {il} (compress ratio {ratios[il]})')
        if il in ple_layers:
            X = check_engram(g, dump, rep, mut, il, X, toks, E, hc, eps, nt, ple_layers)
        fn = g.f32(f'blk.{il}.hc_attn_fn.weight')[1]
        sc = g.f32(f'blk.{il}.hc_attn_scale.weight')[1]
        bs = g.f32(f'blk.{il}.hc_attn_base.weight')[1]
        am = dumped_mixes(il, 'attn')
        rep.err(f'L{il} mHC attn mixes (pre/post/comb, Sinkhorn)', mix_err(am, X, fn, sc, bs))

        # attention input: collapse with the PREVIOUS sublayer's pre (V4.1 single-pass mHC)
        lag = pre_prev if mut != 'no_hc_lag' else [m[0] for m in am]
        rep.err(f'L{il} hc_attn_pre (collapse with lagged pre)',
                flat_err(vec_rows(f'hc_attn_pre-{il}'), collapse(X, lag)))

        check_attention_dsv41(g, dump, rep, mut, il, E, n_head, n_rot, base, ratios, eps, nt)

        attn_out = vec_rows(f'attn_out-{il}')
        Xa = streams(f'hc_attn_post-{il}')
        ref = expand(attn_out, X, [m[1] for m in am], [m[2] for m in am])
        rep.err(f'L{il} hc_attn_post (post*f + comb^T R)', flat_err(Xa, ref))

        fn = g.f32(f'blk.{il}.hc_ffn_fn.weight')[1]
        sc = g.f32(f'blk.{il}.hc_ffn_scale.weight')[1]
        bs = g.f32(f'blk.{il}.hc_ffn_base.weight')[1]
        fm = dumped_mixes(il, 'ffn')
        rep.err(f'L{il} mHC ffn mixes', mix_err(fm, Xa, fn, sc, bs))
        lag = [m[0] for m in am] if mut != 'no_hc_lag' else [m[0] for m in fm]
        rep.err(f'L{il} hc_ffn_pre (collapse with attn pre)', flat_err(vec_rows(f'hc_ffn_pre-{il}'), collapse(Xa, lag)))

        check_router_dsv41(g, dump, rep, mut, il, E, n_used, w_scale, eps, nt)
        check_ffn(g, dump, rep, mut, il, A, n_used, kv[f'{A}.swiglu_clamp_exp'][il], kv[f'{A}.swiglu_clamp_shexp'][il])

        ffn_out = vec_rows(f'ffn_out-{il}')
        Xn = streams(f'l_out-{il}')
        rep.err(f'L{il} l_out (hc_post of the FFN)', flat_err(Xn, expand(ffn_out, Xa, [m[1] for m in fm], [m[2] for m in fm])))

        if ratios[il] != 0 and il in kv_src:
            check_compressor(g, dump, rep, mut, il, E, ratios[il], eps, nt)
        if ratios[il] != 0 and il in idx_src:
            src = max(l for l in kv_src if l <= il)
            cbase = kv[f'{A}.attention.compress_rope_freq_base']
            n_ih = kv[f'{A}.attention.indexer.head_count']
            dh = kv[f'{A}.attention.indexer.key_length']
            rp = rope_interleaved if mut != 'idx_neox_rope' else rope_neox
            lat = rows_of(*dump.get(f'comp_latent-{src}'))
            wk = g.f32(f'blk.{src}.indexer.attn_k.weight')[1]
            kn = g.f32(f'blk.{src}.indexer.k_norm.weight')[1]
            # model.py Indexer: k = k_norm(wk(latent)), RoPE on the last rope dims at the group's first token
            keys = [rp(rmsnorm(matvec(wk, len(r), dh, r), eps, kn), dh - n_rot, n_rot, j * ratios[il], cbase)
                    for j, r in enumerate(lat)]
            check_indexer_score(dump, rep, mut, f'L{il} indexer', f'idx_score-{il}',
                                rows_of(*dump.get(f'qr_norm-{il}')), rows_of(*dump.get(f'attn_norm-{il}')),
                                g.f32(f'blk.{il}.indexer.attn_q_b.weight')[1], g.f32(f'blk.{il}.indexer.proj.weight')[1],
                                keys, n_ih, dh, lambda q, t: rp(q, dh - n_rot, n_rot, t, cbase),
                                lambda t, j, r=ratios[il]: j < (t + 1) // r)
            check_topk(dump, rep, f'idx_score-{il}', f'idx_top_k-{il}', idx_k, f'L{il} indexer top-k')
        X = Xn
        pre_prev = [m[0] for m in fm]

    # only the output rows reach the head (llama-eval-callback: the last token)
    got = vec_rows('hc_out')
    hc_out = collapse(X, pre_prev)[nt - len(got):]
    rep.err('final collapse with the last FFN pre (no hc_head)', flat_err(got, hc_out))
    rep.err('result_norm', flat_err(vec_rows('result_norm'), [rmsnorm(r, eps, out_norm) for r in hc_out]))


def check_engram(g, dump, rep, mut, il, X, toks, E, hc, eps, nt, ple_layers):
    A = 'deepseek41'
    kv = g.kv
    e = ple_layers.index(il)
    n_gram = kv[f'{A}.ple.ngram_size']
    n_head = kv[f'{A}.ple.heads_per_ngram']
    hd = kv[f'{A}.embedding_length_per_layer_input']
    n_cols = (n_gram - 1) * n_head
    mult = kv[f'{A}.ple.layer_multipliers'][e * n_gram:(e + 1) * n_gram]
    primes = kv[f'{A}.ple.head_vocab_sizes'][e * n_cols:(e + 1) * n_cols]
    offs = kv[f'{A}.ple.head_offsets'][e * n_cols:(e + 1) * n_cols]
    cmap = kv[f'{A}.engram.token_map']
    pad = cmap[kv[f'{A}.engram.pad_token_id']]
    M = (1 << 64) - 1
    # engram.py NgramHashState: blocked shifts (sequence start / dead token) take the pad id, cumulatively
    ids = []
    for p in range(nt):
        blocked = False
        tk = []
        for s in range(n_gram):
            q = p - s
            blocked = blocked or q < 0
            tk.append(pad if blocked else cmap[toks[q]])
        if mut == 'engram_hash_off_by_one':
            tk = [tk[0]] + [pad] + tk[1:-1]
        rolling = (tk[0] * mult[0]) & M
        for o in range(1, n_gram):
            rolling ^= (tk[o] * mult[o]) & M
            for h in range(n_head):
                c = (o - 1) * n_head + h
                ids.append(rolling % primes[c] + offs[c])
    ne_t, T = g.f32('per_layer_token_embd.weight')
    ref_rows = [v for i in ids for v in T[i * hd:(i + 1) * hd]]
    ne, rows = dump.get(f'engram_rows-{il}')
    rep.eq(f'L{il} Engram rows (n-gram hash -> table rows)', list(rows) == ref_rows,
           f'{len(ids)} rows, ids[:6] {ids[:6]}')

    kvw = g.f32(f'blk.{il}.engram_kv.weight')
    gate_w = g.f32(f'blk.{il}.engram_gate.weight')[1]
    n_in = kvw[0][0]
    kvo = [matvec(kvw[1], n_in, E * (hc + 1), rows, t * n_in) for t in range(nt)]
    gates = []
    out = []
    for t in range(nt):
        val = kvo[t][hc * E:(hc + 1) * E]
        gt = []
        for c in range(hc):
            key = kvo[t][c * E:(c + 1) * E]
            h = X[t][c]
            rh, rk = rms(h, eps), rms(key, eps)
            dot = sum(h[d] * rh * key[d] * rk * gate_w[c * E + d] for d in range(E)) / math.sqrt(E)
            gt.append(sigmoid(math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot)))
        gates.append(gt)
        out.append([[X[t][c][d] + gt[c] * val[d] for d in range(E)] for c in range(hc)])
    _, dg = dump.get(f'engram_gate-{il}')
    rep.err(f'L{il} Engram gate sigmoid(signed sqrt(dot))', rel_err(list(dg), [v for r in gates for v in r]))
    ne, eo = dump.get(f'engram_out-{il}')
    rep.err(f'L{il} Engram out (h_c += gate_c * value)', rel_err(list(eo), [v for t in out for c in t for v in c]))
    return [[eo[(t * hc + c) * E:(t * hc + c + 1) * E] for c in range(hc)] for t in range(nt)]


def check_router_dsv41(g, dump, rep, mut, il, E, n_used, w_scale, eps, nt):
    ne, logits = dump.get(f'ffn_moe_logits-{il}')
    n_exp = ne[0]
    bias = g.f32(f'blk.{il}.exp_probs_b.bias')[1]
    _, topk = dump.get(f'ffn_moe_topk-{il}')
    wname = 'ffn_moe_weights_scaled' if w_scale not in (0.0, 1.0) else 'ffn_moe_weights_norm'
    _, wts = dump.get(f'{wname}-{il}')
    # model.py Gate.forward: s = sqrt(softplus(x W^T)); topk(s + bias); w = s[idx] / (sum + 1e-20) * route_scale
    bad_sel = amb = 0
    num = den = 0.0
    for t in range(nt):
        s = [math.sqrt(softplus(v)) for v in logits[t * n_exp:(t + 1) * n_exp]]
        sel_scores = [s[i] + (bias[i] if mut != 'no_bias_select' else 0.0) for i in range(n_exp)]
        ref_sel, a = topk_set(sel_scores, n_used)
        got = [int(v) for v in topk[t * n_used:(t + 1) * n_used]]
        amb += a
        if set(got) != ref_sel and not a:
            bad_sel += 1
        ws = sum(s[i] for i in got) + 1e-20
        for j, i in enumerate(got):
            ref = s[i] / ws if n_used > 1 else s[i]
            ref *= w_scale if mut != 'no_route_scale' else 1.0
            num += (ref - wts[t * n_used + j]) ** 2
            den += ref * ref
    rep.eq(f'L{il} router top-{n_used} (sqrtsoftplus + bias select)', bad_sel == 0,
           f'{bad_sel} tokens differ, {amb} near-ties skipped')
    rep.err(f'L{il} router weights (s/(sum+1e-20)*{w_scale})', math.sqrt(num / den))


def check_ffn(g, dump, rep, mut, il, arch, n_used, clamp_exp, clamp_sh, stride=4, prefix=''):
    """Routed + shared experts: out = sum_e w_e * down_e(swiglu_clamp(gate_e x, up_e x)) + shared(x), where
    swiglu_clamp (DSV4.1 model.py Expert.forward) = silu(min(gate, L)) * clamp(up, -L, L); L = 0: plain SwiGLU.
    Checked on every `stride`-th token row (pure-Python matvecs are slow) plus the last."""
    ne, xf = dump.get(f'{prefix}ffn_norm-{il}')
    E = ne[0]
    xs = rows_of(ne, xf)
    nt = len(xs)
    _, topk = dump.get(f'ffn_moe_topk-{il}')
    wname = 'ffn_moe_weights_scaled' if dump.find(f'ffn_moe_weights_scaled-{il}') else 'ffn_moe_weights_norm'
    if dump.find(wname + f'-{il}') is None:
        wname = 'ffn_moe_weights'
    _, wts = dump.get(f'{wname}-{il}')
    gne, gw = g.f32(f'blk.{il}.ffn_gate_exps.weight')
    _, uw = g.f32(f'blk.{il}.ffn_up_exps.weight')
    dne, dw = g.f32(f'blk.{il}.ffn_down_exps.weight')
    ff = gne[1]
    sg = g.f32(f'blk.{il}.ffn_gate_shexp.weight')[1]
    su = g.f32(f'blk.{il}.ffn_up_shexp.weight')[1]
    sd = g.f32(f'blk.{il}.ffn_down_shexp.weight')[1]
    ffs = len(sg) // E
    n_clamped = [0]

    def glu(gv, uv, lim):
        out = []
        for a, b in zip(gv, uv):
            if lim > 1e-6 and mut != 'no_clamp':
                n_clamped[0] += (a > lim) + (abs(b) > lim)
                a = min(a, lim)
                b = max(-lim, min(b, lim))
            out.append(a * sigmoid(a) * b)
        return out
    rows = sorted(set(list(range(0, nt, stride)) + [nt - 1]))
    num = den = 0.0
    _, got = dump.get(f'{prefix}ffn_out-{il}')
    for t in rows:
        x = xs[t]
        acc = [0.0] * E
        for j in range(n_used):
            e = int(topk[t * n_used + j])
            w = wts[t * n_used + j]
            h = glu(matvec(gw[e * E * ff:(e + 1) * E * ff], E, ff, x),
                    matvec(uw[e * E * ff:(e + 1) * E * ff], E, ff, x), clamp_exp)
            y = matvec(dw[e * ff * E:(e + 1) * ff * E], ff, E, h)
            acc = [a + w * v for a, v in zip(acc, y)]
        h = glu(matvec(sg, E, ffs, x), matvec(su, E, ffs, x), clamp_sh)
        y = matvec(sd, ffs, E, h)
        ref = [a + v for a, v in zip(acc, y)]
        for d in range(E):
            num += (ref[d] - got[t * E + d]) ** 2
            den += ref[d] ** 2
    rep.err(f'L{il} routed+shared experts (SwiGLU clamp {clamp_exp:g})', math.sqrt(num / den),
            note=f'{len(rows)} rows, {n_clamped[0]} clamped values')


def check_compressor(g, dump, rep, mut, il, E, ratio, eps, nt):
    # model.py Compressor.forward: groups of `ratio` tokens from position 0, softmax over the group per channel
    xs = rows_of(*dump.get(f'attn_norm-{il}'))
    wkv = g.f32(f'blk.{il}.attn_compressor_kv.weight')
    hd = wkv[0][1]
    nw = g.f32(f'blk.{il}.attn_compressor_norm.weight')[1]
    kvs = [matvec(wkv[1], E, hd, x) for x in xs]
    if ratio > 1:
        wg = g.f32(f'blk.{il}.attn_compressor_gate.weight')[1]
        scs = [matvec(wg, E, hd, x) for x in xs]
    ref = []
    for j in range(nt // ratio):
        lat = [0.0] * hd
        for c in range(hd):
            grp = range(j * ratio, (j + 1) * ratio)
            if ratio > 1 and mut != 'comp_no_softmax':
                mx = max(scs[i][c] for i in grp)
                ex = [math.exp(scs[i][c] - mx) for i in grp]
                lat[c] = sum(kvs[i][c] * e for i, e in zip(grp, ex)) / sum(ex)
            else:
                # ratio 1: latent = wkv(x); planted fault for ratio 2: plain sum instead of the gated softmax
                lat[c] = sum(kvs[i][c] for i in grp)
        ref.append(rmsnorm(lat, eps, nw))
    ne, a = dump.get(f'comp_latent-{il}')
    got = rows_of(ne, a)
    rep.err(f'L{il} compressor latent (ratio {ratio}, {len(ref)} groups)',
            rel_err([v for r in got[:len(ref)] for v in r], [v for r in ref for v in r]))


def check_indexer_score(dump, rep, mut, label, score_name, qr, xs, wq, wproj, keys, n_ih, dh, rope_q, visible):
    """Lightning-indexer score, reference formula (DeepSeek-V3.2 / DSV4.1 Indexer, GLM GlmMoeDsaIndexer):
    score[t, j] = sum_h w[t, h] * relu(q[t, h] . k[j]) with w = proj(x) / sqrt(head_dim * n_heads); invisible
    rows are -inf. The Hadamard rotation of q and k is orthonormal on both sides and cancels in q . k."""
    ne, sc = dump.get(score_name)
    n_kv = ne[0]
    nt = len(xs)
    num = den = 0.0
    bad_mask = 0
    relu = (lambda v: max(v, 0.0)) if mut != 'idx_no_relu' else (lambda v: v)
    wsc = 1.0 / math.sqrt(dh * n_ih) if mut != 'idx_no_weight_scale' else 1.0
    for t in range(nt):
        q = matvec(wq, len(qr[t]), n_ih * dh, qr[t])
        qh = [rope_q(q[h * dh:(h + 1) * dh], t) for h in range(n_ih)]
        w = [v * wsc for v in matvec(wproj, len(xs[t]), n_ih, xs[t])]
        for j in range(n_kv):
            got = sc[t * n_kv + j]
            if j < len(keys) and visible(t, j):
                ref = sum(w[h] * relu(sum(a * b for a, b in zip(qh[h], keys[j]))) for h in range(n_ih))
                num += (ref - got) ** 2
                den += ref * ref
            elif got != -math.inf:
                bad_mask += 1
    rep.err(f'{label} score sum_h w*relu(q.k)', math.sqrt(num / den) if den > 0 else 0.0,
            note=f'{bad_mask} invisible rows not -inf' if bad_mask else '')
    if bad_mask:
        rep.eq(f'{label} score mask', False, f'{bad_mask} invisible rows not -inf')


def check_topk(dump, rep, score_name, topk_name, k_max, label):
    ne, sc = dump.get(score_name)
    tne, tk = dump.get(topk_name)
    n_kv, k = ne[0], tne[0]
    rows = len(sc) // n_kv
    bad = amb = 0
    for t in range(rows):
        s = list(sc[t * n_kv:(t + 1) * n_kv])
        got = set(int(v) for v in tk[t * k:(t + 1) * k])
        n_fin = sum(1 for v in s if v != -math.inf)
        if n_fin <= k:
            # every visible row must be selected (rest are masked anyway)
            ok = {i for i, v in enumerate(s) if v != -math.inf} <= got
        else:
            ref, a = topk_set(s, k)
            amb += a
            ok = a or got == ref
        bad += 0 if ok else 1
    rep.eq(f'{label} (k = min({k_max}, n_kv) = {k})', bad == 0 and k == min(k_max, n_kv),
           f'{rows} query rows, {bad} differ, {amb} near-ties skipped')


def check_attention_dsv41(g, dump, rep, mut, il, E, n_head, n_rot, base, ratios, eps, nt):
    """Window-only layers (compress ratio 0): reference Attention.forward with sinks, last-dims interleaved
    RoPE, inverse RoPE on the output, grouped low-rank wo_a, wo_b. Needs an F32 KV cache (-ctk f32)."""
    x = rows_of(*dump.get(f'attn_norm-{il}'))
    wqa = g.f32(f'blk.{il}.attn_q_a.weight')
    ql = wqa[0][1]
    qan = g.f32(f'blk.{il}.attn_q_a_norm.weight')[1]
    wqb = g.f32(f'blk.{il}.attn_q_b.weight')
    hd = wqb[0][1] // n_head
    wkv = g.f32(f'blk.{il}.attn_kv.weight')[1]
    kvn = g.f32(f'blk.{il}.attn_kv_a_norm.weight')[1]
    sinks = g.f32(f'blk.{il}.attn_sinks.weight')[1]
    woa_ne, woa = g.f32(f'blk.{il}.attn_output_a.weight')
    wob_ne, wob = g.f32(f'blk.{il}.attn_output_b.weight')
    n_groups = len(woa) // (woa_ne[0] * (woa_ne[1] if len(woa_ne) == 2 else woa_ne[1]))
    n_groups = g.kv['deepseek41.attention.output_group_count']
    o_lora = g.kv['deepseek41.attention.output_lora_rank']
    gdim = n_head // n_groups * hd
    rope = rope_interleaved if mut != 'attn_neox_rope' else rope_neox
    off = hd - n_rot
    scale = 1.0 / math.sqrt(hd)
    n_swa = g.kv['deepseek41.attention.sliding_window']
    ratio = ratios[il]
    # model.py: compressed layers use compress_rope_theta (+ YaRN when configured; the tiny model has none)
    if ratio != 0:
        if g.kv.get('deepseek41.rope.scaling.type', 'none') not in ('none', ''):
            return  # YaRN reference not implemented here
        if mut != 'comp_rope_base':
            base = g.kv['deepseek41.attention.compress_rope_freq_base']
    ks = []
    qs = []
    for t in range(nt):
        qr = rmsnorm(matvec(wqa[1], E, ql, x[t]), eps, qan)
        q = matvec(wqb[1], ql, n_head * hd, qr)
        qs.append([rope(q[h * hd:(h + 1) * hd], off, n_rot, t, base) for h in range(n_head)])
        k = rmsnorm(matvec(wkv, E, hd, x[t]), eps, kvn)
        ks.append(rope(k, off, n_rot, t, base))
    comp = []
    sel = None
    if ratio != 0:
        # compressed rows of the kv-source layer (RoPE at the group's first token j*ratio) and this layer's
        # top-k source; window and selected rows are concatenated without dedup, as the reference does
        kv_src = max(l for l in g.kv['deepseek41.attention.kv_source_layers'] if l <= il)
        tk_src = max(l for l in g.kv['deepseek41.attention.indexer.source_layers'] if l <= il)
        lat = rows_of(*dump.get(f'comp_latent-{kv_src}'))
        comp = [rope(list(r), off, n_rot, j * ratio, base) for j, r in enumerate(lat)]
        sel = rows_of(*dump.get(f'idx_top_k-{tk_src}'))
    outs = []
    for t in range(nt):
        o_all = []
        keys = [ks[j] for j in range(nt) if j <= t and t - j < n_swa]
        if sel is not None:
            n_vis = (t + 1) // ratio
            keys += [comp[int(j)] for j in sel[t] if int(j) < n_vis] if mut != 'attn_no_topk' else comp[:n_vis]
        for h in range(n_head):
            sc = [sum(a * b for a, b in zip(qs[t][h], k)) * scale for k in keys]
            mx = max(sc + ([sinks[h]] if mut != 'attn_no_sink' else []))
            ex = [math.exp(v - mx) for v in sc]
            den = sum(ex) + (math.exp(sinks[h] - mx) if mut != 'attn_no_sink' else 0.0)
            o = [sum(e * k[d] for e, k in zip(ex, keys)) / den for d in range(hd)]
            o_all.extend(rope(o, off, n_rot, t, base, inverse=True))
        oa = []
        for gi in range(n_groups):
            # wo_a [gdim, o_lora, n_groups]: group gi maps heads [gi*hpg, (gi+1)*hpg) to o_lora
            w = woa[gi * gdim * o_lora:(gi + 1) * gdim * o_lora]
            oa.extend(matvec(w, gdim, o_lora, o_all, gi * gdim))
        outs.append(matvec(wob, n_groups * o_lora, E, oa))
    got = rows_of(*dump.get(f'attn_out-{il}'))
    rep.err(f'L{il} attention (window{" + top-k compressed" if ratio else ""}) + sinks + inverse RoPE + grouped wo',
            rel_err([v for r in got for v in r], [v for r in outs for v in r]), tol=ATTN_TOL)


# ------------------------------------------------------------------------------------------- GLM-DSA
def check_glm(g, dump, rep, mut):
    A = 'glm-dsa'
    kv = g.kv
    n_layer = kv[f'{A}.block_count'] - kv.get(f'{A}.nextn_predict_layers', 0)
    E = kv[f'{A}.embedding_length']
    eps = kv[f'{A}.attention.layer_norm_rms_epsilon']
    # MLA latent norms (q_a_layernorm, kv_a_layernorm): transformers GlmMoeDsaAttention builds them without
    # config.rms_norm_eps -> GlmMoeDsaRMSNorm default 1e-6 (L49, L416, L424); a GGUF may carry its own value
    lat_eps = kv.get(f'{A}.attention.latent_norm_rms_epsilon', 1e-6)
    if mut == 'latent_eps_1e5':
        lat_eps = eps   # vLLM deepseek_v2.py: RMSNorm(q_lora_rank / kv_lora_rank, eps=config.rms_norm_eps)
    n_used = kv[f'{A}.expert_used_count']
    w_scale = kv[f'{A}.expert_weights_scale']
    n_dense = kv.get(f'{A}.leading_dense_block_count', 0)
    types = kv.get(f'{A}.attention.indexer.types', [1] * n_layer)
    idx_k = kv[f'{A}.attention.indexer.top_k']
    print(f'glm: n_layer {n_layer}, n_embd {E}, top-{n_used} x {w_scale}, dense lead {n_dense}, indexer types {types}, '
          f'norm eps {eps:g}, latent norm eps {lat_eps:g}')
    toks = recover_tokens(g, dump, 'token_embd.weight', E)
    nt = len(toks)
    print(f'glm: {nt} prompt tokens recovered from the dump')

    n_full = sum(1 for t in types[:n_layer] if t)
    rep.eq('IndexShare: one indexer op per full layer only', dump.count('LIGHTNING_INDEXER') == n_full,
           f'{dump.count("LIGHTNING_INDEXER")} LIGHTNING_INDEXER nodes, {n_full} full layers')
    prev_topk = None
    for il in range(n_layer):
        print(f'-- layer {il} ({"full" if types[il] else "shared"} indexer, {"dense" if il < n_dense else "MoE"})')
        check_glm_latent_norms(g, dump, rep, il, lat_eps)
        if types[il]:
            check_glm_indexer_k(g, dump, rep, mut, il, E, nt)
            n_ih = kv[f'{A}.attention.indexer.head_count']
            dh = kv[f'{A}.attention.indexer.key_length']
            n_rot = kv[f'{A}.rope.dimension_count']
            base = kv[f'{A}.rope.freq_base']
            # GLM: interleaved RoPE in the indexer too (DeepSeek-V3.2 uses NeoX there), rope part FIRST
            rp = rope_interleaved if mut != 'idx_neox_rope' else rope_neox
            xs = rows_of(*dump.get(f'attn_norm-{il}'))
            wk = g.f32(f'blk.{il}.indexer.attn_k.weight')[1]
            lw = g.f32(f'blk.{il}.indexer.k_norm.weight')[1]
            lb = g.f32(f'blk.{il}.indexer.k_norm.bias')[1]
            keys = [rp(layernorm(matvec(wk, E, dh, x), 1e-6, lw, lb), 0, n_rot, j, base) for j, x in enumerate(xs)]
            check_indexer_score(dump, rep, mut, f'L{il} indexer', f'indexer_score-{il}',
                                rows_of(*dump.get(f'qr-{il}', 'MUL')), xs,
                                g.f32(f'blk.{il}.indexer.attn_q_b.weight')[1], g.f32(f'blk.{il}.indexer.proj.weight')[1],
                                keys, n_ih, dh, lambda q, t: rp(q, 0, n_rot, t, base), lambda t, j: j <= t)
            check_topk(dump, rep, f'indexer_score-{il}', glm_topk_name(dump, types, il), idx_k, f'L{il} indexer top-k')
        ckv = rows_of(*dump.get(f'kv_cmpr_pe-{il}', 'MUL_MAT', 0))
        topk = rows_of(*dump.get(glm_topk_name(dump, types, il)))
        check_glm_attention(g, dump, rep, mut, il, lat_eps, ckv, range(nt), topk)
        if il >= n_dense:
            check_router_glm(g, dump, rep, mut, il, n_used, w_scale, nt)
            check_ffn(g, dump, rep, mut, il, A, n_used, 0.0, 0.0)


def glm_topk_name(dump, types, il):
    """The top-k node of the full layer that layer il reads. A shared layer re-names the same tensor
    (cb(top_k, "top_k", il)), so it carries the name of the last layer of its group."""
    src = il
    while not types[src]:
        src -= 1
    end = src + 1
    while end < len(types) and not types[end]:
        end += 1
    for j in reversed(range(src, end)):
        if dump.find(f'top_k-{j}') is not None:
            return f'top_k-{j}'
    raise KeyError(f'no top_k node for layer {il}')


def check_glm_latent_norms(g, dump, rep, il, lat_eps):
    """q_resid = q_a_layernorm(q_a_proj x) and the kv latent kv_a_layernorm(kv_a[:kv_lora_rank]), eps = lat_eps."""
    kvl = g.kv['glm-dsa.attention.kv_lora_rank']
    for label, src, dst, wname, width in (
            ('q latent q_a_layernorm', f'qr-{il}', f'qr-{il}', 'attn_q_a_norm', None),
            ('kv latent kv_a_layernorm', f'kv_cmpr_pe-{il}', f'kv_cmpr-{il}', 'attn_kv_a_norm', kvl)):
        x = [list(r[:width] if width else r) for r in rows_of(*dump.get(src, 'MUL_MAT', 0))]
        w = g.f32(f'blk.{il}.{wname}.weight')[1]
        got = dump.get(dst, 'MUL')[1]
        ref = [rmsnorm(r, lat_eps, w) for r in x]
        ms = sum(v * v for r in x for v in r) / sum(len(r) for r in x)
        rep.err(f'L{il} {label} (eps {lat_eps:g})', rel_err(list(got), [v for r in ref for v in r]),
                note=f'mean x^2 {ms:.1e}')


def check_glm_indexer_k(g, dump, rep, mut, il, E, nt):
    # occurrences of "indexer_k-il": 0 = wk(x), 1 = k_norm(.), 2 = rope, 3 = Hadamard
    hits = [r for r in dump.rows if r[1] == f'indexer_k-{il}']
    if len(hits) < 2:
        rep.eq(f'L{il} indexer k LayerNorm', False, 'nodes missing')
        return
    k0 = rows_of(*dump.get(f'indexer_k-{il}', hits[0][2], 0))
    k1 = rows_of(*dump.get(f'indexer_k-{il}', hits[1][2], 0 if hits[1][2] != hits[0][2] else 1))
    w = g.f32(f'blk.{il}.indexer.k_norm.weight')[1]
    b = g.f32(f'blk.{il}.indexer.k_norm.bias')[1]
    e = 0.0 if mut == 'idx_ln_eps0' else 1e-6      # transformers GlmMoeDsaIndexer: nn.LayerNorm(128, eps=1e-6)
    ref = [layernorm(list(r), e, w, b) for r in k0]
    rep.err(f'L{il} indexer k_norm LayerNorm (eps 1e-6, bias)',
            rel_err([v for r in k1 for v in r], [v for r in ref for v in r]), tol=2e-6)


def check_router_glm(g, dump, rep, mut, il, n_used, w_scale, nt):
    ne, logits = dump.get(f'ffn_moe_logits-{il}')
    n_exp = ne[0]
    bias = g.f32(f'blk.{il}.exp_probs_b.bias')[1]
    _, topk = dump.get(f'ffn_moe_topk-{il}')
    wname = 'ffn_moe_weights_scaled' if w_scale not in (0.0, 1.0) else 'ffn_moe_weights_norm'
    _, wts = dump.get(f'{wname}-{il}')
    bad = amb = 0
    num = den = 0.0
    for t in range(len(logits) // n_exp):   # the last layer only routes the output rows
        s = [sigmoid(v) for v in logits[t * n_exp:(t + 1) * n_exp]]
        ref_sel, a = topk_set([s[i] + bias[i] for i in range(n_exp)], n_used)
        got = [int(v) for v in topk[t * n_used:(t + 1) * n_used]]
        amb += a
        bad += 0 if (set(got) == ref_sel or a) else 1
        ws = sum(s[i] for i in got) + 1e-20
        for j, i in enumerate(got):
            ref = s[i] / ws * (w_scale if mut != 'no_route_scale' else 1.0)
            num += (ref - wts[t * n_used + j]) ** 2
            den += ref * ref
    rep.eq(f'L{il} router top-{n_used} (sigmoid + correction bias)', bad == 0, f'{bad} differ, {amb} near-ties skipped')
    rep.err(f'L{il} router weights (s/(sum+1e-20)*{w_scale})', math.sqrt(num / den))


def check_glm_attention(g, dump, rep, mut, il, lat_eps, ckv, positions, tk_rows):
    """transformers GlmMoeDsaAttention (expanded MLA, interleaved RoPE, scale qk_head_dim^-0.5) restricted to
    the indexer's top-k keys, compared with the attention output before o_proj. lat_eps = kv latent norm eps."""
    A = 'glm-dsa'
    kv = g.kv
    n_head = kv[f'{A}.attention.head_count']
    n_rot = kv[f'{A}.rope.dimension_count']
    base = kv[f'{A}.rope.freq_base']
    kvl = kv[f'{A}.attention.kv_lora_rank']
    dk = kv[f'{A}.attention.key_length_mla']
    dv = kv[f'{A}.attention.value_length_mla']
    nope = dk - n_rot
    rope = rope_interleaved if mut != 'attn_neox_rope' else rope_neox
    q_all = rows_of(*dump.get(f'q-{il}', 'MUL_MAT', 0))
    kvn = g.f32(f'blk.{il}.attn_kv_a_norm.weight')[1]
    wkb = g.f32(f'blk.{il}.attn_k_b.weight')[1]   # {nope, kvl, n_head}
    wvb = g.f32(f'blk.{il}.attn_v_b.weight')[1]   # {kvl, dv, n_head}
    lat = []
    kpe = []
    for pos, k in enumerate(ckv):
        lat.append(rmsnorm(list(k[:kvl]), lat_eps, kvn))
        kpe.append(rope(list(k[kvl:kvl + n_rot]), 0, n_rot, pos, base))
    scale = 1.0 / math.sqrt(dk)
    # expanded MLA keys k_nope[h][j] = W_kb[h] . latent_j (HF expands with kv_b_proj; same as the absorbed form)
    kn_all = [[[sum(wkb[n + nope * c + nope * kvl * h] * lat[j][c] for c in range(kvl)) for n in range(nope)]
               for j in range(len(ckv))] for h in range(n_head)]
    out = []
    for t, pos in enumerate(positions):
        allowed = set(range(pos + 1))
        if mut != 'attn_no_topk':
            allowed &= set(int(v) for v in tk_rows[t])
        vis = sorted(allowed)
        row = []
        for h in range(n_head):
            q = q_all[t][h * dk:(h + 1) * dk]
            qn, qp = q[:nope], rope(list(q[nope:]), 0, n_rot, pos, base)
            sc = []
            for j in vis:
                kn = kn_all[h][j]
                sc.append((sum(a * b for a, b in zip(qn, kn)) + sum(a * b for a, b in zip(qp, kpe[j]))) * scale)
            mx = max(sc)
            ex = [math.exp(v - mx) for v in sc]
            s = sum(ex)
            ctx = [sum(e * lat[j][c] for e, j in zip(ex, vis)) / s for c in range(kvl)]
            row.extend(sum(wvb[c + kvl * d + kvl * dv * h] * ctx[c] for c in range(kvl)) for d in range(dv))
        out.append(row)
    got = dump.get(f'kqv_out-{il}')
    rep.err(f'L{il} MLA attention (interleaved RoPE, 1/sqrt({dk}), top-k mask)',
            rel_err(list(got[1]), [v for r in out for v in r]), tol=ATTN_TOL)


def check_glm_mtp(g, dump, rep, mut):
    a = 'glm-dsa'
    kv = g.kv
    trunk, *draft = dump.evals()
    check_glm(g, trunk, rep, mut)
    il = kv[f'{a}.block_count'] - 1
    src = il if g.has(f'blk.{il}.indexer.attn_k.weight') else max(
        i for i in range(il) if kv[f'{a}.attention.indexer.types'][i])
    n_ih = kv[f'{a}.attention.indexer.head_count']
    dh = kv[f'{a}.attention.indexer.key_length']
    k = kv[f'{a}.attention.indexer.top_k']
    n_rot = kv[f'{a}.rope.dimension_count']
    base = kv[f'{a}.rope.freq_base']
    E = kv[f'{a}.embedding_length']
    eps = kv[f'{a}.attention.layer_norm_rms_epsilon']
    lat_eps = kv.get(f'{a}.attention.latent_norm_rms_epsilon', 1e-6)
    n_used = kv[f'{a}.expert_used_count']
    w_scale = kv[f'{a}.expert_weights_scale']
    toks = recover_tokens(g, trunk, 'token_embd.weight', E)
    target_h = rows_of(*trunk.get('h_nextn'))
    _, emb = g.f32('token_embd.weight')
    print(f'MTP block {il}: indexer weights from block {src}, {len(toks)} rows')

    def weight(name, layer=il):
        return g.f32(f'blk.{layer}.{name}.weight')[1]

    def compare(d, node, want, tol=None):
        got = d.get(node)[1]
        rep.err(node, rel_err(list(got), [v for row in want for v in row]), tol=tol)

    wk = weight('indexer.attn_k', src)
    lw = weight('indexer.k_norm', src)
    lb = g.f32(f'blk.{src}.indexer.k_norm.bias')[1]
    ckv, keys = [], []
    start = 0
    cached_selection = None
    recycled = None
    # Corresponds to the batch schedule in llama-eval-callback's LLAMA_DEBUG_MTP mode.
    plan = [(1, 0), (2, 1), (len(toks) - 3, -1), (len(toks) - 2, 0),
            (len(toks) - 1, 1), (len(toks), 0)]
    rep.eq('MTP eval count', len(draft) == len(plan), f'{len(draft)} graphs')
    for d, (end, step) in zip(draft, plan):
        positions = range(start, end)
        name = f'MTP pos {start}..{end - 1} step {step}'
        print(f'-- {name}')
        compare(d, f'mtp_enorm-{il}', [rmsnorm(emb[toks[p] * E:(toks[p] + 1) * E] if p else [0.] * E,
                                              eps, weight('nextn.enorm')) for p in positions])
        compare(d, f'mtp_hnorm-{il}', [rmsnorm(recycled if step > 0 else target_h[p - 1] if p else [0.] * E,
                                              eps, weight('nextn.hnorm')) for p in positions])
        es = rows_of(*d.get(f'mtp_enorm-{il}'))
        hs = rows_of(*d.get(f'mtp_hnorm-{il}'))
        compare(d, f'mtp_eh_proj-{il}', [matvec(weight('nextn.eh_proj'), 2 * E, E, list(e) + list(h))
                                        for e, h in zip(es, hs)])
        hidden = rows_of(*d.get(f'mtp_eh_proj-{il}'))
        compare(d, f'attn_norm-{il}', [rmsnorm(h, eps, weight('attn_norm')) for h in hidden])
        xs = rows_of(*d.get(f'attn_norm-{il}'))
        keys += [rope_interleaved(layernorm(matvec(wk, E, dh, x), 1e-6, lw, lb), 0, n_rot, p, base)
                 for x, p in zip(xs, positions)]
        ckv += rows_of(*d.get(f'kv_cmpr_pe-{il}', 'MUL_MAT', 0))
        check_glm_latent_norms(g, d, rep, il, lat_eps)
        reuse = step > 0
        rep.eq(f'{name} indexer scoring', d.count('LIGHTNING_INDEXER') == (0 if reuse else 1),
               f'{d.count("LIGHTNING_INDEXER")} LIGHTNING_INDEXER nodes')
        if reuse:
            selected = [cached_selection]
        else:
            score = f'indexer_score-{il}'
            topk = f'top_k-{il}'
            check_indexer_score(d, rep, mut, name, score, rows_of(*d.get(f'qr-{il}', 'MUL')), xs,
                                weight('indexer.attn_q_b', src), weight('indexer.proj', src), keys, n_ih, dh,
                                lambda q, t: rope_interleaved(q, 0, n_rot, start + t, base),
                                lambda t, j: j <= start + t)
            check_topk(d, rep, score, topk, k, f'{name} top-k')
            selected = [{int(j) for j in row if j <= p} for row, p in zip(rows_of(*d.get(topk)), positions)]
            if step == 0:
                cached_selection = selected[0]
        mask = [{j for j, v in enumerate(row) if v != -math.inf}
                for row in rows_of(*d.get(f'kq_mask_top_k-{il}'))]
        rep.eq(f'{name} visible MLA keys', mask == selected, f'{[len(s) for s in mask]} keys per query')
        check_glm_attention(g, d, rep, 'attn_no_topk' if mut == 'mtp_dense' else mut,
                            il, lat_eps, ckv, positions, selected)
        v = rows_of(*d.get(f'kqv_out-{il}'))
        compare(d, f'mtp_attn_out-{il}', [matvec(weight('attn_output'), len(row), E, row) for row in v])
        attn = rows_of(*d.get(f'mtp_attn_out-{il}'))
        compare(d, f'mtp_ffn_inp-{il}', [[x + y for x, y in zip(h, att)] for h, att in zip(hidden, attn)])
        residual = rows_of(*d.get(f'mtp_ffn_inp-{il}'))
        compare(d, f'mtp_ffn_norm-{il}', [rmsnorm(h, eps, weight('ffn_norm')) for h in residual])
        check_router_glm(g, d, rep, mut, il, n_used, w_scale, len(positions))
        check_ffn(g, d, rep, mut, il, a, n_used, 0.0, 0.0, prefix='mtp_')
        ffn = rows_of(*d.get(f'mtp_ffn_out-{il}'))
        head_h = [rmsnorm([x + y for x, y in zip(h, f)], eps, weight('nextn.shared_head_norm'))
                  for h, f in zip(residual, ffn)]
        compare(d, 'h_nextn', head_h)
        recycled = rows_of(*d.get('h_nextn'))[-1]
        vocab = len(emb) // E
        compare(d, 'result_output', [matvec(weight('nextn.shared_head_head'), E, vocab, h) for h in head_h])
        start = end


# ------------------------------------------------------------------------------------------- main
def cmd_check(argv):
    model, ddir = argv[0], argv[1]
    mut = next((a.split('=', 1)[1] for a in argv[2:] if a.startswith('--mutate=')), '')
    tol = float(next((a.split('=', 1)[1] for a in argv[2:] if a.startswith('--tol=')), '1e-4'))
    global ATTN_TOL
    ATTN_TOL = float(next((a.split('=', 1)[1] for a in argv[2:] if a.startswith('--attn-tol=')), str(ATTN_TOL)))
    g = Gguf(model)
    dump = Dump(ddir)
    rep = Report(tol)
    arch = g.kv['general.architecture']
    if mut:
        print(f'NEGATIVE CONTROL: reference mutated ({mut}), at least one check must FAIL')
    try:
        if arch == 'deepseek41':
            check_dsv41(g, dump, rep, mut)
        elif arch == 'glm-dsa':
            if g.kv.get('glm-dsa.nextn_predict_layers'):
                check_glm_mtp(g, dump, rep, mut)
            else:
                check_glm(g, dump, rep, mut)
        else:
            print(f'unsupported arch {arch}')
            return 2
    except KeyError as e:
        print(f'ERROR: {e}')
        return 2
    print(f'graph-ref-check {arch}: {rep.n - rep.fails}/{rep.n} checks passed')
    return 0 if rep.fails == 0 else 1


def cmd_same(argv):
    """same DUMP_A DUMP_B [--nodes=a,b] [--tol=X]: the last occurrence of each node agrees (rel err <= tol).
    Ties decode-sized ubatches (DSV4.1 sparse gather path, compressor state restore, Engram history from the
    cache, FA decode kernels) to a single-ubatch run whose nodes were checked against the reference."""
    a, b = Dump(argv[0]), Dump(argv[1])
    nodes = next((x.split('=', 1)[1] for x in argv[2:] if x.startswith('--nodes=')), 'result_norm,result_output').split(',')
    tol = float(next((x.split('=', 1)[1] for x in argv[2:] if x.startswith('--tol=')), '1e-3'))
    rep = Report(tol)
    for n in nodes:
        _, x = a.get(n)
        _, y = b.get(n)
        if len(x) != len(y):
            rep.eq(f'{n} shape', False, f'{len(x)} vs {len(y)} values')
            continue
        rep.err(f'{n}: {os.path.basename(argv[1].rstrip("/"))} vs {os.path.basename(argv[0].rstrip("/"))}',
                rel_err(list(y), list(x)))
    print(f'graph-ref-check same: {rep.n - rep.fails}/{rep.n} checks passed')
    return 0 if rep.fails == 0 else 1


if __name__ == '__main__':
    cmds = {'patch': cmd_patch, 'mtp-fixture': cmd_mtp_fixture, 'check': cmd_check, 'same': cmd_same}
    if len(sys.argv) < 3 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(2)
    sys.exit(cmds[sys.argv[1]](sys.argv[2:]))
