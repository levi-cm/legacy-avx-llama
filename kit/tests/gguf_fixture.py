#!/usr/bin/env python3
"""kit/tests/gguf_fixture.py - write a minimal GGUF header for the kit tests (task 042).

The kit reads model *headers* to pick serving defaults (kit/lib/gguf_info.py). The tests must not
depend on the 30-50 MB tiny models (or on the shared model dir) for that, so this writer emits the
GGUF v2/v3 header layout with a metadata block and a tensor table - and no tensor data at all,
which is exactly what the reader is allowed to look at.

    python3 kit/tests/gguf_fixture.py --out FILE --arch glm-dsa --nextn 1 --mtp

Used both from test_gguf_info.py (function) and from kit/tests/run-tests.sh (CLI).
"""

from __future__ import annotations

import argparse
import struct
import sys

T_STRING = 8
T_ARRAY = 9

# ggml tensor types (only the numeric id matters for the header layout)
GGML_TYPE_F32 = 0


def _str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_string(key: str, value: str) -> bytes:
    return _str(key) + struct.pack("<I", T_STRING) + _str(value)


def _kv_u32(key: str, value: int) -> bytes:
    return _str(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_string_array(key: str, values) -> bytes:
    out = [_str(key), struct.pack("<I", T_ARRAY), struct.pack("<I", T_STRING)]
    out.append(struct.pack("<Q", len(values)))
    for v in values:
        out.append(_str(v))
    return b"".join(out)


def build_gguf(arch: str, name: str | None = None, nextn: int = 0, block_count: int = 4,
               mtp: bool = False, version: int = 3, vocab: int = 0) -> bytes:
    """Header bytes: magic, version, counts, metadata KV, tensor table. No tensor data."""
    if version not in (2, 3):
        raise ValueError("only GGUF v2/v3 headers are written here")
    kv = [
        _kv_string("general.architecture", arch),
        _kv_string("general.name", name if name is not None else "fixture-" + arch),
        _kv_u32(arch + ".block_count", block_count),
        # an array, like the tokenizer vocab: the reader must skip it, not keep it
        _kv_string_array("tokenizer.ggml.tokens", ["tok%d" % i for i in range(vocab)]),
    ]
    if nextn:
        kv.append(_kv_u32(arch + ".nextn_predict_layers", nextn))

    tensors = ["blk.%d.attn_q.weight" % i for i in range(block_count)]
    if mtp:
        tensors.append("blk.%d.nextn.eh_proj.weight" % (block_count - 1))
    tensors.append("token_embd.weight")

    out = [b"GGUF", struct.pack("<I", version)]
    out.append(struct.pack("<Q", len(tensors)))
    out.append(struct.pack("<Q", len(kv)))
    out.extend(kv)
    for tname in tensors:
        out.append(_str(tname))
        out.append(struct.pack("<I", 1))            # n_dims
        out.append(struct.pack("<Q", 32))           # ne[0]
        out.append(struct.pack("<I", GGML_TYPE_F32))
        out.append(struct.pack("<Q", 0))            # offset into the (absent) data section
    return b"".join(out)


def write_gguf(path: str, **kwargs) -> str:
    data = build_gguf(**kwargs)
    with open(path, "wb") as f:
        f.write(data)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="write a minimal GGUF header for kit tests")
    ap.add_argument("--out", required=True, help="file to write")
    ap.add_argument("--arch", required=True, help="general.architecture (deepseek41, glm-dsa, llama, ...)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--nextn", type=int, default=0, help="<arch>.nextn_predict_layers")
    ap.add_argument("--blocks", type=int, default=4, help="<arch>.block_count")
    ap.add_argument("--mtp", action="store_true", help="add blk.<N-1>.nextn.eh_proj.weight")
    ap.add_argument("--vocab", type=int, default=0, help="size of the (skipped) tokenizer array")
    args = ap.parse_args(argv)
    write_gguf(args.out, arch=args.arch, name=args.name, nextn=args.nextn,
               block_count=args.blocks, mtp=args.mtp, vocab=args.vocab)
    return 0


if __name__ == "__main__":
    sys.exit(main())
