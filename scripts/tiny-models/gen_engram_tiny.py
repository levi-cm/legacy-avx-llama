#!/usr/bin/env python3
"""Make deterministic PLE-only GGUF shards overriding task 003's tiny deepseek41.

No numpy or quantizer needed. The F32 shard is an independent decode of exactly
the same finite MXFP8 bytes, not the original unquantized embedding. The
mislabeled shard deliberately writes type 43 with the type-44 payload as shipped
by Unsloth. The backbone is unchanged and shared by all variants.
"""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

NAME = b"per_layer_token_embd.weight"
# gen_tiny.py defaults: 32 values per row, two heads with 251 and 257 buckets.
WIDTH, ROWS = 32, 508


def pad(data):
    return data + bytes(-len(data) % 32)


def shard(width, qtype, payload):
    # GGUF v3, one tensor, zero metadata keys (default alignment 32).
    header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(NAME)) + NAME
    header += struct.pack("<IQQIQ", 2, width, ROWS, qtype, 0)
    return pad(header) + payload


def decode(scale, code):
    magnitude = code & 127
    exp, mantissa = divmod(magnitude, 8)
    value = math.ldexp(mantissa / 8 if exp == 0 else 1 + mantissa / 8,
                       -6 if exp == 0 else exp - 7)
    return math.ldexp(-value if code & 128 else value, scale - 127)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    mx = bytearray()
    floats = bytearray()
    for row in range(ROWS):
        scale = 115 + row % 5
        mx.append(scale)
        for col in range(WIDTH):
            # Traverse both signs and all finite E4M3 magnitudes, including
            # subnormals. Avoid negative zero so F32 bit comparison is simple.
            code = (row * 37 + col * 13) % 127
            if code and (row + col) % 2:
                code |= 128
            mx.append(code)
            floats.extend(struct.pack("<f", decode(scale, code)))

    variants = {
        "f32": shard(WIDTH, 0, pad(floats)),
        "mxfp8": shard(WIDTH, 44, pad(mx)),
        "mislabeled": shard(WIDTH, 43, pad(mx)),
        "truncated": shard(WIDTH, 44, mx[:-64]),
        "odd-size": shard(WIDTH, 43, pad(mx) + bytes(32)),
        "odd-width": shard(WIDTH - 1, 44, pad(mx)),
    }
    manifest = {
        "manifest_version": 1,
        "generator": "scripts/tiny-models/gen_engram_tiny.py",
        "backbone": args.base.name,
        "backbone_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
        "models": [],
    }
    for variant, data in variants.items():
        path = args.out / f"engram-{variant}.gguf"
        path.write_bytes(data)
        manifest["models"].append({
            "file": path.name, "arch": "deepseek41", "variant": variant,
            "params": WIDTH * ROWS, "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(variants)} Engram shards and MANIFEST.json in {args.out}")


if __name__ == "__main__":
    main()
