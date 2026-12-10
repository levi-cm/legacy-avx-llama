#!/usr/bin/env python3
"""Reference decoder for MXFP8, written from the OCP Microscaling (MX) v1.1 spec.

MXFP8 block (33 bytes, 32 values):
  - 1 x E8M0 scale: value = 2^(e - 127), e = 0xFF is NaN. e = 0 is 2^-127 (a *subnormal* fp32).
  - 32 x OCP E4M3 values: sign, 4 exponent bits with bias 7, 3 mantissa bits, max 448, no infinities,
    S.1111.111 (0x7F and 0xFF) is NaN.
  value = e4m3_code_value * e8m0_scale

This is an independent numpy implementation, used to check the C decoder of GGML_TYPE_MXFP8
bit-for-bit and to look at real MXFP8 data:

  python scripts/mxfp8_ref.py                              # dump the reference table the C test dumps
  python scripts/mxfp8_ref.py --check tmp/mxfp8-c-dump.txt  # compare a `test-mxfp8 --dump` file
  python scripts/mxfp8_ref.py BLOB --rows 4 --width 256     # decode rows of a raw MXFP8 blob
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

BLOCK_VALUES = 32
BLOCK_BYTES = 33
QK = BLOCK_VALUES

# the scales tests/test-mxfp8.cpp covers: the subnormal minimum, 2^-126, 1, 2, larger exponents and
# the two ends of the encoding (0xFE is the largest finite scale, 0xFF is NaN)
TEST_SCALES = (0, 1, 126, 127, 128, 129, 200, 254, 255)


def e8m0_to_fp32(e: np.ndarray) -> np.ndarray:
    """E8M0 exponent byte -> fp32 scale. 0xFF decodes to NaN, 0 to the 2^-127 subnormal."""
    e = np.asarray(e, dtype=np.uint8)
    with np.errstate(over="ignore"):
        finite = np.exp2(e.astype(np.int32) - 127).astype(np.float32)
    out = np.where(e == 0xFF, np.float32(np.nan), finite)
    return out.astype(np.float32, copy=False)


def e4m3_to_fp32(bits: np.ndarray) -> np.ndarray:
    """OCP E4M3 byte -> fp32. NaN for 0x7F/0xFF, signed zero preserved."""
    b = np.asarray(bits, dtype=np.uint8)
    sign = np.where(b & 0x80, np.float32(-1.0), np.float32(1.0))
    mag = b & np.uint8(0x7F)
    exp = (mag >> np.uint8(3)).astype(np.int32)
    man = (mag & np.uint8(0x07)).astype(np.float32)
    # subnormals: M * 2^-9; normals: (1 + M/8) * 2^(E-7). Both are exact in fp32.
    val = np.where(
        exp == 0,
        man * np.float32(2.0 ** -9),
        (np.float32(1.0) + man * np.float32(0.125)) * np.exp2(exp - 7).astype(np.float32),
    )
    out = sign * val
    out = np.where(mag == 0x7F, np.float32(np.nan), out)
    return out.astype(np.float32, copy=False)


def decode_blocks(data: np.ndarray) -> np.ndarray:
    """(n*33,) uint8 -> (n, 32) float32."""
    raw = np.asarray(data, dtype=np.uint8)
    if raw.size % BLOCK_BYTES != 0:
        raise ValueError(f"{raw.size} bytes is not a multiple of the {BLOCK_BYTES}-byte MXFP8 block")
    blocks = raw.reshape(-1, BLOCK_BYTES)
    scale = e8m0_to_fp32(blocks[:, 0])
    values = e4m3_to_fp32(blocks[:, 1:])
    # a NaN scale (OCP MX: block contains NaN/Inf) makes the whole block NaN
    with np.errstate(over="ignore", invalid="ignore"):
        return (values * scale.reshape(-1, 1)).astype(np.float32, copy=False)


def reference_table(scales=TEST_SCALES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every E4M3 code under every scale, as (scale, code, fp32 bits)."""
    codes = np.arange(256, dtype=np.uint8)
    n = len(scales)
    block_codes = np.tile(codes, n)
    blk = np.zeros((n * 256, BLOCK_BYTES), dtype=np.uint8)
    blk[:, 1:] = block_codes.reshape(-1, 1)  # 32 copies of one code per block
    blk[:, 0] = np.repeat(np.array(scales, dtype=np.uint8), 256)
    dec = decode_blocks(blk.ravel())
    dec = dec.reshape(n, 256, BLOCK_VALUES)
    first = dec[:, :, :1]
    assert np.all((dec == first) | (np.isnan(dec) & np.isnan(first))), "block values differ"
    bits = dec.reshape(n, 256, BLOCK_VALUES)[:, :, 0].view(np.uint32)
    sc = np.repeat(np.array(scales, dtype=np.uint8), 256)
    return sc, np.tile(codes, n), bits.ravel()


def bits_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit equality that treats any NaN as equal to any NaN (the NaN payload is not specified)."""
    fa = a.view(np.float32)
    fb = b.view(np.float32)
    same_nan = np.isnan(fa) & np.isnan(fb)
    return same_nan | (a == b)


def check(path: str) -> int:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            scale, code, bits = line.split()
            rows.append((int(scale), int(code), int(bits, 16)))

    if not rows:
        print(f"{path}: no data lines")
        return 1

    sc = np.array([r[0] for r in rows], dtype=np.uint8)
    co = np.array([r[1] for r in rows], dtype=np.uint8)
    cb = np.array([r[2] for r in rows], dtype=np.uint32)

    with np.errstate(over="ignore", invalid="ignore"):
        ref = (e4m3_to_fp32(co) * e8m0_to_fp32(sc)).astype(np.float32)
    ref_bits = ref.view(np.uint32)
    ok = bits_equal(cb, ref_bits)

    n_bad = int((~ok).sum())
    for i in np.nonzero(~ok)[0][:20]:
        print(f"  mismatch: scale {rows[i][0]:3d} code {rows[i][1]:3d} ({rows[i][1]:#04x}): "
              f"C {rows[i][2]:08x} reference {int(ref_bits[i]):08x}")
    print(f"{path}: {len(rows)} values compared, {n_bad} mismatches -> {'FAIL' if n_bad else 'bit-exact'}")
    return 1 if n_bad else 0


def decode_blob(path: str, rows: int, width: int, offset: int) -> int:
    data = np.fromfile(path, dtype=np.uint8, count=rows * width // BLOCK_VALUES * BLOCK_BYTES, offset=offset)
    if data.size == 0:
        print(f"{path}: nothing read")
        return 1
    dec = decode_blocks(data)
    row_blocks = width // BLOCK_VALUES
    for r in range(min(rows, dec.shape[0] // row_blocks)):
        row = dec[r * row_blocks:(r + 1) * row_blocks].ravel()
        print(f"row {r}: " + " ".join(f"{v:.6g}" for v in row[:16]) + (" ..." if row.size > 16 else ""))
        print(f"  fp32 bits: " + " ".join(f"{b:08x}" for b in row[:8].view(np.uint32)))
    print(f"{len(data)} bytes = {dec.shape[0]} blocks = {dec.shape[0] // row_blocks} rows of {width} values")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="MXFP8 (OCP MX v1.1) reference decoder")
    ap.add_argument("blob", nargs="?", help="raw MXFP8 blob to decode")
    ap.add_argument("--check", metavar="FILE", help="compare a `test-mxfp8 --dump` file against this decoder")
    ap.add_argument("--rows", type=int, default=4, help="rows to decode from BLOB (default 4)")
    ap.add_argument("--width", type=int, default=256, help="values per row, a multiple of 32 (default 256)")
    ap.add_argument("--offset", type=int, default=0, help="byte offset into BLOB (default 0)")
    args = ap.parse_args(argv)

    if args.check:
        return check(args.check)

    if args.blob:
        if args.width % BLOCK_VALUES != 0:
            ap.error(f"--width must be a multiple of {BLOCK_VALUES}")
        return decode_blob(args.blob, args.rows, args.width, args.offset)

    sc, co, bits = reference_table()
    print("# ggml mxfp8 type 44: 1 x E8M0 + 32 x E4M3 per block")
    print("# scale code fp32_bits")
    for s, c, b in zip(sc, co, bits):
        print(f"{int(s):3d} {int(c):3d} {int(b):08x}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
