#!/usr/bin/env python3
"""kit/lib/gguf_info.py - read a GGUF *header* and print the fields the kit's serving stage uses.

Task 042: the kit picks its serving defaults (speculative decoding on/off, KV size note) from the
model family, which it must know **without loading tensors**: a 500 GB DSV4.1 Flash GGUF is not
something the kit may mmap on the target box just to read a string.

    python3 kit/lib/gguf_info.py /models/DeepSeek-V4.1-Flash-Q4.gguf

prints one ``key=value`` line per field, in this order:

    arch         general.architecture, "?" when the key is missing
    name         general.name (may be empty)
    nextn        <arch>.nextn_predict_layers, 0 when the key is missing
    block_count  <arch>.block_count, 0 when the key is missing
    mtp_tensor   1 when the model carries the upstream MTP/NextN head
                 (blk.<block_count-1>.nextn.eh_proj.weight), else 0
    family       deepseek41 | glm-dsa | other - the serving preset family (kit/lib/serving.sh)

Only the header is read: the metadata block and the tensor *table* (names/dims/offsets), never
tensor data, and no dependency outside the standard library - it has to work before the apt stage.
Scalar and string metadata values are parsed; arrays (tokenizer vocab, merge lists, ...) are
skipped element-wise and only their type/count are kept, so the memory use stays flat.

Exit codes: 0 ok, 2 the file is not a readable GGUF, 3 the header is truncated (partial download).
"""

from __future__ import annotations

import struct
import sys

GGUF_MAGIC = 0x46554747  # b"GGUF", little endian

# gguf value types (ggml/include/gguf.h)
(T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL,
 T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64) = range(13)

SCALAR = {
    T_UINT8:   ("<B", 1),
    T_INT8:    ("<b", 1),
    T_UINT16:  ("<H", 2),
    T_INT16:   ("<h", 2),
    T_UINT32:  ("<I", 4),
    T_INT32:   ("<i", 4),
    T_FLOAT32: ("<f", 4),
    T_BOOL:    ("<?", 1),
    T_UINT64:  ("<Q", 8),
    T_INT64:   ("<q", 8),
    T_FLOAT64: ("<d", 8),
}



class Truncated(Exception):
    pass


def _read(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise Truncated("unexpected end of file (partial download?)")
    return b


def _u32(f) -> int:
    return struct.unpack("<I", _read(f, 4))[0]


def _u64(f) -> int:
    return struct.unpack("<Q", _read(f, 8))[0]


def _string(f) -> str:
    n = _u64(f)
    if n > (1 << 28):  # not a plausible GGUF string; refuse instead of allocating
        raise Truncated("implausible string length: %d" % n)
    return _read(f, n).decode("utf-8", "replace")


def _skip_value(f, vtype: int) -> None:
    """Advance past one value of ``vtype`` without keeping it."""
    if vtype in SCALAR:
        fmt, size = SCALAR[vtype]
        f.seek(size, 1)
        return
    if vtype == T_STRING:
        n = _u64(f)
        if n > (1 << 28):
            raise Truncated("implausible string length: %d" % n)
        f.seek(n, 1)
        return
    if vtype == T_ARRAY:
        etype = _u32(f)
        count = _u64(f)
        if etype == T_STRING:
            for _ in range(count):
                n = _u64(f)
                f.seek(n, 1)
        elif etype in SCALAR:
            f.seek(SCALAR[etype][1] * count, 1)
        elif etype == T_ARRAY:
            for _ in range(count):
                _skip_value(f, T_ARRAY)
        else:
            raise Truncated("unknown array element type %d" % etype)
        return
    raise Truncated("unknown value type %d" % vtype)


def read_header(path: str) -> dict:
    """Return {"arch", "name", "nextn", "block_count", "mtp_tensor"} for a GGUF file."""
    with open(path, "rb") as f:
        if _u32(f) != GGUF_MAGIC:
            raise ValueError("not a GGUF file (bad magic)")
        version = _u32(f)
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version %d (need 2 or 3)" % version)
        n_tensors = _u64(f)
        n_kv = _u64(f)

        # scalar and string metadata is kept (a few hundred keys, kilobytes); arrays are the
        # tokenizer vocab / merge lists and are skipped element-wise
        meta = {}
        for _ in range(n_kv):
            key = _string(f)
            vtype = _u32(f)
            if vtype == T_STRING:
                meta[key] = _string(f)
            elif vtype in SCALAR:
                fmt, size = SCALAR[vtype]
                meta[key] = struct.unpack(fmt, _read(f, size))[0]
            else:
                _skip_value(f, vtype)

        arch = str(meta.get("general.architecture") or "?")
        nextn_key = arch + ".nextn_predict_layers"
        block_key = arch + ".block_count"

        # tensor table (header only: names, dims, type, offset)
        names = []
        for _ in range(n_tensors):
            name = _string(f)
            n_dims = _u32(f)
            f.seek(8 * n_dims, 1)
            f.seek(4 + 8, 1)  # ggml type + offset
            names.append(name)

    block_count = int(meta.get(block_key) or 0)
    nextn = int(meta.get(nextn_key) or 0)
    mtp = 0
    if block_count > 0:
        mtp_name = "blk.%d.nextn.eh_proj.weight" % (block_count - 1)
        mtp = 1 if mtp_name in names else 0
    return {
        "arch": arch,
        "name": str(meta.get("general.name") or ""),
        "nextn": nextn,
        "block_count": block_count,
        "mtp_tensor": mtp,
    }


def family_of(arch: str) -> str:
    """Serving preset family (kit/lib/serving.sh): the two models D26/D2 target, or "other"."""
    if arch == "deepseek41":
        return "deepseek41"
    if arch == "glm-dsa":
        return "glm-dsa"
    return "other"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # a Windows console/pipe would turn "\n" into "\r\n" and the shell parser would see a CR in
    # every value; the kit reads these lines through `read`, so keep them LF-only
    try:
        sys.stdout.reconfigure(newline="\n")
    except (AttributeError, ValueError):
        pass
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        sys.stderr.write(__doc__.splitlines()[0] + "\nusage: python3 kit/lib/gguf_info.py FILE\n")
        return 2
    path = argv[0]
    try:
        info = read_header(path)
    except (OSError, ValueError) as exc:
        sys.stderr.write("gguf_info: %s: %s\n" % (path, exc))
        return 2
    except Truncated as exc:
        sys.stderr.write("gguf_info: %s: %s\n" % (path, exc))
        return 3
    print("arch=%s" % info["arch"])
    print("name=%s" % info["name"])
    print("nextn=%d" % info["nextn"])
    print("block_count=%d" % info["block_count"])
    print("mtp_tensor=%d" % info["mtp_tensor"])
    print("family=%s" % family_of(info["arch"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
