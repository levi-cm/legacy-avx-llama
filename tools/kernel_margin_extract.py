#!/usr/bin/env python3
"""Extract a contiguous, explicitly selected loop from objdump or dumpbin.

GNU: objdump -dw -Mintel FILE > FILE.dis
MSVC: dumpbin /disasm FILE > FILE.dis
Addresses are hexadecimal; end is the address of the last instruction, inclusive.
The raw bytes retain the compiler's exact encodings and the assembly is for
llvm-mca (Intel syntax). Select a straight-line loop with a single backedge;
this utility intentionally does not guess loop work/iteration or flatten CFGs.
"""
import argparse
import re
from pathlib import Path

LINE = re.compile(r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)(\S.*)$")
BRANCH = re.compile(r"^(j\w+|loop\w*)\s+(?:0x)?([0-9a-fA-F]+)(?:h)?(?:\s+.*)?$", re.I)


def extract(text, start, end):
    rows = []
    for line in text.splitlines():
        m = LINE.match(line)
        if m and start <= int(m[1], 16) <= end:
            rows.append((int(m[1], 16), bytes.fromhex(m[2]), m[3].split('#')[0].strip()))
    if not rows or rows[0][0] != start or rows[-1][0] != end:
        raise ValueError('range does not match instruction boundaries (use objdump -w)')
    for (a, data, _), (b, _, _) in zip(rows, rows[1:]):
        if a + len(data) != b:
            raise ValueError(f'discontinuity after {a:x}; wrapped bytes or multiple sections')
    asm = ['.intel_syntax noprefix', '.text', '.Lstart:']
    for i, (a, _, op) in enumerate(rows):
        m = BRANCH.match(op)
        if m:
            if i != len(rows) - 1 or int(m[2], 16) != start:
                raise ValueError(f'{a:x}: loop has non-final or non-backedge branch: {op}')
            op = m[1] + ' .Lstart'
        elif re.match(r'^(call|ret|j\w+|loop\w*)\b', op, re.I):
            raise ValueError(f'{a:x}: unsupported control flow: {op}')
        # dumpbin uses MASM hex suffixes. Convert those before LLVM assembly.
        op = re.sub(r'\b([0-9][0-9a-fA-F]*)h\b', r'0x\1', op, flags=re.I)
        asm.append('    ' + op)
    if not BRANCH.match(rows[-1][2]):
        raise ValueError('last instruction must be the loop backedge')
    return b''.join(row[1] for row in rows), '\n'.join(asm) + '\n'


def trace_asm(text, ranges):
    """Flatten a manually checked dynamic path for llvm-mca resource bounds.

    Ranges are (start, end, repeat), inclusive instruction boundaries. All
    control-flow instructions except the last are retargeted to the next
    instruction; LLVM models them but does not execute branches. This is NOT
    an address-faithful uiCA block (no claim about frontend/dependencies).
    """
    result = ['.intel_syntax noprefix', '.text', '.Lstart:']
    rows = []
    for start, end, repeat in ranges:
        part = []
        for line in text.splitlines():
            m = LINE.match(line)
            if m and start <= int(m[1], 16) <= end:
                part.append((int(m[1], 16), bytes.fromhex(m[2]), m[3].split('#')[0].strip()))
        if not part or part[0][0] != start or part[-1][0] != end:
            raise ValueError(f'bad trace range {start:x}:{end:x}')
        if any(a + len(data) != b for (a, data, _), (b, _, _) in zip(part, part[1:])):
            raise ValueError('discontinuous trace range')
        rows.extend(part * repeat)
    for i, (_, _, op) in enumerate(rows):
        branch = BRANCH.match(op)
        if branch:
            label = '.Lstart' if i == len(rows) - 1 else f'.Lnext{i}'
            result.append(f'    {branch[1]} {label}')
            if i != len(rows) - 1:
                result.append(label + ':')
        elif re.match(r'^(call|ret|j\w+|loop\w*)\b', op, re.I):
            raise ValueError(f'unsupported trace control flow {op}')
        else:
            result.append('    ' + re.sub(r'\b([0-9][0-9a-fA-F]*)h\b', r'0x\1', op, flags=re.I))
    return '\n'.join(result) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('disassembly', type=Path)
    p.add_argument('start', type=lambda s: int(s, 16))
    p.add_argument('end', type=lambda s: int(s, 16))
    p.add_argument('prefix', type=Path)
    args = p.parse_args()
    raw, asm = extract(args.disassembly.read_text(errors='replace'), args.start, args.end)
    args.prefix.with_suffix('.bin').write_bytes(raw)
    args.prefix.with_suffix('.s').write_text(asm)
    print(f'{len(raw)} bytes; uiCA -alignmentOffset {args.start % 64}')


if __name__ == '__main__':
    main()
