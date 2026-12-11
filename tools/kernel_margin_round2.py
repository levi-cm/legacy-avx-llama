#!/usr/bin/env python3
"""Reproduce the fixed-path and exact-byte models in the round-2 margin audit.

Run in scratch with GCC objdump listings and MSVC COFF objects plus their
objdump -ht listings. The case file identifies the source interval, including
branch outcomes for a steady-state block when it contains nested loops.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

from kernel_margin_extract import BRANCH, LINE, extract, trace_asm

HEADER = re.compile(r'^([0-9a-f]+) <(.*)>:$')
SCOPE = re.compile(r'mxfp4_r4_snb|gem[vm]_q[46]_K_r4_snb|q4_r4_snb|iq4_xs_r4_snb|'
                   r'gem[vm]_q4_0_r4_snb|gem[vm]_iq4_nl_r4_snb|snb_q8_0_gem|q8_n[14]|'
                   r'Q0_AVX.*gemm<4, [12]|gemm@\$03\$0[01].*Q0_AVX|tiled.*(?:microtile|dot)|'
                   r'ggml_indexer_(?:dots|tg_tiles)|ggml_fa_q8_0|fa_kq4|fa_v[48]|fa_merge|index_(?:old|pp)|ggml_vec_dot_mxfp4')
SECTION = re.compile(r'^\s*(\d+)\s+\.text(?:\$\S+)?\s+([0-9a-f]+)\s+\S+\s+\S+\s+([0-9a-f]+)\s')
COFF_SYMBOL = re.compile(r'^\[\s*\d+\]\(sec\s+(\d+)\).*?\(ty\s+20\).*?0x0+ (\S+)$')


def samples(lines, stem, pattern):
    func = None
    seq = 0
    rows = []
    for line in [*lines, 'Disassembly of section __end__:']:
        start = HEADER.fullmatch(line)
        if start or line.startswith('Disassembly of section '):
            if func and rows and pattern.search(func):
                seq += 1
                name = f'{stem}-{seq}'
                yield name, func, rows
            func = start[2] if start else None
            rows = []
        found = LINE.match(line)
        if found:
            rows.append((int(found[1], 16), found[3], line))


def coff(path):
    symbols = path.read_text().splitlines()
    sections = {int(m[1])+1: (int(m[2], 16), int(m[3], 16))
                for line in symbols if (m := SECTION.match(line))}
    prefix = path.stem
    data = Path(prefix.removeprefix('ms-') + '.obj').read_bytes()
    for line in symbols:
        m = COFF_SYMBOL.match(line)
        if not m or not SCOPE.search(m[2]) or int(m[1]) not in sections:
            continue
        n = int(m[1])
        size, offset = sections[n]
        name = f'{prefix}-s{n}'
        raw = Path(name + '.raw')
        raw.write_bytes(data[offset:offset+size])
        dis = subprocess.check_output(
            ['objdump', '-Dw', '-Mintel', '-b', 'binary', '-m', 'i386:x86-64', str(raw)], text=True)
        rows = [(int(r[1], 16), r[3], line) for line in dis.splitlines() if (r := LINE.match(line))]
        yield name, m[2], rows


def run(seconds, *cmd):
    p = subprocess.run(['nice', '-n', '19', 'timeout', '-k', '5', str(seconds), *cmd],
                       text=True, capture_output=True, check=True)
    if p.stderr:
        print(p.stderr.rstrip(), file=sys.stderr)
    return p.stdout


def follow(text, start, end, decisions):
    rows = {int(m[1], 16): m for line in text.splitlines() if (m := LINE.match(line))}
    seen = Counter()
    path = []
    pc = start
    prev_end = None
    instructions = 0
    while True:
        row = rows[pc]
        if path and pc == prev_end:
            path[-1] = (path[-1][0], pc, 1)
        else:
            path.append((pc, pc, 1))
        if pc == end:
            break
        instructions += 1
        if instructions >= 10000:
            raise ValueError(f'path did not reach {end:x}')
        branch = BRANCH.match(row[3])
        prev_end = pc + len(bytes.fromhex(row[2]))
        target = prev_end
        if branch:
            taken = branch[1] == 'jmp'
            if pc in decisions:
                pattern = decisions[pc]
                taken = pattern[seen[pc] % len(pattern)] == '1'
                seen[pc] += 1
            elif not taken and int(branch[2], 16) < pc:
                raise ValueError(f'missing decision for backward branch {pc:x}')
            if taken:
                target = int(branch[2], 16)
        pc = target
    if seen.keys() != decisions.keys():
        raise ValueError(f'unused decisions: {decisions.keys() - seen.keys()}')
    return path


def score(line, parts, uica):
    name, file, kind, *ranges = line.split()
    start, end = map(lambda value: int(value, 16), ranges[0].partition('*')[0].split(':'))
    text = parts[file]
    if kind == 'exact':
        raw, asm = extract(text, start, end)
        obj = Path(name + '.bin')
        obj.write_bytes(raw)
        args = ['-raw', '-alignmentOffset', str(start % 64)]
    else:
        if kind == 'calls':
            helper_file, helper_range = ranges[1].split('@')
            lo, hi = map(lambda value: int(value, 16), helper_range.split(':'))
            helper = trace_asm(parts[helper_file], [(lo, hi, 1)])
            helper = helper.split('.Lstart:\n', 1)[1]
            caller = re.sub(r'(\s)call(\s+0x[0-9a-f]+)', r'\1jrcxz\2', text)
            asm = trace_asm(caller, [(start, end, 1)])
            asm, ncall = re.subn(r'    jrcxz (\.Lnext\d+)\n\1:\n',
                                 lambda m: f'    call {m[1]}\n{m[1]}:\n{helper}    ret\n', asm)
            if ncall != 16:
                raise ValueError(f'expected 16 helper calls, found {ncall}')
        elif kind == 'flow':
            decisions = {int(a, 16): v for a, v in (token.split('=') for token in ranges[1:])}
            spans = follow(text, start, end, decisions)
        else:
            spans = []
            for token in ranges:
                span, _, repeat = token.partition('*')
                a, b = map(lambda value: int(value, 16), span.split(':'))
                spans.append((a, b, int(repeat or 1)))
        if kind != 'calls':
            asm = trace_asm(text, spans)
        obj = Path(name + '.o')
        args = []
    asm = re.sub(r'(?:data16 )+nop', 'nop', asm)
    asm = re.sub(r'\b(?:cs|ds) (nop|jmp)', r'\1', asm)
    source = name + '.s'
    Path(source).write_text(asm)
    mca = run(40, 'llvm-mca', '-mcpu=sandybridge', '-iterations=100', source)
    Path(name + '.mca').write_text(mca)
    rt = re.search(r'Block RThroughput:\s+(\S+)', mca)[1]
    total = re.search(r'Total Cycles:\s+(\d+)', mca)[1]
    p0 = mca.rsplit('Resource pressure per iteration:', 1)[1].splitlines()[2].split()[2]
    if kind != 'exact':
        run(20, 'as', source, '-o', str(obj))
    tp = run(90, str(uica/'.venv/bin/python'), str(uica/'src/uiCA/uiCA.py'),
             str(obj), *args, '-arch', 'SNB', '-TPonly').strip()
    return f'{name}\t{tp}\t{rt}\t{p0}\t{int(total)/100:.2f}\t{asm.count("vpmaddubsw")}\t{asm.count("vpmaddwd")}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uica_root', type=Path)
    parser.add_argument('cases', type=Path)
    parser.add_argument('listings', type=Path, nargs='+')
    args = parser.parse_args()

    parts = {}
    for path in args.listings:
        if path.suffix == '.sym':
            records = coff(path)
        else:
            records = samples(path.read_text().splitlines(), path.stem, SCOPE)
        for name, _, rows in records:
            parts[name] = '\n'.join(line for _, _, line in rows) + '\n'

    failed = False
    print('case\tuiCA\tMCA RThr\tMCA p0\tMCA cycles/iter\tmaddubs\tmaddwd', flush=True)
    for line in args.cases.read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        try:
            print(score(line, parts, args.uica_root), flush=True)
        except (ValueError, KeyError, AttributeError, IndexError, subprocess.CalledProcessError) as err:
            print(f'{line}: {err}', file=sys.stderr, flush=True)
            if isinstance(err, subprocess.CalledProcessError):
                print(err.stderr, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
