#!/usr/bin/env python3
"""Static pre-check: flag instructions a Sandy Bridge (SNB) CPU cannot execute.

This is a heuristic gate, not an authoritative ISA validator: it looks at
mnemonics from `objdump -d`, which cannot tell vpaddd ymm from vpaddd xmm.
Use it for fast CI feedback; use QEMU (-cpu SandyBridge) as the real oracle.

Exit code 0 = no known-unsupported instruction found, 1 = hits, 2 = usage error.
"""
import re
import subprocess
import sys

# Mnemonics (or prefixes) that do not exist on Sandy Bridge.
DENY_PREFIX = (
    # FMA3 (Haswell)
    "vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vfmaddsub", "vfmsubadd",
    # F16C (Ivy Bridge)
    "vcvtph2ps", "vcvtps2ph",
    # AVX2-only vector integer / gather / broadcast / permute
    "vpmulld", "vpmuldq", "vpbroadcast", "vpermps", "vpermd", "vpermq",
    "vpermpd", "vpblendd", "vpsllvd", "vpsllvq", "vpsrlvd", "vpsrlvq",
    "vpsravd", "vpgather", "vpmaskmov", "vpbroadcastb", "vpbroadcastw",
    "vpbroadcastd", "vpbroadcastq", "vpinsrb", "vpextrb", "vpcmpeqb",
    # BMI1 / BMI2 / ABM scalar bit ops (not in SNB)
    "andn", "bextr", "blsi", "blsmsk", "blsr", "tzcnt", "lzcnt", "bzhi",
    "mulx", "pdep", "pext", "rorx", "sarx", "shlx", "shrx",
    # AVX-512 additions
    "vpternlog", "vpmadd52", "vpcompress", "vpexpand", "vpshld", "vpshrd",
    "vpconflict", "vplzcnt", "vpopcnt", "kand", "kor", "kxor", "knot",
    "kmov", "kshift", "vscatter", "vfixupimm", "vrcp14", "vrsqrt14",
    "vgetexp", "vgetmant", "vrange", "vreduce", "vdbpsadbw", "vpermi2",
    "vpermt2", "vpblendm", "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64",
)
# Opcodes whose ymm form is AVX2 only. 128-bit (xmm) forms are legal on SNB
# when they are VEX-encoded SSSE3/SSE4 instructions, so these need an operand
# size check instead of a pure mnemonic match.
YMM_ONLY_AVX2 = {
    "vpaddb", "vpaddw", "vpaddd", "vpaddq", "vpsubb", "vpsubw", "vpsubd",
    "vpsubq", "vpmullw", "vpmulhw", "vpmulhuw", "vpmaddwd", "vpmaddubsw",
    "vpshufb", "vpsllw", "vpslld", "vpsllq", "vpsrlw", "vpsrld", "vpsrlq",
    "vpsraw", "vpsrad", "vpand", "vpandn", "vpor", "vpxor", "vpcmpeqb",
    "vpcmpeqw", "vpcmpeqd", "vpcmpgtb", "vpcmpgtw", "vpcmpgtd", "vpminub",
    "vpmaxub", "vpminuw", "vpmaxuw", "vpavgb", "vpavgw", "vpsadbw",
    "vpacksswb", "vpackuswb", "vpackssdw", "vpackusdw", "vpunpcklbw",
    "vpunpcklwd", "vpunpckldq", "vpunpcklqdq", "vpunpckhbw", "vpunpckhwd",
    "vpunpckhdq", "vpunpckhqdq", "vpalignr", "vpsignb", "vpsignw", "vpsignd",
    "vpabsb", "vpabsw", "vpabsd", "vphaddw", "vphaddd", "vphsubw", "vphsubd",
    "vpmulhrsw", "vpmovsxbw", "vpmovzxbw", "vpmovsxwd", "vpmovzxwd",
    "vpmovsxbq", "vpmovzxbq", "vpmovsxdq", "vpmovzxdq", "vpshufd", "vpshufhw",
    "vpshuflw", "vpunpckhwd",
}


def scan(path):
    out = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", "-M", "intel", path],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        sys.stderr.write(out.stderr)
        return None
    hits = []
    insn = re.compile(r"^\s*[0-9a-f]+:\s+([a-z0-9.]+)\s*(.*)$")
    for line in out.stdout.splitlines():
        m = insn.match(line)
        if not m:
            continue
        mnem, ops = m.group(1), m.group(2)
        low = ops.lower()
        bad = mnem.startswith(DENY_PREFIX)
        if not bad and mnem in YMM_ONLY_AVX2 and "ymm" in low:
            bad = True
        if not bad and ("zmm" in low or re.search(r"(^|,)\s*k[0-7](\s|,|$)", low)):
            bad = True
        if bad:
            hits.append(line.strip())
    return hits


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    rc = 0
    for path in sys.argv[1:]:
        hits = scan(path)
        if hits is None:
            print(f"{path}: cannot disassemble")
            rc = 1
            continue
        if hits:
            rc = 1
            print(f"{path}: {len(hits)} potentially unsupported instruction(s)")
            for h in hits[:20]:
                print("   ", h)
            if len(hits) > 20:
                print(f"    ... {len(hits) - 20} more")
        else:
            print(f"{path}: no known Sandy-Bridge-unsupported instruction found")
    return rc


if __name__ == "__main__":
    sys.exit(main())
