#!/usr/bin/env python3
"""Static pre-check: flag instructions a Sandy Bridge (SNB) CPU cannot execute.

This is a fast, heuristic gate: it disassembles each binary and matches mnemonics
(plus operand width) against a denylist of instructions that do not exist on the
target (4 x Xeon E5-4650: AVX1, SSE4.2, SSSE3, POPCNT, AES, PCLMUL -- no AVX2, FMA,
F16C, BMI1/2, AVX-512, TSX, SHA, GFNI, VAES, VNNI, AMX, ...).

It is NOT the authority: only the ISA oracle is (Intel SDE ``-snb`` on Windows,
``qemu-x86_64 -cpu SandyBridge`` on Linux). A static scan cannot catch everything
(QEMU/SDE also catch illegal *encodings* the mnemonic table misses), and a clean
scan does not prove the executed code paths stay legal.

Disassembler backends (auto-detected, or ``--disasm=``):

  objdump        ``objdump -d --no-show-raw-insn -M intel``         (Linux/Git Bash)
  llvm-objdump   ``llvm-objdump -d --no-show-raw-insn`` (Intel)     (Linux/Git Bash)
  dumpbin        ``dumpbin -nologo -disasm:nobytes``                (Windows/MSVC;
                 located through vswhere / known VS paths, no vcvars shell needed)

Hit attribution: objdump and llvm-objdump emit ``<symbol>:`` labels, so hits carry
the enclosing function name. The MSVC linker drops the COFF symbol table from
release binaries, so on Windows (dumpbin) hits carry the address in the image.

Usage:
    snb_scan.py [options] BINARY [BINARY ...]
Options:
    --disasm=auto|objdump|llvm-objdump|dumpbin   disassembler backend
    --self-test                                  check the denylist on probe sources
    --cc=auto|msvc|zig|gcc|clang                 compiler for --self-test probes
    --limit=N                                    hits printed per binary (default 20)
    -q, --quiet                                  one line per binary
    -v, --verbose                                also print backend and insn counts

Exit codes: 0 clean, 1 forbidden/hit or failed self-test, 2 usage/setup error.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- denylist
#
# Every entry below was checked against the Intel SDM; the interesting ones were
# also cross-checked under the ISA oracle (SDE 10.13.1 -snb, 2026-12-10), see
# docs/toolchain/REPORT.md and the probe set in docs/toolchain/probes/.
#
# Families that have no legal encoding on SNB at any operand width.
DENY_PREFIX = (
    # FMA3 (Haswell)
    "vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vfmaddsub", "vfmsubadd",
    # F16C (Ivy Bridge) -- no fp16 conversion instructions on SNB
    "vcvtph2ps", "vcvtps2ph",
    # AVX2 vector integer / gather / broadcast / permute (128- and 256-bit forms)
    "vpbroadcast", "vpermps", "vpermd", "vpermq", "vpermpd", "vpermi2", "vpermt2",
    "vpblendd", "vpblendm", "vpsllvd", "vpsllvq", "vpsrlvd", "vpsrlvq", "vpsravd",
    "vpgather", "vgather", "vpmaskmov", "vinserti128", "vextracti128",
    "vperm2i128", "vbroadcasti128", "vmovntdqa", "vpmovm2", "vpmovmb",
    # BMI1 / BMI2 / ABM scalar bit ops (andn is exact-matched below: andnps/andnpd
    # are plain SSE1 and must stay clean)
    "bextr", "blsi", "blsmsk", "blsr", "tzcnt", "lzcnt", "bzhi",
    "mulx", "pdep", "rorx", "sarx", "shlx", "shrx",
    # Haswell/Broadwell scalar additions
    "movbe", "adcx", "adox", "rdrand", "rdseed", "clflushopt", "clwb",
    # TSX (Haswell). xacquire/xrelease are HLE *hints* only: SNB ignores the prefix and
    # executes the locked instruction, so they are peeled as prefixes, not denied.
    "xbegin", "xend", "xabort", "xtest",
    # SHA / GFNI / VAES / VPCLMULQDQ / AVX-VNNI / BF16 / AMX
    "sha1", "sha256", "gf2p8", "vaes", "vpclmul", "vpdpbusd", "vpdpwssd",
    "vcvtne", "tile", "ldtilecfg", "sttilecfg",
    # AVX-512 additions
    "vpternlog", "vpmadd52", "vpcompress", "vpexpand", "vpshld", "vpshrd",
    "vpconflict", "vplzcnt", "vpopcnt", "kand", "kor", "kxor", "knot",
    "kmov", "kshift", "ktest", "vscatter", "vfixupimm", "vrcp14", "vrsqrt14",
    "vgetexp", "vgetmant", "vrange", "vreduce", "vdbpsadbw",
    "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64", "vpmovdb", "vpmovdw",
    "vpmovqb", "vpmovqd", "vpmovqw", "vpmovwb", "vcvtps2udq", "vcvttps2udq",
)

# Mnemonics whose VEX-128 form is AVX1-legal but whose 256-bit form is AVX2.
# (All 256-bit *integer* SIMD is AVX2; 256-bit FP loads/stores and FP arithmetic
# are AVX1, which is why vmovdqa/vmovdqu/vlddqu/vpermilps/vperm2f128/vinsertf128/
# vextractf128/vbroadcastss/sd-from-memory are absent here.)
YMM_ONLY_AVX2 = frozenset((
    "vpaddb", "vpaddw", "vpaddd", "vpaddq", "vpaddsb", "vpaddsw",
    "vpaddusb", "vpaddusw", "vpsubb", "vpsubw", "vpsubd", "vpsubq",
    "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw", "vpavgb", "vpavgw",
    "vpcmpeqb", "vpcmpeqw", "vpcmpeqd", "vpcmpeqq",
    "vpcmpgtb", "vpcmpgtw", "vpcmpgtd", "vpcmpgtq",
    "vpminub", "vpminsb", "vpminuw", "vpminsw", "vpminud", "vpminsd",
    "vpmaxub", "vpmaxsb", "vpmaxuw", "vpmaxsw", "vpmaxud", "vpmaxsd",
    "vpmullw", "vpmulhw", "vpmulhuw", "vpmuludq", "vpmuldq", "vpmulld",
    "vpmaddwd", "vpmaddubsw", "vpmulhrsw", "vpsadbw", "vpmovmskb",
    "vpacksswb", "vpackssdw", "vpackuswb", "vpackusdw",
    "vpunpcklbw", "vpunpcklwd", "vpunpckldq", "vpunpcklqdq",
    "vpunpckhbw", "vpunpckhwd", "vpunpckhdq", "vpunpckhqdq",
    "vpalignr", "vpshufb", "vpshufd", "vpshufhw", "vpshuflw",
    "vpsllw", "vpslld", "vpsllq", "vpsrlw", "vpsrld", "vpsrlq",
    "vpsraw", "vpsrad", "vpslldq", "vpsrldq",
    "vpand", "vpandn", "vpor", "vpxor",
    "vpsignb", "vpsignw", "vpsignd", "vpabsb", "vpabsw", "vpabsd",
    "vphaddw", "vphaddd", "vphaddsw", "vphsubw", "vphsubd", "vphsubsw",
    "vpmovsxbw", "vpmovzxbw", "vpmovsxwd", "vpmovzxwd",
    "vpmovsxbq", "vpmovzxbq", "vpmovsxdq", "vpmovzxdq",
    "vpmovsxbd", "vpmovzxbd", "vpmovsxwq", "vpmovzxwq",
    "vpextrb", "vpextrw", "vpextrd", "vpextrq",
    "vpinsrb", "vpinsrw", "vpinsrd", "vpinsrq",
    "vpblendvb", "vpblendw",
))

# Exact mnemonics that a prefix rule would over-match:
#   andn   - prefix of SSE1 andnps/andnpd
#   pext   - prefix of SSE2 pextrw and SSE4.1 pextrb/d/q
DENY_EXACT = frozenset((
    "andn",     # BMI1
    "pext",     # BMI2
))

# Instruction prefixes as separate mnemonic tokens in disassembly text.
DENY_PREFIX_RE = re.compile("^(?:" + "|".join(DENY_PREFIX) + ")")

PREFIX_TOKENS = frozenset((
    "lock", "rep", "repe", "repz", "repne", "repnz", "bnd", "notrack",
    "xacquire", "xrelease", "data16", "data32", "addr16", "addr32",
))

# {k1}/{k7} masking or a bare k register operand => AVX-512 EVEX encoding.
K_MASK_RE = re.compile(r"\{k[0-7]\}|(?:^|[ ,{])k[0-7](?![0-9])")


# --------------------------------------------------------------------------- parsing
@dataclass
class Hit:
    mnemonic: str
    operands: str
    rule: str
    symbol: str = ""
    address: str = ""


@dataclass
class ScanResult:
    path: str
    instructions: int = 0
    hits: List[Hit] = field(default_factory=list)
    mnemonics: set = field(default_factory=set)
    error: str = ""


def classify(mnemonic: str, operands: str) -> Optional[str]:
    """Return the name of the violated rule, or None if the form looks SNB-legal."""
    mnem = mnemonic.lower()
    low = operands.strip().lower()

    # Peel instruction prefixes ("lock add ...", "rep stosd", "xacquire lock add ...").
    toks = low.replace(",", " ").split()
    while mnem in PREFIX_TOKENS and toks:
        mnem, toks = toks[0], toks[1:]
    low = " ".join(toks)
    if not mnem:
        return None

    # 1. 512-bit vectors / opmask registers only exist with AVX-512.
    if "zmm" in low or K_MASK_RE.search(low):
        return "avx512"
    # 2. Families with no legal SNB encoding at all.
    if mnem in DENY_EXACT or DENY_PREFIX_RE.match(mnem):
        return "denylist"
    # 3. 256-bit integer SIMD is AVX2 (the 128-bit VEX form is AVX1).
    if mnem in YMM_ONLY_AVX2 and ("ymm" in low or "zmm" in low):
        return "avx2-256-int"
    # 4. VBROADCASTSS/SD from a register in the 128-bit form is AVX2, from memory
    #    it is AVX1 (verified under SDE -snb: xmm+mem and ymm+mem are legal,
    #    the xmm register-source form is not).
    if mnem in ("vbroadcastss", "vbroadcastsd") and low.startswith("xmm") and "ptr" not in low:
        return "avx2-broadcast"
    return None


# --------------------------------------------------------------------------- backends
class Disassembler:
    name = ""

    def available(self) -> bool:
        return False

    def run(self, path: str) -> Tuple[int, str, str]:
        raise NotImplementedError

    def parse(self, text: str) -> Iterator[Tuple[str, str, str, str]]:
        """Yield (symbol, address, mnemonic, operands)."""
        raise NotImplementedError


_OBJDUMP_INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([A-Za-z0-9_.]+)\s*(.*?)\s*$")
_OBJDUMP_SYM_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:")
_HEX_LABEL_RE = re.compile(r"^[0-9a-fA-F]+$")


class ObjdumpBackend(Disassembler):
    name = "objdump"

    def __init__(self, exe: Optional[str] = None, llvm: bool = False):
        self.llvm = llvm
        self.name = "llvm-objdump" if llvm else "objdump"
        self.exe = exe or shutil.which(self.name)

    def available(self) -> bool:
        return bool(self.exe)

    def run(self, path: str) -> Tuple[int, str, str]:
        if self.llvm:
            cmd = [self.exe, "-d", "--no-show-raw-insn", "--x86-asm-syntax=intel", path]
        else:
            cmd = [self.exe, "-d", "--no-show-raw-insn", "-M", "intel", path]
        proc = subprocess.run(cmd, capture_output=True)
        return (proc.returncode,
                proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"))

    def parse(self, text: str) -> Iterator[Tuple[str, str, str, str]]:
        symbol = ""
        for line in text.splitlines():
            m = _OBJDUMP_SYM_RE.match(line)
            if m:
                symbol = m.group(2)
                continue
            m = _OBJDUMP_INSN_RE.match(line)
            if not m:
                continue
            addr, mnem, ops = m.group(1), m.group(2), m.group(3)
            # objdump prints "badc0de:  <unknown method>" style junk for data bytes
            if _HEX_LABEL_RE.match(mnem) or mnem.startswith("<"):
                continue
            yield symbol, addr, mnem, ops


_DUMPBIN_INSN_RE = re.compile(r"^[ \t]*([0-9A-Fa-f]+):[ \t]+([A-Za-z][A-Za-z0-9_.]*)[ \t]*(.*?)[ \t]*$", re.M)


class DumpbinBackend(Disassembler):
    name = "dumpbin"

    def __init__(self, exe: Optional[str] = None, vcvars: Optional[str] = None):
        self.exe = exe
        self.vcvars = vcvars
        self._via_vcvars = False

    def available(self) -> bool:
        return bool(self.exe)

    def run(self, path: str) -> Tuple[int, str, str]:
        args = ["-nologo", "-disasm:nobytes", path]
        if not self._via_vcvars:
            proc = subprocess.run([self.exe] + args, capture_output=True)
            rc, out, err = proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace")
            # A directly launched dumpbin only fails like this when its runtime DLLs
            # are not on PATH; retry once through vcvars64.bat.
            if rc == 0 or not self.vcvars or ("fatal error" not in err and "not recognized" not in err and rc not in (9009, -1073741515)):
                return rc, out, err
            self._via_vcvars = True
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        cmdline = 'call "%s" >nul && "%s" %s' % (self.vcvars, self.exe, " ".join(args))
        proc = subprocess.run([comspec, "/c", cmdline], capture_output=True)
        return (proc.returncode,
                proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"))

    def parse(self, text: str) -> Iterator[Tuple[str, str, str, str]]:
        for m in _DUMPBIN_INSN_RE.finditer(text):
            yield "", m.group(1), m.group(2), m.group(3)


def find_dumpbin() -> Tuple[Optional[str], Optional[str]]:
    """Locate dumpbin.exe (and its vcvars64.bat) without needing a dev-shell."""
    env = os.environ.get("SNB_DUMPBIN")
    if env and os.path.isfile(env):
        return env, _vcvars_from_dumpbin(env)
    which = shutil.which("dumpbin")
    if which:
        return which, _vcvars_from_dumpbin(which)

    roots = [os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), r"C:\Program Files (x86)"]
    import glob
    patterns = []
    for root in roots:
        if not root:
            continue
        for year in ("2022", "2019", "2017", "2026"):
            for prod in ("BuildTools", "Community", "Professional", "Enterprise"):
                patterns.append(os.path.join(root, "Microsoft Visual Studio", year, prod,
                                             "VC", "Tools", "MSVC", "*", "bin", "Hostx64", "x64", "dumpbin.exe"))
                patterns.append(os.path.join(root, "Microsoft Visual Studio", year, prod,
                                             "VC", "Tools", "MSVC", "*", "bin", "Hostx86", "x86", "dumpbin.exe"))
    for pat in patterns:
        for cand in sorted(glob.glob(pat), reverse=True):
            if os.path.isfile(cand):
                return cand, _vcvars_from_dumpbin(cand)

    vswhere = None
    for root in roots:
        if not root:
            continue
        cand = os.path.join(root, "Microsoft Visual Studio", "Installer", "vswhere.exe")
        if os.path.isfile(cand):
            vswhere = cand
            break
    if vswhere:
        try:
            proc = subprocess.run(
                [vswhere, "-latest", "-products", "*",
                 "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                 "-find", r"VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe"],
                capture_output=True, text=True, timeout=60)
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line.lower().endswith("dumpbin.exe") and os.path.isfile(line):
                    return line, _vcvars_from_dumpbin(line)
        except (OSError, subprocess.SubprocessError):
            pass

    return None, None


def _vcvars_from_dumpbin(dumpbin: str) -> Optional[str]:
    """Derive <VS install>/VC/Auxiliary/Build/vcvars64.bat from a dumpbin path."""
    d = os.path.dirname(dumpbin)
    for _ in range(8):
        d = os.path.dirname(d)
        if not d:
            break
        cand = os.path.join(d, "VC", "Auxiliary", "Build", "vcvars64.bat")
        if os.path.isfile(cand):
            return cand
    return None


def detect_backend(choice: str) -> Disassembler:
    choice = (choice or "auto").lower()
    if choice in ("objdump", "llvm-objdump"):
        b = ObjdumpBackend(llvm=(choice == "llvm-objdump"))
        if not b.available():
            raise SystemExit2("%s not found on PATH" % choice)
        return b
    if choice == "dumpbin":
        exe, vcvars = find_dumpbin()
        if not exe:
            raise SystemExit2("dumpbin.exe not found (set SNB_DUMPBIN or use --disasm=objdump)")
        return DumpbinBackend(exe, vcvars)

    for cand in ("objdump", "llvm-objdump"):
        exe = shutil.which(cand)
        if exe:
            return ObjdumpBackend(exe, llvm=(cand == "llvm-objdump"))
    exe, vcvars = find_dumpbin()
    if exe:
        return DumpbinBackend(exe, vcvars)
    raise SystemExit2("no disassembler found (need objdump, llvm-objdump or dumpbin)")


class SystemExit2(Exception):
    pass


# --------------------------------------------------------------------------- scan
def scan_file(path: str, backend: Disassembler) -> ScanResult:
    res = ScanResult(path)
    rc, out, err = backend.run(path)
    if rc != 0:
        res.error = (err or out).strip().splitlines()[-1] if (err or out).strip() else "exit %d" % rc
        return res
    for symbol, addr, mnem, ops in backend.parse(out):
        res.instructions += 1
        res.mnemonics.add(mnem)
        rule = classify(mnem, ops)
        if rule:
            res.hits.append(Hit(mnem, ops, rule, symbol, addr))
    if res.instructions == 0 and not res.hits:
        res.error = "no instructions found (wrong file type or empty image?)"
    return res


def format_hit(hit: Hit) -> str:
    text = "%s %s" % (hit.mnemonic, hit.operands) if hit.operands else hit.mnemonic
    if hit.symbol:
        text += "  <%s>" % hit.symbol
    elif hit.address:
        text += "  [%s]" % hit.address
    return "%-12s %s" % (hit.rule, text)


def report(res: ScanResult, limit: int, quiet: bool) -> None:
    if res.error:
        print("%s: cannot disassemble: %s" % (res.path, res.error))
        return
    if not res.hits:
        if quiet:
            print("%s: clean" % res.path)
        else:
            print("%s: no known Sandy-Bridge-unsupported instruction found (%d instructions)"
                  % (res.path, res.instructions))
        return
    print("%s: %d potentially unsupported instruction(s)" % (res.path, len(res.hits)))
    for hit in res.hits[:limit]:
        print("   ", format_hit(hit))
    if len(res.hits) > limit:
        print("    ... %d more" % (len(res.hits) - limit))


# --------------------------------------------------------------------------- self-test
# (mnemonic, operands, expected rule or None). These are the classifier's
# regression tests, including the three former false positives.
CLASSIFIER_CASES = (
    ("vaddps", "ymm0,ymm1,ymm2", None),
    ("vmulps", "ymm0,ymm1,ymm2", None),
    ("vpaddd", "xmm0,xmm1,xmm2", None),
    ("vpaddd", "ymm0,ymm1,ymm2", "avx2-256-int"),
    ("vpcmpeqb", "xmm0,xmm1,xmm2", None),            # was a false positive
    ("vpcmpeqb", "ymm0,ymm1,ymm2", "avx2-256-int"),
    ("vpinsrb", "xmm0,xmm1,eax,1", None),            # was a false positive
    ("vpextrb", "eax,xmm1,1", None),                 # was a false positive
    ("vpmulld", "xmm0,xmm1,xmm2", None),             # AVX1, verified under SDE
    ("vpmulld", "ymm0,ymm1,ymm2", "avx2-256-int"),
    ("vpmuldq", "xmm0,xmm1,xmm2", None),             # AVX1, verified under SDE
    ("vpmuludq", "ymm0,ymm1,ymm2", "avx2-256-int"),
    ("vpmovmskb", "eax,ymm1", "avx2-256-int"),
    ("vpmullw", "ymm0,ymm1,ymm2", "avx2-256-int"),
    ("vpshufb", "ymm0,ymm1,ymm2", "avx2-256-int"),
    ("vpshufb", "xmm0,xmm1,xmm2", None),
    ("vpackusdw", "xmm0,xmm1,xmm2", None),
    ("vmovdqa", "ymm0,ymm1", None),
    ("vmovdqu", "ymm0,ymmword ptr [rax]", None),
    ("vlddqu", "ymm0,ymmword ptr [rax]", None),
    ("vpermilps", "ymm0,ymm1,1", None),
    ("vperm2f128", "ymm0,ymm1,ymm2,0", None),
    ("vinsertf128", "ymm0,ymm1,xmm2,1", None),
    ("vbroadcastss", "ymm0,dword ptr [rax]", None),
    ("vbroadcastss", "xmm0,dword ptr [rax]", None),
    ("vbroadcastss", "xmm0,xmm1", "avx2-broadcast"),
    ("vzeroupper", "", None),
    ("crc32", "eax,ebx", None),
    ("popcnt", "eax,ebx", None),
    ("aesenc", "xmm0,xmm1", None),
    ("pclmulqdq", "xmm0,xmm1,0", None),
    ("andnps", "xmm0,xmm3", None),                   # SSE1, must stay clean
    ("andnpd", "xmm0,xmm3", None),                   # SSE2, must stay clean
    ("lock", "add dword ptr [rax],eax", None),
    ("rep", "stosd", None),
    ("vfmadd213ps", "ymm0,ymm1,ymm2", "denylist"),
    ("vcvtph2ps", "ymm0,xmm1", "denylist"),
    ("vinserti128", "ymm0,ymm1,xmm2,1", "denylist"),
    ("vextracti128", "xmm0,ymm1,1", "denylist"),
    ("vperm2i128", "ymm0,ymm1,ymm2,0", "denylist"),
    ("vbroadcasti128", "ymm0,ymmword ptr [rax]", "denylist"),
    ("vgatherdps", "ymm0,[rax+ymm1*4],ymm2", "denylist"),
    ("vgatherqps", "xmm0,[rax+xmm1*4],xmm2", "denylist"),
    ("movbe", "eax,dword ptr [rax]", "denylist"),
    ("adcx", "eax,ebx", "denylist"),
    ("adox", "eax,ebx", "denylist"),
    ("rdrand", "eax", "denylist"),
    ("rdseed", "eax", "denylist"),
    ("xbegin", "0x1000", "denylist"),
    ("xend", "", "denylist"),
    ("xabort", "0x1", "denylist"),
    ("xtest", "", "denylist"),
    ("xacquire", "lock add dword ptr [rax],eax", None),   # HLE hint, ignored by SNB
    ("xrelease", "lock add dword ptr [rax],eax", None),
    ("pextrw", "eax,xmm1,1", None),                       # SSE2, must stay clean
    ("pextrb", "eax,xmm1,1", None),                       # SSE4.1
    ("pext", "eax,ebx,ecx", "denylist"),
    ("sha1msg1", "xmm0,xmm1", "denylist"),
    ("sha256msg1", "xmm0,xmm1", "denylist"),
    ("gf2p8affineqb", "xmm0,xmm1,0", "denylist"),
    ("vaesenc", "xmm0,xmm1,xmm2", "denylist"),
    ("vpclmulqdq", "xmm0,xmm1,xmm2,0", "denylist"),
    ("clflushopt", "byte ptr [rax]", "denylist"),
    ("clwb", "byte ptr [rax]", "denylist"),
    ("vpdpbusd", "ymm0,ymm1,ymm2", "denylist"),
    ("vcvtneps2bf16", "xmm0,ymm1", "denylist"),
    ("tileloadd", "tmm0,[rax]", "denylist"),
    ("ldtilecfg", "[rax]", "denylist"),
    ("tzcnt", "eax,ebx", "denylist"),
    ("lzcnt", "eax,ebx", "denylist"),
    ("andn", "eax,ebx,ecx", "denylist"),
    ("bextr", "eax,ebx,ecx", "denylist"),
    ("pext", "eax,ebx,ecx", "denylist"),
    ("mulx", "eax,ebx,ecx", "denylist"),
    ("rorx", "eax,ebx,1", "denylist"),
    ("vpternlogd", "zmm0,zmm1,zmm2,0", "avx512"),
    ("kmovw", "k1,eax", "avx512"),
    ("call", "?_Change_array@?$vector@MV?$allocator@M@std@@@std@@AEAAXQEAM_K1@Z", None),
    ("vaddps", "zmm0,zmm1,zmm2", "avx512"),
)


# Probe sources: (file, compiler arch profile, expected clean?, expected mnemonic prefix)
PROBES = (
    ("legal_avx1.c",      "avx",  True,  ()),
    ("xmm_vpcmpeqb.c",    "avx",  True,  ()),
    ("avx2_int.c",        "avx2", False, ("vpmulld", "vpaddd", "vpbroadcast")),
    ("fma.c",             "fma",  False, ("vfmadd", "vfmsub", "vfnmadd")),
    ("f16c.c",            "f16c", False, ("vcvtph2ps", "vcvtps2ph")),
    ("bmi2.c",            "bmi2", False, ("pext", "mulx", "bextr", "bzhi", "andn", "shlx", "shrx", "sarx")),
)

ARCH_PROFILE_MSVC = {"avx": "/arch:AVX", "avx2": "/arch:AVX2", "fma": "/arch:AVX2",
                     "f16c": "/arch:AVX2", "bmi2": "/arch:AVX2"}
# bextr is BMI1, pext/bzhi are BMI2 -> the bmi2 probe needs both on gcc/clang.
ARCH_PROFILE_GCC = {"avx": ["-mavx"], "avx2": ["-mavx2"], "fma": ["-mavx", "-mfma"],
                    "f16c": ["-mavx", "-mf16c"], "bmi2": ["-mavx", "-mbmi", "-mbmi2"]}


@dataclass
class Compiler:
    name: str          # msvc | gcc | clang | zig
    exe: str
    vcvars: Optional[str] = None

    def compile_script(self, probe_dir: str, work_dir: str, sources: Sequence[Tuple[str, str, str]]) -> List[str]:
        """Return the argv of one build command for (src, obj, arch) triples."""
        if self.name == "msvc":
            # One cmd.exe invocation: vcvars + all cl calls (vcvars is slow).
            lines = ['@echo off', 'call "%s" >nul || exit /b 1' % self.vcvars]
            for src, obj, arch in sources:
                lines.append('"%s" /nologo /O2 /c %s /Fo"%s" "%s" || exit /b 1'
                             % (self.exe, ARCH_PROFILE_MSVC[arch], obj, src))
            lines.append("exit /b 0")
            script = os.path.join(work_dir, "probes.cmd")
            with open(script, "w") as fh:
                fh.write("\r\n".join(lines) + "\r\n")
            return [os.environ.get("COMSPEC", "cmd.exe"), "/c", script]
        # one command per source
        raise NotImplementedError

    def compile_one(self, src: str, obj: str, arch: str) -> Tuple[int, str]:
        flags = ARCH_PROFILE_GCC[arch]
        front = [self.exe, "cc"] if self.name == "zig" else [self.exe]
        cmd = front + ["-O2", "-c"] + flags + ["-o", obj, src]
        proc = subprocess.run(cmd, capture_output=True)
        return proc.returncode, (proc.stdout + proc.stderr).decode("utf-8", "replace")


def find_compiler(choice: str = "auto") -> Optional[Compiler]:
    choice = (choice or "auto").lower()

    def _msvc() -> Optional[Compiler]:
        exe, _ = find_dumpbin()
        if not exe:
            return None
        vcvars = _vcvars_from_dumpbin(exe)
        if not vcvars:
            return None
        return Compiler("msvc", os.path.join(os.path.dirname(exe), "cl.exe"), vcvars)

    def _zig() -> Optional[Compiler]:
        exe = os.environ.get("SNB_ZIG") or shutil.which("zig") or r"C:\rust\zig\zig.exe"
        if exe and os.path.isfile(exe):
            return Compiler("zig", exe)
        return None

    def _cc(names: Sequence[str]) -> Optional[Compiler]:
        for n in names:
            exe = shutil.which(n)
            if exe:
                return Compiler(n, exe)
        return None

    if choice == "msvc":
        return _msvc()
    if choice == "zig":
        return _zig()
    if choice == "gcc":
        return _cc(("gcc",))
    if choice == "clang":
        return _cc(("clang",))
    # auto: native MSVC on Windows, otherwise gcc/clang, zig as fallback
    if os.name == "nt":
        return _msvc() or _zig()
    return _cc(("gcc", "clang", "cc")) or _zig()


def self_test(backend: Disassembler, compiler: Optional[Compiler], probe_dir: str,
              work_dir: str, verbose: bool) -> int:
    failures = 0
    print("snb_scan self-test")
    print("  backend : %s%s" % (backend.name,
          " (%s)" % getattr(backend, "exe", "") if getattr(backend, "exe", None) else ""))
    print("  probes  : %s" % probe_dir)

    # ---- 1. classifier table (no toolchain needed)
    bad = [(m, o, exp) for (m, o, exp) in CLASSIFIER_CASES if classify(m, o) != exp]
    if bad:
        failures += 1
        print("  classifier: %d/%d cases FAILED" % (len(bad), len(CLASSIFIER_CASES)))
        for m, o, exp in bad:
            print("      %r %r: expected %r, got %r" % (m, o, exp, classify(m, o)))
    else:
        print("  classifier: %d/%d cases as expected" % (len(CLASSIFIER_CASES), len(CLASSIFIER_CASES)))

    # ---- 2. compiled probes
    if compiler is None:
        print("  probes: SKIPPED (no compiler found; use --cc=msvc|zig|gcc|clang)")
        return 1 if failures else 0
    print("  compiler: %s (%s)" % (compiler.name, compiler.exe))
    os.makedirs(work_dir, exist_ok=True)
    sources = []
    pending = []
    for name, arch, expect_clean, expect_mnems in PROBES:
        src = os.path.join(probe_dir, name)
        if not os.path.isfile(src):
            print("  probe %s: MISSING" % src)
            failures += 1
            continue
        obj = os.path.join(work_dir, os.path.splitext(name)[0] + ".obj")
        sources.append((src, obj, arch))
        pending.append((name, arch, expect_clean, expect_mnems, src, obj))

    if compiler.name == "msvc":
        rc, log = _run(compiler.compile_script(probe_dir, work_dir, sources))
        if rc != 0:
            print("  probe compile FAILED (rc=%d)\n%s" % (rc, log[-2000:]))
            return 1
    else:
        for src, obj, arch in sources:
            rc, log = compiler.compile_one(src, obj, arch)
            if rc != 0:
                print("  probe compile FAILED: %s (rc=%d)\n%s" % (src, rc, log[-2000:]))
                failures += 1

    for name, arch, expect_clean, expect_mnems, src, obj in pending:
        if not os.path.isfile(obj):
            continue
        res = scan_file(obj, backend)
        if res.error:
            print("  probe %-16s: SCAN ERROR: %s" % (name, res.error))
            failures += 1
            continue
        mnems = {h.mnemonic for h in res.hits}
        if expect_clean:
            ok = not res.hits
            detail = "clean" if ok else "hits: " + ", ".join(sorted(mnems))
            if ok and name == "xmm_vpcmpeqb.c":
                if "vpcmpeqb" in res.mnemonics:
                    detail += " (emits vpcmpeqb xmm: VEX-128, AVX1-legal)"
                else:
                    detail += " (legacy encoding; the vpcmpeqb xmm case is covered by the classifier table)"
        else:
            ok = bool(res.hits) and any(any(m.startswith(p) for p in expect_mnems) for m in mnems)
            detail = "%d hits: %s" % (len(res.hits), ", ".join(sorted(mnems)[:6]) or "-")
        print("  probe %-16s: %-4s %s   [%d insns]%s" % (
            name, "OK" if ok else "FAIL", detail, res.instructions,
            " arch=%s" % arch if verbose else ""))
        if not ok:
            failures += 1
            for hit in res.hits[:5]:
                print("      ", format_hit(hit))

    print("self-test: %s" % ("OK" if failures == 0 else "FAILED (%d)" % failures))
    return 0 if failures == 0 else 1


def _run(cmd: Sequence[str]) -> Tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True)
    return proc.returncode, (proc.stdout + proc.stderr).decode("utf-8", "replace")


# --------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="static SNB instruction scan")
    ap.add_argument("paths", nargs="*", help="binaries to scan")
    ap.add_argument("--disasm", default="auto",
                    choices=("auto", "objdump", "llvm-objdump", "dumpbin"))
    ap.add_argument("--self-test", action="store_true", help="verify the denylist on probe sources")
    ap.add_argument("--cc", default="auto", choices=("auto", "msvc", "zig", "gcc", "clang"),
                    help="compiler for --self-test probes")
    ap.add_argument("--probe-dir", default=os.path.join("docs", "toolchain", "probes"))
    ap.add_argument("--work-dir", default=os.path.join("tmp", "snb-selftest"))
    ap.add_argument("--limit", type=int, default=20, help="hits printed per binary")
    ap.add_argument("--jobs", type=int, default=0,
                    help="parallel disassembler processes (default: min(4, cpu count))")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    try:
        backend = detect_backend(args.disasm)
    except SystemExit2 as exc:
        sys.stderr.write("snb_scan: %s\n" % exc)
        return 2
    if args.verbose:
        exe = getattr(backend, "exe", None)
        print("disassembler: %s%s" % (backend.name, " (%s)" % exe if exe else ""))

    if args.self_test:
        compiler = find_compiler(args.cc)
        return self_test(backend, compiler, args.probe_dir, args.work_dir, args.verbose)

    if not args.paths:
        ap.print_help()
        return 2

    rc = 0
    scanned = 0
    paths = []
    for path in args.paths:
        if not os.path.isfile(path):
            sys.stderr.write("snb_scan: %s: no such file\n" % path)
            rc = 2
            continue
        paths.append(path)
    jobs = args.jobs or min(4, os.cpu_count() or 1)
    if jobs > 1 and len(paths) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(lambda p: scan_file(p, backend), paths))
    else:
        results = [scan_file(p, backend) for p in paths]
    for res in results:
        scanned += 1
        report(res, args.limit, args.quiet)
        if res.error:
            rc = 2
        elif res.hits and rc == 0:
            rc = 1
    if args.verbose and scanned:
        print("scanned %d file(s)" % scanned)
    return rc


if __name__ == "__main__":
    sys.exit(main())
