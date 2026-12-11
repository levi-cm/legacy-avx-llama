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

Hit attribution: objdump and llvm-objdump emit ``<symbol>:`` labels, so hits carry the
enclosing function name. The MSVC linker drops the COFF symbol table from release binaries,
so on Windows (dumpbin) *image* hits carry only the address in the image. COFF *object*
files keep their sections, and dumpbin prints each code section as its own block together
with its ``COMDAT; sym= <function>`` name, so object hits are attributed to the function.

Project objects vs runtime: on MSVC builds every translation unit can be scanned on its own
(``--objs <build-dir>`` or by passing ``*.obj``), which separates our code from MSVC's own
runtime and STL libraries (``msvcprt.lib`` and friends only appear in the linked image).
``scripts/gate.sh`` fails on hits in project objects (minus the reviewed allow-list
``docs/toolchain/scan-allow.txt``) and treats image-only hits as WARN on Windows.

Allow-list: ``--allow-file`` (default ``docs/toolchain/scan-allow.txt``) holds reviewed
``object:function:mnemonic`` exceptions, one per line, each followed by ``# reason``. Every
field is a shell-style glob (``*``); file names are compared case-insensitively. Allow-listed
hits are still reported (and counted), but they do not fail the scan.

Usage:
    snb_scan.py [options] BINARY [BINARY ...]
Options:
    --objs=DIR                                   scan the project objects under a build dir
    --disasm=auto|objdump|llvm-objdump|dumpbin   disassembler backend
    --self-test                                  check the denylist on probe sources
    --cc=auto|msvc|zig|gcc|clang                 compiler for --self-test probes
    --allow-file=PATH                            reviewed exceptions (default scan-allow.txt)
    --no-allow-list                              ignore the allow-list
    --limit=N                                    hits printed per binary (default 20)
    -q, --quiet                                  one line per binary
    -v, --verbose                                also print backend and insn counts

Exit codes: 0 clean, 1 forbidden/hit or failed self-test, 2 usage/setup error.
"""
import argparse
import fnmatch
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

# Vector registers must be matched as registers, never as substrings of an operand: dumpbin
# prints branch targets as mangled names, and a symbol like ``...@ZMMM@@...`` (three float
# parameters) lowercases to ``@zmmm@``, which used to be read as "zmm" (false avx512 hit).
ZMM_RE = re.compile(r"\bzmm\d+\b")
YMM_RE = re.compile(r"\bymm\d+\b")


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
    allowed: List[Tuple[Hit, str]] = field(default_factory=list)
    mnemonics: set = field(default_factory=set)
    error: str = ""
    note: str = ""


# --------------------------------------------------------------------------- allow-list
@dataclass
class AllowEntry:
    object: str
    function: str
    mnemonic: str
    reason: str
    line: int = 0
    used: int = 0


class AllowList:
    """Reviewed exceptions to the object scan, ``docs/toolchain/scan-allow.txt``.

    One entry per line::

        object.obj:function:mnemonic   # why this is legal on Sandy Bridge

    All three fields are shell-style globs (``*`` matches anything); the object name is
    compared case-insensitively against the file name only, the function is the symbol the
    disassembler reported (empty when it could not attribute), the mnemonic is the raw one.
    A ``#`` starts the mandatory reason. Malformed files are a setup error (exit 2): the
    allow-list is only as good as its review, so an unexplained entry is not accepted.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = path or ""
        self.entries: List[AllowEntry] = []
        self.error = ""
        if path:
            self._load(path)

    def _load(self, path: str) -> None:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                lines = fh.readlines()
        except OSError as exc:
            self.error = "cannot read allow-list %s: %s" % (path, exc)
            return
        for number, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            spec, sep, reason = line.partition("#")
            spec, reason = spec.strip(), reason.strip()
            if not sep or not reason:
                self.error = "%s:%d: allow-list entry needs a '# reason': %s" % (path, number, line)
                return
            # object:function:mnemonic -- split the function field from the right, because a
            # demangled symbol may itself contain ':' (std::_Countr_zero<unsigned int,0>).
            obj_name, sep1, rest = spec.partition(":")
            function, sep2, mnemonic = rest.rpartition(":")
            fields = [obj_name.strip(), function.strip(), mnemonic.strip()]
            if not sep1 or not sep2 or not all(fields):
                self.error = "%s:%d: expected object:function:mnemonic # reason: %s" % (path, number, spec)
                return
            self.entries.append(AllowEntry(fields[0], fields[1], fields[2], reason, number))

    def match(self, path: str, hit: Hit) -> Optional[str]:
        """Return the reason of the first entry covering this hit, or None."""
        name = os.path.basename(path).lower()
        for entry in self.entries:
            if not fnmatch.fnmatchcase(name, entry.object.lower()):
                continue
            if not fnmatch.fnmatchcase(hit.symbol, entry.function):
                continue
            if not fnmatch.fnmatchcase(hit.mnemonic.lower(), entry.mnemonic.lower()):
                continue
            entry.used += 1
            return entry.reason
        return None

    def unused(self) -> List[AllowEntry]:
        return [e for e in self.entries if e.used == 0]


# --------------------------------------------------------------------------- object files
_COFF_MACHINES = frozenset((0x014C, 0x8664, 0x01C0, 0x01C2, 0x01C4, 0xAA64))


def is_object_file(path: str) -> bool:
    """True for a relocatable object (COFF ``.obj`` or ELF ``.o``), false for an image.

    Object files are scanned section by section and keep their symbols; images do not.
    MSVC also emits the "extended COFF" (anonymous object) header for big objects, where the
    machine word sits behind a 0x0000/0xFFFF/version signature, so both layouts are checked.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(20)
    except OSError:
        return False
    if len(head) >= 2:
        machine = int.from_bytes(head[0:2], "little")
        if machine in _COFF_MACHINES:
            return True
        if head[0:2] == b"\x00\x00" and head[2:4] == b"\xff\xff" and len(head) >= 8:
            return int.from_bytes(head[6:8], "little") in _COFF_MACHINES
    # ELF: 0x7f ELF <class> <data>; e_type at offset 16, 1 = ET_REL
    if len(head) >= 18 and head[:4] == b"\x7fELF":
        order = "little" if head[5] == 1 else "big"
        return int.from_bytes(head[16:18], order) == 1
    return False


# Directories under a build tree that hold CMake's compiler probes, not project TUs.
_OBJECT_SKIP_DIRS = frozenset((
    "CMakeScratch", "CMakeTmp", "TryCompile", "CompilerIdC", "CompilerIdCXX",
    "CompilerIdCXX_ASM", "ShowIncludes",
))


def find_project_objects(build_dir: str) -> List[str]:
    """All ``*.obj``/``*.o`` compiled for the project under ``build_dir``, sorted.

    Everything the build compiles (ggml, ggml-base, ggml-cpu, llama, common, tools, tests,
    vendored code) is a project object. CMake's own compiler/feature probing objects are
    not part of any target and are skipped; so are the probe objects of ``--self-test``.
    """
    found = []
    for root, dirs, files in os.walk(build_dir):
        dirs[:] = sorted(d for d in dirs if d not in _OBJECT_SKIP_DIRS)
        for name in files:
            if name.endswith((".obj", ".o")):
                found.append(os.path.join(root, name))
    return sorted(found)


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
    if ZMM_RE.search(low) or K_MASK_RE.search(low):
        return "avx512"
    # 2. Families with no legal SNB encoding at all.
    if mnem in DENY_EXACT or DENY_PREFIX_RE.match(mnem):
        return "denylist"
    # 3. 256-bit integer SIMD is AVX2 (the 128-bit VEX form is AVX1).
    if mnem in YMM_ONLY_AVX2 and (YMM_RE.search(low) or ZMM_RE.search(low)):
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

    def run(self, path: str, headers: bool = False) -> Tuple[int, str, str]:
        """Disassemble one file. ``headers`` also asks for COFF section headers (objects)."""
        raise NotImplementedError

    def parse(self, text: str, object_file: bool = False) -> Tuple[Iterator[Tuple[str, str, str, str]], str]:
        """Return ((symbol, address, mnemonic, operands) iterator, attribution note)."""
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

    def run(self, path: str, headers: bool = False) -> Tuple[int, str, str]:
        if self.llvm:
            cmd = [self.exe, "-d", "--no-show-raw-insn", "--x86-asm-syntax=intel", path]
        else:
            cmd = [self.exe, "-d", "--no-show-raw-insn", "-M", "intel", path]
        proc = subprocess.run(cmd, capture_output=True)
        return (proc.returncode,
                proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"))

    def parse(self, text: str, object_file: bool = False) -> Tuple[Iterator[Tuple[str, str, str, str]], str]:
        # objdump labels every function in the disassembly, images and objects alike.
        return self._parse(text), ""

    def _parse(self, text: str) -> Iterator[Tuple[str, str, str, str]]:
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


def _decode(data: bytes) -> str:
    # dumpbin writes CRLF; the parsers below are line based, so normalise once.
    return data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


_DUMPBIN_INSN_RE = re.compile(r"^[ \t]*([0-9A-Fa-f]+):[ \t]+([A-Za-z][A-Za-z0-9_.]*)[ \t]*(.*?)[ \t]*$", re.M)
_DUMPBIN_SECTION_RE = re.compile(r"^SECTION HEADER #([0-9A-Fa-f]+)[ \t]*$", re.M)
_DUMPBIN_COMDAT_RE = re.compile(r"^[ \t]*COMDAT; sym= (.+?)[ \t]*$", re.M)
_DUMPBIN_CODE_RE = re.compile(r"^[ \t]*Code[ \t]*$", re.M)
_DUMPBIN_SECTION_NAME_RE = re.compile(r"^([^\s]+) name$", re.M)


class DumpbinBackend(Disassembler):
    name = "dumpbin"

    def __init__(self, exe: Optional[str] = None, vcvars: Optional[str] = None):
        self.exe = exe
        self.vcvars = vcvars
        self._via_vcvars = False

    def available(self) -> bool:
        return bool(self.exe)

    def run(self, path: str, headers: bool = False) -> Tuple[int, str, str]:
        args = ["-nologo"] + (["-headers"] if headers else []) + ["-disasm:nobytes", path]
        if not self._via_vcvars:
            proc = subprocess.run([self.exe] + args, capture_output=True)
            rc, out, err = proc.returncode, _decode(proc.stdout), _decode(proc.stderr)
            # A directly launched dumpbin only fails like this when its runtime DLLs
            # are not on PATH; retry once through vcvars64.bat.
            if rc == 0 or not self.vcvars or ("fatal error" not in err and "not recognized" not in err and rc not in (9009, -1073741515)):
                return rc, out, err
            self._via_vcvars = True
        comspec = os.environ.get("COMSPEC", "cmd.exe")
        cmdline = 'call "%s" >nul && "%s" %s' % (self.vcvars, self.exe, " ".join(args))
        proc = subprocess.run([comspec, "/c", cmdline], capture_output=True)
        return proc.returncode, _decode(proc.stdout), _decode(proc.stderr)

    def parse(self, text: str, object_file: bool = False) -> Tuple[Iterator[Tuple[str, str, str, str]], str]:
        if not object_file or "SECTION HEADER" not in text:
            return _dumpbin_images(text), ""
        sections = [s for s in _dumpbin_sections(text) if s["code"]]
        blocks = _dumpbin_blocks(text)
        if len(sections) != len(blocks):
            # Attribution relies on dumpbin printing one block per code section, in section
            # order. If that does not hold, report the hits without a function rather than
            # guessing the wrong symbol (the gate fails on the hit either way).
            note = "%d code sections vs %d disassembly blocks: no function attribution" % (
                len(sections), len(blocks))
            return _dumpbin_images(text), note

        def attributed():
            for section, insns in zip(sections, blocks):
                for addr, mnem, ops in insns:
                    yield section["symbol"], addr, mnem, ops
        return attributed(), ""


def _dumpbin_images(text: str) -> Iterator[Tuple[str, str, str, str]]:
    """Instructions of a linked image (or of an object whose sections do not map)."""
    for m in _DUMPBIN_INSN_RE.finditer(text):
        yield "", m.group(1), m.group(2), m.group(3)


def _dumpbin_sections(text: str) -> List[dict]:
    """COFF section headers from ``dumpbin -headers``, in section-table order."""
    starts = [(m.start(), int(m.group(1), 16)) for m in _DUMPBIN_SECTION_RE.finditer(text)]
    sections = []
    for pos, (start, index) in enumerate(starts):
        end = starts[pos + 1][0] if pos + 1 < len(starts) else len(text)
        body = text[start:end]
        name = _DUMPBIN_SECTION_NAME_RE.search(body)
        comdat = _DUMPBIN_COMDAT_RE.search(body)
        sections.append({
            "index": index,
            "name": name.group(1) if name else "?",
            "code": bool(_DUMPBIN_CODE_RE.search(body)),
            "symbol": comdat.group(1).strip() if comdat else "",
        })
    return sections


def _dumpbin_blocks(text: str) -> List[List[Tuple[str, str, str]]]:
    """dumpbin prints one blank-line separated block per code section: split them."""
    blocks: List[List[Tuple[str, str, str]]] = []
    current: List[Tuple[str, str, str]] = []
    for line in text.splitlines():
        m = _DUMPBIN_INSN_RE.match(line)
        if m:
            current.append((m.group(1), m.group(2), m.group(3)))
        elif not line.strip() and current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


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
def _collect(instructions: Iterable[Tuple[str, str, str, str]]) -> Tuple[int, set, List[Hit]]:
    count, mnemonics, hits = 0, set(), []
    for symbol, addr, mnem, ops in instructions:
        count += 1
        mnemonics.add(mnem)
        rule = classify(mnem, ops)
        if rule:
            hits.append(Hit(mnem, ops, rule, symbol, addr))
    return count, mnemonics, hits


def scan_file(path: str, backend: Disassembler, allow: Optional[AllowList] = None) -> ScanResult:
    res = ScanResult(path)
    object_file = is_object_file(path)
    # Plain disassembly first. Asking dumpbin for section headers is several times more
    # expensive on objects with thousands of COMDATs, and only hits need the attribution.
    rc, out, err = backend.run(path)
    if rc != 0:
        res.error = (err or out).strip().splitlines()[-1] if (err or out).strip() else "exit %d" % rc
        return res
    instructions, note = backend.parse(out, object_file=False)
    res.instructions, res.mnemonics, hits = _collect(instructions)
    res.note = note
    if hits and object_file:
        rc2, out2, err2 = backend.run(path, headers=True)
        if rc2 == 0:
            instructions, note = backend.parse(out2, object_file=True)
            res.instructions, res.mnemonics, hits = _collect(instructions)
            res.note = note
        else:
            res.note = "section headers unavailable: %s" % (
                (err2 or out2).strip().splitlines()[-1] if (err2 or out2).strip() else "exit %d" % rc2)
    for hit in hits:
        reason = allow.match(path, hit) if allow else None
        if reason is not None:
            res.allowed.append((hit, reason))
        else:
            res.hits.append(hit)
    if res.instructions == 0 and not res.hits and not res.allowed:
        if object_file:
            res.note = "empty object (no code)"   # e.g. a TU compiled out by #ifdef
        else:
            res.error = "no instructions found (wrong file type or empty image?)"
    return res


def format_hit(hit: Hit) -> str:
    text = "%s %s" % (hit.mnemonic, hit.operands) if hit.operands else hit.mnemonic
    if hit.symbol:
        text += "  <%s>" % hit.symbol
    elif hit.address:
        text += "  [%s]" % hit.address
    return "%-12s %s" % (hit.rule, text)


def report(res: ScanResult, limit: int, quiet: bool, verbose: bool = False) -> None:
    if res.error:
        print("%s: cannot disassemble: %s" % (res.path, res.error))
        return
    allowed = ""
    if res.allowed:
        allowed = " (%d allow-listed)" % len(res.allowed)
    if not res.hits:
        if quiet:
            print("%s: clean%s" % (res.path, allowed))
        else:
            note = " -- %s" % res.note if res.note else ""
            print("%s: no known Sandy-Bridge-unsupported instruction found (%d instructions)%s%s"
                  % (res.path, res.instructions, allowed, note))
    else:
        print("%s: %d potentially unsupported instruction(s)%s" % (res.path, len(res.hits), allowed))
        for hit in res.hits[:limit]:
            print("   ", format_hit(hit))
        if len(res.hits) > limit:
            print("    ... %d more" % (len(res.hits) - limit))
    if verbose:
        for hit, reason in res.allowed:
            print("    allowed", format_hit(hit))
            print("            %s" % reason)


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
    ("jmp", "??$apply_binary_op@$1?op_add@@YAMMM@ZMMM@@YAXPEBUggml_compute_params@@PEAUggml_tensor@@@Z", None),  # '@ZMMM@' is not a zmm register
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

    # ---- 2. allow-list parser (no toolchain needed)
    os.makedirs(work_dir, exist_ok=True)
    allow_path = os.path.join(work_dir, "allow-selftest.txt")
    with open(allow_path, "w", encoding="utf-8") as fh:
        fh.write("# comments and blank lines are ignored\n\n")
        fh.write("ggml-quants.c.obj:*:vpsravd   # guarded __isa_available block in our TU\n")
        fh.write("*.obj:my_func:lzcnt          # CPUs without ABM execute this as BSR\n")
    allow = AllowList(allow_path)
    allow_cases = [
        ("entries", len(allow.entries) == 2),
        ("object+mnemonic", allow.match(os.path.join("build", "ggml-quants.c.obj"),
                                        Hit("vpsravd", "xmm0,xmm1,xmm10", "denylist", "iq2xs_init_impl$omp$1", "173")) is not None),
        ("object mismatch", allow.match("ggml.c.obj",
                                        Hit("vpsravd", "xmm0,xmm1,xmm10", "denylist", "f", "0")) is None),
        ("mnemonic mismatch", allow.match("ggml-quants.c.obj",
                                          Hit("vpmulld", "ymm0,ymm1,ymm2", "avx2-256-int", "f", "0")) is None),
        ("function glob", allow.match("mtmd-helper.cpp.obj",
                                      Hit("lzcnt", "rax,rcx", "denylist", "my_func", "0")) is not None),
    ]
    bad_path = os.path.join(work_dir, "allow-selftest-bad.txt")
    with open(bad_path, "w", encoding="utf-8") as fh:
        fh.write("foo.obj:*:lzcnt\n")   # no '# reason'
    allow_cases.append(("reason required", bool(AllowList(bad_path).error)))
    failed_allow = [name for name, ok in allow_cases if not ok]
    if failed_allow:
        failures += 1
        print("  allow-list: %d/%d cases FAILED: %s" % (len(failed_allow), len(allow_cases),
                                                       ", ".join(failed_allow)))
    else:
        print("  allow-list: %d/%d cases as expected" % (len(allow_cases), len(allow_cases)))

    # ---- 3. compiled probes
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
DEFAULT_ALLOW_FILE = os.path.join("docs", "toolchain", "scan-allow.txt")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="static SNB instruction scan")
    ap.add_argument("paths", nargs="*", help="binaries or object files to scan")
    ap.add_argument("--objs", metavar="BUILD_DIR", default="",
                    help="also scan every project object (*.obj/*.o) under BUILD_DIR")
    ap.add_argument("--disasm", default="auto",
                    choices=("auto", "objdump", "llvm-objdump", "dumpbin"))
    ap.add_argument("--self-test", action="store_true", help="verify the denylist on probe sources")
    ap.add_argument("--cc", default="auto", choices=("auto", "msvc", "zig", "gcc", "clang"),
                    help="compiler for --self-test probes")
    ap.add_argument("--probe-dir", default=os.path.join("docs", "toolchain", "probes"))
    ap.add_argument("--work-dir", default=os.path.join("tmp", "snb-selftest"))
    ap.add_argument("--allow-file", default=DEFAULT_ALLOW_FILE,
                    help="reviewed object:function:mnemonic exceptions (default: %s)" % DEFAULT_ALLOW_FILE)
    ap.add_argument("--no-allow-list", action="store_true", help="ignore the allow-list")
    ap.add_argument("--limit", type=int, default=20, help="hits printed per file")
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

    allow = None
    if not args.no_allow_list:
        if os.path.isfile(args.allow_file):
            allow = AllowList(args.allow_file)
            if allow.error:
                sys.stderr.write("snb_scan: %s\n" % allow.error)
                return 2
            if args.verbose:
                print("allow-list: %d entr%s from %s" % (
                    len(allow.entries), "y" if len(allow.entries) == 1 else "ies", args.allow_file))
        elif args.allow_file != DEFAULT_ALLOW_FILE:
            sys.stderr.write("snb_scan: allow-list not found: %s\n" % args.allow_file)
            return 2

    paths = []
    if args.objs:
        if not os.path.isdir(args.objs):
            sys.stderr.write("snb_scan: %s: not a directory\n" % args.objs)
            return 2
        paths.extend(find_project_objects(args.objs))
        if not paths:
            sys.stderr.write("snb_scan: no project objects under %s\n" % args.objs)
            return 2
    for path in args.paths:
        if not os.path.isfile(path):
            sys.stderr.write("snb_scan: %s: no such file\n" % path)
            return 2
        paths.append(path)

    if not paths:
        ap.print_help()
        return 2

    def scan_one(path: str) -> ScanResult:
        return scan_file(path, backend, allow)

    jobs = args.jobs or min(4, os.cpu_count() or 1)
    if jobs > 1 and len(paths) > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(scan_one, paths))
    else:
        results = [scan_one(p) for p in paths]

    rc = 0
    with_hits = 0
    allowed_hits = 0
    for res in results:
        report(res, args.limit, args.quiet, args.verbose)
        allowed_hits += len(res.allowed)
        if res.hits:
            with_hits += 1
            if rc == 0:
                rc = 1
        if res.error:
            rc = 2
    if len(results) > 1:
        print("snb_scan: %d file(s) scanned, %d with hits, %d allow-listed hit(s)"
              % (len(results), with_hits, allowed_hits))
    if allow is not None and args.verbose:
        unused = allow.unused()
        if unused:
            print("allow-list: %d unused entr%s: %s" % (
                len(unused), "y" if len(unused) == 1 else "ies",
                ", ".join("%s:%s:%s" % (e.object, e.function, e.mnemonic) for e in unused)))
    return rc


if __name__ == "__main__":
    sys.exit(main())
