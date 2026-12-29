"""Independent offline verifier for SM_37 cubin .text vs native Layer 2 submission code buffers.

Runs inside ../../box.sh on scratch workspaces under $HOME/.cache/tmp.
Uses Python stdlib only (no NVIDIA tools, no external packages, no hardware access).
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import hashlib
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUBIN_WS = HERE / "cubin_ws"
NATIVE_WS = HERE / "native_ws"
MODE = "--release" if "--release" in sys.argv else "--dev"

KERNELS = ["dequant", "offset", "unsigned_weight", "unsigned_offset"]
CAMP2_LANES = 256
CAMP2_SCALE = 0.5
CODE_BYTES = 192
CODE_TAIL = 256
CODE_BUF_BYTES = 0x1000
CODE_BUF_8K_BYTES = 0x2000
SLOT_BASE = 0x80
SLOT_STRIDE = 0x100
EXPECTED_SLOTS = {name: SLOT_BASE + SLOT_STRIDE * i for i, name in enumerate(KERNELS)}
EXPECTED_REGCOUNT = 9
EXPECTED_CBANK_BASE = 0x140
EXPECTED_CBANK_PARAM_SIZE = 0x20
EXPECTED_CONST0_SIZE = 0x160
EXPECTED_BANK_BYTES = 512
EXPECTED_EXIT_OFFSET = 0x90
KEPLER_EXIT_WORD = 0x18000000001C003C
KEPLER_BRA_SELF_WORD = 0x12007FFFFC1C003C
KEPLER_NOP_WORD = 0x85800000001C3C02
KNOWN_LINT = re.compile(r"^sm37\.Inst: advice lint\[large_copy_struct\]")

# ELF64 and CUDA cubin constants (independent of Blood code)
ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EV_CURRENT = 1
ELFOSABI_CUDA = 0x33
CUDA_ABIVERSION = 7
ET_EXEC = 2
EM_CUDA = 190  # 0xbe
CUDA_ELF_VERSION_11_4 = 0x72
SM_37 = 37  # 0x25
EF_CUDA_64BIT_ADDRESS = 0x0400

PT_LOAD = 1
PF_X = 1
PF_R = 4

SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOBITS = 8
SHT_CUDA_INFO = 0x70000000

SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4

STB_GLOBAL = 1
STT_FUNC = 2
STO_CUDA_ENTRY = 0x10

EIFMT_NVAL = 0x01
EIFMT_BVAL = 0x02
EIFMT_HVAL = 0x03
EIFMT_SVAL = 0x04

EIATTR_PARAM_CBANK = 0x0A
EIATTR_FRAME_SIZE = 0x11
EIATTR_MIN_STACK_SIZE = 0x12
EIATTR_KPARAM_INFO = 0x17
EIATTR_CBANK_PARAM_SIZE = 0x19
EIATTR_MAXREG_COUNT = 0x1B
EIATTR_EXIT_INSTR_OFFSETS = 0x1C
EIATTR_MAX_STACK_SIZE = 0x23
EIATTR_REGCOUNT = 0x2F
EIATTR_CUDA_API_VERSION = 0x37

# Kepler compute methods (from nve4_compute.xml.h / nv_object.xml.h)
METHOD_OBJECT = 0x0
METHOD_SERIALIZE = 0x110
METHOD_LAUNCH_DESC_ADDRESS = 0x2B4
METHOD_LAUNCH = 0x2BC
METHOD_CODE_ADDRESS_HIGH = 0x1608
METHOD_CODE_ADDRESS_LOW = 0x160C
METHOD_FLUSH = 0x1698
FLUSH_CODE = 0x1
FLUSH_CB = 0x1000
COMPUTE_CLASS_GK110 = 0xA1C0


class VerificationError(Exception):
    """Raised when an ELF cubin, QMD, command stream, or code buffer fails validation."""


@dataclasses.dataclass(frozen=True)
class ElfSection:
    index: int
    name: str
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    sh_link: int
    sh_info: int
    sh_addralign: int
    sh_entsize: int


@dataclasses.dataclass(frozen=True)
class ElfSegment:
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_paddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclasses.dataclass(frozen=True)
class ParsedCubin:
    symbol: str
    text_section_index: int
    text_offset: int
    text_size: int
    text_align: int
    text_bytes: bytes
    elf_regcount: int
    nvinfo_regcount: int
    stack_sizes: dict[str, int]
    param_cbank_offset: int
    param_cbank_size: int
    kparams: list[tuple[int, int, int]]  # (ordinal, offset, size_bytes)
    exit_offset: int
    const0_size: int
    shared_size: int


@dataclasses.dataclass(frozen=True)
class ParsedQmd:
    program_offset: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_memory_size: int
    local_low_size: int
    local_high_size: int
    register_count: int
    barrier_count: int
    cb0_valid: int
    cb0_addr: int
    cb0_size: int
    sass_version: int


def stop(what: str) -> None:
    print(f"FAILED: {what}", flush=True)
    sys.exit(1)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(*args: str, cwd: Path = HERE, code: int | None = 0, limit: float = 300) -> subprocess.CompletedProcess:
    p = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, timeout=limit)
    if code is not None and p.returncode != code:
        out = p.stdout.decode(errors="replace")[-4000:]
        err = p.stderr.decode(errors="replace")[-4000:]
        stop(f"status {p.returncode} from {' '.join(args)} in {cwd}\n{out}\n{err}")
    return p


def check_sandbox() -> None:
    for path in ["/dev/dri", "/dev/nvidia0", "/dev/nvidiactl"]:
        if os.path.exists(path):
            stop(f"{path} is visible in sandbox")
    if os.path.isdir("/sys/class/net"):
        non_lo = [n for n in os.listdir("/sys/class/net") if n != "lo"]
        if non_lo:
            stop(f"network interfaces visible in sandbox: {non_lo}")
    print("sandbox: no /dev/dri, no /dev/nvidia*, no network")


def load_frozen_digests() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split()
        out[rel] = digest
    return out


def check_frozen_inputs() -> None:
    want = load_frozen_digests()
    sm37_files = {k: v for k, v in want.items() if k.startswith("sm37/")}
    if len(sm37_files) != 3:
        stop(f"expected 3 frozen sm37 files, found {len(sm37_files)}")
    for rel, expected in sm37_files.items():
        actual = sha256_hex((CUBIN_WS / rel).read_bytes())
        if actual != expected:
            stop(f"cubin_ws/{rel} digest mismatch: {actual} != {expected}")
    for rel, expected in want.items():
        actual = sha256_hex((NATIVE_WS / rel).read_bytes())
        if actual != expected:
            stop(f"native_ws/{rel} digest mismatch: {actual} != {expected}")
    print(f"frozen inputs: {len(want)} files in native_ws and {len(sm37_files)} sm37 files in cubin_ws match frozen.sha256")


def check_camp2_source() -> None:
    """Verify camp2/probe/pointwise.blood defines the exact 4 kernels, programs, and 256-lane vectors we check."""
    text = (HERE / "camp2_pointwise.blood").read_text()
    required_fragments = [
        'name == "dequant" || name == "offset" || name == "unsigned_weight" || name == "unsigned_offset"',
        'input: if name == "dequant" || name == "offset" { .Signed } else { .Unsigned }',
        'steps: [.ScaleF32, if name == "offset" || name == "unsigned_offset" { .AddF32 } else { .MulF32 }]',
        "let scale: f32 = 0.5",
        "for i in 0..256 {",
        "let byte = ((253 + 37 * i) % 256).to_u8()",
        "let factor: f32 = 2.0 - 0.25 * (i % 32).to_f32()",
        "[1,1,1], [256,1,1], 0",
    ]
    for frag in required_fragments:
        if frag not in text:
            stop(f"camp2/probe/pointwise.blood drifted; missing fragment: {frag}")
    print("camp2/probe/pointwise.blood: matches the 4 pointwise programs and 256-lane launch vectors")


def read_cstr(blob: bytes, offset: int, label: str) -> str:
    if offset < 0 or offset >= len(blob):
        raise VerificationError(f"{label}: string offset {offset} out of range (len {len(blob)})")
    end = blob.find(b"\x00", offset)
    if end == -1:
        raise VerificationError(f"{label}: unterminated string at offset {offset}")
    try:
        return blob[offset:end].decode("ascii")
    except UnicodeDecodeError as exc:
        raise VerificationError(f"{label}: non-ASCII string at offset {offset}") from exc


def parse_nvinfo(blob: bytes, label: str) -> list[tuple[int, int, bytes | int]]:
    records: list[tuple[int, int, bytes | int]] = []
    pos = 0
    while pos < len(blob):
        if pos + 4 > len(blob):
            raise VerificationError(f"{label}: truncated NVInfo header at offset {pos}")
        eifmt, eiattr, val_or_size = struct.unpack_from("<BBH", blob, pos)
        pos += 4
        if eifmt == EIFMT_NVAL:
            records.append((eifmt, eiattr, 0))
        elif eifmt == EIFMT_BVAL:
            records.append((eifmt, eiattr, val_or_size & 0xFF))
        elif eifmt == EIFMT_HVAL:
            records.append((eifmt, eiattr, val_or_size))
        elif eifmt == EIFMT_SVAL:
            if pos + val_or_size > len(blob):
                raise VerificationError(f"{label}: truncated NVInfo SVAL payload (attr 0x{eiattr:02x}, size {val_or_size})")
            records.append((eifmt, eiattr, blob[pos : pos + val_or_size]))
            pos += val_or_size
        else:
            raise VerificationError(f"{label}: unknown NVInfo format 0x{eifmt:02x} at offset {pos - 4}")
    return records


def parse_cubin_elf(data: bytes, expected_symbol: str) -> ParsedCubin:
    """Independently parse and validate a complete 64-bit CUDA ELF cubin from raw bytes."""
    if len(data) < 64:
        raise VerificationError(f"cubin too small for ELF64 header ({len(data)} bytes)")

    (
        e_ident,
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<16sHHIQQQIHHHHHH", data, 0)

    if e_ident[0:4] != ELF_MAGIC:
        raise VerificationError(f"bad ELF magic: {e_ident[0:4]!r}")
    if e_ident[4] != ELFCLASS64:
        raise VerificationError(f"expected ELFCLASS64 (2), got {e_ident[4]}")
    if e_ident[5] != ELFDATA2LSB:
        raise VerificationError(f"expected ELFDATA2LSB (1), got {e_ident[5]}")
    if e_ident[6] != EV_CURRENT:
        raise VerificationError(f"expected EV_CURRENT (1), got {e_ident[6]}")
    if e_ident[7] != ELFOSABI_CUDA:
        raise VerificationError(f"expected ELFOSABI_CUDA (0x33), got 0x{e_ident[7]:02x}")
    if e_ident[8] != CUDA_ABIVERSION:
        raise VerificationError(f"expected CUDA EI_ABIVERSION (7), got {e_ident[8]}")
    if e_ident[9:16] != b"\x00" * 7:
        raise VerificationError("non-zero ELF e_ident padding bytes")

    if e_type != ET_EXEC:
        raise VerificationError(f"expected ET_EXEC (2), got {e_type}")
    if e_machine != EM_CUDA:
        raise VerificationError(f"expected EM_CUDA (190), got {e_machine}")
    if e_version != CUDA_ELF_VERSION_11_4:
        raise VerificationError(f"expected CUDA ELF version 0x{CUDA_ELF_VERSION_11_4:x}, got 0x{e_version:x}")
    if e_entry != 0:
        raise VerificationError(f"expected e_entry == 0, got 0x{e_entry:x}")

    sm_phys = e_flags & 0xFF
    sm_virt = (e_flags >> 16) & 0xFF
    if sm_phys != SM_37 or sm_virt != SM_37 or (e_flags & EF_CUDA_64BIT_ADDRESS) == 0:
        raise VerificationError(f"e_flags 0x{e_flags:x} does not describe 64-bit sm_37")

    if e_ehsize != 64 or e_phentsize != 56 or e_shentsize != 64:
        raise VerificationError(f"unexpected ELF table entry sizes: eh={e_ehsize} ph={e_phentsize} sh={e_shentsize}")
    if e_shnum < 2 or e_shstrndx == 0 or e_shstrndx >= e_shnum:
        raise VerificationError(f"invalid section header counts: shnum={e_shnum} shstrndx={e_shstrndx}")
    if e_shoff + e_shnum * 64 > len(data):
        raise VerificationError("section header table extends past EOF")
    if e_phnum > 0 and e_phoff + e_phnum * 56 > len(data):
        raise VerificationError("program header table extends past EOF")

    # Program headers
    segments: list[ElfSegment] = []
    for i in range(e_phnum):
        fields = struct.unpack_from("<IIQQQQQQ", data, e_phoff + i * 56)
        seg = ElfSegment(*fields)
        if seg.p_filesz > seg.p_memsz:
            raise VerificationError(f"segment {i}: p_filesz ({seg.p_filesz}) > p_memsz ({seg.p_memsz})")
        if seg.p_offset + seg.p_filesz > len(data):
            raise VerificationError(f"segment {i}: file range extends past EOF")
        segments.append(seg)

    # Raw section headers first so we can read .shstrtab
    raw_sh = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * 64) for i in range(e_shnum)]
    if raw_sh[0][1] != SHT_NULL:
        raise VerificationError(f"section 0 is not SHT_NULL (got {raw_sh[0][1]})")

    shstr_type, shstr_off, shstr_size = raw_sh[e_shstrndx][1], raw_sh[e_shstrndx][4], raw_sh[e_shstrndx][5]
    if shstr_type != SHT_STRTAB:
        raise VerificationError(f"e_shstrndx section is not SHT_STRTAB (got {shstr_type})")
    if shstr_off + shstr_size > len(data):
        raise VerificationError(".shstrtab extends past EOF")
    shstr_bytes = data[shstr_off : shstr_off + shstr_size]

    sections: list[ElfSection] = []
    by_name: dict[str, ElfSection] = {}
    for idx, sh in enumerate(raw_sh):
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = sh
        name = "" if idx == 0 else read_cstr(shstr_bytes, sh_name, f"section {idx}")
        if sh_type != SHT_NOBITS and sh_offset + sh_size > len(data):
            raise VerificationError(f"section {idx} ({name!r}) extends past EOF")
        sec = ElfSection(idx, name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize)
        sections.append(sec)
        if idx > 0:
            if name in by_name:
                raise VerificationError(f"duplicate section name {name!r}")
            by_name[name] = sec

    # Locate the unique executable .text.<symbol> section
    exec_secs = [s for s in sections if s.sh_flags & SHF_EXECINSTR]
    if len(exec_secs) != 1:
        raise VerificationError(f"expected exactly 1 SHF_EXECINSTR section, found {len(exec_secs)}: {[s.name for s in exec_secs]}")
    text_sec = exec_secs[0]
    want_text_name = f".text.{expected_symbol}"
    if text_sec.name != want_text_name:
        raise VerificationError(f"executable section named {text_sec.name!r}, expected {want_text_name!r}")
    if text_sec.sh_type != SHT_PROGBITS:
        raise VerificationError(f"{text_sec.name}: expected SHT_PROGBITS, got {text_sec.sh_type}")
    if text_sec.sh_flags != (SHF_ALLOC | SHF_EXECINSTR):
        raise VerificationError(f"{text_sec.name}: expected flags 0x6, got 0x{text_sec.sh_flags:x}")
    if text_sec.sh_addralign != 64:
        raise VerificationError(f"{text_sec.name}: expected sh_addralign 64, got {text_sec.sh_addralign}")
    if text_sec.sh_offset % text_sec.sh_addralign != 0:
        raise VerificationError(f"{text_sec.name}: sh_offset 0x{text_sec.sh_offset:x} not aligned to {text_sec.sh_addralign}")
    if text_sec.sh_size != CODE_BYTES or text_sec.sh_size % 64 != 0:
        raise VerificationError(f"{text_sec.name}: expected {CODE_BYTES} bytes, got {text_sec.sh_size}")

    # Confirm .text lies inside a readable+executable PT_LOAD segment
    covered = any(
        seg.p_type == PT_LOAD
        and (seg.p_flags & (PF_R | PF_X)) == (PF_R | PF_X)
        and seg.p_offset <= text_sec.sh_offset
        and text_sec.sh_offset + text_sec.sh_size <= seg.p_offset + seg.p_filesz
        for seg in segments
    )
    if not covered:
        raise VerificationError(f"{text_sec.name} is not covered by an R+X PT_LOAD segment")

    text_bytes = data[text_sec.sh_offset : text_sec.sh_offset + text_sec.sh_size]

    # Cross-check .symtab and .strtab
    symtab = by_name.get(".symtab")
    if symtab is None or symtab.sh_type != SHT_SYMTAB or symtab.sh_entsize != 24 or symtab.sh_size % 24 != 0:
        raise VerificationError("missing or malformed .symtab")
    if symtab.sh_link >= len(sections) or sections[symtab.sh_link].sh_type != SHT_STRTAB:
        raise VerificationError(".symtab sh_link does not point to a valid SHT_STRTAB")
    strtab = sections[symtab.sh_link]
    strtab_bytes = data[strtab.sh_offset : strtab.sh_offset + strtab.sh_size]

    entry_syms: list[tuple[int, str, int, int, int]] = []
    sym_names: dict[int, str] = {}
    for sym_idx in range(symtab.sh_size // 24):
        st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
            "<IBBHQQ", data, symtab.sh_offset + sym_idx * 24
        )
        sname = "" if sym_idx == 0 else read_cstr(strtab_bytes, st_name, f"sym {sym_idx}")
        sym_names[sym_idx] = sname
        bind = st_info >> 4
        stype = st_info & 0xF
        if bind == STB_GLOBAL and stype == STT_FUNC:
            entry_syms.append((sym_idx, sname, st_other, st_shndx, st_size))
            if st_value != 0:
                raise VerificationError(f"entry symbol {sname!r} has non-zero st_value 0x{st_value:x}")

    if len(entry_syms) != 1:
        raise VerificationError(f"expected 1 global function symbol, found {entry_syms}")
    entry_sym_idx, entry_sym_name, entry_other, entry_shndx, entry_size = entry_syms[0]
    if entry_sym_name != expected_symbol:
        raise VerificationError(f"entry symbol {entry_sym_name!r} != expected {expected_symbol!r}")
    if (entry_other & STO_CUDA_ENTRY) == 0:
        raise VerificationError(f"entry symbol {entry_sym_name!r} missing STO_CUDA_ENTRY (st_other=0x{entry_other:x})")
    if entry_shndx != text_sec.index:
        raise VerificationError(f"entry symbol shndx {entry_shndx} != .text index {text_sec.index}")
    if entry_size != text_sec.sh_size:
        raise VerificationError(f"entry symbol st_size {entry_size} != .text sh_size {text_sec.sh_size}")

    elf_regcount = (text_sec.sh_info >> 24) & 0xFF
    text_sym_ref = text_sec.sh_info & 0xFFFFFF
    if text_sym_ref != entry_sym_idx:
        raise VerificationError(f"{text_sec.name} sh_info sym ref {text_sym_ref} != entry symbol index {entry_sym_idx}")

    # Cross-check .nv.info (global metadata)
    nvinfo_sec = by_name.get(".nv.info")
    if nvinfo_sec is None or nvinfo_sec.sh_type != SHT_CUDA_INFO:
        raise VerificationError("missing or malformed .nv.info section")
    nvinfo_regcount: int | None = None
    stack_sizes: dict[str, int] = {}
    for eifmt, eiattr, payload in parse_nvinfo(data[nvinfo_sec.sh_offset : nvinfo_sec.sh_offset + nvinfo_sec.sh_size], ".nv.info"):
        if eifmt == EIFMT_SVAL and isinstance(payload, bytes) and len(payload) == 8:
            ref_sym, val = struct.unpack("<II", payload)
            if ref_sym != entry_sym_idx:
                raise VerificationError(f".nv.info attr 0x{eiattr:02x} refers to sym {ref_sym}, expected {entry_sym_idx}")
            if eiattr == EIATTR_REGCOUNT:
                nvinfo_regcount = val
            elif eiattr == EIATTR_MAX_STACK_SIZE:
                stack_sizes["max_stack"] = val
            elif eiattr == EIATTR_MIN_STACK_SIZE:
                stack_sizes["min_stack"] = val
            elif eiattr == EIATTR_FRAME_SIZE:
                stack_sizes["frame"] = val
    if nvinfo_regcount is None:
        raise VerificationError(".nv.info missing EIATTR_REGCOUNT")
    if nvinfo_regcount != elf_regcount:
        raise VerificationError(f"regcount mismatch: .nv.info says {nvinfo_regcount}, .text sh_info says {elf_regcount}")
    if set(stack_sizes.keys()) != {"max_stack", "min_stack", "frame"}:
        raise VerificationError(f".nv.info missing stack/frame attributes: {stack_sizes}")

    # Cross-check .nv.info.<symbol> (per-kernel ABI metadata)
    kinfo_name = f".nv.info.{expected_symbol}"
    kinfo_sec = by_name.get(kinfo_name)
    if kinfo_sec is None or kinfo_sec.sh_type != SHT_CUDA_INFO:
        raise VerificationError(f"missing or malformed {kinfo_name}")
    if kinfo_sec.sh_info != text_sec.index:
        raise VerificationError(f"{kinfo_name} sh_info {kinfo_sec.sh_info} != .text index {text_sec.index}")

    param_cbank_offset: int | None = None
    param_cbank_size: int | None = None
    cbank_param_size_hval: int | None = None
    kparams: list[tuple[int, int, int]] = []
    exit_offset: int | None = None
    const0_name = f".nv.constant0.{expected_symbol}"

    for eifmt, eiattr, payload in parse_nvinfo(data[kinfo_sec.sh_offset : kinfo_sec.sh_offset + kinfo_sec.sh_size], kinfo_name):
        if eiattr == EIATTR_PARAM_CBANK and eifmt == EIFMT_SVAL and isinstance(payload, bytes) and len(payload) == 8:
            cb_sym, cb_off, cb_sz = struct.unpack("<IHH", payload)
            if sym_names.get(cb_sym) != const0_name:
                raise VerificationError(f"{kinfo_name} EIATTR_PARAM_CBANK points to {sym_names.get(cb_sym)!r}, expected {const0_name!r}")
            param_cbank_offset = cb_off
            param_cbank_size = cb_sz
        elif eiattr == EIATTR_CBANK_PARAM_SIZE and eifmt == EIFMT_HVAL and isinstance(payload, int):
            cbank_param_size_hval = payload
        elif eiattr == EIATTR_KPARAM_INFO and eifmt == EIFMT_SVAL and isinstance(payload, bytes) and len(payload) == 12:
            _index, ordinal, offset, flags_and_size = struct.unpack("<IHHI", payload)
            size_bytes = (flags_and_size >> 18) & 0x3FFF
            kparams.append((ordinal, offset, size_bytes))
        elif eiattr == EIATTR_EXIT_INSTR_OFFSETS and eifmt == EIFMT_SVAL and isinstance(payload, bytes) and len(payload) == 4:
            (exit_offset,) = struct.unpack("<I", payload)

    if param_cbank_offset is None or param_cbank_size is None:
        raise VerificationError(f"{kinfo_name} missing EIATTR_PARAM_CBANK")
    if cbank_param_size_hval != param_cbank_size:
        raise VerificationError(f"{kinfo_name} CBANK_PARAM_SIZE ({cbank_param_size_hval}) != PARAM_CBANK size ({param_cbank_size})")
    if exit_offset is None or exit_offset + 8 > len(text_bytes) or exit_offset % 8 != 0:
        raise VerificationError(f"{kinfo_name} invalid EIATTR_EXIT_INSTR_OFFSETS: {exit_offset}")

    # Cross-check .nv.constant0.<symbol> and .nv.shared.<symbol>
    const0_sec = by_name.get(const0_name)
    if const0_sec is None or const0_sec.sh_type != SHT_PROGBITS:
        raise VerificationError(f"missing or malformed {const0_name}")
    const0_bytes = data[const0_sec.sh_offset : const0_sec.sh_offset + const0_sec.sh_size]
    if any(const0_bytes):
        raise VerificationError(f"{const0_name} contains non-zero initializer bytes")

    shared_sec = by_name.get(f".nv.shared.{expected_symbol}")
    shared_size = shared_sec.sh_size if shared_sec is not None else 0

    # Verify Kepler sm_37 exit/tail structure inside extracted .text
    words = struct.unpack("<24Q", text_bytes)
    if words[exit_offset // 8] != KEPLER_EXIT_WORD:
        raise VerificationError(
            f"{text_sec.name}: word at EXIT offset 0x{exit_offset:x} is 0x{words[exit_offset // 8]:016x}, expected EXIT 0x{KEPLER_EXIT_WORD:016x}"
        )
    if words[19] != KEPLER_BRA_SELF_WORD:
        raise VerificationError(f"{text_sec.name}: word 19 is 0x{words[19]:016x}, expected BRA-self 0x{KEPLER_BRA_SELF_WORD:016x}")
    if any(words[i] != KEPLER_NOP_WORD for i in range(20, 24)):
        raise VerificationError(f"{text_sec.name}: trailing NOP words 20..23 do not match Kepler NOP")

    kparams.sort(key=lambda t: t[0])
    return ParsedCubin(
        symbol=expected_symbol,
        text_section_index=text_sec.index,
        text_offset=text_sec.sh_offset,
        text_size=text_sec.sh_size,
        text_align=text_sec.sh_addralign,
        text_bytes=text_bytes,
        elf_regcount=elf_regcount,
        nvinfo_regcount=nvinfo_regcount,
        stack_sizes=stack_sizes,
        param_cbank_offset=param_cbank_offset,
        param_cbank_size=param_cbank_size,
        kparams=kparams,
        exit_offset=exit_offset,
        const0_size=const0_sec.sh_size,
        shared_size=shared_size,
    )


def parse_qmd(descriptor: bytes) -> ParsedQmd:
    """Independently decode relevant Kepler QMD (cla0c0qmd.h) fields from a 256-byte descriptor."""
    if len(descriptor) != 256:
        raise VerificationError(f"QMD length {len(descriptor)} != 256")
    w = struct.unpack("<64I", descriptor)
    return ParsedQmd(
        program_offset=w[8],
        grid=(w[12], w[13] & 0xFFFF, (w[13] >> 16) & 0xFFFF),
        block=((w[18] >> 16) & 0xFFFF, w[19] & 0xFFFF, (w[19] >> 16) & 0xFFFF),
        shared_memory_size=w[17] & 0x3FFFF,
        local_low_size=w[45] & 0xFFFFFF,
        local_high_size=w[46] & 0xFFFFFF,
        register_count=(w[46] >> 24) & 0xFF,
        barrier_count=(w[45] >> 27) & 0x1F,
        cb0_valid=w[20] & 1,
        cb0_addr=w[29] | ((w[30] & 0xFF) << 32),
        cb0_size=(w[30] >> 15) & 0x1FFFF,
        sass_version=(w[47] >> 24) & 0xFF,
    )


def parse_commands(commands: bytes) -> dict[int, list[int]]:
    """Independently decode a Kepler pushbuffer and return method -> list of written 32-bit values."""
    if len(commands) == 0 or len(commands) % 4 != 0:
        raise VerificationError(f"invalid pushbuffer length {len(commands)}")
    words = struct.unpack(f"<{len(commands) // 4}I", commands)
    writes: dict[int, list[int]] = {}
    i = 0
    while i < len(words):
        hdr = words[i]
        form = hdr >> 29
        count = (hdr >> 16) & 0x1FFF
        bit12 = (hdr >> 12) & 1
        subch = (hdr >> 13) & 7
        method = (hdr & 0xFFF) * 4
        if bit12 != 0:
            raise VerificationError(f"command word {i}: reserved bit 12 set (0x{hdr:08x})")
        want_subch = 0 if 0x10 <= method <= 0x20 else 1
        if subch != want_subch:
            raise VerificationError(f"command word {i}: method 0x{method:x} on subchannel {subch}, expected {want_subch}")
        if form == 4:  # IMMEDIATE
            writes.setdefault(method, []).append(count)
            i += 1
        elif form in (1, 3):  # CONSECUTIVE or REPEATED
            if i + 1 + count > len(words):
                raise VerificationError(f"command word {i}: truncated payload (count {count})")
            for j in range(count):
                target = method if form == 3 else method + 4 * j
                writes.setdefault(target, []).append(words[i + 1 + j])
            i += 1 + count
        else:
            raise VerificationError(f"command word {i}: unknown header form {form}")
    return writes


def verify_launch_equivalence(
    kernel: str,
    cubin: ParsedCubin,
    all_cubins: dict[str, ParsedCubin],
    code_buf: bytes,
    descriptor: bytes,
    bank: bytes,
    commands: bytes,
    blocks: dict[str, tuple[int, int]],
) -> None:
    """Verify byte-for-byte code equivalence, padding/offset/layout, QMD, bank, and pushbuffer wiring."""
    qmd = parse_qmd(descriptor)
    expected_entry = EXPECTED_SLOTS[kernel]

    # 1. QMD geometry & resource consistency with Camp 2 and cubin ELF metadata
    if qmd.program_offset != expected_entry:
        raise VerificationError(f"{kernel}: QMD program_offset 0x{qmd.program_offset:x} != expected 0x{expected_entry:x}")
    if qmd.program_offset % 128 != 0:
        raise VerificationError(f"{kernel}: QMD program_offset 0x{qmd.program_offset:x} not 128-byte aligned")
    if qmd.grid != (1, 1, 1):
        raise VerificationError(f"{kernel}: QMD grid {qmd.grid} != (1, 1, 1)")
    if qmd.block != (CAMP2_LANES, 1, 1):
        raise VerificationError(f"{kernel}: QMD block {qmd.block} != ({CAMP2_LANES}, 1, 1)")
    if qmd.register_count != cubin.elf_regcount or qmd.register_count != EXPECTED_REGCOUNT:
        raise VerificationError(f"{kernel}: QMD register_count {qmd.register_count} != cubin {cubin.elf_regcount}")
    if qmd.shared_memory_size != cubin.shared_size or qmd.shared_memory_size != 0:
        raise VerificationError(f"{kernel}: QMD shared {qmd.shared_memory_size} != cubin {cubin.shared_size}")
    if qmd.local_low_size != 0 or qmd.local_high_size != 0 or any(cubin.stack_sizes.values()):
        raise VerificationError(f"{kernel}: non-zero local/stack sizes: qmd=({qmd.local_low_size},{qmd.local_high_size}) cubin={cubin.stack_sizes}")
    if qmd.barrier_count != 0 or qmd.sass_version != 0x30:
        raise VerificationError(f"{kernel}: unexpected barriers={qmd.barrier_count} sass_version=0x{qmd.sass_version:x}")

    # 2. Constant bank ABI agreement with cubin .nv.info.<kernel>
    if cubin.param_cbank_offset != EXPECTED_CBANK_BASE or cubin.param_cbank_size != EXPECTED_CBANK_PARAM_SIZE:
        raise VerificationError(
            f"{kernel}: cubin param cbank (0x{cubin.param_cbank_offset:x}, {cubin.param_cbank_size}) != (0x140, 32)"
        )
    if cubin.kparams != [(0, 0, 8), (1, 8, 4), (2, 16, 8), (3, 24, 8)]:
        raise VerificationError(f"{kernel}: unexpected cubin kparams {cubin.kparams}")
    if cubin.const0_size != EXPECTED_CONST0_SIZE:
        raise VerificationError(f"{kernel}: cubin .nv.constant0 size {cubin.const0_size} != {EXPECTED_CONST0_SIZE}")
    if len(bank) != EXPECTED_BANK_BYTES or qmd.cb0_valid != 1 or qmd.cb0_size != EXPECTED_BANK_BYTES:
        raise VerificationError(f"{kernel}: QMD/bank size mismatch: len={len(bank)} valid={qmd.cb0_valid} cb0_size={qmd.cb0_size}")
    if qmd.cb0_size < cubin.const0_size or qmd.cb0_size < cubin.param_cbank_offset + cubin.param_cbank_size:
        raise VerificationError(f"{kernel}: QMD cb0_size {qmd.cb0_size} too small for cubin constant0/params")
    bank_at, _ = blocks["Role.Bank"]
    q_at, _ = blocks["Role.Q"]
    x_at, _ = blocks["Role.X"]
    out_at, _ = blocks["Role.Out"]
    if qmd.cb0_addr != bank_at:
        raise VerificationError(f"{kernel}: QMD cb0_addr 0x{qmd.cb0_addr:x} != Role.Bank 0x{bank_at:x}")
    arg_q, arg_scale_bits, _pad, arg_x, arg_out = struct.unpack_from("<QIIQQ", bank, cubin.param_cbank_offset)
    want_scale_bits = struct.unpack("<I", struct.pack("<f", CAMP2_SCALE))[0]
    if (arg_q, arg_scale_bits, _pad, arg_x, arg_out) != (q_at, want_scale_bits, 0, x_at, out_at):
        raise VerificationError(f"{kernel}: bank args mismatch at c[0][0x{cubin.param_cbank_offset:x}]")
    if any(bank[: cubin.param_cbank_offset]) or any(bank[cubin.param_cbank_offset + cubin.param_cbank_size :]):
        raise VerificationError(f"{kernel}: non-zero padding bytes in constant bank outside c[0][0x140..0x160)")

    # 3. Pushbuffer command stream wiring (CODE_ADDRESS, FLUSH, LAUNCH_DESC_ADDRESS, LAUNCH)
    code_at, _ = blocks["Role.Code"]
    desc_at, _ = blocks["Role.Descriptor"]
    cmd_writes = parse_commands(commands)
    if cmd_writes.get(METHOD_OBJECT) != [COMPUTE_CLASS_GK110]:
        raise VerificationError(f"{kernel}: unexpected COMPUTE_CLASS write {cmd_writes.get(METHOD_OBJECT)}")
    code_hi = cmd_writes.get(METHOD_CODE_ADDRESS_HIGH)
    code_lo = cmd_writes.get(METHOD_CODE_ADDRESS_LOW)
    if not code_hi or not code_lo or ((code_hi[-1] << 32) | code_lo[-1]) != code_at:
        raise VerificationError(f"{kernel}: pushbuffer CODE_ADDRESS != Role.Code 0x{code_at:x}")
    if code_at % 0x20000 != 0:
        raise VerificationError(f"{kernel}: Role.Code 0x{code_at:x} not aligned to 0x20000 segment")
    flush_vals = cmd_writes.get(METHOD_FLUSH)
    if not flush_vals or (flush_vals[-1] & (FLUSH_CODE | FLUSH_CB)) != (FLUSH_CODE | FLUSH_CB):
        raise VerificationError(f"{kernel}: pushbuffer FLUSH missing FLUSH_CODE|FLUSH_CB: {flush_vals}")
    desc_vals = cmd_writes.get(METHOD_LAUNCH_DESC_ADDRESS)
    if not desc_vals or (desc_vals[-1] << 8) != desc_at:
        raise VerificationError(f"{kernel}: pushbuffer LAUNCH_DESC_ADDRESS != Role.Descriptor 0x{desc_at:x}")
    if cmd_writes.get(METHOD_LAUNCH) != [3]:
        raise VerificationError(f"{kernel}: pushbuffer LAUNCH != [3]: {cmd_writes.get(METHOD_LAUNCH)}")

    # 4. Native submission .Code buffer bounds, offset, padding/layout, and EXACT byte equality
    entry = qmd.program_offset
    if len(code_buf) < CODE_BUF_BYTES:
        raise VerificationError(f"{kernel}: code buffer length {len(code_buf)} < {CODE_BUF_BYTES}")
    if entry + cubin.text_size + CODE_TAIL > len(code_buf):
        raise VerificationError(
            f"{kernel}: code buffer length {len(code_buf)} too short for entry 0x{entry:x} + {cubin.text_size} + tail {CODE_TAIL}"
        )

    native_slice = code_buf[entry : entry + cubin.text_size]
    if native_slice != cubin.text_bytes:
        diff_at = next(i for i, (a, b) in enumerate(zip(native_slice, cubin.text_bytes)) if a != b)
        raise VerificationError(
            f"{kernel}: native code slice at 0x{entry:x} differs from ELF .text.{kernel} at byte {diff_at}: "
            f"native=0x{native_slice[diff_at]:02x} cubin=0x{cubin.text_bytes[diff_at]:02x}"
        )

    # Leading padding [0x000 .. 0x080)
    if any(code_buf[0:SLOT_BASE]):
        bad = next(i for i in range(0, SLOT_BASE) if code_buf[i] != 0)
        raise VerificationError(f"{kernel}: non-zero leading padding byte at 0x{bad:x}")

    # All four slots and every inter-slot gap [0x140..0x180), [0x240..0x280), [0x340..0x380)
    for idx, slot_name in enumerate(KERNELS):
        start = EXPECTED_SLOTS[slot_name]
        end = start + CODE_BYTES
        want_text = all_cubins[slot_name].text_bytes
        if code_buf[start:end] != want_text:
            raise VerificationError(f"{kernel}: slot {slot_name} at [0x{start:x}..0x{end:x}) does not match ELF .text.{slot_name}")
        if idx + 1 < len(KERNELS):
            next_start = EXPECTED_SLOTS[KERNELS[idx + 1]]
            if any(code_buf[end:next_start]):
                bad = next(i for i in range(end, next_start) if code_buf[i] != 0)
                raise VerificationError(f"{kernel}: non-zero inter-slot gap byte at 0x{bad:x}")

    # Trailing padding [0x440 .. end), must hold at least CODE_TAIL (256) zero bytes
    tail_start = EXPECTED_SLOTS[KERNELS[-1]] + CODE_BYTES
    if len(code_buf) - tail_start < CODE_TAIL:
        raise VerificationError(f"{kernel}: trailing margin {len(code_buf) - tail_start} < {CODE_TAIL}")
    if any(code_buf[tail_start:]):
        bad = next(i for i in range(tail_start, len(code_buf)) if code_buf[i] != 0)
        raise VerificationError(f"{kernel}: non-zero trailing padding byte at 0x{bad:x}")


def parse_blocks_table(text: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    lines = text.strip().splitlines()
    if not lines or not lines[0].startswith("block\taddress\tbytes"):
        stop(f"unexpected blocks table header: {lines[:1]}")
    for line in lines[1:]:
        role, addr_s, size_s, _place, _rw = line.split("\t")
        out[role] = (int(addr_s, 16), int(size_s))
    return out


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def camp2_expected_output(kernel: str) -> bytes:
    """Independent Python IEEE-754 float32 reference for the 256-lane Camp 2 pointwise vectors."""
    signed = kernel in ("dequant", "offset")
    add = kernel in ("offset", "unsigned_offset")
    scale = f32(CAMP2_SCALE)
    out = bytearray()
    for i in range(CAMP2_LANES):
        byte = (253 + 37 * i) % 256
        val = byte - 256 if (signed and byte >= 128) else byte
        factor = f32(2.0 - 0.25 * (i % 32))
        scaled = f32(scale * f32(float(val)))
        want = f32(scaled + factor) if add else f32(scaled * factor)
        out.extend(struct.pack("<f", want))
    return bytes(out)


def camp2_expected_inputs() -> tuple[bytes, bytes]:
    """Independent Python generator for the 256-lane Camp 2 q (u8) and x (f32 LE) vectors."""
    q = bytes((253 + 37 * i) % 256 for i in range(CAMP2_LANES))
    x = b"".join(struct.pack("<f", f32(2.0 - 0.25 * (i % 32))) for i in range(CAMP2_LANES))
    return q, x


def check_and_lint_workspaces() -> None:
    for label, ws, pkg in [("cubin_ws", CUBIN_WS, "cubin_emit"), ("native_ws", NATIVE_WS, "camp2_launch")]:
        run("blood", "check", cwd=ws)
        p = run("blood", "lint", pkg, cwd=ws)
        lines = [line for line in (p.stdout + p.stderr).decode().splitlines() if line.strip()]
        ours = [line for line in lines if line != "ok: 0 lint findings" and not KNOWN_LINT.match(line)]
        if ours:
            stop(f"{label} ({pkg}) lint findings:\n" + "\n".join(ours))
    print("blood check & lint: cubin_ws (cubin_emit) and native_ws (camp2_launch) clean (0 findings)")


def build_bin(ws: Path, entry: str, out_name: str) -> str:
    run("blood", "build", MODE, entry, "-o", f"./{out_name}", cwd=ws)
    return str(ws / out_name)


def flip_byte(data: bytes, offset: int, mask: int = 0x01) -> bytes:
    buf = bytearray(data)
    buf[offset] ^= mask
    return bytes(buf)


def patch_bytes(data: bytes, offset: int, replacement: bytes) -> bytes:
    buf = bytearray(data)
    buf[offset : offset + len(replacement)] = replacement
    return bytes(buf)


def run_corruption_tests(
    raw_cubins: dict[str, bytes],
    parsed_cubins: dict[str, ParsedCubin],
    native_artifacts: dict[str, tuple[bytes, bytes, bytes, bytes, dict[str, tuple[int, int]]]],
) -> None:
    """Prove the verifier rejects single-bit, offset, slot-swap, padding, ELF, QMD, and command corruptions."""
    # Each case: (description, callable, required substring in VerificationError)
    cases: list[tuple[str, Callable[[], None], str]] = []

    # 1. Single-bit flips inside every kernel's raw cubin ELF .text section, re-parsed from scratch
    for k in KERNELS:
        raw_k = raw_cubins[k]
        c = parsed_cubins[k]
        code_buf, desc, bank, cmds, blocks = native_artifacts[k]
        for label, rel_off, want_err in [
            ("sched0", 0, f"differs from ELF .text.{k} at byte 0"),
            ("inst_mid", 56, f"differs from ELF .text.{k} at byte 56"),
            ("exit_word", EXPECTED_EXIT_OFFSET, "expected EXIT"),
            ("last_nop", CODE_BYTES - 1, "trailing NOP words"),
        ]:
            bad_raw = flip_byte(raw_k, c.text_offset + rel_off, 0x01)
            cases.append((
                f"raw cubin ELF .text 1-bit flip ({k}/{label})",
                lambda k=k, br=bad_raw, cb=code_buf, d=desc, b=bank, cm=cmds, bl=blocks: verify_launch_equivalence(
                    k, parse_cubin_elf(br, k), parsed_cubins, cb, d, b, cm, bl
                ),
                want_err,
            ))

    # 2. Single-bit flips directly in the native .Code buffer at each kernel's entry slot (start, mid, EXIT, end)
    for k in KERNELS:
        c = parsed_cubins[k]
        code_buf, desc, bank, cmds, blocks = native_artifacts[k]
        entry = EXPECTED_SLOTS[k]
        for label, rel_off in [("byte0", 0), ("byte104", 104), ("exit_word", EXPECTED_EXIT_OFFSET), ("byte191", CODE_BYTES - 1)]:
            bad_code = flip_byte(code_buf, entry + rel_off, 0x80)
            cases.append((
                f"native .Code 1-bit flip at entry ({k}/{label})",
                lambda k=k, c=c, bc=bad_code, d=desc, b=bank, cm=cmds, bl=blocks: verify_launch_equivalence(
                    k, c, parsed_cubins, bc, d, b, cm, bl
                ),
                f"differs from ELF .text.{k} at byte {rel_off}",
            ))

    # 2b. Single-bit flip in an inactive kernel slot of the shared native .Code buffer
    k0 = "dequant"
    code_buf0, desc0, bank0, cmds0, blocks0 = native_artifacts[k0]
    bad_other_slot = flip_byte(code_buf0, EXPECTED_SLOTS["unsigned_offset"] + 16, 0x01)
    cases.append((
        "native .Code 1-bit flip in inactive slot (unsigned_offset during dequant)",
        lambda: verify_launch_equivalence(
            k0, parsed_cubins[k0], parsed_cubins, bad_other_slot, desc0, bank0, cmds0, blocks0
        ),
        "slot unsigned_offset",
    ))

    # 3. Swapped kernel slots in native .Code buffer and swapped QMD program_offset
    swapped_code = bytearray(code_buf0)
    s0, s1 = EXPECTED_SLOTS["dequant"], EXPECTED_SLOTS["offset"]
    swapped_code[s0 : s0 + CODE_BYTES], swapped_code[s1 : s1 + CODE_BYTES] = (
        code_buf0[s1 : s1 + CODE_BYTES],
        code_buf0[s0 : s0 + CODE_BYTES],
    )
    cases.append((
        "swapped kernel bodies in native .Code buffer",
        lambda: verify_launch_equivalence(
            k0, parsed_cubins[k0], parsed_cubins, bytes(swapped_code), desc0, bank0, cmds0, blocks0
        ),
        "differs from ELF .text.dequant",
    ))
    cases.append((
        "QMD program_offset pointing to wrong kernel slot",
        lambda: verify_launch_equivalence(
            k0, parsed_cubins[k0], parsed_cubins, code_buf0, native_artifacts["offset"][1], bank0, cmds0, blocks0
        ),
        "QMD program_offset 0x180 != expected 0x80",
    ))

    # 4. Misaligned and shifted program_offset
    misaligned_desc = patch_bytes(desc0, 32, struct.pack("<I", 0x84))
    cases.append((
        "QMD misaligned program_offset (0x84)",
        lambda: verify_launch_equivalence(
            k0, parsed_cubins[k0], parsed_cubins, code_buf0, misaligned_desc, bank0, cmds0, blocks0
        ),
        "QMD program_offset 0x84 != expected 0x80",
    ))
    shifted_code = b"\x00" * 8 + code_buf0[:-8]
    cases.append((
        "native .Code buffer shifted by +8 bytes",
        lambda: verify_launch_equivalence(
            k0, parsed_cubins[k0], parsed_cubins, shifted_code, desc0, bank0, cmds0, blocks0
        ),
        "differs from ELF .text.dequant",
    ))

    # 5. Padding byte corruption: leading, every inter-slot gap, and trailing CODE_TAIL
    for label, off, want_err in [
        ("leading padding 0x7f", 0x7F, "non-zero leading padding byte at 0x7f"),
        ("inter-slot gap 0->1 at 0x140", 0x140, "non-zero inter-slot gap byte at 0x140"),
        ("inter-slot gap 1->2 at 0x260", 0x260, "non-zero inter-slot gap byte at 0x260"),
        ("inter-slot gap 2->3 at 0x37f", 0x37F, "non-zero inter-slot gap byte at 0x37f"),
        ("trailing CODE_TAIL at 0x440", 0x440, "non-zero trailing padding byte at 0x440"),
        ("trailing end at 0xfff", 0xFFF, "non-zero trailing padding byte at 0xfff"),
    ]:
        bad_pad = flip_byte(code_buf0, off, 0x01)
        cases.append((
            f"non-zero padding ({label})",
            lambda bc=bad_pad: verify_launch_equivalence(
                k0, parsed_cubins[k0], parsed_cubins, bc, desc0, bank0, cmds0, blocks0
            ),
            want_err,
        ))

    # 6. Truncated code buffer violating CODE_TAIL (255 bytes left after last kernel)
    short_code = code_buf0[: EXPECTED_SLOTS[KERNELS[-1]] + CODE_BYTES + CODE_TAIL - 1]
    cases.append((
        "truncated native .Code buffer (tail < 256)",
        lambda: verify_launch_equivalence(
            "unsigned_offset",
            parsed_cubins["unsigned_offset"],
            parsed_cubins,
            short_code,
            native_artifacts["unsigned_offset"][1],
            native_artifacts["unsigned_offset"][2],
            native_artifacts["unsigned_offset"][3],
            native_artifacts["unsigned_offset"][4],
        ),
        "code buffer length",
    ))

    # 7. Independent ELF cubin structural & metadata corruption
    raw0 = raw_cubins[k0]
    c0 = parsed_cubins[k0]
    e_shoff = struct.unpack_from("<Q", raw0, 40)[0]
    e_phoff = struct.unpack_from("<Q", raw0, 32)[0]

    # 7a. Bad magic, bad e_machine, bad sm_37 e_flags, truncated cubin
    cases.append(("ELF bad magic", lambda: parse_cubin_elf(patch_bytes(raw0, 3, b"X"), k0), "bad ELF magic"))
    cases.append(("ELF wrong e_machine (x86_64)", lambda: parse_cubin_elf(patch_bytes(raw0, 18, struct.pack("<H", 62)), k0), "expected EM_CUDA"))
    cases.append(("ELF wrong e_flags (sm_35)", lambda: parse_cubin_elf(patch_bytes(raw0, 48, struct.pack("<I", 0x230523)), k0), "does not describe 64-bit sm_37"))
    cases.append(("ELF truncated before end", lambda: parse_cubin_elf(raw0[:-8], k0), "extends past EOF"))

    # 7b. Wrong symbol requested against a valid cubin
    cases.append(("ELF section/symbol name mismatch (offset vs dequant)", lambda: parse_cubin_elf(raw0, "offset"), "executable section named '.text.dequant'"))

    # 7c. Duplicate SHF_EXECINSTR section (set flag bit 4 on .nv.constant0 section 7)
    sec7_flags_off = e_shoff + 7 * 64 + 8
    dup_exec = patch_bytes(raw0, sec7_flags_off, struct.pack("<Q", SHF_ALLOC | SHF_EXECINSTR))
    cases.append(("ELF duplicate SHF_EXECINSTR section", lambda: parse_cubin_elf(dup_exec, k0), "expected exactly 1 SHF_EXECINSTR section"))

    # 7d. Executable .text outside PT_LOAD PF_X segment (clear PF_X on segment 1)
    seg1_flags_off = e_phoff + 1 * 56 + 4
    no_exec_seg = patch_bytes(raw0, seg1_flags_off, struct.pack("<I", PF_R))
    cases.append(("ELF .text not in PF_X PT_LOAD segment", lambda: parse_cubin_elf(no_exec_seg, k0), "not covered by an R+X PT_LOAD segment"))

    # 7e. .text sh_info register count disagreeing with .nv.info EIATTR_REGCOUNT
    sec8_info_off = e_shoff + 8 * 64 + 44
    bad_reg_shinfo = patch_bytes(raw0, sec8_info_off, struct.pack("<I", (10 << 24) | 4))
    cases.append(("ELF .text sh_info regcount != .nv.info", lambda: parse_cubin_elf(bad_reg_shinfo, k0), "regcount mismatch"))

    # 7f. Single-bit flip in cubin's EXIT instruction word
    bad_exit_cubin = flip_byte(raw0, c0.text_offset + EXPECTED_EXIT_OFFSET, 0x01)
    cases.append(("ELF EXIT instruction corruption", lambda: parse_cubin_elf(bad_exit_cubin, k0), "expected EXIT"))

    # 7g. Symbol table size corruption (sym 4 st_size changed from 192 to 184)
    symtab_off = struct.unpack_from("<Q", raw0, e_shoff + 3 * 64 + 24)[0]
    bad_sym_size = patch_bytes(raw0, symtab_off + 4 * 24 + 16, struct.pack("<Q", 184))
    cases.append(("ELF entry symbol st_size mismatch", lambda: parse_cubin_elf(bad_sym_size, k0), "st_size 184 != .text sh_size 192"))

    # 7h. .text sh_offset shifted by -64 bytes (still 64-byte aligned and inside PT_LOAD, but wrong bytes)
    sec8_off_field = e_shoff + 8 * 64 + 24
    shifted_text_elf = patch_bytes(raw0, sec8_off_field, struct.pack("<Q", c0.text_offset - 64))
    cases.append((
        "ELF .text sh_offset shifted by -64 bytes",
        lambda: verify_launch_equivalence(k0, parse_cubin_elf(shifted_text_elf, k0), parsed_cubins, code_buf0, desc0, bank0, cmds0, blocks0),
        "expected EXIT",
    ))

    # 7i. .nv.info.<kernel> EIATTR_PARAM_CBANK base offset altered (0x140 -> 0x144)
    kinfo_off = struct.unpack_from("<Q", raw0, e_shoff + 5 * 64 + 24)[0]
    bad_cbank_off = patch_bytes(raw0, kinfo_off + 8 + 8, struct.pack("<H", 0x144))
    cases.append((
        "ELF .nv.info.<kernel> PARAM_CBANK offset mismatch (0x144)",
        lambda: verify_launch_equivalence(k0, parse_cubin_elf(bad_cbank_off, k0), parsed_cubins, code_buf0, desc0, bank0, cmds0, blocks0),
        "cubin param cbank (0x144, 32)",
    ))

    # 8. QMD / bank / pushbuffer corruption
    # 8a. Wrong block size (255 lanes instead of 256)
    w18 = struct.unpack_from("<I", desc0, 18 * 4)[0]
    bad_lanes_desc = patch_bytes(desc0, 18 * 4, struct.pack("<I", (w18 & 0xFFFF) | (255 << 16)))
    cases.append((
        "QMD cta_thread_dimension0 != 256",
        lambda: verify_launch_equivalence(k0, c0, parsed_cubins, code_buf0, bad_lanes_desc, bank0, cmds0, blocks0),
        "QMD block (255, 1, 1) != (256, 1, 1)",
    ))
    # 8b. Wrong register_count in QMD (8 instead of 9)
    w46 = struct.unpack_from("<I", desc0, 46 * 4)[0]
    bad_reg_desc = patch_bytes(desc0, 46 * 4, struct.pack("<I", (w46 & 0x00FFFFFF) | (8 << 24)))
    cases.append((
        "QMD register_count != cubin regcount",
        lambda: verify_launch_equivalence(k0, c0, parsed_cubins, code_buf0, bad_reg_desc, bank0, cmds0, blocks0),
        "QMD register_count 8 != cubin 9",
    ))
    # 8c. Constant bank padding corruption
    bad_bank = flip_byte(bank0, 0x10, 0x01)
    cases.append((
        "non-zero padding byte in constant bank",
        lambda: verify_launch_equivalence(k0, c0, parsed_cubins, code_buf0, desc0, bad_bank, cmds0, blocks0),
        "non-zero padding bytes in constant bank",
    ))
    # 8d. Pushbuffer missing FLUSH_CODE bit (word 89: 0x1001 -> 0x1000)
    bad_flush_cmds = patch_bytes(cmds0, 89 * 4, struct.pack("<I", FLUSH_CB))
    cases.append((
        "pushbuffer FLUSH missing FLUSH_CODE",
        lambda: verify_launch_equivalence(k0, c0, parsed_cubins, code_buf0, desc0, bank0, bad_flush_cmds, blocks0),
        "pushbuffer FLUSH missing FLUSH_CODE|FLUSH_CB",
    ))
    # 8e. Pushbuffer wrong CODE_ADDRESS_LOW (word 19)
    w19 = struct.unpack_from("<I", cmds0, 19 * 4)[0]
    bad_code_addr_cmds = patch_bytes(cmds0, 19 * 4, struct.pack("<I", w19 ^ 0x20000))
    cases.append((
        "pushbuffer CODE_ADDRESS mismatch",
        lambda: verify_launch_equivalence(k0, c0, parsed_cubins, code_buf0, desc0, bank0, bad_code_addr_cmds, blocks0),
        "pushbuffer CODE_ADDRESS != Role.Code",
    ))

    caught = 0
    for name, fn, want_err in cases:
        try:
            fn()
        except VerificationError as exc:
            if want_err not in str(exc):
                stop(f"corruption test {name!r} failed for wrong reason: got {str(exc)!r}, expected {want_err!r}")
            caught += 1
        else:
            stop(f"corruption test ESCAPED: {name}")
    print(f"corruption tests: {caught} of {len(cases)} planted faults caught (each by its expected check)")


def main() -> None:
    check_sandbox()
    check_frozen_inputs()
    check_camp2_source()
    print(run("blood", "--version").stdout.decode().strip(), MODE)
    check_and_lint_workspaces()

    cubin_emit = build_bin(CUBIN_WS, "cubin_emit.main", "cubin_emit_bin")
    submission_bin = build_bin(NATIVE_WS, "submission.main", "submission_bin")
    dispatch_bin = build_bin(NATIVE_WS, "dispatch.main", "dispatch_bin")
    camp2_bin = build_bin(NATIVE_WS, "camp2_launch.main", "camp2_launch_bin")

    # Negative CLI checks on our helpers
    for bad_args in [[], ["unknown"], ["dequant", "extra"]]:
        p = run(cubin_emit, *bad_args, code=2)
        if p.stdout:
            stop(f"cubin_emit wrote stdout on bad args {bad_args}")
    for bad_args in [[], ["code", "unknown"], ["bogus", "dequant"]]:
        p = run(camp2_bin, *bad_args, code=2)
        if p.stdout:
            stop(f"camp2_launch wrote stdout on bad args {bad_args}")

    # Step 1: Emit & independently parse all 4 complete SM_37 ELF cubins on the R470 Camp 2 path
    raw_cubins: dict[str, bytes] = {}
    parsed_cubins: dict[str, ParsedCubin] = {}
    for k in KERNELS:
        raw = run(cubin_emit, k).stdout
        raw_cubins[k] = raw
        try:
            parsed = parse_cubin_elf(raw, k)
        except VerificationError as exc:
            stop(f"ELF parse failed for {k}: {exc}")
        parsed_cubins[k] = parsed

    # Ensure all 4 kernels produce pairwise-distinct .text sections
    unique_texts = {parsed_cubins[k].text_bytes for k in KERNELS}
    if len(unique_texts) != len(KERNELS):
        stop(f"expected {len(KERNELS)} distinct .text bodies, got {len(unique_texts)}")

    # Step 2: Emit native Layer 2 submission artifacts (256-lane) and cross-check every byte
    native_artifacts: dict[str, tuple[bytes, bytes, bytes, bytes, dict[str, tuple[int, int]]]] = {}
    shared_code_buf: bytes | None = None
    want_q, want_x = camp2_expected_inputs()

    for k in KERNELS:
        # Unmodified submission.main and dispatch.main at 256 lanes
        sub_code = run(submission_bin, "code", k, str(CAMP2_LANES)).stdout
        sub_desc = run(submission_bin, "descriptor", k, str(CAMP2_LANES)).stdout
        sub_bank = run(submission_bin, "bank", k, str(CAMP2_LANES)).stdout
        sub_cmds = run(submission_bin, "commands", k, str(CAMP2_LANES)).stdout
        sub_blocks = parse_blocks_table(run(submission_bin, "blocks", k, str(CAMP2_LANES)).stdout.decode())

        disp_desc = run(dispatch_bin, "descriptor", k, str(CAMP2_LANES)).stdout
        disp_bank = run(dispatch_bin, "bank", k, str(CAMP2_LANES)).stdout
        disp_methods = run(dispatch_bin, "methods", k, str(CAMP2_LANES)).stdout

        if sub_desc != disp_desc:
            stop(f"{k}: submission descriptor != dispatch descriptor")
        if sub_bank != disp_bank:
            stop(f"{k}: submission bank != dispatch bank")
        if sub_cmds[360:384] != disp_methods:
            stop(f"{k}: submission commands[360:384] != dispatch methods")

        # Exact 256-lane Camp 2 vector launch through submission.plan
        c2_code = run(camp2_bin, "code", k).stdout
        c2_code_8k = run(camp2_bin, "code_8k", k).stdout
        c2_desc = run(camp2_bin, "descriptor", k).stdout
        c2_bank = run(camp2_bin, "bank", k).stdout
        c2_cmds = run(camp2_bin, "commands", k).stdout
        c2_q = run(camp2_bin, "q", k).stdout
        c2_x = run(camp2_bin, "x", k).stdout
        c2_out = run(camp2_bin, "rehearse", k).stdout

        if c2_q != want_q or c2_x != want_x:
            stop(f"{k}: camp2_launch planned q/x buffers do not match camp2/probe/pointwise.blood 256-lane vectors")
        if c2_code != sub_code:
            stop(f"{k}: camp2_launch .Code buffer != submission.main .Code buffer")
        if c2_desc != sub_desc or c2_bank != sub_bank or c2_cmds != sub_cmds:
            stop(f"{k}: camp2_launch descriptor/bank/commands != submission.main")
        if len(c2_code_8k) != CODE_BUF_8K_BYTES or c2_code_8k[:CODE_BUF_BYTES] != c2_code or any(c2_code_8k[CODE_BUF_BYTES:]):
            stop(f"{k}: 8 KiB BO-rounded code buffer did not preserve prefix + zero tail")

        # Verify bitwise FP32 output on the exact 256-lane Camp 2 vectors
        want_out = camp2_expected_output(k)
        if c2_out != want_out:
            stop(f"{k}: camp2_launch 256-lane rehearsal output disagrees with independent FP32 reference")

        if shared_code_buf is None:
            shared_code_buf = sub_code
        elif sub_code != shared_code_buf:
            stop(f"{k}: native .Code buffer differs across the four kernels")

        try:
            verify_launch_equivalence(k, parsed_cubins[k], parsed_cubins, sub_code, sub_desc, sub_bank, sub_cmds, sub_blocks)
            verify_launch_equivalence(k, parsed_cubins[k], parsed_cubins, c2_code_8k, c2_desc, c2_bank, c2_cmds, sub_blocks)
        except VerificationError as exc:
            stop(f"verification failed for {k}: {exc}")

        native_artifacts[k] = (sub_code, sub_desc, sub_bank, sub_cmds, sub_blocks)
        c = parsed_cubins[k]
        print(
            f"match {k:15s}: cubin={len(raw_cubins[k])}B (sha256={sha256_hex(raw_cubins[k])[:16]}) "
            f"elf.text@0x{c.text_offset:03x} ({c.text_size}B) == native.code@0x{EXPECTED_SLOTS[k]:03x} ({CODE_BYTES}B) "
            f"text_sha256={sha256_hex(c.text_bytes)} regs={c.elf_regcount} lanes={CAMP2_LANES}"
        )

    print(
        f"native code buffer: {len(shared_code_buf or b'')}B (and {CODE_BUF_8K_BYTES}B rounded), "
        f"4/4 slots byte-identical, all leading/inter-slot/tail padding verified zero, 256-lane Camp 2 FP32 outputs match bitwise"
    )

    # Step 3: Corruption negative suite
    run_corruption_tests(raw_cubins, parsed_cubins, native_artifacts)


if __name__ == "__main__":
    main()
