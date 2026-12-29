"""Reads GK210 instruction words, without anything from the compiler.

Every form is a pattern that was read off NVIDIA's listings, and the text is NVIDIA's own notation. `selftest` says for a
listing how many of its instructions this file reads, and stops at the first that it reads differently from NVIDIA.
"""
import re
import struct
import sys

RZ = 255


def reg(n):
    return "RZ" if n == RZ else f"R{n}"


def field(w, at, bits):
    return w >> at & (1 << bits) - 1


def signed(v, bits=32):
    return v - (1 << bits) if v >> bits - 1 else v


def shex(v):
    return f"-{-v:#x}" if v < 0 else f"{v:#x}"


def number(bits):
    v, = struct.unpack("<f", struct.pack("<I", bits))
    return f"{v:.20g}" if v == 0 or 1e-5 <= abs(v) < 1e10 else f"{v:.20e}"


def d(w):
    return reg(field(w, 2, 8))


def a(w):
    return reg(field(w, 10, 8))


def b(w):
    return reg(field(w, 23, 8))


def c(w):
    return reg(field(w, 42, 8))


def imm(w):
    return field(w, 23, 32)


def bank(w):
    return f"c[0x0][{4 * field(w, 23, 14):#x}]"


def place(w):
    offset = signed(imm(w))
    return f"[{a(w)}]" if offset == 0 else f"[{a(w)}+{shex(offset)}]"


def test(w):
    return f"P{field(w, 5, 3)}, PT, {a(w)}, {b(w)}, PT"


SPECIAL = {0x21: "SR_TID.X", 0x25: "SR_CTAID.X", 0x26: "SR_CTAID.Y"}
D, A, B, C = 0xFF << 2, 0xFF << 10, 0xFF << 23, 0xFF << 42
IMM, BANK, FIVE, P = 0xFFFFFFFF << 23, 0x3FFF << 23, 0x1F << 23, 7 << 5
GUARD = 0xF << 18

# name, word without operands and guard, operand bits, operands as NVIDIA writes them
FORMS = [
    ("MOV", 0x64C03C0000000002, D | BANK, lambda w: f"{d(w)}, {bank(w)}"),
    ("MOV", 0xE4C03C0000000002, D | B, lambda w: f"{d(w)}, {b(w)}"),
    ("MOV32I", 0x740000000003C002, D | IMM, lambda w: f"{d(w)}, {imm(w):#x}"),
    ("S2R", 0x8640000000000002, D | B, lambda w: f"{d(w)}, {SPECIAL[field(w, 23, 8)]}"),
    ("IADD32I", 0x4000000000000001, D | A | IMM, lambda w: f"{d(w)}, {a(w)}, {shex(signed(imm(w)))}"),
    ("IADD32I", 0x4080000000000001, D | A | IMM, lambda w: f"{d(w)}.CC, {a(w)}, {shex(signed(imm(w)))}"),
    ("IADD", 0xE080000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("IADD", 0xE084000000000002, D | A | B, lambda w: f"{d(w)}.CC, {a(w)}, {b(w)}"),
    ("IADD.X", 0xE080400000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("ISUB", 0xE088000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("IADD", 0x6084000000000002, D | A | BANK, lambda w: f"{d(w)}.CC, {a(w)}, {bank(w)}"),
    ("IADD.X", 0x6080400000000002, D | A | BANK, lambda w: f"{d(w)}, {a(w)}, {bank(w)}"),
    ("IMUL32I", 0x2E00000000000002, D | A | IMM, lambda w: f"{d(w)}, {a(w)}, {shex(signed(imm(w)))}"),
    ("SHL", 0xC240000000000001, D | A | FIVE, lambda w: f"{d(w)}, {a(w)}, {field(w, 23, 5):#x}"),
    ("SHR.U32", 0xC140000000000001, D | A | FIVE, lambda w: f"{d(w)}, {a(w)}, {field(w, 23, 5):#x}"),
    ("SHF.R", 0xE7C0000000000002, D | A | B | C, lambda w: f"{d(w)}, {a(w)}, {b(w)}, {c(w)}"),
    ("SHF.R.W", 0xC7E0000000000001, D | A | FIVE | C, lambda w: f"{d(w)}, {a(w)}, {field(w, 23, 5):#x}, {c(w)}"),
    ("LOP32I.AND", 0x2000000000000000, D | A | IMM, lambda w: f"{d(w)}, {a(w)}, {imm(w):#x}"),
    ("LOP.OR", 0xE200100000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("LOP.XOR", 0xE200200000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("PRMT", 0xB600000000000001, D | A | 0x7FFF << 23 | C, lambda w: f"{d(w)}, {a(w)}, {field(w, 23, 15):#x}, {c(w)}"),
    ("FFMA", 0xCC00000000000002, D | A | B | C, lambda w: f"{d(w)}, {a(w)}, {b(w)}, {c(w)}"),
    ("FFMA", 0xCC10000000000002, D | A | B | C, lambda w: f"{d(w)}, {a(w)}, {b(w)}, -{c(w)}"),
    ("FADD", 0xE2C0000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("FADD", 0xE2C1000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, -{b(w)}"),
    ("FMUL", 0xE340000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("FMUL32I", 0x2000000000000002, D | A | IMM, lambda w: f"{d(w)}, {a(w)}, {number(imm(w))}"),
    ("F2F.F64.F32", 0xE540000000002C02, D | B, lambda w: f"{d(w)}, {b(w)}"),
    ("F2F.F32.F64", 0xE540000000003802, D | B, lambda w: f"{d(w)}, {b(w)}"),
    ("DADD", 0xE380000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("DADD", 0xE381000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, -{b(w)}"),
    ("DMUL", 0xE400000000000002, D | A | B, lambda w: f"{d(w)}, {a(w)}, {b(w)}"),
    ("ICMP.NE", 0xDA58000000000002, D | A | B | C, lambda w: f"{d(w)}, {a(w)}, {b(w)}, {c(w)}"),
    ("ISETP.NE.AND", 0xDB581C000000001E, A | B | P, test),
    ("ISETP.GT.U32.AND", 0xDB401C000000001E, A | B | P, test),
    ("ISETP.GE.U32.AND", 0xDB601C000000001E, A | B | P, test),
    ("LD.E", 0xC480000000000000, D | A | IMM, lambda w: f"{d(w)}, {place(w)}"),
    ("LD.E.64", 0xC580000000000000, D | A | IMM, lambda w: f"{d(w)}, {place(w)}"),
    ("LD.E.128", 0xC680000000000000, D | A | IMM, lambda w: f"{d(w)}, {place(w)}"),
    ("ST.E", 0xE480000000000000, D | A | IMM, lambda w: f"{place(w)}, {d(w)}"),
    ("ST.E.128", 0xE680000000000000, D | A | IMM, lambda w: f"{place(w)}, {d(w)}"),
    ("SHFL.BFLY", 0x78B803E780000002, D | A | FIVE, lambda w: f"PT, {d(w)}, {a(w)}, {field(w, 23, 5):#x}, 0x1f"),
    ("SHFL.IDX", 0x78BB83E100000002, D | A | B, lambda w: f"PT, {d(w)}, {a(w)}, {b(w)}, 0x1c1f"),
    ("SHFL.IDX", 0x78B803E100000002, D | A | B, lambda w: f"PT, {d(w)}, {a(w)}, {b(w)}, 0x1f"),
    ("SHFL.IDX", 0x78B803E180000002, D | A | FIVE, lambda w: f"PT, {d(w)}, {a(w)}, {field(w, 23, 5):#x}, 0x1f"),
    ("BRA", 0x120000000000003C, 0xFFFFFF << 23, None),
    ("EXIT", 0x180000000000003C, 0, lambda w: ""),
    ("NOP", 0x8580000000003C02, 0, lambda w: ""),
]


def decode(w, at):
    """The text of the word at byte `at`, or None if no form here has it."""
    for name, base, free, operands in FORMS:
        if w & ~(free | GUARD) & 0xFFFFFFFFFFFFFFFF != base:
            continue
        guard = field(w, 18, 4)
        if guard == 15 or name == "S2R" and field(w, 23, 8) not in SPECIAL:
            return None
        if operands is None:
            rest = f"{(at + 8 + signed(field(w, 23, 24), 24)):#x}"
        else:
            rest = operands(w)
        said = f"{name} {rest}".strip()
        return said if guard == 7 else f"@{'!' if guard & 8 else ''}P{'T' if guard & 7 == 7 else guard & 7} {said}"
    return None


LINE = re.compile(r"\s*/\*([0-9a-f]{4,5})\*/\s+(.*?)\s*;?\s*(?:/\* 0x([0-9a-f]{16}) \*/)?\s*$")
CONTROL = re.compile(r"\s*/\* 0x([0-9a-f]{16}) \*/\s*$")


def tidy(text):
    return re.sub(r"\s+", " ", text.strip().rstrip(";").strip())


def listing(path, only=None):
    """name -> [(address, text, word or None, hint or None)] of a listing by cuobjdump or nvdisasm."""
    out, code, hints = {}, out_of_code(), []
    for line in open(path, encoding="utf-8"):
        m = re.search(r"Function : (\S+)", line)
        if m:
            code = out.setdefault(m[1], [])
            continue
        m = CONTROL.match(line)
        if m:
            w = int(m[1], 16)
            hints = [w >> 2 + 8 * k & 0xFF for k in range(7)]
            continue
        m = LINE.match(line)
        if m:
            code.append((int(m[1], 16), tidy(m[2]), int(m[3], 16) if m[3] else None, hints.pop(0) if hints else None))
    return out if only is None else out[only]


def out_of_code():
    return []


def selftest(path):
    read = seen = 0
    kinds = set()
    for name, code in listing(path).items():
        for at, text, word, _ in code:
            seen += 1
            mine = decode(word, at)
            if mine is None:
                continue
            if mine != text:
                raise SystemExit(f"{name} {at:#x}: NVIDIA says {text!r}, this file {mine!r}")
            read += 1
            kinds.add(re.sub(r"@\S+ ", "", text).split()[0] + (" cc" if ".CC" in text else "") + (" -" if ", -R" in text else ""))
    return read, seen, sorted(kinds)


if __name__ == "__main__":
    read, seen, kinds = selftest(sys.argv[1])
    print(f"{read} of {seen} instructions read as NVIDIA does, {len(kinds)} kinds: {' '.join(kinds)}")
