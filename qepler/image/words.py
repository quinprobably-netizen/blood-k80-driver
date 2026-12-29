"""What a GK210 instruction word reads and writes, from its bits alone.

Written for this check and not taken from the compiler or from ../../layer2/fitq37/projection/verify/decode.py. It names
no operands, only the places that matter for timing and for the metadata of an image. `compare` holds it against
NVIDIA's text of the same words.

Bits of a word: 0-1 form, 2-9 destination, 10-17 source a, 18-20 guard and 21 its negation, 22 join, 23-30 source b,
23-36 offset of a constant in words, 37-41 its bank, 42-49 source c.
"""
import re

RZ, PT = 255, 7
MASK32 = (1 << 32) - 1


def bits(w, at, n):
    return w >> at & (1 << n) - 1


class Word:
    """kind, places read as (place, role), places written, and what an image has to say about it."""
    __slots__ = ("kind", "reads", "writes", "guard", "joins", "bank", "bank_bytes", "special", "target", "wide", "wide_regs", "offset")

    def __init__(self, kind):
        self.kind, self.reads, self.writes = kind, [], []
        self.guard = self.bank = self.special = self.target = self.offset = None
        self.joins, self.wide, self.wide_regs, self.bank_bytes = False, 1, [], 4


# kind, form, mask and value of bits 52-63, sources. a b c are registers, k is a constant in place of b. K is one in
# place of c, and then b is where c was. Bits 52-54 belong to the literal of the forms with 32 bits of it.
FORMS = [
    ("MOV", 2, 0xFFF, 0xE4C, "b"), ("MOV", 2, 0xFFF, 0x64C, "k"), ("MOV32I", 2, 0xFF8, 0x740, ""),
    ("S2R", 2, 0xFFF, 0x864, "s"),
    ("IADD32I", 1, 0xFF0, 0x400, "a"),
    ("IADD", 2, 0xFFE, 0xE08, "ab"), ("IADD", 2, 0xFFE, 0x608, "ak"), ("IADD", 1, 0xFFE, 0xC08, "a"),
    ("IMUL32I", 2, 0xFF8, 0x2E0, "a"),
    ("SHL", 1, 0xFFF, 0xC24, "a"), ("SHL", 2, 0xFFF, 0xE24, "ab"),
    ("SHR", 1, 0xFFF, 0xC14, "a"), ("SHR", 2, 0xFFF, 0xE14, "ab"),
    ("SHF.R", 2, 0xFFD, 0xE7C, "abc"), ("SHF.R", 1, 0xFFD, 0xC7C, "ac"),
    ("LOP32I", 0, 0xF88, 0x200, "a"),
    ("LOP", 2, 0xFFF, 0xE20, "ab"), ("LOP", 2, 0xFFF, 0x620, "ak"),
    ("PRMT", 1, 0xFFF, 0xB60, "ac"),
    ("FFMA", 2, 0xFFE, 0xCC0, "abc"), ("FFMA", 2, 0xFFE, 0x4C0, "akc"), ("FFMA", 2, 0xFFE, 0x8C0, "acK"),
    ("FADD", 2, 0xFFF, 0xE2C, "ab"), ("FADD", 2, 0xFFF, 0x62C, "ak"), ("FADD", 1, 0xF7F, 0xC2C, "a"),
    ("FMUL", 2, 0xFFF, 0xE34, "ab"), ("FMUL", 2, 0xFFF, 0x634, "ak"), ("FMUL", 1, 0xF7F, 0xC34, "a"),
    ("FMUL32I", 2, 0xFF0, 0x200, "a"),
    ("DADD", 2, 0xFFF, 0xE38, "ab"), ("DADD", 2, 0xFFF, 0x638, "ak"),
    ("DMUL", 2, 0xFFF, 0xE40, "ab"), ("DMUL", 2, 0xFFF, 0x640, "ak"),
    ("F2F", 2, 0xFFF, 0xE54, "b"),
    ("ICMP", 2, 0xFF8, 0xDA0, "abc"), ("ICMP", 2, 0xFF8, 0x5A0, "akc"),
    ("ISETP", 2, 0xFF8, 0xDB0, "ab"), ("ISETP", 2, 0xFF8, 0x5B0, "ak"), ("ISETP", 1, 0xFF8, 0xB30, "a"),
    ("LD", 0, 0xFF8, 0xC48, "m"), ("LD.64", 0, 0xFF8, 0xC58, "m"), ("LD.128", 0, 0xFF8, 0xC68, "m"),
    ("ST", 0, 0xFF8, 0xE48, "md"), ("ST.64", 0, 0xFF8, 0xE58, "md"), ("ST.128", 0, 0xFF8, 0xE68, "md"),
    ("SHFL", 2, 0xFFF, 0x78B, "x"),
    ("BRA", 0, 0xFF8, 0x120, ""), ("EXIT", 0, 0xFFF, 0x180, ""), ("NOP", 2, 0xFFF, 0x858, ""),
]
TABLE = {}
for _kind, _form, _mask, _value, _sources in FORMS:
    for _top in range(1 << 12):
        if _top & _mask == _value:
            if (_form, _top) in TABLE:
                raise AssertionError(f"two forms for {_top:#x}")
            TABLE[_form, _top] = _kind, _sources
CONTROL = {"BRA", "EXIT", "NOP"}


def registers(first, count):
    return [] if first == RZ else [f"R{first + k}" for k in range(count)]


def read(w, at=0):
    """The Word, or None for a form that no kernel here needs."""
    found = TABLE.get((w & 3, w >> 52))
    if found is None:
        return None
    kind, sources = found
    if kind == "F2F":
        mode = bits(w, 10, 6)
        if mode == 0x0B:
            kind = "F2F.F64.F32"
        elif mode == 0x0E:
            kind = "F2F.F32.F64"
        else:
            return None
    out = Word(kind)
    out.joins = bool(bits(w, 22, 1))
    guard = bits(w, 18, 4)
    if guard != PT:
        out.guard = guard
        if guard & 7 != PT:
            out.reads.append((f"P{guard & 7}", "guard"))
    if kind == "BRA":
        jump = bits(w, 23, 24)
        out.target = at + 8 + (jump - (1 << 24) if jump >> 23 else jump)
    if kind in CONTROL:
        # Bits 2-7 say on which condition code these act. 0xf is always, and nothing here has another.
        return out if kind == "NOP" or bits(w, 2, 4) == 15 else None
    out.wide = 4 if kind.endswith(".128") else 2 if kind.endswith(".64") or kind in ("DADD", "DMUL", "F2F.F64.F32") else 1
    src_wide = 2 if kind in ("DADD", "DMUL", "F2F.F32.F64") else 1
    if kind != "S2R":
        for role in sources:
            if role in "abc":
                reg = bits(w, {"a": 10, "b": 23, "c": 42}[role], 8)
                out.reads += [(r, "operand") for r in registers(reg, src_wide)]
                if src_wide > 1:
                    out.wide_regs.append((reg, src_wide))
            elif role in "kK":
                out.bank = bits(w, 37, 5), 4 * bits(w, 23, 14)
                out.bank_bytes = 4 * src_wide
    if "m" in sources:
        # Bit 55 is .E, an address of 64 bits in two registers.
        if not bits(w, 55, 1):
            return None
        out.offset = bits(w, 23, 32)
        out.reads += [(r, "address") for r in registers(bits(w, 10, 8), 2)]
    if kind.startswith("ST"):
        out.reads += [(r, "data") for r in registers(bits(w, 2, 8), out.wide)]
    elif kind == "ISETP":
        for at_bit in 5, 2:
            if bits(w, at_bit, 3) != PT:
                out.writes.append(f"P{bits(w, at_bit, 3)}")
        if bits(w, 42, 3) != PT:
            out.reads.append((f"P{bits(w, 42, 3)}", "operand"))
        if bits(w, 46, 1):
            out.reads.append(("CC", "carry"))
    else:
        out.writes += registers(bits(w, 2, 8), out.wide)
    if kind == "S2R":
        out.special = bits(w, 23, 8)
    if kind == "SHFL":
        out.reads.append((f"R{bits(w, 10, 8)}", "exchanged"))
        if not bits(w, 31, 1):
            out.reads += [(r, "lane") for r in registers(bits(w, 23, 8), 1)]
        if not bits(w, 32, 1):
            out.reads += [(r, "lane") for r in registers(bits(w, 42, 8), 1)]
        if bits(w, 51, 3) != PT:
            out.writes.append(f"P{bits(w, 51, 3)}")
    if kind in ("IADD", "LOP") and bits(w, 50, 1) or kind == "IADD32I" and bits(w, 55, 1):
        out.writes.append("CC")
    if kind == "IADD" and bits(w, 46, 1) or kind == "IADD32I" and bits(w, 56, 1):
        out.reads.append(("CC", "carry"))
    return out


# --- NVIDIA's text of the same word

def said(text):
    """(places read, places written) as NVIDIA's text has them, for the kinds above."""
    reads, writes = set(), set()
    m = re.match(r"@!?(P[0-6]) (.*)", text)
    if m:
        reads.add(m[1])
        text = m[2]
    op, _, rest = text.partition(" ")
    op = op.removesuffix(".S")
    args = [x.strip() for x in rest.split(",")] if rest else []
    wide = 4 if ".128" in op else 2 if ".64" in op else 1

    def group(x, n=1):
        m = re.search(r"\bR(\d+)\b", x)
        return {f"R{int(m[1]) + k}" for k in range(n)} if m else set()
    if op.startswith("LD"):
        writes, reads = group(args[0], wide), reads | group(args[1], 2)
    elif op.startswith("ST"):
        reads |= group(args[0], 2) | group(args[1], wide)
    elif "SETP" in op:
        writes = {p for p in args[:2] if p != "PT"}
        for x in args[2:]:
            reads |= group(x) | set(re.findall(r"\bP[0-6]\b", x))
    elif op.startswith("SHFL"):
        writes = group(args[1]) | ({args[0]} - {"PT"})
        for x in args[2:]:
            reads |= group(x)
    elif args and not op.startswith(("BRA", "EXIT", "NOP")):
        dst_wide = 2 if op in ("DADD", "DMUL", "F2F.F64.F32") else 1
        src_wide = 2 if op in ("DADD", "DMUL", "F2F.F32.F64") else 1
        writes = group(args[0], dst_wide) | ({"CC"} if ".CC" in args[0] else set())
        for x in args[1:]:
            reads |= group(x, src_wide)
    if re.search(r"\.X(\.|$)", op):
        reads.add("CC")
    return reads, writes


def form(w):
    """The word with every operand and guard at 0: what is left is the instruction and its modifiers. None if unknown."""
    kind, sources = TABLE.get((w & 3, w >> 52), (None, ""))
    if kind is None:
        return None
    if kind == "F2F":
        mode = bits(w, 10, 6)
        if mode not in (0x0B, 0x0E):
            return None
    blank = [(18, 4), (22, 1)]
    if kind == "BRA":
        blank.append((23, 24))
    elif kind == "ISETP":
        blank.append((5, 3))
    elif kind not in CONTROL:
        blank.append((2, 8))
    if set(sources) & set("amx"):
        blank.append((10, 8))
    if kind.endswith("32I") or "m" in sources:
        blank.append((23, 32))
    elif set(sources) & set("kK"):
        blank.append((23, 14))
    elif kind == "PRMT":
        blank.append((23, 15))
    elif set(sources) & set("bx") or kind in ("SHL", "SHR", "SHF.R"):
        blank.append((23, 8))
    if "c" in sources:
        blank.append((42, 8))
    for at, n in blank:
        w &= ~((1 << n) - 1 << at)
    return w


def compare(w, at, text):
    """What this file and NVIDIA's text disagree on, or None. Also None for a form that this file does not know."""
    mine = read(w, at)
    if mine is None:
        return None
    name = re.sub(r"^@!?P\S+ ", "", text).split()[0].removesuffix(".S")
    known = re.sub(r"\.E\b", "", name.replace("ISUB", "IADD"))
    if not known.startswith(mine.kind):
        return f"kind {mine.kind}"
    reads, writes = said(text)
    if ({p for p, _ in mine.reads}, set(mine.writes)) != (reads, writes):
        return f"reads {sorted(p for p, _ in mine.reads)} writes {sorted(mine.writes)}"
    m = re.search(r"c\[(0x[0-9a-f]+)\] ?\[(0x[0-9a-f]+)\]", text)
    if (mine.bank or None) != ((int(m[1], 16), int(m[2], 16)) if m else None):
        return f"constant {mine.bank}"
    m = re.search(r"\bBRA (0x[0-9a-f]+)", text)
    if m and mine.target != int(m[1], 16):
        return f"target {mine.target:#x}"
    return None
