"""Reads a finished K80 image strictly, and rebuilds it from one that NVIDIA's assembler made.

`Image` accounts for every byte of the file: header, sections, zero filling, the two tables. `transplant` takes an image
of NVIDIA's with the same kernel names and arguments, puts other code into it and changes only what follows from code:
its bytes, register counts, the offsets of EXITs and of reads of the block number, sizes and places. Every other byte stays
NVIDIA's. If the result is the file under test, that file differs from NVIDIA's in nothing but its code.
"""
import struct

HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
SECTION = struct.Struct("<IIQQQQIIQQ")
SYMBOL = struct.Struct("<IBBHQQ")
SEGMENT = struct.Struct("<IIQQQQQQ")
NOBITS, INFO, ACTIONS = 8, 0x70000000, 0x7000000B
IDENT = bytes.fromhex("7f454c46020101330700000000000000")
# .nv.info: how a record is laid out, and the ones that these images have.
NO_VALUE, BYTE, HALF, SIZED = 1, 2, 3, 4
FRAME, LEAST_STACK, MOST_STACK, REGISTERS = 0x11, 0x12, 0x23, 0x2F
PARAM_BANK, PARAM, PARAM_BYTES, MOST_REGISTERS, EXITS, BLOCK_READS, API = 0x0A, 0x17, 0x19, 0x1B, 0x1C, 0x1D, 0x37


class Bad(Exception):
    pass


def need(what, right):
    if not right:
        raise Bad(what)


class Section:
    __slots__ = ("name", "at", "size", "kind", "flags", "address", "link", "info", "align", "entry", "data", "name_at")


def records(data):
    """[(format, tag, value)]. A sized value is a tuple of words, a half is a number."""
    out, at = [], 0
    while at < len(data):
        need("metadata: a record is cut off", at + 4 <= len(data))
        form, tag, value = struct.unpack_from("<BBH", data, at)
        at += 4
        if form == SIZED:
            need("metadata: a record is cut off", at + value <= len(data) and value % 4 == 0)
            out.append((form, tag, struct.unpack_from(f"<{value // 4}I", data, at)))
            at += value
        else:
            need(f"metadata: format {form}", form in (NO_VALUE, BYTE, HALF))
            out.append((form, tag, value))
    return out


class Image:
    def __init__(self, data):
        self.data = data = bytes(data)
        need("header: too short", len(data) >= HEADER.size)
        (ident, kind, machine, version, entry, self.segments_at, self.sections_at, flags, own, segment_size, segments,
         section_size, count, names) = HEADER.unpack_from(data)
        need("header: not a CUDA ELF64 file of ABI 7", ident == IDENT and machine == 190)
        need("header: not an executable", kind == 2)
        need("header: toolkit version", version == 0x72)
        need("header: not for sm_37", flags == 0x250525)
        need("header: sizes", (entry, own, segment_size, section_size) == (0, 64, 56, 64) and names < count)
        need("header: tables", self.sections_at % 8 == 0 and self.segments_at == self.sections_at + 64 * count)
        need("header: the file is cut off or longer than its tables", len(data) == self.segments_at + 56 * segments)
        raw = [SECTION.unpack_from(data, self.sections_at + 64 * n) for n in range(count)]
        need("section 0", raw[0] == (0,) * 10)
        self.sections = []
        for r in raw:
            s = Section()
            s.name_at, s.kind, s.flags, s.address, s.at, s.size, s.link, s.info, s.align, s.entry = r
            need("section: outside the file", s.at + (0 if s.kind == NOBITS else s.size) <= len(data))
            need("section: address, link", s.address == 0 and s.link < count)
            need("section: alignment", s.align in (0, 1, 2, 4, 8, 16, 32, 64) and s.at % max(1, s.align) == 0)
            s.data = b"" if s.kind == NOBITS else data[s.at:s.at + s.size]
            self.sections.append(s)
        for s in self.sections:
            s.name = self.string(names, s.name_at)
        self.by_name = {s.name: s for s in self.sections}
        need("section: a name twice", len(self.by_name) == count)
        end = 64
        for s in self.sections[1:]:
            if s.kind != NOBITS:
                need(f"{s.name}: overlaps, or something unknown stands before it", s.at >= end and not any(data[end:s.at]) and s.at - end < 64)
                end = s.at + s.size
        need("sections: something unknown stands behind them", self.sections_at >= end and not any(data[end:self.sections_at]))
        self.segments = [SEGMENT.unpack_from(data, self.segments_at + 56 * n) for n in range(segments)]
        self.symbols = []
        table = self.by_name.get(".symtab")
        need("symbols: no table", table is not None and table.entry == 24 and table.size % 24 == 0)
        for n in range(table.size // 24):
            at, info, other, section, value, size = SYMBOL.unpack_from(table.data, 24 * n)
            self.symbols.append((self.string(table.link, at), info, other, section, value, size))
        need("symbols: the first global one", all((s[1] >> 4 == 0) == (n < table.info) for n, s in enumerate(self.symbols)))

    def string(self, table, at):
        d = self.sections[table].data
        need("a name outside its table", at < len(d) and b"\0" in d[at:])
        return d[at:d.index(b"\0", at)].decode("ascii")

    def index(self, name):
        need(f"no section {name}", name in self.by_name)
        return self.sections.index(self.by_name[name])

    def kernels(self):
        """Name -> Kernel in the order of the symbols, with everything that the loader is told about each checked."""
        out = {}
        shared = {}
        for form, tag, value in records(self.by_name[".nv.info"].data):
            need(f".nv.info: tag {tag:#x}", form == SIZED and len(value) == 2 and tag in (REGISTERS, MOST_STACK, LEAST_STACK, FRAME))
            need(f".nv.info: tag {tag:#x} twice for symbol {value[0]}", (value[0], tag) not in shared)
            shared[value[0], tag] = value[1]
        for number, (name, info, other, section, value, size) in enumerate(self.symbols):
            if info != 0x12:
                need(f"symbol {name}", info in (0, 3) and other == value == size == 0)
                continue
            # 0x10 marks an entry point.
            need(f"{name}: symbol", other == 0x10 and value == 0 and name not in out)
            text = self.sections[section] if section < len(self.sections) else None
            need(f"{name}: its symbol names another section", text is not None and text.name == f".text.{name}")
            need(f"{name}: size of the symbol", size == text.size and size and size % 64 == 0)
            need(f"{name}: code section", text.kind == 1 and text.flags & 0xF == 6 and text.align == 64 and text.info & 0xFFFFFF == number)
            facts = {tag: shared.pop((number, tag), None) for tag in (REGISTERS, MOST_STACK, LEAST_STACK, FRAME)}
            need(f"{name}: facts are missing", None not in facts.values())
            need(f"{name}: two register counts", facts[REGISTERS] == text.info >> 24)
            out[name] = Kernel(self, name, number, section, text, facts)
        need(".nv.info: facts of no kernel", not shared)
        need("no kernel", out)
        return out


class Kernel:
    def __init__(self, image, name, number, section, text, facts):
        self.name, self.number, self.code, self.registers = name, number, text.data, facts[REGISTERS]
        self.flags = text.flags
        self.stack = facts[MOST_STACK], facts[LEAST_STACK], facts[FRAME]
        own = image.by_name.get(f".nv.info.{name}")
        need(f"{name}: no facts about its launch", own is not None and own.info == section and own.kind == INFO)
        found, params = {}, []
        for form, tag, value in records(own.data):
            if tag == PARAM:
                params.append(value)
            else:
                need(f"{name}: tag {tag:#x} twice", tag not in found)
                found[tag] = form, value
        self.tags = [tag for _, tag, _ in records(own.data)]
        self.other = set(found) - {API, PARAM_BANK, PARAM_BYTES, MOST_REGISTERS, EXITS, BLOCK_READS}
        need(f"{name}: toolkit version", found.get(API) == (SIZED, (0x72,)))
        need(f"{name}: no EXIT", EXITS in found)
        self.exits = list(found[EXITS][1])
        self.block_reads = list(found.get(BLOCK_READS, (SIZED, ()))[1])
        need(f"{name}: most registers", found.get(MOST_REGISTERS) == (HALF, 0xFF))
        need(f"{name}: no parameter bank", PARAM_BANK in found and PARAM_BYTES in found)
        symbol, place = found[PARAM_BANK][1]
        self.param_at, self.param_bytes = place & 0xFFFF, place >> 16
        need(f"{name}: two sizes of its parameters", found[PARAM_BYTES] == (HALF, self.param_bytes))
        need(f"{name}: parameter bank", symbol < len(image.symbols) and image.symbols[symbol][0] == f".nv.constant0.{name}"
             and image.symbols[symbol][1] == 3)
        bank = image.sections[image.symbols[symbol][3]]
        need(f"{name}: parameter bank", bank.name == f".nv.constant0.{name}" and bank.info == section and bank.kind == 1
             and bank.size == self.param_at + self.param_bytes and not any(bank.data))
        # (offset, bytes) by position. Of the third word, bits 18-31 are the bytes and the rest says nothing special.
        self.params = {}
        for zero, where, what in params:
            position = where & 0xFFFF
            need(f"{name}: parameter {position}", zero == 0 and position not in self.params and what & 0x3FFFF == 0x1F000)
            self.params[position] = where >> 16, what >> 18
        need(f"{name}: positions of its parameters", sorted(self.params) == list(range(len(self.params))))
        end = 0
        for position in range(len(self.params)):
            at, size = self.params[position]
            need(f"{name}: parameter {position} overlaps or is not aligned", at >= end and size in (4, 8) and at % size == 0)
            end = at + size
        need(f"{name}: parameters do not fill their bytes", end == self.param_bytes)


def rounded(at, to):
    return (at + to - 1) // to * to


def transplant(reference, kernels):
    """`kernels` is name -> object with code, registers, exits and block_reads, for every kernel of the reference."""
    ref = Image(reference)
    old = ref.kernels()
    need("transplant: other kernels", set(old) == set(kernels))
    fresh = {}
    for name, k in kernels.items():
        fresh[f".text.{name}"] = k.code
        out = b""
        for form, tag, value in records(ref.by_name[f".nv.info.{name}"].data):
            if tag in (EXITS, BLOCK_READS):
                value = tuple(k.exits if tag == EXITS else k.block_reads)
                if not value:
                    continue
            if form == SIZED:
                out += struct.pack(f"<BBH{len(value)}I", form, tag, 4 * len(value), *value)
            else:
                out += struct.pack("<BBH", form, tag, value)
        fresh[f".nv.info.{name}"] = out
    by_number = {k.number: name for name, k in old.items()}
    shared = b""
    for form, tag, (number, value) in records(ref.by_name[".nv.info"].data):
        shared += struct.pack("<BBHII", form, tag, 8, number, kernels[by_number[number]].registers if tag == REGISTERS else value)
    fresh[".nv.info"] = shared
    symbols = bytearray(ref.by_name[".symtab"].data)
    for name, k in old.items():
        struct.pack_into("<Q", symbols, 24 * k.number + 16, len(kernels[name].code))
    fresh[".symtab"] = bytes(symbols)
    body, table = bytearray(reference[:64]), []
    for s in ref.sections:
        data = fresh.get(s.name, s.data)
        if s.kind and s.kind != NOBITS:
            body += bytes(rounded(len(body), s.align) - len(body))
        info = s.info
        if s.name.startswith(".text."):
            info = info & 0xFFFFFF | kernels[s.name[6:]].registers << 24
        size = s.size if s.kind == NOBITS else len(data)
        table.append(SECTION.pack(s.name_at, s.kind, s.flags, s.address, len(body) if s.kind else 0, size, s.link, info, s.align, s.entry))
        body += data
    body += bytes(rounded(len(body), 8) - len(body))
    struct.pack_into("<QQ", body, 32, len(body) + 64 * len(table), len(body))
    first = next(n for n, s in enumerate(ref.sections) if s.flags & 2)
    loaded = SECTION.unpack(table[first])[4]
    out = bytes(body) + b"".join(table)
    for kind, flags, at, virtual, physical, size, memory, align in ref.segments:
        if kind == 6:
            at = len(body) + 64 * len(table)
        elif size:
            at, size, memory = loaded, len(body) - loaded, len(body) - loaded
        out += SEGMENT.pack(kind, flags, at, virtual, physical, size, memory, align)
    return out


def differences(a, b, limit=5):
    """Where two images part, by section."""
    if a == b:
        return []
    x, y = Image(a), Image(b)
    out = []
    if [s.name for s in x.sections] != [s.name for s in y.sections]:
        return ["other sections"]
    for s, t in zip(x.sections, y.sections):
        for field in ("at", "size", "kind", "flags", "link", "info", "align", "entry"):
            if getattr(s, field) != getattr(t, field):
                out.append(f"{s.name}: {field} {getattr(s, field):#x} and {getattr(t, field):#x}")
        if s.data != t.data:
            n = next((n for n, (p, q) in enumerate(zip(s.data, t.data)) if p != q), min(len(s.data), len(t.data)))
            out.append(f"{s.name}: byte {n:#x}")
    return (out or ["header or segments"])[:limit]
