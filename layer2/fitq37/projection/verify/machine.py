"""Runs GK210 code on the CPU from its text in NVIDIA's notation, one warp of 32 lanes and one block at a time.

It stops at an access outside a buffer, a wrong alignment, a register or predicate read before it was written, two
stores to one place, an exchange with a lane that has left, and lanes that part at a branch. Nothing here knows the
compiler. NVIDIA's own code for the same kernels runs on it too, with one warp a block (check.py --nvidia).
"""
import ctypes
import ctypes.util
import re
import struct

LANES = 32
M32 = 0xFFFFFFFF

_libm = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
_fmaf = _libm.fmaf
_fmaf.argtypes = [ctypes.c_float] * 3
_fmaf.restype = ctypes.c_float


class Fault(Exception):
    pass


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bits(v):
    try:
        w, = struct.unpack("<I", struct.pack("<f", v))
    except OverflowError:
        return 0x7F800000 if v > 0 else 0xFF800000
    # The card gives this NaN for every operation that has none to pass on.
    return 0x7FFFFFFF if w & 0x7FFFFFFF > 0x7F800000 else w


def s32(v):
    return v - (1 << 32) if v >> 31 else v


def bits64(v):
    return struct.unpack("<Q", struct.pack("<d", v))[0]


def real64(low, high):
    return struct.unpack("<d", struct.pack("<II", low, high))[0]


# Operands that take two registers, by their place in the text.
PAIRS = {"F2F.F64.F32": {0}, "F2F.F32.F64": {1}, "DADD": {0, 1, 2}, "DMUL": {0, 1, 2}}


class Memory:
    """Buffers at 64-bit addresses, each with its own right to be written."""

    def __init__(self):
        self.buffers = []
        self.made = []
        self.stored = set()

    def add(self, name, at, data, writable=False):
        self.buffers.append((name, at, bytearray(data), writable))
        return at

    def add_made(self, name, at, size, words):
        """A buffer too large to keep. `words(offset, count)` gives what is there. Read only."""
        self.made.append((name, at, size, words))
        return at

    def find(self, at, size, write):
        if at % size:
            raise Fault(f"address {at:#x} is not a multiple of {size}")
        for name, start, data, writable in self.buffers:
            if start <= at and at + size <= start + len(data):
                if write and not writable:
                    raise Fault(f"store to {name}")
                return data, at - start
        raise Fault(f"{'store' if write else 'load'} of {size} bytes at {at:#x} is outside every buffer")

    def load(self, at, size):
        for _, start, length, words in self.made:
            if start <= at and at + size <= start + length and at % size == 0:
                return words(at - start, size // 4)
        data, k = self.find(at, size, False)
        return struct.unpack_from(f"<{size // 4}I", data, k)

    def store(self, at, words):
        data, k = self.find(at, 4 * len(words), True)
        for n in range(len(words)):
            if at + 4 * n in self.stored:
                raise Fault(f"two stores to {at + 4 * n:#x}")
            self.stored.add(at + 4 * n)
        struct.pack_into(f"<{len(words)}I", data, k, *words)

    def words(self, name):
        for n, _, data, _ in self.buffers:
            if n == name:
                return list(struct.unpack(f"<{len(data) // 4}I", data))
        raise KeyError(name)


# Values of one lane in, one value out.
def _shift_left(x, n):
    return x << n & M32 if n < 32 else 0


def _shift_right(x, n):
    return x >> n if n < 32 else 0


def _permute(low, selector, high):
    both = high << 32 | low
    out = 0
    for k in range(4):
        out |= (both >> 8 * (selector >> 4 * k & 7) & 0xFF) << 8 * k
    return out


VALUE = {
    "MOV": lambda x: x,
    "MOV32I": lambda x: x,
    "IMUL32I": lambda x, y: x * y & M32,
    "IMUL": lambda x, y: x * y & M32,
    "IMUL.U32.U32.HI": lambda x, y: x * y >> 32,
    "SHL": _shift_left,
    "SHR.U32": _shift_right,
    "SHR": lambda x, n: s32(x) >> min(n, 31) & M32,
    "SHF.R": lambda x, n, high: (high << 32 | x) >> min(n, 32) & M32,
    "SHF.R.W": lambda x, n, high: (high << 32 | x) >> (n & 31) & M32,
    "SHF.L.W": lambda low, n, x: (x << 32 | low) << (n & 31) >> 32 & M32,
    "SHF.L": lambda low, n, x: (x << 32 | low) << min(n, 32) >> 32 & M32,
    "SHF.L.U64": lambda low, n, x: (x << 32 | low) << min(n, 63) >> 32 & M32,
    "LOP32I.AND": lambda x, y: x & y,
    "LOP32I.OR": lambda x, y: x | y,
    "LOP.AND": lambda x, y: x & y,
    "LOP.OR": lambda x, y: x | y,
    "LOP.XOR": lambda x, y: x ^ y,
    "LOP.PASS_B": lambda x, y: y,
    "PRMT": _permute,
    "FFMA": lambda x, y, z: bits(_fmaf(f32(x), f32(y), f32(z))),
    "FADD": lambda x, y: bits(f32(x) + f32(y)),
    "FMUL": lambda x, y: bits(f32(x) * f32(y)),
    "FMUL32I": lambda x, y: bits(f32(x) * f32(y)),
    "ICMP.NE": lambda x, y, z: x if z != 0 else y,
    "ICMP.EQ": lambda x, y, z: x if z == 0 else y,
    "I2F.F32.S32.RP": lambda x: bits(float(s32(x))),
    "I2F.F32.U16": lambda x: bits(float(x & 0xffff)),
    "I2I.S32.S32": lambda x: x,
    "MUFU.RCP": lambda x: bits(1.0 / f32(x)),
    "F2I.FTZ.U32.F32.TRUNC": lambda x: max(0, min(M32, int(f32(x)))),
}
FLOAT = {"FFMA", "FADD", "FMUL", "FMUL32I"}
TESTS = {"NE": lambda x, y: x != y, "EQ": lambda x, y: x == y, "GE": lambda x, y: x >= y, "GT": lambda x, y: x > y,
         "LT": lambda x, y: x < y, "LE": lambda x, y: x <= y}


class Program:
    """Instructions by address."""

    def __init__(self, code):
        self.code = []
        self.index = {}
        for at, text in code:
            m = re.match(r"(?:@(!?)P([0-6T]) )?(\S+) ?(.*)$", text)
            joins = m[3].endswith(".S")
            op = m[3][:-2] if joins else m[3]
            args = [x.strip() for x in m[4].split(",")] if m[4] else []
            self.index[at] = len(self.code)
            # A target can be the control word in front of a group.
            if at % 64 == 8:
                self.index[at - 8] = len(self.code)
            self.code.append((at, op, args, None if m[2] in (None, "T") else (int(m[2]), bool(m[1])), joins))


class Warp:
    def __init__(self, program, memory, bank, special, bank2=()):
        self.p, self.memory, self.bank, self.special, self.bank2 = program, memory, bank, special, bank2
        self.r = [[None] * 256 for _ in range(LANES)]
        self.f = [[None] * 7 + [True] for _ in range(LANES)]
        self.carry = [None] * LANES
        self.zero = [None] * LANES
        self.shared = {}
        self.steps = 0
        self.compiled = [self.compile(*x) for x in program.code]

    # --- Operands

    def get(self, lane, n):
        if n == 255:
            return 0
        v = self.r[lane][n]
        if v is None:
            raise Fault(f"R{n} is read before it is written")
        return v

    def flag(self, lane, n):
        v = self.f[lane][n]
        if v is None:
            raise Fault(f"P{n} is read before it is written")
        return v

    def operand(self, text, real):
        m = re.match(r"([-~]?)(\|?)(R\d+|RZ|c\[0x[02]\] ?\[0x[0-9a-f]+\])\|?$", text)
        if m:
            minus, size, what = m[1], m[2], m[3]
            if what[0] == "R":
                n = 255 if what == "RZ" else int(what[1:])
                value = lambda lane: self.get(lane, n)
            else:
                number, offset = (int(x, 16) for x in re.findall(r"\[(0x[0-9a-f]+)\]", what))
                bank = self.bank if number == 0 else self.bank2
                fixed = bank[offset // 4]
                if fixed is None:
                    raise Fault(f"{what} is read, which this launch doesn't set")
                value = lambda lane: fixed
            if size:
                inner = value
                value = lambda lane: abs(s32(inner(lane))) & M32
            if minus == "~":
                return lambda lane: ~value(lane) & M32
            if minus:
                return (lambda lane: value(lane) ^ 0x80000000) if real else (lambda lane: -value(lane) & M32)
            return value
        fixed = bits(float(text)) if real else int(text, 16) & M32
        return lambda lane: fixed

    # --- One instruction as a function of a lane

    def compile(self, at, op, args, guard, joins):
        return at, op, args, guard, joins, self.effect(op, args)

    def write(self, text):
        name, _, cc = text.partition(".")
        n = 255 if name == "RZ" else int(name[1:])

        def put(lane, v, carry=None):
            if n != 255:
                self.r[lane][n] = v & M32
            if cc:
                self.carry[lane] = carry
        return put

    def pair(self, text):
        m = re.fullmatch(r"(-?)R(\d+)", text)
        if not m or int(m[2]) % 2:
            raise Fault(f"{text} is no pair of registers")
        n, sign = int(m[2]), 0x80000000 if m[1] else 0
        return lambda lane: real64(self.get(lane, n), self.get(lane, n + 1) ^ sign)

    def effect(self, op, args):
        # With one warp in a block nobody has to be waited for.
        if op in ("NOP", "SSY", "BRA", "EXIT", "TEXDEPBAR", "BAR.SYNC") or op.startswith("SHFL"):
            return None
        if op in PAIRS:
            if op == "F2F.F32.F64":
                put, x = self.write(args[0]), self.pair(args[1])
                return lambda lane: put(lane, bits(x(lane)))
            self.pair(args[0])
            n = int(args[0][1:])
            low, high = self.write(f"R{n}"), self.write(f"R{n + 1}")

            def put(lane, v):
                w = bits64(v)
                low(lane, w & M32)
                high(lane, w >> 32)
            if op == "F2F.F64.F32":
                x = self.operand(args[1], True)
                return lambda lane: put(lane, f32(x(lane)))
            x, y = self.pair(args[1]), self.pair(args[2])
            return (lambda lane: put(lane, x(lane) + y(lane))) if op == "DADD" else (lambda lane: put(lane, x(lane) * y(lane)))
        if op in VALUE:
            real = op in FLOAT
            fn, put = VALUE[op], self.write(args[0])
            get = [self.operand(x, real) for x in args[1:]]
            return lambda lane: put(lane, fn(*[g(lane) for g in get]))
        if op == "S2R":
            put, name = self.write(args[0]), args[1]
            return lambda lane: put(lane, lane if name == "SR_TID.X" else self.special[name])
        if op in ("IADD", "IADD32I", "IADD.X", "IADD32I.X", "ISUB", "ISCADD"):
            put, x, y = self.write(args[0]), self.operand(args[1], False), self.operand(args[2], False)
            if op == "ISUB":
                def subtract(lane):
                    put(lane, x(lane) - y(lane), x(lane) >= y(lane))
                    if args[0].endswith(".CC"):
                        self.zero[lane] = x(lane) == y(lane)
                return subtract
            if args[1][0] == "-":
                return lambda lane: put(lane, x(lane) + y(lane), None)
            shift = int(args[3], 16) if op == "ISCADD" else 0
            # An addition of minus a number compares as well as a subtraction. NVIDIA's fq5p5 does that.
            sets = args[0].endswith(".CC")

            def add(lane):
                carry = 0
                if op.endswith(".X"):
                    if self.carry[lane] is None:
                        raise Fault("the carry is read before it is written")
                    carry = int(self.carry[lane])
                v = (x(lane) << shift & M32) + y(lane) + carry
                put(lane, v, v > M32)
                if sets:
                    self.zero[lane] = v & M32 == 0
            return add
        if op.startswith("IMAD"):
            put = self.write(args[0])
            x, y, z = (self.operand(t, False) for t in args[1:4])
            unsigned, high, extended = ".U32.U32" in op, ".HI" in op, op.endswith(".X")

            def mad(lane):
                p, q = x(lane), y(lane)
                if not unsigned:
                    p, q = s32(p), s32(q)
                part = (p * q >> 32 if high else p * q) & M32
                v = part + z(lane) + (int(self.carry[lane]) if extended else 0)
                put(lane, v, v > M32)
            return mad
        if op == "SEL":
            put, x, y = self.write(args[0]), self.operand(args[1], False), self.operand(args[2], False)
            n, no = int(args[3].lstrip("!P")), args[3][0] == "!"
            return lambda lane: put(lane, x(lane) if self.flag(lane, n) != no else y(lane))
        if op in ("IMNMX", "IMNMX.U32"):
            # The predicate behind the operands picks the smaller one if it holds. NVIDIA's code has PT there.
            if args[3] != "PT":
                raise Fault(f"{op} {args} isn't known here")
            put, x, y = self.write(args[0]), self.operand(args[1], False), self.operand(args[2], False)
            key = s32 if op == "IMNMX" else int
            return lambda lane: put(lane, min(x(lane), y(lane), key=key))
        if op.startswith("ISETP."):
            parts = op.split(".")
            compare, unsigned = TESTS[parts[1]], "U32" in parts or "X" in parts
            x, y = self.operand(args[2], False), self.operand(args[3], False)
            n = int(args[0][1:])
            if args[1] != "PT" or args[4] != "PT" or parts[-1] != "AND":
                raise Fault(f"{op} {args} isn't known here")
            extended = "X" in parts

            def check(lane):
                p, q = x(lane), y(lane)
                if extended:
                    # The upper half of a 64-bit comparison after ISUB RZ.CC or IADD32I RZ.CC of the lower words.
                    if parts[1] != "NE" or self.zero[lane] is None:
                        raise Fault("extended comparison")
                    self.f[lane][n] = p != q or not self.zero[lane]
                    return
                self.f[lane][n] = compare(p, q) if unsigned else compare(s32(p), s32(q))
            return check
        if op in ("STS.128", "LDS.128"):
            store = op[0] == "S"
            address, value = (args[0], args[1]) if store else (args[1], args[0])
            m = re.match(r"\[R(\d+)(?:\+(-?0x[0-9a-f]+))?\]$", address)
            base, offset, first = int(m[1]), int(m[2] or "0", 16), int(value[1:])

            def share(lane):
                at = self.get(lane, base) + offset
                if at % 16 or first % 4 or not 0 <= at < 512:
                    raise Fault(f"shared memory at {at:#x}")
                for k in range(4):
                    if store:
                        self.shared[at + 4 * k] = self.get(lane, first + k)
                    elif at + 4 * k in self.shared:
                        self.r[lane][first + k] = self.shared[at + 4 * k]
                    else:
                        raise Fault("shared memory is read before it is written")
            return share
        if op.startswith(("LD.E", "LDG.E", "ST.E")):
            store = op[0] == "S"
            address, value = (args[0], args[1]) if store else (args[1], args[0])
            m = re.match(r"\[R(\d+)(?:\+(-?0x[0-9a-f]+))?\]$", address)
            pair, offset = int(m[1]), int(m[2] or "0", 16)
            words = 4 if ".128" in op else 2 if ".64" in op else 1
            first = 255 if value == "RZ" else int(value[1:])
            if pair % 2 or first != 255 and first % words:
                raise Fault(f"{op} on registers that don't start a group")

            def access(lane):
                at = self.get(lane, pair) | self.get(lane, pair + 1) << 32
                at = at + offset & (1 << 64) - 1
                if store:
                    self.memory.store(at, [self.get(lane, first + k) for k in range(words)])
                elif op == "LD.E.U8":
                    data, index = self.memory.find(at, 1, False)
                    self.r[lane][first] = data[index]
                else:
                    self.r[lane][first:first + words] = self.memory.load(at, 4 * words)
            return access
        raise Fault(f"{op} isn't known here")

    def exchange(self, op, args, active):
        """All lanes read before any writes."""
        put, x = self.write(args[1]), self.operand(args[2], False)
        if op == "SHFL.BFLY":
            step = int(args[3], 16)
            source = {lane: lane ^ step for lane in active}
        elif args[4] == "0x1c1f":
            select = self.operand(args[3], False)
            if any(select(lane) > 3 for lane in active):
                raise Fault("no lane of the four has that number")
            source = {lane: lane & 28 | select(lane) for lane in active}
        else:
            select = self.operand(args[3], False)
            source = {lane: select(lane) & 31 for lane in active}
        if not set(source.values()) <= set(active):
            raise Fault("exchange with a lane that has left")
        now = {lane: x(other) for lane, other in source.items()}
        for lane, v in now.items():
            put(lane, v)

    def run(self, limit=2_000_000):
        """Until every lane has left. Lanes may leave one by one, but a branch needs them all to agree."""
        active, pc, joins = list(range(LANES)), 0, []
        while active:
            if pc >= len(self.compiled):
                raise Fault("runs off the end")
            at, op, args, guard, joining, effect = self.compiled[pc]
            self.steps += 1
            if self.steps > limit:
                raise Fault("doesn't end")
            try:
                on = active if guard is None else [k for k in active if self.flag(k, guard[0]) != guard[1]]
                pc += 1
                if op in ("BRA", "NOP") and (op == "BRA" or joining) or joining:
                    if on and len(on) != len(active):
                        raise Fault("lanes part")
                if op == "BRA":
                    if on:
                        pc = self.p.index[int(args[0], 16)]
                elif op == "EXIT":
                    active = [k for k in active if k not in on]
                elif op == "SSY":
                    joins.append(int(args[0], 16))
                elif op.startswith("SHFL"):
                    if len(on) != len(active):
                        raise Fault("exchange under a guard")
                    self.exchange(op, args, on)
                elif effect:
                    for lane in on:
                        effect(lane)
                if joining and on:
                    pc = self.p.index[joins.pop()]
            except Fault as e:
                raise Fault(f"{at:#x} {op} {', '.join(args)}: {e}") from None


def launch(program, memory, params, block=(0, 0), shape=(32, 1), bank2=()):
    """One block. `params` are the 18 words from c[0x0][0x140] on."""
    bank = [None] * 0x80
    bank[0x28 // 4], bank[0x2C // 4], bank[0x44 // 4] = shape[0], shape[1], 0
    bank[0x140 // 4:0x140 // 4 + len(params)] = params
    w = Warp(program, memory, bank, {"SR_CTAID.X": block[0], "SR_CTAID.Y": block[1], "SR_TID.Y": 0}, bank2)
    w.run()
    return w.steps
