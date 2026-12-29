"""The offline check of the decoder kernels (decoder.blood of fitq37), inside box.sh, in a folder that check.sh makes.

  check.py              types, lint, unit tests, and the code of all five on the CPU interpreter
  check.py --release    the same with optimized tools
  check.py --mutants    takes out one instruction at a time, shortens one wait at a time, breaks the compiler
  check.py --text OP    the code as cuobjdump would list it, for qlinic and other readers of such text

An answer counts if three agree bit for bit: the code on projection/verify/machine.py, the functions that the host uses
today (decode/math.blood, through the tool) and `exact` below, which rounds fractions and shares nothing with either.
"""
import concurrent.futures
import os
import random
import re
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "verify"))
sys.dont_write_bytecode = True
import decode
import machine
import waits

TOOL = str(HERE / "decoder-math")
OPS = ["dot", "mix", "scale", "rank", "gather"]
FILL = 0x7FC0DEAD
GIB4 = 1 << 32
MOST_ROWS, MOST_WIDTH = 1 << 20, 1 << 14
IDLE = 0xE4C03C007F9C03FE


class Wrong(Exception):
    pass


def expect(what, right, more=""):
    if not right:
        raise Wrong(f"{what} {more}".rstrip())


def tool(*args, data=b""):
    return subprocess.run([TOOL, *map(str, args)], input=data, capture_output=True)


def said(*args, data=b""):
    r = tool(*args, data=data)
    expect(" ".join(map(str, args)), r.returncode == 0 and not r.stderr, r.stderr.decode(errors="replace"))
    return r.stdout


def pack(words):
    return struct.pack(f"<{len(words)}I", *words)


# --- What is right, from the definitions alone

def nearest(x):
    """The FP32 bits of a fraction that is not 0, ties to even."""
    size = abs(x)
    e = size.numerator.bit_length() - size.denominator.bit_length()
    e -= size < Fraction(2) ** e
    unit = max(e - 23, -149)
    n = round(size / Fraction(2) ** unit)
    sign = 0x80000000 if x < 0 else 0
    if n * Fraction(2) ** unit >= 1 << 128:
        return sign | 0x7F800000
    return sign | (n + (unit + 149 << 23) if unit > -149 else n)


def value(w):
    return Fraction(machine.f32(w))


def fused(a, b, c):
    """a * b + c with one rounding."""
    x = value(a) * value(b) + value(c)
    if x:
        return nearest(x)
    # Two zeros of one sign keep it, and everything else that comes to nothing is +0.
    minus = (a ^ b) >> 31
    return 0x80000000 if minus and c >> 31 and not value(c) and not value(a) * value(b) else 0


def plus(a, b):
    return fused(a, 0x3F800000, b)


def times(a, b):
    x = value(a) * value(b)
    return nearest(x) if x else (a ^ b) & 0x80000000


def exact(j):
    rows, width = j.rows, j.width
    if j.op == "dot":
        out = []
        for r in range(rows):
            lane = [0] * 8
            for i in range(width):
                lane[i % 8] = fused(j.a[r * width + i], j.b[i], lane[i % 8])
            low, high = (plus(plus(lane[n], lane[n + 4]), plus(lane[n + 1], lane[n + 5])) for n in (0, 2))
            out.append(plus(low, high))
        return out
    if j.op == "mix":
        out = [0] * width
        for r in range(rows):
            out = [fused(j.b[r], j.a[r * width + i], v) for i, v in enumerate(out)]
        return out
    if j.op == "scale":
        return [times(x, times(w, j.factor)) for x, w in zip(j.a, j.b)]
    if j.op == "gather":
        return [w for n in j.b for w in j.a[n * width:(n + 1) * width]]
    # Counted from the definition, one pair after the other.
    v = [value(plus(x, y)) for x, y in zip(j.a, j.b)]
    return [sum(q > p or q == p and k < i for k, q in enumerate(v)) for i, p in enumerate(v)]


# --- Jobs

ODD = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000, 0x3F800000, 0xBF800000, 0x1A000000, 0x9A000000, 0x4D800000]


class Job:
    """Words of A and B, and what the bank gets. `kind` is plain, wide (exponents far apart), odd (zeros and subnormals) or few
    (many equal values)."""

    def __init__(self, op, rows, width, count=0, kind="plain", seed=0):
        r = random.Random(f"{op} {rows} {width} {count} {kind} {seed}")

        def number():
            if kind == "odd":
                return r.choice(ODD)
            if kind == "few":
                return machine.bits(r.choice([-1.5, -0.5, -0.0, 0.0, 0.25, 0.5, 1.0]))
            return machine.bits(r.uniform(-4, 4) * 2.0 ** (r.randint(-55, 55) if kind == "wide" else 0))
        self.op, self.rows, self.width, self.count, self.kind = op, rows, width, count, kind
        self.a = [number() for _ in range(rows * width)]
        self.b = [r.randrange(rows) for _ in range(count)] if op == "gather" else [number() for _ in range(rows if op in ("mix", "rank") else width)]
        self.factor = number()

    def __str__(self):
        return f"{self.op} {self.rows} by {self.width}" + (f", {self.count} picked" if self.count else "") + f", {self.kind}"

    def size(self):
        return {"dot": self.rows, "mix": self.width, "scale": self.width, "rank": self.rows, "gather": self.count * self.width}[self.op]

    def host(self):
        data = pack([self.rows, self.width, self.count, self.factor] + self.a + self.b)
        out = said("oracle", self.op, data=data)
        return list(struct.unpack(f"<{len(out) // 4}I", out))


def grid_of(op, rows, width, count):
    return int(said("blocks", op, rows, width, count))


CODE = {}


def code_of(op):
    if op not in CODE:
        CODE[op] = said("code", op)
    return CODE[op]


def read(code):
    """[(address, text, cycles byte)] of a code section."""
    words = struct.unpack(f"<{len(code) // 8}Q", code)
    return [(8 * n, decode.decode(w, 8 * n), words[n & ~7] >> 2 + 8 * (n % 8 - 1) & 0xFF) for n, w in enumerate(words) if n % 8]


def body(code):
    """Without the ending, which nothing reaches."""
    code = read(code)
    return code[:1 + max(n for n, (_, text, _) in enumerate(code) if text == "EXIT")]


def program(code):
    lines = [(at, text) for at, text, _ in read(code)]
    expect("a word without a form", all(text for _, text in lines))
    return machine.Program(lines)


def bank(op, a, b, y, rows, width, factor, count):
    """The words from 0x140 on. One that the kernel has no use for is None, so that reading it stops the run."""
    def pair(v):
        return [v & 0xFFFFFFFF, v >> 32]
    return pair(a) + pair(b) + [None] * 8 + pair(y) + [None] * 2 + [rows, width, factor if op == "scale" else None, count if op == "gather" else None]


def run(code, j, grid=None, blind=False, first=0, shape=(32, 1), token=0, same=False, cut=None, **sizes):
    """What the code leaves in y. A word that it didn't write is FILL.

    Each buffer has its exact size and a multiple of 4 GiB near its middle, and no two the same lower address word. `blind` leaves out A and B, so any load stops the
    run. `same` gives one buffer for both. `cut` is the word of B at which a multiple of 4 GiB lies. `sizes` are other rows, width or count for the bank alone.
    """
    m, at = machine.Memory(), [0]

    def buffer(name, words, writable=False, there=True, align=16):
        at[0] += GIB4
        start = at[0] - (2 * len(words) + align - 1 & -align) - align * (at[0] // GIB4)
        if there:
            m.add(name, start, pack(words), writable)
        return start
    a = buffer("A", j.a, there=not blind)
    # What needs only 4 bytes of alignment gets no more.
    loose = 4 if j.op in ("mix", "rank", "gather") else 0
    b = a if same else buffer("B", j.b, there=not blind) if not loose else buffer("B", j.b, there=not blind, align=4)
    if cut is not None:
        at[0] += GIB4
        b = m.add("B", at[0] - 4 * cut, pack(j.b))
    y = buffer("y", [FILL] * j.size(), True)
    words = bank(j.op, a, b, y, sizes.get("rows", j.rows), sizes.get("width", j.width), j.factor, sizes.get("count", j.count))
    ready = code if isinstance(code, machine.Program) else program(code)
    for n in range(first, first + (grid_of(j.op, j.rows, j.width, j.count) if grid is None else grid)):
        machine.launch(ready, m, words, (n, token), shape)
    return m.words("y")


# --- Checks. Each raises Wrong or machine.Fault

def structure(op):
    code = code_of(op)
    words, text = struct.unpack(f"<{len(code) // 8}Q", code), read(code)
    expect("length", code and len(code) % 64 == 0)
    expect("a word without a form", all(t for _, t, _ in text))
    for n in range(0, len(words), 8):
        expect("control word", words[n] >> 58 == 2 and words[n] & 3 == 0, hex(8 * n))
    real = body(code)
    expect("control byte", all(0x20 <= hint < 0x40 for _, _, hint in real))
    ending = [t for _, t, _ in text[len(real):]]
    expect("ending", ending and ending[0] == f"BRA {text[len(real)][0]:#x}" and set(ending[1:]) <= {"NOP"}, str(ending))
    expect("first instruction", real[0][1] == "MOV R1, c[0x0][0x44]")
    used = 0
    for _, t, _ in real:
        used = max([used] + [int(r) + 1 for r in re.findall(r"\bR(\d+)", t)] + [int(r) + 2 for r in re.findall(r"\[R(\d+)", t)])
        for m in re.findall(r"(?:LD\.E\.128 R(\d+)|ST\.E\.128 \[[^]]*\], R(\d+))", t):
            used = max(used, int(m[0] or m[1]) + 4)
    expect("registers", int(said("registers", op)) == used <= 63, f"{op} names {used}")
    # Every store and exit at its place, and nothing that needs more than the launch gives.
    expect("shared or local memory", not any(re.search(r"\b(LDS|STS|LDL|STL|BAR|TEXDEPBAR|LDG|TEX)", t) for _, t, _ in real))


def early(code):
    """The first waits that are shorter than NVIDIA's shortest of their kind."""
    return waits.check(body(code), waits.load(HERE / "verify" / "floors.tsv"))[0]


def timing(op):
    wrong = early(code_of(op))
    expect(f"{op}: waits", not wrong, "; ".join(wrong[:3]))


def right(j, code=None, same=False, cut=None):
    """Three answers with the same bits, and every word of y written by a grid of the size that `math_blocks` gives."""
    if same:
        j.b = list(j.a)
    want = exact(j)
    got = run(code or code_of(j.op), j, same=same, cut=cut)
    if got != want:
        n = next(n for n in range(len(want)) if got[n] != want[n])
        raise Wrong(f"{j}: y[{n}] is {got[n]:#010x}, not {want[n]:#010x}")
    if code is None:
        expect("the host's functions", j.host() == want, str(j))


def one_block_less(j):
    """No grid smaller than that of `math_blocks` would do."""
    grid = grid_of(j.op, j.rows, j.width, j.count)
    expect("grid", grid == 1 or FILL in run(code_of(j.op), j, grid=grid - 1), str(j))


SHAPES = [dict(shape=s) for s in ((31, 1), (64, 1), (1, 32), (32, 2), (32, 0), (0, 1))] + [dict(token=1), dict(token=1 << 16)]
TOO_MANY = [0, MOST_ROWS + 1, 1 << 31, 0xFFFFFFFF]
WIDTHS = [0, 1, 16, 33, 48, MOST_WIDTH + 32, 1 << 31, 0xFFFFFFE0]
SIZES = {
    "dot": [dict(rows=n) for n in TOO_MANY] + [dict(width=n) for n in WIDTHS],
    "mix": [dict(rows=n) for n in TOO_MANY] + [dict(width=n) for n in WIDTHS],
    "scale": [dict(rows=n) for n in (0, 2, 33, 1 << 31, 0xFFFFFFFF)] + [dict(width=n) for n in WIDTHS],
    "rank": [dict(rows=n) for n in TOO_MANY] + [dict(width=n) for n in (0, 2, 32, 1 << 31, 0xFFFFFFFF)],
    "gather": [dict(rows=n) for n in TOO_MANY] + [dict(width=n) for n in WIDTHS] + [dict(count=n) for n in TOO_MANY],
}


def small(op, kind="plain", seed=0):
    return {"dot": Job("dot", 20, 64, kind=kind, seed=seed), "mix": Job("mix", 6, 160, kind=kind, seed=seed), "scale": Job("scale", 1, 160, kind=kind, seed=seed),
            "rank": Job("rank", 40, 1, kind=kind, seed=seed), "gather": Job("gather", 5, 160, 3, kind=kind, seed=seed)}[op]


def refusals(op, code=None):
    """Whatever is wrong with a launch, nothing is loaded and nothing stored. `math_blocks` refuses the same sizes."""
    ready, j = program(code or code_of(op)), small(op)
    grid = grid_of(op, j.rows, j.width, j.count)
    nothing = {FILL}
    for case in SHAPES + SIZES[op]:
        expect("wrong launch", set(run(ready, j, blind=True, **case)) == nothing, f"{op} {case}")
    for first in (grid, grid + 1, MOST_ROWS - 1, MOST_ROWS, 1 << 27, 1 << 28, (1 << 31) - 1):
        expect("a block behind the last", set(run(ready, j, grid=1, first=first, blind=True)) == nothing, f"{op} {first}")
    if code is None:
        for case in SIZES[op]:
            r = tool("blocks", op, case.get("rows", j.rows), case.get("width", j.width), case.get("count", j.count))
            expect("math_blocks", r.returncode == 2 and not r.stdout, f"{op} {case}")
        if op != "gather":
            expect("math_blocks", tool("blocks", op, j.rows, j.width, 1).returncode == 2, f"{op} with a count")


def bad_numbers(code=None):
    """A number that is no row leaves its own row of y alone, and no other."""
    ready = program(code or code_of("gather"))
    for bad in (4, 5, 1 << 20, 1 << 31, 0xFFFFFFFF):
        j = Job("gather", 4, 160, 3)
        j.b = [3, bad, 0]
        want = j.a[3 * 160:] + [FILL] * 160 + j.a[:160]
        expect("bad number", run(ready, j) == want, str(bad))


def far_away(op, code=None):
    """The last block of the largest launch. Only its own part of each buffer is there, at its place in more than 4 GiB."""
    ready, m = program(code or code_of(op)), machine.Memory()
    a, b, y = 5 * GIB4 - 0x40, 40 * GIB4 - 0x40, 60 * GIB4 - 0x40
    if op == "dot":
        rows, width, part = MOST_ROWS, MOST_WIDTH, 5
        j = Job("dot", part, width, seed="far")
        rows -= 11  # the last block has 5 rows
        m.add("A", a + 4 * (rows - part) * width, pack(j.a))
        m.add("B", b, pack(j.b))
        m.add("y", y + 4 * (rows - part), pack([FILL] * part), True)
        block, sizes = rows // 16, (rows, width, 0)
    elif op == "gather":
        rows, width, count = MOST_ROWS, MOST_WIDTH, MOST_ROWS
        j = Job("gather", 1, width, 1, seed="far")
        m.add("A", a + 4 * (rows - 1) * width, pack(j.a))
        m.add("B", b + 4 * (count - 1), pack([rows - 1]))
        m.add("y", y + 4 * (count - 1) * width, pack([FILL] * width), True)
        block, sizes = count - 1, (rows, width, count)
    elif op == "rank":
        # Few places of the last block, and all others to compare with.
        rows = 4096 - 9
        j = Job("rank", rows, 1, kind="few", seed="far")
        m.add("A", a, pack(j.a))
        m.add("B", b, pack(j.b))
        block, sizes = rows // 32, (rows, 1, 0)
        m.add("y", y + 128 * block, pack([FILL] * (rows - 32 * block)), True)
    else:
        rows = 1 if op == "scale" else 11
        j = Job(op, rows, MOST_WIDTH, seed="far")
        m.add("A", a, pack(j.a))
        m.add("B", b, pack(j.b))
        block, sizes = MOST_WIDTH // 128 - 1, (rows, MOST_WIDTH, 0)
        m.add("y", y + 512 * block, pack([FILL] * 128), True)
    expect("grid", block == grid_of(op, *sizes) - 1)
    machine.launch(ready, m, bank(op, a, b, y, sizes[0], sizes[1], j.factor, sizes[2]), (block, 0))
    if op == "rank":
        v = [value(plus(p, q)) for p, q in zip(j.a, j.b)]
        want = [sum(q > v[i] or q == v[i] and k < i for k, q in enumerate(v)) for i in range(32 * block, rows)]
    else:
        want = exact(j)[-128:] if op in ("mix", "scale") else exact(j)
    expect("the last block of a large launch", m.words("y") == want, op)


def multiplied():
    """`product` of decoder.blood, the only arithmetic that stands in for something else, at every width and at rows where a
    part begins, ends or is full. The addresses of the kernels show it too, but only for a few sizes."""
    rows = sorted({n + k for n in [0] + [1 << b for b in range(20)] + [3 << b for b in range(18)] + [1023 * 1024, MOST_ROWS - 1] for k in (-2, -1, 0, 1, 2)
                   if 0 <= n + k < MOST_ROWS})
    base = machine.bits(2.0 ** 23)
    for units in range(1, 513):
        factor = machine.f32(base + units) - 2.0 ** 23
        for row in rows:
            low, high = (nearest_word((machine.f32(base + part) - 2.0 ** 23) * factor + 2.0 ** 23) for part in (row & 1023, row >> 10))
            expect("product", low + (high << 10) - base & 0xFFFFFFFF == row * units, f"{row} * {units}")


def nearest_word(v):
    """An FP64 that has to be an FP32 as it is."""
    w = machine.bits(v)
    expect("product", machine.f32(w) == v, str(v))
    return w


def command_line():
    """A refusal leaves standard output empty."""
    j = small("dot")
    good = pack([j.rows, j.width, 0, 0] + j.a + j.b)
    cases = [((), b"")] + [(a, b"") for a in (("code",), ("code", "sum"), ("code", "dot", "mix"), ("registers",), ("registers", ""), ("blocks", "dot", 1, 32),
                                              ("blocks", "dot", 1, "x", 0), ("blocks", "dot", -1, 32, 0), ("blocks", "dot", 1 << 64, 32, 0), ("oracle", "dot"))]
    cases += [(("oracle", "dot"), data) for data in (good[:-1], good[:-4], good + bytes(4), good[:12], pack([0, 64, 0, 0]))]
    g = small("gather")
    cases.append((("oracle", "gather"), pack([g.rows, g.width, g.count, 0] + g.a + [0, 1, g.rows])))
    for args, data in cases:
        r = tool(*args, data=data)
        expect("refusal", r.returncode == 2 and not r.stdout and r.stderr, f"{args}: exit {r.returncode}, {len(r.stdout)} bytes")
    with open("/dev/full", "wb") as full_disk:
        r = subprocess.run([TOOL, "code", "dot"], stdout=full_disk, stderr=subprocess.PIPE)
    expect("full disk", r.returncode == 1 and r.stderr)


def jobs():
    out = []
    for kind in ("plain", "wide", "odd"):
        out += [Job("dot", r, w, kind=kind) for r, w in ((1, 32), (1, 64), (2, 96), (15, 32), (16, 128), (17, 128), (33, 64))]
        out += [Job("mix", r, w, kind=kind) for r, w in ((1, 32), (2, 128), (3, 64), (4, 160), (5, 128), (6, 96), (7, 32), (8, 288), (9, 128), (12, 32), (13, 64))]
        out += [Job("scale", 1, w, kind=kind) for w in (32, 64, 96, 128, 160, 416)]
        out += [Job("rank", r, 1, kind=kind) for r in (1, 2, 31, 32, 33, 64, 100)]
    out += [Job("rank", r, 1, kind="few", seed=s) for r in (5, 32, 63, 65, 96, 130) for s in range(3)]
    out += [Job("gather", r, w, c) for r, w, c in ((1, 32, 1), (2, 64, 3), (7, 96, 5), (3, 128, 4), (4, 160, 6), (3, 192, 2), (2, 224, 2), (5, 256, 3), (2, 288, 3), (3, 640, 2), (3, 640, 3), (2, 544, 2))]
    # The shapes of the model in ../decode: a norm of 4096, a head over 64 rows of 128, 256 experts.
    out += [Job("dot", 1, 4096), Job("dot", 64, 128), Job("mix", 64, 128), Job("scale", 1, 4096), Job("rank", 256, 1), Job("gather", 70, 128, 64)]
    return out


# --- All together

def blood(*args):
    r = subprocess.run(["blood", *args], cwd=HERE, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def attempt(f, *args, **more):
    """None, or what is wrong."""
    try:
        f(*args, **more)
        return None
    except (Wrong, machine.Fault, KeyError) as e:
        return f"{type(e).__name__}: {e}"


def call(task):
    label, f, args, more = task
    wrong = attempt(f, *args, **more)
    return wrong and f"{label}: {wrong}"


def spread(tasks):
    with concurrent.futures.ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        return [x for x in pool.map(call, tasks) if x]


def finish(wrong, passed):
    for line in wrong[:40]:
        print("WRONG", line)
    if wrong:
        raise SystemExit(f"{len(wrong)} wrong")
    print(passed, flush=True)


def build(mode=()):
    code, text = blood("build", "tool", "-o", TOOL, *mode)
    return text if code else ""


def tasks_of():
    out = [("product", multiplied, (), {}), ("command line", command_line, (), {}), ("bad numbers", bad_numbers, (), {})]
    for o in OPS:
        out += [(o, f, (o,), {}) for f in (structure, timing, refusals, far_away)] + [(o, one_block_less, (small(o),), {})]
    out += [(str(j), right, (j,), {}) for j in jobs()]
    out += [(f"{j}, grid", one_block_less, (j,), {}) for j in (Job("dot", 32, 32), Job("mix", 2, 256), Job("scale", 1, 256), Job("rank", 32, 1), Job("rank", 64, 1))]
    # The square of a norm: one buffer for both.
    out += [("A and B the same", right, (Job("dot", 1, w, kind=k),), dict(same=True)) for w, k in ((32, "odd"), (288, "wide"), (512, "plain"))]
    # The shares of Mix are few, so their pointer runs over 32 bits only where it is made to.
    return out + [(f"mix, cut at {n}", right, (Job("mix", 13, 32),), dict(cut=n)) for n in range(1, 13)]


def whole(release):
    for args in (["check"], ["lint", "compiler", "tool"], ["test", "compiler", *(["--release"] if release else [])]):
        code, text = blood(*args)
        finish([f"blood {args[0]}: {text}"] if code else [], f"{args[0]}: {(text.strip().splitlines() or ['nothing to say'])[-1]}")
    finish([x for x in [build([] if release else ["--dev"])] if x], "built")
    tasks = tasks_of()
    sizes = ", ".join(f"{o} {len(body(code_of(o)))} instructions and {said('registers', o).decode().strip()} registers" for o in OPS)
    finish(spread(tasks), f"{len(tasks)} checks of {sizes}")


def listing(op):
    """As cuobjdump prints it, which decode.py, waits.py and qlinic can read."""
    code = code_of(op)
    words = struct.unpack(f"<{len(code) // 8}Q", code)
    print(f"\t\tFunction : {op}")
    for at, text, _ in read(code):
        if at % 64 == 8:
            print(f"\t/* {words[at // 8 - 1]:#018x} */")
        print(f"\t/*{at:04x}*/\t{text};\t/* {words[at // 8]:#018x} */")


# --- Planted mistakes

def changed(code, n, word):
    return code[:8 * n] + struct.pack("<Q", word) + code[8 * n + 8:]


def notices(op, code):
    """What the checks say about this code, or None. The quick ones first."""
    tries = {
        "dot": [(20, 64), (3, 96)], "mix": [(6, 160), (8, 32), (3, 32), (1, 64), (13, 32)], "scale": [(1, 160)],
        "rank": [(40, 1), (100, 1), (32, 1)], "gather": [(5, 160, 3), (6, 32, 2), (2, 128, 2), (3, 320, 2), (3, 448, 3)],
    }[op]
    for kind in ("plain", "few", "odd"):
        for t in tries:
            wrong = attempt(right, Job(op, *t, kind=kind), code)
            if wrong:
                return wrong
    if op == "mix":
        for n in range(1, 12):
            wrong = attempt(right, Job("mix", 12, 32), code, cut=n)
            if wrong:
                return wrong
    return attempt(refusals, op, code) or (attempt(bad_numbers, code) if op == "gather" else None) or attempt(far_away, op, code)


def without(op, at):
    code = code_of(op)
    word = struct.unpack_from("<Q", code, at)[0]
    # A register that is set to 0 may be 0 already, so that one gets 1.0.
    clears = decode.decode(word, at).startswith("MOV R") and decode.b(word) == "RZ" and word >> 56 == 0xE4
    return notices(op, changed(code, at // 8, 0x74000000001FC002 | 0x3F800000 << 23 | (word >> 2 & 0xFF) << 2 if clears else IDLE))


def shorter(op):
    """Every wait of three cycles or more cut to one, one at a time. The addresses where nobody noticed."""
    code, least = body(code_of(op)), waits.load(HERE / "verify" / "floors.tsv")
    return [at for n, (at, _, hint) in enumerate(code)
            if hint >= 0x22 and not waits.check(code[:n] + [(at, code[n][1], 0x20)] + code[n + 1:], least)[0]]


# text of decoder.blood, instead. Each has to be noticed once the compiler is built again.
BROKEN = [
    ("(rows + 15) / 16", "(rows + 14) / 16"),
    ("(width + 127) / 128", "(width + 95) / 128"),
    ("(rows + 31) / 32", "rows / 32 + 1"),
    ("width <= MOST_INPUTS }", "width <= MOST_INPUTS + 32 }"),
    ("(op == .Scale && rows != 1)", "(op == .Scale && rows > 2)"),
    ("d.with(.ShrImm, block, 20)", "d.with(.ShrImm, block, 28)"),
    ("beyond(mut d, width, 14)", "beyond(mut d, width, 15)"),
    ("beyond(mut d, count, 20)", "beyond(mut d, count, 21)"),
    ("d.with(.AndImm, width, 31)", "d.with(.AndImm, width, 15)"),
    ("d.with(.AndImm, a, 1023), d.with(.ShrImm, a, 10)", "d.with(.AndImm, a, 511), d.with(.ShrImm, a, 10)"),
    ("d.with(.ShrImm, units, 25)", "d.with(.ShrImm, units, 26)"),
    ("a: high, imm: argument + 4 }", "a: ZERO, imm: argument + 4 }"),
    ("d.with(.Swap, sums + i, 1)", "d.with(.Swap, sums + i, 2)"),
    ("d.of(.FAdd, both[0], both[1]), d.of(.FAdd, both[2], both[3])", "d.of(.FAdd, both[0], both[2]), d.of(.FAdd, both[1], both[3])"),
    ("d.with(.AndImm, more, 2)", "d.with(.AndImm, more, 3)"),
    ("d: sums, a: place, when: 4, unless: true", "d: sums, a: place, when: 4"),
    ("b: d.of(.FMul, weight + i, factor)", "b: d.of(.FMul, x + i, factor)"),
    ("p: 1 })\n    let first", "p: 1 })\n    let more = last\n    let first"),
    ("d.with(.AddImm, more, 1), 7)", "d.with(.AddImm, more, 1), 9)"),
    ("d.of(.FAdd, d.of(.FAdd, a, b), ZERO)", "d.of(.FAdd, a, b)"),
    ("s.ones, s.top)", "s.top, s.top)"),
    ("either(mut d, behind, ZERO, theirs)", "theirs"),
    ("if bit == 4 { above }", "if bit == 3 { above }"),
    ("d.with(.Swap, keys[n - high], high)", "d.with(.Swap, keys[n - high], 1)"),
    ("else { bars[1 + highest(n).trailing_zeros()] }", "else { bars[0] }"),
    ("op: .TestGt, a: keys[n]", "op: .TestGe, a: keys[n]"),
]


def mutants():
    source = HERE / "compiler" / "decoder.blood"
    kept = source.read_text()
    finish([f"planted mistake: {text}" for text, _ in BROKEN if kept.count(text) != 1], f"{len(BROKEN)} mistakes to plant")
    finish([x for x in [build()] if x], "built")
    # Whoever finds fault with everything would notice every mistake below.
    finish([f"{op} unbroken: {x}" for op in OPS for x in [notices(op, code_of(op))] if x], "nothing wrong with the kernels before that")
    work = []
    for op in OPS:
        # The stack pointer is set because NVIDIA's code sets it. Nothing here has a stack.
        work += [(op, at, text) for at, text, _ in body(code_of(op)) if at != 8 and text != "MOV RZ, RZ"]
    with concurrent.futures.ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        found = list(pool.map(without, [w[0] for w in work], [w[1] for w in work], chunksize=4))
        finish([f"nobody misses {op} {at:#x} {text}" for (op, at, text), x in zip(work, found) if not x], f"{len(work)} instructions broken one at a time, each noticed")
        unseen = dict(zip(OPS, pool.map(shorter, OPS)))
    # Before a loop our compiler leaves as much as NVIDIA, but no dependency asks for it.
    finish([f"{op}: shorter waits at {[hex(a) for a in v]}" for op, v in unseen.items() if len(v) > int(op in ("dot", "mix", "rank", "gather"))], "short waits noticed")
    missed = []
    for text, instead in BROKEN:
        source.write_text(kept.replace(text, instead))
        wrong = build(["--dev"])
        expect("planted mistake", not wrong, f"{instead}: {wrong}")
        CODE.clear()
        found = spread(tasks_of())
        source.write_text(kept)
        missed += [] if found else [f"nobody misses {text!r}"]
        print(f"{instead!r}: {found[0][:150] if found else 'NOT NOTICED'}", flush=True)
    finish(missed, "every planted mistake noticed")


if __name__ == "__main__":
    args = sys.argv[1:]
    code, text = blood("load", ".")
    if code:
        raise SystemExit(text)
    if args[:1] == ["--text"] and len(args) == 2:
        wrong = build(["--dev"])
        if wrong:
            raise SystemExit(wrong)
        listing(args[1])
    elif args == ["--mutants"]:
        mutants()
    elif args in ([], ["--release"]):
        whole(bool(args))
    else:
        raise SystemExit(__doc__)
