"""The offline check of the fused kernels (build_pair of fitq37), inside box.sh, in a folder that check.sh makes.

  fused.py                     types, unit tests, and every fused kernel on the CPU interpreter
  fused.py --release           the same with an optimized compiler
  fused.py --mutants           takes out one instruction at a time, shortens one wait at a time, breaks the compiler
  fused.py --text PROGRAM      the code as cuobjdump would list it, for qlinic
  fused.py --renew TOOLS OUT   writes pairs.tsv, with what NVIDIA's nvdisasm and cuobjdump in the folder TOOLS read

A vector gets what it should if its words are those of the kernel for one vector, run with this vector alone, and those of the
compiler's CPU reference. For the recorded jobs they are also those of NVIDIA's own kernels.
"""
import collections
import concurrent.futures
import copy
import functools
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "verify"))
sys.dont_write_bytecode = True
import check as single  # ../../fitq37/projection/verify/check.py, the check of the kernels for one vector
import decode
import exact
import jobs
import machine
import nvidia
import waits
from check import attempt, body, code_of, expect, read, tool

CODES = list(jobs.WORDS)
PAIRS = ["fitq_input2"] + [f"fitq_project2_{c}" for c in CODES]
FILL = jobs.FILL
# c[0x0][0x18c] of launches that a fused kernel has to leave alone.
MARKS = [0, 1, 3, 4, 0x102, 2 << 16, 0x40000000, 0x7FFFFFFE, 0x80000002, 0xFFFFFFFE, 0xFFFFFFFF]


def one_of(name):
    """The kernel for one vector that does the same."""
    return name.replace("2", "", 1)


def format_of(name):
    """The code whose streams a kernel reads. The input kernels read none, so any will do for them."""
    return name.rpartition("_")[2] if "project" in name else "fq2"


# --- Launches

class Counting(machine.Memory):
    """Counts loads and stores by buffer."""

    def __init__(self):
        super().__init__()
        self.seen = collections.Counter()

    def find(self, at, size, write):
        data, k = super().find(at, size, write)
        self.seen[next(name for name, _, d, _ in self.buffers if d is data)] += 1
        return data, k


def run(code, name, j, parts, mark=None, cut=0, shape=(32, 1), grid=None, token=0, rows=None, inputs=None, blind=False, memory=None):
    """What a launch leaves for each vector. Words that it did not write are FILL.

    `parts` has the inputs of each vector for the input kernels, and its scratch for a projection. `mark` is
    c[0x0][0x18c], and without one it may not be read. `blind` leaves out every buffer to read from, so that any load stops the run.
    Each buffer has 4 GiB of its own, and the upper word of the address changes inside it. For what holds the vectors `cut` says
    where: 0 in the middle of the first one, 1 between them, 2 in the middle of the second one, 3 and 4 near the end of the first and
    of the second, where a scratch has the sums. With 1 the lower word of the mask's address is 0, and with 3 the upper one is.
    """
    m, top = memory or machine.Memory(), [0]

    def buffer(label, words, vectors=0, writable=False):
        data = words if isinstance(words, bytes) else jobs.pack(words)
        top[0] += jobs.GIB4
        before = len(data) // 2
        if vectors:
            each = len(data) // vectors
            last = 4 * j.inputs + 64 if label == "scratch" else each - 64
            before = [each // 2, each, each + each // 2, last, each + last][cut]
        elif label == "mask":
            before = {1: 0, 3: len(data)}.get(cut, before)
        start = top[0] - (before + 15 & ~15)
        if writable or not blind:
            m.add(label, start, data, writable)
        return start
    together = sum(parts, [])
    if "input" in name:
        out, blocks, wide = "scratch", j.inputs // 128, j.inputs + 128
        p = {"input_signs": buffer("input_signs", j.input_signs), "x": buffer("x", together, len(parts))}
    else:
        out, blocks, wide = "y", j.rows // 128, j.rows
        p = {"mask": buffer("mask", j.mask) if j.mask is not None else 0, "streams": buffer("streams", j.streams),
             "row_scales": buffer("row_scales", j.row_scales), "output_signs": buffer("output_signs", j.output_signs),
             "scratch": buffer("scratch", together, len(parts))}
    p[out] = buffer(out, [FILL] * wide * len(parts), len(parts), True)
    program = code if isinstance(code, machine.Program) else jobs.program(code)
    for b in range(blocks if grid is None else grid):
        machine.launch(program, m, arguments(p, j.rows if rows is None else rows, j.inputs if inputs is None else inputs, mark), (b, token), shape)
    words = m.words(out)
    return [words[t * wide:(t + 1) * wide] for t in range(len(parts))]


def arguments(p, rows, inputs, mark):
    """The bank from 0x140 on. An argument that the kernel has no use for leads nowhere."""
    out = []
    for key in ("streams", "row_scales", "input_signs", "output_signs", "mask", "x", "y", "scratch"):
        v = p.get(key, 0xDEAD_0000_0000)
        out += [v & 0xFFFFFFFF, v >> 32]
    return out + [rows, inputs] + ([] if mark is None else [None, mark])


def reference(name, j, part):
    """What the compiler's CPU reference gives for one vector."""
    if "project" in name:
        return jobs.oracle(single.TOOL, name, j, part)
    alone = copy.copy(j)
    alone.x = part
    return jobs.worn(jobs.oracle(single.TOOL, name, alone), j.inputs)


def right(name, j, parts, cut=0):
    """Runs a fused kernel and compares what each vector gets with what it gets alone."""
    out = run(code_of(name), name, j, parts, mark=2, cut=cut)
    for t, part in enumerate(parts):
        what = f"{name} {j.rows} by {j.inputs}, vector {t}"
        expect(f"{what} and the reference", out[t] == reference(one_of(name), j, part))
        expect(f"{what} and {one_of(name)}", out[t] == run(code_of(one_of(name)), one_of(name), j, [part])[0])
    return out


def both(j, xs, cut=0):
    """The two launches of a projection of two vectors."""
    scratch = right("fitq_input2", j, xs, cut)
    return scratch, right(f"fitq_project2_{j.code}", j, scratch, cut)


def second(j, spread=0):
    """Inputs for another vector."""
    return jobs.Job("fq1p5", 128, j.inputs, "second", spread=spread).x


# --- What a vector gets

def like_nvidia(key):
    """The jobs that NVIDIA's kernels did on the same interpreter, as the first vector and as the second."""
    j, (rotated, projected) = nvidia.job(key), single.recorded()[key]
    # Each code has five of these jobs, so every buffer is cut in all five places. The one with enough inputs for sums on both sides
    # of a cut among them gets 3 and 4, and one with a mask gets 1 and 3.
    cut, other = ((0, 1), (1, 3), (2, 0), (3, 4), (4, 2))[nvidia.JOBS.index(key) % 5]
    xs = [j.x, second(j, key[4])]
    scratch, y = both(j, xs, cut)
    expect("fitq_input2 and NVIDIA's", nvidia.digest(scratch[0]) == rotated)
    expect(f"fitq_project2_{j.code} and NVIDIA's", nvidia.digest(y[0]) == projected)
    # The other way round nobody may notice a difference.
    name = f"fitq_project2_{j.code}"
    turned = run(code_of("fitq_input2"), "fitq_input2", j, xs[::-1], mark=2, cut=other)
    expect("fitq_input2, other way round", turned == scratch[::-1])
    expect(f"{name}, other way round", run(code_of(name), name, j, turned, mark=2, cut=other) == y[::-1])


def like_fractions(code):
    """Against numbers without rounding."""
    j = jobs.Job(code, 128, 128, "exact")
    xs = [j.x, second(j)]
    _, y = both(j, xs)
    for t in 0, 1:
        j.x = xs[t]
        far = exact.distance(y[t], exact.project(j))
        expect("fractions", far < 2e-6, f"{code}, vector {t}: {far:.2e}")


def like_vectors(code):
    """The vectors that both dies of a K80 got right with NVIDIA's kernels, next to another one."""
    m, data = single.vectors(HERE / "verify" / "vectors" / f"{code}.txt")
    first = 0
    for die in "d0", "d1":
        j = jobs.Job(code, 128, 128, 0)
        j.rows, j.inputs = int(m[f"{die}.rows"]), int(m["n_in"])
        rows = slice(first, first + j.rows)
        j.streams, j.input_signs = data[f"{die}.upload"], data["input_signs"]
        j.row_scales, j.output_signs = data["scales"][rows], data["output_signs"][first // 32:rows.stop // 32]
        j.mask = bytes(data["mask"][rows]) if m["masked"] == "1" else None
        for t in 0, 1:
            xs = [data["x"][::-1]] * 2
            xs[t] = data["x"]
            _, y = both(j, xs)
            far = single.off(y[t], data[f"{die}.y"])
            expect("vectors", far < 5e-6, f"{code} {die} as vector {t}: {far:.2e}")
        first += j.rows


def odd_numbers(code):
    """Zeros of both signs, subnormals and the ends of the range where nothing overflows, a different kind for each vector."""
    j = jobs.Job(code, 128, 128, "odd")
    odd = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x4D800000, 0xCD800000]
    mixed = [odd[n * 5 % 8] for n in range(128)]
    small = [[0, 0x80000000, 1, 0x3F800000, 0xBF800000, 0x00800000, 0x49800000][n % 7] for n in range(128)]
    zero, minus, least = [0] * 128, [0x80000000] * 128, [1] * 128
    for scales, xs in ((small, [mixed, j.x]), (small, [zero, mixed[::-1]]), ([0x71800000] * 128, [zero, minus]), ([0x71800000] * 128, [least, zero])):
        j.row_scales = scales
        both(j, xs)


def flat_streams(code):
    """Streams of nothing but zeros, which make every level 0, and of nothing but ones, with a mask and without."""
    for word in 0, 0xFFFFFFFF:
        for mask in True, False:
            j = jobs.Job(code, 128, 128, "flat", mask=mask)
            j.streams = [word] * len(j.streams)
            both(j, [j.x, second(j)])


def apart(code):
    """Nothing of one vector reaches the other, whatever it is."""
    j, name = jobs.Job(code, 256, 256, "apart"), f"fitq_project2_{code}"
    xs = [j.x, second(j)]
    scratch, y = both(j, xs)
    for bad in 0x7FC00000, 0x7F800000, 0xFF800000, 0x7F7FFFFF:
        for t in 0, 1:
            spoiled = [[bad] * j.inputs] * 2
            spoiled[t] = xs[t]
            expect("fitq_input2 mixes vectors", run(code_of("fitq_input2"), "fitq_input2", j, spoiled, mark=2)[t] == scratch[t], f"{bad:#x} {t}")
            spoiled = [[bad] * (j.inputs + 128)] * 2
            spoiled[t] = scratch[t]
            expect(f"{name} mixes vectors", run(code_of(name), name, j, spoiled, mark=2)[t] == y[t], f"{bad:#x} {t}")


def most_inputs():
    j = jobs.Job("fq1p5", 128, 16384, "most")
    right("fitq_input2", j, [j.x, second(j)], 1)


def largest(code, rows, inputs):
    """The last block of the largest matrix, against the reference on a matrix of these 128 rows alone. The other rows hold something else."""
    j, name = jobs.Job(code, 128, inputs, "large"), f"fitq_project2_{code}"
    parts = [reference("fitq_input", j, x) for x in (j.x, second(j))]
    size, tiles, before, m = 4 * jobs.WORDS[code], rows // 16, rows - 128, machine.Memory()

    def streams(offset, count):
        tile, rest = divmod(offset, size)
        group, t = divmod(tile, tiles)
        if t < tiles - 8:
            raise machine.Fault("reads the streams of other rows")
        at = (8 * group + t - (tiles - 8)) * jobs.WORDS[code] + rest // 4
        return j.streams[at:at + count]
    p = {"streams": m.add_made("streams", jobs.GIB4 - 256, inputs // 16 * tiles * size, streams)}
    at = 1 << 40
    for key, data in (("row_scales", jobs.pack([FILL] * before + j.row_scales)), ("mask", bytes([1]) * before + j.mask),
                      ("output_signs", jobs.pack([0xFFFFFFFF] * (before // 32) + j.output_signs)), ("scratch", jobs.pack(parts[0] + parts[1]))):
        p[key] = m.add(key, at, data)
        at += jobs.GIB4
    # The upper word of the address changes in the middle of what the second vector gets.
    p["y"] = m.add("y", at - 4 * (2 * rows - 64), jobs.pack([FILL] * 2 * rows), True)
    machine.launch(jobs.program(code_of(name)), m, arguments(p, rows, inputs, 2), (rows // 128 - 1, 0))
    y = m.words("y")
    for t, part in enumerate(parts):
        mine = y[t * rows:(t + 1) * rows]
        expect(f"{name} {rows} by {inputs}, vector {t}", mine[-128:] == reference(one_of(name), j, part) and set(mine[:-128]) == {FILL})


def leaves_wrong_launches(name, code=None):
    """No load and no store, whatever is wrong with the launch."""
    program, j = jobs.program(code or code_of(name)), jobs.Job(format_of(name), 256, 256, "wrong")
    parts = [[0] * (j.inputs if "input" in name else j.inputs + 128)] * 2
    for case in [dict(mark=2, **c) for c in single.REFUSED] + [dict(mark=m) for m in MARKS]:
        out = run(program, name, j, parts, blind=True, **case)
        expect("wrong launch", set(sum(out, [])) == {FILL}, f"{name} {case}")
    # Blocks 2 and 3 of a grid that is too long. The first two do their work.
    out = run(program, name, j, parts, mark=2)
    expect("long grid", out == run(program, name, j, parts, mark=2, grid=4) and all(set(y) != {FILL} for y in out), name)


def does_the_first(name):
    """A kernel for one vector that is launched with the buffers of two does the first and leaves the rest."""
    j, one = jobs.Job(format_of(name), 256, 256, "first"), one_of(name)
    parts = [j.x, second(j)] if "input" in name else [reference("fitq_input", j, x) for x in (j.x, second(j))]
    done, rest = run(code_of(one), one, j, parts, mark=2)
    expect("one vector of two", done == reference(one, j, parts[0]) and set(rest) == {FILL}, one)


# --- What makes them fused, and what the files say

def without_guard(text):
    return decode.re.sub(r"^@!?P\S ", "", text)


def loops(code):
    """The instructions of each loop, without the scheduler's idle ones."""
    code, out = body(code), []
    for n, (at, text, _) in enumerate(code):
        if without_guard(text).startswith("BRA "):
            top = int(text.split()[-1], 16)
            expect("loop", top < at)
            out.append([t for a, t, _ in code[:n + 1] if a >= top and t != "MOV RZ, RZ"])
    return out


def reads_no_bank_twice(name):
    """The banks of the register file hold n % 8 in {0, 2}, {1, 3}, {4, 6} and {5, 7}. Two reads of one bank come one after the other."""
    for loop in loops(code_of(name)):
        for text in loop:
            _, reads, _, _ = waits.touched(text)
            numbers = [int(r[1:]) for r in reads if r[0] == "R"]
            expect("register banks", len({(n % 2, n % 8 // 4) for n in numbers}) == len(numbers), f"{name}: {text}")


def shares_the_weights(name):
    """Weights, scales, signs and mask are loaded as often as for one vector, and one loop unpacks them once."""
    one, two = ([collections.Counter(without_guard(t).split()[0] for t in loop) for loop in loops(code_of(n))] for n in (one_of(name), name))
    if "input" in name:
        expect("loop", not one and not two)
    else:
        # 64 more products, four more loads of inputs and one more pointer to them.
        more = collections.Counter({"FFMA": 64, "LD.E.128": 4, "IADD32I": 1, "IADD.X": 1})
        expect("loop", len(one) == len(two) == 1 and two[0] == one[0] + more and one[0]["FFMA"] == 64, f"{name}: {two} for {one}")
    j = jobs.Job(format_of(name), 256, 256, "loads")
    part = j.x if "input" in name else reference("fitq_input", j, j.x)
    counts = []
    for n, vectors in (one_of(name), 1), (name, 2):
        memory = Counting()
        run(code_of(n), n, j, [part] * vectors, mark=2 if vectors == 2 else None, memory=memory)
        counts.append(memory.seen)
    own = {"x", "y", "scratch"}
    expect("loads", counts[1] == {key: v * (2 if key in own else 1) for key, v in counts[0].items()}, f"{name}: {counts}")
    expect("loads", counts[0]["input_signs" if "input" in name else "streams"] > 0)


def registers(code):
    """The highest one plus one. The text names the first of a group: two for an address, up to four for what goes to memory or comes from there."""
    out = 0
    for _, text, _ in body(code):
        op, _, rest = without_guard(text).partition(" ")
        for address, n in decode.re.findall(r"(\[?)R(\d+)", rest):
            out = max(out, int(n) + (2 if address else {"128": 4, "64": 2}.get(op.rpartition(".")[2], 1)))
    return out


def check_image(names, image):
    """What a loader has to know of the fused kernels. verify/check.py goes through the rest of such a file."""
    headers, = struct.unpack_from("<Q", image, 0x28)
    count, own = struct.unpack_from("<HH", image, 0x3C)
    raw = [struct.unpack_from("<IIQQQQIIQQ", image, headers + 64 * n) for n in range(count)]

    def string(table, at):
        start = raw[table][4] + at
        return image[start:image.index(0, start)].decode()
    sections = {string(own, s[0]): (n, s[7], image[s[4]:s[4] + s[5]]) for n, s in enumerate(raw)}
    symbols = {string(2, struct.unpack_from("<I", sections[".symtab"][2], at)[0]): at // 24 for at in range(0, len(sections[".symtab"][2]), 24)}
    expect("image", sum(s.startswith(".text.") for s in sections) == len(names))
    facts = jobs.unpack(sections[".nv.info"][2])
    for name in names:
        code = code_of(name)
        number, info, text = sections[f".text.{name}"]
        expect("image", text == code and info >> 24 == registers(code) and info & 0xFFFFFF == symbols[name], name)
        expect("image", [0x82F04, symbols[name], registers(code)] in [facts[n:n + 3] for n in range(0, len(facts), 3)], name)
        # Eight pointers, rows, inputs, a word that nobody reads and the number of vectors.
        wide = 0x50 if name in PAIRS else 0x48
        expect("image", sections[f".nv.constant0.{name}"][1:] == (number, bytes(0x140 + wide)), name)
        params = [(0xC1704, 0, n | (8 * n if n < 8 else 0x20 + 4 * n) << 16, 0x21F000 if n < 8 else 0x11F000) for n in range((wide - 0x20) // 4 - 1, -1, -1)]
        exits = [at for at, t, _ in body(code) if t.endswith("EXIT")]
        blocks = [at for at, t, _ in body(code) if "SR_CTAID" in t]
        want = [0x43704, 0x72, 0x80A04, symbols[f".nv.constant0.{name}"], wide << 16 | 0x140, wide << 16 | 0x1903, *sum(params, ()), 0xFF1B03,
                0x1D04 | 4 * len(blocks) << 16, *blocks, 0x1C04 | 4 * len(exits) << 16, *exits]
        expect("image", jobs.unpack(sections[f".nv.info.{name}"][2]) == want, f"launch facts of {name}")


def check_tool():
    """What the command line takes, and that a refusal leaves standard output empty."""
    expect("pairs", tool("pairs").stdout.decode().split() == PAIRS)
    expect("kernels", tool("kernels").stdout.decode().split() == jobs.KERNELS)
    for names in [[n] for n in PAIRS] + [PAIRS, PAIRS[::-1], [n for both in zip(jobs.KERNELS, PAIRS) for n in both]]:
        r = tool("cubin", *names)
        expect("cubin", r.returncode == 0 and not r.stderr)
        check_image(names, r.stdout)
    for args in (("pairs", "all"), ("code", "fitq_input3"), ("code", "fitq_input1"), ("code", "fitq_project2"), ("code", "fitq_project2_fq3"),
                 ("code", "fitq_project_2fq2"), ("code", "pairs"), ("code", *PAIRS[:2]), ("cubin", "fitq_input2", "fitq_input2"), ("cubin", "pairs"),
                 ("cubin", "all", "fitq_input2"), ("listing", "fitq_input22"), ("oracle", "fitq_input2"), ("oracle", "fitq_project2_fq4")):
        r = tool(*args)
        expect("refusal", r.returncode == 2 and not r.stdout and r.stderr, f"{args} exit {r.returncode}, {len(r.stdout)} bytes")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_digest(lines):
    """Of what a disassembler reads: address and text, a line each."""
    return digest("".join(f"{at:#x}\t{text}\n" for at, text in lines).encode())


def described(code):
    """What pairs.tsv has of a program. Its last column is what NVIDIA's disassembler read."""
    return [str(len(body(code))), str(registers(code)), digest(code), text_digest((at, text) for at, text, _ in read(code))]


def check_table():
    said = {name: rest for name, *rest in (line.rstrip("\n").split("\t") for line in open(HERE / "pairs.tsv", encoding="utf-8") if line[0] != "#")}
    expect("pairs.tsv", list(said) == PAIRS)
    for name in PAIRS:
        expect("pairs.tsv", said[name] == described(code_of(name)), f"is older than {name}. See --renew in check.sh")


def check_single():
    """The programs for one vector, as they were before there were any for two."""
    want = [line.split() for line in open(HERE / "single.sha256", encoding="utf-8")]
    expect("single.sha256", [name for _, name in want] == jobs.KERNELS + ["all"])
    for known, name in want:
        expect("one vector", digest(tool("cubin", "all").stdout if name == "all" else code_of(name)) == known, name)


# --- Planted mistakes

@functools.cache
def asked(name, case):
    """A launch for `notices`: the job, what the two vectors bring, and what each has to get."""
    # With 4224 inputs there are 33 sums, so lane 0 takes a second one. With 16384 every lane takes four.
    inputs = {"small": 128, "many": 4224, "most": 16384}.get(case, 256)
    j = jobs.Job(format_of(name), 256 if inputs <= 256 else 128, inputs, "mutant", mask=case == "small")
    parts = [j.x, second(j)]
    if case == "flat":
        # Every level is 0. A register gets a constant when there is no mask, and levels that the loop has left in it would do as well
        # if none was 0. In random streams of fq5 hardly any is.
        j.streams = [0] * len(j.streams)
    if "project" in name:
        parts = [reference("fitq_input", j, x) for x in parts]
        if case == "nothing":
            parts = [jobs.worn([0] * (inputs + 128), inputs)] * 2
            j.row_scales = [0x71800000] * j.rows  # 2^100 shows whatever is not quite 0
    return j, parts, [reference(one_of(name), j, part) for part in parts]


def notices(name, code):
    """What the checks say about this code, or None. The quick ones first."""
    def gives(case, cut):
        j, parts, want = asked(name, case)
        expect("result", run(code, name, j, parts, mark=2, cut=cut) == want, f"{case}, cut {cut}")
    said = None
    for case in [("small", 1), ("small", 3)] + [("plain", cut) for cut in range(5)]:
        said = said or attempt(lambda: gives(*case))
    said = said or attempt(lambda: leaves_wrong_launches(name, code))
    if "project" in name:
        for case in ("flat", 0), ("nothing", 1), ("many", 3), ("many", 4), ("most", 1):
            said = said or attempt(lambda: gives(*case))
    return said


@functools.cache
def unbroken(name):
    return code_of(name)


def without(name, at):
    code = unbroken(name)
    word = jobs.unpack64(code)[at // 8]
    # A register that is set to 0 may be 0 already, like the counter of a loop that has ended. So that one gets 1.0.
    clears = decode.decode(word, at).startswith("MOV R") and decode.b(word) == "RZ" and word >> 56 == 0xE4
    one = 0x74000000001FC002 | 0x3F800000 << 23 | (word >> 2 & 0xFF) << 2
    return notices(name, single.changed(code, at // 8, one if clears else single.IDLE))


# file, text, instead. Only what the second vector brought. verify/check.py has the mistakes that hurt one vector too.
BROKEN = [
    ("source", "0x100000000 - vectors", "0x100000001 - vectors"),                      # takes the launch of one vector
    ("source", "VECTORS: u64 = 0x18c", "VECTORS: u64 = 0x188"),
    ("source", "    if vectors > 1 {\n        // Buffers", "    if vectors > 2 {\n        // Buffers"),
    ("source", "let wide = if vectors > 1 { d.with(.ShlImm, s.inputs, 2) }", "let wide = if vectors > 1 { d.with(.ShlImm, s.inputs, 3) }"),
    ("source", "d.put(Inst { op: .Load128, d: v, a: d.address(X, place) })", "d.put(Inst { op: .Load128, d: v, a: d.address(X, bytes) })"),
    ("source", "d.of(.Xor, sign, x[t] + r)", "d.of(.Xor, sign, x[0] + r)"),
    ("source", "d.with(.AddImm, wide, 512)", "d.with(.AddImm, wide, 0)"),
    ("source", "a: d.address(SCRATCH, scratch[t]) })", "a: d.address(SCRATCH, scratch[0]) })"),
    ("source", "d: sum[t], a: places[t] })", "d: sum[0], a: places[t] })"),
    ("source", "apart = d.with(.AddImm, d.with(.ShlImm, s.inputs, 2), 512)", "apart = d.with(.ShlImm, s.inputs, 2)"),
    ("source", "a: inputs[t], imm: 16 * q })", "a: inputs[0], imm: 16 * q })"),
    ("source", "    for p in inputs {\n", "    for p in [inputs[0]] {\n"),
    ("source", "d: acc[t] + r, a: x[t][q] + i, b: byte, c: acc[t] + r })", "d: acc[t] + r, a: x[0][q] + i, b: byte, c: acc[t] + r })"),
    ("source", "d.put(Inst { op: .Load32, d: one, a: sums[t],", "d.put(Inst { op: .Load32, d: one, a: sums[0],"),
    ("source", "d: all[t], a: all[t], b: one,", "d: all[t], a: all[0], b: one,"),
    ("source", "a: sum[t], b: centre, c: d.with(.FMulImm, acc[t] + r, UNSCALE)", "a: sum[0], b: centre, c: d.with(.FMulImm, acc[t] + r, UNSCALE)"),
    ("source", "d.of(.Xor, sign, y[t][r])", "d.of(.Xor, sign, y[0][r])"),
    ("source", "if vectors > 1 { d.with(.ShlImm, s.rows, 2) } else { ZERO }", "if vectors > 1 { d.with(.ShlImm, s.rows, 1) } else { ZERO }"),
    ("source", "d: out[t], a: d.address(Y, rows[t]) })", "d: out[t], a: d.address(Y, rows[0]) })"),
    ("order", "{ cost += 8 * m.often }", "{ cost += 0 }"),
    ("order", "reg % 2 + reg / 4 % 2 * 2 }", "reg % 4 }"),
    ("order", "{ if x / 4 != y / 4 {", "{ if x / 4 == y / 4 {"),
    ("kernel", "    b.vectors = vectors\n", ""),
    ("kernel", "pub fn build_pair(k: Kernel) -> Built fails { Refused } { compile(k, 2)? }", "pub fn build_pair(k: Kernel) -> Built fails { Refused } { compile(k, 1)? }"),
    ("image", "for k in 0..2 { params.push((0x48 + 4 * k, 0x11f000)) }", "for k in 0..1 { params.push((0x48 + 4 * k, 0x11f000)) }"),
    ("image", "param_bytes: 0x40 + 4 * (params.len() - 8)", "param_bytes: 0x48"),
    ("main", "for k in ALL { out.push_str(\"${name_of(k, 2)}\\n\") }", "for k in ALL { out.push_str(\"${name_of(k, 1)}\\n\") }"),
]


def quick():
    """What needs no large job and no digest, on whatever compiler is built. The mistakes below are in what all codes share."""
    some = ["fq1p75", "fq2", "fq5"]
    out = [("tool and image", check_tool, ())]
    for name in ["fitq_input2"] + [f"fitq_project2_{c}" for c in some]:
        out += [(name, f, (name,)) for f in (sound, shares_the_weights, reads_no_bank_twice, leaves_wrong_launches)]
    return out + [("NVIDIA's results", like_nvidia, ((c, *job),)) for c in some for job in ((256, 256, True, 0), (128, 640, True, 40))]


def sound(name):
    code = code_of(name)
    single.check_structure(name, code)
    single.check_waits(name, code)


def broken_words():
    """One instruction at a time does nothing, and one wait at a time is short."""
    # Whoever finds fault with everything would notice every mistake below.
    single.finish(single.spread([(f"{name} unbroken", notices, (name, code_of(name))) for name in PAIRS]), "nothing wrong with the kernels before that")
    with concurrent.futures.ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        unseen = dict(zip(PAIRS, pool.map(single.shorter, PAIRS)))
        # Before a loop our compiler leaves as much as NVIDIA, but no dependency asks for it.
        single.finish([f"{name}: shorter waits at {[hex(a) for a in v]}" for name, v in unseen.items() if len(v) > int("project" in name)],
                      "short waits noticed")
        # The stack pointer is set because NVIDIA's code sets it. Nothing here has a stack.
        work = [(name, at, text) for name in PAIRS for at, text, _ in body(code_of(name)) if at != 8 and text != "MOV RZ, RZ"]
        said = list(pool.map(without, [w[0] for w in work], [w[1] for w in work], chunksize=8))
        single.finish([f"nobody misses {name} {at:#x} {text}" for (name, at, text), s in zip(work, said) if not s],
                      f"{len(work)} instructions broken one at a time, each noticed")


def broken_compiler(mistakes):
    compiler, missed = HERE / "compiler", []
    single.finish([x for x in [single.build(["--dev"])] if x] or single.spread(quick()), "nothing wrong with the compiler before that")
    for file, text, instead in mistakes:
        path = compiler / f"{file}.blood"
        kept = path.read_text()
        path.write_text(kept.replace(text, instead))
        said = single.build(["--dev"])
        # It has to be the checks that notice, not the type checker.
        expect("planted mistake", not said, f"{file} {instead}: {said}")
        said = single.spread(quick())
        path.write_text(kept)
        missed += [] if said else [f"nobody misses {file}: {instead}"]
        print(f"{file}: {instead.strip()!r}: {said[0][:160] if said else 'NOT NOTICED'}", flush=True)
    single.finish(missed, f"{len(mistakes)} planted mistakes, each noticed")


def mutants():
    # Else a text that is no longer in the compiler would only show when its turn comes.
    single.finish([f"planted mistake {file}: {text}" for file, text, _ in BROKEN if (HERE / "compiler" / f"{file}.blood").read_text().count(text) != 1],
                  f"{len(BROKEN)} mistakes to plant")
    # What takes longest comes last.
    broken_compiler(BROKEN)
    # The last mistake is still in the tool.
    single.finish([x for x in [single.build([])] if x], "built")
    broken_words()


# --- All together

def whole(release):
    for args in (["check"], ["test", "compiler/pair_tests.blood", "compiler/kernel_tests.blood", *(["--release"] if release else [])]):
        code, said = single.blood(*args)
        single.finish([f"blood {args[0]}: {said}"] if code else [], said.strip().splitlines()[-1])
    single.finish([x for x in [single.build([] if release else ["--dev"])] if x], "built")
    tasks = [("one vector", check_single, ()), ("pairs.tsv", check_table, ()), ("tool and image", check_tool, ()), ("most inputs", most_inputs, ())]
    for name in PAIRS:
        tasks += [(name, f, (name,)) for f in (sound, shares_the_weights, reads_no_bank_twice, leaves_wrong_launches, does_the_first)]
    tasks += [("NVIDIA's results", like_nvidia, (key,)) for key in nvidia.JOBS]
    for c in CODES:
        tasks += [(c, f, (c,)) for f in (like_fractions, like_vectors, odd_numbers, flat_streams, apart)] + [(c, largest, (c, 1048576, 16384))]
    sizes = ", ".join(f"{n} ({len(body(code_of(n)))} instructions, {registers(code_of(n))} registers)" for n in PAIRS)
    single.finish(single.spread(tasks), f"{len(tasks)} checks of {sizes}")


def listing(name):
    """As cuobjdump prints it."""
    code = code_of(name)
    words = jobs.unpack64(code)
    print(f"\t\tFunction : {name}")
    for at, text, _ in read(code):
        if at % 64 == 8:
            print(f"\t/* {words[at // 8 - 1]:#018x} */")
        print(f"\t/*{at:04x}*/\t{text};\t/* {words[at // 8]:#018x} */")


def renew(tools, out):
    """What NVIDIA's tools read in the bare code and in an image, which has to be what decode.py reads."""
    def says(name, *args):
        return subprocess.run([f"{tools}/{name}", *map(str, args)], capture_output=True, text=True, check=True).stdout
    image, raw, listed = HERE / "pairs.cubin", HERE / "raw.bin", HERE / "pairs.sass"
    image.write_bytes(tool("cubin", *PAIRS).stdout)
    listed.write_text(says("cuobjdump", "-sass", image))
    inside, facts = decode.listing(listed), says("cuobjdump", "-elf", image)
    expect("cuobjdump", set(inside) == set(PAIRS))
    held = [tuple(int(x, 16) for x in found) for found in decode.re.findall(r"Ordinal : (\w+)\s+Offset  : (\w+)\s+Size    : (\w+)", facts)]
    expect("cuobjdump", held == [(n, 8 * n, 8) if n < 8 else (n, 0x20 + 4 * n, 4) for n in range(11, -1, -1)] * len(PAIRS), "arguments")
    lines = []
    for name in PAIRS:
        code = code_of(name)
        raw.write_bytes(code)
        said = [(int(m[1], 16), decode.tidy(m[2])) for m in map(decode.LINE.match, says("nvdisasm", "-b", "SM37", raw).splitlines()) if m]
        expect("cuobjdump", decode.re.findall(rf"function: {name}\(\w+\)\s+register count: (\d+)", facts) == [str(registers(code))], name)
        expect("nvdisasm", said == [(at, text) for at, text, _ in read(code)], name)
        words = jobs.unpack64(code)
        expect("cuobjdump", [(at, text, word) for at, text, word, _ in inside[name]] == [(at, text, words[at // 8]) for at, text in said], name)
        expect("cuobjdump", [hint for *_, hint in inside[name]][:len(body(code))] == [hint for *_, hint in body(code)], name)
        lines.append("\t".join([name, *described(code)[:3], text_digest(said)]) + "\n")
    Path(out).write_text("# The fused kernels: instructions, registers, sha256 of the code, sha256 of what nvdisasm 11.4 reads in it, address and text a line.\n"
                         "# Made by check.sh --renew.\n" + "".join(lines), "utf-8")
    print(f"NVIDIA's nvdisasm and cuobjdump read all {len(PAIRS)} fused kernels as decode.py does")


if __name__ == "__main__":
    args = sys.argv[1:]
    code, said = single.blood("load", ".")
    if code:
        raise SystemExit(said)
    if args == ["--mutants"]:
        mutants()
    elif args in ([], ["--release"]):
        whole(bool(args))
    elif args[:1] == ["--text"] and len(args) == 2 or args[:1] == ["--renew"] and len(args) == 3:
        said = single.build(["--dev"])
        if said:
            raise SystemExit(said)
        listing(args[1]) if args[0] == "--text" else renew(*args[1:])
    else:
        raise SystemExit(__doc__)
