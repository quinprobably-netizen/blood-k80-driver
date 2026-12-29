"""The offline check of the kernels that round like the original engine (build_compat of fitq37, in compiler.patch), inside box.sh,
in a folder that check.sh makes.

  parity.py                     types, unit tests, and every such kernel against the C++ projection, bit for bit
  parity.py --release           the same with an optimized compiler, and every shape of the published model
  parity.py --mutants           takes out one instruction at a time, shortens one wait at a time, breaks the compiler
  parity.py --text PROGRAM      the code as cuobjdump would list it, for qlinic
  parity.py --renew TOOLS OUT   writes programs.tsv, with what NVIDIA's nvdisasm and cuobjdump in the folder TOOLS read

The C++ projection is reference/fitq_cpu.cpp of ../../engine/check-decode as it is, built with the flags of reference.py there.
"""
import collections
import concurrent.futures
import functools
from pathlib import Path
import random
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "verify")]
sys.dont_write_bytecode = True
import card  # ../../../qepler/emulate, the glue to the compiled interpreter
import check as single  # ../projection/verify
import decode
import fp64
import fused  # ../../engine/check-fused
import jobs
import machine
import reference as engine  # ../../engine/check-decode
import waits
from check import attempt, body, code_of, expect, read, tool
from fused import FILL

CODES = list(jobs.WORDS)
# fitq_input becomes fitq_compat_input.
ONE, TWO = ([f"fitq_compat{name[4:]}" for name in names] for names in (jobs.KERNELS, fused.PAIRS))
FLOORS = waits.load(HERE / "verify" / "floors.tsv") | fp64.load(HERE / "fp64.tsv")
# A product of the loop below this is a subnormal, and at the other end the scratch overflows.
SMALLEST, LARGEST = 2.0 ** -41, 2.0 ** 64
WORKERS = 6


def production(name):
    return "fitq" + name.removeprefix("fitq_compat")


def program_names(code, vectors, head="fitq_compat"):
    two = "2" if vectors == 2 else ""
    return f"{head}_input{two}", f"{head}_project{two}_{code}"


# --- Launches

class Large(jobs.Job):
    """Random weights and normal inputs. The streams stay bytes, because so many words would not fit in a list."""

    def __init__(self, code, rows, inputs, seed="large"):
        r = random.Random(f"{code} {rows} {inputs} {seed}")
        self.code, self.rows, self.inputs, self.mask = code, rows, inputs, None
        self.streams = r.randbytes(inputs // 16 * (rows // 16) * 4 * jobs.WORDS[code])
        self.row_scales = [machine.bits(r.uniform(0.5, 1.5) / inputs ** 0.5) for _ in range(rows)]
        self.output_signs = [r.getrandbits(32) for _ in range(rows // 32)]
        self.input_signs = [r.getrandbits(32) for _ in range(inputs // 32)]
        self.x = [machine.bits(r.gauss(0, 1)) for _ in range(inputs)]


def second(j):
    """Inputs for another vector."""
    return jobs.Job("fq1p5", 128, j.inputs, "second").x


def cpu(j, x, *way):
    """The scratch and y of the C++ code, or of one of the models in cpu.cc. Words that it leaves alone are FILL."""
    head = struct.pack("<8s3i", j.code.encode(), j.rows, j.inputs, int(j.mask is not None))
    streams = j.streams if isinstance(j.streams, bytes) else jobs.pack(j.streams)
    data = b"".join([head, jobs.pack(j.input_signs + x), streams, jobs.pack(j.row_scales + j.output_signs), j.mask or b""])
    r = subprocess.run([HERE / "cpu", *way], input=data, capture_output=True)
    expect("the C++ projection", r.returncode == 0 and len(r.stdout) == 4 * (j.inputs + 128 + j.rows), f"exit {r.returncode}")
    out = jobs.unpack(r.stdout)
    return out[:j.inputs + 128], out[j.inputs + 128:]


def blood(j, x):
    """The same from the compiler's CPU reference in this order, rotate_compat and project_compat."""
    def answer(name, *data):
        return jobs.unpack(subprocess.run([single.TOOL, "oracle", name], input=b"".join(data), capture_output=True, check=True).stdout)
    head, name = program_names(j.code, 1)
    scratch = jobs.worn(answer(head, jobs.pack([0, j.inputs, 0] + j.input_signs + x)), j.inputs)
    arrays = jobs.pack(j.streams + j.row_scales + j.output_signs), j.mask or b"", jobs.pack(scratch)
    return scratch, answer(name, jobs.pack([j.rows, j.inputs, int(j.mask is not None)]), *arrays)


def registers(code):
    """The highest one plus one, with the upper halves of pairs and all of a group."""
    return 1 + max(int(r[1:]) for _, text, _ in read(code) for places in fp64.touched(text)[1:3] for r in places if r[0] == "R")


@functools.cache
def compiled():
    return card.Code(str(HERE / "sm37.so"))


def run(name, j, parts, cut=0, code=None, slow=False):
    """What all blocks of a launch leave for each vector. `cut` is that of fused.run. The interpreter is the compiled one of
    ../../../fake, or machine.py if `slow`. Neither has code of the other."""
    code, mark = code or code_of(name), 2 if len(parts) == 2 else None
    if slow:
        return fused.run(code, name, j, parts, mark=mark, cut=cut)
    # A launch without blocks makes the buffers.
    memory = machine.Memory()
    fused.run(b"", name, j, parts, cut=cut, grid=0, memory=memory)
    places = {"mask": 0} | {label: at for label, at, _, _ in memory.buffers}
    bank = {0x28: 32, 0x2C: 1, 0x44: 0}
    bank |= {0x140 + 4 * n: w for n, w in enumerate(fused.arguments(places, j.rows, j.inputs, mark)) if w is not None}
    ready, why = compiled().decode(code, registers(code))
    if ready is None:
        raise machine.Fault(why)
    try:
        blocks = (j.inputs if "input" in name else j.rows) // 128
        steps, why, out = compiled().run(ready, bank, blocks, [(label, at, bytes(data), w) for label, at, data, w in memory.buffers], 1_000_000)
    finally:
        card.C.CDLL(None).free(card.C.c_void_p(ready.code))
    if not steps:
        raise machine.Fault(why)
    words, = ([FILL if w is None else w for w in v] for v in out.values())
    wide = len(words) // len(parts)
    return [words[t * wide:(t + 1) * wide] for t in range(len(parts))]


def differing(got, want):
    return sum(a != b for a, b in zip(got, want, strict=True))


def exact(j, xs, cut=0, slow=False):
    """The two launches of a projection of one vector or two. Every word has to be that of the C++ code, also those that nobody wrote."""
    want = [cpu(j, x) for x in xs]
    for k, (name, parts) in enumerate(zip(program_names(j.code, len(xs)), (xs, [w[0] for w in want]))):
        for t, got in enumerate(run(name, j, parts, cut, slow=slow)):
            expect(f"{name}, {j.rows} by {j.inputs}, vector {t}:", got == want[t][k], f"{differing(got, want[t][k])} words differ")
    return want


# --- What the kernels compute

def small_jobs(code, slow):
    """One vector and two, with a mask and without, with 1 to 5 and 33 sums of inputs, and with inputs from 2^-22 to 2^22."""
    for n, (rows, inputs, mask, spread) in enumerate(((128, 128, False, 0), (256, 256, True, 3), (128, 384, False, 0), (128, 512, False, 0),
                                                      (128, 640, True, 20), (128, 4224, False, 0))):
        if slow and inputs > 640:
            continue
        j = jobs.Job(code, rows, inputs, "small", mask=mask, spread=spread)
        # The upper word of an address changes inside every buffer, for two vectors in five places.
        for cut in (0, 3):
            exact(j, [j.x], cut, slow)
        for cut in [n] if slow else range(5):
            exact(j, [j.x, second(j)], cut, slow)


def rotated(j, scratch):
    """The inputs behind the signs and the first transform, as the loop multiplies them."""
    return [machine.f32(w) / 2.0 ** (64, 56, 48, 64)[i % 4] for i, w in enumerate(scratch[:j.inputs])]


def odd_numbers(code):
    """Zeros of both signs, subnormals, the ends of the range, and streams of nothing but zeros or ones."""
    j = jobs.Job(code, 128, 128, "odd")
    odd = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x4D800000, 0xCD800000]
    mixed = [odd[n * 5 % 8] for n in range(128)]
    small = [[0, 0x80000000, 1, 0x3F800000, 0xBF800000, 0x00800000, 0x49800000][n % 7] for n in range(128)]
    zero, minus = [0] * 128, [0x80000000] * 128
    for scales, xs in ((small, [mixed, j.x]), (small, [zero, mixed[::-1]]), ([0x71800000] * 128, [zero, minus]), ([0xF1800000] * 128, [minus, zero])):
        j.row_scales = scales
        exact(j, xs)
        exact(j, xs[:1])
    for word in 0, 0xFFFFFFFF:
        for mask in True, False:
            j = jobs.Job(code, 128, 256, "flat", mask=mask)
            j.streams = [word] * len(j.streams)
            exact(j, [j.x, second(j)])


def limits(code):
    """Exact while every rotated input is 0 or from 2^-41 up to 2^64 in size, and not below that."""
    j = jobs.Job(code, 128, 384, "limits")
    j.row_scales = [0x3F800000] * 128

    def scaled(power):
        return [machine.bits(machine.f32(w) * 2.0 ** power) for w in j.x]
    for power in -30, -10, 58:
        (scratch, _), = exact(j, [scaled(power)])
        sizes = [abs(v) for v in rotated(j, scratch) if v]
        expect("limits", min(sizes) >= SMALLEST and max(sizes) < LARGEST, f"{code}: {min(sizes)} to {max(sizes)}")
    said = attempt(lambda: exact(j, [scaled(-60)])) or ""
    expect("limits", said.startswith("Wrong: fitq_compat_project"), f"{code}: inputs of 2^-60 are exact after all")


def host(code):
    """The CPU reference gives the words of the kernels for all finite inputs. Those of the C++ code are the same only inside the limits."""
    for rows, inputs, mask, spread, power in ((128, 128, False, 0, 0), (256, 256, True, 3, 0), (128, 640, True, 20, 0), (256, 384, True, 0, -50),
                                              (128, 128, True, 0, -60), (128, 384, False, 10, -90)):
        j = jobs.Job(code, rows, inputs, "host", mask=mask, spread=spread)
        j.x = [machine.bits(machine.f32(w) * 2.0 ** power) for w in j.x]
        want = blood(j, j.x)
        for name, part, words in zip(program_names(code, 1), (j.x, want[0]), want):
            got, = run(name, j, [part])
            expect(f"{name} and its CPU reference", got == words, f"inputs of 2^{power}: {differing(got, words)} words differ")
        expect("the CPU reference and the C++ code", (want == cpu(j, j.x)) == (power == 0), f"{code}, inputs of 2^{power}")


def apart(code):
    """Nothing of one vector reaches the other, whatever it is."""
    j = jobs.Job(code, 256, 256, "apart")
    xs = [j.x, second(j)]
    want = exact(j, xs)
    for k, name in enumerate(program_names(code, 2)):
        good = [xs, [w[0] for w in want]][k]
        for bad in 0x7FC00000, 0x7F800000, 0xFF800000, 0x7F7FFFFF:
            for t in 0, 1:
                parts = [[bad] * len(good[0])] * 2
                parts[t] = good[t]
                expect(f"{name} mixes vectors", run(name, j, parts)[t] == want[t][k], f"{bad:#x} {t}")


def most_inputs():
    j = jobs.Job("fq1p5", 128, 16384, "most")
    exact(j, [j.x])
    exact(j, [j.x, second(j)], 1)


def added(values):
    """In FP64, one after the other, and the FP32 number next to it."""
    total = 0.0
    for v in values:
        total += v
    return machine.bits(total)


def order_of_sums():
    """The FP64 sums over inputs, where large numbers cancel and leave what the small ones between them lost on the way."""
    j = jobs.Job("fq2", 128, 4224, "sums", mask=False)
    r = random.Random("order of sums")
    j.input_signs, j.streams, j.row_scales = [0] * len(j.input_signs), [0] * len(j.streams), [0x3F800000] * 128  # every level is 0
    x = [r.uniform(-1, 1) * 2.0 ** -20 for _ in range(j.inputs)]
    for block in range(33):
        if block % 2 == 0 and block < 32:
            x[128 * block] = (1 - block % 4) * 2.0 ** 11  # its sum is large, and another block takes it off again
        else:
            x[128 * block + 2] = x[128 * block + 3] = 2.0 ** 11 * r.uniform(1, 2)
    j.x = [machine.bits(v) for v in x]
    (scratch, _), other = exact(j, [j.x, second(j)], 3)
    exact(j, [j.x])
    plain, sums = rotated(j, scratch), [machine.f32(w) for w in scratch[j.inputs:j.inputs + 33]]
    blocks = [plain[128 * b:128 * b + 128] for b in range(33)]
    expect("the sums of the C++ code", [added(b) for b in blocks] == scratch[j.inputs:j.inputs + 33])
    # Else this would be a job like any other. The orders are backwards, and lane after lane for each register of the four.
    for what, turned in (("backwards", lambda v: v[::-1]), ("by register", lambda v: v[0::4] + v[1::4] + v[2::4] + v[3::4])):
        expect("the order of the sums no longer shows", any(added(b) != added(turned(b)) for b in blocks) and added(sums) != added(turned(sums)), what)


def order_of_factors():
    """(sum * unit) * scale, and not (sum * scale) * unit or sum * (unit * scale).

    Both products are exact for most sums, and then the order makes no difference. It does for row 37 of this job, one of 6 * 2^30
    rows and scales. The other rows are 0, so every y has the size of this one.
    """
    j = jobs.Job("fq2", 128, 128, "factors 5", mask=False, spread=20)
    j.row_scales = [0x3FB0CE82 if n == 37 else 0 for n in range(128)]
    (_, y), = exact(j, [j.x])
    sizes = {w & 0x7FFFFFFF for w in y}
    expect("the order of the factors no longer shows", sizes == {0x48AD490D}, str(sizes))  # 0x48ad490c in either other order


def largest(code, vectors, rows=1048576, inputs=16384):
    """The last block of the largest matrix, against the C++ code on a matrix of these 128 rows alone. The other rows hold something else."""
    j, name = jobs.Job(code, 128, inputs, "large"), program_names(code, vectors)[1]
    want = [cpu(j, x) for x in [j.x, second(j)][:vectors]]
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
                      ("output_signs", jobs.pack([0xFFFFFFFF] * (before // 32) + j.output_signs)), ("scratch", jobs.pack(sum((w[0] for w in want), [])))):
        p[key] = m.add(key, at, data)
        at += jobs.GIB4
    p["y"] = m.add("y", at, jobs.pack([FILL] * vectors * rows), True)
    machine.launch(jobs.program(code_of(name)), m, fused.arguments(p, rows, inputs, 2 if vectors == 2 else None), (rows // 128 - 1, 0))
    y = m.words("y")
    for t in range(vectors):
        mine = y[t * rows:(t + 1) * rows]
        expect(f"{name} {rows} by {inputs}, vector {t}", mine[-128:] == want[t][1] and set(mine[:-128]) == {FILL})


def leaves_wrong_launches(name, code=None):
    """No load and no store, whatever is wrong with the launch."""
    program, j, vectors = jobs.program(code or code_of(name)), jobs.Job(fused.format_of(name), 256, 256, "wrong"), 2 if name in TWO else 1
    parts, mark = [[0] * (j.inputs if "input" in name else j.inputs + 128)] * vectors, 2 if vectors == 2 else None
    for case in [dict(mark=mark, **c) for c in single.REFUSED] + [dict(mark=m) for m in fused.MARKS if vectors == 2]:
        out = fused.run(program, name, j, parts, blind=True, **case)
        expect("wrong launch", set(sum(out, [])) == {FILL}, f"{name} {case}")
    # Blocks 2 and 3 of a grid that is too long. The first two do their work.
    out = fused.run(program, name, j, parts, mark=mark)
    expect("long grid", out == fused.run(program, name, j, parts, mark=mark, grid=4) and all(set(y) != {FILL} for y in out), name)


# --- The code itself, and what the files say

def too_soon(code):
    """What comes earlier than NVIDIA's compiler ever puts it, in the order that a launch runs."""
    wrong, _, _ = waits.check(code, FLOORS)
    apart = fp64.conversions([code[n][1:] for n in waits.path(code)])
    least = FLOORS["conversions", "apart", "any"]
    return wrong + [f"two conversions {n} cycles apart, {least} needed" for n in apart if n < least]


def sound(name):
    single.check_structure(name, code_of(name))
    wrong = too_soon(body(code_of(name)))
    expect(f"{name}: waits", not wrong, "; ".join(wrong[:3]))


def work_of_a_turn(name):
    """A turn of the loop loads and unpacks what that of the production kernel does. Only the additions are others."""
    if "input" in name:
        expect("loop", not fused.loops(code_of(name)), name)
        return
    kinds = [[collections.Counter(fused.without_guard(t).split()[0] for t in loop) for loop in fused.loops(code_of(n))] for n in (name, production(name))]
    expect("loops", [len(k) for k in kinds] == [2, 1], name)
    (mine, sums), (theirs,) = kinds
    v = 2 if name in TWO else 1
    more = collections.Counter({"FMUL": 32 * v, "FADD": 28 * v, "F2F.F64.F32": 4 * v, "DADD": 4 * v})
    less = collections.Counter({"FFMA": 32 * v})
    expect("loop", mine == theirs - less + more and theirs["FFMA"] == 64 * v and sums["DADD"] == 4 * v, f"{name}: {mine} for {theirs}")


def check_forms():
    """The two interpreters and the decoder know the same forms."""
    expect("forms", sorted(compiled().forms()) == sorted(form[:3] for form in decode.FORMS))


def described(code):
    """What programs.tsv has of a program. Its last column is what NVIDIA's disassembler read."""
    return [str(len(body(code))), str(registers(code)), fused.digest(code), fused.text_digest((at, text) for at, text, _ in read(code))]


def check_table():
    said = {name: rest for name, *rest in (line.rstrip("\n").split("\t") for line in open(HERE / "programs.tsv", encoding="utf-8") if line[0] != "#")}
    expect("programs.tsv", list(said) == ONE + TWO)
    for name in said:
        expect("programs.tsv", said[name] == described(code_of(name)), f"is older than {name}. See --renew in check.sh")


def check_tool():
    expect("compat", tool("compat").stdout.decode().split() == ONE + TWO)
    kept = fused.registers, fused.PAIRS
    fused.registers, fused.PAIRS = registers, fused.PAIRS + TWO  # for what an image says of a program
    try:
        for names in ONE + TWO, [ONE[3], TWO[3], jobs.KERNELS[3], fused.PAIRS[3]]:
            r = tool("cubin", *names)
            expect("cubin", r.returncode == 0 and not r.stderr)
            fused.check_image(names, r.stdout)
    finally:
        fused.registers, fused.PAIRS = kept
    for args in (("compat", "all"), ("code", "fitq_compat"), ("code", "fitq_compat_input3"), ("code", "fitq_compat_project_fq3"), ("code", "compat"),
                 ("cubin", "compat"), ("cubin", ONE[0], ONE[0]), ("oracle", "fitq_compat"), ("oracle", TWO[0]), ("oracle", TWO[1])):
        r = tool(*args)
        expect("refusal", r.returncode == 2 and not r.stdout and r.stderr, f"{args} exit {r.returncode}, {len(r.stdout)} bytes")


# --- The shapes of the published model

def published():
    """(rows, inputs, code) -> how many matrices have that shape, from the index of the published model."""
    codes = {words: code for code, words in jobs.WORDS.items()}
    seen = collections.Counter()
    for line in open(HERE / "layout.txt", encoding="ascii"):
        fields = line.split()
        if fields[1:2] == ["P"]:
            seen[int(fields[2]), int(fields[3]), codes[int(fields[4])]] += 1
    return seen


def shape(rows, inputs, code, matrices):
    """A line about one shape. A block of rows does not depend on the others, so 2048 stand for more."""
    j = Large(code, min(rows, 2048), inputs)
    (scratch, y), _ = exact(j, [j.x, Large("fq1p5", 128, inputs, "second").x], 1)
    exact(j, [j.x])
    names = program_names(code, 1, "fitq")
    before, = run(names[0], j, [j.x])
    now, = run(names[1], j, [before])
    # The model of today's kernels has to give their words. Then the other models can be trusted a little too.
    model = cpu(j, j.x, "today")
    expect("the model of the production kernels", (before, now) == model, f"{code} {rows} by {inputs}")
    chain, wide = (single.off(cpu(j, j.x, way)[1], y) for way in ("chain", "fp64"))
    return (f"{code}\t{rows}\t{inputs}\t{matrices}\t{single.off(now, y):.1e}\t{100 * differing(now, y) / j.rows:.0f}\t"
            f"{differing(before, scratch)} of {inputs // 128}\t{chain:.1e}\t{wide:.1e}\t0 of {3 * (inputs + 128 + j.rows)}")


def attempted(work):
    f, args = work
    try:
        return f(*args), None
    except (single.Wrong, machine.Fault, KeyError) as e:
        return None, f"{type(e).__name__}: {e}"


def shapes():
    todo = sorted(published().items(), key=lambda item: (CODES.index(item[0][2]), item[0]))
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        lines = list(pool.map(attempted, [(shape, (*key, n)) for key, n in todo]))
    single.finish([f"{key}: {why}" for (key, _), (_, why) in zip(todo, lines) if why], f"{len(todo)} shapes of {sum(n for _, n in todo)} matrices, "
                  "at most 2048 rows of each, random weights and normal inputs, against the C++ projection.")
    print("Relative L2 and share of y that differs for the production kernels, how many of their input sums differ, relative L2 of the models "
          "`chain` and `fp64` in cpu.cc, and the words of these kernels that differ, scratch and y, of one vector and of two.")
    print("code\trows\tinputs\tmatrices\tproduction\t%\tsums\tchain\tfp64\tthese kernels")
    for line, _ in lines:
        print(line)


# --- Planted mistakes

@functools.cache
def asked(name, case):
    """A launch for `notices`: the job, what each vector brings, and what it has to get."""
    inputs = {"small": 128, "three": 384, "many": 4224, "most": 16384}.get(case, 256)
    j = jobs.Job(fused.format_of(name), 256 if inputs <= 256 else 128, inputs, "mutant", mask=case == "small")
    xs = [j.x, second(j)]
    if case == "flat":  # every level is 0
        j.streams = [0] * len(j.streams)
    if case == "nothing":  # 2^100 shows whatever is not quite 0
        xs, j.row_scales = [[0] * inputs] * 2, [0x71800000] * j.rows
    xs = xs[:2 if name in TWO else 1]
    want = [cpu(j, x) for x in xs]
    return (j, xs, [w[0] for w in want]) if "input" in name else (j, [w[0] for w in want], [w[1] for w in want])


def notices(name, code):
    """What the checks say about this code, or None. The quick ones first."""
    def gives(case, cut):
        j, parts, want = asked(name, case)
        expect("result", run(name, j, parts, cut, code) == want, f"{case}, cut {cut}")
    cases = [("small", 1), ("small", 3)] + [("plain", cut) for cut in range(5)]
    if "project" in name:
        cases += [("three", 2), ("flat", 0), ("nothing", 1), ("many", 3), ("many", 4), ("most", 1)]
    for case in cases:
        said = attempt(lambda: gives(*case))
        if said:
            return said
    return attempt(lambda: leaves_wrong_launches(name, code))


@functools.cache
def unbroken(name):
    return code_of(name)


def without(name, at):
    """What the checks say with this instruction doing nothing."""
    code, n = unbroken(name), at // 8
    word = jobs.unpack64(code)[n]
    said, text = notices(name, single.changed(code, n, single.IDLE)), decode.decode(word, at)
    # A constant may be in the register already, like the 0 of a counter that has run out. So that one gets another number.
    if not said and text.startswith("MOV R"):
        said = notices(name, single.changed(code, n, 0x74000000001FC002 | 0x3F800000 << 23 | (word >> 2 & 0xFF) << 2))
    if not said and text.startswith("MOV32I"):
        said = notices(name, single.changed(code, n, word + (1 << 23)))
    return said


def halves_of_zeros(name):
    """Where the lower word of an FP64 sum is cleared. With 0 above it any number there is less than 2^-1042, and no sum keeps that."""
    code, out = body(unbroken(name)), []
    for n, (at, text, _) in enumerate(code):
        cleared = decode.re.fullmatch(r"MOV (R\d*[02468]), RZ", text)
        if cleared and "DADD" in next((t for _, t, _ in code[n + 1:] if cleared[1] in fp64.touched(t)[1]), ""):
            out.append(at)
    return out


def shorter(name):
    """Every wait of three cycles or more cut to one, one at a time. Gives the addresses where nobody noticed."""
    code = body(code_of(name))
    return [at for n, (at, text, hint) in enumerate(code) if hint >= 0x22 and not too_soon(code[:n] + [(at, text, 0x20)] + code[n + 1:])]


# file, text, instead. Only what these kernels brought. ../projection/verify/check.py and ../../engine/check-fused/fused.py have the rest.
BROKEN = [
    ("isa", "0xe381000000000002", "0xe380000000000002"),       # a - b read as a + b
    ("isa", "0x78b803e180000002", "0x78b803e100000002"),       # the number of a lane read as that of a register
    ("isa", "if is_conversion(i.op) { writes.push(CONVERTER) }", "if is_conversion(i.op) {}"),
    ("waits", "else if is_wide(op) { 11 }", "else if is_wide(op) { 9 }"),
    ("waits", "CONVERSIONS_APART: u64 = 4", "CONVERSIONS_APART: u64 = 2"),
    ("waits", "op == .DMul { 4 }", "op == .DMul { 2 }"),
    ("source", "SCALED: u64 = 0x3aa0000000000000", "SCALED: u64 = 0x3ab0000000000000"),
    ("source", "real(k.unit.to_u32()).to_f64() / scaled", "real(k.unit.to_u32()).to_f64() * scaled"),
    ("source", "let sum = if order == .Compat { in_series(mut d, v) }", "let sum = if order == .Card { in_series(mut d, v) }"),
    ("source", "for lane in 0u64..32 { for r in 0..4 { for t in 0..v.len() {", "for r in 0..4 { for lane in 0u64..32 { for t in 0..v.len() {"),
    ("source", "let one = e.sums[n - 8]", "let one = e.sums[15 - n]"),                 # other products share a sum
    ("source", "if n == 15 { d.join(total, e.series) }", "if n == 14 { d.join(total, e.series) }"),
    ("source", "weigh(mut d, 4 * q + i, x[t][q] + i,", "weigh(mut d, 4 * q + i, x[0][q] + i,"),
    ("source", "acc[2 * t + r / 2] + 2 * (r % 2)", "acc[2 * t + r / 2] + 2 * (r / 2)"),
    ("source", "d.with(.AddImm, left, 3), 2)", "d.with(.AddImm, left, 4), 2)"),           # a turn too many for 4 sums
    ("source", ".TestGt, a: left, b: numbers[n]", ".TestGe, a: left, b: numbers[n]"),
    ("source", "imm: 0xfffffffc }", "imm: 0xfffffffd }"),
    ("source", "if n == 0 { ALWAYS } else { n }", "ALWAYS"),
    ("source", "d.join(sums[t], four[t] + n,", "d.join(sums[t], four[0] + n,"),
    ("source", "d.of(.DSub, wide_sum(sums.acc, t, r), middle[t])", "d.of(.DSub, wide_sum(sums.acc, t, r), middle[0])"),
    ("source", "d.of(.DMul, d.of(.DMul, off, unit), scale)", "d.of(.DMul, d.of(.DMul, off, scale), unit)"),
    ("source", "let b = d.of(.FSub, v[0], v[1])", "let b = d.of(.FSub, v[1], v[0])"),
    ("kernel", "    b.order = order\n", ""),
    ("kernel", "compile(k, vectors, .Compat)?", "compile(k, vectors)?"),
    ("main", "${name_of(k, vectors, .Compat)}", "${name_of(k, 1, .Compat)}"),
    ("compat_oracle", "sum += one.to_f64()", "sum = (sum.to_f32() + one).to_f64()"),
    ("compat_oracle", "std.f32.fma(real(j.scratch[16 * c + 8 + n]), levels[8 + n], eight[n])",
     "real(j.scratch[16 * c + 8 + n]) * levels[8 + n] + eight[n]"),
    ("compat_oracle", "acc += sum.to_f64()", "acc = (acc.to_f32() + sum).to_f64()"),
]


def quick():
    """What needs no large job and no digest, on whatever compiler is built."""
    out = [("tool and image", check_tool, ()), ("most inputs", most_inputs, ()), ("order of sums", order_of_sums, ()), ("order of factors", order_of_factors, ())]
    for code in "fq2", "fq5":
        out += [(name, f, (name,)) for v in (1, 2) for name in program_names(code, v) for f in (sound, work_of_a_turn, leaves_wrong_launches)]
        out += [(code, small_jobs, (code, False)), (code, host, (code,))]
    return out


def broken_words():
    """One instruction at a time does nothing, and one wait at a time is short."""
    # Whoever finds fault with everything would notice every mistake below.
    single.finish(single.spread([(f"{name} unbroken", notices, (name, code_of(name))) for name in ONE + TWO]), "nothing wrong with the kernels before that")
    with concurrent.futures.ProcessPoolExecutor(WORKERS) as pool:
        unseen = dict(zip(ONE + TWO, pool.map(shorter, ONE + TWO)))
        # Three kinds are more than NVIDIA's shortest distances ask for: the wait in front of a loop, the 32 cycles in one piece behind loads
        # where there are other waits around, and the last two of the 26 cycles of an exchange. Only the projections have them.
        single.finish([f"{name}: shorter waits at {[hex(a) for a in v]}" for name, v in unseen.items() if len(v) > ("project" in name) * (5 if name in TWO else 3)],
                      f"short waits noticed, but for {sum(map(len, unseen.values()))}: " + ", ".join(f"{n} {' '.join(map(hex, v))}" for n, v in unseen.items() if v))
        # The stack pointer is set because NVIDIA's code sets it. Nothing here has a stack.
        work = [(name, at, text) for name in ONE + TWO for at, text, _ in body(code_of(name)) if at != 8 and text != "MOV RZ, RZ"]
        said = pool.map(without, [w[0] for w in work], [w[1] for w in work], chunksize=16)
        missed = [w for w, s in zip(work, said) if not s]
        halves = {name: halves_of_zeros(name) for name in ONE + TWO}
        expect("sums", all(len(v) == (5 if "project" in n else 1) * (2 if n in TWO else 1) for n, v in halves.items()), str(halves))
        harmful = [w for w in missed if w[1] not in halves[w[0]]]
        single.finish([f"nobody misses {name} {at:#x} {text}" for name, at, text in harmful], f"{len(work)} instructions broken one at a time, each noticed but for "
                      f"{len(missed)} that clear the lower half of an FP64 zero")


def broken_compiler():
    missed = []
    single.finish([x for x in [build(["--dev"])] if x] or single.spread(quick()), "nothing wrong with the compiler before that")
    for file, text, instead in BROKEN:
        path = HERE / "compiler" / f"{file}.blood"
        kept = path.read_text()
        path.write_text(kept.replace(text, instead))
        said = single.build(["--dev"])
        # It has to be the checks that notice, not the type checker.
        expect("planted mistake", not said, f"{file} {instead}: {said}")
        said = single.spread(quick())
        path.write_text(kept)
        missed += [] if said else [f"nobody misses {file}: {instead}"]
        print(f"{file}: {instead.strip()!r}: {said[0][:160] if said else 'NOT NOTICED'}", flush=True)
    single.finish(missed, f"{len(BROKEN)} planted mistakes, each noticed")


def mutants():
    # Else a text that is no longer in the compiler would only show when its turn comes.
    single.finish([f"planted mistake {file}: {text}" for file, text, _ in BROKEN if (HERE / "compiler" / f"{file}.blood").read_text().count(text) != 1],
                  f"{len(BROKEN)} mistakes to plant")
    broken_compiler()
    # The last mistake is still in the tool.
    single.finish([x for x in [build()] if x], "built")
    broken_words()


# --- All together

def build(mode=()):
    """The compiler, the C++ projection and the compiled interpreter. "" or what went wrong."""
    said = single.build(list(mode))
    for command in (["g++", *engine.FLAGS, "-c", "reference/fitq_cpu.cpp", "-o", "fitq_cpu.o"],
                    ["g++", *engine.FLAGS, "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Ireference", "cpu.cc", "fitq_cpu.o", "-o", "cpu"],
                    ["clang", "-shared", "-fPIC", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "fake/sm37_cpu.c", "-lm", "-o", "sm37.so"]):
        if not said:
            r = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
            said = r.stdout + r.stderr if r.returncode or r.stderr else ""
    return said


def whole(release):
    for args in (["check"], ["test", *(["--release"] if release else [])]):
        code, text = single.blood(*args)
        single.finish([f"blood {args[0]}: {text}"] if code else [], text.strip().splitlines()[-1])
    single.finish([x for x in [build([] if release else ["--dev"])] if x], "built")
    tasks = [("production kernels", fused.check_single, ()), ("production pairs", fused.check_table, ()), ("programs.tsv", check_table, ()),
             ("forms", check_forms, ()), ("tool and image", check_tool, ()), ("most inputs", most_inputs, ()), ("order of sums", order_of_sums, ()),
             ("order of factors", order_of_factors, ())]
    for name in ONE + TWO:
        tasks += [(name, f, (name,)) for f in (sound, work_of_a_turn, leaves_wrong_launches)]
    for c in CODES:
        tasks += [(c, small_jobs, (c, slow)) for slow in (False, True)] + [(c, f, (c,)) for f in (odd_numbers, limits, host, apart)] + [(c, largest, (c, v)) for v in (1, 2)]
    sizes = ", ".join(f"{n} ({len(body(code_of(n)))} instructions, {registers(code_of(n))} registers)" for n in ONE + TWO)
    single.finish(single.spread(tasks), f"{len(tasks)} checks of {sizes}")
    # What a host has to pin that takes these programs as an image.
    for names, vectors in (ONE, "one vector"), (TWO, "two"):
        print(f"SHA-256 of the image with the ten for {vectors}, in the order of `fitq37 compat`: {fused.digest(tool('cubin', *names).stdout)}")
    if release:
        shapes()


def renew(tools, out):
    """What NVIDIA's tools read in the bare code and in an image, which has to be what decode.py reads."""
    def says(name, *args):
        return subprocess.run([f"{tools}/{name}", *map(str, args)], capture_output=True, text=True, check=True).stdout
    image, raw, listed, names = HERE / "compat.cubin", HERE / "raw.bin", HERE / "compat.sass", ONE + TWO
    image.write_bytes(tool("cubin", *names).stdout)
    listed.write_text(says("cuobjdump", "-sass", image))
    inside, facts = decode.listing(listed), says("cuobjdump", "-elf", image)
    expect("cuobjdump", set(inside) == set(names))
    held = [tuple(int(x, 16) for x in found) for found in decode.re.findall(r"Ordinal : (\w+)\s+Offset  : (\w+)\s+Size    : (\w+)", facts)]
    expect("cuobjdump", held == [(n, 8 * n, 8) if n < 8 else (n, 0x20 + 4 * n, 4) for name in names for n in range(11 if name in TWO else 9, -1, -1)], "arguments")
    lines = []
    for name in names:
        code = code_of(name)
        raw.write_bytes(code)
        said = [(int(m[1], 16), decode.tidy(m[2])) for m in map(decode.LINE.match, says("nvdisasm", "-b", "SM37", raw).splitlines()) if m]
        expect("cuobjdump", decode.re.findall(rf"function: {name}\(\w+\)\s+register count: (\d+)", facts) == [str(registers(code))], name)
        expect("nvdisasm", said == [(at, text) for at, text, _ in read(code)], name)
        words = jobs.unpack64(code)
        expect("cuobjdump", [(at, text, word) for at, text, word, _ in inside[name]] == [(at, text, words[at // 8]) for at, text in said], name)
        expect("cuobjdump", [hint for *_, hint in inside[name]][:len(body(code))] == [hint for *_, hint in body(code)], name)
        lines.append("\t".join([name, *described(code)[:3], fused.text_digest(said)]) + "\n")
    Path(out).write_text("# The kernels in the order of the original engine: instructions, registers, sha256 of the code, sha256 of what nvdisasm 11.4\n"
                         "# reads in it, address and text a line. Made by check.sh --renew.\n" + "".join(lines), "utf-8")
    print(f"NVIDIA's nvdisasm and cuobjdump read all {len(names)} kernels as decode.py does")


if __name__ == "__main__":
    args = sys.argv[1:]
    code, text = single.blood("load", ".")
    if code:
        raise SystemExit(text)
    if args == ["--mutants"]:
        mutants()
    elif args in ([], ["--release"]):
        whole(bool(args))
    elif args[:1] == ["--text"] and len(args) == 2 or args[:1] == ["--renew"] and len(args) == 3:
        text = single.build(["--dev"])
        if text:
            raise SystemExit(text)
        fused.listing(args[1]) if args[0] == "--text" else renew(*args[1:])
    else:
        raise SystemExit(__doc__)
