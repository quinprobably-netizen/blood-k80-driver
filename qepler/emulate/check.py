"""The test of the offline CUDA library that runs the Blood FITQ image, inside box.sh, in the folder that check.sh laid out.

  check.py             everything but the planted mistakes
  check.py --mutants   plants mistakes in the interpreter and in the library, and sees that a test notices each

Answers come from three sides that share no code with the library: machine.py of layer2/fitq37/projection after every
instruction, the scalar reference `fitq37 oracle`, and the digests of what NVIDIA's own v4c kernels gave on machine.py.
"""
import collections
import concurrent.futures
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import pickle
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
VERIFY = WORK / "verify"
sys.path[:0] = [str(HERE), str(VERIFY)]
sys.dont_write_bytecode = True
import card
import decode
import jobs
import machine
import nvidia

TOOL, IMAGE, LIBRARY, DRIVER = (str(WORK / "out" / n) for n in ("fitq37", "fitq37.cubin", "libcuda.so.1", "drive"))
CODE = str(WORK / "out/sm37.so")
FORMATS = list(jobs.WORDS)
CLEAN = "context=0 module=0 memory=0 host_memory=0 streams=0 events=0"
RECORD = re.compile(r"  blood launch=(\d+) die=(\d) func=(\S+) grid=(\d+) code=(\w{64}) instructions=(\d+) stored=(\d+) output=(\w{64})$")


class Wrong(Exception):
    pass


def expect(what, right, more=""):
    if not right:
        raise Wrong(f"{what} {more}".rstrip()[:600])


def digest(data):
    return hashlib.sha256(data).hexdigest()


@functools.cache
def image():
    return Path(IMAGE).read_bytes()


@functools.cache
def code_of(name):
    return subprocess.run([TOOL, "code", name], capture_output=True, check=True).stdout


@functools.cache
def registers(name):
    return int(re.search(rb"(\d+) registers", subprocess.run([TOOL, "listing", name], capture_output=True, check=True).stdout)[1])


def answers(job):
    """Scratch and y as bytes, with the mark of unwritten words behind the sums."""
    scratch = jobs.worn(jobs.oracle(TOOL, "fitq_input", job), job.inputs)
    return jobs.pack(scratch), jobs.pack(jobs.oracle(TOOL, f"fitq_project_{job.code}", job, scratch))


# ---- The interpreter against machine.py ----

def check_reading():
    """The table of forms, SHA-256 and what is read out of the image."""
    lib = card.Code(CODE)
    expect("forms", lib.forms() == [(name, base, free) for name, base, free, _ in decode.FORMS])
    noise = random.Random(0).randbytes(300)
    for n in range(len(noise)):
        expect("SHA-256", lib.sha256(noise[:n]) == digest(noise[:n]), str(n))
    data = image()
    expect("size of the image", lib.lib.sm37_image_bytes(data + bytes(64), len(data) + 64) == len(data))
    for name in jobs.KERNELS:
        kernel, why = lib.read(data, name)
        expect(name, kernel, why)
        expect(name, kernel.sha256.decode() == digest(code_of(name)) and kernel.program.registers == registers(name))
        expect(name, [(p.at, p.bytes) for p in kernel.param[:kernel.params]] == [(8 * n, 8) for n in range(8)] + [(0x40, 4), (0x44, 4)])
        # Any end that is missing is noticed before a section is read behind it.
        for cut in 0, 63, 64, len(data) // 2, len(data) - 1:
            expect(name, lib.read(data[:cut], name)[0] is None, f"cut to {cut} bytes")
        text = data.index(code_of(name))
        for at, value in ((text, 0), (text + 8, 0xFF), (text + 64 * 3, 0)):
            spoiled = bytearray(data)
            spoiled[at:at + 8] = bytes([value]) * 8
            expect(name, lib.read(bytes(spoiled), name)[0] is None, f"a word that is no instruction at {at:#x}")
    expect("a name that isn't there", lib.read(data, "fitq_project2_fq2")[0] is None)


def setting(name, job):
    """[(name, address, bytes, writable)] and c[0x0] of a launch. Each buffer has its exact size and lies across a multiple of 4 GiB."""
    tensors = card.parts(job)
    if name != "fitq_input":
        tensors["scratch"] = jobs.pack(jobs.worn(jobs.oracle(TOOL, "fitq_input", job), job.inputs))
    out = "scratch" if name == "fitq_input" else "y"
    used = ("input_signs", "x", "scratch") if name == "fitq_input" else [r for r in card.ROLES if r not in ("input_signs", "x") and tensors[r]]
    buffers, at = [], {}
    for n, role in enumerate(used):
        at[role] = (n + 1) * jobs.GIB4 - (len(tensors[role]) // 2 + 15 & ~15)
        buffers.append((role, at[role], tensors[role], role == out))
    words = {0x28: 32, 0x2C: 1, 0x44: 0, 0x180: job.rows, 0x184: job.inputs}
    for n, role in enumerate(card.ROLES):
        v = at.get(role, 0 if role == "mask" else 0xDEAD_0000_0000)
        words[0x140 + 8 * n], words[0x144 + 8 * n] = v & machine.M32, v >> 32
    return out, buffers, words


def reference(program, buffers, words, blocks, limit, seen=None):
    """The same launch on machine.py. `seen(at, warp)` before each instruction and at the end of a block, with None."""
    memory = machine.Memory()
    for name, at, data, writable in buffers:
        memory.add(name, at, data, writable)
    bank = [words.get(4 * n) for n in range(card.BANK_WORDS)]
    steps = 0

    class Watched(list):
        def __getitem__(self, pc):
            seen(program.code[pc][0], warp)
            return super().__getitem__(pc)
    for b in range(blocks):
        warp = machine.Warp(program, memory, bank, {"SR_CTAID.X": b, "SR_CTAID.Y": 0, "SR_TID.Y": 0})
        if seen:
            warp.compiled = Watched(warp.compiled)
        warp.run(limit)
        if seen:
            seen(None, warp)
        steps += warp.steps
    # A word that was never stored is None, as Code.run says it.
    start = next(at for _, at, _, writable in buffers if writable)
    out = next(name for name, _, _, writable in buffers if writable)
    return steps, [w if start + 4 * n in memory.stored else None for n, w in enumerate(memory.words(out))]


def state(values):
    """What was ever written, and its value: a string to compare."""
    return tuple(-1 if v is None else int(v) for v in values)


def lockstep(name, rows, inputs, mask, spread):
    """After every instruction all registers, predicates and carries are those of machine.py."""
    lib, count = card.Code(CODE), registers(name)
    job = jobs.Job(name.removeprefix("fitq_project_") if "project" in name else "fq2", rows, inputs, "lockstep", mask=mask, spread=spread)
    out, buffers, words = setting(name, job)
    blocks = (inputs if name == "fitq_input" else rows) // 128
    bad = []

    def ours(warp):
        w = warp.contents
        have, known = w.have, w.known
        return (tuple(state(w.r[r][k] if have[r] >> k & 1 else None for k in range(32)) for r in range(count)),
                tuple(state((w.p[p] >> k & 1) if known[p] >> k & 1 else None for k in range(32)) for p in range(7)),
                state((w.carry >> k & 1) if w.carry_known >> k & 1 else None for k in range(32)))
    # machine.py leads and writes its states down as digests, then the interpreter is compared with them.
    wanted, last = [], []

    def theirs(at, warp):
        if last:
            wanted.append((last.pop(), hash((tuple(state(warp.r[k][r] for k in range(32)) for r in range(count)),
                                             tuple(state(warp.f[k][p] for k in range(32)) for p in range(7)), state(warp.carry)))))
        if at is not None:
            last.append(at)
    steps, stored = reference(jobs.program(code_of(name)), buffers, words, blocks, 100_000, theirs)
    n = 0

    def compare(at, warp):
        nonlocal n
        if not bad and (n >= len(wanted) or wanted[n] != (at, hash(ours(warp)))):
            bad.append(f"instruction {n} at {at:#x}")
        n += 1
    program, why = lib.decode(code_of(name), count)
    expect(name, program, why)
    did, why, got = lib.run(program, words, blocks, buffers, 100_000, compare)
    expect(f"{name}: state", not bad, "".join(bad))
    expect(f"{name}: steps", did == steps == n == len(wanted), f"{did} {steps} {n} {len(wanted)} {why}")
    expect(f"{name}: stores", got[out] == stored)


# What only the C side refuses: before anything runs, or because it keeps the buffers apart that a launch loads from and stores to.
STRICT = ("but the kernel has", "RZ as data", "writes PT", "leads to", "which is in")


def damaged(name, seed, count):
    """One flipped bit in the code. Both read it, or neither. Both give the same words, or both stop."""
    lib, r, tally = card.Code(CODE), random.Random(f"{name} {seed}"), collections.Counter()
    job = jobs.Job(name.removeprefix("fitq_project_") if "project" in name else "fq2", 128, 128, "damaged")
    out, buffers, words = setting(name, job)
    good = code_of(name)
    last = max(n for n, w in enumerate(jobs.unpack64(good)) if n % 8 and decode.decode(w, 8 * n) == "EXIT")
    for _ in range(count):
        n = r.choice([n for n in range(last + 1) if n % 8])
        bit = r.randrange(64)
        code = bytearray(good)
        code[8 * n + bit // 8] ^= 1 << bit % 8
        what = f"{name} bit {bit} of the word at {8 * n:#x}"
        text = decode.decode(jobs.unpack64(bytes(code))[n], 8 * n)
        program, why = lib.decode(bytes(code), registers(name))
        if text is None:
            expect(what, program is None, "is no instruction, but was read")
            tally["not read"] += 1
            continue
        if program is None:
            expect(what, any(s in why for s in STRICT) or "address in R" in why or "start a group" in why, f"{text}: {why}")
            tally["not read"] += 1
            continue
        try:
            steps, stored = reference(jobs.program(bytes(code)), buffers, words, 1, 20_000)
        except (machine.Fault, LookupError, ArithmeticError, ValueError) as e:
            steps, stored = 0, str(e)
        did, why, got = lib.run(program, words, 1, buffers, 20_000)
        if steps and not did:
            expect(what, "which is in" in why, f"{text}: {why}, and machine.py ran it")
            tally["stopped"] += 1
        else:
            expect(what, bool(steps) == bool(did), f"{text}: machine.py stopped, {stored}")
            expect(what, not steps or (did == steps and got[out] == stored), f"{text}: other words")
            tally["ran" if steps else "stopped"] += 1
    return tally


def rounding(name="fitq_project_fq2p5"):
    """The program under test may have set another rounding mode. The card doesn't know."""
    lib, libm = card.Code(CODE), ctypes.CDLL("libm.so.6")
    out, buffers, words = setting(name, jobs.Job("fq2p5", 128, 256, "rounding"))
    program, _ = lib.decode(code_of(name), registers(name))
    right = lib.run(program, words, 1, buffers, 100_000)
    for mode in 0x400, 0x800, 0xC00:
        libm.fesetround(mode)
        try:
            got = lib.run(program, words, 1, buffers, 100_000)
            kept = libm.fegetround()
        finally:
            libm.fesetround(0)
        expect("rounding mode", got == right and kept == mode, hex(mode))


# ---- The whole library behind the Blood owner ----

def drive(mode, pairs, env=None):
    """(exit status, standard output, standard error, log) of the driver program for [(job of die 0, job of die 1)].

    The owner takes only 0 and 1 in a mask. The other bytes that a kernel takes for "on" go through `Card` and the interpreter alone.
    """
    with tempfile.TemporaryDirectory(dir=WORK / "tmp") as folder:
        path, log = f"{folder}/jobs", f"{folder}/log"
        with open(path, "wb") as f:
            for j in (j for pair in pairs for j in pair):
                f.write(jobs.pack([FORMATS.index(j.code), j.rows, j.inputs, int(j.mask is not None)] + j.x + j.row_scales + j.input_signs
                                  + j.output_signs + j.streams) + bytes(map(bool, j.mask or b"")))
        done = subprocess.run([DRIVER, mode, IMAGE, path], capture_output=True, timeout=120,
                              env={"PATH": "/usr/bin", "LD_LIBRARY_PATH": str(WORK / "out"), "FAKE_CUDA_LOG": log, **(env or {})})
        return done.returncode, done.stdout, done.stderr.decode(), Path(log).read_text().splitlines()


def split(data, pairs):
    """[(job, die, scratch, y)] of what the driver program wrote."""
    out, at = [], 0
    for die, j in ((d, j) for pair in pairs for d, j in enumerate(pair)):
        middle, end = at + 4 * (j.inputs + 128), at + 4 * (j.inputs + 128 + j.rows)
        out.append((j, die, data[at:middle], data[middle:end]))
        at = end
    expect("length of the output", at == len(data), f"{len(data)} bytes, not {at}")
    return out


def witnessed(log, results):
    """The record names each launch, the bytes that ran and the bytes that landed."""
    records = [m.groups() for m in map(RECORD.match, log) if m]
    expect("records", len(records) == 2 * len(results), f"{len(records)} for {len(results)} jobs")
    expect("records", [int(r[0]) for r in records] == list(range(1, len(records) + 1)))
    expect("record of the image", sum(f"blood image={digest(image())} " in line for line in log) == 2)
    for n, (j, die, scratch, y) in enumerate(results):
        for (_, on, func, grid, code, steps, stored, out), name, blocks, data in (
                (records[2 * n], "fitq_input", j.inputs // 128, scratch[:4 * (j.inputs + j.inputs // 128)]),
                (records[2 * n + 1], f"fitq_project_{j.code}", j.rows // 128, y)):
            expect("record", (int(on), func, int(grid), int(stored)) == (die, name, blocks, len(data) // 4), f"{name} {on} {grid} {stored}")
            expect("record", code == digest(code_of(name)) and out == digest(data) and int(steps) > blocks, name)


def drove(pairs, env=None):
    code, out, err, log = drive("run", pairs, env)
    expect("driver", code == 0 and not err, f"exit {code} {err} {log[-3:]}")
    expect("driver", log[-1].endswith(CLEAN) and not any("refused" in line for line in log), log[-1])
    results = split(out, pairs)
    witnessed(log, results)
    return results


def like_nvidia():
    """All 45 jobs of nvidia.tsv on each die: the digests of what NVIDIA's own kernels give, scratch and y."""
    want = {}
    for line in (VERIFY / "nvidia.tsv").read_text().splitlines():
        if line[0] != "#":
            code, rows, inputs, mask, spread, scratch, y = line.split("\t")
            want[code, int(rows), int(inputs), mask == "1", int(spread)] = scratch, y
    expect("nvidia.tsv", set(want) == set(nvidia.JOBS))
    made = [nvidia.job(key) for key in nvidia.JOBS]
    pairs = [(j, made[(n + 7) % len(made)]) for n, j in enumerate(made)]
    seen = collections.Counter()
    for j, die, scratch, y in drove(pairs):
        key = nvidia.JOBS[made.index(j)]
        expect("NVIDIA's digests", (digest(scratch), digest(y)) == want[key], f"{key} die {die}")
        seen[die] += 1
    expect("jobs", seen == {0: 45, 1: 45}, str(seen))


def one_nan(data):
    """The card has one NaN, 0x7fffffff, and this machine another with the other sign. All of them become 0x7fc00000."""
    return [0x7FC00000 if w & 0x7FFFFFFF > 0x7F800000 else w for w in jobs.unpack(data)]


def shapes():
    """Larger ones against the scalar reference, bit for bit. Where the sums overflow, both have a NaN."""
    job = jobs.Job
    pairs = [(job("fq5", 256, 768, "a"), job("fq5", 256, 768, "b")), (job("fq6", 128, 12288, "a"), job("fq1p75", 128, 12288, "b")),
             (job("fq5", 128, 16384, "a", spread=3), job("fq2", 128, 16384, "b")), (job("fq6", 1024, 2048, "a", mask=False), job("fq5p5", 1536, 640, "b")),
             (job("fq2", 16384, 128, "a"), job("fq4p5", 512, 4224, "b", mask=False))]
    odd = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x4D800000, 0xCD800000]
    for code in FORMATS:
        a, b = job(code, 128, 128, "odd"), job(code, 256, 128, "odd")
        a.x, b.x = ([odd[n * step % 8] for n in range(128)] for step in (5, 3))
        a.row_scales = [[0, 0x80000000, 1, 0x3F800000, 0xBF800000, 0x00800000, 0x49800000][n % 7] for n in range(128)]
        b.row_scales = [0x71800000] * 256
        pairs.append((a, b))
    overflowed = 0
    for j, die, scratch, y in drove(pairs):
        what, want = f"{j.code} {j.rows} by {j.inputs} die {die}", answers(j)
        if (scratch, y) != want:
            expect("scalar reference", scratch == want[0] and one_nan(y) == one_nan(want[1]) and 0x7FC00000 in one_nan(y), what)
            overflowed += 1
    expect("sums that overflow", overflowed == len(FORMATS), str(overflowed))


def vectors():
    """The reviewed v4c vectors, each half on its die. Both dies of a K80 passed them with NVIDIA's kernels."""
    compare = {}
    exec((WORK / "compare.py").read_text(), compare)
    pairs, wants, zeros, rows = [], [], 0, 0
    for code in FORMATS:
        meta, data = compare["read"](VERIFY / "vectors" / f"{code}.txt")
        halves, first = [], 0
        for die in 0, 1:
            j = jobs.Job(code, 128, 128, 0)
            j.rows, j.inputs = int(meta[f"d{die}.rows"]), int(meta["n_in"])
            part = slice(first, first + j.rows)
            j.streams, j.x, j.input_signs = data[f"d{die}.upload"], data["x"], data["input_signs"]
            j.row_scales, j.output_signs = data["scales"][part], data["output_signs"][first // 32:part.stop // 32]
            j.mask = bytes(data["mask"][part]) if meta["masked"] == "1" else None
            halves.append(j)
            wants.append(data[f"d{die}.y"])
            first = part.stop
        pairs.append(tuple(halves))
    for (j, die, scratch, y), want in zip(drove(pairs), wants):
        far = compare["error"](jobs.unpack(y), want, j.mask or [])
        expect("reviewed vectors", far < 5e-6, f"{j.code} die {die}: {far:.2e}")
        expect("reviewed vectors", (scratch, y) == answers(j), f"{j.code} die {die}, scalar reference")
        off = [n for n, on in enumerate(j.mask or b"") if not on]
        expect("masked rows", all(y[4 * n:4 * n + 4] == bytes(4) for n in off))
        zeros, rows = zeros + len(off), rows + j.rows
    expect("reviewed vectors", (rows, zeros) == (2432, 215), f"{rows} rows, {zeros} masked")


def owner_refused():
    """The owner's launch of NVIDIA's kernels, on this image. It has to stop there and keep its hands off the card."""
    pair = [(jobs.Job("fq4", 256, 256, "warps"), jobs.Job("fq4", 256, 256, "warps"))]
    code, out, err, log = drive("warps", pair)
    expect("four warps", code == 3 and not out and "cuLaunchKernel" in err and "code: 1" in err and "quarantine=true" in err, f"exit {code} {err}")
    expect("four warps", any("refused: block 32,4,1" in line for line in log) and not any("Destroy" in line for line in log), str(log[-4:]))


# ---- The library alone, one process for each setting ----

def child(what, env=None, library=LIBRARY):
    """What `what()` returns in a process of its own, and the log of the library there."""
    with tempfile.NamedTemporaryFile(dir=WORK / "tmp") as log:
        done = subprocess.run([sys.executable, "-IB", __file__, "--child", what, library], capture_output=True, timeout=120,
                              env={"PATH": "/usr/bin", "FAKE_CUDA_LOG": log.name, **(env or {})})
        return done, Path(log.name).read_text().splitlines()


def told(what, env=None, library=LIBRARY):
    done, log = child(what, env, library)
    expect(what, done.returncode == 0 and log[-1].endswith(CLEAN), f"{done.stderr.decode()[-500:]} {log[-2:]}")
    return pickle.loads(done.stdout), log


class Bench:
    """One job in the memory of a die, ready to launch."""

    def __init__(self, c, die, job, module):
        self.c, self.die, self.job = c, die, job
        self.tensors = card.parts(job)
        self.at = {role: c.put(die, data) for role, data in self.tensors.items() if data}
        self.input, self.project = (c.function(die, module, n) for n in ("fitq_input", f"fitq_project_{job.code}"))
        self.args = card.arguments(self.at, job)

    def go(self, project=True, **change):
        n = self.job.rows if project else self.job.inputs
        given = {"grid": (n // 128, 1, 1), "args": self.args, "function": self.project if project else self.input, "die": self.die, **change}
        return self.c.launch(**given)

    def with_(self, role, value):
        args = list(self.args)
        args[role if isinstance(role, int) else card.ROLES.index(role)] = value
        return args

    def out(self, role):
        return self.c.get(self.die, self.at[role], len(self.tensors[role]))

    def free(self):
        self.c.on(self.die)
        for at in self.at.values():
            self.c.call("cuMemFree_v2", at)


def child_refusals(library):
    """[(what, wanted code, wanted reason, code)], and that nothing was stored by any of them."""
    c, out = card.Card(library), []
    modules = [c.load(die, image()) for die in (0, 1)]
    b = Bench(c, 0, jobs.Job("fq2p5", 256, 384, "refused"), modules[0])
    other = Bench(c, 1, jobs.Job("fq2p5", 256, 384, "refused"), modules[1])

    def case(what, code, why, **change):
        out.append((what, code, why, b.go(**change)))
    for project in True, False:
        name = "projection" if project else "input"
        n = (b.job.rows if project else b.job.inputs) // 128
        for block, shared in (((32, 8, 1), 4096), ((32, 4, 1), 0), ((64, 1, 1), 0), ((31, 1, 1), 0), ((32, 1, 2), 0), ((0, 1, 1), 0)):
            case(f"{name} block {block}", 1, "block %u,%u,%u" % block, project=project, block=block, shared=shared)
        case(f"{name} shared", 1, "512 bytes of shared", project=project, shared=512)
        for grid in (n - 1, 1, 1), (n + 1, 1, 1), (n, 2, 1), (n, 1, 2), (0, 1, 1):
            case(f"{name} grid {grid}", 1, "grid %u,%u,%u" % grid, project=project, grid=grid)
        for role, values in (8, (0, 1, 64, 129, 1048576 + 128, 0xFFFFFF80)), (9, (0, 16, 127, 16384 + 128, 0xFFFFFF80)):
            for v in values:
                case(f"{name} size {v}", 1, "rows by", project=project, args=b.with_(role, v))
        for role in range(10):
            case(f"{name} without parameter {role}", 1, f"parameter {role} is missing", project=project, args=b.with_(role, None))
        case(f"{name} extra", 1, None, project=project, extra=1)
        case(f"{name} stream", 400, None, project=project, stream=0x1234)
    # Every buffer: another alignment, the other die, cut short at the end of its memory, and behind it.
    used = {True: ("streams", "row_scales", "output_signs", "mask", "y", "scratch"), False: ("input_signs", "x", "scratch")}
    for project, roles in used.items():
        for role in roles:
            said, at, step = role.replace("_", " "), b.at[role], 2 if role in ("input_signs", "output_signs", "mask") else 8
            case(f"{role} alignment", 1, f"{said} at", project=project, args=b.with_(role, at + step))
            case(f"{role} of die 1", 700, f"{said}: ", project=project, args=b.with_(role, other.at[role]))
            case(f"{role} too short", 700, f"{said}: ", project=project, args=b.with_(role, at + 16))
            case(f"{role} before its memory", 700, f"{said}: ", project=project, args=b.with_(role, at - 16))
            if role != "mask":
                case(f"{role} missing", 700, f"{said}: ", project=project, args=b.with_(role, 0))
    # One bank for everything, as the owner has it. A wrong offset stays in memory there, and only the overlap shows.
    bank = c.put(0, bytes(1 << 20))
    for role in used[True]:
        if role != "y":
            args = b.with_("y", bank + 4096)
            args[card.ROLES.index(role)] = bank + 4096 + 4 * b.job.rows - 16
            case(f"y over {role}", 1, "lies in y", args=args)
    c.on(0)
    c.call("cuMemFree_v2", bank)
    out.append(("function of the other die", 400, None, c.launch(1, b.project, (2, 1, 1), other.args)))
    expect("nothing is stored", all(x.out(r) == x.tensors[r] for x in (b, other) for r in ("y", "scratch")))

    # After all that both dies still give the right answer. What a kernel has no use for may lead nowhere.
    want = answers(b.job)
    for x in b, other:
        stray = list(x.args)
        for role in "streams", "row_scales", "output_signs", "mask", "y":
            stray[card.ROLES.index(role)] = 0xDEAD0003
        expect("launch after refusals", x.go(False, args=stray) == 0 and x.go(args=x.with_("x", 0xDEAD0003)) == 0)
        c.wait(x.die)
        expect("launch after refusals", (x.out("scratch"), x.out("y")) == want)
        c.on(x.die)
        c.call("cuModuleUnload", modules[x.die])
        out.append(("function of an unloaded module", 400, None, x.go()))
        x.free()
    c.close()
    return out


def refusals(library=LIBRARY):
    cases, log = told("refusals", library=library)
    for what, wanted, _, got in cases:
        expect("refusal", got == wanted, f"{what}: {got}, not {wanted}")
    reasons = [line[11:] for line in log if line.startswith("  refused: ")]
    named = [(what, why) for what, _, why, _ in cases if why]
    expect("reasons", len(reasons) == len(named), f"{len(reasons)} for {len(named)}")
    for (what, why), said in zip(named, reasons):
        expect("reason", said.startswith(why) or why in said, f"{what}: {said}")
    return len(cases)


def child_images(library):
    """What loading each image gives, and what looking up and launching its names does."""
    c, out = card.Card(library), {}
    make = {}
    exec((WORK / "cubin.py").read_text(), make)

    def synthetic(*names):
        return Path(make["make_cubin"](str(WORK / f"tmp/{os.getpid()}.cubin"), names)).read_bytes()

    def tool(*names):
        return subprocess.run([TOOL, "cubin", *names], capture_output=True, check=True).stdout

    def loaded(data):
        try:
            return c.load(0, data)
        except card.Refused as e:
            return str(e)

    def flipped(at):
        spoiled = bytearray(image())
        spoiled[at] ^= 1
        return bytes(spoiled)
    text = image().index(code_of("fitq_project_fq4"))
    out["changed"] = [loaded(flipped(at)) for at in (text + 8, text + 3, 0x30, len(image()) - 1)]
    out["others"] = [loaded(tool("fitq_input")), loaded(tool("fitq_project_fq6")), loaded(tool(*reversed(jobs.KERNELS))),
                     loaded(tool("fitq_input", "fitq_input2")), loaded(synthetic("fitq_input", "fitq_project_fq4"))]
    # Names of other programs load as before. Those of S30 have no reference in this library, so they can't be launched.
    m = c.load(0, synthetic("fitq_s30_input", "fitq_s30_project_fq4"))
    out["s30"] = [c.launch(0, c.function(0, m, n), (1, 1, 1), [0] * 10) for n in ("fitq_s30_input", "fitq_s30_project_fq4")]
    c.call("cuModuleUnload", m)
    # The pairs are no part of the image.
    m = c.load(0, image())
    for name in "fitq_input2", "fitq_project2_fq4", "fitq_s30_input", "fitq_project8_fq4", "fitq_project_fq3":
        try:
            c.function(0, m, name)
        except card.Refused as e:
            out[name] = str(e)
    # The pointwise kernels beside it still answer by formula.
    p = c.load(0, synthetic("dequant"))
    q, x, y = c.put(0, bytes(range(128))), c.put(0, struct.pack("<128f", *[2.0] * 128)), c.put(0, bytes(512))
    scale = struct.unpack("<I", struct.pack("<f", 0.5))[0]
    out["pointwise"] = c.launch(0, c.function(0, p, "dequant"), (1, 1, 1), [q, scale, x, y], block=(128, 1, 1))
    c.wait(0)
    out["dequant"] = c.get(0, y, 512) == struct.pack("<128f", *map(float, range(128)))
    for at in q, x, y:
        c.call("cuMemFree_v2", at)
    for h in m, p:
        c.call("cuModuleUnload", h)
    c.close()
    return out


def images(library=LIBRARY):
    said, log = told("images", library=library)
    for kind in "changed", "others":
        expect(f"{kind} images", said[kind] == ["cuModuleLoadData 200"] * len(said[kind]), str(said[kind]))
    expect("S30 names", said["s30"] == [200, 200], str(said["s30"]))
    for name in "fitq_input2", "fitq_project2_fq4", "fitq_s30_input", "fitq_project8_fq4", "fitq_project_fq3":
        expect("a name that isn't in the image", said.get(name) == "cuModuleGetFunction 500", name)
    expect("pointwise", said["pointwise"] == 0 and said["dequant"])
    expect("reasons", sum("not the Blood image of this build" in line for line in log) == 9, "")


TRIAL = [("fq2", 0), ("fq1p5", 1), ("fq1p5", 0), ("fq4", 1)]


def child_trial(library):
    """Both launches of four small jobs, one after the other."""
    c, out = card.Card(library), []
    modules = [c.load(die, image()) for die in (0, 1)]
    for code, die in TRIAL:
        b = Bench(c, die, jobs.Job(code, 128, 128, "trial"), modules[die])
        expect("launch", b.go(False) == 0 and b.go() == 0)
        c.wait(die)
        out.append((b.out("scratch"), b.out("y")))
        b.free()
    for die in 0, 1:
        c.on(die)
        c.call("cuModuleUnload", modules[die])
    c.close()
    return out


def injected():
    """Mistakes that a test can ask for. Each changes just what it says, and only after the code ran."""
    want = [answers(jobs.Job(code, 128, 128, "trial")) for code, _ in TRIAL]
    clean, log = told("trial")
    expect("trial", clean == want)

    def differs(env):
        got, log = told("trial", env)
        return [(n, k, i, a ^ b) for n, (x, y) in enumerate(zip(got, want)) for k in (0, 1)
                for i, (a, b) in enumerate(zip(jobs.unpack(x[k]), jobs.unpack(y[k]))) if a != b], log
    # Launches 1 and 2 belong to the first job, and so on.
    for env, wrong in (({"FAKE_CUDA_FLIP": "4 7 0"}, [(1, 1, 7, 1)]), ({"FAKE_CUDA_FLIP": "8 127 31"}, [(3, 1, 127, 1 << 31)]), ({"FAKE_CUDA_FLIP_BIT": "1"}, [(1, 1, 0, 1)])):
        got, log = differs(env)
        expect("flipped bit", got == wrong and sum("  flipped bit" in line for line in log) == 1, f"{env}: {got}")
    # A wrong word in scratch goes on into the sums of its own job, and no further.
    got, _ = differs({"FAKE_CUDA_FLIP": "7 128 22"})
    expect("flipped bit in scratch", got[0] == (3, 0, 128, 1 << 22) and len(got) > 1 and all(n == 3 and k == 1 for n, k, _, _ in got[1:]), str(got[:3]))
    got, log = differs({"FAKE_CUDA_FLIP": "9 0 0"})
    expect("a flip that never came", got == [] and log[-2] == "the flip that was asked for never happened, after 8 launches", log[-2])
    got, _ = differs({"FAKE_CUDA_BAD_RESULT": "1"})
    expect("bad result", [(n, k, i) for n, k, i, _ in got] == [(n, 1, 0) for n in range(4)], str(got))
    got, _ = differs({"FAKE_CUDA_SKIP_ROW": "5"})
    expect("skipped row", got == [(n, 1, 5, jobs.unpack(want[n][1])[5] ^ jobs.FILL) for n in range(4)], str(got))
    for env in ({"FAKE_CUDA_FLIP": "1 2"}, {"FAKE_CUDA_FLIP": "0 1 1"}, {"FAKE_CUDA_FLIP": "1 1 32"}, {"FAKE_CUDA_FLIP": "1 1 1 1"},
                {"FAKE_CUDA_FLIP": "-1 1 1"}, {"FAKE_CUDA_FLIP": "2 128 0"}, {"FAKE_CUDA_FLIP_BIT": "2"}, {"FAKE_CUDA_FLIP": "1 1 1", "FAKE_CUDA_FLIP_BIT": "1"}):
        done, _ = child("trial", env)
        expect("a flip that can't be", done.returncode == 98 and b"malformed FAKE_CUDA_FLIP" in done.stderr, f"{env} {done.returncode}")
    # The refusals of the fake itself still come first, by the number of the call.
    calls = [line.split()[0] for line in log if line.startswith("cu")]
    done, log = child("trial", {"FAKE_CUDA_FAULT": f"{calls.index('cuLaunchKernel') + 1} refuse 719"})
    expect("planned fault", done.returncode != 0 and not any(map(RECORD.match, log)) and "  = 719" in log)
    got, _ = told("trial", {"FAKE_CUDA_PENDING": "3"})
    expect("pending events", got == want)


# ---- Beside NVIDIA's images ----

def child_beside(library):
    """The reviewed images keep the reference with the launch of NVIDIA's kernels. The Blood image next to them runs its bytes."""
    c, out = card.Card(library), {}
    job = jobs.Job("fq4", 256, 256, "beside")
    blood = c.load(0, image())
    v4c = c.load(0, (WORK / "v4c.cubin").read_bytes())
    s30 = c.load(1, (WORK / "s30.cubin").read_bytes())
    for name, module, launch in ("blood", blood, {}), ("v4c", v4c, {"block": (32, 8, 1), "shared": 4096}):
        b = Bench(c, 0, job, module)
        code = [b.go(False, args=b.with_("y", 0)), b.go(**launch)]
        c.wait(0)
        out[name] = code, b.out("scratch"), b.out("y")
        out[f"{name} as the other"] = b.go(**({"block": (32, 8, 1), "shared": 4096} if name == "blood" else {}))
        c.wait(0)
        b.free()
    out["s30"] = c.function(1, s30, "fitq_s30_input") != 0
    spoiled = bytearray(image())
    spoiled[image().index(code_of("fitq_input")) + 8 * 20 + 4] ^= 1
    try:
        c.load(1, bytes(spoiled))
    except card.Refused as e:
        out["changed"] = str(e)
    c.on(1)
    c.call("cuModuleUnload", s30)
    c.on(0)
    for m in blood, v4c:
        c.call("cuModuleUnload", m)
    c.close()
    return out


def beside():
    said, log = told("beside", library=str(WORK / "out/both/libcuda.so.1"))
    scratch, y = answers(jobs.Job("fq4", 256, 256, "beside"))
    expect("the Blood image beside v4c", said["blood"] == ([0, 0], scratch, y))
    code, _, other = said["v4c"]
    far = nvidia_error(other, y)
    expect("the reference beside Blood", code == [0, 0] and far < 1e-5, f"{code} {far}")
    expect("launches of the other", said["blood as the other"] == said["v4c as the other"] == 1, str(said))
    expect("images", said["s30"] and said.get("changed") == "cuModuleLoadData 200")
    expect("records", [m[3] for m in map(RECORD.match, log) if m] == ["fitq_input", "fitq_project_fq4"])


def nvidia_error(got, want):
    a, b = ([machine.f32(w) for w in jobs.unpack(v)] for v in (got, want))
    return sum((p - q) ** 2 for p, q in zip(a, b)) ** 0.5 / sum(q * q for q in b) ** 0.5


# ---- Planted mistakes ----

INTERPRETER = [
    ("v[k] = a[k] + b[k] + (w->carry >> k & 1)", "v[k] = a[k] + b[k]"),
    ("v[k] = a[k] + fixed + (w->carry >> k & 1)", "v[k] = a[k] + fixed"),
    ("wide |= (uint32_t)(s >> 32) << k", "wide |= (uint32_t)(s >> 31 & 1) << k"),
    ("w->carry = (w->carry & ~on) | (wide & on)", "w->carry = wide & on"),
    ("(b[k] < 32 ? b[k] : 32)", "(b[k] & 31)"),
    ("| a[k]) >> imm); break", "| a[k]) >> (imm ? imm - 1 : 0)); break"),
    ("(imm >> 4 * j & 7)", "(imm >> 4 * j & 3)"),
    ("bits(__builtin_fmaf(real(a[k]), real(b[k]), real(c[k]))); break", "bits(real(a[k]) * real(b[k]) + real(c[k])); break"),
    ("real(c[k] ^ 0x80000000u)", "real(c[k])"),
    ("real(a[k]) + real(b[k] ^ 0x80000000u)", "real(a[k]) + real(b[k])"),
    ("c[k] ? a[k] : b[k]", "c[k] ? b[k] : a[k]"),
    ("(a[k] >= b[k]) << k", "(a[k] > b[k]) << k"),
    ("(a[k] > b[k]) << k", "((int32_t)a[k] > (int32_t)b[k]) << k"),
    ("from |= k & 28;", ""),
    ("k ^ i->imm", "k ^ i->imm / 2"),
    ("w->active &= ~on;", "w->active = 0;"),
    ("i->guard & 8 ? ~w->p[guard] : w->p[guard]", "w->p[guard]"),
    ("i->b == CTAID_X ? x->block : 0", "0"),
    ("on >> k & 1 ? v[k] : d[k]", "v[k]"),
    ("fesetenv(FE_DFL_ENV);", ""),
    ("return v != v ? 0x7fffffffu : w;", "return w;"),
    ("at - b->at > b->bytes - bytes", "at - b->at > b->bytes"),
    ("else if (b->seen[n + j]) return", "else if (0) return"),
    ("if (on && on != w->active) bad = wrong(x->why, \"lanes part\");\n                else if (on)", "if (on)"),
    ("NEEDS(uses & READS_B, i->b);", ""),
    ("if (!(on >> from & 1)) return wrong(x->why, \"exchange with a lane that has left\");", ""),
    ("if (at % bytes) {", "if (0) {"),
]

# In fake_cuda.c, with the test that has to notice.
LIBRARY_MISTAKES = [
    ("if (shape[0] != 32 || shape[1] != 1 || shape[2] != 1)", "if (shape[0] != 32 || shape[2] != 1)", refusals),
    ("if (shared) return refuse", "if (0) return refuse", refusals),
    ("grid[0] != blocks || ", "grid[0] < blocks || ", refusals),
    ("grid[1] != 1 || grid[2] != 1)", "grid[1] != 1)", refusals),
    ("rows % 128 || rows > 1048576", "rows % 64 || rows > 1048576", refusals),
    ("inputs > 16384)", "inputs > 32768)", refusals),
    ("if (!params[i]) return", "if (!params[i] && i != 4) return", refusals),
    ("if (want[i].at % want[i].aligned) return", "if (i && want[i].at % want[i].aligned) return", refusals),
    ("if (i && want[i].at < want[0].at + want[0].bytes && want[0].at < want[i].at + want[i].bytes)", "if (0)", refusals),
    ("resolve_dev(c, want[i].at, want[i].bytes)", "resolve_dev(&ctxs[want[i].at >= DIE_ADDR_BASE[1]], want[i].at, want[i].bytes)", refusals),
    ("resolve_dev(c, want[i].at, want[i].bytes)", "resolve_dev(c, want[i].at, want[i].bytes / 2)", refusals),
    ("if (strcmp(digest, BLOOD_CUBIN)) {", "if (strcmp(digest, BLOOD_CUBIN) && m->entry_count != 10) {", images),
    ("if (v4_name(m->entries[i])) {", "if (0) {", images),
    ("&& (!m || m->kind != REVIEWED))", "&& !m)", images),
    ("if (s) s->issued_seq += 1;\n    return end(OK);", "return end(OK);", None),
]


def compiled(source, folder, *more):
    """A library from a changed copy of fake/."""
    os.makedirs(folder, exist_ok=True)
    out = f"{folder}/libcuda.so.1"
    subprocess.run(["clang", "-shared", "-fPIC", "-O2", "-ffp-contract=off", f"-DK80_BLOOD_CUBIN={digest(image())}", "-I", str(WORK / "cuda"),
                    *more, *source, "-lm", "-o", out], check=True)
    return out


def planted(kind, n):
    """Builds one mistake and gives what noticed it."""
    global CODE
    folder = f"{WORK}/tmp/mutant-{kind}-{n}"
    os.makedirs(f"{folder}/fake")
    os.symlink(WORK / "cuda", f"{folder}/cuda")
    for name in "fake_cuda.c", "sm37_cpu.c", "sm37_cpu.h":
        text = (WORK / "fake" / name).read_text()
        if name == ("sm37_cpu.c" if kind == "interpreter" else "fake_cuda.c"):
            old, new = (INTERPRETER if kind == "interpreter" else LIBRARY_MISTAKES)[n][:2]
            expect("planted mistake", text.count(old) == 1, f"{old!r} is there {text.count(old)} times")
            text = text.replace(old, new)
        Path(f"{folder}/fake/{name}").write_text(text)
    source = [f"{folder}/fake/{n}" for n in ("fake_cuda.c", "sm37_cpu.c")]
    if kind == "library":
        test = LIBRARY_MISTAKES[n][2]
        library = compiled(source, folder)
        if test is None:
            return attempt(lambda: pending(library))
        return attempt(lambda: test(library))
    CODE = f"{folder}/sm37.so"
    subprocess.run(["clang", "-shared", "-fPIC", "-O2", "-ffp-contract=off", source[1], "-lm", "-o", CODE], check=True)
    tests = [rounding] + [functools.partial(lockstep, k, 256, 128, True, 3) for k in ("fitq_input", "fitq_project_fq5p5", "fitq_project_fq2p5", "fitq_project_fq1p75")]
    tests += [extremes, handmade] + [functools.partial(damaged, k, "mutants", 12) for k in ("fitq_input", "fitq_project_fq5")]
    for test in tests:
        if why := attempt(test):
            return why
    return None


def attempt(test):
    try:
        test()
    except Wrong as e:
        return str(e)
    return None


def child_pending(library):
    """A launch is work on its stream, so nothing of the die can be freed before an event behind it is done."""
    c = card.Card(library)
    module = c.load(0, image())
    b = Bench(c, 0, jobs.Job("fq2", 128, 128, "pending"), module)
    refused = b.go(shared=512), c.cu.cuStreamDestroy_v2(c.stream[0])
    c.stream[0] = c.made("cuStreamCreate", 1)
    went = b.go(False), c.cu.cuMemFree_v2(b.at["y"])
    c.wait(0)
    b.free()
    c.call("cuModuleUnload", module)
    c.close()
    return refused, went


def pending(library=LIBRARY):
    said, _ = told("pending", library=library)
    expect("work on the stream", said == ((1, 0), (0, 1)), str(said))


def extremes():
    """Sums that overflow and infinities that cancel. The card has one NaN of its own, and both sides here say so."""
    name = "fitq_project_fq4"
    job = jobs.Job("fq4", 128, 128, "extremes")
    job.x = [(0x7F7FFFFF, 0xFF7FFFFF, 0x7F000000, 0x3F800000)[n % 4] for n in range(128)]
    out, buffers, words = setting(name, job)
    lib = card.Code(CODE)
    program, _ = lib.decode(code_of(name), registers(name))
    steps, stored = reference(jobs.program(code_of(name)), buffers, words, 1, 20_000)
    did, _, got = lib.run(program, words, 1, buffers, 20_000)
    expect("extremes", did == steps and got[out] == stored and 0x7FFFFFFF in stored)


def handmade():
    """Small programs that the kernels have no example of: with the reason why it has to stop, or with what lanes 0 to 31 store."""
    lib = card.Code(CODE)
    form = {name: base for name, base, _, _ in reversed(decode.FORMS)}
    PT, P0, NOT_P0 = 7 << 18, 0, 8 << 18

    def word(name, d=0, a=0, b=0, imm=0, guard=PT):
        return form[name] | guard | d << 2 | a << 10 | b << 23 | (imm & 0xFFFFFFFF) << 23
    lane = [word("S2R", 0, b=0x21), word("MOV32I", 2, imm=0x1000), word("MOV32I", 3, imm=1)]
    # P0 = lane > 7
    some = [word("MOV32I", 4, imm=7), form["ISETP.GT.U32.AND"] | PT | 0 << 10 | 4 << 23]
    at = [word("SHL", 5, 0, imm=2), form["IADD"] | PT | 2 << 2 | 2 << 10 | 5 << 23]
    leave = [word("EXIT")]
    cases = [
        ("R9 is read", lane + [word("LOP.OR", 1, 0, 9)] + leave),
        ("R9 is read", lane + [form["IADD"] | PT | 1 << 2 | 0 << 10 | 9 << 23] + leave),
        ("P0 is read", [word("EXIT", guard=P0)] + leave),
        ("lanes part", lane + some + [form["BRA"] | P0 | (0xFFFFF0 & 0xFFFFFF) << 23] + leave),
        ("exchange with a lane that has left", lane + some + [word("EXIT", guard=P0), form["SHFL.BFLY"] | PT | 6 << 2 | 16 << 23] + leave),
        ("two stores to out[0]", lane + [word("ST.E", 0, 2)] + leave),
        ("outside every buffer", lane + at + [word("ST.E", 0, 2, imm=4)] + leave),
        ("outside every buffer", lane + at + [word("ST.E", 0, 2, imm=-4)] + leave),
        ("not a multiple of 4", lane + at + [word("ST.E", 0, 2, imm=2)] + leave),
        ("which is in out", lane + at + [word("LD.E", 6, 2)] + leave),
        ("which this launch doesn't set", [form["MOV"] & 0 | 0x64C03C0000000002 | PT | (0x140 // 4) << 23] + leave),
        ("doesn't end", [form["BRA"] | PT | (0xFFFFF0 & 0xFFFFFF) << 23]),
        (list(range(32)), lane + at + [word("ST.E", 0, 2)] + leave),
        # Lanes 1 to 31 carry, then lanes 0 to 7 add again without one. The others keep theirs.
        ([int(k > 7) for k in range(32)], lane + at + some + [word("IADD32I", 6, 0, imm=-1) | 1 << 55, word("IADD32I", 6, 0, guard=NOT_P0) | 1 << 55,
         word("IADD.X", 7, 255, 255), word("ST.E", 7, 2)] + leave),
        # A shift by a register stops at 32.
        ([(0x80000001F0F0F0F0 >> min(2 * k, 32)) & 0xFFFFFFFF for k in range(32)], lane + at + [word("SHL", 1, 0, imm=1), word("MOV32I", 6, imm=0xF0F0F0F0),
         word("MOV32I", 8, imm=0x80000001), word("SHF.R", 7, 6, 1) | 8 << 42, word("ST.E", 7, 2)] + leave),
        # lane - 16 > 7 without a sign
        ([int(k < 16 or k > 23) for k in range(32)], lane + at + [some[0], word("IADD32I", 6, 0, imm=-16), form["ISETP.GT.U32.AND"] | PT | 6 << 10 | 4 << 23,
         word("MOV32I", 7, imm=0), word("MOV32I", 7, imm=1, guard=P0), word("ST.E", 7, 2)] + leave),
    ]
    for why, body in cases:
        while len(body) % 7:
            body = body + [form["NOP"] | PT]
        code = b"".join(jobs.struct.pack("<8Q", 8 << 56, *body[n:n + 7]) for n in range(0, len(body), 7))
        program, bad = lib.decode(code, 10)
        expect("handmade", program, f"{why}: {bad}")
        steps, said, got = lib.run(program, {0x28: 32}, 1, [("out", 0x1_0000_1000, bytes(128), True)], 1000)
        right = steps == 0 and why in said if isinstance(why, str) else steps > 0 and got["out"] == why
        expect("handmade", right, f"{why!r}: {steps} {said!r} {got['out']}")


# ---- All of it ----

def main():
    nodes = [n for n in os.listdir("/dev") if "nvidia" in n or n in ("dri", "kfd")]
    links = [line.split(":")[0].strip() for line in open("/proc/net/dev") if ":" in line]
    expect("sandbox", not nodes and links == ["lo"], f"{nodes} {links}")
    expect("the pinned image", digest(image()) == (HERE / "fitq37.sha256").read_text().split()[0])
    mutants = "--mutants" in sys.argv
    if mutants:
        tasks = [("planted", planted, (kind, n)) for kind, all_ in (("interpreter", INTERPRETER), ("library", LIBRARY_MISTAKES)) for n in range(len(all_))]
    else:
        tasks = [("forms, SHA-256 and the image", check_reading, ()), ("programs made by hand", handmade, ()), ("overflow and NaN", extremes, ()),
                 ("rounding mode of the caller", rounding, ())]
        tasks += [("every step as machine.py", lockstep, (k, 256, 128, True, 3)) for k in jobs.KERNELS]
        tasks += [("every step as machine.py", lockstep, (k, 128, 256, False, 0)) for k in jobs.KERNELS]
        tasks += [("one bit of the code changed", damaged, (k, n, 15)) for k in jobs.KERNELS for n in range(2)]
        tasks += [("both dies: NVIDIA's 45 digests on each", like_nvidia, ()), ("both dies: larger shapes and odd numbers", shapes, ()),
                  ("both dies: the reviewed v4c vectors", vectors, ()), ("the owner stops at a refusal", owner_refused, ()),
                  ("launches that are refused", refusals, ()), ("images and names", images, ()), ("work on the stream", pending, ()),
                  ("injected mistakes", injected, ())]
        if (WORK / "v4c.cubin").exists():
            tasks.append(("beside v4c and S30", beside, ()))
    failed, passed, tally = 0, collections.Counter(), collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for (what, _, args), future in [(t, pool.submit(t[1], *t[2])) for t in tasks]:
            try:
                got = future.result()
            except Exception as e:
                failed += 1
                print(f"FAIL {what} {args}: {type(e).__name__}: {e}", flush=True)
                continue
            if mutants:
                old = (INTERPRETER if args[0] == "interpreter" else LIBRARY_MISTAKES)[args[1]][0].split("\n")[0]
                failed += got is None
                print(f"{'ok  ' if got else 'MISSED'} {args[0]} {old[:90]}: {got and got[:110]}", flush=True)
                continue
            passed[what] += 1
            if isinstance(got, collections.Counter):
                tally += got
    for what, n in passed.items():
        print(f"ok   {what}" + (f", {n} runs" if n > 1 else ""))
    if tally:
        print(f"     changed bits: {dict(tally)}")
    print(f"{'FAILED' if failed else 'PASSED'}, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        sys.stdout.buffer.write(pickle.dumps(globals()[f"child_{sys.argv[2]}"](sys.argv[3])))
        sys.exit(0)
    sys.exit(main())
