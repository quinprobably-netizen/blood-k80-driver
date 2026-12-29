"""The test of the test card, inside box.sh, in the folder that check.sh laid out. Ends with status 1 at the first thing that is wrong.

  check.py             the fake and the card behind a small program of ours
  check.py --blood     builds the Blood worker on the fake, with the card and without, and as it ships, and compares them
  check.py --mutants   plants mistakes in device.py and sees that a test notices
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
from pathlib import Path
import pickle
import random
import re
import struct
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VERIFY = ROOT / "projection/verify"
sys.path[:0] = [str(HERE), str(VERIFY)]
import decode
import device
import jobs
import machine

device.machine, device.decode = machine, decode
TOOL, PLANNER, DECODER, CARD = str(ROOT / "fitq37"), str(ROOT / "fitq37-plan"), str(ROOT / "decoder-math"), str(ROOT / "card.so")
KERNELS = subprocess.run([TOOL, "kernels"], capture_output=True, check=True).stdout.decode().split()
FORMATS = [k.removeprefix("fitq_project_") for k in KERNELS if k.startswith("fitq_project_") and k.removeprefix("fitq_project_") in jobs.WORDS]
TWO = ["fitq_input2"] + [f"fitq_project2_{f}" for f in FORMATS]
if not set(TWO) <= set(subprocess.run([TOOL, "pairs"], capture_output=True).stdout.decode().split()):
    raise SystemExit("FAILED: this fitq37 has no kernels for two vectors")
CODES = {k: subprocess.run([TOOL, "code", k], capture_output=True, check=True).stdout for k in ["fitq_input"] + [f"fitq_project_{f}" for f in FORMATS] + TWO}
REGISTERS = {k: int(re.search(rb"(\d+) registers", subprocess.run([TOOL, "listing", k], capture_output=True, check=True).stdout)[1]) for k in CODES}
REPORT = re.compile(rb"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)")


def expect(what, right, more=""):
    if not right:
        raise SystemExit(f"FAILED: {what} {more}".rstrip())


# ---- One run of the client ----

def part(job, die=0, format=None, second=None):
    """One projection for the client. With the x of `second` behind its own it is for two vectors."""
    return {"die": die, "format": format or job.code, "rows": job.rows, "inputs": job.inputs, "mask": job.mask, "vectors": 2 if second else 1,
            "x": jobs.pack(job.x + (second.x if second else [])),
            **{n: jobs.pack(getattr(job, n)) for n in ("streams", "row_scales", "input_signs", "output_signs")}}


def another(job, seed, spread=0):
    """The same matrix with the x of another token."""
    other = copy.copy(job)
    other.x = jobs.Job(job.code, job.rows, job.inputs, seed, spread=spread).x
    return other


def run(parts, env=None, timeout=60, resident=False, **spoil):
    data = pickle.dumps({"codes": CODES, "registers": REGISTERS, "projections": parts, "resident": resident, **spoil})
    return device.run([sys.executable, "-IB", HERE / "client.py", CARD, PLANNER], data, {"FAKE_DRM_REPORT": "1", **(env or {})}, timeout)


def answer(job):
    """Scratch and y as the compiler's own scalar reference has them, as bytes."""
    scratch = jobs.oracle(TOOL, "fitq_input", job)
    return jobs.pack(scratch[:job.inputs + job.inputs // 128]), jobs.pack(jobs.oracle(TOOL, f"fitq_project_{job.code}", job, scratch))


def digest(data):
    return device.hashlib.sha256(data).hexdigest()


def good(what, p, want, launches=None):
    counts = REPORT.search(p.stderr)
    expect(what, p.returncode == 0 and p.stdout == want, f"status {p.returncode}, {len(p.stdout)} bytes of {len(want)}, {p.stderr.decode()}")
    expect(what, counts and not any(map(int, counts.groups()[1:3] + counts.groups()[4:])), p.stderr.decode())
    expect(what, not p.unfired and (launches is None or len(p.launches) == launches), f"{len(p.launches)} launches, unfired {p.unfired}")
    expect(what, all(x["error"] is None for x in p.launches), p.launches)


def refused(what, p, text, status=1, fired=True):
    """Nothing is published, and for the reason that was planted."""
    said = p.stderr.decode()
    expect(what, p.returncode == status and p.stdout == b"" and text in said, f"status {p.returncode}, {len(p.stdout)} bytes, not {text!r} but {said}")
    expect(what, not fired or not p.unfired, f"never happened: {p.unfired}")


SMALL = jobs.Job(FORMATS[0], 128, 128, "small")
# The decoder operations in the order of their tags.
OPS = ("dot", "mix", "scale", "rank", "gather")
PLAN = subprocess.run([PLANNER, SMALL.code], capture_output=True, check=True, input=struct.pack("<2I", 128, 128) + b"".join(
    struct.pack("<2Q", n + 2 << 33, size) for n, size in enumerate([len(SMALL.streams) * 4, 512, 16, 16, 128, 512, 512, 1024] + 2 * [1 << 16, 512, 256]))).stdout


def witnessed(what, launches, job, want, die):
    """The records of an input and a projection launch: what was read and stored of each vector, to the byte, and of both together."""
    streams = 4 * jobs.WORDS[job.code] * (job.rows // 16) * (job.inputs // 16)
    each, sums = 4 * (job.inputs + 128), len(want[0][0])
    once = [{"input_signs": [0, job.inputs // 8]},
            {"streams": [0, streams], "row_scales": [0, 4 * job.rows], "output_signs": [0, job.rows // 8]} | ({"mask": [0, job.rows]} if job.mask else {})]
    for n, (x, kind, reads, length, output, step) in enumerate(((launches[0], "input", "x", 4 * job.inputs, "scratch", each),
                                                                (launches[1], "project", "scratch", sums, "y", 4 * job.rows))):
        parts, start = [w[n] for w in want], x["arguments"][output]
        last = (len(want) - 1) * (each if reads == "scratch" else length)
        expect(what, (x["kind"], x["die"], x["rows"], x["inputs"], x["registers"]) == (kind, die, job.rows, job.inputs, x["used"]), x)
        expect(what, x["tokens"] == [{"loaded": {reads: [0, length]}, "stored": len(d) // 4, "out": start + k * step, "words": len(d) // 4, "sha256": digest(d)}
                                     for k, d in enumerate(parts)], x)
        expect(what, x["loaded"] == once[n] | {reads: [0, last + length]}, x)
        expect(what, (x["out"], x["words"], x["sha256"]) == (start, sum(map(len, parts)) // 4, digest(b"".join(parts))), x)


class Bench:
    """One launch in memory made here, without client and fake. Each buffer has pages of its own in the file and starts at a multiple of
    8 GiB. A test may move the pointers in `at`, change `words` of the bank and take pages away before it runs."""

    def __init__(self, code, registers, blocks, buffers, words):
        self.registers, self.blocks, self.words = registers, blocks, {0x28: 32, 0x2C: 1, **words}
        self.at, self.start, self.maps, self.data = {}, {}, [], bytearray()
        for n, (name, data) in enumerate({**buffers, "code": code + bytes(256), "stack": bytes(13 * 0x20000), "bank": bytes(512), "qmd": PLAN[:256]}.items()):
            self.at[name], self.start[name] = n + 2 << 33, len(self.data)
            self.maps.append([self.at[name], len(data) + 4095 & ~4095, len(self.data), n, 0])
            self.data += data + bytes(-len(data) % 4096)

    def page(self, name, n, source=None, other=0):
        """Takes page `n` of a buffer out of the address space, or puts page `other` of `source` there."""
        m = next(m for m in self.maps if m[0] == self.at[name])
        at, size, offset, buffer, video = m
        self.maps.remove(m)
        for low, high in ((0, 4096 * n), (4096 * (n + 1), size)):
            if low < high:
                self.maps.append([at + low, high - low, offset + low, buffer, video])
        if source:
            self.maps.append([at + 4096 * n, 4096, self.start[source] + 4096 * other, list(self.start).index(source), 0])
        return self

    def run(self):
        """The record, and everything that is in the file afterwards. `data` has what was there before."""
        qmd = list(struct.unpack("<64I", PLAN[:256]))
        qmd[12], qmd[29], qmd[30], qmd[46] = self.blocks, self.at["bank"] & 0xFFFFFFFF, qmd[30] & ~0xFF | self.at["bank"] >> 32, self.registers << 24
        struct.pack_into("<64I", self.data, self.start["qmd"], *qmd)
        struct.pack_into("<8Q", self.data, self.start["bank"] + 0x140, *(self.at.get(role, 0) for role in device.ROLES))
        for offset, word in self.words.items():
            struct.pack_into("<I", self.data, self.start["bank"] + offset, word)
        file, said = os.memfd_create("bench"), {"faults": [], "error": None}
        with os.fdopen(file, "r+b") as f:
            f.write(self.data)
            f.flush()
            space = device.Space(file, len(self.data), [tuple(m) for m in self.maps])
            try:
                device.compute(space, (0, 0, 0, 0, self.at["code"], self.at["qmd"], self.at["stack"], 0x20000, len(self.data), len(self.maps), 0), [], said)
            except machine.Fault as e:
                said["error"] = str(e)
            space.file.close()
            f.seek(0)
            return said, f.read()

    def found(self, after, name, size):
        return after[self.start[name]:self.start[name] + size]


def bench(launch, job, second=None, program=None):
    """The input launch (0) or the projection (1) of a job in a Bench, for one vector or two."""
    both = [job] + ([second] if second else [])
    name = program or (f"fitq_project{'2' if second else ''}_{job.code}" if launch else f"fitq_input{'2' if second else ''}")
    sums = [w for j in both for w in jobs.oracle(TOOL, "fitq_input", j)]
    buffers = {r: jobs.pack(getattr(job, r)) for r in ("streams", "row_scales", "input_signs", "output_signs")} | ({"mask": job.mask} if job.mask else {})
    buffers |= {"x": jobs.pack([w for j in both for w in j.x]), "y": jobs.pack([jobs.FILL] * (job.rows * len(both) + 128)),
                "scratch": jobs.pack(sums if launch else [jobs.FILL] * len(sums))}
    return Bench(CODES[name], REGISTERS[name], (job.rows if launch else job.inputs) // 128, buffers, {0x180: job.rows, 0x184: job.inputs, 0x18C: 2 if second else 0})


# ---- What must come out right ----

def shapes():
    """Every format, both dies, with a mask and without, fresh buffers and buffers that stay."""
    count = 0
    for resident in (False, True):
        for n, code in enumerate(FORMATS):
            first = jobs.Job(code, 256, 384, "a", mask=n % 2 == 0)
            second = jobs.Job(code, 256, 384, "b", mask=n % 2 == 1, spread=3)
            other = jobs.Job(code, 128, 256, "c")
            # The next token: only x is new. Then the first one again.
            token = copy.copy(first)
            token.x = jobs.Job(code, 256, 384, "token").x
            line = [(first, 0), (second, 1), (token, 0), (other, 0), (first, 0), (second, 0), (token, 1)]
            want = [answer(j) for j, _ in line]
            p = run([part(j, d) for j, d in line], resident=resident)
            good(f"{code} resident={resident}", p, b"".join(y for _, y in want), 2 * len(line))
            for k, (job, die) in enumerate(line):
                a, b = p.launches[2 * k:2 * k + 2]
                size = 4 * jobs.WORDS[code]
                expect("record", (a["kind"], b["kind"], a["die"], b["die"]) == ("input", "project", die, die), (a, b))
                expect("record", a["sha256"] == digest(want[k][0]) and b["sha256"] == digest(want[k][1]), (a, b))
                expect("record", (a["words"], b["words"]) == (job.inputs + job.inputs // 128, job.rows), (a, b))
                expect("record", a["code"] != b["code"] and a["arguments"]["scratch"] == a["out"] == b["arguments"]["scratch"], (a, b))
                # What was read, to the byte. All of the streams and nothing behind them.
                reads = {"streams": [0, job.rows // 16 * (job.inputs // 16) * size], "scratch": [0, len(want[k][0])], "row_scales": [0, 4 * job.rows],
                         "output_signs": [0, job.rows // 8]} | ({"mask": [0, job.rows]} if job.mask is not None else {})
                expect("reads", b["loaded"] == reads and a["loaded"] == {"x": [0, 4 * job.inputs], "input_signs": [0, job.inputs // 8]}, (a, b))
            expect("registers", all(x["registers"] == x["used"] for x in p.launches), p.launches)
            expect("tokens", want[0][1] != want[2][1], code)
            count += len(line)
    print(f"{count} projections in {', '.join(FORMATS)} on two dies give every bit of the Blood reference, scratch too. They read no byte too many, and each descriptor gives exactly the registers that the code uses")


def pairs():
    """Two tokens in one pair of launches, in every format, between launches for one: the bits that each token has by itself."""
    def one(n):
        code = FORMATS[n]
        a, b = jobs.Job(code, 256, 384, "a", mask=n % 2 == 0), jobs.Job(code, 128, 256, "b", mask=n % 2 == 1, spread=3)
        line = [((a, another(a, 1)), 0), ((b, another(b, 2, 3)), 1), ((another(a, 1),), 0), ((another(a, 3), a), 1), ((another(b, 2, 3), b), 0)]
        want = [[answer(j) for j in both] for both, _ in line]
        for resident in (False, True):
            p = run([part(both[0], die, second=both[1] if both[1:] else None) for both, die in line], timeout=120, resident=resident)
            good(f"two vectors in {code}, resident={resident}", p, b"".join(y for both in want for _, y in both), 2 * len(line))
            for k, (both, die) in enumerate(line):
                witnessed(f"record {k} of {code}", p.launches[2 * k:2 * k + 2], both[0], want[k], die)
        return 2 * sum(len(both) == 2 for both, _ in line)
    with ThreadPoolExecutor(4) as pool:
        count = sum(pool.map(one, range(len(FORMATS))))
    # Large enough for several processes to share the blocks.
    job = jobs.Job("fq2", 768, 1024, "helpers", mask=False)
    both = [job, another(job, "more")]
    want = [answer(j) for j in both]
    p = run([part(job, 1, second=both[1])])
    good("two vectors for several processes", p, want[0][1] + want[1][1], 2)
    witnessed("several processes", p.launches, job, want, 1)
    # The weights are taken apart once for both.
    one = run([part(job, 1)])
    share = p.launches[1]["steps"] / 2 / one.launches[1]["steps"]
    expect("steps", share < 0.75, share)
    print(f"{count + 1} times two vectors in one projection, in {len(FORMATS)} formats on two dies: both have every bit of the scalar reference, and the record says for each "
          f"what was read and stored. In fq2 a vector takes {share:.0%} of the instructions that it takes alone")


def helpers():
    """Large enough for several processes to share the blocks."""
    job = jobs.Job("fq2", 768, 1024, "helpers", mask=False)
    expect("helpers", job.rows // 128 * job.inputs >= 4096, "too small a case")
    scratch, y = answer(job)
    p = run([part(job, 1)])
    good("helpers", p, y, 2)
    expect("helpers", [x["sha256"] for x in p.launches] == [digest(scratch), digest(y)] and p.launches[1]["blocks"] == 6, p.launches)
    print("768 rows by 1024 inputs, six blocks shared by several processes: every bit of the reference")


def fixtures(code):
    """The vectors of the v4c C++ code, which a K80 passed for the plain formats."""
    fields, meta = {}, {}
    lines = iter((VERIFY / f"vectors/{code}.txt").read_text().splitlines())
    for line in lines:
        head = line.split()
        if head[:1] == ["meta"]:
            meta[head[1]] = int(head[2]) if head[2].isdigit() else head[2]
        if head[:1] == ["data"]:
            words = []
            while len(words) < int(head[3]):
                words += [int(x, 16) for x in next(lines).split()]
            fields[head[1]] = bytes(words) if head[2] == "u8" else jobs.pack(words)
    for side in ("d0", "d1"):
        first, rows = meta[f"{side}.first_row"], meta[f"{side}.rows"]
        yield {"die": int(side[1]), "format": code, "rows": rows, "inputs": meta["n_in"], "vectors": 1, "x": fields["x"], "streams": fields[f"{side}.upload"],
               "input_signs": fields["input_signs"], "row_scales": fields["scales"][4 * first:4 * (first + rows)],
               "output_signs": fields["output_signs"][first // 8:(first + rows) // 8],
               "mask": fields["mask"][first:first + rows] if meta["masked"] else None}, fields[f"{side}.y"]


def vectors():
    worst, count = 0, 0
    for code in FORMATS:
        if not (VERIFY / f"vectors/{code}.txt").exists():
            print(f"no vectors for {code}")
            continue
        both = list(fixtures(code))
        p = run([x for x, _ in both])
        want = b"".join(y for _, y in both)
        expect(f"vectors {code}", p.returncode == 0 and len(p.stdout) == len(want), p.stderr.decode())
        got, true = (struct.unpack(f"<{len(d) // 4}f", d) for d in (p.stdout, want))
        off = math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(got, true)) / math.fsum(b * b for b in true))
        expect(f"vectors {code}", off < 1e-4, off)
        worst, count = max(worst, off), count + 1
    print(f"v4c vectors: both halves of {count} formats, relative L2 error at most {worst:.2g}")


def damaged(job, launch, role, byte, bit):
    """y of one vector as the reference has it if this bit changes just before a launch."""
    other = copy.copy(job)
    scratch = jobs.oracle(TOOL, "fitq_input", job)
    if role == "scratch":
        data = bytearray(jobs.pack(scratch))
        data[byte] ^= 1 << bit
        scratch = jobs.unpack(bytes(data))
    else:
        data = bytearray(job.mask if role == "mask" else jobs.pack(getattr(job, role)))
        data[byte] ^= 1 << bit
        setattr(other, role, bytes(data) if role == "mask" else jobs.unpack(bytes(data)))
        if launch == 0:
            scratch = jobs.oracle(TOOL, "fitq_input", other)
    return jobs.pack(jobs.oracle(TOOL, f"fitq_project_{job.code}", other, scratch))


def memory_is_read():
    """A bit that changes in the card's memory, behind the program's back, has to change the answer as the reference says."""
    job = jobs.Job(FORMATS[-1], 128, 256, "flips")
    job.mask = bytes([1] * 128)
    r = random.Random(5)
    cases = []
    for launch, role in [(0, "x"), (0, "input_signs"), (1, "streams"), (1, "row_scales"), (1, "output_signs"), (1, "mask"), (1, "scratch")]:
        words = 256 + 2 if role == "scratch" else len(getattr(job, role))
        for _ in range(3):
            if role in ("x", "row_scales", "scratch"):
                # Only the fraction of a number, so that it stays an ordinary one.
                cases.append((launch, role, 4 * r.randrange(words) + r.randrange(3), r.randrange(7)))
            else:
                cases.append((launch, role, r.randrange(words if role == "mask" else 4 * words), r.randrange(8)))
    cases.append((1, "mask", 77, 0))
    plain = answer(job)[1]

    def one(case):
        launch, role, byte, bit = case
        want = damaged(job, *case)
        # The client compares its buffers before and after, so it has to be told that this one changes.
        p = run([part(job)], {"FITQ_TEST_FAULTS": f"{launch}:before:{role}:{byte}:{bit}"}, changes=True)
        good(f"flip {case}", p, want, 2)
        # A mask byte of another value than 0 still means 1.
        return want != plain
    with ThreadPoolExecutor(4) as pool:
        changed = list(pool.map(one, cases))
    seen = {c[1] for c, moved in zip(cases, changed) if moved}
    expect("flips", seen == {c[1] for c in cases}, f"no flip of {({c[1] for c in cases} - seen)} changed anything")
    print(f"{len(cases)} bits flipped in the card's memory just before a launch: always the reference's answer for the flipped input, {sum(changed)} differ from the plain one")


def one_of_two():
    """A bit in x or scratch of one vector changes the answer for that one alone. A bit in what they share changes both."""
    job = jobs.Job(FORMATS[-1], 128, 256, "flips")
    job.mask = bytes([1] * 128)
    both = [job, another(job, "flips too")]
    plain = [answer(j)[1] for j in both]
    x, scratch, sums = 4 * 256, 4 * (256 + 128), 4 * (256 + 2)
    cases = [(0, "x", 4 * 17 + 1, 5, [0]), (0, "x", x + 4 * 17 + 1, 5, [1]), (0, "x", 2 * x - 2, 5, [1]), (1, "scratch", 4 * 30 + 1, 6, [0]), (1, "scratch", scratch + 4 * 30 + 1, 6, [1]),
             (1, "scratch", scratch + sums - 2, 6, [1]), (1, "scratch", sums, 6, []), (1, "scratch", scratch - 1, 6, []), (1, "scratch", scratch + sums, 6, []),
             (0, "input_signs", 9, 2, [0, 1]), (1, "streams", 1001, 1, [0, 1]), (1, "row_scales", 4 * 77 + 2, 3, [0, 1]), (1, "output_signs", 5, 7, [0, 1]), (1, "mask", 77, 0, [0, 1])]

    def one(case):
        launch, role, byte, bit, hit = case
        each = {"x": x, "scratch": scratch}.get(role, 0)
        want = [damaged(j, launch, role, byte - n * each, bit) if n in hit else plain[n] for n, j in enumerate(both)]
        p = run([part(job, second=both[1])], {"FITQ_TEST_FAULTS": f"{launch}:before:{role}:{byte}:{bit}"}, changes=True)
        good(f"flip {case} in two vectors", p, want[0] + want[1], 2)
        expect(f"flip {case} in two vectors", [n for n in (0, 1) if want[n] != plain[n]] == hit, "changes another answer than it should")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, cases))
    print(f"{len(cases)} bits flipped before a launch for two vectors: only the vector that owns the bit has another answer, the reference's, and both if they share it. The gap between them counts for neither")


def alone(code, name, job, scratch, at):
    """The interpreter by itself, on buffers of our own at the addresses that a launch had. None if it stops."""
    memory = machine.Memory()
    # A changed instruction can take one argument for another, so all of them are there.
    for role in ("streams", "row_scales", "input_signs", "output_signs", "mask", "x", "scratch"):
        data = scratch if role == "scratch" else getattr(job, role)
        if data is not None:
            memory.add(role, at[role], data if role == "mask" else jobs.pack(data))
    memory.add("y", at["y"], jobs.pack([jobs.FILL] * job.rows), True)
    words = [w for role in device.ROLES for w in (at[role] & machine.M32, at[role] >> 32)]
    try:
        for n in range(job.rows // 128):
            machine.launch(jobs.program(code), memory, words + [job.rows, job.inputs], (n, 0))
    except (SystemExit, machine.Fault, LookupError, ArithmeticError, ValueError):
        return None
    y = memory.words("y")
    return None if jobs.FILL in y else jobs.pack(y)


def code_is_read():
    """Flipped bits of the code: the same answer or the same refusal as the interpreter gives for that code by itself."""
    # Most loops without an end are as good as endless after this many steps.
    machine.Warp.run.__defaults__ = (30000,)
    name = f"fitq_project_{SMALL.code}"
    scratch = jobs.oracle(TOOL, "fitq_input", SMALL)
    plain = answer(SMALL)[1]
    r = random.Random(11)
    # Up to the last EXIT. What is behind it only fills the section, and the card never looks at it.
    end = max(at for at, op, *_ in jobs.program(CODES[name]).code if op == "EXIT") + 8
    cases = [(8 * n + r.randrange(8), r.randrange(8)) for n in r.sample([n for n in range(end // 8) if n % 8], 60)]

    def one(case):
        byte, bit = case
        code = bytearray(CODES[name])
        code[byte] ^= 1 << bit
        p = run([part(SMALL)], {"FITQ_TEST_FAULTS": f"1:before:code:{byte}:{bit}"}, changes=True)
        want = alone(bytes(code), name, SMALL, scratch, p.launches[1]["arguments"])
        if want is not None and p.returncode == 0:
            expect(f"code {case}", p.stdout == want, "another answer than the interpreter alone")
            return "same" if want == plain else "other"
        # The card also stops for registers beyond the descriptor's and for loads from its own output, and says so.
        expect(f"code {case}", p.returncode == 1 and not p.stdout and (want is None or p.launches[1]["error"]), p.stderr.decode())
        return "refused"
    p = run([part(SMALL)], {"FITQ_TEST_FAULTS": f"1:before:code:{end + 15}:3"}, changes=True)
    good("a bit behind the code", p, plain, 2)
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(one, cases))
    expect("code", got.count("refused") > 5 and got.count("other") > 5, got)
    print(f"{len(cases)} bits flipped in the code in the card's memory: {got.count('other')} other answers, as the interpreter gives alone, "
          f"{got.count('refused')} refused, {got.count('same')} without effect")


# ---- What must be refused ----

def windows():
    """The extents that the eight arguments may be used in, over a memory made here."""
    memory = os.memfd_create("windows")
    os.ftruncate(memory, 1 << 20)
    base = 1 << 32
    # Streams in two buffers that lie side by side, the rest in one buffer behind them. In between is a hole.
    space = device.Space(memory, 1 << 20, [(base, 8192, 0, 0, 0), (base + 8192, 4096, 65536, 2, 0), (base + 16384, 65536, 131072, 1, 0)])
    at = dict(zip(device.ROLES, [base + 256, *(base + 16384 + n for n in (0, 1024, 1280, 1536, 2048, 4096, 8192))]))
    bank = bytearray(512)
    struct.pack_into("<8Q2I", bank, 0x140, *at.values(), 256, 384)
    _, rows, inputs, found = device.arguments(space, bytes(bank), ())
    sizes = {"row_scales": 1024, "input_signs": 48, "output_signs": 32, "mask": 256, "x": 1536, "y": 1024, "scratch": 2048}
    want = [("streams", at["streams"], base + 256, base + 8192, 256), ("streams", at["streams"], base + 8192, base + 12288, 65536)]
    want += [(n, at[n], at[n], at[n] + size, 131072 + at[n] - base - 16384) for n, size in sizes.items()]
    expect("windows", (rows, inputs) == (256, 384) and sorted(found) == sorted(want), found)
    space.write(base + 8190, b"abcd")
    expect("windows", os.pread(memory, 2, 8190) + os.pread(memory, 2, 65536) == b"abcd" == space.read("", base + 8190, 4), "a write over two mappings")
    m = device.Memory(space.file, found)
    for what, use in {"end": lambda: m.load(at["x"] + 1536, 4), "start": lambda: m.load(at["scratch"] - 4, 4), "crossing": lambda: m.load(at["mask"] + 248, 16),
                      "odd": lambda: m.load(at["x"] + 2, 4), "behind y": lambda: m.store(at["y"] + 1024, [1]), "hole": lambda: m.load(base + 12288, 4)}.items():
        try:
            use()
        except machine.Fault:
            continue
        expect("windows", False, f"{what} was let through")
    m.store(at["y"], [1, 2])
    try:
        m.store(at["y"] + 4, [3])
        expect("windows", False, "two stores to one place")
    except machine.Fault:
        pass
    expect("windows", m.stored == {at["y"]: 1, at["y"] + 4: 2} and space.read("", at["y"], 8) == bytes(8), "stored before the end")
    os.close(memory)
    print("arguments end where the launch says, over split mappings too, and stores wait for the end")


def two_windows():
    """The same for two vectors, without a launch: where each one ends, what overlaps, and which marks and sizes there are."""
    memory = os.memfd_create("windows")
    os.ftruncate(memory, 1 << 20)
    base = 1 << 32
    # x goes over two mappings of buffer 1. y begins in buffer 2, which ends in the middle of y[1], and buffer 3 lies right behind.
    maps = [(base, 4096, 0, 1, 0), (base + 4096, 4096, 65536, 1, 0), (base + (1 << 20), 8192, 131072, 2, 0), (base + (1 << 20) + 8192, 8192, 196608, 3, 0),
            (base + (2 << 20), 65536, 262144, 4, 0)]
    space = device.Space(memory, 1 << 20, maps)
    x, y, rest = base + 1024, base + (1 << 20) + 2048, base + (2 << 20)
    at = dict(zip(device.ROLES, (rest, rest + 32768, rest + 40960, rest + 41088, 0, x, y, rest + 49152)))
    rows, inputs = 1024, 512

    def bank(mark=2, tag=0, rows=rows, inputs=inputs, **other):
        out = bytearray(512)
        struct.pack_into("<8Q5I", out, 0x140, *(at | other).values(), rows, inputs, 0, mark, tag)
        return bytes(out)

    def refused(what, use, text=""):
        try:
            use()
        except machine.Fault as e:
            return expect("two windows", text in str(e), f"{what}: {e}")
        expect("two windows", False, f"{what} was let through")

    _, _, _, found = device.arguments(space, bank(), ())
    file = {n: offset - start for start, _, offset, n, _ in (maps[0], maps[2], maps[4])}
    want = [("streams", rest, rest, rest + 32768, 262144), ("row_scales", rest + 32768, rest + 32768, rest + 36864, 294912),
            ("input_signs", rest + 40960, rest + 40960, rest + 41024, 303104), ("output_signs", rest + 41088, rest + 41088, rest + 41216, 303232),
            ("x[0]", x, x, x + 2048, file[1] + x), ("x[1]", x + 2048, x + 2048, base + 4096, file[1] + x + 2048), ("x[1]", x + 2048, base + 4096, x + 4096, 65536),
            ("y[0]", y, y, y + 4096, file[2] + y), ("y[1]", y + 4096, y + 4096, base + (1 << 20) + 8192, file[2] + y + 4096),
            ("scratch[0]", rest + 49152, rest + 49152, rest + 51712, file[4] + rest + 49152), ("scratch[1]", rest + 51712, rest + 51712, rest + 54272, file[4] + rest + 51712)]
    expect("two windows", sorted(found) == sorted(want), found)
    m = device.Memory(space.file, found, device.twice(at, rows, inputs))
    m.load(x + 2032, 16), m.load(x + 2048, 16), m.load(x + 4080, 16), m.store(y + 4080, [1] * 4), m.store(y + 4096, [2] * 4)
    expect("two windows", (m.loaded, m.outputs) == ({"x[0]": [2032, 2048], "x[1]": [0, 2048]}, {"y[0]": 4, "y[1]": 4}), (m.loaded, m.outputs))
    refused("behind x[1]", lambda: m.load(x + 4096, 4), "outside every argument")
    refused("the buffer behind y's", lambda: m.store(base + (1 << 20) + 8192, [1]), f"byte {8192 - 2048 - 4096} of y[1], where its buffer is not mapped")
    refused("behind y[1]", lambda: m.store(y + 8192, [1]), "outside every argument")
    # A pointer that is off by eight puts sixteen bytes across the border of two vectors.
    odd = device.Memory(space.file, device.arguments(space, bank(x=x + 8), ())[3])
    refused("across two vectors", lambda: odd.load(x + 2048, 16), "outside every argument")
    # One vector has room for all of these. The second one runs into them.
    for what, move in {"y in x[1]": {"y": x + 2048}, "signs in x[1]": {"input_signs": x + 4092}, "scales in y[1]": {"row_scales": y + 4096}, "mask in scratch[1]": {"mask": at["scratch"] + 2560},
                       "streams in y[1]": {"streams": y + 8176}}.items():
        device.arguments(space, bank(mark=0, **move), ())
        refused(what, lambda: device.arguments(space, bank(**move), ()), "overlap")
    refused("two in one place", lambda: device.arguments(space, bank(y=x), ()), "overlap")
    for mark in (1, 3, 4, 0x80000002, 0xFFFFFFFF):
        refused(f"mark {mark}", lambda: device.vectors(bank(mark)), f"{mark} vectors")
        # The decoder counts the rows of Gather there.
        expect("marks", device.vectors(bank(mark, 5)) == 1, mark)
    expect("marks", (device.vectors(bank(0)), device.vectors(bank(2)), device.vectors(bank(2, 5))) == (1, 2, 1))
    expect("sizes", device.vectors(bank(rows=1 << 20, inputs=1 << 14)) == 2 == device.vectors(bank(rows=128, inputs=128)))
    for r, n in ((0, 128), (128, 0), (64, 128), (128, 64), (129, 128), (128, 160), ((1 << 20) + 128, 128), (128, (1 << 14) + 128), (1 << 31, 128), (128, 1 << 31)):
        refused(f"{r} by {n}", lambda: device.vectors(bank(rows=r, inputs=n)), "two vectors of")
        expect("sizes", device.vectors(bank(0, rows=r, inputs=n)) == 1, (r, n))
    os.close(memory)
    print("two vectors end where their own sizes and their buffer say. Other marks, other sizes and arguments that overlap are refused")


def descriptors():
    """Each bit of a real descriptor, without a launch."""
    for op, args, want in [("ST.E.128", "[R2+0x10], R4", 7), ("LD.E.128", "R4, [R20-0x10]", 21), ("LD.E", "R3, [R8]", 9), ("LDS.128", "R12, [R0]", 15),
                           ("FFMA", "R1, RZ, R30, -R2", 30), ("S2R", "R0, SR_CTAID.X", 0), ("BRA", "0x1c0", -1), ("MOV", "RZ, c[0x0][0x44]", -1)]:
        expect("registers", device.registers(op, args) == want, (op, args, device.registers(op, args)))
    caught = 0
    for data in (PLAN[:256], PLAN[792:792 + 256]):
        blocks, bank, registers = device.descriptor(data)
        for bit in range(2048):
            bad = bytearray(data)
            bad[bit // 8] ^= 1 << bit % 8
            try:
                now = device.descriptor(bytes(bad))
            except machine.Fault:
                caught += 1
                continue
            expect("descriptor", now != (blocks, bank, registers), f"bit {bit} goes unseen")
    print(f"descriptors: of 4096 flipped bits {caught} are refused, the others change the grid, the bank's address or the registers")


def wrong_pairs():
    """Launches for two vectors with wrong marks, sizes and addresses. Each is refused with every byte as it was, and the record keeps
    what the code had done until then."""
    small = SMALL, another(SMALL, "second")
    # The second vector starts a page of its own in y of 1024 rows, x of 1024 inputs and scratch of 896.
    tall, wide, odd = ((j, another(j, "second")) for j in (jobs.Job(SMALL.code, r, n, "pages") for r, n in ((1024, 128), (128, 1024), (128, 896))))
    count = 0

    def case(what, b, text, ran=True):
        nonlocal count
        said, after = b.run()
        expect(what, said["error"] and text in said["error"], said)
        expect(what, after == b.data, "and yet something was written")
        expect(what, ("steps" in said) == ran and all((t["words"], t["out"]) == (0, 0) for t in said["tokens"]) and len(said["tokens"]) == (2 if ran else 0), said)
        count += 1
        return said

    for launch in (0, 1):
        for mark in (1, 3, 4, 0x80000002, 0xFFFFFFFF):
            for both in (small, small[:1]):
                b = bench(launch, *both)
                b.words[0x18C] = mark
                case(f"mark {mark} in {launch}", b, f"a projection for {mark} vectors", False)
        for offset, words in ((0x180, (0, 64, 129, (1 << 20) + 128)), (0x184, (0, 64, 129, (1 << 14) + 128))):
            for word in words:
                b = bench(launch, *small)
                b.words[offset] = word
                case(f"{word} at {offset:#x} in {launch}", b, "two vectors of", False)
        # y begins where one x or scratch would end, and the second one is there.
        for role, behind in (("x", 4 * 128), ("scratch", 4 * 256)):
            b = bench(launch, *small)
            b.at["y"] = b.at[role] + behind
            said = case(f"y in {role}[1] in {launch}", b, "overlap", False)
            expect("overlap", f"{role}[1]" in said["error"] and "y[0]" in said["error"], said)
    for launch, both, role, output in ((0, wide, "x", "scratch"), (0, odd, "scratch", "scratch"), (1, odd, "scratch", "y"), (1, tall, "y", "y")):
        # Nothing where a vector should be, or another buffer. If the first one is in that buffer, the second is where it doesn't go on.
        for page, source, lost in ((0, None, 0), (1, None, 1), (0, "row_scales", 1), (1, "row_scales", 1)):
            said = case(f"page {page} of {role} is {source} in {launch}", bench(launch, *both).page(role, page, source), f"byte 0 of {role}[{lost}], where its buffer is not mapped")
            first, second = (t["stored"] for t in said["tokens"])
            expect("before the hole", second == 0 and (first > 0) == (lost == 1 and role == output), said)
    # Both vectors of the output on one page of memory, or one of them on what the launch reads.
    for launch, both, role, source in ((0, odd, "scratch", "scratch"), (1, tall, "y", "y")):
        said = case(f"{role} on itself", bench(launch, *both).page(role, 1, source), f"{role}[1] and {role}[0] share memory")
        expect(f"{role} on itself", said["tokens"][0]["stored"] == said["tokens"][1]["stored"] > 0, said)
    b = bench(0, *small)
    b.at["scratch"] = 64 << 33
    b.maps.append([b.at["scratch"], 4096, b.start["x"], 99, 0])
    case("scratch on x", b, "share memory")
    # The input launch has no use for y, so what is missing there is for the projection to find.
    said, _ = bench(0, *tall).page("y", 1).run()
    expect("a hole in y", said["error"] is None and [t["words"] for t in said["tokens"]] == [129, 129], said)

    # What a card would do without a complaint. x of the second token leads to the first one's memory, and both get its answer.
    said, after = bench(0, *wide).page("x", 1, "x", 0).run()
    sums = answer(wide[0])[0]
    expect("x on itself", said["error"] is None and [t["sha256"] for t in said["tokens"]] == 2 * [digest(sums)], said)
    # Code for one vector does not know the second. Its place stays as it was, and only the record and the program can tell.
    for launch, name, output in ((0, "fitq_input", "scratch"), (1, f"fitq_project_{SMALL.code}", "y")):
        b, want = bench(launch, *small, program=name), answer(SMALL)[launch]
        said, after = b.run()
        first, second = said["tokens"]
        expect(name, said["error"] is None and first["words"] == len(want) // 4 and second == {"loaded": {}, "stored": 0, "out": 0, "words": 0, "sha256": digest(b"")}, said)
        b.data[b.start[output]:b.start[output] + len(want)] = want
        expect(name, after == b.data, "not the answer for one, or something else was written")
        # And code for two leaves by itself if the mark is not there.
        b = bench(launch, *small)
        b.words[0x18C] = 0
        said, after = b.run()
        expect("no mark", said["error"] is None and after == b.data and [t["stored"] for t in said["tokens"]] == [0] and not said["loaded"], said)
    print(f"{count} launches for two vectors with wrong marks, sizes, holes and doubled memory: refused, with every byte as it was")


def halves():
    """Results of one vector that never land, while those of the other do."""
    a, b = SMALL, another(SMALL, "second")
    want = [answer(a), answer(b)]
    whole = want[0][1] + want[1][1] + want[1][1] + want[0][1]
    two = [part(a, second=b), part(b, 1, second=a)]
    cases = []
    for at in range(4):
        both = [w[at % 2] for w in (want if at < 2 else want[::-1])]
        most = len(both[0]) // 4
        for text, landed in [("0", (0, 0)), (f"{most - 1}", (most - 1, 0)), (f"{most}", (most, 0)), (f"{most + 5}", (most, 5)), (f"{2 * most}", (most, most)),
                             ("0:0", (0, most)), ("7:0", (7, most)), ("0:1", (most, 0)), (f"{most - 1}:1", (most, most - 1)), (f"{most}:1", (most, most))]:
            cases.append((at, text, landed, both, most))

    def one(case):
        at, text, landed, both, most = case
        what = f"partial {text} at {at}"
        p = run(two, {"FITQ_TEST_FAULTS": f"{at}:partial:{text}"})
        absent = [n for n in (0, 1) if landed[n] < most]
        if absent:
            refused(what, p, f"words of {'y' if at % 2 else 'scratch'} never came, vectors {absent}")
        else:
            good(what, p, whole, 4)
        for n, token in enumerate(p.launches[at]["tokens"]):
            expect(what, (token["stored"], token["words"], token["sha256"]) == (most, landed[n], digest(both[n][:4 * landed[n]])) and bool(token["out"]) == bool(landed[n]), token)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, cases))
    # An answer that is flipped behind the launch, in the one vector and in the other.
    for env, byte in [({"FAKE_DRM_FLIP": str(n)}, 4 * n) for n in (0, 127, 128, 255)] + [({"FITQ_TEST_FAULTS": "1:after:y:812:0"}, 812), ({"FAKE_DRM_FLIP": "256"}, None)]:
        bad = bytearray(whole[:1024])
        if byte is not None:
            bad[byte] ^= 1
        good(f"flip {env}", run([part(a, second=b)], env), bytes(bad), 2)
    # The other faults don't ask for how many vectors a launch is.
    refused("fault in two", run(two, {"FITQ_TEST_FAULTS": "3:fault"}), "fitq: launch 3 on die 1: the test asked for a fault")
    refused("the first word of two", run(two, {"FAKE_DRM_STAGE": "early", "FAKE_DRM_AT": "2"}), "never came, vectors [0]")
    for n in (5, 6, 7):
        refused(f"buffer {n} missing for two", run([part(a, second=b)], unmap=[n]), f"byte 0 of {('x', 'y', 'scratch')[n - 5]}[0], where its buffer is not mapped")
    refused("a wrong mark", run([part(a, second=b)], patch={1: [(256 + 0x18C, 3)]}), "a projection for 3 vectors")
    print(f"{len(cases)} times part of the results of two vectors, in each of four launches: the program and the record name the vector that is not whole")


def video():
    """Which pointers lead to video memory."""
    b = bench(1, SMALL, another(SMALL, "second"))
    roles = {"scratch", "streams", "y"}
    for m in b.maps:
        m[4] = 2 if m[0] in {b.at[r] for r in roles} else 0
    # A pointer into the middle of a buffer, and one that is not there although address 0 leads somewhere.
    b.at["row_scales"], b.at["mask"] = b.at["streams"] + len(jobs.pack(SMALL.streams)), 0
    b.maps.append([0, 4096, b.start["mask"], 98, 1])
    said, _ = b.run()
    expect("video", said["error"] is None and said["video"] == ["streams", "row_scales", "y", "scratch"], said)
    # A launch that is refused has them too.
    b.words[0x18C] = 3
    expect("video", b.run()[0]["video"] == ["streams", "row_scales", "y", "scratch"])
    print("the record says which arguments start in video memory")


def table_words(name, rows, width, count):
    """Words of B and of y."""
    return {"dot": (width, rows), "mix": (rows, width), "scale": (width, width), "rank": (rows, rows), "gather": (count, count * width)}[name]


def table_sizes():
    """The sizes that a decoder operation may have, to the last row."""
    def layout(name, rows, width, count):
        try:
            return device.decoder_layout(bytes(0x180) + struct.pack("<5I", rows, width, 0, count, OPS.index(name) + 1) + bytes(108))
        except machine.Fault:
            return None
    taken = [("dot", 17920, 256, 0), ("mix", 17920, 256, 0), ("gather", 17920, 256, 1), ("gather", 17920, 256, 2048), ("dot", 17920, 32, 0), ("dot", 910, 288, 0), ("mix", 16, 16384, 0),
             ("gather", 910, 288, 910), ("gather", 1, 32, 8192), ("gather", 1, 16384, 16), ("scale", 1, 16384, 0), ("rank", 4096, 1, 0)]
    left = [("dot", 17921, 256, 0), ("mix", 17921, 256, 0), ("gather", 17921, 256, 1), ("dot", 17921, 32, 0), ("dot", 911, 288, 0), ("mix", 911, 288, 0), ("gather", 911, 288, 1), ("mix", 17, 16384, 0),
            ("gather", 17920, 256, 2049), ("gather", 1, 128, 2049), ("gather", 1, 32, 8193), ("gather", 1, 288, 911), ("gather", 1, 16384, 17), ("gather", 17920, 256, 0), ("dot", 17920, 256, 1),
            ("mix", 17920, 256, 1), ("scale", 2, 256, 0), ("scale", 17920, 256, 0), ("scale", 1, 16416, 0), ("rank", 4097, 1, 0), ("rank", 17920, 1, 0), ("rank", 1024, 256, 0), ("dot", 17920, 240, 0),
            ("dot", 1 << 31, 256, 0), ("gather", 17920, 256, 1 << 31), ("dot", 0, 256, 0), ("dot", 1, 0, 0)]
    for name, rows, width, count in taken:
        b, y = table_words(name, rows, width, count)
        expect("tables", layout(name, rows, width, count) == (name, {"streams": 4 * rows * width, "row_scales": 4 * b, "y": 4 * y}), (name, rows, width, count))
    for case in left:
        expect("tables", layout(*case) is None, f"{case} was taken")
    print(f"decoder tables of 262144 words, for Dot, Mix and Gather of 17920 rows of 256, and 2048 picked rows: {len(left)} other sizes are refused, most of them one too large")


def tables():
    """The largest ones with the code of the decoder kernels, against the functions that the host uses."""
    r, said = random.Random(3), []
    for name, rows, width, count in (("dot", 17920, 256, 0), ("mix", 17920, 256, 0), ("gather", 17920, 256, 2048)):
        # 257 different rows, over and over, so that a row that is off by a few is another one.
        some = [machine.bits(r.uniform(-4, 4)) for _ in range(257 * width)]
        a = (jobs.pack(some) * (rows // 257 + 1))[:4 * rows * width]
        b, y = table_words(name, rows, width, count)
        others = [r.randrange(rows) for _ in range(b - 2)] + [0, rows - 1] if name == "gather" else [machine.bits(r.uniform(-1, 1)) for _ in range(b)]
        want = subprocess.run([DECODER, "oracle", name], input=struct.pack("<4I", rows, width, count, 0) + a + jobs.pack(others), capture_output=True, check=True).stdout
        code, registers, blocks = (subprocess.run([DECODER, *args], capture_output=True, check=True).stdout for args in (("code", name), ("registers", name), ("blocks", name, str(rows), str(width), str(count))))
        m = Bench(code, int(registers), int(blocks), {"streams": a, "row_scales": jobs.pack(others), "y": jobs.pack([jobs.FILL] * (y + 128))},
                  {0x180: rows, 0x184: width, 0x18C: count, 0x190: OPS.index(name) + 1})
        m.maps[0][4] = 1
        start = time.monotonic()
        x, after = m.run()
        took = time.monotonic() - start
        expect(name, x["error"] is None and (x["kind"], x["words"], x["tokens"], x["video"]) == (name, y, [], ["streams"]), x)
        expect(name, m.found(after, "y", len(want) + 512) == want + jobs.pack([jobs.FILL] * 128) and len(want) == 4 * y, "another answer than the host's")
        expect(name, x["loaded"] == {"streams": [0, 4 * rows * width], "row_scales": [0, 4 * b]}, x)
        said.append(f"{name} in {took:.1f} s")
        # A row more than there may be, and a last page that is not there.
        m.words[0x180] = rows + 1
        x, after = m.run()
        expect(name, x["error"] == "decoder dimensions or tag" and after == m.data, x)
        m.words[0x180] = rows
        x, after = m.page("streams", len(a) // 4096 - 1).run()
        expect(name, "are not all mapped" in (x["error"] or "") and after == m.data, x)
    print(f"17920 rows of 256: {', '.join(said)}, 2048 of them picked. Every bit of what the host computes, and all of the table was read")


def refusals():
    """A buffer that is missing, a buffer in two places, and records that are not the planner's."""
    masked = jobs.Job(SMALL.code, 128, 128, "masked", mask=True)
    todo = []
    for launch, slots in enumerate([(2, 5, 7, 8, 9, 14), (0, 1, 3, 4, 6, 11, 12)]):
        todo += [(f"buffer {n} missing", {"unmap": [n]}, launch, "mapped" if n in (8, 9, 11, 12, 14) else "outside every argument") for n in slots]
    # The fake itself reads the descriptor first, so the card never hears of these two.
    todo += [(f"buffer {n} missing", {"unmap": [n]}, None, f"fence of stage {step}") for step, n in enumerate((10, 13))]
    for launch, pairs in enumerate([((7, 5), (7, 0), (7, 6)), ((6, 5), (6, 1), (6, 0), (6, 3))]):
        todo += [(f"buffer {source} in the place of {to}", {"alias": [(to, source)]}, launch, "share memory") for to, source in pairs]
    for step, registers in enumerate((19, 16)):
        for what, at, word, text in [("too few registers", 4 * 46, registers << 24, "registers"), ("64 threads", 4 * 18, 64 << 16, "descriptor word 18"),
                                     ("no blocks", 4 * 12, 0, "a grid of 0"), ("a bank that starts elsewhere", 4 * 29, 0x40, "bank"),
                                     ("scratch one word up", 256 + 0x178, 4, "launch")]:
            todo.append((f"{what} in {step}", {"patch": {step: [(at, word)]}}, step, text))
        # The code looks at its shape and leaves. The card has nothing to say, and only the words that never came show it.
        for what, at in (("no block width", 0x28), ("no block height", 0x2C), ("no size", 0x184 - 4 * step)):
            todo.append((f"{what} in {step}", {"patch": {step: [(256 + at, 0)]}}, None, "never came"))
    for what, spoil, launch, text in todo:
        p = run([part(masked)], **spoil)
        refused(what, p, text)
        if launch is not None:
            expect(what, len(p.launches) == launch + 1 and p.launches[launch]["error"], p.launches)
    # The planner's words, but one block less than the matrix has.
    two = jobs.Job(SMALL.code, 256, 256, "two")
    for step in (0, 1):
        refused(f"a block short in {step}", run([part(two)], patch={step: [(4 * 12, 1)]}), "never came")
    # A block too many leaves without a store.
    good("a block too many", run([part(SMALL)], patch={0: [(4 * 12, 2)], 1: [(4 * 12, 3)]}), answer(SMALL)[1], 2)
    print(f"{len(todo) + 2} missing or doubled buffers and wrong records: nothing published, and the card names the launch")


def faults():
    want = answer(SMALL)[1]
    two = [part(SMALL), part(SMALL, 1)]
    for at in (0, 1, 2, 3):
        for stage, text in {"early": "never came", "late": "ioctl 0x52: -19", "trap": "ioctl 0x52: -19", "foreign": "fence of stage"}.items():
            refused(f"{stage} at {at}", run(two, {"FAKE_DRM_STAGE": stage, "FAKE_DRM_AT": str(at)}), text)
        good(f"tail at {at}", run(two, {"FAKE_DRM_STAGE": "tail", "FAKE_DRM_AT": str(at)}), 2 * want, 4)
        refused(f"fault at {at}", run(two, {"FITQ_TEST_FAULTS": f"{at}:fault"}), f"fitq: launch {at} on die {at // 2}: the test asked for a fault")
        for words in (0, 1, 64, 127):
            p = run(two, {"FITQ_TEST_FAULTS": f"{at}:partial:{words}"})
            refused(f"partial {words} at {at}", p, "never came")
            expect("partial", p.launches[at]["words"] == words and p.launches[at]["error"] is None, p.launches[at])
        p = run(two, {"FITQ_TEST_FAULTS": f"{at}:hang"}, limit=1500)
        refused(f"hang at {at}", p, "silent", 3)
        expect("hang", len(p.launches) == at + 1, p.launches)
    start = time.monotonic()
    good("delay", run(two, {"FAKE_DRM_STAGE": "delay", "FAKE_DRM_AT": "1"}), 2 * want, 4)
    expect("delay", time.monotonic() - start > 1, "came at once")
    # A flipped answer is the program's to notice. The card must only say what it did.
    for env, byte in (({"FAKE_DRM_FLIP": "77"}, 4 * 77), ({"FITQ_TEST_FAULTS": "1:after:y:308:0"}, 308)):
        p = run([part(SMALL)], env)
        bad = bytearray(want)
        bad[byte] ^= 1
        good(f"flip {env}", p, bytes(bad), 2)
    p = run([part(SMALL)], {"FITQ_TEST_FAULTS": "0:after:scratch:42:6,1:after:y:0:1"})
    expect("two faults", p.returncode == 0 and p.stdout != want and not p.unfired, p.stderr.decode())
    p = run([part(SMALL)], {"FITQ_TEST_FAULTS": "1:partial:9,7:fault"}, timeout=60)
    expect("unfired", p.unfired == [[7, "fault", []]], p.unfired)
    try:
        run([part(SMALL)], {"FAKE_DRM_STAGE": "pause"}, timeout=3)
        expect("pause", False, "came back")
    except subprocess.TimeoutExpired as e:
        expect("pause", b"work before fence" in (e.stderr or b"") and not e.stdout, e.stderr)
    print("early, late, trapped and foreign fences, half results, faults and hangs in each of four launches on two dies: never an answer")


def harness():
    """Mistakes in a test must not look like a verdict."""
    for text in ("x", "1", "1:fault:2", "1:before:z:0:0", "1:before:x:0:8", "-", "1:partial", "1:after:y:-1:0", "a:hang", "1:partial:x", "1:partial:5:2", "1:partial:5:-1", "1:partial:5:",
                 "1:partial::1", "1:partial:5:1:0"):
        try:
            device.run(["/bin/false"], b"", {"FITQ_TEST_FAULTS": text})
        except ValueError:
            continue
        expect("faults", False, f"{text!r} was taken")
    talk = "import os,socket,sys; s=socket.socket(fileno=int(os.environ['FITQ_TEST_FD'])); s.send(b'x'*{}); s.recv(9)"
    for size in (1, 64, 500):
        try:
            device.run([sys.executable, "-c", talk.format(size)], b"")
        except device.Broken:
            continue
        expect("harness", False, f"{size} odd bytes were taken")
    try:
        run([part(SMALL)], {"FITQ_TEST_FAULTS": "0:before:streams:999999999:0"})
        expect("harness", False, "a flip in no memory")
    except device.Broken as e:
        expect("harness", "nothing is mapped" in str(e), e)
    try:
        run([part(SMALL)], {"FITQ_TEST_FAULTS": "1:partial:5:1"})
        expect("harness", False, "half of a vector that is not there")
    except device.Broken as e:
        expect("harness", "launch 1 has no vector 1" in str(e), e)
    p = device.run([sys.executable, "-c", "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()); sys.stderr.write('e'); sys.exit(7)"], b"\0abc")
    expect("run", (p.returncode, p.stdout, p.stderr, p.launches, p.unfired) == (7, b"\0abc", b"e", [], []), p)
    # Without the card, a descriptor with entry 0 is what it always was: a dead channel.
    data = pickle.dumps({"codes": CODES, "projections": [part(SMALL)], "resident": False})
    for fd in ({}, {"FITQ_TEST_FD": "0"}, {"FITQ_TEST_FD": "9999"}, {"FITQ_TEST_FD": "3x"}):
        p = subprocess.run([sys.executable, "-IB", HERE / "client.py", CARD, PLANNER], input=data, capture_output=True, env={**os.environ, **fd})
        expect("no card", p.returncode == 1 and not p.stdout and b"no test device" in p.stderr, p)
    print("bad fault lists, odd messages and flips in no memory end the test itself, and without a card the channel dies")


def speed():
    said = []
    for rows, inputs in ((128, 128), (512, 1024), (1024, 2048)):
        job = jobs.Job(FORMATS[-1], rows, inputs, 1)
        second = another(job, 2)
        want = [answer(j)[1] for j in (job, second)]
        one, two = run([part(job)], timeout=120), run([part(job, second=second)], timeout=120)
        good(f"{rows} x {inputs}", one, want[0], 2)
        good(f"{rows} x {inputs} for two", two, want[0] + want[1], 2)
        said.append(f"{rows} x {inputs} in {one.launches[1]['seconds']:.1f} s and for two vectors in {two.launches[1]['seconds']:.1f} s")
    print(f"projection launches in {FORMATS[-1]}: {', '.join(said)}")
    with ThreadPoolExecutor(8) as pool:
        start = time.monotonic()
        for p in pool.map(lambda n: run([part(SMALL, n % 2)] if n % 2 == 0 else [part(SMALL, 0), part(SMALL, 1)]), range(24)):
            expect("side by side", p.returncode == 0 and p.stdout in (answer(SMALL)[1], 2 * answer(SMALL)[1]), p.stderr.decode())
    print(f"24 runs, eight at a time: {time.monotonic() - start:.1f} s")


def nothing_left():
    left = []
    for n in Path("/proc").iterdir():
        try:
            if n.name.isdigit() and int(n.name) != os.getpid() and b"device.py" in (n / "cmdline").read_bytes():
                left.append(n.name)
        except OSError:
            pass
    expect("processes", not left, left)
    print("no process of the card is left")


# ---- Builds ----

def call(*args, cwd=ROOT, code=0, env=None):
    p = subprocess.run(args, cwd=cwd, capture_output=True, env={**os.environ, **(env or {})})
    expect(" ".join(map(str, args)), code is None or p.returncode == code, (p.stdout + p.stderr).decode(errors="replace")[-4000:])
    return p


C = ["clang", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-g"]


def library():
    drm = ROOT / "drm_ffi"
    call(*C, "-O1", "-fPIC", "-shared", "-DFITQ_TEST_DEVICE", "drm_worker.c", "fake_drm.c", "-lpthread", "-o", CARD, cwd=drm)
    text = call("clang", "-std=gnu11", "-E", "fake_drm.c", cwd=drm).stdout
    expect("the ordinary fake", b"fitq" not in text and b"simulator" not in text, "has something of the card in it")
    # The worker as it ships, even if somebody defines the name.
    call(*C, "-O2", "-fPIC", "-shared", "-DFITQ_TEST_DEVICE", "drm_worker.c", "linux_ops.c", "-lpthread", "-o", ROOT / "real.so", cwd=drm)
    expect("the real worker", b"FITQ_TEST" not in (ROOT / "real.so").read_bytes(), "has the card in it")
    print("the card is in the fake only, and only with FITQ_TEST_DEVICE")


def sanitizers():
    """The C half under Clang's sanitizers, called from Python, and the worker's own test on the fake with the card in it."""
    global CARD
    drm, plain = ROOT / "drm_ffi", CARD
    for name in ("thread", "address,undefined"):
        call(*C, "-O1", f"-fsanitize={name}", "-fno-sanitize-recover=all", "-DFITQ_TEST_DEVICE", "drm_worker.c", "fake_drm.c", "worker_check.c",
             "-Wl,--wrap=clock_gettime", "-lpthread", "-o", "worker_check", cwd=drm)
        for mode, leaks in (("clean", 1), ("clock", 1), ("rollback", 1), ("hang", 0), ("hang-before", 0)):
            call("./worker_check", mode, cwd=drm, env={"ASAN_OPTIONS": f"detect_leaks={leaks}", "TSAN_OPTIONS": "halt_on_error=1"})
    runtime = call("clang", "-print-file-name=libclang_rt.asan-x86_64.so").stdout.decode().strip()
    if not os.path.isabs(runtime):
        runtime = call("clang", "-print-file-name=libclang_rt.asan.so").stdout.decode().strip()
    expect("asan", os.path.isabs(runtime), runtime)
    CARD = str(ROOT / "card-asan.so")
    call(*C, "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-shared-libasan", "-fPIC", "-shared", "-DFITQ_TEST_DEVICE", "drm_worker.c",
         "fake_drm.c", "-lpthread", "-o", CARD, cwd=drm)
    env = {"LD_PRELOAD": runtime, "ASAN_OPTIONS": "detect_leaks=0"}
    good("asan", run([part(SMALL), part(SMALL, 1)], env), 2 * answer(SMALL)[1], 4)
    refused("asan fault", run([part(SMALL)], {**env, "FITQ_TEST_FAULTS": "1:fault"}), "the test asked for a fault")
    CARD = plain
    print("no memory error or data race under Clang's sanitizers")


def blood():
    """The Blood worker on the fake, built with the card and without: the ordinary commands say the same, word for word."""
    manifest = ROOT / "drm_ffi/package.blood"
    shipped = manifest.read_text()
    old = 'c_sources: ["drm_worker.c", "linux_ops.c"]'
    expect("package.blood", shipped.count(old) == 1)
    built = {}
    for name, new in (("real", old), ("fake", 'c_sources: ["drm_worker.c", "fake_drm.c"]'),
                      ("card", 'c_sources: ["drm_worker.c", "fake_drm.c"], c_flags: ["-DFITQ_TEST_DEVICE"]')):
        manifest.write_text(shipped.replace(old, new))
        call("blood", "build", "--dev", "drm_ffi.main", "-o", f"./worker-{name}")
        built[name] = ROOT / f"worker-{name}"
    has = {name: (b"fake: calls " in p.read_bytes(), b"FITQ_TEST_FD" in p.read_bytes()) for name, p in built.items()}
    expect("what is in the builds", has == {"real": (False, False), "fake": (True, False), "card": (True, True)}, has)
    device_path, peer, yes = "/fake/nouveau", "/fake/peer", "--on-the-spare-k80"
    count = 0
    for args in ([["run", device_path, k, str(n), yes] for k in ("dequant", "offset", "unsigned_weight", "unsigned_offset") for n in (1, 257, 1024)]
                 + [["verify", device_path, "offset", yes], ["dual", device_path, peer, "offset", "33", "5", yes], ["contexts", device_path, "dequant", "257", "4", yes]]):
        for env in ({}, {"FAKE_DRM_FLIP": "0"}, {"FAKE_DRM_FAULT": "60:errno:5"}, *({"FAKE_DRM_STAGE": s} for s in ("early", "late", "trap", "tail", "foreign"))):
            env = {"FAKE_DRM_REPORT": "1", "FAKE_DRM_TRACE": "1", **env}
            a = call(built["fake"], *args, env=env, code=None)
            b = device.run([built["card"], *args], b"", env)
            expect(f"{args} {env}", (a.returncode, a.stdout, a.stderr) == (b.returncode, b.stdout, b.stderr) and not b.launches, (a, b))
            count += 1
    print(f"Blood takes c_flags, and its worker behaves the same with the card built in: {count} ordinary commands, 7 kinds of fault among them")


# ---- Planted mistakes ----

MUTANTS = [
    ("the last block is left out", "pool.imap(block, range(blocks))", "pool.imap(block, range(blocks - 1))"),
    ("the last of few blocks is left out", "yield from map(block, range(blocks))", "yield from map(block, range(max(1, blocks - 1)))"),
    ("every block is the first", '{"SR_CTAID.X": n,', '{"SR_CTAID.X": 0,'),
    ("results are one word up", "space.write(landed[start][0], data", "space.write(landed[start][0] + 4, data"),
    ("results are not stored", "space.write(landed[start][0], data[4 * start:4 * n])", "pass"),
    ("a bank that nobody wrote", '_job = code, struct.unpack("<128I", bank)', '_job = code, (lambda w: w[:10] + (32, 1) + w[12:])(struct.unpack("<128I", bank))'),
    ("any descriptor", "if word & ~FREE.get(n, 0) != FIXED.get(n, 0):", "if False:"),
    ("any number of registers", "if used > room:", "if False:"),
    ("a wide load is one register", "words = 4 if \".128\" in op else 2 if \".64\" in op else 1\n    if pair and words > 1", "words = 1\n    if pair and words > 1"),
    ("stack that is not there", '    space.mapped("stack of 13 units", stack, 13 * share)\n', ""),
    ("one buffer in two places", "if other != name and part(other)[0] == output and", "if False and"),
    ("reads anywhere on the page", '{"row_scales": 4 * rows,', '{"row_scales": 4096,'),
    ("partial results are whole", "landed = [x for x in landed if x[0] not in gone]", "pass"),
    ("a fault in every launch", "if f[0] == sequence and", "if"),
    ("faults of the test go unsaid", "[list(f) for f in faults if list(f) not in fired]", "[]"),
    ("any mark is two", "if mark != 2:", "if False:"),
    ("the mark is not looked at", "if tag or not mark:", "if True:"),
    ("any size for two", "if not (0 < rows <= 1 << 20 and 0 < inputs <= 1 << 14 and rows % 128 == 0 and inputs % 128 == 0):", "if False:"),
    ("the second vector is the first", "at[name] + n * size[name], size[name]) for name in TWICE", "at[name], size[name]) for name in TWICE"),
    ("one long window for two", 'for name in TWICE if at[name] for n in (0, 1)]', 'for name in TWICE if at[name] for n in (0, 1)][::2]'),
    ("arguments that overlap", "if base + length > behind:", "if False:"),
    ("into the next buffer", "space.spans(base, length, space.behind(at[part(name)[0]])[0])]", "space.spans(base, length)]"),
    ("two vectors in one place", "if other != name and part(other)[0] == output and", "if part(other)[0] != part(name)[0] and part(other)[0] == output and"),
    ("the record mixes the vectors up", "extend(tokens[n][\"loaded\"], role, low, high)", "extend(tokens[-1 - n][\"loaded\"], role, low, high)"),
    ("stores count for the first", 'tokens[n]["stored"] += count', 'tokens[0]["stored"] += count'),
    ("a refused launch forgets", "        if why:\n", '        if why:\n            said["tokens"] = []\n'),
    ("half of the other vector", "x[0] in places[which[0]]", "x[0] in places[0]"),
    ("half of a vector that is not there", 'if which and which[0] >= len(said["tokens"]):', "if False:"),
    ("a flip only in the first", "int(lane) < rows * count", "int(lane) < rows"),
    ("no video memory", "if at[name] and space.behind(at[name])[1]]", "if False]"),
    ("video memory at address 0", "if at[name] and space.behind(at[name])[1]]", "if space.behind(at[name])[1]]"),
    ("a row too many", "if table and rows <= 17920 else", "if table and rows <= 17921 else"),
    ("a table that is too wide", "table = tag in (1, 2, 5) and width <= 256", "table = tag in (1, 2, 5) and width <= 288"),
    ("a pick too many", "if table and count <= 2048 else", "if table and count <= 2049 else"),
]


def mutant(i):
    name, old, new = MUTANTS[i]
    root = ROOT / f"mutant-{i}"
    root.mkdir()
    for f in ("projection", "fitq37", "fitq37-plan", "decoder-math", "drm_ffi"):
        (root / f).symlink_to(ROOT / f)
    (root / "simulator").mkdir()
    for f in HERE.glob("*.*"):
        (root / "simulator" / f.name).write_bytes(f.read_bytes())
    text = (HERE / "device.py").read_text()
    expect(f"mutant {name}", text.count(old) == 1, f"{text.count(old)} places")
    (root / "simulator/device.py").write_text(text.replace(old, new))
    p = subprocess.run([sys.executable, "-IB", root / "simulator/check.py", "--one"], capture_output=True)
    said = (p.stdout + p.stderr).decode().strip().splitlines()
    # A mistake that breaks the file altogether says nothing about the tests.
    broke = next((x for x in said if x.startswith(("SyntaxError", "NameError", "IndentationError"))), None)
    expect(f"mutant {name}", not broke, broke)
    why = next((x for x in said if x.startswith("FAILED")), said[-1])
    print(f"{'caught ' if p.returncode else 'ESCAPED'} {name}: {why[:110]}", flush=True)
    return p.returncode != 0


def mutants():
    with ThreadPoolExecutor(4) as pool:
        caught = sum(pool.map(mutant, range(len(MUTANTS))))
    expect("mutants", caught == len(MUTANTS), f"{len(MUTANTS) - caught} escaped")
    print(f"{caught} of {len(MUTANTS)} planted mistakes caught")


def main():
    began = time.monotonic()
    expect("the box", not Path("/dev/dri").exists() and not Path("/dev/nvidia0").exists(), "shows a graphics card")
    library()
    if "--mutants" in sys.argv:
        return mutants()
    if "--blood" in sys.argv:
        return blood()
    # What is quick comes first, for the planted mistakes.
    steps = [windows, two_windows, table_sizes, descriptors, video, wrong_pairs, harness, refusals, halves, one_of_two, memory_is_read, code_is_read, shapes, pairs, helpers, vectors, faults, tables]
    if "--one" not in sys.argv:
        steps += [sanitizers, speed, nothing_left]
    for step in steps:
        step()
    print(f"{time.monotonic() - began:.0f} s")


if __name__ == "__main__":
    main()
