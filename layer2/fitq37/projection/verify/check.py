"""The offline check of fitq37, inside box.sh, in a folder that holds the workspace. check.sh starts it.

  check.py                       all but the planted mistakes
  check.py --release             the same on the optimized compiler
  check.py --mutants             takes out one instruction at a time, shortens one wait at a time, breaks the compiler
  check.py --nvdisasm TOOL OUT   writes what NVIDIA's disassembler reads in our code, for nvdisasm.txt
"""
import concurrent.futures
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import decode
import exact
import jobs
import machine
import nvidia
import waits

TOOL = str(HERE.parent / "fitq37")
IDLE = 0xE4C03C007F9C03FE
# Before a loop our compiler leaves as much as NVIDIA, but no dependency asks for it.
WAITS_FOR_A_LOOP = {name: int(name != "fitq_input") for name in jobs.KERNELS}


class Wrong(Exception):
    pass


def expect(what, right, more=""):
    if not right:
        raise Wrong(f"{what} {more}".rstrip())


def code_name(kernel):
    """The code whose streams a kernel reads. fitq_input reads none, so any will do for it."""
    return kernel.removeprefix("fitq_project_") if "project" in kernel else "fq2"


def tool(*args, data=b""):
    return subprocess.run([TOOL, *args], input=data, capture_output=True)


def code_of(name):
    r = tool("code", name)
    expect(name, r.returncode == 0 and not r.stderr, r.stderr.decode())
    return r.stdout


def read(code):
    """[(address, text, cycles byte)] of a code section."""
    words = jobs.unpack64(code)
    return [(8 * n, decode.decode(w, 8 * n), words[n & ~7] >> 2 + 8 * (n % 8 - 1) & 0xFF) for n, w in enumerate(words) if n % 8]


def body(code):
    """Without the ending, which nothing reaches."""
    code = read(code)
    last = max(n for n, (_, text, _) in enumerate(code) if text == "EXIT")
    return code[:last + 1]


# --- Without running anything

def check_text(name, code):
    """NVIDIA's disassembler reads every word as decode.py does. What it said is kept in nvdisasm.txt."""
    said = {}
    for line in open(HERE / "nvdisasm.txt", encoding="utf-8"):
        kernel, at, text = line.rstrip("\n").split("\t")
        said.setdefault(kernel, {})[int(at, 16)] = text
    mine = {at: text for at, text, _ in read(code)}
    expect("nvdisasm.txt", mine == said.get(name), "is older than the code: NVDISASM=FILE ./check.sh --renew")


def check_structure(name, code):
    words, text = jobs.unpack64(code), read(code)
    expect("length", len(code) % 64 == 0 and code)
    expect("a word without a form", all(t for _, t, _ in text))
    for n in range(0, len(words), 8):
        expect("control word", words[n] >> 58 == 2 and words[n] & 3 == 0, hex(8 * n))
    real = body(code)
    for at, _, hint in real:
        expect("control byte", 0x20 <= hint < 0x40, f"{hint:#x} at {at:#x}")
    ending = [t for _, t, _ in text[len(real):]]
    expect("ending", ending and ending[0] == f"BRA {text[len(real)][0]:#x}" and set(ending[1:]) <= {"NOP"}, str(ending))
    expect("first instruction", real[0][1] == "MOV R1, c[0x0][0x44]")
    # Every branch stays in the code, and leads to an instruction.
    waits.path(real)
    listed = tool("listing", name).stdout.decode().splitlines()
    expect("listing", [int(x.split()[1], 16) for x in listed[1:]] == list(words))
    for (at, _, hint), line in zip(real, [x for x in listed[1:] if not x.endswith("control")]):
        expect("listing", line == f"{at:04x} {words[at // 8]:016x} {hint - 0x1F}", line)


def check_waits(name, code):
    wrong, _, _ = waits.check(body(code), waits.load(HERE / "floors.tsv"))
    expect(f"{name}: waits", not wrong, "; ".join(wrong[:3]))


def check_image(names, image):
    """An ELF reader that knows what NVIDIA's cubins for this card look like, and nothing of image.blood."""
    expect("header", image[:16].hex() == "7f454c46020101330700000000000000")
    kind, arch, version, entry, programs, headers, flags, *sizes = struct.unpack_from("<HHIQQQIHHHHHH", image, 16)
    expect("header", (kind, arch, version, entry, flags) == (2, 190, 0x72, 0, 0x250525) and sizes[:4] == [64, 56, 3, 64] and sizes[5] == 1)
    expect("size", programs == headers + 64 * sizes[4] and len(image) == programs + 3 * 56)
    raw = [struct.unpack_from("<IIQQQQIIQQ", image, headers + 64 * n) for n in range(sizes[4])]

    def string(table, at):
        start = raw[table][4] + at
        expect("string", start < raw[table][4] + raw[table][5])
        return image[start:image.index(0, start)].decode()
    sections = {string(1, s[0]): (n, *s[1:]) for n, s in enumerate(raw)}
    expect("sections", len(sections) == len(raw) == 6 + 3 * len(names))
    end = 64
    for n, s in enumerate(raw[1:], 1):
        expect("sections overlap", s[4] >= end and s[4] % max(1, s[8]) == 0 and s[4] - end < 64, str(n))
        end = s[4] + s[5]
    expect("sections", end == headers)

    def content(name):
        s = sections[name]
        return image[s[4]:s[4] + s[5]]
    symbols = {}
    table = content(".symtab")
    for n in range(len(table) // 24):
        at, info, other, section, value, size = struct.unpack_from("<IBBHQQ", table, 24 * n)
        symbols[string(2, at)] = (n, info, other, section, value, size)
    shared = content(".nv.info")
    facts = {}
    for n in range(0, len(shared), 12):
        head, symbol, value = struct.unpack_from("<III", shared, n)
        expect("fact", (head, symbol) not in facts and head in (0x82F04, 0x82304, 0x81204, 0x81104))
        facts[head, symbol] = value
    expect("facts", len(facts) == 4 * len(names))
    for name in names:
        code = code_of(name)
        number, info, other, section, value, size = symbols[name]
        text = sections[f".text.{name}"]
        expect("symbol", (info, other, section, value, size) == (0x12, 0x10, text[0], 0, len(code)))
        expect("code", content(f".text.{name}") == code and text[1:3] == (1, 6) and text[8] == 64)
        used = 1 + max(int(r) for _, t, _ in body(code) for r in decode.re.findall(r"\bR(\d+)", t))
        # The upper registers of a group are not in the text.
        for wide, count in (".64", 2), (".128", 4):
            used = max([used] + [int(m[1]) + count for _, t, _ in body(code) for m in [decode.re.search(rf"LD\.E\{wide} R(\d+)", t)] if m])
        expect("registers", facts[0x82F04, number] == text[7] >> 24 == used and text[7] & 0xFFFFFF == number, f"{name} {used}")
        expect("stack", all(facts[h, number] == 0 for h in (0x82304, 0x81204, 0x81104)))
        bank = sections[f".nv.constant0.{name}"]
        expect("constants", bank[1:3] == (1, 2) and content(f".nv.constant0.{name}") == bytes(0x188) and bank[7] == text[0])
        words = jobs.unpack(content(f".nv.info.{name}"))
        params = [(0xC1704, 0, n | (8 * n if n < 8 else 0x20 + 4 * n) << 16, 0x21F000 if n < 8 else 0x11F000) for n in range(9, -1, -1)]
        exits = [at for at, t, _ in body(code) if t.endswith("EXIT")]
        blocks = [at for at, t, _ in body(code) if "SR_CTAID" in t]
        want = [0x43704, 0x72, 0x80A04, symbols[f".nv.constant0.{name}"][0], 0x480140, 0x481903, *sum(params, ()), 0xFF1B03,
                0x1D04 | 4 * len(blocks) << 16, *blocks, 0x1C04 | 4 * len(exits) << 16, *exits]
        expect("launch facts", words == want and sections[f".nv.info.{name}"][7] == text[0], name)


# --- Running it. Each returns None, or what is wrong

def attempt(work):
    try:
        return work()
    except (Wrong, machine.Fault, KeyError) as e:
        return f"{type(e).__name__}: {e}"


def recorded():
    out = {}
    for line in open(HERE / "nvidia.tsv", encoding="utf-8"):
        if line[0] != "#":
            code, rows, inputs, mask, spread, *both = line.split()
            out[code, int(rows), int(inputs), mask == "1", int(spread)] = both
    return out


def like_nvidia(key):
    j, codes = nvidia.job(key), {n: code_of(n) for n in ("fitq_input", f"fitq_project_{key[0]}")}
    scratch = jobs.run(codes["fitq_input"], "fitq_input", j)
    written = j.inputs + j.inputs // 128
    ours = jobs.oracle(TOOL, "fitq_input", j)
    expect("fitq_input and the oracle", scratch[:written] == ours[:written])
    # Word for word, and nothing written behind the last sum.
    expect("fitq_input and NVIDIA's", nvidia.digest(scratch) == recorded()[key][0])
    name = f"fitq_project_{j.code}"
    y = jobs.run(codes[name], name, j, scratch)
    expect(f"{name} and the oracle", y == jobs.oracle(TOOL, name, j, scratch))
    expect(f"{name} and NVIDIA's", nvidia.digest(y) == recorded()[key][1])


def like_fractions(code):
    """Against numbers without rounding."""
    j = jobs.Job(code, 128, 128, "exact")
    scratch = jobs.run(code_of("fitq_input"), "fitq_input", j)
    y = jobs.run(code_of(f"fitq_project_{code}"), f"fitq_project_{code}", j, scratch)
    far = exact.distance(y, exact.project(j))
    expect("fractions", far < 2e-6, f"{code}: {far:.2e}")


def vectors(path):
    """name -> words. The reader of a format that another check made."""
    lines = iter(path.read_text("ascii").splitlines())
    expect("vectors", next(lines) == "fitq-v4c-vectors 1")
    meta, data = {}, {}
    for line in lines:
        key, *rest = line.split()
        if key == "meta":
            meta[rest[0]] = rest[1]
        elif key == "data":
            data[rest[0]] = words = []
            while len(words) < int(rest[2]):
                words += [int(w, 16) for w in next(lines).split()]
    return meta, data


def like_vectors(code):
    """The vectors that both dies of a K80 got right with NVIDIA's kernels. Each die has its part of the rows."""
    m, data = vectors(HERE / "vectors" / f"{code}.txt")
    moves = exact.order(code) != sorted(exact.order(code))
    expect("vectors", m["name"] == code and m["reorders"] == str(int(moves)))
    first = 0
    for die in "d0", "d1":
        j = jobs.Job(code, 128, 128, 0)
        j.rows, j.inputs = int(m[f"{die}.rows"]), int(m["n_in"])
        rows = slice(first, first + j.rows)
        stored, upload = data[f"{die}.stored"], data[f"{die}.upload"]
        expect("the order of version 4", exact.reorder(code, stored) == upload and exact.stored(code, upload) == stored, f"{code} {die}")
        expect("the order of version 4", (stored != upload) == moves, f"{code} {die}")
        j.streams, j.x, j.input_signs = upload, data["x"], data["input_signs"]
        j.row_scales, j.output_signs = data["scales"][rows], data["output_signs"][first // 32:rows.stop // 32]
        j.mask = bytes(data["mask"][rows]) if m["masked"] == "1" else None
        scratch = jobs.run(code_of("fitq_input"), "fitq_input", j)
        far = off(jobs.run(code_of(f"fitq_project_{code}"), f"fitq_project_{code}", j, scratch), data[f"{die}.y"])
        expect("vectors", far < 5e-6, f"{code} {die}: {far:.2e}")
        if moves:
            # Streams as they are stored give the wrong numbers that the vectors foretell. No argument tells the orders apart.
            j.streams = stored
            wrong = jobs.run(code_of(f"fitq_project_{code}"), f"fitq_project_{code}", j, scratch)
            expect("vectors", off(wrong, data[f"{die}.y_not_reordered"]) < 5e-6 and off(wrong, data[f"{die}.y"]) > 0.1, f"{code} {die}, as stored")
        first += j.rows


def off(got, want):
    """Relative L2 of FP32 words."""
    want = [machine.f32(w) for w in want]
    return math.dist([machine.f32(w) for w in got], want) / math.hypot(*want)


def largest(code, rows, inputs):
    """The last block of the largest matrix, against the oracle on a matrix of these rows alone."""
    j = jobs.Job(code, 128, inputs, "large")
    j.scratch = jobs.worn(jobs.oracle(TOOL, "fitq_input", j), j.inputs)
    name = f"fitq_project_{code}"
    expect("large matrix", jobs.last_block(code_of(name), j, rows) == jobs.oracle(TOOL, name, j, j.scratch), f"{code} {rows} by {inputs}")


# shape, token, rows, inputs, and a block number where the launch itself is right
REFUSED = [dict(shape=s) for s in ((31, 1), (64, 1), (1, 32), (32, 2), (32, 0), (0, 1))] + [dict(token=1), dict(token=1 << 16)] + [
    dict(rows=n) for n in (0, 1, 64, 129, 1048576 + 128, 1 << 31, 0xFFFFFF80)] + [
    dict(inputs=n) for n in (0, 1, 16, 127, 16384 + 128, 1 << 31, 0xFFFFFF80)]


def leaves_wrong_launches(name, code=None):
    """Nothing is written and nothing read out of place, whatever is wrong with the launch."""
    code = jobs.program(code or code_of(name))
    j = jobs.Job(code_name(name), 256, 256, "wrong")
    scratch = [0] * (j.inputs + 128)
    for case in REFUSED:
        out = jobs.run(code, name, j, scratch, blind=True, **case)
        expect("wrong launch", set(out) == {jobs.FILL}, f"{name} {case}")
    # Blocks 2 and 3 of a grid that is too long. The first two do their work.
    out = jobs.run(code, name, j, scratch)
    expect("long grid", out == jobs.run(code, name, j, scratch, grid=4) and set(out) != {jobs.FILL}, name)


def odd_numbers(code):
    """Zeros of both signs, subnormals and the ends of the range where nothing overflows."""
    j = jobs.Job(code, 128, 128, "odd")
    odd = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000, 0x4D800000, 0xCD800000]
    j.x = [odd[n * 5 % 8] for n in range(128)]
    j.row_scales = [[0, 0x80000000, 1, 0x3F800000, 0xBF800000, 0x00800000, 0x49800000][n % 7] for n in range(128)]
    for x, scale in (j.x, None), ([0] * 128, 0x71800000), ([0x80000000] * 128, 0x71800000), ([1] * 128, 0x71800000):
        j.x, j.row_scales = x, [scale] * 128 if scale else j.row_scales
        scratch = jobs.worn(jobs.oracle(TOOL, "fitq_input", j), j.inputs)
        expect("odd inputs", jobs.run(code_of("fitq_input"), "fitq_input", j) == scratch, code)
        name = f"fitq_project_{code}"
        expect("odd inputs", jobs.run(code_of(name), name, j, scratch) == jobs.oracle(TOOL, name, j, scratch), code)


def check_tool():
    """What the command line takes, and that a refusal leaves standard output empty."""
    expect("kernels", tool("kernels").stdout.decode().split() == jobs.KERNELS)
    all_of_them = tool("cubin", "all")
    expect("cubin all", all_of_them.stdout == tool("cubin", *jobs.KERNELS).stdout)
    check_image(jobs.KERNELS, all_of_them.stdout)
    for name in jobs.KERNELS:
        check_image([name], tool("cubin", name).stdout)
    check_image(jobs.KERNELS[:0:-1], tool("cubin", *jobs.KERNELS[:0:-1]).stdout)
    j = jobs.Job("fq4", 128, 128, "tool")
    right = jobs.pack([0, 128, 0] + j.input_signs + j.x)
    scratch = tool("oracle", "fitq_input", data=right).stdout
    expect("oracle", len(scratch) == 4 * 256)
    full = jobs.pack([128, 128, 1] + j.streams + j.row_scales + j.output_signs) + j.mask + scratch
    expect("oracle", len(tool("oracle", "fitq_project_fq4", data=full).stdout) == 512)

    def header(data, at, value):
        return data[:4 * at] + struct.pack("<I", value) + data[4 * at + 4:]
    refused = [((), b""), (("kernels", "all"), b""), (("code",), b""), (("code", "fitq_project_fq3"), b""), (("code", "all"), b""),
               (("code", *jobs.KERNELS[:2]), b""), (("cubin",), b""), (("cubin", "all", "fitq_input"), b""),
               (("cubin", "fitq_input", "fitq_input"), b""), (("cubin", "fitq_input", "x"), b""), (("listing", ""), b""),
               (("oracle", "fitq_input"), b""), (("oracle", "fitq_input"), right[:-1]), (("oracle", "fitq_input"), right + b"\0"),
               (("oracle", "fitq_input"), full), (("oracle", "fitq_project_fq2"), full), (("oracle", "fitq_project_fq6"), full),
               (("oracle", "fitq_project_fq4p5"), full), (("oracle", "fitq_project_fq1p75"), full), (("oracle", "fitq_project_fq4"), full[:-4]), (("oracle", "fitq_project_fq4"), full + bytes(4))]
    refused += [(("oracle", "fitq_input"), header(right, *h)) for h in ((0, 128), (1, 0), (1, 64), (1, 16512), (1, 0xFFFFFF80), (2, 1))]
    refused += [(("oracle", "fitq_project_fq4"), header(full, *h)) for h in ((0, 0), (0, 64), (0, 0xFFFFFF80), (0, 256), (1, 0), (2, 0), (2, 2))]
    for args, data in refused:
        r = tool(*args, data=data)
        expect("refusal", r.returncode == 2 and not r.stdout and r.stderr, f"{args} exit {r.returncode}, {len(r.stdout)} bytes")
    with open("/dev/full", "wb") as full_disk:
        r = subprocess.run([TOOL, "cubin", "all"], stdout=full_disk, stderr=subprocess.PIPE)
    expect("full disk", r.returncode == 1 and r.stderr)


# --- Planted mistakes

def changed(code, n, word):
    return code[:8 * n] + struct.pack("<Q", word) + code[8 * n + 8:]


def notices(name, code):
    """What the checks above say about this code, or None. The quick ones first."""
    j = jobs.Job(code_name(name), 256, 256, "mutant")
    scratch = jobs.worn(jobs.oracle(TOOL, "fitq_input", j), j.inputs)

    def runs(mask, scratch=scratch):
        j.mask = mask
        if scratch[0] == 0:
            j.row_scales = [0x71800000] * j.rows  # 2^100 shows whatever is not quite 0
        want = jobs.oracle(TOOL, name, j, scratch)
        got = jobs.run(code, name, j, scratch)
        expect("result", got == want if "project" in name else got[:258] == want[:258] and set(got[258:]) == {jobs.FILL})

    def many(inputs):
        # All 128 sums of a lane's four loads take part.
        wide = jobs.Job(code_name(name), 128, inputs, "mutant", mask=False)
        turned = jobs.worn(jobs.oracle(TOOL, "fitq_input", wide), inputs)
        expect("result", jobs.run(code, name, wide, turned) == jobs.oracle(TOOL, name, wide, turned))
    if "project" in name:
        nothing = jobs.worn([0] * len(scratch), j.inputs)
        return (attempt(lambda: runs(j.mask)) or attempt(lambda: runs(None)) or attempt(lambda: runs(None, nothing))
                or attempt(lambda: leaves_wrong_launches(name, code)) or attempt(lambda: many(4224)) or attempt(lambda: many(16384)))
    return attempt(lambda: runs(None)) or attempt(lambda: leaves_wrong_launches(name, code))


def without(name, at):
    code = code_of(name)
    word = jobs.unpack64(code)[at // 8]
    # A register that is set to 0 may be 0 already, like the counter of a loop that has ended. So that one gets 1.0.
    clears = decode.decode(word, at).startswith("MOV R") and decode.b(word) == "RZ" and word >> 56 == 0xE4
    one = 0x74000000001FC002 | 0x3F800000 << 23 | (word >> 2 & 0xFF) << 2
    return notices(name, changed(code, at // 8, one if clears else IDLE))


def shorter(name):
    """Every wait of three cycles or more cut to one, one at a time. Gives the addresses where nobody noticed."""
    code, least = body(code_of(name)), waits.load(HERE / "floors.tsv")
    return [at for n, (at, _, hint) in enumerate(code)
            if hint >= 0x22 and not waits.check(code[:n] + [(at, code[n][1], 0x20)] + code[n + 1:], least)[0]]


# file, text, instead. Each has to be noticed once the compiler is built again.
BROKEN = [
    ("isa", "0x78b803e780000002", "0x78b803e700000002"),       # the partner lane read as a register
    ("isa", "0x78b803e100000002", "0x78bb83e100000002"),       # one lane of four instead of one of 32
    ("source", "0x3210 + 0x1111 * (right / 8)", "0x3210 + 0x1111 * std.num.min(right / 8, 2)"),
    ("source", "c: w[n - 1], imm: right }", "c: w[n - 1], imm: right - 1 }"),
    ("source", "if k.state == 24 {", "if k.state == 23 {"),
    ("source", "k.weights == 8 && q % 2 == 1", "k.weights == 9 && q % 2 == 1"),
    ("source", "let few: u64 = if how == .Three { 8 } else { 4 }", "let few: u64 = if how == .Three { 8 } else { 3 }"),
    ("source", "let few: u64 = if how == .Three { 8 } else { 4 }", "let few: u64 = if how == .Three { 7 } else { 4 }"),
    ("source", "d.with(.Swap, second, 8)", "d.with(.Swap, second, 4)"),
    ("source", "d.with(.Swap, second, 4)", "d.with(.Swap, second, 8)"),
    ("source", "b: f.turn, c: two }", "b: f.half, c: two }"),
    ("source", "c: own[2], imm: 0x5432 }", "c: own[2], imm: 0x4321 }"),
    ("source", "        last = fifth\n", ""),
    ("source", "0x04040404", "0x0c0c0c0c"),
    ("source", "d.with(.ShlImm, bits, 3)), bits)", "d.with(.ShlImm, bits, 3)), ZERO)"),
    ("source", "d.with(.AddImm, first, 384)", "d.with(.AddImm, first, 368)"),
    ("source", "d.with(.MulImm, d.with(.ShrImm, s.rows, 4), k.tile)", "d.with(.MulImm, s.rows, k.tile / 16)"),
    ("source", "0x0c0c0c0c", "0x0c0c0c0f"),
    ("source", "let odd = d.of(.FMul, v[2 * h + 1], f[2 * h + 1])", "let odd = d.of(.FMul, v[2 * h + 1], f[2 * h])"),
    ("source", "for i in 0..4 {\n        let number", "for i in 0..3 {\n        let number"),
    ("source", "before: d.with(.AndImm, d.with(.AddImm, s.lane, 3), 3)", "before: d.with(.AndImm, d.with(.AddImm, s.lane, 2), 3)"),
    ("source", "imm: argument + 4 })", "imm: argument })"),
    ("waits", "else if is_exchange(op) { 26 } else { 10 }", "else if is_exchange(op) { 22 } else { 10 }"),
    ("waits", "else if is_exchange(op) { 26 } else { 10 }", "else if is_exchange(op) { 26 } else { 8 }"),
    ("waits", "FLAG_LATENCY: u64 = 14", "FLAG_LATENCY: u64 = 10"),
    ("waits", "if last.op == .Branch { out[last.imm].push(b) }", ""),
    ("order", "l.to = std.num.max(l.to, end)", "l.to = l.to"),
    ("order", "life.to = std.num.max(life.to, if late { at + 1 } else { at })", "life.to = std.num.max(life.from, at - 1)"),
    ("kernel", "if to % 7 == 0 { address_of(to) - 8 } else { address_of(to) }", "address_of(to) + 8"),
    ("image", "(parts[k].registers << 24)", "(parts[k].registers << 16)"),
    ("oracle", ".to_bits() ^ sign", ".to_bits()"),
    ("oracle", "4 * (l - 4 - 4 * (j / 2)) + 3", "4 * (l - 4 * (j / 2)) + 3"),
    ("oracle", "[(1, 7), (2, 6), (2, 7)]", "[(1, 7), (2, 7), (2, 6)]"),
]


def quick():
    """Everything that needs no large job, on whatever compiler is built."""
    for name in jobs.KERNELS:
        code = code_of(name)
        check_structure(name, code)
        check_waits(name, code)
    check_image(jobs.KERNELS, tool("cubin", "all").stdout)
    for c in jobs.WORDS:
        like_nvidia((c, 256, 256, True, 0))
        like_nvidia((c, 128, 4224, False, 3))
        leaves_wrong_launches(f"fitq_project_{c}")


# --- All together

def blood(*args):
    r = subprocess.run(["blood", *args], cwd=HERE.parent, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def unit_tests():
    code, said = blood("test")
    return "blood test: " + " ".join(said.split())[:160] if code else None


def build(mode):
    code, said = blood("build", "compiler", "-o", TOOL, *mode)
    return "" if code == 0 else said


def spread(tasks):
    """Runs (label, function, arguments) side by side and gives what went wrong."""
    wrong = []
    with concurrent.futures.ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        todo = [(label, pool.submit(attempt_call, f, args)) for label, f, args in tasks]
        for label, future in todo:
            said = future.result()
            if said:
                wrong.append(f"{label}: {said}")
    return wrong


def attempt_call(f, args):
    return attempt(lambda: f(*args))


def finish(wrong, passed):
    for line in wrong[:40]:
        print("WRONG", line)
    if wrong:
        raise SystemExit(f"{len(wrong)} wrong")
    print(passed)


def whole(release):
    mode = [] if release else ["--dev"]
    for args in (["check"], ["test", "--release"] if release else ["test"]):
        code, said = blood(*args)
        finish([f"blood {args[0]}: {said}"] if code else [], said.strip().splitlines()[-1])
    finish([x for x in [build(mode)] if x], "built")
    codes = {name: code_of(name) for name in jobs.KERNELS}
    tasks = [("tool and image", check_tool, ())]
    for name, code in codes.items():
        tasks += [(name, check_text, (name, code)), (name, check_structure, (name, code)), (name, leaves_wrong_launches, (name,))]
    expect("nvidia.tsv", set(recorded()) == set(nvidia.JOBS))
    tasks += [("NVIDIA's results", like_nvidia, (key,)) for key in nvidia.JOBS]
    for c in jobs.WORDS:
        tasks += [(c, like_fractions, (c,)), (c, like_vectors, (c,)), (c, odd_numbers, (c,)), (c, largest, (c, 1048576, 16384))]
    finish(spread(tasks), f"{len(tasks)} checks of {', '.join(f'{n} ({len(body(c))} instructions)' for n, c in codes.items())}")
    for name, code in codes.items():
        check_waits(name, code)
    print("no wait is shorter than the shortest of its kind in NVIDIA's code")


def notices_compiler():
    """What the checks say about the compiler as it is built now, or None."""
    try:
        # Some mistakes need many inputs. What makes no difference to these kernels is for the tests of the compiler itself.
        return attempt(quick) or attempt(lambda: largest("fq2", 1048576, 16384)) or unit_tests()
    except subprocess.CalledProcessError as e:
        # The reference may stop at a check of its own. Any other end of it says nothing about the mistake.
        said = e.stderr.decode(errors="replace")
        if e.returncode != 101 or not said.startswith("blood trap:"):
            raise
        return said.splitlines()[0]


def mutants():
    # A text that is no longer in the compiler would only show at the end of a long run.
    finish([f"planted mistake {file}: {text}" for file, text, _ in BROKEN
            if (HERE.parent / "compiler" / f"{file}.blood").read_text().count(text) != 1], f"{len(BROKEN)} mistakes to plant")
    finish([x for x in [build([])] if x], "built")
    # Whoever finds fault with everything would notice every mistake below.
    finish(spread([(f"{name} unbroken", notices, (name, code_of(name))) for name in jobs.KERNELS]), "nothing wrong with the kernels before that")
    tasks, idle = [], 0
    for name in jobs.KERNELS:
        for at, text, _ in body(code_of(name)):
            # The stack pointer is set because NVIDIA's code sets it. Nothing here has a stack.
            if text == "MOV RZ, RZ" or at == 8:
                idle += 1
            else:
                tasks.append((f"{name} {at:#x} {text}", without, (name, at)))
    with concurrent.futures.ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool:
        said = list(pool.map(call, [(f, args) for _, f, args in tasks], chunksize=8))
        missed = [label for (label, _, _), s in zip(tasks, said) if not s]
        finish([f"nobody misses {m}" for m in missed], f"{len(tasks)} instructions broken one at a time, each noticed ({idle} do nothing)")
        for name, unseen in zip(jobs.KERNELS, pool.map(shorter, jobs.KERNELS)):
            finish([f"{name}: shorter waits at {unseen}"] if len(unseen) > WAITS_FOR_A_LOOP[name] else [], f"{name}: short waits noticed")
    finish([x for x in [build(["--dev"]) or notices_compiler()] if x], "nothing wrong with the compiler before that")
    for file, text, instead in BROKEN:
        path = HERE.parent / "compiler" / f"{file}.blood"
        kept = path.read_text()
        expect("planted mistake", kept.count(text) == 1, f"{file}: {text}")
        path.write_text(kept.replace(text, instead))
        said = build(["--dev"])
        # It has to be the checks that notice, not the type checker.
        expect("planted mistake", not said, f"{file} {instead}: {said}")
        said = notices_compiler()
        path.write_text(kept)
        finish([] if said else [f"{file}: {instead}"], f"{file}: {said}")


def call(work):
    return work[0](*work[1])


def disassemble(path, out):
    """NVIDIA's disassembler on the bare code and on the image. Both have to read the same."""
    finish([x for x in [build(["--dev"])] if x], "built")
    lines = []
    image = HERE.parent / "all.cubin"
    image.write_bytes(tool("cubin", "all").stdout)
    r = subprocess.run([path, str(image)], capture_output=True, text=True, check=True)
    inside, now = {}, None
    for line in r.stdout.splitlines():
        section = decode.re.search(r"\.section\s+(\S+?),", line)
        if section:
            now = inside.setdefault(section[1][6:], {}) if section[1].startswith(".text.") else None
        m = decode.LINE.match(line)
        if m and now is not None:
            now[int(m[1], 16)] = decode.tidy(m[2])
    for name in jobs.KERNELS:
        raw = HERE.parent / "raw.bin"
        raw.write_bytes(code_of(name))
        r = subprocess.run([path, "-b", "SM37", str(raw)], capture_output=True, text=True, check=True)
        said = {int(m[1], 16): decode.tidy(m[2]) for m in map(decode.LINE.match, r.stdout.splitlines()) if m}
        expect("nvdisasm", said == {at: t for at, t, _ in read(raw.read_bytes())}, name)
        # There it names the targets of branches by labels, and leaves out the filling behind the end.
        plain = {at: t.split(" `(")[0] for at, t in inside[name].items()}
        want = {at: decode.re.sub(r"(BRA) .*", r"\1", t) for at, t in said.items() if t != "NOP"}
        expect("nvdisasm on the image", plain == want, name)
        lines += [f"{name}\t{at:#x}\t{text}\n" for at, text in sorted(said.items())]
    Path(out).write_text("".join(lines), "utf-8")
    print(f"NVIDIA's disassembler reads all {len(lines)} words as decode.py does")


if __name__ == "__main__":
    args = sys.argv[1:]
    code, said = blood("load", ".")
    if code:
        raise SystemExit(said)
    if args[:1] == ["--nvdisasm"] and len(args) == 3:
        disassemble(*args[1:])
    elif args == ["--mutants"]:
        mutants()
    elif args in ([], ["--release"]):
        whole(bool(args))
    else:
        raise SystemExit(__doc__)
