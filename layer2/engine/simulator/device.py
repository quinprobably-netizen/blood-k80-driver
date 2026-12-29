"""The FITQ half of the test card. `run` starts a program that was built on fake_drm.c with FITQ_TEST_DEVICE, and a second process
that plays the card for it.

The fake keeps the kernel's side: buffers in a memfd, mappings, commands, fences. For a launch whose entry is 0 it sends the
memfd and every mapping of the address space here. This file reads descriptor, bank, code and arguments through those
mappings, runs the code on the interpreter in projection/verify, and puts the words that the code stored back into the memfd.
It is told no kernel, format or expected answer. README.md has the faults and the limits.
"""
import contextlib
import hashlib
import json
import mmap
import multiprocessing
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import time

ROLES = ("streams", "row_scales", "input_signs", "output_signs", "mask", "x", "y", "scratch")
PLACES = ROLES + ("qmd", "bank", "code")
# A projection for two vectors has these twice, the second right behind the first, and the others once.
TWICE = ("x", "y", "scratch")
MAGIC = 0x51544946
ASK, MAP, ANSWER = struct.Struct("<4I5Q2I"), struct.Struct("<3Q2I"), struct.Struct("<2IiIQ200s")


class Broken(Exception):
    """The test asks for something that can't be, or this file is wrong. Never a verdict on the program."""


# ---- The caller's side ----

def parse_faults(text):
    """FITQ_TEST_FAULTS as (launch, what, arguments)."""
    out = []
    for item in filter(None, text.split(",")):
        try:
            launch, what, *rest = item.split(":")
            if what in ("before", "after") and len(rest) == 3 and rest[0] in PLACES and int(rest[1]) >= 0 and 0 <= int(rest[2]) < 8:
                out.append((int(launch), what, [rest[0], int(rest[1]), int(rest[2])]))
                continue
            if what == "partial" and len(rest) in (1, 2) and int(rest[0]) >= 0 and rest[1:] in ([], ["0"], ["1"]) or what in ("fault", "hang") and not rest:
                out.append((int(launch), what, [int(n) for n in rest]))
                continue
        except ValueError:
            pass
        raise ValueError(f"FITQ_TEST_FAULTS: {item!r}")
    return out


def run(argv, data, env=None, timeout=30, lease_fd=None):
    """subprocess.run of `argv` with `data` on standard input, `env` over the present environment and a card behind it.

    The result also has `launches`, a dict for each FITQ launch in order, and `unfired`, the faults of FITQ_TEST_FAULTS that
    never came about. A test that asks for a fault should look at it. Raises Broken if the card itself failed.
    """
    env = {**os.environ, **(env or {})}
    if lease_fd is not None:
        env["NANO_GUARD_FD"] = str(lease_fd)
    parse_faults(env.get("FITQ_TEST_FAULTS", ""))
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with ours, theirs:
        # A group of its own, so that its helpers go with it.
        card = subprocess.Popen([sys.executable, "-IB", str(Path(__file__).resolve()), "--serve", str(ours.fileno())], env=env, process_group=0,
                                pass_fds=[ours.fileno()], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            ours.close()
            keep = [theirs.fileno()] if lease_fd is None else [theirs.fileno(), lease_fd]
            done = subprocess.run([os.fspath(a) for a in argv], input=data, capture_output=True, timeout=timeout,
                                  env={**env, "FITQ_TEST_FD": str(theirs.fileno())}, pass_fds=keep)
            # The end of the socket ends the card. It writes its record only then, so its pipes never fill while a launch waits.
            theirs.close()
            try:
                out, err = card.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                raise Broken(f"the test device was still computing 30 s after the program ended with {done.returncode}") from None
        finally:
            if card.poll() is None:
                os.killpg(card.pid, signal.SIGKILL)
                card.communicate()
    if card.returncode != 0:
        raise Broken(f"the test device ended with {card.returncode}:\n{err.decode(errors='replace')}\nand the program with {done.returncode}:\n"
                     f"{done.stderr.decode(errors='replace')[-2000:]}")
    record = json.loads(out)
    done.launches, done.unfired = record["launches"], record["unfired"]
    return done


# ---- The card's side, in a process of its own ----

class Space:
    """One address space: ranges of addresses that lead to ranges of the memfd."""

    def __init__(self, fd, file_bytes, maps):
        self.maps = sorted(maps)
        if any(offset + size > file_bytes for _, size, offset, _, _ in maps):
            raise machine.Fault("a mapping without memory behind it")
        self.file = mmap.mmap(fd, file_bytes)

    def spans(self, at, size, buffer=None):
        """[(first address, end, offset in the file)] of what is mapped in the range, in order. With `buffer` only what leads to it."""
        out = []
        for start, length, offset, owner, _ in self.maps:
            low, high = max(at, start), min(at + size, start + length)
            if low < high and buffer in (None, owner):
                out.append((low, high, offset + low - start))
        return out

    def behind(self, at):
        """(buffer, whether it is video memory) behind an address. No buffer has the number -1."""
        return next(((buffer, video) for start, length, _, buffer, video in self.maps if start <= at < start + length), (-1, 0))

    def mapped(self, what, at, size):
        """The same, for a range without holes."""
        out = self.spans(at, size)
        if sum(high - low for low, high, _ in out) != size:
            raise machine.Fault(f"{what}: {size} bytes at {at:#x} are not all mapped")
        return out

    def read(self, what, at, size):
        return b"".join(self.file[offset:offset + high - low] for low, high, offset in self.mapped(what, at, size))

    def write(self, at, data):
        for low, high, offset in self.mapped("store", at, len(data)):
            self.file[offset:offset + high - low] = data[low - at:high - at]


class Memory:
    """What machine.Warp asks of a memory. An access has to lie inside one of the eight arguments, not only on a mapped page, and
    with two vectors inside one of them. Stores are kept back until the whole launch is over. `vectors` is [(name, address, bytes)]
    of what a launch for two has twice, mapped or not. It only helps to say what an address was meant for."""

    def __init__(self, file, windows, vectors=()):
        self.file, self.windows, self.vectors = file, windows, vectors
        self.stored, self.loaded, self.outputs = {}, {}, {}

    def find(self, at, size, write):
        if at % size:
            raise machine.Fault(f"address {at:#x} is not a multiple of {size}")
        for name, base, low, high, offset in self.windows:
            if low <= at and at + size <= high:
                if write:
                    self.outputs[name] = self.outputs.get(name, 0) + size // 4
                else:
                    seen = self.loaded.setdefault(name, [at - base, 0])
                    seen[0], seen[1] = min(seen[0], at - base), max(seen[1], at - base + size)
                return self.file, offset + at - low
        meant = next((f": byte {at - start} of {name}, where its buffer is not mapped" for name, start, length in self.vectors if start <= at < start + length), "")
        raise machine.Fault(f"{'store' if write else 'load'} of {size} bytes at {at:#x} is outside every argument{meant}")

    def load(self, at, size):
        return struct.unpack_from(f"<{size // 4}I", *self.find(at, size, False))

    def store(self, at, words):
        self.find(at, 4 * len(words), True)
        for n, word in enumerate(words):
            if at + 4 * n in self.stored:
                raise machine.Fault(f"two stores to {at + 4 * n:#x}")
            self.stored[at + 4 * n] = word


# What the frozen encoder in dispatch/ writes for every FITQ launch, but for grid, bank address and registers.
FIXED = {7: 0xBC000000, 11: 0x04014000, 13: 0x10001, 18: 32 << 16, 19: 0x10001, 20: 0x20000001, 30: 512 << 15, 47: 0x30000800}
FREE = {12: 0xFFFFFFFF, 29: 0xFFFFFFFF, 30: 0xFF, 46: 0xFF000000}


def descriptor(data):
    """(blocks, address of the bank, registers)"""
    q = struct.unpack("<64I", data)
    for n, word in enumerate(q):
        if word & ~FREE.get(n, 0) != FIXED.get(n, 0):
            raise machine.Fault(f"descriptor word {n} is {word:#x}")
    if not 0 < q[12] <= 8192:
        raise machine.Fault(f"a grid of {q[12]} blocks")
    return q[12], (q[30] & 0xFF) << 32 | q[29], q[46] >> 24


def registers(op, args):
    """The highest register that an instruction names or takes along."""
    top = max((int(n) for n in re.findall(r"\bR(\d+)", args)), default=-1)
    pair = re.search(r"\[R(\d+)", args)
    words = 4 if ".128" in op else 2 if ".64" in op else 1
    if pair and words > 1:
        value = [int(n) for n in re.findall(r"\bR(\d+)", args.replace(pair[0], ""))]
        top = max([top] + [n + words - 1 for n in value])
    if pair and op.startswith(("LD.", "LDG.", "ST.")):
        top = max(top, int(pair[1]) + 1)
    return top


def program(space, base):
    """Every instruction that control can get to from the first one, read from the card's memory. (program, end, registers)"""
    if base % 0x20000:
        raise machine.Fault(f"code at {base:#x} is not on 128 KiB")
    code, todo, top = {}, [0], -1
    while todo:
        at = todo.pop()
        while at not in code:
            if at < 0 or at % 8 or len(code) >= 16384:
                raise machine.Fault(f"no instruction at {at:#x}")
            word, = struct.unpack("<Q", space.read("code", base + at, 8))
            if at % 64 == 0:
                at += 8
                continue
            head, = struct.unpack("<Q", space.read("code", base + at - at % 64, 8))
            if head & ~(((1 << 56) - 1) << 2) != 8 << 56:
                raise machine.Fault(f"no control word at {at - at % 64:#x}, but {head:#018x}")
            text = decode.decode(word, at)
            if text is None:
                raise machine.Fault(f"unknown instruction {word:#018x} at {at:#x}")
            code[at] = text
            guard, op, args = re.match(r"(@\S+ )?(\S+) ?(.*)$", text).groups()
            top = max(top, registers(op, args))
            if op.startswith(("BRA", "SSY")):
                todo.append(int(args, 16))
            if op in ("BRA", "EXIT") and not guard:
                break
            at += 8
    end = max(code) + 8
    # Mesa saw page faults in the 256 bytes behind the last program.
    space.mapped("code and what is fetched ahead", base, end + 256)
    return machine.Program(sorted(code.items())), end, top + 1


def decoder_layout(bank):
    """The sizes come from the decoder ABI. Never use the tag to compute an answer."""
    rows, width, _, count, tag = struct.unpack_from("<5I", bank, 0x180)
    if not tag:
        return None
    # A tile of the worker has 262144 words. Dot, Mix and Gather may also have a whole table of the cache before them, and Gather
    # may pick 2048 rows of it.
    table = tag in (1, 2, 5) and width <= 256
    if not (1 <= tag <= 5 and rows and width and rows * width <= (17920 * 256 if table and rows <= 17920 else 262144)):
        raise machine.Fault("decoder dimensions or tag")
    valid_width = width == 1 and rows <= 4096 if tag == 4 else width % 32 == 0 and width <= 16384
    if not valid_width:
        raise machine.Fault("decoder vector length")
    if tag == 3 and rows != 1 or tag != 5 and count or tag == 5 and not 1 <= count * width <= (2048 * 256 if table and count <= 2048 else 262144):
        raise machine.Fault("decoder row count")
    name, b, out = (("dot", width, rows), ("mix", rows, width), ("scale", width, width),
                    ("rank", rows, rows), ("gather", count, count * width))[tag - 1]
    return name, {"streams": 4 * rows * width, "row_scales": 4 * b, "y": 4 * out}


def vectors(bank):
    """For how many vectors a projection is. For one the word is 0. A decoder operation has something else in it."""
    rows, inputs, _, mark, tag = struct.unpack_from("<5I", bank, 0x180)
    if tag or not mark:
        return 1
    if mark != 2:
        raise machine.Fault(f"a projection for {mark} vectors")
    # With a wrong shape for one the code leaves on its own. For two the sizes also say where the second vector is.
    if not (0 < rows <= 1 << 20 and 0 < inputs <= 1 << 14 and rows % 128 == 0 and inputs % 128 == 0):
        raise machine.Fault(f"two vectors of {inputs} inputs and {rows} rows")
    return 2


def sizes(rows, inputs):
    """Bytes of the arguments, x, y and scratch for one vector. Nothing in a launch says how long the streams are."""
    return {"row_scales": 4 * rows, "input_signs": inputs // 8, "output_signs": rows // 8, "mask": rows, "x": 4 * inputs, "y": 4 * rows,
            "scratch": 4 * (inputs + 128)}


def twice(at, rows, inputs):
    """[("y[1]", address, bytes)] of everything that a launch for two vectors has twice."""
    size = sizes(rows, inputs)
    return [(f"{name}[{n}]", at[name] + n * size[name], size[name]) for name in TWICE if at[name] for n in (0, 1)]


def part(name):
    """("y", 1) for "y[1]". An argument for one vector is part 0."""
    role, _, n = name.partition("[")
    return role, int(n[:-1] or 0)


def arguments(space, bank, others):
    """Windows of the eight arguments as far as they are mapped. How long the streams are depends on the format, which nothing in
    a launch says, so they go on to the first hole in the mappings or to whatever begins there next.

    With two vectors each has windows of its own, named like "y[1]". Those end where the buffer ends that the argument starts in,
    and no two arguments may overlap, mapped or not. What is missing only matters to the launch that touches it."""
    at = dict(zip(ROLES, struct.unpack_from("<8Q", bank, 0x140)))
    rows, inputs = struct.unpack_from("<2I", bank, 0x180)
    layout = decoder_layout(bank)
    if layout:
        _, size = layout
        if set(size) != {name for name in at if at[name]}:
            raise machine.Fault("expected three decoder buffers")
        windows = [(name, at[name], low, high, offset) for name, n in size.items()
                   for low, high, offset in space.mapped(name, at[name], n)]
        return at, rows, inputs, windows
    both = twice(at, rows, inputs) if vectors(bank) == 2 else []
    size = sizes(rows, inputs)
    end = at["streams"]
    for low, high, _ in space.spans(end, 1 << 40):
        if low == end:
            end = high
    size["streams"] = min([end] + [n for n in [*at.values(), *others] if n > at["streams"]]) - at["streams"]
    once = [(name, at[name], size[name]) for name in ROLES if at[name] and not (both and name in TWICE)]
    windows = [(name, base, low, high, offset) for name, base, length in once for low, high, offset in space.spans(base, length)]
    if both:
        order = sorted((base, length, name) for name, base, length in once + both)
        for (base, length, name), (behind, _, other) in zip(order, order[1:]):
            if base + length > behind:
                raise machine.Fault(f"{name} and {other} overlap")
        windows += [(name, base, low, high, offset) for name, base, length in both
                    for low, high, offset in space.spans(base, length, space.behind(at[part(name)[0]])[0])]
    return at, rows, inputs, windows


_job = None  # program, bank and memory of the present launch, for the helpers that are forked off it


def block(n):
    """What one block stored and loaded, its steps, and why it stopped if it did. What it had done by then counts as well."""
    code, bank, file, windows, both, longest = _job
    memory, warp, why = Memory(file, windows, both), None, None
    try:
        warp = machine.Warp(code, memory, bank, {"SR_CTAID.X": n, "SR_CTAID.Y": 0, "SR_TID.Y": 0})
        # No kernel of this kind takes more than 40 a weight column, for two vectors neither. A real card would stop a longer one
        # after ten seconds.
        warp.run(10000 + 200 * longest)
    except machine.Fault as e:
        why = str(e)
    except (LookupError, ArithmeticError, ValueError) as e:
        # Code that the interpreter reads but can't follow, such as a branch to nowhere. Anything else is a mistake of ours.
        why = f"{type(e).__name__}: {e}"
    return memory.stored, memory.loaded, memory.outputs, warp.steps if warp else 0, why


def execute(blocks, work):
    """`block` for each of them, one after the other. Whoever has heard enough closes this, and the rest is dropped."""
    if blocks == 1 or work < 4096:
        yield from map(block, range(blocks))
        return
    with multiprocessing.get_context("fork").Pool(min(4, blocks, os.cpu_count() or 1)) as pool:
        yield from pool.imap(block, range(blocks))


def collect(results, size, said):
    """The words that all blocks stored, and the arguments that those belong to. Everything goes into the record as it comes, so a
    launch that stops leaves there what it had read and stored until then, for each vector by itself."""
    stored, outputs, loaded, tokens = {}, set(), said["loaded"], said["tokens"]

    def extend(ranges, role, low, high):
        old = ranges.setdefault(role, [low, high])
        old[0], old[1] = min(old[0], low), max(old[1], high)

    for words, seen, wrote, steps, why in results:
        said["steps"] += steps
        for name, (low, high) in seen.items():
            role, n = part(name)
            start = n * size[role] if n else 0
            extend(loaded, role, start + low, start + high)
            if tokens and role in TWICE:
                extend(tokens[n]["loaded"], role, low, high)
        for name, count in wrote.items():
            role, n = part(name)
            outputs.add(role)
            if tokens and role in TWICE:
                tokens[n]["stored"] += count
        if why:
            raise machine.Fault(why)
        if stored.keys() & words.keys():
            raise machine.Fault(f"two blocks store to {min(stored.keys() & words.keys()):#x}")
        stored.update(words)
    return stored, outputs


def landing(words):
    """What a record says of [(address, word)] that got into memory, and their bytes."""
    data = struct.pack(f"<{len(words)}I", *(word for _, word in words))
    return {"out": words[0][0] if words else 0, "words": len(words), "sha256": hashlib.sha256(data).hexdigest()}, data


def compute(space, ask, faults, said):
    """One launch. Fills in the record `said` as it goes, and returns the first word stored and how many."""
    global _job
    _, sequence, _, _, code_at, qmd_at, stack, share, _, _, _ = ask

    def flip(place, byte, bit):
        base = {"qmd": qmd_at, "bank": said["bank"], "code": code_at}.get(place) or said["arguments"][place]
        if not space.spans(base + byte, 1):
            raise Broken(f"launch {sequence}: nothing is mapped at byte {byte} of {place}")
        space.write(base + byte, bytes([space.read(place, base + byte, 1)[0] ^ 1 << bit]))

    def due(*names):
        for f in faults:
            if f[0] == sequence and f[1] in names:
                said["faults"].append(list(f))
                yield f[2]

    def point(at):
        said["arguments"] = at
        said["video"] = [name for name in ROLES if at[name] and space.behind(at[name])[1]]

    # The addresses before anything is damaged, then all of it again as the card finds it.
    said.update(kind="none", code=code_at, qmd=qmd_at, video=[], tokens=[])
    _, said["bank"], _ = descriptor(space.read("descriptor", qmd_at, 256))
    point(dict(zip(ROLES, struct.unpack_from("<8Q", space.read("bank", said["bank"], 512), 0x140))))
    for where in due("before"):
        flip(*where)
    for _ in due("fault"):
        raise machine.Fault("the test asked for a fault")
    if any(True for _ in due("hang")):
        return None

    blocks, bank_at, room = descriptor(space.read("descriptor", qmd_at, 256))
    if qmd_at % 256 or bank_at % 256:
        raise machine.Fault("descriptor or bank is not on 256 bytes")
    bank = space.read("bank", bank_at, 512)
    if stack % 0x20000 or share < 64 * 0x800:
        raise machine.Fault(f"a stack of {share:#x} for each unit at {stack:#x}")
    space.mapped("stack of 13 units", stack, 13 * share)
    code, end, used = program(space, code_at)
    if used > room:
        raise machine.Fault(f"the code uses {used} registers and the descriptor gives it {room}")
    at, rows, inputs, windows = arguments(space, bank, (qmd_at, bank_at, code_at))
    said.update(bank=bank_at, blocks=blocks, rows=rows, inputs=inputs, registers=room, used=used, code_bytes=end)
    point(at)

    layout, count, size = decoder_layout(bank), vectors(bank), sizes(rows, inputs)
    longest = min(max(inputs, rows) if layout else inputs, 1 << 16)
    _job = code, struct.unpack("<128I", bank), space.file, windows, twice(at, rows, inputs) if count == 2 else (), longest
    said.update(steps=0, loaded={}, tokens=[] if layout else [{"loaded": {}, "stored": 0, **landing([])[0]} for _ in range(count)])
    with contextlib.closing(execute(blocks, blocks * longest * count)) as results:
        stored, outputs = collect(results, size, said)
    if outputs - {"y", "scratch"} or len(outputs) > 1:
        raise machine.Fault(f"stores to {', '.join(sorted(outputs))}")
    if outputs & said["loaded"].keys():
        raise machine.Fault(f"loads from {', '.join(outputs)}, which the same launch stores to")
    if outputs:
        # Two addresses can lead to one buffer. The output must not lie in anything else that the launch is made of.
        output, = outputs
        said["kind"] = layout[0] if layout else {"scratch": "input", "y": "project"}[output]
        parts = [(name, offset, offset + high - low) for name, _, low, high, offset in windows]
        for name, start, length in (("descriptor", qmd_at, 256), ("bank", bank_at, 512), ("code", code_at, end)):
            parts += [(name, offset, offset + high - low) for low, high, offset in space.spans(start, length)]
        for name, low, high in parts:
            for other, start, stop in parts:
                if other != name and part(other)[0] == output and low < stop and start < high:
                    raise machine.Fault(f"{other} and {name} share memory")

    landed = sorted(stored.items())
    # The addresses of each vector of the output.
    places = [range(at[o] + n * size[o], at[o] + (n + 1) * size[o]) for n in range(len(said["tokens"])) for o in outputs]
    for most, *which in due("partial"):
        if which and which[0] >= len(said["tokens"]):
            raise Broken(f"launch {sequence} has no vector {which[0]}")
        gone = {a for a, _ in [x for x in landed if not which or places and x[0] in places[which[0]]][most:]}
        landed = [x for x in landed if x[0] not in gone]
    for token, place in zip(said["tokens"], places):
        token.update(landing([x for x in landed if x[0] in place])[0])
    whole, data = landing(landed)
    said.update(whole)
    start = 0
    for n in range(1, len(landed) + 1):
        if n == len(landed) or landed[n][0] != landed[n - 1][0] + 4:
            space.write(landed[start][0], data[4 * start:4 * n])
            start = n
    for where in due("after"):
        flip(*where)
    lane = os.environ.get("FAKE_DRM_FLIP")
    if lane is not None and said["kind"] == "project" and int(lane) < rows * count:
        flip("y", 4 * int(lane), 0)
    return said["out"], said["words"]


def serve(fd):
    faults = parse_faults(os.environ.get("FITQ_TEST_FAULTS", ""))
    launches = []
    with socket.socket(fileno=fd) as line:
        while True:
            data, fds, flags, _ = socket.recv_fds(line, 1 << 16, 1)
            if not data:
                break
            if len(data) < ASK.size or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(fds) != 1:
                raise Broken("a launch that is cut off")
            ask = ASK.unpack_from(data)
            if ask[0] != MAGIC or ask[1] != len(launches) or len(data) != ASK.size + ask[9] * MAP.size:
                raise Broken(f"no launch: {ask}")
            said = {"die": ask[2], "launch": ask[3], "mappings": ask[9], "peer_busy": ask[10], "faults": [], "error": None}
            launches.append(said)
            began = time.monotonic()
            result, why, space = (0, 0), "", None
            try:
                space = Space(fds[0], ask[8], list(MAP.iter_unpack(data[ASK.size:])))
                result = compute(space, ask, faults, said)
            except machine.Fault as e:
                why = said["error"] = str(e)
            finally:
                os.close(fds[0])
                if space:
                    space.file.close()
            said["seconds"] = round(time.monotonic() - began, 3)
            if result is None:
                # Never answers. The next thing to come is the end of the program.
                if line.recv(1):
                    raise Broken("another launch behind one that hangs")
                break
            try:
                line.send(ANSWER.pack(MAGIC, ask[1], -1 if why else 0, result[1], result[0], why.encode("ascii", "replace")[:199]))
            except BrokenPipeError:
                said["error"] = "the program was gone before the answer"
                break
    fired = [f for said in launches for f in said["faults"]]
    json.dump({"launches": launches, "unfired": [list(f) for f in faults if list(f) not in fired]}, sys.stdout)


if __name__ == "__main__":
    if sys.argv[1:2] != ["--serve"] or len(sys.argv) != 3:
        raise SystemExit("started by device.run")
    here = Path(__file__).resolve().parent
    # Beside this folder in a test's private copy, and under fitq37/ in the source tree.
    places = [here.parent / "projection/verify", here.parents[1] / "fitq37/projection/verify"]
    sys.path[:0] = [str(p) for p in places if (p / "machine.py").is_file()][:1]
    import decode
    import machine
    serve(int(sys.argv[2]))
