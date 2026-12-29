"""Projections through K80.open_qepler with the machine code of our compiler, inside box.sh. check.sh starts it.

Blood owner -> launch.c -> fake libcuda -> the emitted code on the CPU interpreter of layer2/fitq37/projection/verify.
The result of a launch goes back into the bank, so what the owner returns is what the code stored there. Nothing here
says how fast it is, or that NVIDIA's loader takes the image.
"""
import hashlib
import os
from pathlib import Path
import re
import runpy
import socket
import struct
import subprocess
import sys
import threading

ROOT = Path.cwd()
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / "driver"), str(ROOT / "run/verify")]
import check as base
import jobs
import machine

TOOL = str(ROOT / "run/fitq37")
CODES = list(jobs.WORDS)
KERNELS = jobs.KERNELS
CLOCK = ["clock_gettime", "nanosleep"]
BUILD = "--release" if base.RELEASE else "--dev"
TEARDOWN = {"cuMemFree_v2", "cuMemFreeHost", "cuStreamDestroy_v2", "cuEventDestroy_v2", "cuModuleUnload", "cuCtxDestroy_v2"}
WORK = {"cuLaunchKernel", "cuMemcpyHtoDAsync_v2", "cuMemcpyDtoHAsync_v2", "cuMemcpy2DAsync_v2"}
check, entry = base.check, base.entry
vector = runpy.run_path(str(ROOT / "driver/v4c/compare.py"))


# --- The other end of fake.c

def texts(image):
    """Name of a kernel -> its code, from the ELF that the owner loads."""
    at, = struct.unpack_from("<Q", image, 40)
    count, names = struct.unpack_from("<HH", image, 60)
    table = [struct.unpack_from("<IIQQQQIIQQ", image, at + 64 * n) for n in range(count)]
    out = {}
    for s in table:
        start = table[names][4] + s[0]
        name = image[start:image.index(0, start)].decode()
        if name.startswith(".text."):
            out[name[6:]] = image[s[4]:s[4] + s[5]]
    return out


class Card:
    """Answers the launches and context switches of one process."""

    def __init__(self, programs, page=None, revoke=0):
        self.programs, self.page, self.revoke = programs, page, revoke
        self.near, self.far = socket.socketpair()
        self.switches, self.launches, self.wrong = 0, [], []

    def read(self, size):
        data = bytearray()
        while len(data) < size:
            piece = self.near.recv(size - len(data))
            if not piece:
                return None
            data += piece
        return bytes(data)

    def serve(self):
        while (head := self.read(160)) is not None:
            kind, die, *shape = struct.unpack_from("<9I", head)
            base_at, size = struct.unpack_from("<QQ", head, 144)
            if kind == 2:
                self.switches += 1
                if self.switches == self.revoke:
                    os.pwrite(self.page, struct.pack("<I", 0), 0)
                self.near.sendall(struct.pack("<i", 0))
                continue
            bank = self.read(size)
            name = head[40:72].split(b"\0")[0].decode()
            try:
                bank = self.launch(name, shape, head[72:144], base_at, bank)
                self.launches.append((die, name, *shape))
                self.near.sendall(struct.pack("<i", 0) + bank)
            except (machine.Fault, KeyError) as e:
                self.wrong.append(f"die {die} {name} {shape}: {type(e).__name__} {e}")
                self.near.sendall(struct.pack("<i", 719))

    def launch(self, name, shape, params, start, bank):
        """Runs every block. Each argument is a buffer of its own with the exact size that the kernels are given."""
        gx, gy, gz, bx, by, bz, _ = shape
        *at, rows, cols = struct.unpack("<8Q2I", params)
        words = jobs.WORDS[name[13:]] if name != "fitq_input" else 0
        sizes = {"streams": rows // 16 * (cols // 16) * words * 4, "row_scales": 4 * rows, "input_signs": cols // 8,
                 "output_signs": rows // 8, "mask": rows, "x": 4 * cols, "y": 4 * rows, "scratch": 4 * (cols + 128)}
        at = dict(zip(sizes, at))
        used, out = (("input_signs", "x"), "scratch") if not words else (
            ("streams", "row_scales", "output_signs", "mask", "scratch"), "y")
        end = start
        for key in sorted((k for k in sizes if at[k]), key=at.get):
            if at[key] < end or at[key] + sizes[key] > start + len(bank) or at[key] % 16:
                raise machine.Fault(f"{key} at {at[key]:#x} overlaps, is outside the bank or is not aligned")
            end = at[key] + sizes[key]
        memory = machine.Memory()
        for key in (*used, out):
            if at[key]:
                k = at[key] - start
                memory.add(key, at[key], bank[k:k + sizes[key]], key == out)
        for z in range(gz):
            for token in range(gy):
                for block in range(gx):
                    machine.launch(self.programs[name], memory, list(struct.unpack("<18I", params)), (block, token), (bx, by))
        k = at[out] - start
        return bank[:k] + jobs.pack(memory.words(out)) + bank[k + sizes[out]:]


def drive(mode, vectors, image, revoke=0, env=None, page=False, kernels=None):
    """One process of the driver. Gives its run and the card that answered it."""
    fd = os.memfd_create("qepler-lease", 0)
    os.ftruncate(fd, 4096)
    # The clock of fake.c starts at 5000 ms and stands still, so this stamp is never old.
    os.pwrite(fd, struct.pack("<II", 44, 5000), 0)
    card = Card(kernels, fd, revoke)
    binds = [(str(image), "/qepler.cubin")] + [(str(p), f"/v{n}") for n, p in enumerate(vectors)]
    settings = {"QEPLER_FD": card.far.fileno(), "LD_PRELOAD": "/fake/libcuda.so.1", **(env or {})}
    server = threading.Thread(target=card.serve)
    server.start()
    try:
        run = base.run_smoke([mode, str(fd if page else 0), *(f"/v{n}" for n in range(len(vectors)))], "qepler", binds, settings,
                             patience=600, pass_fds=(fd, card.far.fileno()), binary="qdriver")
    finally:
        card.far.close()
        server.join()
        card.near.close()
        os.close(fd)
    return run, card


# --- What a projection should give

class Case:
    """A matrix in two halves, as the driver reads it, and the answer of the compiler's CPU reference."""

    def __init__(self, name, code, rows, cols, data, masked, reviewed=None):
        self.name, self.code, self.rows, self.cols, self.reviewed = name, code, rows, cols, reviewed
        self.masked = masked
        self.path = ROOT / f"tmp/{name}.vector"
        stored = data["d0.stored"] + data["d1.stored"]
        self.path.write_bytes(struct.pack("<5I", CODES.index(code), cols, *rows, masked) + jobs.pack(
            data["x"] + data["scales"] + data["input_signs"] + data["output_signs"] + stored) + bytes(data["mask"]))
        self.streams = [data["d0.upload"], data["d1.upload"]]
        self.y, first = [], 0
        for half, n in enumerate(rows):
            j = jobs.Job(code, 128, 128, 0)
            j.rows, j.inputs, j.streams = n, cols, self.streams[half]
            j.x, j.input_signs = data["x"], data["input_signs"]
            j.row_scales = data["scales"][first:first + n]
            j.output_signs = data["output_signs"][first // 32:(first + n) // 32]
            j.mask = bytes(data["mask"][first:first + n]) if masked else None
            self.y.append(jobs.oracle(TOOL, f"fitq_project_{code}", j, jobs.oracle(TOOL, "fitq_input", j)))
            first += n
        self.mask = data["mask"]

    def words(self):
        """Everything that the driver prints: the streams read back, then the rows."""
        return self.streams[0] + self.streams[1] + self.y[0] + self.y[1]

    def launches(self):
        """For each die the rotation of the inputs and then the projection: one warp a block, no shared memory."""
        return [(die, name, blocks, 1, 1, 32, 1, 1, 0) for die in (0, 1) for name, blocks in (
            ("fitq_input", self.cols // 128), (f"fitq_project_{self.code}", self.rows[die] // 128))]


def reviewed(code):
    m, data = vector["read"](ROOT / f"run/verify/vectors/{code}.txt")
    return Case(code, code, (int(m["d0.rows"]), int(m["d1.rows"])), int(m["n_in"]), data, int(m["masked"]), [data["d0.y"], data["d1.y"]])


def made(code, rows, cols, masked):
    """Shapes for which v4c would get another number of warps. The order of the streams comes from exact.py."""
    import exact
    halves = [jobs.Job(code, n, cols, f"half {k}", mask=masked) for k, n in enumerate(rows)]
    data = {"x": halves[0].x, "input_signs": halves[0].input_signs, "mask": [],
            "scales": halves[0].row_scales + halves[1].row_scales, "output_signs": halves[0].output_signs + halves[1].output_signs}
    for k, j in enumerate(halves):
        data[f"d{k}.upload"], data[f"d{k}.stored"] = j.streams, exact.stored(code, j.streams)
        # The owner takes 0 and 1 only.
        data["mask"] += [int(b != 0) for b in j.mask] if masked else []
    return Case(f"{code}-{rows[0]}+{rows[1]}x{cols}", code, rows, cols, data, int(masked))


# --- Checks

def clean(run):
    return bool(run.log) and run.log[-1].endswith(base.CLEAN)


def told(run, card):
    return f"exit={run.code} err={run.err.strip()[:300]!r} card={card.wrong[:2]} last={run.log[-1:]}"


def failed_closed(run, *words):
    return run.code == 3 and not run.out and all(w in run.err for w in words)


def check_image(image, others):
    pinned = re.search(r'QEPLER_SHA256: str = "([0-9a-f]{64})"', (ROOT / "driver/k80/qepler.blood").read_text())[1]
    got = hashlib.sha256(image.read_bytes()).hexdigest()
    check("pinned image", got == pinned, f"the compiler gives {got}, k80/qepler.blood has {pinned}")
    check("pinned image", list(texts(image.read_bytes())) == KERNELS, "not the ten kernels for one vector")
    # The loader finds the size of each argument there, and launch.c passes ten slots of eight bytes.
    check("pinned image", others[0].read_bytes() != image.read_bytes(), "the paired image is the same")


def check_projections(cases, image, programs):
    for case in cases:
        for mode, env in (("run", {"FAKE_CUDA_PENDING": "2"}), ("split", None)):
            if mode == "split" and case is not cases[0]:
                continue
            run, card = drive(mode, [case.path], image, env=env, kernels=programs)
            words = [int(x) for x in run.out.split()]
            rows = sum(case.rows)
            check("Qepler projection", run.code == 0 and not run.err and clean(run) and not card.wrong, f"{case.name} {mode} {told(run, card)}")
            check("Qepler launches", card.launches == case.launches(), f"{case.name} {card.launches}")
            check("Qepler streams on the card", words[:-rows] == case.streams[0] + case.streams[1], case.name)
            check("Qepler rows, bit for bit", words[-rows:] == case.y[0] + case.y[1], case.name)
            if case.reviewed and len(words) > rows:
                for die, (first, want) in enumerate(zip((0, case.rows[0]), case.reviewed)):
                    part = slice(first, first + case.rows[die])
                    far = vector["error"](words[-rows:][part], want, case.mask[part])
                    check("Qepler and the reviewed vectors", far < 5e-6, f"{case.name} die {die}: {far:.3g}")
    # All nine codes under one owner, each in the space of the one before, with streams put in order by the caller.
    run, card = drive("worker", [c.path for c in cases], image, kernels=programs)
    check("nine codes under one owner", run.code == 0 and not run.err and clean(run) and not card.wrong
          and [int(x) for x in run.out.split()] == sum((c.words() for c in cases), [])
          and card.launches == sum((c.launches() for c in cases), []), told(run, card))


def check_refusals(case, image, others, programs):
    """Nothing but the pinned bytes reaches CUDA, not even cuInit."""
    whole = image.read_bytes()
    for name, data in (("one bit", bytes([*whole[:-1], whole[-1] ^ 1])), ("one bit of code", whole[:9000] + bytes([whole[9000] ^ 4]) + whole[9001:]),
                       ("cut", whole[:-1]), ("longer", whole + b"\0"), ("empty", b"")):
        others = [*others, ROOT / f"tmp/{name.replace(' ', '-')}.cubin"]
        others[-1].write_bytes(data)
    for path in others:
        run, card = drive("run", [case.path], path, kernels=programs)
        check("other images", failed_closed(run, "BadDevice", "digest") and not run.calls, f"{path.name} {told(run, card)}")
    for mode, why in (("file", "BadDevice"), ("s30", "BadDevice"), ("stale", "LeaseExpired")):
        run, card = drive(mode, [case.path], image, kernels=programs)
        check("other images", failed_closed(run, why) and not run.calls, f"{mode} {told(run, card)}")
    # The same bytes through the old door get v4c's launch. The code ends at once, and the poison in y stops the result.
    run, card = drive("plain", [case.path], image, kernels=programs)
    shapes = [x[5:] for x in card.launches if x[1] != "fitq_input"]
    check("Qepler image in K80.open", failed_closed(run, "OutputInvalid") and not card.wrong and len(shapes) == 2
          and all(by > 1 and shared == 512 * by for _, by, _, shared in shapes), f"{shapes} {told(run, card)}")


def check_faults(case, image, programs):
    good, _ = drive("run", [case.path], image, kernels=programs)
    names = [entry(c) for c in good.calls]
    first = names.index("cuMemcpyHtoDAsync_v2")
    makes = {"cuCtxCreate_v2", "cuModuleLoadData", "cuModuleGetFunction", "cuMemAlloc_v2", "cuMemAllocHost_v2", "cuStreamCreate", "cuEventCreate"}
    check("setup faults", names[:first].count("cuModuleLoadData") == 2 and "cuModuleLoad" not in names, f"{names[:first]}")
    for n, name in enumerate(names[:first], 1):
        # A context switch before the first copy belongs to the upload. The owner still has nothing on the card then.
        for fault in ["refuse 200"] + ["hollow 0"] * (name in makes):
            run, card = drive("run", [case.path], image, env={"FAKE_CUDA_FAULT": f"{n} {fault}"}, kernels=programs)
            check("setup faults", failed_closed(run) and clean(run) and not WORK & {entry(c) for c in run.calls}, f"{name}@{n} {fault} {told(run, card)}")
    launches = [n for n, name in enumerate(names, 1) if name == "cuLaunchKernel"]
    check("live faults", len(launches) == 4, f"{launches}")
    for n in [*launches, len(names) - names[::-1].index("cuEventQuery")]:
        run, card = drive("run", [case.path], image, env={"FAKE_CUDA_FAULT": f"{n} refuse 719"}, kernels=programs)
        check("live faults", failed_closed(run, "719") and len(run.calls) == n and not TEARDOWN & {entry(c) for c in run.calls},
              f"{names[n - 1]}@{n} {told(run, card)}")


def check_lease(case, image, programs):
    """A lease that ends inside a context switch. Once there is work on a die, that switch is the last thing that CUDA hears.
    Before that, everything is given back in order."""
    good, card = drive("run", [case.path], image, page=True, kernels=programs)
    names = [entry(c) for c in good.calls]
    first, last = names.index("cuMemcpyHtoDAsync_v2"), len(names) - 1 - names[::-1].index("cuMemcpyDtoHAsync_v2")
    total = names[:last].count("cuCtxSetCurrent")
    check("lease ends in a switch", good.code == 0 and total >= 6 and "cuLaunchKernel" in names[first:], told(good, card))
    for n in range(1, total + 1):
        run, card = drive("run", [case.path], image, page=True, revoke=n, kernels=programs)
        calls = [entry(c) for c in run.calls]
        at = [k for k, name in enumerate(names) if name == "cuCtxSetCurrent"][n - 1]
        stopped = calls == names[:at + 1] if at > first else calls[:at + 1] == names[:at + 1] and clean(run) and not WORK & set(calls)
        check("lease ends in a switch", failed_closed(run, "LeaseExpired") and stopped, f"switch {n}, then {calls[at + 1:][:3]} {told(run, card)}")
    # One launch on each die comes right behind a switch.
    check("lease ends in a switch", sum(pair == ("cuCtxSetCurrent", "cuLaunchKernel") for pair in zip(names, names[1:])) == 2, "no such launch")


def check_rest(case, image, programs):
    """Rest by time: 56 seconds for 44 of work, at a pace of 44."""
    took = 7_000_000
    run, card = drive("run", [case.path], image, env={"QEPLER_LAUNCH_NS": took}, kernels=programs)
    slept = [int(line.split()[1]) for line in run.log if line.startswith("sleep_ns ")]
    want = 4 * took * 56 / 44
    check("rest by time", run.code == 0 and abs(sum(slept) - want) <= len(slept) + 1 and max(slept, default=0) <= 10_000_000,
          f"{sum(slept)} ns in {len(slept)} pieces, wanted {want:.0f} {told(run, card)}")


# --- Planted mistakes

DEVICE, QEPLER = "k80/device.blood", "k80/qepler.blood"
MISTAKES = [
    ("v4c's warps", QEPLER, "if kernels.is_qepler() { ([32, 1, 1], 0) }", "if false { ([32, 1, 1], 0) }"),
    ("shared memory", QEPLER, "([32, 1, 1], 0) }", "([32, 1, 1], 512) }"),
    ("no digest", QEPLER, "if image_sha256(image.view_of()) != QEPLER_SHA256", "if false"),
    ("any split", QEPLER, "if kernels.is_qepler() && split > 1", "if false"),
    ("space for a refused part", DEVICE, "    check_split(k.kernels, split)?\n    let i", "    let i"),
    ("opened as v4c", DEVICE, "open_dies(cfg, .V4c, .Qepler)?", "open_dies(cfg, .V4c, .Nvidia)?"),
    ("no lease after a switch", DEVICE, "let _ = k.ensure_ready()?\n    }\n}\n\n/// Clean reverse-order", "\n    }\n}\n\n/// Clean reverse-order"),
    ("v4c's energy", DEVICE, "    if k.kernels == .Nvidia {\n        for die", "    if true {\n        for die"),
    ("streams as stored", DEVICE, "reorder_streams(mut chunk, n / slab * 128, 16, p.code)?", ""),
    ("y and scratch the other way round", DEVICE, "base + p.x, y, base + p.scratch, p.rows", "base + p.x, base + p.scratch, y, p.rows"),
    ("inputs before rows", DEVICE, "base + p.x, y, base + p.scratch, p.rows, p.cols", "base + p.x, y, base + p.scratch, p.cols, p.rows"),
    ("a block too few", DEVICE, "[(p.rows / 128).to_u32(), 1, 1], blocks[i]", "[(p.rows / 128 - (if p.rows > 128 { 1 } else { 0 })).to_u32(), 1, 1], blocks[i]"),
    ("overlapping expert streams", DEVICE, "p.streams < q.end_offset && q.streams < p.end_offset", "p.streams < q.streams && q.streams < p.end_offset"),
]


def build_driver(mode):
    base.blood("build", mode, "qdriver.main", "-o", str(ROOT / "qdriver"))


def main():
    base.isolation()
    source = (ROOT / "driver/k80/check-qepler/driver.blood.in").read_text()
    base.write(f"{ROOT}/driver/qdriver/driver.blood", source)
    base.write(f"{ROOT}/driver/qdriver/package.blood", (ROOT / "driver/v4c/package.blood").read_text().replace('"v4c"', '"qdriver"'))
    base.write(f"{ROOT}/driver/workspace.blood", 'Workspace { members: ["cuda", "k80", "qdriver"] }\n')
    names = [line.split()[0] for line in open(ROOT / "driver/abi.txt", encoding="ascii") if line.strip() and line[0] != "#"]
    base.link_stub(names + [base.LOCK])
    base.sh("clang", "-c", "-fPIC", "-O1", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Wno-unused-value", "-Wno-unused-function",
            "-o", f"{ROOT}/tmp/qepler.o", f"{ROOT}/driver/k80/check-qepler/fake.c")
    base.build_fake("qepler", names + [base.LOCK] + CLOCK, ("qepler.o",))

    base.sh("blood", "build", BUILD, "compiler", "-o", TOOL, cwd=ROOT / "run")

    def emit(name, *kernels):
        path = ROOT / f"tmp/{name}.cubin"
        path.write_bytes(subprocess.run([TOOL, "cubin", *kernels], capture_output=True, check=True).stdout)
        return path
    image = emit("qepler", "all")
    pairs = subprocess.run([TOOL, "pairs"], capture_output=True, check=True, text=True).stdout.split()
    others = [emit("pairs", *pairs), emit("nine", *KERNELS[:-1]), emit("turned", *KERNELS[::-1])]
    programs = {name: jobs.program(code) for name, code in texts(image.read_bytes()).items()}
    cases = [reviewed(code) for code in CODES]
    small = cases[0]

    def everything(quick=False):
        check_projections(cases if quick else cases + [
            made("fq2", (8192, 128), 128, False), made("fq6", (3072, 1536), 128, True), made("fq1p75", (128, 256), 2048, True)], image, programs)
        check_refusals(small, image, others, programs)
        if not quick:
            check_faults(small, image, programs)
        check_lease(small, image, programs)
        check_rest(small, image, programs)

    if "--mutants" not in sys.argv:
        print(base.blood("check").strip())
        lint = base.blood("lint").strip()
        check("lint", "0 lint findings" in lint, lint)
        build_driver(BUILD)
        check_image(image, others)
        everything()
        for group, (passed, total) in base.tally.items():
            print(f"{passed:4}/{total:<4} {group}")
        failed = sum(total - passed for passed, total in base.tally.values())
        print(f"{'FAIL' if failed else 'PASS'} {sum(t for _, t in base.tally.values())} checks, {failed} failed ({BUILD[2:]} build, fake libcuda only)")
        return 1 if failed else 0

    survived = 0
    for name, file, old, new in [("nothing", DEVICE, "", "")] + MISTAKES:
        path = ROOT / "driver" / file
        text = path.read_text()
        if old and text.count(old) != 1:
            sys.exit(f"{name}: {old!r} is there {text.count(old)} times")
        path.write_text(text.replace(old, new) if old else text)
        build_driver("--dev")
        path.write_text(text)
        base.tally.clear()
        with open(os.devnull, "w", encoding="ascii") as quiet:
            sys.stdout, shown = quiet, sys.stdout
            try:
                everything(quick=True)
            finally:
                sys.stdout = shown
        wrong = [group for group, (passed, total) in base.tally.items() if passed < total]
        fine = bool(wrong) == bool(old)
        survived += not fine
        print(f"{'ok      ' if fine else 'SURVIVED'} {name}: {', '.join(wrong) or 'nothing noticed'}", flush=True)
    print(f"{'FAIL' if survived else 'PASS'} {len(MISTAKES)} planted mistakes, {survived} unexpected")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())
