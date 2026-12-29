"""The worker with its streams in memory of the cards, inside box.sh, in the private copy that check.sh made."""
from concurrent.futures import ThreadPoolExecutor
from math import gcd
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import footprint
from simulator import device

LEFT, RIGHT, FLAG = "/fake/nouveau", "/fake/peer", "--on-the-spare-k80"
FILES = ["model/config.json", "model/index", "model"]
WORKER = HERE / "drm_ffi"
REPORT = re.compile(rb"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), "
                    rb"channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)(?:\nfake: copies (\d+))?")
PAGE, LARGE, BLOCK = 4096, 131072, 32 << 20
# Room for a cache on die 0, which the changed worker asks for beside the weights. The largest of all buffers.
CACHE = 32 * LARGE
# What the worker leaves alone of a card, and the bank of what the CPU reaches of it at one time.
SPARE, DRIVER = 64 << 20, 16 << 20
# The buffer in system memory that copies go through, the first of a die.
STAGE = PAGE + 2 * (1 << 20)
# What each of the changed workers asks for. `copied` lets the cards copy, the others the CPU. `shifted` is `video` with a buffer in the
# place of that for copies, so that all others have the same addresses as in `copied`.
ASKED = {
    "cache": f"Video {{ weights: false, kv: {CACHE} }}",
    "video": f"Video {{ weights: true, kv: {CACHE} }}",
    "shifted": f"Video {{ weights: true, kv: {CACHE} }}",
    "copied-cache": f"Video {{ weights: false, kv: {CACHE}, copies: true }}",
    "copied": f"Video {{ weights: true, kv: {CACHE}, copies: true }}",
}
COPY = "    if video.copies && video.on(side) { bank.start_copies() catch { why => fail .Bank(why) } }\n"
OPEN = "dual: bool, video: Video) -> Native needs { queue.Kernel } fails { Stop } {\n"


def insist(ok, *why):
    if not ok:
        raise AssertionError(why)


def blood(*args):
    r = subprocess.run(["blood", *args], cwd=HERE, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"blood {' '.join(args)}\n{r.stdout}{r.stderr}")


def scalar(*args):
    r = subprocess.run(["./scalar", *args], cwd=HERE, capture_output=True, timeout=60)
    insist(r.returncode == 0, args, r.stderr)
    return r.stdout


def edit(path, old, new):
    text = path.read_text()
    insist(text.count(old) == 1, path.name, old, text.count(old))
    path.write_text(text.replace(old, new))
    return text


def build():
    manifest = WORKER / "package.blood"
    edit(manifest, '"linux_ops.c"', '"fake_drm.c"')
    edit(manifest, "c_flags: [", 'c_flags: ["-DFITQ_TEST_DEVICE", ')
    # A hang ends after four seconds instead of thirty. No launch of these small matrices computes that long.
    edit(WORKER / "linux_kernel.blood", "pub const CALL_LIMIT_MS: u32 = 30000", "pub const CALL_LIMIT_MS: u32 = 4000")
    blood("build", "--release", "decode.main", "-o", "./scalar")
    for name in ("plain", *ASKED):
        worker(name)
    (HERE / "model").mkdir()
    scalar("fixture", "model", "174", "12", "14", "16", "20", "32", "36", "40", "44", "48")


def worker(name):
    """Whoever opens this one, with whatever flags, gets what is in ASKED. `plain` is the worker as it is."""
    texts = {}
    if name in ASKED:
        texts["native.blood"] = edit(WORKER / "native.blood", OPEN, OPEN.replace("video:", "_asked:") + f"    let video = {ASKED[name]}\n")
    if name == "shifted":
        texts["device.blood"] = edit(WORKER / "device.blood", COPY, f"    let _ = bank.allocate({STAGE}, .System) catch {{ why => fail .Bank(why) }}\n")
    blood("build", "--release", "drm_ffi.main", "-o", f"./{name}")
    for file, text in texts.items():
        (WORKER / file).write_text(text)


class Run:
    def __init__(self, binary, args, data=b"", timeout=300, **env):
        # A card that shows the CPU none of its memory. To map some of it, or to ask how much there is to see, is nonsense then.
        blind = {"FAKE_DRM_BAR": "none"} if binary.startswith("copied") else {}
        self.r = device.run([f"./{binary}", *args, FLAG], data, timeout=timeout, env={"FAKE_DRM_REPORT": "1", "FAKE_DRM_HEARD": "1", **blind, **env})
        found = REPORT.search(self.r.stderr)
        insist(found, binary, args, env, self.r.returncode, self.r.stderr)
        self.calls, self.after_hang, self.nonsense, self.launched, *self.left, self.copies = (int(x or 0) for x in found.groups())
        # One number for each die, for all commands and descriptors that its graphics engine was given and where they lay.
        self.heard = dict(re.findall(r"fake: die (\d) heard (\w{16})", self.r.stderr.decode()))
        self.code, self.out, self.err, self.launches = self.r.returncode, self.r.stdout, self.r.stderr.decode(), self.r.launches
        insist(self.nonsense == 0 and self.after_hang == 0 and not self.r.unfired, binary, args, env, self.err)
        # Either all of the answer, or none of it.
        insist(self.code == 0 or not self.out, binary, args, env, self.code, self.err)
        insist(self.code or not any(self.left), binary, args, env, self.left)
        insist(binary.startswith("copied") or self.copies == 0, binary, args, env, self.copies)


def placed(run, binary):
    """The launches that read a stream. All of them read it from the card and nothing else there, or none reads anything there."""
    reads = [x for x in run.launches if x["kind"] in ("input", "project")]
    insist({x["die"] for x in reads} == {0, 1} and all(x["arguments"]["streams"] for x in reads), binary, run.launches)
    for x in run.launches:
        insist(x["video"] == (["streams"] if binary in ("video", "shifted", "copied") and x in reads else []), binary, x)
    return reads


def whole_model():
    """Every layout gives the scalar decoder's bytes, and the graphics engines cannot tell who filled their memory."""
    want = scalar("trace", *FILES, "7,15")
    heard = {}
    for binary in ("plain", *ASKED):
        run = Run(binary, ["trace", LEFT, RIGHT, *FILES, "7,15"])
        insist(run.code == 0 and run.out == want, binary, run.code, run.err)
        insist((run.copies > 0) == (binary == "copied") and set(run.heard) == {"0", "1"}, binary, run.copies, run.heard)
        reads = placed(run, binary)
        heard[binary] = run.heard
        there = "all" if reads[0]["video"] else "none"
        print(f"{binary}: {len(want)} bytes as the scalar decoder, {run.launched} launches, {len(reads)} of them on "
              f"{len({(x['die'], x['arguments']['streams']) for x in reads})} streams, {there} in memory of the card, {run.copies} copies")
    # The same buffers in the same places. So a card that filled its memory itself has to get the very commands that it got when the CPU did.
    insist(heard["copied"] == heard["shifted"], heard)
    # With the cache alone, die 1 has nothing on the card and no buffer for copies. On die 0 there is one, and all others moved.
    insist(heard["copied-cache"]["1"] == heard["cache"]["1"] and heard["copied-cache"]["0"] != heard["cache"]["0"], heard)
    print("copies: every command, descriptor and bank for the graphics engines is the same as if the CPU had filled the memory, on both dies. "
          "With the cache alone, die 1 is as without copies")


def matrix():
    """One matrix with 128 rows on die 0 and 256 on die 1."""
    x = struct.pack("<128f", *(((37 * i) % 64 - 31.5) / 32 for i in range(128)))
    return ["matrix", LEFT, RIGHT, "model/index", "model", "layers.0.mixer.k_proj"], x


def up(n, step):
    return (n + step - 1) // step * step


def blocks(weights):
    """Sizes of the buffers for the streams of a die, by arithmetic: whole large pages in all but the last of a size."""
    sizes = [up(n, PAGE) for role, n in weights if role == 0]
    for size in sorted(set(sizes)):
        most, whole = max(BLOCK // size, 1), LARGE // gcd(size, LARGE)
        most -= most % whole if whole <= most else 0
        for at in range(0, sizes.count(size), most):
            yield up(min(most, sizes.count(size) - at) * size, LARGE)


def limits(want, layouts=("video", "cache", "copied", "copied-cache")):
    """Exactly as much of the card as arithmetic says is enough. One byte less, and the worker ends before it stores a weight."""
    args, x = matrix()
    dies, _, _ = footprint.read(Path("model/index").read_bytes())
    streams = [list(blocks([w for m in d for w in m])) for d in dies]
    for binary in layouts:
        copied = binary.startswith("copied")
        if binary.endswith("cache"):
            need, largest = [footprint.STACK + CACHE, footprint.STACK], CACHE
        else:
            need, largest = [footprint.STACK + sum(s) + (CACHE if die == 0 else 0) for die, s in enumerate(streams)], max(CACHE, *streams[0], *streams[1])
        for name, enough, why in (("FAKE_DRM_VRAM", SPARE + max(need), "Error.Budget"), ("FAKE_DRM_BAR", DRIVER + largest, "Error.Aperture"))[:1 if copied else 2]:
            run = Run(binary, args, x, **{name: str(enough)})
            insist(run.code == 0 and run.out == want, binary, name, enough, run.code, run.err)
            placed(run, binary)
            for bytes_ in (enough - 1, 0):
                run = Run(binary, args, x, **{name: str(bytes_)})
                # No memory was ever mapped for the CPU and nothing was copied, so not one byte of a weight went anywhere.
                insist(run.code == 1 and why in run.err and run.launched == run.copies == 0 and run.left[-1] == 0, binary, name, bytes_, run.code, run.left, run.err)
        enough = "is enough, on a card that shows the CPU nothing. One byte less" if copied else "and that much aperture is enough. One byte less of either"
        print(f"limits, {binary}: {need[0]} and {need[1]} bytes of the cards by arithmetic, {CACHE} of them for a cache, and a largest buffer of {largest}. "
              f"That much memory {enough}, or none: exit 1 before the first weight, no output")
    # The layout that was there before asks for its stack and nothing else, and the CPU never looks there.
    run = Run("plain", args, x, FAKE_DRM_VRAM=str(footprint.STACK), FAKE_DRM_BAR="0")
    insist(run.code == 0 and run.out == want, run.code, run.err)
    placed(run, "plain")
    print(f"limits, plain: {footprint.STACK} bytes of each card are enough, and no aperture")


def faults(want, binary, step=1):
    args, x = matrix()
    clean = Run(binary, args, x)
    insist(clean.code == 0 and clean.out == want, clean.err)
    calls = range(0, clean.calls, step)
    done = dict.fromkeys(("answered", "all back", "kept"), 0)
    classes = []
    with ThreadPoolExecutor(8) as pool:
        for at, run in zip(calls, pool.map(lambda i: Run(binary, args, x, FAKE_DRM_FAULT=f"{i}:errno:5"), calls)):
            insist(run.code in (0, 1) and (run.code or run.out == want), binary, at, run.code, run.err)
            done["answered" if run.code == 0 else "kept" if any(run.left[2:]) else "all back"] += 1
            if "Step.Class" in run.err:
                classes.append(at)
        insist(done["answered"] == 0, binary, done)
    # These mostly wait.
    with ThreadPoolExecutor(24) as pool:
        for at, run in zip(calls, pool.map(lambda i: Run(binary, args, x, FAKE_DRM_FAULT=f"{i}:hang"), calls)):
            insist(run.code == 3 and run.calls == at + 1, binary, at, run.code, run.calls, run.err)
    print(f"faults, {binary}: {len(calls)} of {clean.calls} calls refused with EIO, one at a time: exit 1 and no output, all memory back after {done['all back']} "
          f"and some kept after {done['kept']}. Each of them never coming back: exit 3, no output and no other call")
    # A bit of a stream that changes on the card behind the readback. The second launch on a die is the first that reads it.
    for at in [n for n, launch in enumerate(clean.launches) if launch["kind"] == "project"]:
        run = Run(binary, args, x, FITQ_TEST_FAULTS=f"{at}:before:streams:0:0")
        insist(run.code == 1 and "Mismatch" in run.err, binary, at, run.code, run.err)
    print(f"faults, {binary}: one bit of a stream changed on the card before a launch of either die: the comparison with the CPU stops it, no output")
    insist(step > 1 or len(classes) == 2 * (binary == "copied"), binary, classes)
    return clean.copies, classes


def no_copies(want, copies, classes):
    """A die without a copy engine for us, and an engine that refuses one copy. The worker never fills the memory some other way instead."""
    args, x = matrix()
    for at in classes:
        # What nouveau says to a class that no engine on the channel's runlist has.
        run = Run("copied", args, x, FAKE_DRM_FAULT=f"{at}:errno:22")
        insist(run.code == 1 and "Step.Class" in run.err and run.launched == run.copies == 0 and run.left[-1] == 0, at, run.code, run.left, run.copies, run.err)
    # Without weights the class is asked for on die 0 alone.
    with ThreadPoolExecutor(8) as pool:
        runs = list(pool.map(lambda i: Run("copied-cache", args, x, FAKE_DRM_FAULT=f"{i}:errno:22"), range(classes[-1] + 1)))
        found = [run for run in runs if "Step.Class" in run.err]
        insist(len(found) == 1 and found[0].code == 1 and found[0].launched == found[0].copies == 0, [run.err for run in found])
        for at, run in enumerate(pool.map(lambda i: Run("copied", args, x, FAKE_DRM_SKIP=str(i)), range(copies))):
            insist(run.code == 1 and re.search(r"Error\.(Mismatch|NotCopied)", run.err) and run.left[2] == run.left[3] > 0, at, run.code, run.left, run.err)
    print(f"copies: the class refused on either die: exit 1, no copy, no launch, no output. Each of {copies} copies refused by the engine, which says that "
          "it is done: exit 1, no output, and the memory stays")


MUTANTS = [
    ("the streams left beside the card", "native.blood", "if video.weights { for", "if video.weights && video.kv == 0 { for"),
    ("another role on the card", "native.blood", "place_role(0, .Visible)", "place_role(1, .Visible)"),
    ("nobody admitted", "native.blood", "    if !video.asked() { return }\n", "    if !video.asked() || video.kv > 0 { return }\n"),
    ("the cache not announced", "native.blood", "video: if side == 0 { video.kv } else { 0 }", "video: if side > 1 { video.kv } else { 0 }"),
    ("the cache announced on the other die", "native.blood", "video: if side == 0 {", "video: if side == 1 {"),
    ("nothing left alone on the card", "device.blood", "if free > SPARE { free - SPARE } else { 0 }", "if free > SPARE { free } else { 0 }"),
    ("more than the card has", "device.blood", "video: std.num.min(MOST, if", "video: std.num.max(MOST, if"),
    ("a card without room for it asked in the old layout", "device.blood", "if !video.asked() { return", "if video.asked() && side > 1 { return"),
    ("copies that nobody asked for", "device.blood", "if video.copies && video.on(side)", "if video.on(side)"),
    ("the CPU's way although copies were asked for", "device.blood", "if video.copies && video.on(side)", "if video.copies && side > 1"),
    ("a buffer for copies on a die that has nothing there", "device.blood", "{ v.weights || side == 0 && v.kv > 0 }", "{ v.weights || v.kv > 0 }"),
    ("no copies for the cache", "device.blood", "{ v.weights || side == 0 && v.kv > 0 }", "{ v.weights }"),
]


def mutants(want):
    """One mistake at a time in the worker's part. The bank has its own, in check-resident."""
    left = 0
    args, x = matrix()
    before = Run("cache", args, x).heard["1"]
    for name, file, old, new in MUTANTS:
        text = edit(WORKER / file, old, new)
        copies = "copies" in name
        for binary in ("plain", "video", *(("copied", "copied-cache") if copies else ())):
            worker(binary)
        try:
            placed(Run("video", args, x), "video")
            if copies:
                run = Run("copied", args, x)
                insist(run.code == 0 and run.copies > 0, run.code, run.copies, run.err)
                run = Run("copied-cache", args, x)
                insist(run.code == 0 and run.heard["1"] == before, run.code, run.heard, run.err)
            limits(want, ("video",))
            how = ""
        except (AssertionError, device.Broken) as e:
            how = re.sub(r"\s+", " ", str(e))[:150]
        (WORKER / file).write_text(text)
        print(f"{'noticed' if how else 'MISSED '}  {name}: {how}")
        left += not how
    insist(left == 0, f"{left} of {len(MUTANTS)} planted mistakes were missed")
    print(f"{len(MUTANTS)} planted mistakes, all noticed")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--mutants"]):
        sys.exit("check.sh [--mutants]")
    os.chdir(HERE)
    build()
    args, x = matrix()
    answer = Run("plain", args, x)
    insist(answer.code == 0 and len(answer.out) == 4 * 384, answer.err)
    limits(answer.out)
    if sys.argv[1:]:
        mutants(answer.out)
    else:
        whole_model()
        faults(answer.out, "video")
        no_copies(answer.out, *faults(answer.out, "copied"))
