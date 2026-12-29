"""The scheduler of the worker, inside box.sh, in the private copy that check.sh made. See README.md."""
from collections import Counter
from pathlib import Path
import os
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from simulator import device

LEFT, RIGHT, FLAG = "/fake/nouveau", "/fake/peer", "--on-the-spare-k80"
FILES = ["model/config.json", "model/index", "model"]
REPORT = re.compile(rb"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), "
                    rb"channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)")
TESTS = ["drm_ffi/scheduler_tests.blood", "drm_ffi/pairs_tests.blood", "drm_ffi/turned_tests.blood"]
WORKER = HERE / "drm_ffi"


def insist(ok, *why):
    if not ok:
        raise AssertionError(why)


def blood(*args, ok=True):
    r = subprocess.run(["blood", *args], cwd=HERE, capture_output=True, text=True)
    if ok and r.returncode:
        sys.exit(f"blood {' '.join(args)}\n{r.stdout}{r.stderr}")
    return r


def tests(*args):
    print(blood("test", *TESTS, "--timeout", "240", *args).stdout.strip())


# ---- The real worker, the real C thread, and a card with a clock ----

def edit(name, old, new):
    path = WORKER / name
    text = path.read_text()
    insist(text.count(old) == 1, name, old, text.count(old))
    path.write_text(text.replace(old, new))
    return path, text


# The same scheduler, held to one die at a time and with nothing written ahead: what the clock has to show without overlap.
SERIAL = [("scheduler.blood", "if !all[side].begun && !all[side].line.is_empty() {",
           "if !all[side].begun && !all[side].line.is_empty() && !all[1 - side].begun {"),
          ("scheduler.blood", "for waiting in 0u64..2 {", "for waiting in 0u64..1 {")]


def build():
    manifest = (WORKER / "package.blood").read_text()
    changed = manifest.replace('"linux_ops.c"', '"clock_card.c"').replace('c_flags: [', 'c_flags: ["-DFITQ_TEST_DEVICE", ')
    insist(changed.count("clock_card.c") == 1 and changed.count("FITQ_TEST_DEVICE") == 1, manifest)
    (WORKER / "package.blood").write_text(changed)
    # A hang ends after four seconds instead of thirty. No launch of the test model computes that long.
    edit("linux_kernel.blood", "pub const CALL_LIMIT_MS: u32 = 30000", "pub const CALL_LIMIT_MS: u32 = 4000")
    blood("build", "--release", "decode.main", "-o", "./scalar")
    blood("build", "--release", "drm_ffi.main", "-o", "./clocked")
    saved = [edit(*change) for change in SERIAL]
    blood("build", "--release", "drm_ffi.main", "-o", "./serial")
    for path, text in reversed(saved):
        path.write_text(text)
    (HERE / "model").mkdir()
    scalar("fixture", "model", "174", "12", "14", "16", "20", "32", "36", "40", "44", "48")


def scalar(*args):
    r = subprocess.run(["./scalar", *args], cwd=HERE, capture_output=True, timeout=60)
    insist(r.returncode == 0, args, r.stderr)
    return r.stdout


class Run:
    def __init__(self, name, binary, args, data=b"", ms=20, **env):
        path = HERE / "logs" / f"{name}.log"
        self.r = device.run([f"./{binary}", *args, FLAG], data, timeout=100,
                            env={"FAKE_DRM_REPORT": "1", "FAKE_CLOCK_LOG": str(path), "FAKE_CLOCK_MS": str(ms), **env})
        found = REPORT.search(self.r.stderr)
        insist(found, self.r.returncode, self.r.stderr)
        self.calls, self.after_hang, self.nonsense, self.launched, *self.left = map(int, found.groups())
        self.spans, self.end = [], None
        for line in path.read_text().splitlines():
            kind, *rest = line.split()
            if kind == "launch":
                self.spans.append((int(rest[0]), float(rest[1]), float(rest[2]), int(rest[3]), int(rest[4])))
            else:
                self.end = list(map(int, rest))
        insist(self.end and self.nonsense == 0 and self.after_hang == 0, name, self.r.stderr)

    def beside(self, die):
        """Launches of this die that ran while the other one had one too, and all of them."""
        mine = [s for s in self.spans if s[0] == die]
        return sum(any(o[0] != die and s[1] < o[2] and o[1] < s[2] for o in self.spans) for s in mine), len(mine)

    def busy(self):
        """Seconds of all launches, and seconds in which there was one."""
        total = sum(s[2] - s[1] for s in self.spans)
        union, end = 0.0, 0.0
        for _, a, b, *_ in sorted(self.spans, key=lambda s: s[1]):
            union += max(0.0, b - max(a, end))
            end = max(end, b)
        return total, union


PAIRED = ["--video-weights", "--fuse-pairs"]


def overlap(options=()):
    label = "paired-" if options else ""
    want = scalar("trace", *FILES, "7,15")
    seen = {}
    for binary in ("serial", "clocked"):
        run = seen[binary] = Run(f"trace-{label}{binary}", binary, [*options, "trace", LEFT, RIGHT, *FILES, "7,15"])
        insist(run.r.returncode == 0 and run.r.stdout == want, binary, run.r.stderr)
        insist(not any(run.left), run.left)
        insist(len(run.spans) == run.launched == len(run.r.launches), len(run.spans), run.launched)
        total, union = run.busy()
        (left, lefts), (right, rights) = run.beside(0), run.beside(1)
        writes, _, during, during_bytes = run.end[:4]
        print(f"{label}{binary}: {len(want)} bytes as the scalar decoder, {run.launched} launches. Beside one of the other die: {left} of {lefts} "
              f"on die 0, {right} of {rights} on die 1. {total / union:.2f} launches at once while there was any, {union * 1e3:.0f} ms. "
              f"{during} of {writes} host writes went to a die with a launch under way, {during_bytes} bytes")
    old, new = seen["serial"], seen["clocked"]
    insist(old.beside(0)[0] == old.beside(1)[0] == 0 and old.end[2] == 0, "the control overlaps")
    met, all_of_them = new.beside(1)
    # Every matrix with a part on die 1 has one on die 0, and nothing else is on die 1.
    insist(all_of_them > 0 and met == all_of_them, met, all_of_them)
    insist(new.end[2] > 0 and new.busy()[1] < old.busy()[1], new.end, new.busy(), old.busy())
    return new


def vectors(run, video):
    """Keep repeated calls separate, regardless of which die answers first."""
    found = Counter()
    for v in run.r.launches:
        if v["kind"] in ("input", "project"):
            insist(v["video"] == (["streams"] if video else []), v)
            for token in v["tokens"]:
                found[v["die"], v["kind"], v["rows"], v["inputs"], token["words"], token["sha256"]] += 1
    return found


def pairs(plain, paired):
    """A smaller launch count must account for every input and output on each die."""
    answers = vectors(plain, False)
    insist(answers and answers == vectors(paired, True), "a paired vector changed")
    insist(paired.launched < plain.launched, plain.launched, paired.launched)
    print(f"pairs: {answers.total()} matrix vectors unchanged, {plain.launched} launches became {paired.launched}")

    # Keep placement and the clock fixed. Each two-vector launch must explain
    # exactly one saved submission, even when there is an unpaired tail.
    for prompt in ("7", "7,15", "7,15,3", "7,15,3,22,9"):
        trace = ["trace", LEFT, RIGHT, *FILES, prompt]
        want = scalar("trace", *FILES, prompt)
        control = Run(f"video-{prompt}", "clocked", ["--video-weights", *trace], ms=0)
        fused = Run(f"paired-{prompt}", "clocked", [*PAIRED, *trace], ms=0)
        for run in (control, fused):
            insist(run.r.returncode == 0 and run.r.stdout == want, prompt, run.r.stderr)
            insist(not any(run.left) and run.launched == len(run.r.launches), run.left, run.launched)
        insist(vectors(control, True) == vectors(fused, True), "vector changed", prompt)
        insist(all(len(v["tokens"]) == 1 for v in control.r.launches if v["kind"] in ("input", "project")), prompt)
        widths = {len(v["tokens"]) for v in fused.r.launches if v["kind"] == "project"}
        if prompt == "7":
            single = Run("single", "clocked", trace, ms=0)
            insist(single.r.returncode == 0 and not any(single.left) and single.r.stdout == want, single.r.stderr)
            insist(widths == {1} and single.launched == fused.launched and
                   vectors(single, False) == vectors(fused, True), "single token changed")
        elif prompt == "7,15":
            insist(2 in widths, prompt, widths)
        else:
            insist(widths == {1, 2}, prompt, widths)
        saved = sum(len(v["tokens"]) == 2 for v in fused.r.launches if v["kind"] in ("input", "project"))
        insist(control.launched - fused.launched == saved, prompt, control.launched, fused.launched, saved)
        print(f"pairs: {prompt} matches the scalar decoder, {control.launched} launches became {fused.launched}")
        if prompt == "7,15":
            pair_faults(fused, [*PAIRED, *trace])


def pair_faults(clean, args):
    """Use the zero-delay control so the launch numbers are repeatable."""
    for die in (0, 1):
        for kind in ("input", "project"):
            i, v = next((n, v) for n, v in enumerate(clean.r.launches)
                        if v["die"] == die and v["kind"] == kind and len(v["tokens"]) == 2)
            # Flip the sign of a scratch word or the low bit of an output word in the second vector.
            flip = f"scratch:{4 * (v['inputs'] + 128 + 9) + 3}:7" if kind == "input" else f"y:{4 * v['rows']}:0"
            for fault, why in (("partial:0:1", b"Unwritten"), (f"after:{flip}", b"Mismatch"), ("fault", b"GivenUp")):
                failed = Run(f"pair-{die}-{kind}-{fault.split(':')[0]}", "clocked", args, ms=0, FITQ_TEST_FAULTS=f"{i}:{fault}")
                r = failed.r
                insist(r.returncode == 1 and not r.stdout and not r.unfired and why in r.stderr, die, kind, fault, r.stderr)
                hit = r.launches[i]
                insist(hit["die"] == die and hit["kind"] == ("none" if fault == "fault" else kind), i, hit)
            print(f"pairs: die {die} {kind}, missing or wrong second vector and lost channel all withheld the trace")


def failures():
    """One matrix with 128 rows on die 0 and 256 on die 1."""
    data = struct.pack("<128f", *(((37 * i) % 64 - 31.5) / 32 for i in range(128)))
    args = ["matrix", LEFT, RIGHT, "model/index", "model", "layers.0.mixer.k_proj"]
    whole = Run("matrix", "clocked", args, data)
    insist(whole.r.returncode == 0 and len(whole.r.stdout) == 4 * 384 and whole.launched == 4, whole.r.stderr)
    again = Run("matrix-again", "clocked", args, data)
    steps, waits = whole.end[6:8]
    insist(again.end[6] == steps and again.r.stdout == whole.r.stdout, "not the same steps", steps, again.end)

    def hit(kind, at, what):
        run = Run(f"{kind}-{at}-{what}", "clocked", args, data, FAKE_CLOCK_FAULT=f"{kind}:{at}:{what}")
        insist(run.end[8] >= 0, "did not come about", kind, at)
        insist(run.r.returncode == (3 if what == "hang" else 1) and run.r.stdout == b"", kind, at, what, run.r.returncode, run.r.stderr)
        return run

    # Every step from the first EXEC on, until one belongs to the clearing up.
    first = min(s[3] for s in whole.spans)
    left = [0, 0, 0]
    for at in range(first, steps):
        run = hit("step", at, 5)
        if re.search(rb"Step\.(Unmap|Discard)", run.r.stderr):
            insist(len(run.spans) == 4 and run.end[4] + run.end[5] == 0, at, run.spans, run.r.stderr)
            break
        insist(run.calls == run.end[8] + 1, at, run.calls, run.end, run.r.stderr)
        left[run.end[4] + run.end[5]] += 1
    else:
        insist(False, "nothing was given back")
    insist(left[2] > 0, "no failure met both dies at work", left)
    print(f"failures: each of the {sum(left)} steps from the first EXEC, number {first}, to the end of the work refused with EIO: exit 1, "
          f"no output and not one more call. {left[2]} of them left both dies with work under way, {left[1]} one, {left[0]} none")
    print(f"failures: the first step of the clearing up, number {at} of {steps}, refused: exit 1, no output. {run.calls - run.end[8] - 1} "
          "more calls, by Bank.close for the rest of that die")
    over, both = at, 0
    points = [n for n in (0, 1, 2, 3, 10, 11, 20, 21, 40, 41) if n < waits // 4]
    for at in points:
        run = hit("wait", at, 5)
        insist(run.calls == run.end[8] + 1, at, run.calls, run.end, run.r.stderr)
        both += run.end[4] + run.end[5] == 2
    insist(both > 0, "no failed look met both dies at work", points, waits)
    print(f"failures: {len(points)} looks at unfinished work refused with EIO, {both} with both dies at work: the same")
    hangs = [("step", first), ("step", (first + over) // 2), ("wait", points[-1])]
    for kind, at in hangs:
        run = hit(kind, at, "hang")
        insist(run.calls == run.end[8] + 1, kind, at, run.calls, run.end, run.r.stderr)
    print(f"failures: {len(hangs)} calls that never came back ({', '.join(f'{k} {n}' for k, n in hangs)}): exit 3, no output and not one more call")
    # A finite wrong number in the first projection to come back, one in the second, and a channel that dies.
    for fault in ("2:after:y:12:3", "3:after:y:12:3", "1:fault"):
        run = Run(f"device-{fault.replace(':', '-')}", "clocked", args, data, FITQ_TEST_FAULTS=fault)
        insist(run.r.returncode == 1 and run.r.stdout == b"" and not run.r.unfired, fault, run.r.stderr)
        launch = run.r.launches[int(fault[0])]
        # A launch that dies runs no code that could tell what it was.
        insist(launch["kind"] == ("none" if fault.endswith("fault") else "project"), fault, launch)
        said = [line for line in run.r.stderr.decode().splitlines() if line.startswith("fitq: stopped")]
        print(f"failures: {fault}, on die {launch['die']}: {said[0]}")


# ---- Planted mistakes ----

MUTANTS = [
    ("one die at a time", *SERIAL[0]),
    ("nothing written ahead", *SERIAL[1]),
    ("rows at the start of the answer", "scheduler.blood", "out[call][h.first + i] =", "out[call][i] ="),
    ("the next launch into the workspace of the running one", "scheduler.blood", "else { 1 - t.line[0].lane }", "else { t.line[0].lane }"),
    ("any x is the right one", "scheduler.blood", "let sent = holds(t.x[lane], want)", "let sent = t.x[lane].is_some()"),
    ("x is sent every time", "scheduler.blood", "let sent = holds(t.x[lane], want)", "let sent = false"),
    ("no comparison", "scheduler.blood", "check_group(w, c.matrix, u.from, turned[u.call], out[u.call].view_of()[u.from..u.from + GROUP], b.order)?", "let _ = c.matrix"),
    ("only the first 128 rows of a slab", "scheduler.blood", "if unchecked[checked].from >= u.to { checked += 1 }", "checked += 1"),
    ("the last slab is not compared", "scheduler.blood", "if checked < unchecked.len() {", "if checked + 1 < unchecked.len() {"),
    ("no poison after trouble", "native.blood", "        n.board.poison()\n        if n.why.is_none() { n.why = .Some(why) }\n        fail why",
     "        if n.why.is_none() { n.why = .Some(why) }\n        fail why"),
    ("poison for one die", "device.blood", "for die in mut b.dies { die.bank.poison() }", "b.dies[0].bank.poison()"),
    ("a number used twice", "device.blood", "die.next += 2", "die.next += 1"),
    ("weights not asked about", "device.blood", "die.bank.ready(weights[..count]) catch { why => fail .Bank(why) }", "let _ = count"),
    ("x not read back", "device.blood", "if got.view_of() != all.view_of() { fail .Copy }", "let _ = got"),
    ("a bad number noticed late", "native.blood", " || !decode.finite(stage.inputs[c.input].view_of())", ""),
    # From here on two vectors in one launch.
    ("pairs without asking", "scheduler.blood", "if fused {", "if true {"),
    ("a launch for two matrices", "scheduler.blood", "open.insert(calls[call].matrix, out.len())", "open.insert(calls[call].matrix + 1, out.len())"),
    ("both vectors to the first call", "scheduler.blood", "let call = calls[v]", "let call = calls[0]"),
    ("the first vector twice", "scheduler.blood", "4 * (v * rows + i)", "4 * i"),
    ("the second vector is not compared", "scheduler.blood", "unchecked.push(Unchecked {", "if v == 0 { unchecked.push(Unchecked {",
     "from: h.first, to: h.first + rows })", "from: h.first, to: h.first + rows }) }"),
    ("two inputs count as there if the first is", "scheduler.blood", "(want.second.is_none() || x.second == want.second)", "true"),
    ("one input is taken from behind another", "scheduler.blood", "x.first == want.first &&", "(x.first == want.first || x.second == .Some(want.first)) &&"),
    ("a launch for one with two inputs", "device.blood", "if twin.is_empty() {\n        return", "if true {\n        return"),
    ("two inputs past the end of x", "device.blood", " || x.len() + twin.len() > slots[X].buffer.bytes", ""),
    ("the first workspace does not grow", "pairs.blood", "if die.work[slot].buffer.bytes < room[i] {", "if false {"),
    ("the second workspace does not grow", "pairs.blood", "if !die.spare.is_empty() && die.spare[slot].buffer.bytes < room[i] {", "if false {"),
    ("both workspaces get the same buffer", "pairs.blood", "die.spare[slot] = die.bank.allocate(room[i], .System) catch { why => fail .Bank(why) }",
     "die.spare[slot] = die.work[slot]"),
    ("room for the rows of both dies on each", "pairs.blood", "split(t.rows, dies)", "split(t.rows, dies / 2)"),
    ("no poison after a board could not grow", "pairs.blood", "        n.board.poison()\n", ""),
    # And here inputs that the host has turned.
    ("turned inputs go through the input kernel", "scheduler.blood", ".Turned => b.dies[side].stage_turned(", ".Turned => b.dies[side].stage("),
    ("turned inputs are sent to x", "device.blood", "die.send(slots[SCRATCH], x, twin)?", "die.send(slots[X], x, twin)?"),
    ("two turned inputs past the end of the scratch", "device.blood", "if x.len() + twin.len() > slots[SCRATCH].buffer.bytes { fail .Invalid(.Length) }", ""),
    ("a turned launch for one with two inputs", "device.blood", "let vectors: u64 = if twin.is_empty() { 1 } else { 2 }", "let vectors: u64 = 1"),
    ("the sums count as inputs", "device.blood", "x.len()/4 - 128, vectors", "x.len()/4, vectors"),
    ("compared with inputs turned twice", "scheduler.blood", ".Turned => words(xs[c.input].view_of()) }", ".Turned => rotated(w, c.matrix, stage.inputs[c.input].view_of())? }"),
    ("turned inputs without their sums", "native.blood", ".Turned => t.inputs + 128 }", ".Turned => t.inputs }"),
]


# All but the sweeps over every call, which take the most time.
QUICK = ["answers belong", "both dies compute", "sent to a workspace", "went wrong", "a write that did not", "only sealed weights", "never ends",
         "refused as a whole", "no calls", "share a launch", "every format for two", "launches of one", "without asking", "new and known",
         "without repeats", "second vector alone", "share no channel", "one die", "room for two", "workspaces grow", "larger workspaces",
         "could not grow", "a prompt goes", "turned inputs give", "turned ones in turns", "a turned stage", "turned inputs that did", "of a turned pair",
         "two turned inputs", "a model in parity"]


def mutants():
    quick = ["test", *TESTS, "--timeout", "240", *sum((["-k", k] for k in QUICK), [])]
    print("unchanged:", blood(*quick).stdout.strip().splitlines()[-1])
    left = 0
    for name, file, *changes in MUTANTS:
        path, text = edit(file, *changes[:2])
        if changes[2:]:
            edit(file, *changes[2:])
        seen = blood("check", ok=False)
        insist(seen.returncode == 0, name, "does not compile", seen.stdout, seen.stderr)
        r = blood(*quick, ok=False)
        failed = re.findall(r"^drm_ffi\.(.+?) \(depth", r.stderr, re.M)
        path.write_text(text)
        insist(bool(failed) == bool(r.returncode), name, r.returncode, r.stdout, r.stderr)
        print(f"{'caught' if failed else 'MISSED'}  {name}: {', '.join(failed)}")
        left += not failed
    insist(left == 0, f"{left} of {len(MUTANTS)} planted mistakes were missed")
    print(f"{len(MUTANTS)} planted mistakes, all caught")


if __name__ == "__main__":
    os.chdir(HERE)
    if sys.argv[1:] == ["--clock"]:
        build()
        pairs(overlap(), overlap(PAIRED))
        failures()
    elif sys.argv[1:] == ["--mutants"]:
        mutants()
    elif not sys.argv[1:]:
        print(blood("check").stdout.strip())
        tests("--slowest", "3")
    else:
        sys.exit("check.sh [--clock | --mutants]")
