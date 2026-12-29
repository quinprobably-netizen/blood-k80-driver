"""Attention rows that stay on the card, inside box.sh, in the private copy that check.sh made. See README.md."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import functools
import os
import random
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from simulator import device

FILES = ["model/config.json", "model/index", "model"]
TESTS = ["drm_ffi/kv_tests.blood", "decode/recall_tests.blood"]
REPORT = re.compile(rb"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), "
                    rb"channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)")
# The one attention layer of the small model. ALL is a table for the whole context.
NEAREST, HEADS, HEAD, INDEX_HEADS, INDEX_HEAD, ALL = 6, 2, 128, 4, 32, 80
# Whether the tables are on the card.
VISIBLE = "--visible" in sys.argv
# What the worker says if all answers were right and then the memory or the channel could not be given back.
CLOSING = rb"no output, Stop\.(Bank|Driver)"


def insist(ok, *why):
    if not ok:
        raise AssertionError(why)


def blood(*args, ok=True):
    r = subprocess.run(["blood", *args], cwd=HERE, capture_output=True, text=True)
    if ok and r.returncode:
        sys.exit(f"blood {' '.join(args)}\n{r.stdout}{r.stderr}")
    return r


def edit(name, old, new):
    path = HERE / name
    text = path.read_text()
    insist(text.count(old) == 1, name, old, text.count(old))
    path.write_text(text.replace(old, new))
    return path, text


def together(work, items):
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(work, items))


# ---- The real worker and the real C thread, with the simulated card behind them ----

def build():
    (HERE / "drm_ffi/probe.blood").write_text((HERE / "probe.blood").read_text())
    entry = "priv fn start(args: [str]) -> u8 needs { std.sys.Stdio, std.sys.Fs, std.sys.Clock, DrmWorker, Guard } {\n"
    edit("drm_ffi/main.blood", entry, entry +
         "    if args.len() >= 5 && args[0].starts_with(\"kv-\") {\n"
         # The simulator can take half a minute for a launch of the published size, if other work runs beside it.
         "        let limit = if args[0] == \"kv-whole\" { 10 * CALL_LIMIT_MS } else { CALL_LIMIT_MS }\n"
         "        return provide { LinuxKernel(\"/fake/nouveau\", limit, .Some(\"/fake/peer\")) } { kv_probe(args) }\n"
         "    }\n")
    edit("drm_ffi/package.blood", '"linux_ops.c"', '"fake_drm.c"')
    edit("drm_ffi/package.blood", 'c_flags: [', 'c_flags: ["-DFITQ_TEST_DEVICE", ')
    blood("build", "--release", "decode.main", "-o", "./scalar")
    blood("build", "--release", "drm_ffi.main", "-o", "./probe")
    (HERE / "model").mkdir()
    subprocess.run(["./scalar", "fixture", "model", "174", "12", "14", "16", "20", "32", "36", "40", "44", "48"], cwd=HERE, check=True, timeout=60)


class Run:
    """The probe with a card. `rows` is what the tables have room for, or None for none."""

    def __init__(self, script, rows, who="rows", faults=(), staged=False, **env):
        self.script, self.rows = script, rows
        most = "none" if rows is None else f"visible:{rows}" if VISIBLE else str(rows)
        if staged:
            most = f"staged:{rows}"
            env["FAKE_DRM_BAR"] = "none"
        what = ["kv-whole", most, *FILES] if who == "whole" else ["kv-probe", who, most, *FILES, *script]
        self.r = device.run(["./probe", *what], b"", timeout=900, env={"FAKE_DRM_REPORT": "1", "FITQ_TEST_FAULTS": ",".join(faults), **env})
        self.launches = self.r.launches
        found = REPORT.search(self.r.stderr)
        insist(found, self.r.returncode, self.r.stderr)
        self.calls, after_hang, nonsense, _, *self.left = map(int, found.groups())
        insist(nonsense == 0 and after_hang == 0 and not self.r.unfired, script, rows, faults, self.r.unfired, self.r.stderr)

    def right(self, want):
        insist(self.r.returncode == 0 and self.r.stdout == want and not any(self.left), self.script, self.rows, self.r.returncode, self.r.stderr, self.left)
        return self

    def failed(self, why, code=1):
        """Not one byte of output, though the first operation of each script was right."""
        insist(self.r.returncode == code and self.r.stdout == b"" and re.search(why, self.r.stderr), self.script, self.rows, why, self.r.returncode,
               len(self.r.stdout), self.r.stderr)
        return self


@functools.cache
def on_host(script):
    r = subprocess.run(["./probe", "kv-probe", "host", "none", *FILES, *script], cwd=HERE, capture_output=True, timeout=300)
    insist(r.returncode == 0, script, r.stderr)
    return r.stdout


def looks(rows):
    """(table, kind, rows, width) of the launches for the token at position `rows`, counted from 1."""
    if rows <= NEAREST:
        return [("keys", "dot", rows, HEAD)] * HEADS + [("values", "mix", rows, HEAD)] * HEADS
    return [("index", "dot", rows, INDEX_HEAD)] * INDEX_HEADS + [("keys", "gather", rows, HEAD), ("values", "gather", rows, HEAD)] \
        + [("picked keys", "dot", NEAREST, HEAD)] * HEADS + [("picked values", "mix", NEAREST, HEAD)] * HEADS


def asked(script):
    """The same for a whole script."""
    now, other, out = 0, 0, []
    for line in script:
        what, *rest = line.split(":")
        if what == "clear":
            now = 0
        elif what == "copy":
            other = now
        elif what == "swap":
            now, other = other, now
        else:
            begin = 0 if what in ("start", "cut") else now
            end = begin + (1 if what == "step" else len(rest[-1].split(",")))
            step = [q for rows in range(begin + 1, end + 1) for q in looks(rows)]
            if what in ("drop", "cut"):
                step = step[:int(rest[0]) + 1]
            else:
                now = end
            out += step
    return out


def places(run):
    """The address of each table, once every launch was seen to read all of its rows, and to read them where they belong."""
    want, home, sent = asked(run.script), {}, set()
    insist(len(want) == len(run.launches), run.script, len(want), len(run.launches))
    for (table, kind, rows, width), l in zip(want, run.launches):
        insist((kind, rows, width) == (l["kind"], l["rows"], l["inputs"]), run.script, run.rows, table, rows, l)
        # A Gather reads the rows that it picks, all others read all.
        low, high = l["loaded"]["streams"]
        insist(0 <= low < high <= 4 * rows * width and (kind == "gather" or (low, high) == (0, 4 * rows * width)), run.script, l)
        kept = run.rows is not None and (table.startswith("picked") or rows <= run.rows and (table != "index" or run.rows > NEAREST))
        # A newer device.py says which arguments are in memory of the card. The picked rows never are.
        insist("video" not in l or ("streams" in l["video"]) == (kept and VISIBLE and not table.startswith("picked")), table, l)
        at, y = l["arguments"]["streams"], l["arguments"]["y"]
        if kept:
            insist(home.setdefault(table, at) == at, run.script, run.rows, "moved", table, l)
        else:
            sent.add(at)
        if kind == "gather" and kept:
            insist(home.setdefault("picked " + table, y) == y, run.script, run.rows, "moved", table, l)
        else:
            sent.add(y)
    insist(len(set(home.values())) == len(home) and not set(home.values()) & sent, run.script, run.rows, home, sent)
    return home


GROWING = ("feed:3,1,4", "feed:1", "feed:5", "feed:9,2,6,5", "feed:3", "feed:5")


def in_place():
    want = on_host(GROWING)
    sent, kept = Run(GROWING, None).right(want), Run(GROWING, ALL).right(want)
    insist(places(sent) == {}, "tables that nobody asked for")
    home = places(kept)
    insist(len(home) == 5, home)
    said = [[(l["kind"], l["rows"], l["inputs"], l["sha256"]) for l in r.launches] for r in (sent, kept)]
    insist(said[0] == said[1], "other words")
    print(f"in place: 11 tokens, {len(want)} bytes as from the scalar decoder. {len(kept.launches)} launches give the words that they give without "
          "tables, and read them at one address each: " + ", ".join(f"{t} {a:#x}" for t, a in home.items()))


def stays():
    """A bit that changes on the card behind the last launch of a token. With tables the next token finds it. Without them it is
    written over. So the rows are not sent again, and the launches read what lies there."""
    script = tuple(f"feed:{t}" for t in (3, 1, 4, 1, 5, 9, 2, 6, 5))
    want, all_of_them = on_host(script), asked(script)
    readers = {}
    for n, (table, _, rows, _) in enumerate(all_of_them):
        readers.setdefault((table, rows if not table.startswith("picked") else 0), []).append(n)
    cases = [("keys", readers["keys", 4][-1], readers["keys", 5][0]), ("values", readers["values", 4][-1], readers["values", 5][0]),
             ("index", readers["index", 8][-1], readers["index", 9][0]), ("keys", readers["keys", 8][-1], readers["keys", 9][0]),
             ("values", readers["values", 8][-1], readers["values", 9][0]), ("picked keys", readers["picked keys", 0][0], readers["picked keys", 0][1]),
             ("picked values", readers["picked values", 0][0], readers["picked values", 0][1])]

    def one(case):
        table, last, following = case
        _, _, rows, width = all_of_them[last]
        # The sign of one number in each row: nobody knows which rows a Gather takes.
        faults = [f"{last}:after:streams:{4 * (r * width + 5) + 3}:7" for r in range(rows)]
        Run(script, None, faults=faults).right(want)
        run = Run(script, ALL, faults=faults).failed(rb"Invalid\.Mismatch")
        insist(len(run.launches) == following + 1, table, last, following, len(run.launches))
    together(one, cases)
    print(f"stays: {len(cases)} times the sign of one number in each old row was changed behind a launch, in all five tables. The next launch "
          "that reads the table gives other words: exit 1, no output and no launch after it. Without tables the output is right")


TEXTS = {
    "one token after the other": [f"feed:{t}" for t in (3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8)],
    "groups, one of them across the border to the index": ["feed:3,1,4", "feed:1,5,9,2,6", "feed:5,3"],
    "cleared, then another text": ["feed:1,2,3,4,5,6,7,8", "clear", "feed:9,8,7", "feed:1,1,1,1,1"],
    "cleared, then the same text": ["feed:1,2,3,4,5,6,7,8", "clear", "feed:1,2,3,4,5,6,7,8", "feed:9"],
    "a new text with the same beginning, then a shorter one": ["feed:1,2,3,4,5,6,7,8", "start:1,2,3,9,9,9,9,9", "start:1,2", "feed:3"],
    "a step given up, then tried again": ["feed:1,2,3,4,5,6,7", "drop:5:8", "feed:8", "feed:1"],
    "a step given up, then another token": ["feed:1,2,3,4,5,6,7", "drop:9:8", "feed:9", "feed:1"],
    "a group given up in its third token, then a shorter one": ["feed:1,2,3,4,5", "drop:18:6,7,8,9", "feed:6,1", "feed:7"],
    "a start given up, and the old text goes on": ["feed:1,2,3,4,5,6,7", "cut:30:9,9,9,9,9,9,9,9", "feed:8", "feed:9"],
    "two texts by turns": ["feed:1,2,3,4,5,6,7", "swap", "feed:9,8,7", "swap", "feed:8", "swap", "feed:6,5,4,3,2,1", "swap", "feed:9"],
    "a copy that goes another way": ["feed:1,2,3,4,5,6,7,8", "copy", "feed:1", "swap", "feed:2", "swap", "feed:3", "swap", "step"],
    "tokens of its own choice": ["feed:3,1,4,1,5,9,2", "step", "step", "step"],
}


def by_chance(r):
    """A script that never asks for what a session refuses. Few different tokens, so that texts often begin in the same way."""
    now, other, scores, others, out = 0, 0, False, False, []
    while len(out) < 12:
        what = r.choice(["feed", "feed", "feed", "start", "clear", "step", "copy", "swap", "swap", "drop", "cut"])
        count = r.randint(1, 5)
        tokens = ",".join(str(r.randrange(3)) for _ in range(count))
        begin = 0 if what in ("start", "cut") else now
        if what in ("feed", "start") and begin + count <= ALL:
            out.append(f"{what}:{tokens}")
            now, scores = begin + count, True
        elif what in ("drop", "cut") and begin + count <= ALL:
            most = sum(len(looks(rows)) for rows in range(begin + 1, begin + count + 1))
            out.append(f"{what}:{r.randrange(most)}:{tokens}")
        elif what == "step" and scores and now < ALL:
            out.append(what)
            now += 1
        elif what == "clear":
            out.append(what)
            now, scores = 0, False
        elif what == "copy":
            out.append(what)
            other, others = now, scores
        elif what == "swap":
            out.append(what)
            now, other, scores, others = other, now, others, scores
    return out


def texts():
    r = random.Random(20261228)
    chance = [by_chance(r) for _ in range(40)]
    work = [(tuple(s), rows) for s in TEXTS.values() for rows in (None, ALL, 9, 4, 0)]
    work += [(tuple(s), rows) for s in chance for rows in (ALL, r.randint(0, 20))]

    def one(item):
        script, rows = item
        run = Run(script, rows).right(on_host(script))
        places(run)
        return len(run.launches)
    launches = together(one, work)
    print(f"texts: {len(TEXTS)} scripts with no tables and with room for {ALL}, 9, 4 and 0 positions, and {len(chance)} by chance with {ALL} and a random "
          f"number: {len(work)} runs and {sum(launches)} launches, all as the scalar decoder")
    for name in TEXTS:
        print(f"  {name}")


def trouble():
    """The first seven tokens are right, and something is wrong with the eighth."""
    script = ("feed:1,2,3,4,5,6,7", "feed:8")
    everything, first = asked(script), len(asked(script[:1]))
    whole = Run(script, ALL).right(on_host(script))
    cases = []
    for n in range(first, len(everything)):
        table, kind, rows, width = everything[n]
        words = rows if kind == "dot" else width if kind == "mix" else NEAREST * width
        cases.append(([f"{n}:partial:{words // 2}"], rb"Unwritten", 1, n))
        cases.append(([f"{n}:partial:0"], rb"Unwritten", 1, n))
        cases.append(([f"{n}:after:y:{4 * (words - 1) + 1}:3"], rb"Invalid\.Mismatch", 1, n))
        cases.append(([f"{n}:before:streams:{4 * (r * width + 5) + 3}:7" for r in range(rows)], rb"Invalid\.Mismatch", 1, n))
        cases.append(([f"{n}:fault"], rb"Stop\.Launch", 1, n))
        if kind == "gather":
            # Bit 17 of the address of A: the keys instead of the values, or the other way round.
            cases.append(([f"{n}:before:bank:{0x142}:1"], rb"Invalid\.Mismatch", 1, n))
    cases.append(([f"{first + 4}:hang"], rb"Trouble\.Silent", 3, first + 4))

    def one(case):
        faults, why, code, last = case
        run = Run(script, ALL, faults=faults).failed(why, code)
        insist(len(run.launches) == last + 1, faults, len(run.launches))
    together(one, cases)
    print(f"trouble: {len(cases)} faults in the {len(everything) - first} launches of a token: half an answer or none, a wrong bit in it, a changed "
          "row, the address of another table, a dead channel, no return. Exit 1 or 3, no output, no launch after it")

    def refused(at):
        run = Run(script, ALL, FAKE_DRM_FAULT=f"{at}:errno:5").failed(rb"Refused \{ 0: 5 \}")
        closing = re.search(CLOSING, run.r.stderr) is not None
        insist(closing or run.calls == at + 1, at, run.calls, run.r.stderr)
        return closing
    points = range(3, whole.calls, 13)
    closing = together(refused, points)
    insist(closing == sorted(closing), "a failure of the clearing up in the middle", closing)
    print(f"trouble: {len(points)} of {whole.calls} calls refused with EIO, from the first to the last: exit 1 and no output. {closing.count(False)} "
          "of them before the clearing up, and not one more call followed those")


def published():
    run = Run((), 17920, who="whole")
    insist(run.r.returncode == 0 and len(run.r.stdout) == 4 * (17919 + 17920 + 2 * (2048 * 256 + 2048 + 256)) and not any(run.left), run.r.stderr)
    seen = [(l["kind"], l["rows"], l["inputs"], l["blocks"]) for l in run.launches]
    for l in run.launches:
        size = 4 * l["rows"] * l["inputs"]
        insist(l["loaded"]["streams"][1] == size and (l["kind"] == "gather" or l["loaded"]["streams"][0] == 0), l)
    insist(len(run.launches) == 10 and len({l["arguments"]["streams"] for l in run.launches}) == 5, seen)
    print(f"published size: one layer with 17,919 rows and then 17,920. Each question is one launch, and the last row is read.")
    for kind, rows, width, blocks in seen[5:]:
        print(f"  {kind} over {rows} x {width}, {blocks} blocks")


def edited_tail():
    """Reuse fifteen tokens twice, once in one operation and once across two chunks."""
    ids = ",".join(map(str, range(50, 65)))
    prefix = "feed:" + ids
    # Compare scores after both edits and the greedy step, plus every final history array.
    # The reference rebuilds from the beginning each time without a mark.
    want = on_host((prefix, "feed:65,120,121", f"start:{ids},114,120,121", f"start:{ids},115,120,121", "step"))
    script = (prefix, "serve:MARK 1 15", "feed:65,120,121", "serve:EDIT 1 15 114 120 121",
              "serve:EDITPUSH 1 15 115 120", "serve:STEP 121", "step")
    insist(on_host(script) == want, "host restore changed scores or history")
    good = Run(script, ALL, who="card", staged=True).right(want)
    dies = {v["die"] for v in good.launches if v["kind"] == "project" and "streams" in v["video"]}
    insist(dies == {0, 1}, "missing packed streams", dies)
    gathers = [i for i, v in enumerate(good.launches) if v["kind"] == "gather" and "streams" in v["video"]]
    insist(gathers, "no gather from video memory")
    print(f"edit: {len(want)} bytes as on the host, {len(good.launches)} launches on both dies without worker BAR1 access")
    last = gathers[-1]
    bad = Run(script, ALL, who="card", staged=True, faults=[f"{last}:fault"]).failed(rb"Stop\.Launch")
    # A fault occurs before the simulator labels the kernel. Match the
    # submission to the good gather and count the faulting launch itself.
    insist(len(bad.launches) == last + 1, last, len(bad.launches))
    hit = bad.launches[last]
    insist(hit["faults"] == [[last, "fault", []]], hit)
    insist(all(hit[k] == good.launches[last][k] for k in ("die", "code", "arguments")), hit)
    print(f"edit: fault on final gather at zero-based launch {last}, no answer or later launch")


def worker():
    """The whole worker on both dies, not only what attention asks for."""
    script = ("feed:3,1,4,1,5,9", "feed:2", "start:3,2")
    want = on_host(script)
    runs = together(lambda rows: Run(script, rows, who="card").right(want), [None, ALL])
    count = [len(r.launches) for r in runs]
    insist(count[0] == count[1], count)
    tables = [{l["arguments"]["streams"] for l in r.launches if l["kind"] in ("dot", "mix", "gather") and l["die"] == 0} for r in runs]
    insist(len(tables[1] - tables[0]) == 5, tables)
    print(f"worker: {count[1]} launches on both dies, projections and norms too, with tables and without: {len(want)} bytes as the scalar decoder")


# ---- Planted mistakes ----

KV, TILES, LAUNCH, FORWARD = "drm_ffi/kv.blood", "drm_ffi/math.blood", "execute/math.blood", "decode/forward.blood"
MUTANTS = [
    ("the number of rows is enough", KV, " && s.there.view_of()[same..same + s.width] == a[same..same + s.width] {", " {"),
    ("all rows are sent every time", KV, "let both = std.num.min(s.there.len(), a.len())", "let both = 0u64"),
    ("what was behind a new row still counts", KV, "    s.there.truncate(same)\n", ""),
    ("rows go one place too far", KV, "s.home.at - s.all.at + 4 * same,", "s.home.at - s.all.at + 4 * (same + s.width),"),
    ("every table begins where the first does", KV, "s.home.at - s.all.at + 4 * same,", "4 * same,"),
    ("tables overlap", KV, "            at += size\n", "            at += queue.PAGE\n"),
    ("the launch reads the buffer for rows that are sent", KV, "    slots[0] = m.kept[from].home\n", "    let _ = from\n"),
    ("a Gather leaves its rows where all answers go", KV, "    if to is .Some(j) { slots[6] = m.kept[j].home }\n", "    let _ = to\n"),
    ("picked values go to the keys", KV, "if from.part is .Values { .PickedValues } else { .PickedKeys }", ".PickedKeys"),
    ("the picked rows are not known afterwards", KV, "    if to is .Some(j) { n.math_work.kept[j].there.append_copy(y) }\n", ""),
    ("no comparison", KV, "    check_math(op, rows, width, a, b, 0, y)?\n", ""),
    ("more rows than there is room for", KV, "rows > kept[i].most || ", ""),
    ("each layer picks into tables of its own", KV, "{ 0 } else { from.layer }", "{ from.layer } else { from.layer }"),
    ("all layers have one table", KV, "s.holds.layer == layer && ", ""),
    ("the index is kept from the start", KV, "if rows > c.nearest { out.push", "if rows > 0 { out.push"),
    ("tables twice", KV, "!m.kept.is_empty() || ", ""),
    ("no poison if there is no room", KV, "        n.board.poison()\n        if n.why.is_none() { n.why = .Some(why) }\n        fail why\n",
     "        if n.why.is_none() { n.why = .Some(why) }\n        fail why\n"),
    ("no poison after trouble", TILES, "            n.board.poison()\n", ""),
    ("rows behind the end of A", LAUNCH, " || rows > slots[0].buffer.bytes / 4 / width", ""),
    ("a kept A for every operation", LAUNCH, " || op is .Scale || op is .Rank", ""),
    ("picked rows go by the name of the table", FORWARD, ".PickedKeys, .PickedValues, near_keys, near_values,", ".Keys, .Values, near_keys, near_values,"),
]


def mutants():
    tests = ["test", *TESTS, "--timeout", "120"]
    print("unchanged:", blood(*tests).stdout.strip().splitlines()[-1])
    left = 0
    for name, file, old, new in MUTANTS:
        path, text = edit(file, old, new)
        seen = blood("check", ok=False)
        insist(seen.returncode == 0, name, "does not compile", seen.stdout, seen.stderr)
        r = blood(*tests, ok=False)
        failed = re.findall(r"^(?:drm_ffi|decode)\.(.+?) \(depth", r.stderr, re.M)
        path.write_text(text)
        insist(bool(failed) == bool(r.returncode), name, r.returncode, r.stdout, r.stderr)
        print(f"{'caught' if failed else 'MISSED'}  {name}: {', '.join(failed)}")
        left += not failed
    insist(left == 0, f"{left} of {len(MUTANTS)} planted mistakes were missed")
    print(f"{len(MUTANTS)} planted mistakes, all caught")


if __name__ == "__main__":
    os.chdir(HERE)
    what = [a for a in sys.argv[1:] if a != "--visible"]
    if VISIBLE:
        edit("drm_ffi/kv_tests.blood", "KEPT: submission.Place = .System", "KEPT: submission.Place = .Visible")
        print("tables in memory of the card that the CPU can reach")
    if what == ["--card"]:
        build()
        for part in (in_place, stays, texts, trouble, worker, published):
            part()
    elif what == ["--edit"] and not VISIBLE:
        build()
        edited_tail()
    elif what == ["--mutants"]:
        mutants()
    elif not what:
        print(blood("check").stdout.strip())
        for file in TESTS:
            print(blood("test", file, "--timeout", "120", "--slowest", "3").stdout.strip())
    else:
        sys.exit("check.sh [--visible] [--card | --mutants] or check.sh --edit")
