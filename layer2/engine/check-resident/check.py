"""Runs inside ../../../box.sh, on the scratch copy that check.sh made. Ends with status 1 at the first thing that is wrong."""
import os
import re
import resource
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import footprint  # noqa: E402  ../footprint.py, which check.sh puts beside this
MODE = "--release" if "--release" in sys.argv else "--dev"
TESTS = 50
# One matrix half of k80/layout.blood: 131,072 rows by 3,072 inputs in fq6.
N = 301989888
PAGE = 4096
# Memory of the card comes in these, and a block there has at most so many bytes unless one weight alone has more.
LARGE = 131072
BLOCK = 32 << 20
# What the worker allows in each memory of a die, what it keeps for later, and what a cache of 17,920 rows takes on die 0.
SYSTEM, VIDEO, LATER, CACHE = 512 << 20, 11 << 30, 8 << 20, 367001600
# What the bank leaves to the driver of the bytes that the CPU reaches at one time.
DRIVER = 16 << 20
# The most that goes through the host at once, and the buffer for copies: a page for commands, a chunk for each way.
CHUNK = 1 << 20
STAGE = PAGE + 2 * CHUNK
# Below the stream itself, so nothing in the process can hold all of it.
MOST_ADDRESSES = 256 << 20
MOST_KIB = 16384
# For each process of the tests. A planted mistake can make the mock ask for any amount, and must not take the machine along.
MOST_TEST_BYTES = 2 << 30
KNOWN_LINT = re.compile(r"^sm37\.Inst: advice lint\[large_copy_struct\]")
COUNTS = re.compile(r"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)"
                    r"(?:\nfake: copies (\d+))?")


def stop(what: str) -> None:
    print(f"FAILED: {what}", flush=True)
    sys.exit(1)


def run(*args: str, cwd: Path = HERE, env: dict | None = None, code: int | None = 0, limit: float = 900) -> subprocess.CompletedProcess:
    p = subprocess.run(args, cwd=cwd, env={**os.environ, **(env or {})}, stdin=subprocess.DEVNULL, capture_output=True, timeout=limit, text=True)
    if code is not None and p.returncode != code:
        print(p.stdout[-6000:], p.stderr[-6000:], sep="\n")
        stop(f"status {p.returncode} from {' '.join(args)}")
    return p


def no_devices() -> None:
    for name in ["/dev/dri", "/dev/nvidia0", "/dev/nvidiactl"]:
        if os.path.exists(name):
            stop(f"{name} is visible in here")
    print("no /dev/dri, no /dev/nvidia*")


def check_and_lint() -> None:
    run("blood", "check")
    p = run("blood", "lint")
    ours = [x for x in (p.stdout + p.stderr).splitlines() if x.strip() and not KNOWN_LINT.match(x)]
    if ours:
        stop("lint:\n" + "\n".join(ours))
    print("blood check: ok. blood lint: 0 findings, besides the known advice in the frozen sm37/")


def tests(cwd: Path = HERE) -> str:
    """Empty if all passed."""
    p = run("prlimit", f"--data={MOST_TEST_BYTES}", "blood", "test", "resident.*", "--engine", "native", MODE, "--timeout", "300", cwd=cwd, code=None)
    m = re.search(r"executed=(\d+) passed=(\d+) failed=0 skipped=0 refused=0", p.stdout + p.stderr)
    return "" if m and int(m[1]) == int(m[2]) == TESTS else (p.stdout + p.stderr)[-3000:]


def build(entry: str, out: str, cwd: Path = HERE) -> str:
    # Always optimized: the stream is long.
    run("blood", "build", "--release", entry, "-o", f"./{out}", cwd=cwd)
    return str(cwd / out)


def whole(real: int, at: int = 0x1f0020000) -> str:
    return f"at {at} bytes {real} usable true again true | closed used 0 | stored {real} wrong 0 "


def refused(why: str) -> str:
    return f"{why} | closed used 0 | "


def kept(why: str, stage: int = 0) -> str:
    """The card may still use the memory, so none of it is given back."""
    return f"{why} | Error.Ended {{ 0: End.Kept }} used {stage + 0xf0000000 + N} | "


# Behind the buffer for copies.
COPIED_AT = 0x1f0260000

# Case, place, bytes, and how the line has to start. `copied` is memory of the card that the CPU cannot reach.
STREAMS = [
    ("whole", "system", 1, whole(PAGE)),
    ("whole", "system", N, whole(N)),
    ("whole", "video", N, whole(N)),
    ("whole", "video", N - 1, whole(N)),
    ("whole", "system", N + 1, whole(N + PAGE)),
    # A page is allowed for the last byte, but memory on the card comes in 128 KiB.
    ("whole", "video", N + 1, refused(f"Error.Budget {{ need: {N + LARGE}, left: {N + PAGE} }}") + "stored 0 "),
    # The CPU reaches all of the buffer or none of it, so parts of 1 MiB do not help if it is one page too large.
    ("exact", "video", N, whole(N)),
    ("narrow", "video", N, refused(f"Error.Aperture {{ need: {N}, most: {N - PAGE} }}") + "stored 0 "),
    ("narrow", "system", N, whole(N)),
    ("grow", "system", N, refused(f"Error.Budget {{ need: {N + 0x100000}, left: {N} }}") + "stored 0 "),
    ("budget", "video", N, refused(f"Error.Budget {{ need: {N}, left: {N - PAGE} }}") + "stored 0 "),
    ("short", "video", N, refused(f"Error.Unfinished {{ written: {N - 1}, total: {N} }}")),
    ("stop", "video", N, refused(f"Error.Unfinished {{ written: {N // 3 * 2}, total: {N} }}")),
    ("long", "video", N, refused("Error.TooLong { bytes: 1, left: 0 }")),
    ("flip-first", "video", N, refused("Error.Mismatch")),
    ("flip-last", "video", N, refused("Error.Mismatch")),
    ("flip-behind", "video", N - 1, refused("Error.Mismatch")),
    ("lost", "video", N, refused("Error.Mismatch")),
    ("wrap", "video", N, refused("Error.Mismatch")),
    ("hang", "video", N, kept("Error.Kernel { 0: Step.Store, 1: Trouble.Silent }")),
    ("whole", "copied", N, whole(N, COPIED_AT)),
    ("whole", "copied", N - 1, whole(N, COPIED_AT)),
    ("whole", "copied", N + 1, refused(f"Error.Budget {{ need: {N + LARGE}, left: {N + PAGE} }}") + "stored 0 "),
    ("grow", "copied", N, refused(f"Error.Budget {{ need: {N + 0x100000}, left: {N} }}") + "stored 0 "),
    ("budget", "copied", N, refused(f"Error.Budget {{ need: {N}, left: {N - PAGE} }}") + "stored 0 "),
    ("short", "copied", N, refused(f"Error.Unfinished {{ written: {N - 1}, total: {N} }}")),
    ("stop", "copied", N, refused(f"Error.Unfinished {{ written: {N // 3 * 2}, total: {N} }}")),
    ("long", "copied", N, refused("Error.TooLong { bytes: 1, left: 0 }")),
    # What came back wrong went through the card, so from here on the memory stays.
    ("flip-first", "copied", N, kept("Error.Mismatch", STAGE)),
    ("flip-last", "copied", N, kept("Error.Mismatch", STAGE)),
    ("flip-behind", "copied", N - 1, kept("Error.Mismatch", STAGE)),
    ("lost", "copied", N, kept("Error.Mismatch", STAGE)),
    ("wrap", "copied", N, kept("Error.Mismatch", STAGE)),
    ("hang", "copied", N, kept("Error.Kernel { 0: Step.Push, 1: Trouble.Silent }", STAGE)),
    # The engine refuses to bring a chunk back, or says nothing after a copy.
    ("withheld", "copied", N, kept("Error.NotCopied", STAGE)),
    ("speechless", "copied", N, kept("Error.NotDone { 0: 0 }", STAGE)),
]


def streams(program: str) -> str:
    """Empty if every case went as it should. Also the peaks, on success."""
    def one(case):
        name, place, size, want = case
        p = run("prlimit", f"--as={MOST_ADDRESSES}", program, name, place, str(size), code=None, limit=120)
        line = p.stdout.strip()
        m = re.search(r"wrong (\d+) largest (\d+) calls \d+ after (\d+) handles (\d+) mappings (\d+) \| peak (\d+) KiB$", line)
        gems = (3 if place == "copied" else 2) if "End.Kept" in want else 0
        # Commands and what stands where the answer will be go into the buffer for copies with one call.
        most = CHUNK + (PAGE if place == "copied" else 0)
        if p.returncode or not m or not line.startswith(want) or [int(m[i]) for i in (1, 3, 4, 5)] != [0, 0, gems, gems] or int(m[2]) > most:
            return f"stream {name} {place} {size}: status {p.returncode}, {line} {p.stderr[-500:]}", 0
        return "", int(m[6])

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(one, STREAMS))
    for wrong, _ in got:
        if wrong:
            return wrong
    peaks = [kib for _, kib in got]
    if not all(0 < kib <= MOST_KIB for kib in peaks):
        return f"peaks: {peaks}"
    print(f"stream: {len(STREAMS)} cases of up to {N + 1} bytes with less than {MOST_ADDRESSES} bytes of address space, "
          f"most memory {max(peaks)} KiB, {peaks[0]} KiB for one byte")
    return ""


def small_index() -> str:
    """Every format, with and without a mask, on one die or two."""
    lines = []
    for i in range(300):
        rows, inputs = [(128, 256), (256, 128), (768, 384), (384, 1024)][i % 4]
        lines.append(f"m.{i} P {rows} {inputs} {[12, 14, 16, 20, 32, 36, 40, 44, 48][i % 9]} 0.1 0 0 0 0 {i % 3}")
    return "\n".join([f"nano1 {len(lines)}" + " 0" * 11, *lines]) + "\n"


def small(program: str) -> str:
    """A small model through the bank. Empty if every order of loading takes the same, and far fewer buffers than weights."""
    (HERE / "small.nano1").write_text(small_index())
    said = run(sys.executable, "-IB", "footprint.py", "small.nano1", program).stdout
    for die in (0, 1):
        alone = re.search(rf"die {die}: a GEM for each weight: (\d+) GEMs, (\d+) B left", said)
        pooled = re.findall(rf"die {die}: pooled, .*: (\d+) GEMs, (\d+) B left", said)
        if not alone or len(pooled) != 9 or len(set(pooled)) != 1 or pooled[0][1] != alone[2] or 10 * int(pooled[0][0]) > int(alone[1]):
            return said
        print(f"footprint: small model on die {die}, {alone[1]} weights in {pooled[0][0]} blocks for eight orders of loading, not a byte more than one by one")
    return ""


CARD = re.compile(r"weights (\d+): (\d+) GEMs of (\d+) B on the card, (\d+) of (\d+) B beside it, left (\d+) B and (\d+) B, all planned true, "
                  r"kernel agrees true, after close 0 B \| made (\d+) stored (\d+) wrong 0, open 0 mapped 0 after closing \| peak (\d+) KiB")


def up(n: int, step: int) -> int:
    return (n + step - 1) // step * step


def blocks(weights: list[tuple[int, int]]) -> list[int]:
    """What the streams need on the card, by arithmetic: for each size, as many as fill whole large pages in one block, then the rest."""
    out = []
    for size, count in Counter(up(n, PAGE) for role, n in weights if role == 0).items():
        most, whole_run = max(BLOCK // size, 1), LARGE // gcd(size, LARGE)
        if whole_run <= most:
            most -= most % whole_run
        while count > 0:
            out.append(up(min(count, most) * size, LARGE))
            count -= most
    return out


def on_card(program: str, index: str, cache: int, every_byte: bool) -> str:
    """Streams on the card and the rest beside them, with a limit for each, filled by the CPU and by the card's copy engine. Empty if each
    die takes what the arithmetic says, for every order of loading, and does with no more memory and no larger aperture than that. One page
    less of any is refused before anything is taken for weights. With copies the bank does not ask for the aperture, or the kernel refuses."""
    dies, rows, inputs = footprint.read((HERE / index).read_bytes())
    for die, matrices in enumerate(dies):
        weights = [w for m in matrices for w in m]
        # Slots of two launches and the stack. The worker makes its math buffers after the weights, out of LATER.
        first = [b for name, them in footprint.workspaces(die, rows, inputs) if "math" not in name for b in them]
        beside = {place: sum(up(n, PAGE) for at, n in first if at == place) for place in ("system", "video")}
        card, rest = blocks(weights), sum(up(n, PAGE) for role, n in weights if role != 0)
        later = cache if die == 0 else 0
        need, largest = sum(card) + later, max([later, *card])

        def bank(mode: str, order: list, system: int = SYSTEM, video: int = need, reach: int = largest) -> tuple[int, str]:
            text = "".join(f"{a} {b}\n" for a, b in first + order)
            numbers = [system, beside["video"] + video, LATER, later, DRIVER + reach if need and mode.startswith("card") else 0]
            p = subprocess.run([program, mode, *map(str, numbers)], input=text, capture_output=True, text=True, timeout=900)
            return p.returncode, p.stdout.strip() + p.stderr.strip()

        for way, who, stage in [("card", "the CPU", 0), ("copy", "the copy engine", STAGE)]:
            made = len(first) + (stage > 0)
            taken = beside["system"] + stage + rest
            spare = SYSTEM - taken
            seen = set()
            runs = [(f"{way}-place", *x) for x in footprint.orders(matrices)] + [(f"{way}-load", "every byte stored and read back", weights)] * every_byte
            for mode, name, order in runs:
                code, said = bank(mode, order)
                m = CARD.fullmatch(said)
                stored = sum(up(n, PAGE) for _, n in weights) if mode == f"{way}-load" else 0
                if code or not m or [int(m[i]) for i in (1, 2, 3, 5, 6, 7, 9)] != [len(weights), len(card), sum(card), rest, spare, later, stored]:
                    return f"{index}, die {die}, {mode}, {name}: status {code}, {said}, not {len(card)} GEMs of {sum(card)} B, {rest} B beside, {spare} B left there"
                seen.add((m[2], m[4], m[8]))
            if len(seen) != 1:
                return f"{index}, die {die}, {way}: {seen}"
            (gems, others, all_made), = seen
            # Those of the weights, the first ones, and what LATER is for.
            if int(all_made) != made + int(gems) + int(others) + 1 + (later > 0):
                return f"{index}, die {die}, {way}: {all_made} GEMs in all"
            # The CPU's memory is enough to the byte as well.
            code, said = bank(f"{way}-place", weights, system=taken + LATER)
            if code or f", left {LATER} B and {later} B, " not in said:
                return f"{index}, die {die}, {way}, {taken + LATER} B of the CPU's memory: status {code}, {said}"
            less = [(f"Budget {{ need: {rest + LATER}, left: {rest + LATER - PAGE} }}", {"system": taken + LATER - PAGE})]
            # A matrix of one slab of 128 rows stays on die 0. Die 1 still has its stack, and nothing there that anybody fills.
            if need:
                less.append((f"Budget {{ need: {need}, left: {need - LARGE} }}", {"video": need - LARGE}))
                if not stage:
                    less.append((f"Aperture {{ need: {largest}, most: {largest - LARGE} }}", {"reach": largest - LARGE}))
            for why, room in less:
                code, said = bank(f"{way}-place", weights, **room)
                if code != 1 or f"Error.{why}" not in said or f"| made {made} stored 0 " not in said:
                    return f"{index}, die {die}, {way}, a page too few: status {code}, {said}, not {why}"
            print(f"{index}, streams on the card, die {die}, filled by {who}: {gems} GEMs of {sum(card)} B there, {others} GEMs of {rest} B beside it, "
                  f"then {later} B there in one piece. {len(runs)} runs with {beside['video'] + need} B of the card, {VIDEO - beside['video'] - need} B below the "
                  f"limit, and {spare} B left beside it. The largest buffer has {largest} B. {len(less)} times one page less of something, and it is refused at once")
    return ""


CLEAN = "0: loaded, closed. 1: loaded, closed."


# Handles, mappings on the card and mappings of the CPU that stay if one call for them goes wrong while a bank gives back. With no answer to
# whether the kernel is done that is all of them. With copies there is one more, and the CPU has none on the card.
STAYS = {
    "mapped": {"Idle": [[7, 7, 7]], "Unmap": [[1, 1, 1]], "Discard": [[1, 0, 1], [1, 0, 0]]},
    "copied": {"Idle": [[8, 8, 5]], "Unmap": [[1, 1, 1], [1, 1, 0]], "Discard": [[1, 0, 1], [1, 0, 0]]},
}


def justified(way: str, line: str, left: list[int], made: list[int]) -> bool:
    """Something may stay only where opening, giving back or a copy went wrong, no more than that, and the other die has to be done.
    `made` says how many buffers each die had by then."""
    memory = left[2:]
    if line.startswith("no bank: "):
        return memory == [0, 0, 0]
    both = re.fullmatch(r"0: (.*)\. 1: (.*)\.", line)
    odd = [(die, x) for die, x in enumerate(both.groups()) if x != "loaded, closed"] if both else []
    if len(odd) != 1:
        return False
    die, said = odd[0]
    if said.endswith(", closed"):
        return left == [0] * 5
    if said.startswith("loaded, file: "):
        return memory == [0, 0, 0]
    # The card had heard of a copy when this call failed, so all of the bank's memory stays.
    if way == "copied" and re.fullmatch(r"Error\.Kernel \{ 0: Step\.(Push|Idle|Load), .*\}, Error\.Ended \{ 0: End\.Kept \}", said):
        return memory[:2] == [made[die]] * 2 and 0 < memory[2] < made[die]
    step = re.match(r"loaded, Error\.Kernel \{ 0: Step\.(\w+),", said)
    return bool(step) and memory in STAYS[way].get(step[1], [])


def worker(program: str) -> None:
    def one(way: str, **setting: str) -> tuple[int, str, list[int], int]:
        # With "none" the fake shows the CPU nothing on the card, and counts each try to look as nonsense.
        env = {"FAKE_DRM_REPORT": "1"} | ({"FAKE_DRM_BAR": "none"} if way == "copied" else {}) | setting
        p = run(program, "400", *[way] * (way != "mapped"), env=env, code=None, limit=60)
        m = COUNTS.search(p.stderr)
        if not m:
            stop(f"worker, {way}, {setting}: status {p.returncode}, no report: {p.stderr[-1000:]}")
        return p.returncode, p.stdout.strip(), [int(x) for x in m.groups()[:9]], int(m[10] or 0)

    clean = {way: one(way) for way in ("mapped", "copied", "seen")}
    for way, (code, line, n, copies) in clean.items():
        if (code, line, n[1:]) != (0, CLEAN, [0] * 8) or (copies > 0) != (way != "mapped"):
            stop(f"worker, {way}: status {code}, {line}, {n}, {copies} copies")
    with ThreadPoolExecutor(8) as pool:
        for way in ("mapped", "copied"):
            calls, copies = clean[way][2][0], clean[way][3]
            recovered = given = stayed = doubt = 0
            for errno in (4, 5, 12, 16):
                got = list(pool.map(lambda i: one(way, FAKE_DRM_FAULT=f"{i}:errno:{errno}"), range(calls)))
                # The calls that ask for memory say so when they are refused.
                asks = [[i for i, (_, line, _, _) in enumerate(got) if f"{die}: Error.Kernel {{ 0: Step.Allocate," in line] for die in (0, 1)]
                if [len(a) for a in asks] != [7 + (way == "copied")] * 2:
                    stop(f"worker, {way}, errno {errno}: buffers asked for in {asks}")
                for i, (code, line, n, _) in enumerate(got):
                    all_back = line.count("closed") == 2
                    made = [sum(a < i for a in them) for them in asks]
                    if code not in (0, 1) or (code == 0) != (line == CLEAN) or n[1:4] != [0, 0, 0] or not (justified(way, line, n[4:], made) if code else n[4:] == [0] * 5):
                        stop(f"worker, {way}, errno {errno} in call {i}: status {code}, {line}, {n}, buffers {made}")
                    recovered += code == 0
                    given += code == 1 and all_back
                    doubt += "End.Kept" in line
                    stayed += not all_back and "End.Kept" not in line
                # A channel without the class: that die sends no copy, and nothing of it stays.
                if way == "copied" and [(copied, line.count("closed")) for _, line, _, copied in got if "Step.Class" in line] != [(copies // 2, 2)] * 2:
                    stop(f"worker, errno {errno}: {[x for x in got if 'Step.Class' in x[1]]}")
            for i, (code, line, n, _) in enumerate(pool.map(lambda i: one(way, FAKE_DRM_FAULT=f"{i}:hang"), range(calls))):
                if code != 3 or n[0] != i + 1 or n[1:4] != [0, 0, 0]:
                    stop(f"worker, {way}, hang in call {i}: status {code}, {line}, {n}")
            under_way = f", {doubt} times all of one die kept because a copy was under way" * (way == "copied")
            print(f"worker, {way}: two banks on two files, {calls} calls, nothing left. {4 * calls} errors: {recovered} times it asked again and went on, "
                  f"{given} times a failure and all memory back, {stayed} times something kept because opening or giving back failed{under_way}. "
                  f"{calls} hangs: status 3, no call behind any")
        # The engine refuses one copy and says that all is done. Whatever the card had there before is not what the bank takes for loaded.
        how = Counter()
        for i, (code, line, n, _) in enumerate(pool.map(lambda i: one("copied", FAKE_DRM_SKIP=str(i)), range(copies))):
            m = re.search(r"(\d): Error\.(Mismatch|NotCopied), Error\.Ended \{ 0: End\.Kept \}\.", line)
            if code != 1 or not m or line.count("loaded, closed") != 1 or n[1:6] != [0, 0, 0, 1, 1] or not 0 < n[8] < n[6] == n[7]:
                stop(f"worker, copy {i} refused: status {code}, {line}, {n}")
            how[m[2]] += 1
        print(f"worker: each of {copies} copies refused once and always noticed, {how['Mismatch']} times by other bytes, {how['NotCopied']} times by an answer that never came")


# What is planted, where it was, and what is there instead.
MUTANTS = [
    ("next address by the size that was asked for", "(at + buffer.bytes + STEP - 1)", "(at + bytes + STEP - 1)"),
    ("no gap behind a buffer", "/ STEP * STEP + STEP", "/ STEP * STEP"),
    ("an address that comes back", "    if mapped { b.used.set(m.buffer.place, b.used.of(m.buffer.place) - m.buffer.bytes) }\n", "    if mapped { b.used.set(m.buffer.place, b.used.of(m.buffer.place) - m.buffer.bytes) }\n    b.next = FIRST_AT\n"),
    ("budget by the size that was asked for", "b.used.of(place) + buffer.bytes)", "b.used.of(place) + bytes)"),
    ("no second look at the budget", "        b.fits(place, kept, buffer.bytes)?\n", ""),
    ("the kernel's size counted before a look at it", "    // The size is whatever",
     "    b.used.set(place, b.used.of(place) + buffer.bytes)\n    b.used.set(place, b.used.of(place) - buffer.bytes)\n    // The size is whatever"),
    ("a refused buffer taken off the count", "    if mapped { b.used.set(m.buffer.place, b.used.of(m.buffer.place) - m.buffer.bytes) }\n", "    b.used.set(m.buffer.place, b.used.of(m.buffer.place) - m.buffer.bytes)\n"),
    ("no first look at the budget", "    b.fits(place, kept, size)?\n", ""),
    ("sizes that overflow", "bytes == 0 || bytes > queue.KERNEL_AT", "bytes == 0"),
    ("names of another generation", "name >> 32 != b.generation || ", ""),
    ("a mapping with other fields", " || b.mapping_of(i, j) != m {", " {"),
    ("sealed without a look", "    b.check(i, j)?\n    b.held[i].parts[j].state = .Sealed", "    b.held[i].parts[j].state = .Sealed"),
    ("a look at each part and none at the end", "        b.held[i].parts[j].hash.update(bytes[from..to])\n",
     "        if b.get(buffer, start + b.held[i].parts[j].written, to - from)?.view_of() != bytes[from..to] { fail b.wrong(buffer.buffer.place) }\n"
     "        b.held[i].parts[j].hash.update(bytes[from..to])\n", "    b.check(i, j)?\n    b.held[i].parts[j].state = .Sealed", "    b.held[i].parts[j].state = .Sealed"),
    ("half a load", "    if written != total { fail .Unfinished { written, total } }\n", ""),
    ("ready although it is loading", "        let (i, j) = b.find(w)?\n        b.expect(i, j, .Sealed)?\n", "        let _ = b.find(w)?\n"),
    ("ready although it failed", "fails { Error } {\n    b.live()?\n    for w", "fails { Error } {\n    for w"),
    ("sealed weights written again", "    b.expect(i, j, .Volatile)?\n    if dest.", "    if dest."),
    ("upload beside a launch", "    b.quiet(dest.buffer)?\n    b.held", "    b.held"),
    ("close beside a launch", "        if b.held[i].gone { continue }\n        b.quiet(", "        if b.held[i].gone || b.budget > 0 { continue }\n        b.quiet("),
    ("close after poison", "why != .Failed", "why == .Closed"),
    ("a silent call like any other", "if why is .Silent { .Kept } else { .Failed }", ".Failed"),
    ("the next buffer after a silent call", "            if why is .Kernel(_, .Silent) { break }\n", ""),
    ("a second try to give back", "    if gone is .Err(why) {\n        b.end(.Kept)\n", "    if gone is .Err(why) {\n"),
    ("busy, but not for good", "    b.end(.Kept)\n    fail .Busy", "    fail .Busy"),
    ("a mapping that is not said before", "    b.held[i].mapped = true\n    b.driver.map(buffer, at) catch { why => fail b.trouble(.Map, why) }\n",
     "    b.driver.map(buffer, at) catch { why => fail b.trouble(.Map, why) }\n    b.held[i].mapped = true\n"),
    ("a chunk of any size on the way in", "std.num.min(from + CHUNK, bytes.len())", "bytes.len()"),
    ("a chunk of any size on the way back", "std.num.min(CHUNK, bytes - from)", "bytes - from"),
    ("a weight written from the start of its block", "start + b.held[i].parts[j].written, bytes", "b.held[i].parts[j].written, bytes"),
    ("a weight read from the start of its block", "b.get(buffer, j * bytes + from, count)", "b.get(buffer, from, count)"),
    ("the address of the block for each weight", "at: all.at + j * bytes }", "at: all.at }"),
    ("the length of the block for each weight", "buffer: queue.Buffer { bytes, ..all.buffer }", "buffer: all.buffer"),
    ("zeros behind a weight up to the end of its block", "    let bytes = b.held[i].each\n    let zeros", "    let bytes = b.held[i].mapping.buffer.bytes\n    let zeros"),
    ("one block for all roles", "b.pool((role, size))", "b.pool((0, size))", "b.pools.insert((role, size), p)", "b.pools.insert((0, size), p)"),
    ("announcements ignored", "if p.expected > p.made { p.expected - p.made } else { p.made }", "p.made"),
    ("one page more than was announced", "p.expected - p.made }", "p.expected - p.made + 1 }"),
    ("a block of any size", "std.num.max((if place is .System { BLOCK } else { VIDEO_BLOCK }) / size, 1)", "std.num.max(missing, 1)"),
    ("a place that is given out twice", "    p.free -= 1\n", ""),
    ("room that is not counted", "        p.made += p.free\n", ""),
    ("room that the kernel added, unused", "        p.free = b.capacity(p.block)\n        p.made", "        p.free = count\n        p.made"),
    ("a block or nothing", "Error.Budget { .. } if count > 1 =>", "Error.Budget { .. } if count > b.budget =>"),
    ("a role too many", "    if role >= ROLES { fail .Role(role) }\n    whole", "    if role > ROLES { fail .Role(role) }\n    whole"),
    ("weights that are not whole pages", "    whole_pages(bytes, .System)?\n}", "    let _ = whole_pages(bytes, .System)?\n    bytes\n}"),
    ("the state of the first weight for all of its block", "if b.held[i].parts[j].state != state {", "if b.held[i].parts[0].state != state {"),
    ("an address below the block", "    if m.at < start { fail .Foreign }\n", ""),
    ("an address where no weight is yet", "if j >= b.held[i].parts.len() || ", "if "),
    ("a load that the block has not", "    if load.part >= b.held[i].parts.len() { fail .Foreign }\n", ""),
    ("doubt that goes away", "if b.ended.is_none() || b.ended is .Some(.Failed) {", "if b.ended.is_none() {"),
    # Two memories.
    ("no limit for one memory", "    let here = minus(b.limits.of(place), plus(b.used.of(place), kept.of(place)))\n", "    let here = std.u64.MAX\n"),
    ("no limit for both together", "std.num.min(here, minus(b.budget, plus(b.used(), kept.sum())))", "here"),
    ("all of it counted for the CPU's memory", "b.used.set(place, b.used.of(place) + buffer.bytes)", "b.used.set(.System, b.used.of(.System) + buffer.bytes)"),
    ("small pages on the card", "let page = if place is .System { queue.PAGE } else { STEP }", "let page = queue.PAGE"),
    ("weights of the card beside it", "b.take(count * size, b.homes[role], kept)", "b.take(count * size, .System, kept)"),
    ("upload to where the CPU has no way", "    if dest.buffer.place is .Video { fail .NoWindow }\n", ""),
    ("a load for where the CPU has no way", "    if place is .Video { fail .NoWindow }\n    let i", "    let i"),
    ("a role where the CPU has no way", "    if place is .Video { fail .NoWindow }\n    for", "    for"),
    ("a table where the CPU has no way", "    if m.buffer.place is .Video { fail .NoWindow }\n", ""),
    ("a place for a role too many", "    if role >= ROLES { fail .Role(role) }\n    if place", "    if role > ROLES { fail .Role(role) }\n    if place"),
    ("a role that moves after its weights were announced", "    for (of, _) in b.pools.keys_view() { if of == role { fail .TooLate } }\n", ""),
    # What the CPU can reach.
    ("no first look at the aperture", "    b.reachable(place, size)?\n", ""),
    ("the aperture by the size that was asked for", "        b.reachable(place, buffer.bytes)?\n", ""),
    ("the driver's share of the aperture", "minus(there, DRIVER_APERTURE)", "there"),
    ("the aperture asked for each time", "if b.aperture.is_none() {", "if b.aperture.is_none() || bytes > 0 {"),
    ("no look at the aperture before the blocks", "    if most > 0 { b.reachable(.Visible, most)? }\n", ""),
    ("the caller's table not held against the aperture", "    let most = later.video\n", "    let most: u64 = 0\n"),
    # Admission.
    ("admitted twice", "    if b.admitted { fail .TooLate }\n", ""),
    ("admitted after the first weight", "        if b.pool(key).made > 0 { fail .TooLate }\n", ""),
    ("blocks before a look at the room for all", "    b.enough(later)?\n    if most", "    if most"),
    ("no second look when the blocks are there", "    // Again, with the sizes that the kernel gave.\n    b.enough(later)?\n", ""),
    ("what comes later, forgotten", "(plus(kept.of(place), later.of(place)), b.room(place, NOTHING))", "(kept.of(place), b.room(place, NOTHING))"),
    ("both memories not added up", "    let (need, left) = (plus(kept.sum(), later.sum()), minus(b.budget, b.used()))\n    if need > left { fail .Budget { need, left } }\n", ""),
    ("the smallest block first", "y.1.cmp(x.1)", "x.1.cmp(y.1)"),
    ("room of announced weights for anybody", "if b.admitted { b.awaited() } else { NOTHING }", "NOTHING"),
    ("room of announced weights for one that was not", "if p.expected > p.made { NOTHING } else { b.kept() }", "NOTHING"),
    ("no room for announced weights either", "if p.expected > p.made { NOTHING } else { b.kept() }", "b.kept()"),
    ("blocks of the card that end within a page", "        if even <= most { most = most / even * even }\n", ""),
    ("a last block larger than the first", "if even <= most { most", "if even <= most && missing > most { most"),
    ("the next block never begun", "        p.block += 1\n", ""),
    ("a block behind the last one", "        p.more -= 1\n", ""),
    # Tables that are written again and again.
    ("a table written and not looked at", "    if b.fetch(dest, from, bytes.len())?.view_of() != bytes {", "    if b.fetch(dest, from, bytes.len())?.len() != bytes.len() {"),
    ("a table written beside a launch", "    b.quiet(dest.buffer)?\n    if b.copier_for", "    if b.copier_for"),
    ("a table read beside a launch", "    b.quiet(source.buffer)?\n", ""),
    ("a sealed weight written like a table", "    b.expect(i, j, .Volatile)?\n    if m.", "    if m."),
    ("a table written past its end", "    if from > m.buffer.bytes || bytes > left { fail .TooLong { bytes, left } }\n", ""),
    ("nothing written behind the end", "from > m.buffer.bytes || bytes > left", "bytes > left"),
    ("a table read in one piece", "std.num.min(CHUNK, end - start - out.len())", "end - start - out.len()"),
    # What the card copies itself.
    ("copies from the second buffer on", "if !b.held.is_empty() || b.admitted { fail .TooLate }", "if b.admitted { fail .TooLate }"),
    ("copies after all was promised", "if !b.held.is_empty() || b.admitted { fail .TooLate }", "if !b.held.is_empty() { fail .TooLate }"),
    ("a channel that refused the class, used all the same", "    b.driver.start_copies() catch { why => fail b.trouble(.Class, why) }\n", "    let _ = try b.driver.start_copies()\n"),
    ("the aperture asked for although the card copies", "if !(place is .Visible) || b.copier.is_some() { return }", "if !(place is .Visible) { return }"),
    ("the CPU's way as soon as the class is refused", "b.driver.start_copies() catch { why => fail b.trouble(.Class, why) }", "b.driver.start_copies() catch { _ => return }"),
    ("copies for the CPU's own memory", "if place is .System { .None } else { b.copier }", "b.copier"),
    ("a copy to the start of the buffer", "b.job(c, m.at + from, bytes, 0)", "b.job(c, m.at, bytes, 0)"),
    ("a copy from the start of the buffer", "b.job(c, m.at + from, [], bytes)", "b.job(c, m.at, [], bytes)"),
    ("a table copied to its start", "b.job(c, dest.at + from, bytes, bytes.len())", "b.job(c, dest.at, bytes, bytes.len())"),
    ("a table that comes back and is not looked at", "bytes, bytes.len())?.view_of() != bytes {", "bytes, bytes.len())?.len() != bytes.len() {"),
    ("more than a chunk in one job", "is .Some(c) && bytes.len() <= CHUNK {", "is .Some(c) {"),
    ("a job beside the one before", "    b.quiet(c.stage.buffer)?\n    let before", "    let before"),
    ("the same number for each job", "number: last.number % std.u32.MAX + 1, ..last }", "number: 1, ..last }"),
    ("a job with the number 0", "last.number % std.u32.MAX + 1", "last.number.wrapping_add(1)"),
    ("no mark where the answer will be", "    all.push_bytes(before)\n", "    for _ in before { all.push_byte(0) }\n"),
    ("the same bytes there and in place of the answer", "[x ^ 0xff for x in there]", "there.to_vec()"),
    ("commands that are not looked at", "    if first.view_of() != all.view_of()[..BACK_AT] {", "    if first.len() != BACK_AT {"),
    ("memory back while a job is under way", "    let answer = b.sent(c, commands.len(), back) catch { why => {\n        b.end(.Kept)\n        fail why\n    } }\n", "    let answer = b.sent(c, commands.len(), back)?\n"),
    ("the engine's number not looked at", "    if found != c.number { fail .NotDone(found) }\n", ""),
    ("any number of the engine will do", "if found != c.number {", "if found == 0 {"),
    ("the engine's number looked for once", "    for _ in 0..b.patience {\n        let word", "    for _ in 0u64..1 {\n        let word"),
    ("the engine's number looked for after it came", "        if found != 0 { break }\n", ""),
    ("an answer taken as it is", "        if answer.view_of()[from..to] == before.view_of()[from..to] {", "        if answer.len() != back {"),
    ("memory back after a copy that was refused", "            b.end(.Kept)\n            fail .NotCopied", "            b.end(.Failed)\n            fail .NotCopied"),
    ("memory back after wrong bytes from the card", "b.end(if b.copier_for(place).is_some() { .Kept } else { .Failed })", "b.end(.Failed)"),
    ("a table read from where it starts", "let start = if copied { from / PIECE * PIECE } else { from }", "let start = from"),
    ("a table read to where it ends", "let end = if copied { (from + bytes + PIECE - 1) / PIECE * PIECE } else { from + bytes }", "let end = from + bytes"),
]


def mutant(i: int) -> str:
    """How it was noticed. Empty if not."""
    name, *edits = MUTANTS[i]
    root = HERE.parent / f"mutant-{i}"
    shutil.copytree(HERE, root, ignore=shutil.ignore_patterns(".blood", "tape", "footprint", "fake"))
    path = root / "resident/bank.blood"
    text = path.read_text()
    for old, new in zip(edits[::2], edits[1::2]):
        if text.count(old) != 1:
            stop(f"mutant '{name}': {text.count(old)} times: {old[:80]}")
        text = text.replace(old, new)
    path.write_text(text)
    # It has to be a program, or it proves nothing.
    p = run("blood", "check", cwd=root, code=None)
    if p.returncode:
        stop(f"mutant '{name}' does not check: {(p.stdout + p.stderr)[-1500:]}")
    said = tests(root)
    shutil.rmtree(root)
    return ", ".join(re.findall(r"^resident\.(.*?) \(depth", said, re.M)) or said[-200:]


def main() -> None:
    no_devices()
    if "--index" in sys.argv:
        program = build("resident_index.main", "footprint")
        print(run(sys.executable, "-IB", "footprint.py", "model.nano1", program).stdout, flush=True)
        if wrong := on_card(program, "model.nano1", CACHE, True):
            stop(wrong)
        return
    if "--mutants" in sys.argv:
        if tests():
            stop("the tests fail without a mutant")
        # Two at a time, so all of them together stay below twice MOST_TEST_BYTES.
        with ThreadPoolExecutor(2) as pool:
            got = list(pool.map(mutant, range(len(MUTANTS))))
        for (name, *_), how in zip(MUTANTS, got):
            print(f"{'noticed' if how else 'MISSED '}  {name}: {how}")
        if not all(got):
            stop("a mutant was not noticed")
        most = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        print(f"{len(got)} of {len(got)} planted mistakes noticed, no process with more than {most >> 10} MiB")
        return
    check_and_lint()
    if wrong := tests():
        stop(wrong)
    print(f"tests: {TESTS} of {TESTS} passed ({MODE[2:]})")
    if wrong := streams(build("resident_stream.main", "tape")):
        stop(wrong)
    program = build("resident_index.main", "footprint")
    (HERE / "one-slab.nano1").write_text("nano1 1" + " 0" * 11 + "\nprojection P 128 256 12 0.1 0 0 0 0 0\n")
    if wrong := on_card(program, "one-slab.nano1", 0, True):
        stop(wrong)
    if wrong := small(program) or on_card(program, "small.nano1", 5 * LARGE, True):
        stop(wrong)
    worker(build("resident_worker.main", "fake"))


main()
