"""How long instructions wait for each other.

This card runs whatever comes next, whether or not its registers are ready. `floors` takes from NVIDIA's code the
shortest distance in cycles that it ever leaves for each kind of dependency (floors.tsv). `check` walks finished code of
ours, with its loop taken twice, and wants at least that everywhere. It reads text and control words only.

  waits.py LISTING > floors.tsv
"""
import re
import sys

import decode

READ, WRITE, REUSE, GAP, NEXT = "read", "write again", "write after read", "one wait before a read", "next"


def registers(text, count=1):
    m = re.search(r"\bR(\d+)\b", text)
    return {f"R{int(m[1]) + k}" for k in range(count)} if m else set()


def touched(text):
    """Name, places read, places written, and whether a guard decides."""
    reads, writes = set(), set()
    m = re.match(r"@!?(P[0-6]) (.*)", text)
    if m:
        reads.add(m[1])
        text = m[2]
    op, _, rest = text.partition(" ")
    args = [x.strip() for x in rest.split(",")] if rest else []
    words = 4 if ".128" in op else 2 if ".64" in op else 1
    wide = 2 if ".E" in op else 1
    if op.startswith("ST"):
        reads |= registers(args[0], wide) | registers(args[1], words)
    elif op.startswith("LD"):
        writes |= registers(args[0], words)
        reads |= registers(args[1], wide)
    elif "SETP" in op:
        writes |= {p for p in args[:2] if re.match(r"P[0-6]$", p)}
        for x in args[2:]:
            reads |= registers(x) | set(re.findall(r"\bP[0-6]\b", x))
    elif op.startswith("SHFL"):
        writes |= registers(args[1])
        for x in args[2:]:
            reads |= registers(x)
    elif args and not op.startswith(("BRA", "EXIT", "NOP", "SSY", "TEXDEPBAR", "BAR")):
        writes |= registers(args[0]) | ({"carry"} if args[0].endswith(".CC") else set())
        for x in args[1:]:
            reads |= registers(x) | set(re.findall(r"\bP[0-6]\b", x))
    if re.search(r"\.X\b", op):
        reads.add("carry")
    return op, reads, writes, bool(m)


def cycles(hint):
    """From an instruction to the next one. 4 issues both at once."""
    if hint == 4:
        return 0
    return hint - 0x1F if 0x20 <= hint < 0x40 else None


def kind(place):
    return "register" if place[0] == "R" else "flag"


def leaves(op):
    return op.startswith(("BRA", "BRX", "EXIT", "SSY", "TEXDEPBAR", "BAR")) or op.endswith(".S")


def floors(path):
    """(name, dependency, kind of place) -> (cycles, kernel, address before, address after)."""
    best = {}

    def note(key, value, *where):
        if key not in best or value < best[key][0]:
            best[key] = (value, *where)
    for name, code in decode.listing(path).items():
        now, steps, wrote, read = 0, [], {}, {}
        for at, text, _, hint in code:
            if hint is None:  # the filling behind the end has no control word
                break
            op, reads, writes, _ = touched(text)
            if op.startswith("LDG"):  # loads by the texture path have rules of their own, and we have none
                reads = set()
            for p in reads & wrote.keys():
                by, when, n, where = wrote[p]
                note((by, READ, kind(p)), now - when, name, where, at)
                if by.startswith("LD"):
                    note((by, GAP, kind(p)), max(steps[n:]), name, where, at)
            for p in writes & wrote.keys():
                by, when, _, where = wrote[p]
                note((by, WRITE, kind(p)), now - when, name, where, at)
            for p in writes & read.keys():
                by, when, where = read[p]
                note((by, REUSE, kind(p)), now - when, name, where, at)
            for p in writes:
                wrote[p] = (op, now, len(steps), at)
                read.pop(p, None)
            for p in reads:
                read[p] = (op, now, at)
            step = cycles(hint)
            if step is not None:
                note((op, NEXT, "any"), step, name, at, at + 8)
                if at == 8:
                    note(("the first one", NEXT, "any"), step, name, at, at + 8)
            if leaves(op) or step is None:
                wrote, read = {}, {}
            steps.append(step or 0)
            now += step or 0
    return best


LOADS = ("LD.E", "LD.E.64", "LD.E.128")


def load(path):
    """What `check` wants. A name whose dependency is rare in NVIDIA's code would show a chance number, not a limit, so:
    - a result may be written again once it could be read,
    - arithmetic takes its operands at the start, so the shortest reuse of any arithmetic counts,
    - the three widths of a load share their numbers.
    """
    seen = {}
    for line in open(path, encoding="utf-8"):
        if line[0] != "#":
            op, what, place, value, *_ = line.rstrip("\n").split("\t")
            seen[op, what, place] = int(value)
    least = dict(seen)
    for (op, what, place), value in seen.items():
        if what == WRITE and (op, READ, place) in seen:
            least[op, WRITE, place] = min(value, seen[op, READ, place])
        if what == REUSE and not op.startswith(("LD", "ST", "SHFL")):
            least[op, REUSE, place] = min(v for (o, w, q), v in seen.items()
                                          if w == REUSE and q == place and not o.startswith(("LD", "ST", "SHFL")))
        if op in LOADS:
            least[op, what, place] = min(seen[o, what, place] for o in LOADS if (o, what, place) in seen)
    return least


def path(code):
    """The instructions in the order that a launch takes, each loop twice."""
    at = {a: n for n, (a, *_) in enumerate(code)}
    out, turned, n = [], set(), 0
    while n < len(code):
        out.append(n)
        m = re.match(r"(?:@!?P\d )?BRA (0x[0-9a-f]+)$", code[n][1])
        if m and n not in turned:
            turned.add(n)
            to = int(m[1], 16)
            n = at[to + 8 if to % 64 == 0 else to]
        elif code[n][1] == "EXIT":
            return out
        else:
            n += 1
    raise SystemExit("the code runs off its end")


def check(code, least):
    """What comes too early in [(address, text, hint)], and the smallest margin for each kind of dependency."""
    wrong, margin, now, steps = [], {}, 0, []
    wrote, read = {}, {}

    def want(op, what, place, got, a, b):
        need = least.get((op, what, place))
        if op in ("BRA", "EXIT") and what == REUSE:
            need = 0  # the wait behind every branch is far longer
        if need is None and what in (WRITE, REUSE):
            # Never seen, so as long as its result takes. An exchange or a store without one stays an error.
            need = least.get((op, READ, place))
        if need is None:
            wrong.append(f"{a:#x} {op}: NVIDIA's code has nothing to compare with")
        elif got < need:
            wrong.append(f"{a:#x} {op} to {b:#x}: {what} after {got} cycles, {need} needed")
        else:
            margin[op, what, place] = min(margin.get((op, what, place), 1 << 30), got - need)
    for n in path(code):
        at, text, hint = code[n]
        op, reads, writes, guarded = touched(text)
        for p in reads:
            for by, when, k, where in wrote.get(p, []):
                want(by, READ, kind(p), now - when, where, at)
                if by.startswith("LD"):
                    want(by, GAP, kind(p), max(steps[k:]), where, at)
        for p in writes:
            for by, when, _, where in wrote.get(p, []):
                want(by, WRITE, kind(p), now - when, where, at)
            for by, when, where in read.get(p, []):
                want(by, REUSE, kind(p), now - when, where, at)
        for p in reads:
            read.setdefault(p, []).append((op, now, at))
        for p in writes:
            # What a guard may skip leaves the earlier value standing.
            wrote[p] = (wrote.get(p, []) if guarded else []) + [(op, now, len(steps), at)]
            if not guarded:
                read[p] = [x for x in read.get(p, []) if x[2] == at]
        step = cycles(hint)
        if step is None:
            raise SystemExit(f"{at:#x}: control byte {hint:#x}")
        if op in ("BRA", "EXIT"):
            want(op, NEXT, "any", step, at, at + 8)
        if n == 0:
            want("the first one", NEXT, "any", step, at, at + 8)
        steps.append(step)
        now += step
    return wrong, margin, now


if __name__ == "__main__":
    print("# Shortest distances in NVIDIA's code, in cycles. Made by waits.py from the listing of the v4c image.")
    print("# instruction\tdependency\tplace\tcycles\tkernel\tfrom\tto")
    for key, (value, name, a, b) in sorted(floors(sys.argv[1]).items()):
        print(*key, value, name, f"{a:#x}", f"{b:#x}", sep="\t")
