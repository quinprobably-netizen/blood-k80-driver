"""Whether the fixed waits of a kernel are long enough, on every way through it.

GK210 issues the next instruction after the cycles in the control word, ready or not. Only what comes from memory is
tracked by the card. NVIDIA publishes no latencies, so the measure here is what its own compiler leaves between the same
two kinds of instruction (`witness`, kept in nvidia/pairs.tsv). A pair is told apart by the kind of both instructions and
by the role of the place in the second: operand, address, stored data, exchanged value, lane number, guard or carry.
"""
import re

import words

FAR = 1 << 10
ISSUE_BOTH = 4
# No way round the loop and through the code needs more. The search stops by itself when nothing changes.
ROUNDS = 100

ARITHMETIC = {"MOV", "MOV32I", "IADD", "IADD32I", "IMUL32I", "SHL", "SHR", "SHF.R", "LOP32I", "LOP", "PRMT", "FFMA", "FADD",
              "FMUL", "FMUL32I", "ICMP"}
CONVERSIONS = {"F2F.F64.F32", "F2F.F32.F64"}
LOADS = {"LD", "LD.64", "LD.128"}
STORES = {"ST", "ST.64", "ST.128"}


def family(kind):
    return "arithmetic" if kind in ARITHMETIC else "load" if kind in LOADS else "store" if kind in STORES else kind


def cycles(hint):
    """From an instruction to the next, or None for a control byte whose meaning is not settled."""
    if hint == ISSUE_BOTH:
        return 0
    return hint - 0x1F if hint is not None and 0x20 <= hint < 0x40 else None


def sort(place):
    return "register" if place[0] == "R" else "carry" if place == "CC" else "predicate"


def opposite(a, b):
    """Two guards of which only one can hold. Such a pair never depends on each other in one lane."""
    return a is not None and b is not None and a ^ b == 8


def witness(code, note):
    """Calls note(key, cycles, address of the second) for each dependency in [(address, text, word, hint)] of NVIDIA's.

    Follows straight stretches only. A form that words.py does not know stops every place that its text names, up to four
    registers from each, so it can hide a pair but never invent one.
    """
    now, wrote, read, first, last_conv = 0, {}, {}, True, None
    for at, text, word, hint in code:
        w = words.read(word, at)
        if w is None:
            for n in re.findall(r"\bR(\d+)\b", text):
                for k in range(4):
                    wrote.pop(f"R{int(n) + k}", None)
                    read.pop(f"R{int(n) + k}", None)
            for p in re.findall(r"\bP[0-6]\b", text) + ["CC"]:
                wrote.pop(p, None)
                read.pop(p, None)
        else:
            if w.kind in CONVERSIONS:
                if last_conv is not None:
                    note(("apart", "conversions", "any", "conversions", "any"), now - last_conv, at)
                last_conv = now
            for place, role in w.reads:
                if place in wrote and not opposite(wrote[place][2], w.guard):
                    kind, when, _ = wrote[place]
                    note(("read", kind, sort(place), w.kind, role), now - when, at)
            for place in w.writes:
                if place in wrote and not opposite(wrote[place][2], w.guard):
                    kind, when, _ = wrote[place]
                    note(("rewrite", kind, sort(place), w.kind, "result"), now - when, at)
                for kind, role, when, guard in read.get(place, []):
                    if not opposite(guard, w.guard):
                        note(("reuse", kind, sort(place), w.kind, role), now - when, at)
            for place in w.writes:
                wrote[place] = w.kind, now, w.guard
                read[place] = []
            for place, role in w.reads:
                read.setdefault(place, []).append((w.kind, role, now, w.guard))
        step = cycles(hint)
        if step is not None and first and w is not None:
            note(("first", w.kind, "any", "any", "any"), step, at)
        first = False
        if step is not None and w is not None and w.kind in ("BRA", "EXIT"):
            note(("after", w.kind, "any", "any", "any"), step, at)
        # What follows an instruction that may leave, or a wait that nobody can count, says nothing about distances.
        leaves = w is None and re.match(r"(@!?P\S+ )?(BRK|RET|CAL|JCAL|CONT|BRX|JMP)\b", text)
        if step is None or leaves or w is not None and (w.joins or w.kind in ("BRA", "EXIT") and w.guard is None) or re.search(r"\.S\b", text.split(" ")[0]):
            wrote, read, last_conv = {}, {}, None
        now += step or 0


def successors(code):
    """index -> [(index, extra cycles)]. A target may be the control word in front of a group."""
    index = {at: n for n, (at, _, _) in enumerate(code)}
    out = []
    for n, (at, w, _) in enumerate(code):
        after = []
        if w.kind == "BRA":
            to = w.target + 8 if w.target % 64 == 0 else w.target
            if to not in index:
                raise ValueError(f"{at:#x}: branch to {w.target:#x}, which is no instruction")
            after.append(index[to])
        if w.kind not in ("BRA", "EXIT") or w.guard is not None:
            if n + 1 == len(code):
                raise ValueError("the code runs off its end")
            after.append(n + 1)
        out.append(after)
    return out


def reached(code):
    todo, seen, ways = [0], {0}, successors(code)
    while todo:
        for n in ways[todo.pop()]:
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return seen


def distances(code):
    """The least cycles between dependent instructions over all paths, for [(address, Word, hint)].

    A state holds for every place the age of each write and read that may still matter. Where ways meet, the youngest
    age of each counts. Gives {key: (cycles, first address, second address)} with the keys of `witness`.
    """
    ways, live = successors(code), reached(code)
    states = {0: {}}
    todo = [0]
    turns = 0
    while todo:
        turns += 1
        if turns > ROUNDS * len(code):
            raise ValueError("the search for the shortest ways doesn't settle")
        n = todo.pop(0)
        at, w, hint = code[n]
        step = cycles(hint)
        if step is None:
            raise ValueError(f"{at:#x}: control byte {hint}")
        state = dict(states[n])
        for place in w.writes:
            if w.guard is None:
                for key in [k for k in state if k[1] == place]:
                    del state[key]
            state["wrote", place, at, "result"] = 0
        for place, role in w.reads:
            if place not in w.writes:
                state["read", place, at, role] = 0
        if w.kind in CONVERSIONS:
            for key in [k for k in state if k[0] == "conv"]:
                del state[key]
            state["conv", "conversions", at, "any"] = 0
        state = {k: min(FAR, age + step) for k, age in state.items()}
        for m in ways[n]:
            known = states.get(m)
            if known is None:
                states[m] = dict(state)
                todo.append(m)
                continue
            better = {k: age for k, age in state.items() if age < known.get(k, FAR + 1)}
            if better:
                known.update(better)
                if m not in todo:
                    todo.append(m)
    found = {}

    def note(key, age, first, second):
        if key not in found or age < found[key][0]:
            found[key] = age, first, second
    by_address = {at: w for at, w, _ in code}
    for n in sorted(live):
        at, w, hint = code[n]
        wanted = [(p, role, "read") for p, role in w.reads] + [(p, "result", "write") for p in w.writes]
        for (what, place, since, role), age in states[n].items():
            if what == "conv":
                if w.kind in CONVERSIONS:
                    note(("apart", "conversions", "any", "conversions", "any"), age, since, at)
                continue
            other = by_address[since]
            if opposite(other.guard, w.guard):
                continue
            for p, mine, how in wanted:
                if p != place:
                    continue
                if what == "wrote":
                    note(("read" if how == "read" else "rewrite", other.kind, sort(place), w.kind, mine), age, since, at)
                elif how == "write":
                    note(("reuse", other.kind, sort(place), w.kind, role), age, since, at)
        if n == 0:
            note(("first", w.kind, "any", "any", "any"), cycles(hint), at, at)
        if w.kind in ("BRA", "EXIT"):
            note(("after", w.kind, "any", "any", "any"), cycles(hint), at, at)
    return found
