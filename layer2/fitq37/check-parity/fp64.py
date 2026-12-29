"""FP64 dependencies for the wait check of ../projection/verify. The shared decoder and interpreter already support FP64.

  fp64.py LISTING... > fp64.tsv   the shortest distances in NVIDIA's code, as waits.py writes them
"""
import re
import sys

import decode
import machine
import waits

# DFMA appears in the NVIDIA listings, not in our programs.
PAIRS = machine.PAIRS | {"DFMA": {0, 1, 2, 3}}
CONVERSIONS = ("F2F.F64.F32", "F2F.F32.F64")

_touched = waits.touched


def touched(text):
    op, reads, writes, guarded = _touched(text)
    args = [x.strip() for x in re.sub(r"^@\S+ ", "", text).partition(" ")[2].split(",")]
    for k in PAIRS.get(op, ()):
        m = re.fullmatch(r"-?R(\d+)", args[k])
        if m:
            (reads if k else writes).add(f"R{int(m[1]) + 1}")
    return op, reads, writes, guarded


waits.touched = touched


def conversions(code):
    """The cycles from each conversion to the next one, in the order that `code` runs."""
    out, now, last = [], 0, None
    for text, hint in code:
        op = touched(text)[0]
        if op in CONVERSIONS:
            if last is not None:
                out.append(now - last)
            last = now
        if waits.leaves(op):
            last = None
        now += waits.cycles(hint) or 0
    return out


def load(path):
    """waits.load, but a DMUL keeps its own distance before one of its operands is written again. waits.load takes the shortest of all
    arithmetic, a single cycle. NVIDIA's two listings do that 124 times behind a DMUL and never in less than 3."""
    key = "DMUL", waits.REUSE, "register"
    rows = (line.rstrip("\n").split("\t") for line in open(path, encoding="utf-8") if line[0] != "#")
    return waits.load(path) | {key: next(int(value) for *names, value, _, _, _ in rows if tuple(names) == key)}


if __name__ == "__main__":
    kinds = ("DADD", "DMUL", *CONVERSIONS)
    best = {}
    for path in sys.argv[1:]:
        for key, (value, name, x, y) in waits.floors(path).items():
            if key[0] in kinds and (key not in best or value < best[key][0]):
                best[key] = (value, name, x, y)
    print("# Shortest distances of the FP64 forms in NVIDIA's code, in cycles. Made by fp64.py from the listings of fp64.cu.")
    print("# instruction\tdependency\tplace\tcycles\tkernel\tfrom\tto")
    for key, (value, name, x, y) in sorted(best.items()):
        print(*key, value, name, f"{x:#x}", f"{y:#x}", sep="\t")
    apart = [n for path in sys.argv[1:] for code in decode.listing(path).values()
             for n in conversions([(t, h) for _, t, _, h in code if h is not None])]
    print("conversions", "apart", "any", min(apart), "", "", "", sep="\t")
