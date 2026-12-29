"""Times both comparisons of replay.blood, in the folder that bench_replay.sh prepares. No driver, no card and no worker.

Every kind of matrix in the published index is made once, with random weights. A token uses each matrix once and ten experts
of a layer twice, so the times of the kinds add up to those of a token.
"""
import collections
import json
import math
import os
import random
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import UNITS, WORDS, insist

# The output head has 262144 rows. A quarter of them takes a quarter of the time, as groups of 128 rows are on their own.
PART = 4


def published():
    """How many matrices of each kind a token uses, and the kind of the output head: rows, inputs, format, mask."""
    words = Path("published/layout.txt").read_text().split()
    uses, experts, head, at = collections.Counter(), collections.defaultdict(collections.Counter), None, 13
    while at < len(words):
        if words[at + 1] != "P":
            at += 5
            continue
        name, kind = words[at].split("."), (int(words[at + 2]), int(words[at + 3]), WORDS.index(int(words[at + 4])), words[at + 10] != "0")
        if name == ["lm_head"]:
            head = kind
        elif "experts" in name:
            experts[name[1], name[-1]][kind] += 1
        else:
            uses[kind] += 1
        at += 11
    for kinds in experts.values():
        for kind, n in kinds.items():
            uses[kind] += 10 * n / sum(kinds.values())
    return uses, head


def made(rows, inputs, code, masked, seed):
    """A file and its index, as the published ones store a matrix, with signs that start two bytes into a word."""
    numbers = random.Random(seed)
    base = 1 << 40
    with open("model-00001-of-00010.safetensors", "wb") as f:
        left = rows // 16 * (inputs // 16) * WORDS[code] * 4
        while left:
            n = min(left, 1 << 24)
            f.write(numbers.randbytes(n))
            left -= n
        places = [f.tell()]
        f.write(struct.pack(f"<{rows}f", *(numbers.uniform(0.5, 1.5) / math.sqrt(inputs) for _ in range(rows))) + b"XX")
        places.append(f.tell())
        f.write(numbers.randbytes(inputs // 8))
        places.append(f.tell())
        f.write(numbers.randbytes(rows // 8))
        if masked:
            places.append(f.tell())
            f.write(bytes(numbers.random() > 0.1 for _ in range(rows)))
        size = f.tell()
    at = " ".join(str(base + p) for p in places) + ("" if masked else " 0")
    Path("index").write_text(f"nano1 1 0 {size}" + " 0" * 9 + f"\nmatrix P {rows} {inputs} {WORDS[code]} {UNITS[code]} {base} {at}\n")


def timed(turns, rows=(), threads=None):
    env = {**os.environ, **({"BLOOD_THREADS": str(threads)} if threads else {})}
    r = subprocess.run(["./replay-bench", "index", ".", "matrix", turns, *map(str, rows)], capture_output=True, text=True, env=env, timeout=1800)
    insist(r.returncode == 0, turns, rows, threads, r.stderr)
    said = json.loads(r.stdout)
    insist(said["row"] == (min(rows) if rows else None) and threads in (None, said["threads"]), rows, threads, said)
    return said["threads"], [n / 1e9 for n in said["ns"]]


def worked():
    """The time, and the seconds that all processors have worked by then: for other programs and for this benchmark."""
    ticks = [int(n) for n in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:9]]
    used = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    own = sum(u.ru_utime + u.ru_stime for u in used)
    return time.monotonic(), (sum(ticks) - ticks[3] - ticks[4]) / os.sysconf("SC_CLK_TCK") - own, own


def main():
    uses, head = published()
    start = worked()
    kinds = sorted(uses, key=lambda k: (k[0] * k[1], k))
    seconds, sizes, scale = {}, collections.defaultdict(lambda: [0, 0.0, 0.0]), {}
    few = {}
    for i, kind in enumerate([*kinds, head]):
        rows = kind[0] // PART if kind == head else kind[0]
        made(rows, *kind[1:], seed=2000 + i)
        wrong = random.Random(i).sample(range(rows), 3)
        turns = "sw" if i % 2 else "ws"
        width, times = timed(turns, wrong)
        seconds[kind] = [t * kind[0] / rows for _, t in sorted(zip(turns, times))]
        # One matrix of each size also with fewer threads.
        if kind == head or kind[:2] not in few:
            few[kind[:2]] = kind
            scale[kind] = {n: timed("w", threads=n)[1][0] * kind[0] / rows for n in (1, 2, 4, 6, 8, width) if n <= width}
        if kind != head:
            size = sizes[kind[:2]]
            size[0] += uses[kind]
            for n in (0, 1):
                size[1 + n] += uses[kind] * seconds[kind][n]
    print(f"both comparisons accept the same bytes and name the same first of three wrong rows, for {len(seconds)} of {len(seconds)} kinds of matrices")
    print(f"{width} threads. Seconds a token by the size of the matrix, then their times one after the other and side by side:")
    for (rows, inputs), (n, one, all_) in sorted(sizes.items(), key=lambda s: -s[1][1]):
        print(f"  {rows:6} x {inputs:5}  {n:4.0f} projections  {one:7.2f}  {all_:6.2f}  {one / all_:5.2f} times")
    token = [sum(uses[k] * seconds[k][n] for k in kinds) for n in (0, 1)]
    weights = sum(uses[k] * k[0] * k[1] for k in kinds)
    print(f"a token: {token[0]:.1f} s one after the other, {token[1]:.1f} s side by side, {token[0] / token[1]:.2f} times. {token[0] * 1e9 / weights:.0f} and {token[1] * 1e9 / weights:.1f} ns a weight")
    print(f"the output head, from {head[0] // PART} of its {head[0]} rows: {seconds[head][0]:.1f} s and {seconds[head][1]:.1f} s, {seconds[head][0] / seconds[head][1]:.2f} times")
    share = collections.Counter()
    for kind in kinds:
        share[few[kind[:2]]] += uses[kind] * kind[0] * kind[1] / (few[kind[:2]][0] * few[kind[:2]][1])
    print("a token by threads, from one matrix of each size:", ", ".join(f"{n}: {sum(share[k] * scale[k][n] for k in share):.1f} s" for n in scale[head]))
    took, others, own = (b - a for a, b in zip(start, worked()))
    print(f"in these {took:.0f} s the benchmark kept {own / took:.1f} of {os.cpu_count()} processors busy, and other programs {others / took:.1f}")


if __name__ == "__main__":
    main()
