"""GEM bytes and objects of the worker with every expert present, on each die.

    python3 footprint.py INDEX             what must be there at least, by arithmetic
    python3 footprint.py INDEX PROGRAM     the same through the real resident.Bank, with resident_index as PROGRAM
    python3 footprint.py --video CONFIG INDEX   estimate paired prefill with CPU mappings and with staged copies

INDEX is a nano1 index that 'fitq-decode check CONFIG INDEX' accepts. No weight files. 'check-resident/check.sh --index INDEX'
builds the program and runs both in the box. Ends with status 1 if the bank does not do what the arithmetic says.
"""
from collections import Counter
from hashlib import sha256
from math import gcd
from pathlib import Path
from random import Random
import argparse
import json
import re
import subprocess
import sys

PAGE = 4096
BUDGET = 11 << 30
STACK = 13 * 131072
MIB = 1 << 20
VIDEO_PAGE = 128 << 10
# The worker leaves room for the driver in both address spaces.
VIDEO_RESERVE = 64 * MIB
BAR_RESERVE = 16 * MIB
SYSTEM_BUDGET = 512 * MIB
# A0B5 commands and completion word, then separate readback and upload areas.
COPY_STAGE = PAGE + 2 * MIB
SAID = re.compile(r"weights (\d+) of (\d+) B in (\d+) GEMs, (\d+) other GEMs of (\d+) B, left (\d+) B, kernel agrees true, after close 0 B"
                  r" \| made (\d+) stored (\d+) wrong 0, open 0 mapped 0 after closing \| peak (\d+) KiB")


def rounded(n):
    return (n + PAGE - 1) // PAGE * PAGE


def video_bytes(n):
    return (n + VIDEO_PAGE - 1) // VIDEO_PAGE * VIDEO_PAGE


def stream_blocks(matrices):
    """Same-size role-0 views share one GEM. Round the GEM, not every view."""
    strides = Counter(rounded(size) for m in matrices for role, size in m if role == 0)
    for stride, count in strides.items():
        # End full blocks on a video page whenever a complete group fits.
        group = VIDEO_PAGE // gcd(stride, VIDEO_PAGE)
        limit = max(1, 32 * MIB // stride)
        if limit >= group:
            limit -= limit % group
        while count:
            take = min(count, limit)
            yield video_bytes(take * stride)
            count -= take


def paired_growth(dies, rows, inputs):
    """Both dies use the largest slab on either die and keep the old buffers until close."""
    slab = max(n // 4 for matrices in dies for m in matrices for role, n in m if role == 1)
    before = (inputs, rows + 128, inputs + 128)
    after = (2 * inputs, 2 * slab + 128, 2 * (inputs + 128))
    return 2 * sum(rounded(4 * b) for a, b in zip(before, after, strict=True) if b * 4 > rounded(4 * a))


def video_estimate(config, index, dies, rows, inputs):
    """Capacity calculation only. Neither a free-memory reading nor a grant to run."""
    text = json.loads(config.read_bytes())["text_config"]
    context = min(text["max_position_embeddings"], 17920)
    attention = sum(line.split()[0].endswith(".indexer_wk.weight") for line in index.splitlines()[1:])
    widths = [text["head_dim"], text["head_dim"]]
    picks = 0
    if context > text["dsa_topk"]:
        widths.append(text["dsa_head_dim"])
        picks = 2 * rounded(4 * (text["dsa_topk"] * text["head_dim"] + 128))
    history = attention * sum(video_bytes(4 * context * width) for width in widths)
    print(f"full K/V and index on die 0: {history} B for {attention} layers and {context} tokens")
    print(f"gathered keys and values on die 0: {picks} B in system memory")
    growth = paired_growth(dies, rows, inputs)
    for die, matrices in enumerate(dies):
        blocks = list(stream_blocks(matrices))
        cache = history if die == 0 else 0
        video = sum(blocks) + STACK + cache
        # gf100_mem_map reserves a BAR1 range for the whole CPU-visible
        # GEM, even if we touch only one chunk. The stack has no CPU view.
        visible = max(cache, max(blocks, default=0))
        aperture = visible + BAR_RESERVE if visible else 0
        tables = sum(rounded(n) for m in matrices for role, n in m if role != 0)
        fixed = sum(rounded(n) for _, buffers in workspaces(die, rows, inputs) for place, n in buffers if place == "system")
        system = tables + fixed + growth + (picks if die == 0 else 0)
        print(f"die {die}: streams {sum(blocks)} B in {len(blocks)} GEMs, total video {video} B, "
              f"{BUDGET - video} B left under 11 GiB")
        print(f"die {die}: tables {tables} B, total system {system} B, {SYSTEM_BUDGET - system} B left under 512 MiB")
        print(f"die {die}: with CPU mappings, largest CPU-visible video buffer {visible} B, minimum BAR1 {aperture} B, "
              f"minimum free video {video + VIDEO_RESERVE} B including reserves")
        staged = system + COPY_STAGE
        print(f"die {die}: with copy engine, {COPY_STAGE} B staging, total system {staged} B, "
              f"{SYSTEM_BUDGET - staged} B left under 512 MiB, no worker BAR1 mapping")
    print("Estimate only. Actual driver costs, other users and the host cache are unknown. The driver may evict objects.")


def read(index):
    """For each die, the weights of each matrix as (role, bytes). Also the largest rows and inputs."""
    head, *lines = index.decode("utf8").splitlines()
    tag, count, *files = head.split()
    if tag != "nano1" or len(files) != 11 or int(count) != len(lines):
        raise ValueError("expected a checked nano1 index")
    dies = [[], []]
    max_rows = max_inputs = 0
    for line in lines:
        _, kind, rows, inputs, *args = line.split()
        if kind != "P":
            continue
        r, n, words, mask = int(rows), int(inputs), int(args[0]), int(args[-1])
        if r <= 0 or n <= 0 or r % 128 or n % 128:
            raise ValueError(line)
        max_rows = max(max_rows, r)
        max_inputs = max(max_inputs, n)
        # Native.call partitions whole groups of 128; signs for x go to both.
        split = max(128, r // 256 * 128)
        for matrices, h in zip(dies, (split, r - split), strict=True):
            if h:
                sizes = [h // 16 * (n // 16) * words * 4, h*4, n//8, h//8] + ([h] if mask else [])
                matrices.append(list(enumerate(sizes)))
    if not dies[0]:
        raise ValueError("no packed matrices")
    return dies, max_rows, max_inputs


def workspaces(die, max_rows, max_inputs):
    """What is there beside the weights: name, then (place, bytes) of each buffer."""
    # Board.open slots 5..18, including the 13-unit call stack.
    first = [4*max_inputs, 4*(max_rows+128), 4*(max_inputs+128),
             131072, 512, 256, 131072, 512, 256, STACK, 408, 408, 16, 16]
    yield "workspace", [("video" if n == STACK else "system", n) for n in first]
    # Planned: the next launch is made ready while one runs. Both use the same stack.
    yield "second workspace", [("system", n) for n in first if n != STACK]
    if die == 0:
        yield "math buffers A, B, Y", [("system", n) for n in (MIB, 131072, MIB + 512)]


def orders(matrices):
    """Names and orders of loading. The bank must need the same for all of them."""
    flat = [w for m in matrices for w in m]
    yield "index order", flat
    yield "reversed", flat[::-1]
    yield "largest first", sorted(flat, key=lambda w: -w[1])
    yield "one role after the other", sorted(flat, key=lambda w: w[0])
    for seed in range(3):
        some = matrices[:]
        Random(seed).shuffle(some)
        yield f"matrices shuffled, seed {seed}", [w for m in some for w in m]
    Random(3).shuffle(flat)
    yield "weights shuffled, seed 3", flat


def run(program, mode, beside, weights):
    """Everything but the weights first, as Board.open does."""
    text = "".join(f"{a} {b}\n" for a, b in beside + weights)
    p = subprocess.run([program, mode, str(BUDGET)], input=text, capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout.strip() + p.stderr.strip()


def measure(program, mode, beside, weights, name):
    """GEMs for the weights, and what is left. The bytes have to be the arithmetic's."""
    code, said = run(program, mode, beside, weights)
    m = SAID.fullmatch(said)
    want = sum(rounded(n) for _, n in weights)
    besides = sum(rounded(n) for _, n in beside)
    if code or not m or [int(m[i]) for i in (1, 2, 4, 5, 6)] != [len(weights), want, len(beside), besides, BUDGET - want - besides]:
        sys.exit(f"FAILED: {mode}, {name}: status {code}, {said}")
    if int(m[8]) != (want if mode == "load" else 0):
        sys.exit(f"FAILED: {mode}, {name}: {m[8]} bytes stored, not {want}")
    return int(m[3]), int(m[6]), int(m[9])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, metavar="CONFIG")
    parser.add_argument("index", type=Path)
    parser.add_argument("program", nargs="?")
    args = parser.parse_args()
    index = args.index.read_bytes()
    program = args.program
    if args.video and program:
        parser.error("the resident_index program checks the default layout only")
    dies, max_rows, max_inputs = read(index)
    print(f"index SHA256 {sha256(index).hexdigest()}")
    print(f"{len(dies[0])} packed matrices, largest dimensions {max_rows} rows and {max_inputs} inputs")
    if args.video:
        video_estimate(args.video, index.decode("utf8"), dies, max_rows, max_inputs)
        return
    print(f"budget {BUDGET} B a die, {PAGE}-byte pages")
    for die, matrices in enumerate(dies):
        flat = [w for m in matrices for w in m]
        size = sum(rounded(n) for _, n in flat)
        print(f"\ndie {die}: {len(flat)} weights, {sum(n for _, n in flat)} B, in whole pages {size} B")
        left = BUDGET - size
        beside = []
        for name, buffers in workspaces(die, max_rows, max_inputs):
            more = sum(rounded(n) for _, n in buffers)
            left -= more
            beside += buffers
            print(f"die {die}: {name} {more} B in {len(buffers)} objects, at most {left} B left")
        if not program:
            continue
        gems, rest, peak = measure(program, "alone", beside, flat, "index order")
        print(f"die {die}: a GEM for each weight: {gems} GEMs, {rest} B left, process at most {peak} KiB")
        for name, weights in orders(matrices):
            gems, rest, peak = measure(program, "place", beside, weights, name)
            print(f"die {die}: pooled, {name}: {gems} GEMs, {rest} B left, process at most {peak} KiB")
        gems, rest, _ = measure(program, "load", beside, flat, "index order")
        print(f"die {die}: pooled, every byte stored and read back, index order: {gems} GEMs, {rest} B left")
        code, said = run(program, "untold", beside, flat)
        print(f"die {die}: pooled without expect_weight, status {code}: {said}")
    print("\nExcludes host allocations, driver overhead and the decoder cache. The kernel is simulated: its rounding is 4096 bytes for "
          "system memory and 128 KiB for the stack.")


if __name__ == "__main__":
    main()
