"""Run each packed ELF's NVIDIA listing on the CPU against the Blood scalar reference."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path("projection/verify").resolve()))
import decode
import jobs
import machine


def inputs(seed):
    # Mirror only the CLI's fixture generator, without sharing its weight decoder.
    while True:
        x = seed ^ (seed >> 12)
        x ^= (x << 25) & 0xffffffffffffffff
        x ^= x >> 27
        low, high = x & 0xffffffff, x >> 32
        upper = high * 0x4f6cdd1d + ((low * 0x4f6cdd1d) >> 32)
        seed = ((upper & 0xffffffff) << 32) | (low * 0x2545f491 & 0xffffffff)
        yield seed & 0xffffffff


def run(program, name, seed, tiles, rows):
    data = inputs(seed)
    mem = machine.Memory()
    params = []
    args = ["packed/emit", "oracle", name, str(seed)]

    def buffer(label, raw, writable=False):
        # Near a 4 GiB boundary so vector indexing has to propagate a carry.
        address = ((8 + 2 * len(mem.buffers)) << 32) - 256
        mem.add(label, address, raw, writable)
        params.extend([address & 0xffffffff, address >> 32])

    def activations(n):
        return [((next(data) & 63) - 32) / 16 for _ in range(n)]

    if name.startswith("packed2"):
        args.append(str(rows))
        buffer("q", bytes(next(data) & 255 for _ in range(rows)))
        params.extend([machine.bits(.25), machine.bits(1.5)])
        if name == "packed2_affine":
            params.extend([machine.bits(-.125), 0])
            count = 4 * rows
        else:
            buffer("x", jobs.pack([machine.bits(x) for x in activations(4 * rows)]))
            count = rows
        buffer("out", jobs.pack([jobs.FILL] * count), True)
        blocks = 1
    else:
        args.extend([str(tiles), str(rows)])
        size = jobs.WORDS[name[:3]] * (rows // 16) * tiles
        buffer("streams", jobs.pack([next(data) for _ in range(size)]))
        x = activations(16 * tiles)
        scaled = [v * 2**(64, 56, 48, 64)[i % 4] for i, v in enumerate(x)]
        affine = name.endswith("affine")
        if affine:
            scaled.extend(sum(x[i:i+128]) for i in range(0, len(x), 128))
        buffer("scratch", jobs.pack([machine.bits(v) for v in scaled]))
        if affine:
            buffer("scales", jobs.pack([machine.bits(.5 + (i % 16) / 16) for i in range(rows)]))
        buffer("out", jobs.pack([jobs.FILL] * rows), True)
        params.extend([rows // 16, tiles])
        blocks = rows // 128
    want = [int(w, 16) for w in json.loads(subprocess.check_output(args))["output_bits_hex"]]
    for block in range(blocks):
        machine.launch(program, mem, params, (block, 0))
    got = mem.words("out")
    if len(got) != len(want) or jobs.FILL in got:
        raise SystemExit(f"{name}: wrong length or unwritten result")
    for i, (actual, expected) in enumerate(zip(got, want)):
        if actual != expected:
            raise SystemExit(f"{name} {seed=} {tiles=} {rows=} at {i}: {actual:#010x} != {expected:#010x}")
    return len(got)


listings = decode.listing("out/cuobjdump")
for name in ("packed2_affine", "packed2_dot4", "fq2_partial", "fq2_affine", "fq4_partial", "fq4_affine"):
    program = machine.Program([(at, text) for at, text, _, _ in listings[name]])
    if name.startswith("packed2"):
        cases = [(seed, 1, 32) for seed in (1, 17, 319, 0xffffffff)]
    else:
        cases = [(1, 0, 128), (1, 8, 128), (17, 16, 256)]
        if name.endswith("partial"):
            cases.append((319, 1, 128))
    total = sum(run(program, name, *case) for case in cases)
    print(f"{name}: {total} FP32 outputs match scalar reference bitwise")
