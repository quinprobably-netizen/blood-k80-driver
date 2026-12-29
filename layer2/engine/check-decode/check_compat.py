"""Compares `decode compat` with the K80 engine's CPU code on the small models of check.py, byte for byte.

usage: check_compat.py DECODE EMPTY_DIR

check.py allows `trace` a distance, because the kernels add up in another order than that code. `compat` has its order, its
fused steps and its exp, so a single wrong rounding shows here. It is the engine that this host compiles, and another
compiler or math library may round differently: compat.log names those that `compat` was written for.

The bytes of `trace` are fixed below. They are those of the program before it had `compat`, and the reference of the
kernels must not move with it.
"""
import array
import hashlib
import math
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import check
import oracle
import reference

LONG = [(37 * i + 5) % 256 for i in range(check.CONTEXT)]
# Seed, words of a tile of each format, runs, then SHA-256 of `trace` for these runs and for a full context.
MODELS = [
    (7, tuple(oracle.FORMATS), ["5,9,200", "7", "7,31,99,250,0,128", "1", "2", "3"],
     "d0092ebb16c7598aa65c687bc8cb48cd739ee801ef375b8b566242147c6e89e4", "7fb269009c6dc7fb8eb16b8be53b1e9aaa9af9d89facfbb995477972b17fb334"),
    (1, (16, 32, 48), ["5", "9", "200,7,7,31", "99,250,0,128"],
     "17da1add29698259f9bc4aafac0ce6a9e8a1befb1b8e80a7a38a2c649d42a43b", "c8448d76ec39c1cb23333aad490bd4c4e31fbf775e88f4ac03cde2fb72c8e2a2"),
    (23, (12, 14, 20, 36, 40, 44), ["250,250,250,250", "1,2,3,4,5,6,7,8", "9", "250"],
     "3e0787889fb479e5d15e15e7b19da0d7a7d7c43be7ae439deeda19a3525711f3", "e671f0c27f36cf095adcd17ca5e63fe1fd381ff1dde58c9a107b9fa3dc02e0e5"),
]

# With this scale for this row of the last matrix, seed 7 and token 5, (sum * unit) * scale rounds to another FP32 number
# than (sum * scale) * unit and sum * (unit * scale) do. Nothing above shows that order. It is the only such pair among 768
# sums with 8,388,608 scales each. SCORE is what the original order gives.
TOKEN, ROW, SCALE, SCORE = "5", 101, 0x3e73632c, 0x3e7fe10d


def toolchain():
    """What decides the last bits of the engine."""
    first = lambda *command: subprocess.run(command, capture_output=True, check=True, text=True).stdout.splitlines()[0]
    return f"{first('/usr/bin/g++', '--version')}, {first('/usr/bin/ldd', '--version')}"


def distance(got, want):
    """That of the oracle, which divides by the length of `want`. Only zeros are close to a `want` of zeros."""
    if any(want):
        return oracle.distance(got, want)
    return math.inf if any(got) else 0.0


def same_bytes(name, got, want):
    if got == want:
        return
    assert len(got) == len(want), f"{name}: {len(got)} bytes and not {len(want)}"
    # By their bits. As numbers, 0 and -0 are equal and a NaN is not equal to itself.
    a, b = array.array("I", got), array.array("I", want)
    other = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    far = distance(array.array("f", got), array.array("f", want))
    raise AssertionError(f"{name}: {len(other)} of {len(b)} numbers differ, the first is number {other[0]}. "
                         f"The distance is {far:.1e}. This host has {toolchain()}")


def check_same_bytes():
    """What same_bytes says where numbers and their bits disagree."""
    for got, want, expected in (
        ([-0.0], [0.0], "1 of 1 numbers differ, the first is number 0. The distance is 0.0e+00."),
        ([1.0, -0.0], [1.0, 0.0], "1 of 2 numbers differ, the first is number 1. The distance is 0.0e+00."),
        ([1e-9], [0.0], "1 of 1 numbers differ, the first is number 0. The distance is inf."),
        ([math.nan, 1.0], [math.nan, 2.0], "1 of 2 numbers differ, the first is number 1. The distance is inf."),
        ([1.0], [1.0, 2.0], "4 bytes and not 8"),
    ):
        got, want = (array.array("f", v).tobytes() for v in (got, want))
        same_bytes("the same", want, want)
        try:
            same_bytes("others", got, want)
            said = "nothing"
        except AssertionError as e:
            said = str(e)
        assert expected in said, f"same_bytes says {said!r} and not {expected!r}"
    print("a zero of the other sign is found and named, also among nothing but zeros")


def leave_one_row(index, root):
    """ROW alone in the first 128 rows of the last matrix. All 128 scores are then the same number up to the sign."""
    line = next(line.split() for line in index.read_text().splitlines() if line.startswith("lm_head "))
    file, at = divmod(int(line[7]), 1 << 40)
    path = root / f"model-{file:05}-of-00010.safetensors"
    data = bytearray(path.read_bytes())
    struct.pack_into("<128I", data, at, *(SCALE if r == ROW else 0 for r in range(128)))
    path.write_bytes(data)


def main():
    program, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    assert not any(work.iterdir()), "the folder has to be empty"
    check_same_bytes()
    engine = reference.build(work / "engine")
    text = [",".join(map(str, LONG[:70])), ",".join(map(str, LONG[70:79])), str(LONG[79])]
    for seed, formats, runs, short_digest, long_digest in MODELS:
        files = check.model(program, work / str(seed), seed, formats)
        for some, digest in ((runs, short_digest), (text, long_digest)):
            name = f"seed {seed}, {sum(r.count(',') + 1 for r in some)} tokens in {len(some)} runs"
            theirs = subprocess.run([engine, files[2], files[1], *some], capture_output=True, check=True).stdout
            ours = check.decode(program, "compat", *files, *some)
            same_bytes(name, ours, theirs)
            native = check.decode(program, "trace", *files, *some)
            assert hashlib.sha256(native).hexdigest() == digest, f"{name}: the bytes of trace have changed"
            assert native != ours, f"{name}: compat and trace agree, so this shows nothing"
            print(f"{name}: compat has the {len(ours)} bytes of the K80 engine, trace has its own")
    config, index, root = check.model(program, work / "one row", MODELS[0][0], MODELS[0][1])
    leave_one_row(index, root)
    theirs = subprocess.run([engine, root, index, TOKEN], capture_output=True, check=True).stdout
    assert {x & 0x7fffffff for x in array.array("I", theirs)[:128]} == {SCORE}, "this model no longer shows the order of the factors"
    same_bytes("one row of the last matrix", check.decode(program, "compat", config, index, root, TOKEN), theirs)
    print("one row of the last matrix: compat multiplies the FP64 sum in the order of the K80 engine")
    check.decode(program, "compat", *files, status=2)
    check.decode(program, "compat", *files, "5,256", status=2)
    check.decode(program, "compat", *files, "5", "5,,6", status=2)
    check.decode(program, "compat", *files, ",".join(["1"] * (check.CONTEXT + 1)), status=2)
    print(f"compat refuses 4 calls with exit 2 and nothing on standard output\n{toolchain()}")


if __name__ == "__main__":
    main()
