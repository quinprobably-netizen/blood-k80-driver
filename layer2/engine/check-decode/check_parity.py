"""Compares `decode parity` with the instructions of the kernels on the small models of check_compat.py, byte for byte.

usage: check_parity.py DECODE FITQ37 EMPTY_DIR

parity.py asks for the limit at the published size, which takes an hour. This asks in a minute or two whether `decode
parity` is what a worker gets from the card: its projector is the CPU reference of the kernels, and launch.hpp has the
kernels themselves, with the rest of the decoder from the K80 engine. A wrong bit in the host's part shows here too, as the
two share no code. fake/sm37_cpu.c and .h have to be beside this file.
"""
import array
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import check
import check_compat
import parity
import reference


def main():
    program, fitq37, work = (Path(p).resolve() for p in sys.argv[1:4])
    assert not any(work.iterdir()), "the folder has to be empty"
    engine = reference.build(work / "engine")
    cards = [parity.launches(engine, work / f"launches-{n}", fitq37, n, full=False) for n in (1, 2)]
    long = check_compat.LONG
    text = [",".join(map(str, long[:70])), ",".join(map(str, long[70:79])), str(long[79])]
    for seed, formats, runs, *_ in check_compat.MODELS:
        files = check.model(program, work / str(seed), seed, formats)
        # The first model has all nine formats. One full context is enough.
        for some in (runs, text) if seed == check_compat.MODELS[0][0] else (runs,):
            name = f"seed {seed}, {sum(r.count(',') + 1 for r in some)} tokens in {len(some)} runs"
            ours, native = (check.decode(program, how, *files, *some) for how in ("parity", "trace"))
            for vectors, card in enumerate(cards, 1):
                p = subprocess.run([card, files[2], files[1], *some], capture_output=True, check=True)
                check_compat.same_bytes(f"{name}, {vectors} a launch", ours, p.stdout)
                print(p.stderr.decode().splitlines()[-1])
            theirs = subprocess.run([engine, files[2], files[1], *some], capture_output=True, check=True).stdout
            near, far = (check_compat.distance(array.array("f", x), array.array("f", theirs)) for x in (ours, native))
            assert near < far, f"{name}: parity is {near:.1e} from the K80 engine and trace only {far:.1e}"
            print(f"{name}: the kernels' code and Blood give the same {len(ours)} bytes, {near:.1e} from the K80 engine. trace is {far:.1e} from it")
    check.decode(program, "parity", *files, status=2)
    check.decode(program, "parity", *files, "5,256", status=2)
    check.decode(program, "parity", *files, "5", "5,,6", status=2)
    check.decode(program, "parity", *files, ",".join(["1"] * (check.CONTEXT + 1)), status=2)
    print("parity refuses 4 calls with exit 2 and nothing on standard output")


if __name__ == "__main__":
    main()
