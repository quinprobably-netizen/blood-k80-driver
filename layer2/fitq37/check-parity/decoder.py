"""The original engine over the kernels, byte for byte against itself. In the private copy that check.sh makes, next to the files of
../../engine/check-decode.

usage: decoder.py IMAGE FAKE EMPTY_DIR DECODE             the small models of check_compat.py: four layers, all formats, up to 80 tokens
       decoder.py IMAGE FAKE EMPTY_DIR --published INDEX   the model of published.py: 40 layers in the shapes of the published index

Both programs are the unchanged engine, with its decoder and its host arithmetic. One projects with its own CPU code. The other one hands
every projection to decoder.cc, which runs the kernels in IMAGE. The kernels of today go the same way, to show that a difference would
be seen. The weights are random.
"""
import array
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import check
import check_compat
import published
import reference

FAMILIES = (("fitq_compat", 1), ("fitq_compat", 2), ("fitq", 1))


def programs(work, fake, size):
    """The engine as it is, and the one over the kernels."""
    theirs = reference.build(work / "engine", published=size)
    interpreter, ours = work / "sm37_cpu.o", work / "decoder"
    subprocess.run(["clang", "-c", "-O2", "-ffp-contract=off", fake / "sm37_cpu.c", "-o", interpreter], check=True)
    subprocess.run(["/usr/bin/g++", *reference.FLAGS, "-Wall", "-Wextra", "-Werror", f"-I{fake}", "-isystem", work / "engine",
                    Path(__file__).with_name("decoder.cc"), work / "engine/fitq_cpu.cpp", interpreter, "-o", ours], check=True)
    return theirs, ours


def trace(*command):
    r = subprocess.run([str(c) for c in command], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout, r.stderr.decode()


def small(theirs, ours, image, work, program):
    long = [",".join(map(str, check_compat.LONG[a:b])) for a, b in ((0, 70), (70, 79), (79, 80))]
    words = 0
    for seed, formats, runs, *_ in check_compat.MODELS:
        config, index, root = check.model(program, work / str(seed), seed, formats)
        for some in runs, long:
            want, _ = trace(theirs, root, index, *some)
            words += len(want) // 4
            for family, vectors in FAMILIES:
                got, said = trace(ours, image, family, vectors, root, index, *some)
                name = f"seed {seed}, {sum(r.count(',') + 1 for r in some)} tokens, {family} for {vectors}"
                if family == "fitq_compat":
                    check_compat.same_bytes(name, got, want)
                    print(f"{name}: the same {len(want) // 4} words. {said}")
                else:
                    a, b = array.array("I", got), array.array("I", want)
                    other, far = sum(x != y for x, y in zip(a, b)), check_compat.distance(array.array("f", got), array.array("f", want))
                    assert other, f"{name}: no difference, so this shows nothing"
                    print(f"{name}: {other} words differ, relative L2 {far:.1e}")
    print(f"with the kernels of this folder the engine writes its own bytes, {words} words for one vector and as many for two")


def large(theirs, ours, image, work, layout):
    """Runs, model and limit are those of published.py."""
    runs = ["5,262143", "1000"]
    (work / "model").mkdir()
    published.make(layout, work / "model", sorted({int(t) for r in runs for t in r.split(",")}))
    model = work / "model", work / "model/index", *runs
    with ThreadPoolExecutor() as pool:  # each one runs on a single thread
        original = pool.submit(trace, theirs, *model)
        over = {family: pool.submit(trace, ours, image, *family, *model) for family in FAMILIES}
    want, _ = original.result()
    print(f"the original engine: {len(want)} bytes, SHA-256 {hashlib.sha256(want).hexdigest()}")
    for (family, vectors), running in over.items():
        got, said = running.result()
        print(f"{family} for {vectors}: SHA-256 {hashlib.sha256(got).hexdigest()}. {said}", flush=True)
        if family == "fitq_compat":
            check_compat.same_bytes(family, got, want)
        else:
            assert got != want, "no difference, so this shows nothing"
            published.compare(array.array("f", got), array.array("f", want), layout, runs)
    print("with the kernels of this folder the engine writes its own bytes at the published size")


def main():
    image, fake, work, *rest = sys.argv[1:]
    image, fake, work = (Path(p).resolve() for p in (image, fake, work))
    assert not any(work.iterdir()), "the folder has to be empty"
    size = rest[0] == "--published"
    (large if size else small)(*programs(work, fake, size), image, work, Path(rest[-1]).resolve())


if __name__ == "__main__":
    main()
