"""The acceptance of parity: 40 layers at the published size against the K80 engine's CPU code as it is.

usage: parity.py DECODE FITQ37 CONFIG INDEX EMPTY_DIR [RUN...]

published.py asks the same of `trace`, where each projection is one launch, and it misses the limit (published.log).
In parity a projection is two launches of the same kernels, on two parts of its input, and the host adds them up. This
computes it twice:

1. In the C++ decoder, with every packed projection from the instructions that go to the card (launch.hpp), one part a
   launch and then both in one. FITQ37 is the compiler that writes them.
2. In `decode parity`. Its projector is the CPU reference that the worker compares every launch with.

Model, tokens, comparison and limit are those of published.py. Exit 0 only if every array of each is closer than 0.0001 to
the unchanged engine, the best token after each run is the same, and all three traces are the same bytes. The files of the
engine must have the digests in reference/SHA256SUMS. fake/sm37_cpu.c and .h have to be beside this file, where parity.sh
puts them.

One control has no say in that: the engine itself after a change in the last bit of a single number. It shows how far apart
two runs end up here that are not the same bits.
Allow 2.5 GB of disk. `decode parity` takes about 50 minutes, and all the rest a few.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import check_compat
import compat
import published
import reference

HOST = """            V scratch(fitq_scratch_bytes(m.cols,1)/4);
            require(!fitq_cpu_input(m.input,x.data(),scratch.data(),m.cols,1),"CPU input");
            auto jobs=std::min(pool.size(),m.rows/128);
            pool.for_each(jobs,[&](int j){
                project_stored(m.raw,size_t(m.rows)/16*m.words*4,m.words,m.scale,m.output,m.mask,y.data(),scratch.data(),
                               m.cols,128*((m.rows/128)*j/jobs),128*((m.rows/128)*(j+1)/jobs));
            });
"""


def swap(text, old, new):
    assert text.count(old) == 1, f"the engine has changed at {old!r}"
    return text.replace(old, new)


def launches(engine, out, fitq37, vectors, full):
    """The C++ decoder of `engine` with its packed projections from launches of so many vectors. Nothing else is changed."""
    out.mkdir()
    for name in reference.SIZES:
        text = (engine.parent / name).read_text()
        if name == "weights.hpp":
            text = swap(text, HOST, "            launch::project(pool,m,x,y);\n")
            text = swap(text, "struct Job {", '#include "launch.hpp"\nstruct Job {')
        (out / name).write_text(text)
    names = ["all"] if vectors == 1 else subprocess.run([fitq37, "pairs"], capture_output=True, check=True, text=True).stdout.split()
    image = out / "image.cubin"
    image.write_bytes(subprocess.run([fitq37, "cubin", *names], capture_output=True, check=True).stdout)
    print(f"  {compat.digest(image)}  image for {vectors} a launch")
    # An FMA of the interpreter is one that the code asks for, so the compiler must not make any.
    here = reference.HERE
    subprocess.run(["/usr/bin/clang", "-O2", "-ffp-contract=off", "-c", here / "sm37_cpu.c", "-o", out / "sm37_cpu.o"], check=True)
    subprocess.run(
        ["/usr/bin/g++", *reference.FLAGS, *(["-DLAYERS=40"] if full else []), f'-DIMAGE="{image}"', f"-DVECTORS={vectors}", f"-I{out}",
         f"-I{here}", here / "k80_engine.cc", out / "fitq_cpu.cpp", out / "sm37_cpu.o", "-o", out / "launches"], check=True)
    return out / "launches"


def one_bit(source):
    """The first number that the first projection gives is the next FP32 number."""
    source = swap(source, "#include <cstring>", "#include <cstring>\n#include <cmath>")
    return swap(source, "                float *out = y + size_t(t0 + t) * n_out + n0;", """                static bool once = false;
                if (!once) once = true, v[0] = std::nextafter(v[0], INFINITY);
                float *out = y + size_t(t0 + t) * n_out + n0;""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("program", "fitq37", "config", "index", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    program, fitq37, config, index, work = (p.resolve() for p in (args.program, args.fitq37, args.config, args.index, args.work))
    runs = args.runs or ["5,262143", "1000"]
    assert not any(work.iterdir()), "the folder has to be empty"
    assert published.NEAR == 1e-4, "the limit has changed"
    sources = reference.HERE / "reference"
    for line in (sources / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        assert compat.digest(sources / name) == expected, f"{name} is not the original"
    engine = reference.build(work / "engine", published=True)
    for name in reference.SIZES:
        assert (work / "engine" / name).read_bytes() == (sources / name).read_bytes(), f"{name} was changed for the build"
    root = work / "model"
    root.mkdir()
    published.make(index, root, sorted({int(t) for r in runs for t in r.split(",")}))
    print(check_compat.toolchain())
    for name, path in (("program", program), ("config", config), ("layout", index), ("index of the synthetic model", root / "index")):
        print(f"  {compat.digest(path)}  {name}")
    print(subprocess.run([program, "check", config, root / "index"], capture_output=True, check=True, text=True).stdout.splitlines()[0])
    theirs = compat.trace([engine, root, root / "index", *runs], work / "original.bin")

    def near(ours, name):
        """What published.compare says about it, and what it finds too far away."""
        print(f"{name} against the original engine")
        return published.compare(ours, theirs, index, runs)

    changed = reference.build(work / "one-bit", published=True, projection=one_bit)
    near(compat.trace([changed, root, root / "index", *runs], work / "one-bit.bin"), "Control only, that engine after a change in one bit")

    def accept(ours, name):
        failures = near(ours, name)
        if failures:
            raise AssertionError(f"{name} against original C++: " + ", ".join(failures))

    traces = []
    for vectors, name in ((1, "one launch a part"), (2, "one launch for both parts")):
        exe = launches(engine, work / f"launches-{vectors}", fitq37, vectors, full=True)
        traces.append(compat.trace([exe, root, root / "index", *runs], work / f"launches-{vectors}.bin"))
        accept(traces[-1], f"The kernels' instructions, {name},")
    assert traces[0].tobytes() == traces[1].tobytes(), "one and two vectors a launch give other numbers"
    ours = compat.trace([program, "parity", config, root / "index", root, *runs], work / "parity.bin")
    accept(ours, "Blood")
    assert ours.tobytes() == traces[0].tobytes(), "Blood and the instructions give other numbers"
    print("  the same bytes from the instructions, one or two vectors a launch, and from Blood: yes")
    print("PASS: the original comparison at the published size, for parity")


if __name__ == "__main__":
    main()
