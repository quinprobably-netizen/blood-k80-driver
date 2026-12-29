"""How often would parity take another expert, and what then? With other weights and longer texts than in parity.py.

usage: experts.py FITQ37 INDEX EMPTY_DIR SEED [RUN...]

An expert layer takes the ten best of 512. When the tenth and the eleventh are nearer to each other than rounding moves
them, two engines can take different ones, and from there on their numbers are far apart. So these four write down every
choice, and how far behind the tenth the eleventh was:

1. The original engine.
2. The same with the instructions of the kernels in parity (launch.hpp), both parts in one launch.
3. The same with the sums of the kernels and one launch for each projection (order.py).
4. The original once more, with its nearest choice made the other way.

Seed 5 is the model of published.py. This accepts nothing: exit 0 says only that it ran. Allow 2.5 GB of disk and seven
minutes for three tokens. fake/sm37_cpu.c and .h have to be beside this file, as for parity.py.
"""
import array
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python3 -I leaves it out
import order
import parity
import published
import reference

LAYERS = 28  # that have experts
TEN = "    r.resize(10);\n"
NOTE = """    static int number=0;
    const auto next=std::max_element(r.begin()+10,r.end(),[](auto x,auto y){return x.first<y.first;});
    std::ostringstream note;
    note<<"experts "<<r[9].first-next->first;
    if(number++==%d)std::swap(r[9],*next);
    for(int i=0;i<10;++i)note<<' '<<r[i].second;
    std::cerr<<note.str()+"\\n";
"""


def noting(program, other=-1):
    """The same engine, which also writes its choices to standard error. In choice `other` it takes the eleventh for the tenth."""
    out = program.parent
    text = (out / "nano.hpp").read_text()
    (out / "nano.hpp").write_text(parity.swap(text, TEN, NOTE % other + TEN))
    subprocess.run(["/usr/bin/g++", *reference.FLAGS, "-DLAYERS=40", f"-I{out}", reference.HERE / "k80_engine.cc", out / "fitq_cpu.cpp",
                    "-o", program], check=True)
    return program


def main():
    fitq37, index, work = (Path(p).resolve() for p in sys.argv[1:4])
    seed, runs = int(sys.argv[4]), sys.argv[5:] or ["5,262143", "1000"]
    assert not any(work.iterdir()), "the folder has to be empty"
    root = work / "model"
    root.mkdir()
    with mock.patch("random.Random", lambda _: Random(seed)):
        published.make(index, root, sorted({int(t) for r in runs for t in r.split(",")}))

    def run(program):
        p = subprocess.run([program, root, root / "index", *runs], capture_output=True, check=True)
        lines = [line.split() for line in p.stderr.decode().splitlines() if line.startswith("experts ")]
        return array.array("f", p.stdout), [(float(gap), set(ten)) for _, gap, *ten in lines]

    original = noting(reference.build(work / "original", published=True))
    theirs, choices = run(original)
    tokens = sum(r.count(",") + 1 for r in runs)
    assert len(choices) == LAYERS * tokens
    gaps = [gap for gap, _ in choices]
    nearest = gaps.index(min(gaps))
    # Near 0 the gaps lie evenly, so many for each unit of width.
    dense = sum(gap < 0.001 for gap in gaps) / len(gaps) / 0.001
    print(f"seed {seed}, {tokens} tokens, {len(choices)} choices of ten experts. From the tenth to the eleventh it is "
          f"{statistics.median(gaps):.2g} in the middle and {gaps[nearest]:.2g} at least, in choice {nearest}")
    engines = {
        "parity": parity.launches(original, work / "parity", fitq37, 2, full=True),
        "single launches": noting(reference.build(work / "single", published=True, projection=order.projection)),
        "the original with that choice made the other way": noting(reference.build(work / "other", published=True), nearest),
    }
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(run, engines.values()))
    for name, (ours, taken) in zip(engines, results):
        print(f"{name}, against the original engine")
        failures = published.compare(ours, theirs, index, runs)
        others = [i for i, (a, b) in enumerate(zip(choices, taken, strict=True)) if a[1] != b[1]]
        print(f"  {'outside' if failures else 'within'} the limit, with other experts in {len(others)} choices"
              + (f", the first of them {others[0]}" if others else ""))
        if name in ("parity", "single launches"):
            moves = [abs(a[0] - b[0]) for a, b in zip(choices, taken) if a[1] == b[1]]
            # A gap closes if it moves by more than its width, and in one of two directions.
            chance = dense * statistics.fmean(moves) / 2
            print(f"  the gaps moved by {statistics.fmean(moves):.2g}, at most by {max(moves):.2g}. At that rate it takes another expert "
                  f"once in {1 / chance / LAYERS:.0f} tokens")


if __name__ == "__main__":
    main()
