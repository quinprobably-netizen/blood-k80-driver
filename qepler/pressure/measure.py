"""Longer runs behind the numbers of README.md, in the folder that check.sh prepares.

    measure.py --cost      counts and times what the replay adds to the real program, a matrix of each format at a time, as it
                           is and with legacy.patch
    measure.py --routes    runs the current scalar decoder over the 40-layer synthetic model, and compares its trace with
                           the one on record and its stages with routes.txt
"""
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pressure as p

# The synthetic model and the answer of the scalar decoder, from layer2/engine/check-decode/published.log.
INDEX = "1bae3c4660dc60851f593628008843f04cf4024caff8d9295bd191e8173ce738"
TRACE = "5c1bf60585ac50c4991e6891f4dc38db179a906a6eeb21b37724db4bb611db6a"
# For each format the shape that has the most weights of it in a prompt.
SHAPES = ((4096, 768), (4096, 768), (4096, 768), (4096, 768), (9216, 3072), (9216, 3072), (4096, 3072), (3072, 4096), (768, 3072))


def replay_cost(rows, inputs, code, folder=".", times=2):
    """For each weight, what `qmodel matrix` takes more than with --unchecked. The least of `times` runs each."""
    import verify
    card, runs = verify.card, {(): [], ("--unchecked",): []}

    def both(*args, **more):
        for _ in range(times):
            for flags, counts in reversed(runs.items()):
                out = card(*flags, *args, **more, prefix=(sys.executable, "-IB", HERE / "count.py", "counts.json", "0"))
                counts.append(json.loads(Path("counts.json").read_text()))
        return out  # of the checked one

    with contextlib.chdir(folder), mock.patch.object(verify, "card", both):
        verify.shape(rows, inputs, code, False, code + 1)
    checked, unchecked = runs.values()
    return {name: (min(r[name] for r in checked) - min(r[name] for r in unchecked)) / (rows * inputs) for name in checked[0]}


def cost():
    import verify
    model, ways, costs = p.Model(), {"legacy per-weight replay": "legacy", "current shared-state replay": "."}, {}
    print(next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")))
    print("What the replay takes for a weight, on processor 0. The divider's column has the cycles in which it was busy")
    print(" " * 21 + "".join(f"{way:>52}" for way in ways))
    print(f"{'format':8}{'rows x inputs':>13}" + f"{'divisions':>13}{'divider':>9}{'instructions':>14}{'cycles':>8}{'ns':>8}" * len(ways))
    for code, (rows, inputs) in enumerate(SHAPES):
        print(f"{verify.NAMES[code]:8}{f'{rows} x {inputs}':>13}", end="", flush=True)
        for way, folder in ways.items():
            c = replay_cost(rows, inputs, code, folder)
            costs[way, code] = c["user"], c["instructions"]
            print(f"{c.get('divisions', math.nan):13.1f}{c.get('divider_busy', math.nan):9.0f}{c['instructions']:14.0f}{c['cycles']:8.0f}{1e9 * c['user']:8.1f}",
                  end="", flush=True)
        print()
    # An expert has one of four formats, and nobody knows which ones the real prompt asks for. So this takes them by chance.
    calls = [model.matrices[i] for s in model.stages([6], p.by_chance(512, 10)) for i in s.calls]
    for way in ways:
        seconds, instructions = (sum(m.weights * costs[way, m.code][n] for m in calls) for n in (0, 1))
        print(f"The replay of the trial at these rates, {way}: {seconds:,.0f} s on this processor, and "
              f"{instructions / sum(m.weights for m in calls):,.0f} instructions a weight")


def chosen(model, feeds, asked):
    """The experts of each layer and token, out of the matrices that each stage asked for."""
    number = {first: e for layer in model.layers for e, (first, _) in enumerate(layer.experts)}
    experts, before, group = {}, 0, (0, 0)
    for stage, calls in zip(model.any_stages(feeds), asked, strict=True):
        if stage.number == 1 and stage.group != group[0]:
            before, group = before + group[1], (stage.group, stage.tokens)
        elif stage.number == 1:
            group = stage.group, stage.tokens
        if stage.number == 2:
            for t in range(stage.tokens):
                experts[stage.layer, before + t] = [number[i] for i in calls[t * model.chosen:(t + 1) * model.chosen]]
    return experts


def recorded():
    """routes.txt has a line for each layer and token of the synthetic run: both numbers, then the experts."""
    lines = [list(map(int, line.split())) for line in (HERE / "routes.txt").read_text().splitlines() if line[0] != "#"]
    return {(layer, token): some for layer, token, *some in lines}


def routes():
    import published
    root = Path("large")
    root.mkdir()
    published.make(Path("published/layout.txt"), root, [5, 1000, 262143])
    digest = hashlib.sha256((root / "index").read_bytes()).hexdigest()
    if digest != INDEX:
        sys.exit(f"the synthetic model has changed: {digest}")
    run = subprocess.run(["./probe", "routes", "published/config.json", root / "index", root, "5,262143", "1000"], check=True, text=True,
                         stdout=subprocess.PIPE, env={**os.environ, "LD_LIBRARY_PATH": "none"})
    compare(run.stdout)


def compare(text):
    *lines, (_, size, digest) = (line.split() for line in text.splitlines())
    if digest != TRACE:
        sys.exit(f"the decoder gave another trace: {size} bytes, {digest}")
    model, asked = p.Model(), [list(map(int, line[2:])) for line in lines]
    experts = chosen(model, [2, 1], asked)
    same = [s.calls for s in model.stages([2, 1], lambda layer, token: experts[layer, token])] == asked
    print(f"{len(asked)} stages and {sum(map(len, asked))} projections, in the order of pressure.py: {same}")
    print(f"the experts of routes.txt: {experts == recorded()}")
    print(f"the trace on record: {size} bytes, {digest}")
    print(f"the decoder's own work: {sum(int(line[0]) for line in lines) / 3e9:.2f} s a token. The reference: {sum(int(line[1]) for line in lines) / 3e9:,.0f} s")
    if not same or experts != recorded():
        sys.exit(1)


if __name__ == "__main__":
    {("--cost",): cost, ("--routes",): routes}[tuple(sys.argv[1:])]()
