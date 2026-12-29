#!/usr/bin/env python3
"""What a run of qmodel has to do, and what that takes at least.

It follows the decoder's order of work through the published config and layout. No weights, no card, no network.
README.md says what the numbers mean and where they come from.

    pressure.py work FEED...            projections, loads, and the least times of the replay and of the kernels
    pressure.py places FEED...          the same after each layer, to see how far a run can have come
    pressure.py banks FEED...           how often matrices are loaded with banks of several sizes
    pressure.py read RECORD FEED...     where a run was and what the rest of it takes. RECORD is a file with what progress.py
                                        prints, or a receipt of the pilot that has it

A FEED is the number of tokens that go in together. The trial is 6. A prompt of 6 and 100 generated tokens are 6 1x100, as the
last one goes through the layers too.
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter, deque
from functools import cached_property
from itertools import accumulate
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
PUBLISHED = next((p for p in (HERE / "published", HERE.parents[1] / "layer2/engine/published") if p.is_dir()), HERE)

TILE_WORDS = (12, 14, 16, 20, 32, 36, 40, 44, 48)  # fq1p5, 1p75, 2, 2p5, 4, 4p5, 5, 5p5, 6: a tile has 16 x 16 weights
GROUP = 64  # tokens that forward.blood takes through a layer together
START = 16  # first offset of a bank in card.blood

# Historical per-weight replay, recreated by legacy.patch for the counter test. Integer divisions for a weight, by format: one for the step, one for each
# bit of the state, and two more where 8 / fine is not known to the compiler. test_pressure.py counts them in the real program.
DIVISIONS = (33, 33, 33, 33, 35, 35, 33, 27, 35)

# The kernels, for 16 inputs of the 128 rows of a block, by format: cycles that a warp has to wait, and the least that it takes of
# its multiprocessor. From `qlinic read fitq37.cubin --block 32`, on the image that ../emulate/build.sh makes. A block is one warp.
IMAGE = "d69e05f92a48e4ade1376504d29bcb96ed1c308b577a4b018214fb02b7b8f2d5"
WAITS = (517, 596, 554, 555, 630, 647, 845, 885, 897)
ISSUE = (73.5, 79.2, 85.7, 87.3, 98.0, 102.1, 112.2, 114.8, 122.3)
CARD_HZ, MULTIPROCESSORS, BLOCKS = 562e6, 13, 16


class Matrix(NamedTuple):
    id: int
    name: str
    rows: int
    inputs: int
    code: int
    masked: bool

    @property
    def weights(self):
        return self.rows * self.inputs

    def halves(self):
        """Rows of each die, as `split` divides them."""
        left = self.rows // 256 * 128
        return (left, self.rows - left) if left else (self.rows, self.rows)

    def parts(self, rows):
        """Bytes of the streams, scales, signs and mask of a half."""
        return (rows // 16 * (self.inputs // 16) * TILE_WORDS[self.code] * 4, 4 * rows, self.inputs // 8, rows // 8,
                rows if self.masked else 0)

    def place(self):
        """Bytes of the bank on each die. A half has its own x, y and scratch there as well."""
        return tuple(sum((n + 15) // 16 * 16 for n in (*self.parts(rows), 4 * self.inputs, 4 * rows, 4 * (self.inputs + 128)))
                     for rows in self.halves())

    def sent(self):
        """Bytes that a load sends to both dies."""
        return sum(sum(self.parts(rows)) for rows in self.halves())

    def kernel(self):
        """Least cycles of the slower die: a warp cannot skip its waits, nor a multiprocessor its instructions."""
        blocks = math.ceil(max(self.halves()) / 128 / MULTIPROCESSORS)
        return self.inputs // 16 * max(math.ceil(blocks / BLOCKS) * WAITS[self.code], blocks * ISSUE[self.code])


class Layer(NamedTuple):
    kind: str       # M for a mixer with a state, * for attention, then - for a dense block or E for experts
    first: tuple    # stage 1: into the mixer, and down to the experts
    out: int        # stage 3: out of the mixer
    fourth: tuple   # stage 4: into what follows the mixer, and up from the experts
    last: tuple     # stage 5
    experts: tuple  # stages 2 and 3: a pair for each


class Stage(NamedTuple):
    group: int
    tokens: int
    layer: int
    number: int  # as in forward.blood. The output head is stage 0 of the layer after the last
    calls: list


class Work(NamedTuple):
    """Counts of a projection."""
    calls: int
    rows: int
    inputs: int
    plain: int  # weights in formats without extra bits, up to fq2p5
    fine: int   # and in those with them
    divisions: int
    kernel: float  # least cycles


class Pass(NamedTuple):
    """A group of tokens in one layer, or an output head."""
    group: int
    layer: int
    least: tuple  # matrices that are loaded, and bytes to both dies
    most: tuple
    host: tuple   # stages, and tokens in layers with a state, with attention, and with experts


def total(counts):
    """The sums of each count. Nothing for an empty list."""
    return tuple(map(sum, zip(*counts)))


def groups(feeds):
    """The tokens that go through the layers together: number of the group, first token, tokens, and whether the feed ends there."""
    group = first = 0
    for feed in feeds:
        for left in range(feed, 0, -GROUP):
            n = min(GROUP, left)
            yield group, first, n, n == left
            group, first = group + 1, first + n


class Model:
    def __init__(self, config=PUBLISHED / "config.json", index=PUBLISHED / "layout.txt"):
        text = json.loads(Path(config).read_text())["text_config"]
        self.chosen, experts = text["moe_num_experts_per_tok"], range(text["moe_num_experts"])
        self.matrices = {}
        for i, line in enumerate(Path(index).read_text().split("\n")[1:]):
            word = line.split()
            if len(word) > 1 and word[1] == "P":
                self.matrices[i] = Matrix(i, word[0], int(word[2]), int(word[3]), TILE_WORDS.index(int(word[4])), int(word[10]) != 0)
        self.places = {i: m.place() for i, m in self.matrices.items()}
        self.sent = {i: m.sent() for i, m in self.matrices.items()}
        named = {m.name: i for i, m in self.matrices.items()}
        self.head = named["lm_head"]
        self.layers = []
        for l, (mixer, after) in enumerate(re.findall("([M*])([-E]?)", text["hybrid_layer_pattern"])):
            def find(*names):
                return tuple(named[f"layers.{l}.{n}"] for n in names)
            first = find("mixer.q_proj", "mixer.k_proj", "mixer.v_proj", *["mixer.o_gate_proj"] * (mixer == "M"))
            rest = (), (), ()
            if after == "-":
                rest = find("ffn.w1"), find("ffn.w2"), ()
            if after == "E":
                first += find("ffn.routed_expert_down_proj")
                rest = (find("ffn.shared_w1", "ffn.routed_expert_up_proj"), find("ffn.shared_w2"),
                        tuple(find(f"ffn.experts.{e}.w1", f"ffn.experts.{e}.w2") for e in experts))
            self.layers.append(Layer(mixer + after, first, *find("mixer.o_proj"), *rest))
        used = [i for l in self.layers for i in (*l.first, l.out, *l.fourth, *l.last, *(i for pair in l.experts for i in pair))]
        if sorted([*used, self.head]) != sorted(self.matrices):
            raise ValueError("the config and the index do not describe the same network")

    def stages(self, feeds, chosen):
        """All stages in their order. `chosen(layer, token)` gives the experts of a token."""
        for group, first, n, ends in groups(feeds):
            for l, layer in enumerate(self.layers):
                picked = [chosen(l, first + t) for t in range(n)] if layer.experts else [()] * n
                yield Stage(group, n, l, 1, [*layer.first] * n)
                if layer.experts:
                    yield Stage(group, n, l, 2, [layer.experts[e][0] for p in picked for e in p])
                yield Stage(group, n, l, 3, [i for p in picked for i in (layer.out, *(layer.experts[e][1] for e in p))])
                if layer.last:
                    yield Stage(group, n, l, 4, [*layer.fourth] * n)
                    yield Stage(group, n, l, 5, [*layer.last] * n)
            if ends:
                yield Stage(group, 1, len(self.layers), 0, [self.head])

    def any_stages(self, feeds):
        """The same for experts of which only the number matters."""
        return self.stages(feeds, lambda layer, token: range(self.chosen))

    @cached_property
    def works(self):
        """The counts of each matrix. An expert has the least cycles of all in its place. Everything else has to be the same for
        them, so that it does not matter which ones a token goes to."""
        works = {i: Work(1, m.rows, m.inputs, m.weights * (m.code < 4), m.weights * (m.code > 3), m.weights * DIVISIONS[m.code], m.kernel())
                 for i, m in self.matrices.items()}
        for layer in self.layers:
            for column in zip(*layer.experts):
                if len({works[i][:-1] for i in column}) > 1:
                    raise ValueError("the experts of a layer differ in what they have to do")
                works.update(dict.fromkeys(column, min((works[i] for i in column), key=lambda w: w.kernel)))
        return works

    def passes(self, feeds):
        """What each layer loads and asks of the host. The loads hold for any experts and any bank for which `once` holds. The first
        group finds nothing on the card. Later ones may find everything there, or nothing."""
        by_size = [sorted(layer.experts, key=lambda pair: self.sent[pair[0]] + self.sent[pair[1]]) for layer in self.layers]
        out = []

        def add(group, layer, host, least, most):
            out.append(Pass(group, layer, *((len(ids), sum(self.sent[i] for i in ids)) for ids in (least, most)), host))

        for group, _, n, ends in groups(feeds):
            for l, layer in enumerate(self.layers):
                fixed, some = [*layer.first, layer.out, *layer.fourth, *layer.last], len(layer.experts)
                few, many = by_size[l][:self.chosen], by_size[l][some - min(some, n * self.chosen):]
                state = layer.kind[0] == "M"
                host = 2 + 2 * bool(layer.last) + bool(some), n * state, n * (not state), n * bool(some)
                add(group, l, host, [*fixed, *(i for pair in few for i in pair)] if group == 0 else [], [*fixed, *(i for pair in many for i in pair)])
            if ends:
                add(group, len(self.layers), (1, 0, 0, 0), [self.head] if all(x.layer < len(self.layers) for x in out) else [], [self.head])
        return out

    def room(self, limit):
        """Bytes of each ring with a bank of `limit` bytes a die, as in `Need.bank`."""
        if max(map(max, self.places.values())) > limit // 16 * 16 - START:
            raise ValueError(f"a bank of {limit} bytes has no room for the largest half")
        return min(limit // 16 * 16 - START, max(map(sum, zip(*self.places.values()))))

    def once(self, limit):
        """Whether no stage can lose a matrix that it still needs, whatever its experts are. Then nothing is loaded twice in a group, as
        a matrix belongs to one stage. The oldest go first, so all that a stage can ask for has to fit, and the largest of it
        once more for the end of the ring that may stay empty."""
        room = self.room(limit)
        for layer in self.layers:
            for ids in (layer.first, [a for a, _ in layer.experts], [layer.out, *(b for _, b in layer.experts)], layer.fourth, layer.last):
                if any(sum(side) + max(side) > room for side in zip(*(self.places[i] for i in ids)) if len(side) > 1):
                    return False
        return True


class Stay(NamedTuple):
    matrix: int
    serial: int
    begin: int
    end: int


class Ring:
    """ring.blood."""

    def __init__(self, first, room):
        self.first, self.end, self.next, self.stays = first, first + room, first, deque()

    def take(self, matrix, serial, size):
        """Where the half goes and what has to go for it, or None if the ring is too small."""
        if not 0 < size <= self.end - self.first:
            return None
        gone = []
        if size > self.end - self.next:
            while self.stays and self.stays[0].begin >= self.next:
                gone.append(self.stays.popleft())
            self.next = self.first
        begin, end = self.next, self.next + size
        while self.stays and self.stays[0].begin < end and self.stays[0].end > begin:
            gone.append(self.stays.popleft())
        self.stays.append(Stay(matrix, serial, begin, end))
        self.next = end
        return begin, gone


class Bank:
    """What Card.place does with the stages of a run."""

    def __init__(self, model, limit):
        self.model = model
        self.rings = [Ring(START, model.room(limit)) for _ in range(2)]
        self.home = {}
        self.loaded = self.displaced = self.sent = 0

    def run(self, stages):
        for stage in stages:
            for i in stage.calls:
                if i in self.home:
                    continue
                for ring, size in zip(self.rings, self.model.places[i]):
                    for stay in ring.take(i, self.loaded, size)[1]:
                        # A matrix is gone with the first of its halves.
                        if self.home.get(stay.matrix) == stay.serial:
                            del self.home[stay.matrix]
                            self.displaced += 1
                self.home[i] = self.loaded
                self.loaded += 1
                self.sent += self.model.sent[i]
        return self.loaded, self.displaced, self.sent


def by_chance(experts, chosen, seed=1):
    """Every token takes its experts at random. Nobody has recorded what the real model does."""
    return lambda layer, token: random.Random(f"{seed} {layer} {token}").sample(range(experts), chosen)


def grow(seconds, done, left):
    """Least and most seconds for the work that is left, if time is a sum of these counts, each at a rate that stays the same and
    is not negative. Such a sum grows no less than its slowest count, and no more than its fastest."""
    if not any(left):
        return 0.0, 0.0
    ratios = [l / d if d else math.inf for d, l in zip(done, left) if d or l] if any(done) else [0.0, math.inf]
    return seconds * min(ratios), seconds * max(ratios) if max(ratios) < math.inf else math.inf


def read(record, model, feeds):
    """Holds a record of `qmodel --progress` against the work of the run. Only what had ended counts as done."""
    if record.get("schema") != "qmodel-progress-1":
        raise ValueError("this is no record of qmodel --progress in a form that is known here")
    progress, phases, works = record["progress"], record["phases"], model.works
    stages = list(model.any_stages(feeds))
    calls = [works[i] for s in stages for i in s.calls]
    if progress["planned"] != len(calls):
        raise ValueError(f"the run has {progress['planned']} projections, and these feeds have {len(calls)}")

    # Each number of rows is one place in the order of work.
    projected, rows = progress["projections"], [0, *accumulate(w.rows for w in calls)]
    spot = record["stopped_in"] or record["in_flight"] or {}  # after a failure the dies are given back, and that is in flight then
    doing = spot.get("phase")
    replays = projected == 0 or doing == "replay" or phases["replay"]["n"] > 0
    ended = projected
    if replays:
        ended = rows.index(progress["rows_compared"]) if progress["rows_compared"] in rows else -1
    if not projected - 1 <= ended <= projected <= len(calls):
        raise ValueError(f"{progress['rows_compared']} rows compared after {projected} projections: no place in this run")
    ends = list(accumulate(len(s.calls) for s in stages))
    now = next((n for n, end in enumerate(ends) if end > ended), None)
    stage = None if now is None else stages[now]
    call = ended - ends[now] + len(stage.calls) + 1 if stage else None
    # With --group-experts the second matrices of a token's experts go to the card together. The record names the last of them
    # meanwhile, and then each one with its replay.
    routed = [s.number == 3 and i != model.layers[s.layer].out for s in stages for i in s.calls]
    together = 1
    if doing in ("project", "replay"):
        together = spot["call"] - call + 1 if stage and (spot["layer"], spot["stage"]) == (stage.layer, stage.number) else 0
        if together != 1 and not (doing == "project" and together > 1 and all(routed[ended:ended + together])):
            raise ValueError(f"the record is in another place than these feeds: {spot}")
    grouped = together > 1 or phases["project"]["n"] < projected

    def sums(name, some):
        """The counts that the time of a phase is made of. On the card there are the cycles too, as they differ by format, and
        matrices that go together have prices of their own."""
        if name == "replay":
            return total(calls[n][:5] for n in some)
        return total((*[0] * 6, 1, calls[n].kernel) if grouped and routed[n] else (*calls[n][:5], calls[n].kernel, 0, 0) for n in some)

    seconds = {"replay": phases["replay"]["s"], "project": phases["project"]["s"],
               "load": sum(phases[p]["s"] for p in ("place", "read", "order", "upload")), "host": phases["host"]["s"] + phases["check"]["s"]}
    counted = {"replay": ended, "project": projected} if replays else {"project": projected}
    done = {name: total(calls[:n]) for name, n in counted.items()}
    left = {"replay": (0.0, 0.0)} | {name: grow(seconds[name], sums(name, range(n)), sums(name, range(n, len(calls)))) for name, n in counted.items()}
    # Nobody knows how much of the layer in flight is loaded or done by the host. So it is on the side where it is safe.
    passes, loaded = model.passes(feeds), (progress["loaded"], progress["loaded_bytes"])
    here = next((n for n, x in enumerate(passes) if stage and (x.group, x.layer) == (stage.group, stage.layer)), len(passes))
    before, after = passes[:here + 1], passes[here + 1:]
    most_loaded = loaded[0], loaded[1] + sum(x.most[1] for x in passes[here:here + 1])
    left["load"] = (grow(seconds["load"], most_loaded, total(x.least for x in after))[0],
                    grow(seconds["load"], loaded, total(x.most for x in passes[here:]))[1])
    left["host"] = (grow(seconds["host"], total(x.host for x in before), total(x.host for x in after))[0],
                    grow(seconds["host"], total(x.host for x in passes[:here]), total(x.host for x in passes[here:]))[1])
    # Layers of one kind do the same work for a token. The one in flight is not done, and the output head has no tokens.
    through, paces = Counter(), {}
    for x in passes[:here]:
        through[x.layer] += x.host[1] + x.host[2]
    for row in record["layers"]:
        if through[row["layer"]] and not (stage and stage.layer == row["layer"]):
            kind, tokens = model.layers[row["layer"]].kind, through[row["layer"]]
            paces.setdefault(kind, []).append((row["replay_s"] / tokens, row["project_s"] / tokens))
    spent = sum(p["s"] for p in phases.values())
    return {
        "ended": ended, "of": len(calls), "stage": stage, "call": call, "together": together, "replays": replays, "done": done,
        # What is in flight should take this long.
        "one": grow(seconds[doing], sums(doing, range(counted[doing])), sums(doing, range(ended, ended + together))) if doing in done else None,
        "loaded": loaded, "loads": (total(x.least for x in passes[:here]) or (0, 0), total(x.most for x in before) or (0, 0)),
        "seconds": seconds, "left": left, "paces": paces, "whole": tuple(spent + sum(side) for side in zip(*left.values())),
        "without": tuple(spent - seconds["replay"] + sum(side) for side in zip(*(v for k, v in left.items() if k != "replay"))),
    }


def lengths(words):
    """6 1x3 is 6, 1, 1, 1."""
    parts = [word.partition("x") for word in words]
    feeds = [int(n) for n, _, times in parts for _ in range(int(times or 1))]
    if not feeds or min(feeds) < 1:
        raise ValueError("a feed has at least one token")
    return feeds


def span(least, most, form=",.0f"):
    a, b = format(least, form), format(most, form)
    return a if a == b else f"{a} or more" if most == math.inf else f"{a} to {b}"


def replay_s(w, o):
    """Least seconds of the replay."""
    return w.divisions * o.division / o.clock / 1e9 / o.cores


def show_work(model, feeds, o):
    passes, works = model.passes(feeds), model.works
    w = Work(*total(works[i] for s in model.any_stages(feeds) for i in s.calls))
    least, most = total(x.least for x in passes), total(x.most for x in passes)
    replay, kernels = replay_s(w, o), w.kernel / CARD_HZ
    print(f"projections  {w.calls:,} with {w.rows:,} rows and {w.plain + w.fine:,} weights, in {4 * w.calls:,} launches")
    print(f"loads        {span(least[0], most[0])} matrices, {span(least[1] / 1e9, most[1] / 1e9, '.2f')} GB to both dies. "
          f"They fill the limit alone below {span(least[1] / o.limit / 1e6, most[1] / o.limit / 1e6, '.1f')} MB/s")
    print(f"replay       {w.divisions:,} divisions, at least {replay:,.0f} s with {o.division:g} cycles for each at {o.clock:g} GHz"
          + (f" on {o.cores} cores" if o.cores > 1 else ""))
    print(f"kernels      at least {kernels:,.1f} s at 562 MHz, and {kernels * (100 - o.pace) / o.pace:,.1f} s of rest at pace {o.pace}. "
          f"They fill the limit alone if they take {o.limit * o.pace / 100 / kernels:,.0f} times as long")
    print(f"limit        {o.limit:,.0f} s. The replay alone {'does not fit' if replay > o.limit else f'leaves {o.limit - replay:,.0f} s at most'}")


def show_places(model, feeds, o):
    works, sums, done = model.works, {}, (0,) * len(Work._fields)
    for s in model.any_stages(feeds):
        done = sums[s.group, s.layer] = total([done, *(works[i] for i in s.calls)])
    print(f"After each layer. {len(model.layers)} is the output head. Replay and kernels are the seconds that they take at least")
    print(f"group layer{'projections':>13}{'rows':>14}{'replay':>9}{'of all':>8}{'kernels':>9}  matrices loaded")
    least = most = (0, 0)
    for x in model.passes(feeds):
        w, least, most = Work(*sums[x.group, x.layer]), total([least, x.least]), total([most, x.most])
        print(f"{x.group:5}{x.layer:6}{w.calls:13,}{w.rows:14,}{replay_s(w, o):9,.0f}{w.divisions / done[5]:8.1%}"
              f"{w.kernel / CARD_HZ:9.2f}  {span(least[0], most[0])}")


def show_banks(model, feeds, o):
    later = len(feeds) - 1
    print("Matrices loaded and GB to both dies, if every token takes the same experts and if it takes them by chance")
    print(f"{'MiB a die':>10}{'first feed, same':>22}{'by chance':>18}" + (f"{'each later feed, same':>26}{'by chance':>18}" if later else ""))
    runs = []
    for way in (lambda layer, token: range(model.chosen)), by_chance(max(len(l.experts) for l in model.layers), model.chosen):
        stages = list(model.stages(feeds, way))
        cut = next(n for n, s in enumerate(stages) if s.number == 0) + 1
        runs.append((stages[:cut], stages[cut:]))
    for size in o.bank or (320, 1024, 1536, 2048, 4096, 10752):
        first, each = [], []
        for start, rest in runs:
            bank = Bank(model, size << 20)
            loaded, _, sent = bank.run(start)
            first.append(f"{loaded:,}, {sent / 1e9:.2f}")
            bank.run(rest)
            each.append(f"{(bank.loaded - loaded) / later:,.0f}, {(bank.sent - sent) / later / 1e9:.2f}" if later else "")
        print(f"{size:10,}{first[0]:>22}{first[1]:>18}{each[0]:>26}{each[1]:>18}".rstrip())


def show_reading(model, feeds, o):
    record = json.loads(Path(o.record).read_text())
    record = (record.get("result") or {}).get("model_progress", record)  # a receipt of the pilot
    r, phases, pace = read(record, model, feeds), record["phases"], record["progress"]["pace"] or 100
    seconds, stage, rates, odd = r["seconds"], r["stage"], {}, []
    place = f"Next is layer {stage.layer}, stage {stage.number}, call {r['call']} of {len(stage.calls)}" if stage else "That was all of them"
    print(f"{r['ended']:,} of {r['of']:,} projections had ended after {record['elapsed_s']:,.1f} s. {place}")
    for name, spot in ("Stopped in", record["stopped_in"]), ("In flight", record["in_flight"]):
        if spot:
            since = spot.get("for_s")
            print(name + (f" for {since:,.1f} s" if since is not None else "") + f": {spot['phase']}"
                  + (f" of {r['together']} experts together" if r["together"] > 1 and spot["phase"] == "project" else "")
                  + (f", {spot['done']:,} of {spot['of']:,} {'rows' if spot['phase'] == 'replay' else 'inputs'}" if spot["of"] else ""))
            if since and spot["phase"] in r["done"] and since > 2 * r["one"][1] + 1:
                odd.append(f"This {spot['phase']} should have taken {span(*r['one'], ',.1f')} s. It may have hung")
    if any(r["done"].get("replay", ())):
        busy, divisions = phases["replay"]["cpu_s"], r["done"]["replay"][5]
        cycles = busy / divisions * o.clock * 1e9
        rates["replay"] = f"{busy:,.1f} s busy; historical per-weight equivalent: {busy / divisions * 1e9:.2f} ns a division or {cycles:.1f} cycles at {o.clock:g} GHz"
        if cycles < o.division:
            odd.append(f"A division took less than {o.division:g} cycles. This is another processor, clock or reference than assumed")
    if any(r["done"]["project"]):
        busy = phases["project"]["cpu_s"]
        asleep, asked = max(0, seconds["project"] - busy), busy * (100 - pace) / pace
        rates["project"] = (f"{busy:,.1f} s busy, up to {busy * CARD_HZ / r['done']['project'][6]:,.0f} times the least of the kernels. "
                            f"{asleep:,.1f} s asleep, and pace {pace} asks for up to {asked:,.1f} s")
        if asleep > 1.05 * asked + 1:
            odd.append("The projections waited longer than the pace asks. Something else had the processor, or the driver slept")
    if seconds["load"]:
        rates["load"] = (f"{r['loaded'][0]:,} matrices, {r['loaded'][1] / 1e6 / seconds['load']:,.0f} MB/s, "
                         f"{phases['read']['major_faults']:,} waits for the disk")
        if not all(low <= n <= high for low, n, high in zip(r["loads"][0], r["loaded"], r["loads"][1])):
            odd.append(f"This run cannot have loaded {r['loaded'][0]:,} matrices with {r['loaded'][1]:,} bytes by then")
    print(f"{'':8}{'so far, s':>11}{'the rest, s':>18}")
    for name in seconds:
        print(f"{name:8}{seconds[name]:11,.1f}{span(*r['left'][name]):>18}  {rates.get(name, '')}".rstrip())
    if r["paces"]:
        print("Seconds a token in the layers that had ended, by their kind in the config")
        for kind, ways in r["paces"].items():
            replay, project = zip(*ways)
            print(f"{kind:3}{len(ways):3} layers    replay {span(min(replay), max(replay), ',.2f'):>16}    project {span(min(project), max(project), ',.3f'):>16}")
            if max(replay) > 1.25 * min(replay):
                odd.append(f"The replay of {kind} layers took {span(min(replay), max(replay), ',.2f')} s a token. Its rate changed, so the forecast is rough")
    print(f"At these rates the whole run takes {span(*r['whole'])} s, and {span(*r['without'])} s without the replay. The limit is {o.limit:,.0f} s")
    for text in odd:
        print(f"! {text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("work", "places", "banks", "read"))
    parser.add_argument("rest", nargs="+", metavar="FEED")
    parser.add_argument("--clock", type=float, default=4.0, help="GHz of the processor. 4.0 is the most of the reference R470 host's")
    parser.add_argument("--division", type=float, default=14, help="cycles that it takes at least for a division of 32 bits. 14 on Zen+")
    parser.add_argument("--cores", type=int, default=1, help="processors that share the replay. The program uses one")
    parser.add_argument("--pace", type=int, default=41, help="percent of the time that the card may work. The trial had 41")
    parser.add_argument("--limit", type=float, default=3580, help="seconds until the guard stops the run")
    parser.add_argument("--bank", type=int, action="append", metavar="MIB", help="for banks. Can be given more than once")
    o = parser.parse_args()
    if o.what == "read":
        o.record = o.rest.pop(0)
    try:
        if o.what in ("work", "places"):
            print("Historical replay only: division counts and time bounds do not apply to the current shared-state worker.")
        {"work": show_work, "places": show_places, "banks": show_banks, "read": show_reading}[o.what](Model(), lengths(o.rest), o)
    except (OSError, ValueError, KeyError) as why:
        sys.exit(f"pressure.py: {why}")


if __name__ == "__main__":
    main()
