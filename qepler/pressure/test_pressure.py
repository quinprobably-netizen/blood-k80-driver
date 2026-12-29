"""Compares pressure.py with counts that this repository has on record and, where check.sh has built them, with the real programs.

    python3 -IB qepler/pressure/test_pressure.py       only the first part. It needs nothing but the published layout
"""
import contextlib
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure
import pressure as p

BUILT = (HERE / "qmodel-run").exists()
MODEL = p.Model()


class Published(unittest.TestCase):
    def test_counts(self):
        works = MODEL.works

        def counts(feeds):
            return p.total(works[i] for s in MODEL.any_stages(feeds) for i in s.calls)[:2]

        self.assertEqual(counts([6]), (5233, 15149056))  # inference/README.md
        self.assertEqual(counts([2, 1]), (2618, 7967744))  # model/full-trace.log
        places = MODEL.places.values()
        self.assertEqual((p.total(places), max(map(max, places))), ((12243672384, 12243672384), 303080320))  # model/README.md

    def test_loads_of_the_recorded_run(self):
        experts = measure.recorded()
        stages = MODEL.stages([2, 1], lambda layer, token: experts[layer, token])
        self.assertEqual(p.Bank(MODEL, 320 << 20).run(stages)[:2], (2234, 2233))  # model/full-trace.log

    def test_bounds_of_loads(self):
        m = MODEL
        smallest = max(map(max, m.places.values())) + p.START
        self.assertTrue(m.once(smallest))
        with self.assertRaises(ValueError):
            m.once(smallest - 1)
        by_size = [sorted(range(len(l.experts)), key=lambda e: sum(m.sent[i] for i in l.experts[e])) for l in m.layers]
        ways = {
            "cheapest": lambda layer, token: by_size[layer][:10],
            "dearest": lambda layer, token: by_size[layer][::-1][10 * token % 510:][:10],
            "by chance": p.by_chance(512, 10), "in turn": lambda layer, token: [(10 * token + n) % 512 for n in range(10)],
        }
        for feeds in ([6], [2, 1, 1], [66]):
            passes = m.passes(feeds)
            least, most = p.total(x.least for x in passes), p.total(x.most for x in passes)
            got = {(name, size): p.Bank(m, size).run(m.stages(feeds, way))[::2] for name, way in ways.items() for size in (smallest, 2 << 30, 11274289152)}
            for key, (count, sent) in got.items():
                self.assertTrue(least[0] <= count <= most[0] and least[1] <= sent <= most[1], (feeds, key))
            if len(feeds) == 1 and feeds[0] <= p.GROUP:
                for name in ways:  # the bank makes no difference
                    self.assertEqual(len({v for (n, _), v in got.items() if n == name}), 1)
                self.assertEqual((got["cheapest", smallest], got["dearest", smallest]), (least, most))

    def test_growth(self):
        chance = random.Random(3)
        for _ in range(2000):
            prices = [chance.choice((0, chance.random())) for _ in range(4)]
            done, left = ([chance.randrange(9) for _ in range(4)] for _ in range(2))
            low, high = p.grow(sum(map(float.__mul__, map(float, prices), map(float, done))), done, left)
            true = sum(a * b for a, b in zip(prices, left))
            # Work that has not been seen at all can cost anything, and then there is no upper bound.
            if all(d or not l or not price for price, d, l in zip(prices, done, left)):
                self.assertTrue(low - 1e-9 <= true <= high + 1e-9, (prices, done, left))


class Recorded(unittest.TestCase):
    """records.jsonl has a few records of one whole run, the last one from its end. That was qmodel of commit 865958e with
    reference.patch on an Intel i5-10400H, with the emulated card, the 40-layer synthetic model and a bank of 320 MiB."""

    def test_records(self):
        records = [json.loads(line) for line in (HERE / "records.jsonl").read_text().splitlines()]
        experts, bank, states = measure.recorded(), p.Bank(MODEL, 320 << 20), [(0, 0, 0)]
        for stage in MODEL.stages([2, 1], lambda layer, token: experts[layer, token]):
            states.append(bank.run([stage]))
        states.append(states[-1])
        truth, bare = (end := records[-1])["elapsed_s"], end["elapsed_s"] - end["phases"]["replay"]["s"]
        self.assertEqual((end["exit"], p.read(end, MODEL, [2, 1])["ended"]), (0, 2618))
        for record in records:
            r, at = p.read(record, MODEL, [2, 1]), record["progress"]
            self.assertTrue(r["whole"][0] <= truth + 1e-3 and truth <= r["whole"][1] + 1e-3, (r["whole"], truth))
            self.assertTrue(r["without"][0] <= bare + 1e-3 and bare <= r["without"][1] + 1e-3, (r["without"], bare))
            before, after = states[at["stages"]:at["stages"] + 2]
            self.assertEqual(at["loaded_bytes"], before[2])
            self.assertTrue(before[0] <= at["loaded"] <= after[0] and before[1] <= at["displaced"] <= after[1], (before, at, after))


class MadeUp(unittest.TestCase):
    """Records of runs whose pieces of work have known prices, stopped anywhere."""

    PRICES = dict(call=9e-4, input=2e-8, row=3e-7, load=2e-4, byte=2e-9, stage=2e-3, token=3e-2)
    WEIGHT = (65e-9, 69e-9, 72e-9, 76e-9, 92e-9, 92e-9, 73e-9, 88e-9, 88e-9)  # as measured with reference.patch, by format

    def run_until(self, feeds, way, size, last, threads=1, during="replay", together=False, slow=4):
        """The record of the moment before a phase ends, `project` or `replay`, for the projection after the first `last`. Without
        threads there is no replay. With several they share the groups of 128 rows, four each in a round, and wait for the last one.
        `together` is --group-experts: ten matrices are loaded, go to the card at once, and then each of them has its replay.
        Kernels take `slow` times their least."""
        m, price, replays, takes = MODEL, self.PRICES, threads > 0, 0.0
        s = dict.fromkeys(("load", "compile", "open", "host", "check", "place", "read", "order", "upload", "project", "replay", "close", "write"), 0.0)
        n, bank, progress, done = dict.fromkeys(s, 0), p.Bank(m, size), dict(stages=0, projections=0, rows_compared=0, loaded_bytes=0), 0
        s["open"], doing, busy = 0.9, None, 0.0
        layers = [dict(layer=l, projections=0, host_s=0.0, load_s=0.0, project_s=0.0, replay_s=0.0) for l in range(len(m.layers) + 1)]
        stages = list(m.stages(feeds, way))
        for stage in stages:
            s["host"] += price["stage"] + price["token"] * (stage.tokens if stage.number == 1 else 0)
            n["host"] += 1
            call, turns = 0, [[i] for i in stage.calls]
            if together and stage.number == 3 and m.layers[stage.layer].experts:
                each = m.chosen + 1  # the way out of the mixer, and then the experts
                turns = [turn for at in range(0, len(stage.calls), each) for turn in (stage.calls[at:at + 1], stage.calls[at + 1:at + each])]
            for turn in turns:
                some, before = [m.matrices[i] for i in turn], (bank.loaded, bank.sent)
                bank.run([p.Stage(0, 1, 0, 0, turn)])
                s["read"] += price["load"] * (bank.loaded - before[0]) + price["byte"] * (bank.sent - before[1])
                work = sum(price["call"] + price["input"] * x.inputs + price["row"] * x.rows + slow * x.kernel() / p.CARD_HZ for x in some)
                work *= 0.3 if len(turn) > 1 else 1
                if during == "project" and last is not None and last < done + len(turn):
                    doing, call, takes = during, call + len(turn), work * 100 / 41
                    break
                busy += work
                s["project"] += work * 100 / 41
                layers[stage.layer]["project_s"] += work * 100 / 41
                n["project"] += 1
                for x in some:
                    call += 1
                    progress["projections"] += 1
                    if replays:
                        whole, rest = divmod(x.rows // 128, 4 * threads)
                        took = price["call"] + (4 * whole + -(-rest // threads)) * 128 * x.inputs * self.WEIGHT[x.code] + price["row"] * x.rows
                        if done == last:
                            doing, takes = during, took
                            break
                        s["replay"] += took
                        layers[stage.layer]["replay_s"] += took
                        n["replay"] += 1
                        progress["rows_compared"] += x.rows
                    done += 1
                if doing:
                    break
            if doing:
                break
            progress["stages"] += 1
            progress["loaded_bytes"] = bank.sent
        phases = {k: dict(n=n[k], s=s[k], cpu_s=busy if k == "project" else s[k], major_faults=0) for k in s}
        progress.update(planned=sum(len(x.calls) for x in stages), loaded=bank.loaded, displaced=bank.displaced, pace=41)
        spot = dict(phase=doing, layer=stage.layer, stage=stage.number, call=call, calls=len(stage.calls), done=None, of=None, for_s=takes) if doing else None
        return dict(schema="qmodel-progress-1", records=1, elapsed_s=sum(s.values()) + takes, exit=None if doing else 0, in_flight=spot, stopped_in=None,
                    progress=progress, phases=phases, layers=layers)

    def test_every_forecast_holds(self):
        """To within a percent of the run. A record does not tell the formats of the experts, and they make a small difference."""
        chance = random.Random(8)
        for feeds, threads, together, slow in (([6], 1, False, 4), ([6], 0, False, 1600), ([6], 4, False, 400), ([2, 1, 1], 1, False, 4), ([6], 1, True, 4),
                                               ([6], 1, True, 1600), ([2, 1, 1], 4, True, 400)):
            way = p.by_chance(512, 10, chance.random())
            whole = self.run_until(feeds, way, 320 << 20, None, threads, together=together, slow=slow)
            of, truth = whole["progress"]["planned"], whole["elapsed_s"]
            end = p.read(whole, MODEL, feeds)
            self.assertEqual((end["ended"], end["stage"], {k: len(v) for k, v in end["paces"].items()}), (of, None, {"M-": 4, "M": 8, "*E": 8, "ME": 20}))
            for side in end["whole"]:
                self.assertAlmostEqual(side, truth)
            for last in [*(of * n // 100 for n in (30, 36, 47)), *chance.sample(range(500, of - 1), 2), of - 1]:
                for during in ("project", "replay") if threads else ("project",):
                    record = self.run_until(feeds, way, 320 << 20, last, threads, during, together, slow)
                    r = p.read(record, MODEL, feeds)
                    self.assertTrue(r["ended"] <= last < r["ended"] + r["together"] and r["together"] in (1, 10 if together and during == "project" else 1), r)
                    self.assertEqual(r["replays"], threads > 0)
                    for ways in r["paces"].values():  # they differ in their formats, by a fifth if the kernels take all of the time
                        self.assertTrue(all(max(side) <= 1.2 * min(side) for side in zip(*ways)), r["paces"])
                    bare = truth - whole["phases"]["replay"]["s"]
                    for (low, high), true in ((r["whole"], truth), (r["without"], bare), (r["one"], record["in_flight"]["for_s"])):
                        self.assertTrue(low <= 1.01 * true and 0.99 * true <= high, (feeds, threads, together, slow, last, during, low, true, high))
                    (few, few_bytes), (many, many_bytes) = r["loads"]
                    self.assertTrue(few <= r["loaded"][0] <= many and few_bytes <= r["loaded"][1] <= many_bytes, (feeds, last, r["loaded"], r["loads"]))

    def test_records_of_other_runs_are_refused(self):
        record = self.run_until([6], p.by_chance(512, 10), 320 << 20, 1234)
        self.assertEqual(p.read(record, MODEL, [6])["ended"], 1234)
        rows = record["progress"]["rows_compared"]
        for change in (dict(planned=5234), dict(rows_compared=rows + 128), dict(rows_compared=0), dict(projections=1300)):
            with self.assertRaises(ValueError):
                p.read({**record, "progress": {**record["progress"], **change}}, MODEL, [6])
        spot = record["in_flight"]
        for change in (dict(schema="qmodel-progress-2"), dict(in_flight={**spot, "layer": 3}), dict(in_flight={**spot, "call": spot["call"] + 1})):
            with self.assertRaises(ValueError):
                p.read({**record, **change}, MODEL, [6])
        # Ten experts can go to the card together, but nothing else can. Each has a replay of its own.
        for last in 1300, 1301:
            record = self.run_until([6], p.by_chance(512, 10), 320 << 20, last, together=True)
            self.assertEqual(p.read(record, MODEL, [6])["ended"], last)
            record["in_flight"]["call"] += 1
            with self.assertRaises(ValueError):
                p.read(record, MODEL, [6])
            record = self.run_until([6], p.by_chance(512, 10), 320 << 20, last, during="project", together=True)
            spot, right = record["in_flight"], p.read(record, MODEL, [6])["together"]
            for call in range(spot["call"] - right, spot["call"] + 12):
                changed = {**record, "in_flight": {**spot, "call": call}}
                if spot["call"] - right < call <= spot["call"]:
                    self.assertEqual(p.read(changed, MODEL, [6])["together"], right - (spot["call"] - call))
                else:
                    with self.assertRaises(ValueError):
                        p.read(changed, MODEL, [6])
        with self.assertRaises(ValueError):
            p.read(record, MODEL, [5, 1])

    def said(self, *args):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["pressure.py", *args]), contextlib.redirect_stdout(out):
            p.main()
        return out.getvalue()

    def test_commands(self):
        self.assertIn("Historical replay only", self.said("work", "6"))
        self.assertIn("Historical replay only", self.said("places", "6"))
        self.assertIn("1,060,047,421,440 divisions, at least 3,710 s", self.said("work", "6"))
        self.assertIn("at least 928 s with 14 cycles for each at 4 GHz on 4 cores", self.said("work", "6", "--cores", "4"))
        self.assertEqual(self.said("places", "6").splitlines()[-1].split()[:4], ["0", "40", "5,233", "15,149,056"])
        self.assertRegex(self.said("banks", "2", "1x2", "--bank", "2048"), r"\n +2,048 +873, 2\.87 .* 0, 0\.00 ")
        record = self.run_until([6], p.by_chance(512, 10), 320 << 20, 1234)
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "record"
            file.write_text(json.dumps(record))
            plain = self.said("read", str(file), "6")
            self.assertTrue(plain.startswith("1,234 of 5,233 projections had ended") and plain.count("!") == 1 and "less than 14 cycles" in plain, plain)
            self.assertNotIn("!", self.said("read", str(file), "6", "--division", "9"))
            file.write_text(json.dumps(dict(outcome="failed", result=dict(errors=["the probe ran out of time"], model_progress=record))))
            self.assertEqual(self.said("read", str(file), "6"), plain)
            record["in_flight"]["for_s"] = 900.0
            file.write_text(json.dumps(record))
            self.assertIn("It may have hung", self.said("read", str(file), "6"))
            # A wrong row ends the run. While the dies are given back, both are there.
            wrong, close = {k: v for k, v in record["in_flight"].items() if k != "for_s"}, dict(phase="close", for_s=None, of=None)
            for more in (dict(in_flight=close), dict(in_flight=None, exit=1)):
                file.write_text(json.dumps({**record, "stopped_in": wrong, **more}))
                text = self.said("read", str(file), "6")
                self.assertTrue(text.startswith("1,234 of") and "Stopped in: replay" in text and ("In flight: close" in text) == (more["in_flight"] == close), text)


@unittest.skipUnless(BUILT, "check.sh builds what this needs")
class Program(unittest.TestCase):
    """The package qmodel, once with the main of probe.blood and once as it is, with the emulated driver."""

    def probe(self, *args, text=""):
        run = subprocess.run(["./probe", *map(str, args)], input=text, capture_output=True, text=True, env={**os.environ, "LD_LIBRARY_PATH": "none"})
        self.assertEqual(run.returncode, 0, run.stderr)
        return [line.split() for line in run.stdout.splitlines()]

    def test_image(self):
        self.assertEqual(hashlib.sha256(Path("emulate/fitq37.cubin").read_bytes()).hexdigest(), p.IMAGE)

    def test_places(self):
        got = {int(i): (int(a), int(b)) for i, a, b in self.probe("halves", "published/layout.txt")}
        self.assertEqual(got, MODEL.places)

    def test_ring(self):
        chance = random.Random(5)
        for room, most in ((4096, 4096), (100000, 9000), (1 << 20, 1 << 16), (335544304, 303080320)):
            sizes = [min(most + 16, int(most * chance.random() ** 3) // 16 * 16) for _ in range(3000)] + [room + 16, room, 0, 16]
            ring, want = p.Ring(p.START, room), []
            for serial, size in enumerate(sizes):
                got = ring.take(serial, serial, size)
                want.append([str(got[0]), *(str(s.serial) for s in got[1])] if got else ["-"])
            self.assertEqual(self.probe("ring", room, text="\n".join(map(str, sizes)) + "\n"), want)

    def test_small_model(self):
        """All nine formats, two layers with experts. The order of the stages, and the loads for banks of several sizes."""
        import verify
        files = verify.model("small", 174)
        model, feeds, runs = p.Model(*files[:2]), [3, 1], ["7,15,3", "9"]
        *lines, _ = self.probe("routes", *files, *runs)
        asked = [list(map(int, line[2:])) for line in lines]
        experts = measure.chosen(model, feeds, asked)
        self.assertEqual([s.calls for s in model.stages(feeds, lambda layer, token: experts[layer, token])], asked)
        largest, whole = max(map(max, model.places.values())), max(p.total(model.places.values()))
        seen = set()
        for size in (largest + 16, 2 * largest, 3 * largest + 48, whole // 3, whole // 2, whole, whole + 16):
            real = verify.card("--bank", size, "trace", *files, *runs)
            stages = model.stages(feeds, lambda layer, token: experts[layer, token])
            self.assertEqual(p.Bank(model, size).run(stages)[:2], real.work[2:], size)
            seen.add(real.work[2:])
        self.assertGreater(len(seen), 4)

    @unittest.skipUnless("AuthenticAMD" in Path("/proc/cpuinfo").read_text(), "the counter of divisions is one of AMD's")
    def test_divisions(self):
        """What the replay adds to a run, for a matrix of each format. The rest of the program divides now and then, too."""
        for code, want in enumerate(p.DIVISIONS):
            got = measure.replay_cost(256, 2048, code, folder="legacy", times=1)["divisions"]
            self.assertTrue(want <= got < 1.01 * want, (code, got, want))


if __name__ == "__main__":
    unittest.main()
