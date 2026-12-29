"""What others write: the configuration, the lease, and the lines of the worker and the server. Nothing is started here, so a case takes a millisecond."""
import copy
import json
import os
import random
import re
import unittest
from pathlib import Path
from unittest import mock

from bench import FAKE, Bench

import lease
import settings
import wire

INFINITE, UNKNOWN = float("inf"), float("nan")  # JSON has neither, but Python reads both
PATHS = (None, 5, True, "", "relative", "/a\0b", [], {})
DIGESTS = (None, 5, "", "0" * 63, "0" * 65, "0" * 64 + "\n", "A" * 64, "g" * 64, [])
TABLES = (None, 5, "x", [], {})
WRONG = {
    ("prefix_reuse",): (None, 0, 1, "true", [], {}),
    ("schema",): (None, "k80-serve/2", 1), ("mode",): (None, "", "Simulated", [], 5, "cuda"), ("latch",): PATHS, ("port",): (None, "80", True, -1, 65536, 80.0),
    ("worker",): TABLES, ("model",): TABLES, ("tokenizer",): TABLES, ("supervisor",): TABLES,
    ("worker", "path"): PATHS, ("model", "config"): PATHS, ("model", "index"): PATHS, ("model", "root"): PATHS, ("tokenizer", "path"): PATHS,
    ("worker", "sha256"): DIGESTS, ("tokenizer", "sha256"): DIGESTS, ("supervisor", "sha256"): DIGESTS,
    ("model", "name"): (None, 5, "", "two words", "a\n", "x" * 101, []),
    ("supervisor", "command"): (None, "/a", {}, [], [None], [5], ["relative"], ["/a\0"], ["/a", 5], ["/a", "b\0"]),
    ("devices",): (None, FAKE[0], [], FAKE[:1], [*FAKE, "/fake/third"], FAKE[:1] * 2, [5, 6], ["fake/a", FAKE[1]], ["/fake//a", FAKE[1]], ["/dev/null", FAKE[1]]),
    ("limits",): (None, [], 5, {"stepp": 1}, *({"step": v} for v in (None, "3", True, 0, -1, 86401, INFINITE, UNKNOWN, [])), {"chunk": 16.5}, {"chunk": 257}, {"chunk": 0})}


def places(value, at=()):
    """The way to each value in it."""
    yield at
    for k in value if isinstance(value, dict) else range(len(value)) if isinstance(value, list) else ():
        yield from places(value[k], (*at, k))


def put(row, at, value):
    row = copy.deepcopy(row)
    here = row
    for k in at[:-1]:
        here = here[k]
    here[at[-1]] = value
    return row


class Configuration(Bench):
    def load(self, row):
        path = self.at / "serve.json"
        path.write_text(json.dumps(row))
        return settings.load(path)

    def test_each_value(self):
        self.load(self.row)
        for at, values in WRONG.items():
            for value in values:
                with self.subTest(at=at, value=value):
                    with self.assertRaises(settings.Unusable):
                        self.load(put(self.row, at, value))

    def test_prefix_reuse_is_a_session_option(self):
        default = self.load(self.row)
        self.assertIs(default.prefix_reuse, False)
        for enabled in (False, True):
            s = self.load({**self.row, "prefix_reuse": enabled})
            self.assertIs(s.prefix_reuse, enabled)
            self.assertEqual(s.command(), default.command())
            if enabled:
                with self.assertRaises(settings.Unusable):
                    settings.insist_same(s, default.seen)

    def test_each_key(self):
        """All that isn't optional has to be there, and nothing else."""
        for at in ((), ("worker",), ("model",), ("tokenizer",), ("supervisor",)):
            table = self.row
            for k in at:
                table = table[k]
            for k in table:
                row = copy.deepcopy(self.row)
                here = row
                for step in at:
                    here = here[step]
                del here[k]
                with self.subTest(at=at, lacks=k):
                    if at or k not in ("devices", "port", "limits"):
                        self.assertRaisesRegex(settings.Unusable, f"lacks {k}", self.load, row)
                    elif k == "devices":
                        self.assertRaisesRegex(settings.Unusable, "two different", self.load, row)
                    else:
                        self.load(row)
            with self.subTest(at=at, more="more"):
                self.assertRaisesRegex(settings.Unusable, "unknown keys: more", self.load, put(self.row, (*at, "more"), 1))

    def test_what_is_just_allowed(self):
        for at, values in {("port",): (0, 65535), ("limits",): ({}, {"chunk": 256}, {"chunk": 1}, {"step": 86400}, {"step": 0.001}), ("model", "name"): ("a", "x" * 100, "org/a-b_c.d:e")}.items():
            for value in values:
                with self.subTest(at=at, value=value):
                    self.load(put(self.row, at, value))

    def test_names_of_a_simulated_card(self):
        """Below /fake/, and not there. A path that exists could be a device."""
        self.load(self.row)
        for there, devices in ((None, ["/nowhere/a", FAKE[1]]), (None, [FAKE[0], "/fakes/peer"]), (FAKE[0], FAKE), (FAKE[1], FAKE)):
            with self.subTest(there=there, devices=devices), mock.patch("os.path.lexists", lambda path: path == there):
                self.assertRaisesRegex(settings.Unusable, "below /fake/ that doesn't exist", self.load, {**self.row, "devices": devices})

    def test_context(self):
        """What the model allows, but never more than the engine."""
        for positions, context in ((80, 80), (settings.ENGINE_CONTEXT + 1, settings.ENGINE_CONTEXT), (1 << 20, settings.ENGINE_CONTEXT)):
            (self.at / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 256, "max_position_embeddings": positions}}))
            self.assertEqual(self.load(self.row).context, context)

    def test_limit_of_an_operation(self):
        """The first one also uploads the weights. After that one token has another limit than several."""
        limits = settings.Limits(first=30, step=10, batch=20)
        self.assertEqual([limits.operation(tokens, first) for first in (True, False) for tokens in (1, 2, 16)], [30, 30, 30, 10, 20, 20])

    def test_anything(self):
        """Whatever is in the file, it is used or it is Unusable. The guard and the server expect no other error."""
        r, used = random.Random(1), 0
        values = [None, True, False, 0, 1, -1, 3.5, 1 << 70, INFINITE, UNKNOWN, "", "/", "/x", "native", "scalar", "é", "\0", "0" * 64, [], [[]], ["/x", "/y"], {}, {"path": "/x"}, *FAKE]
        for _ in range(3000):
            row = self.row
            for _ in range(r.choice((1, 1, 2, 3))):
                ways = [at for at in places(row) if at]
                if ways:
                    row = put(row, r.choice(ways), r.choice(values))
            try:
                self.load(row)
                used += 1
            except settings.Unusable:
                pass
        self.assertGreater(used, 0)

    def test_what_only_json_can_say(self):
        """Lists in each other without an end, and half a character in a path. A name that isn't UTF-8 is another matter, that is a file like any other."""
        deep = "[" * 200000 + "]" * 200000
        self.load({**self.row, "latch": "/\udcff"})
        with self.assertRaises(settings.Unusable):
            self.load({**self.row, "latch": "/\ud83e"})
        (self.at / "deep.json").write_text(deep)
        with self.assertRaises(settings.Unusable):
            settings.load(self.at / "deep.json")
        (self.at / "config.json").write_text(deep)
        with self.assertRaises(settings.Unusable):
            self.load(self.row)


class Lease(unittest.TestCase):
    def test_word(self):
        """The same limits as in engine/lease/guard.c. A pace from 1 to 100, and younger than 480 ms. The clock starts again after 49 days."""
        page = lease.Page()
        for now in (1_000_000, 100, 0xFFFFFFFF):
            for pace, age, words in ((1, 0, None), (100, 479, None), (0, 0, "revoked"), (101, 0, "a pace of 101"), (0xFFFFFFFF, 0, "a pace of 4294967295"), (100, 480, "is 480 ms old"),
                                     (100, -1, "is 4294967295 ms old"), (100, 1 << 31, "is 2147483648 ms old")):
                with self.subTest(now=now, pace=pace, age=age), mock.patch("lease.now_ms", lambda: now):
                    page.word.value = (now - age & 0xFFFFFFFF) << 32 | pace
                    self.assertIn(words or "None", str(page.read().problem()))


class Shared(unittest.TestCase):
    def test_numbers_that_the_engine_has_too(self):
        """If more context were allowed here, the worker would refuse the end of a long prompt, and that trips the card for nothing. A page of
        another size is none for it."""
        for file, line, ours in (("config.blood", r"MOST_CONTEXT: u64 = (\d+)\n", settings.ENGINE_CONTEXT), ("guard.c", r"#define LEASE_ENDS_MS (\d+)\n", lease.MOST_AGE_MS),
                                 ("guard.c", r"#define LEASE_BYTES (\d+)\n", lease.BYTES)):
            with self.subTest(line):
                self.assertEqual(re.findall(line, (Path(os.environ["SERVE_WORK"]) / "shared" / file).read_text()), [str(ours)])


class Requests(unittest.TestCase):
    def test_request(self):
        for line, want in (("PROMPT 1 2", ("PROMPT", [1, 2])), ("STEP 255", ("STEP", [255])), ("FIRST 0", ("FIRST", [0])), ("PUSH 1 2 3 4", ("PUSH", [1, 2, 3, 4])), ("MORE 1", ("MORE", [1]))):
            self.assertEqual(wire.request(line, 4, 256), want)
        for line in ("", "PROMPT", "PROMPT ", "PROMPT 1 ", " PROMPT 1", "PROMPT  1", "PROMPT\t1", "PROMPT 1\r", "PROMPT 256", "PROMPT -1", "PROMPT +1", "PROMPT 1.0", "PROMPT 1_0",
                     "PROMPT ١", "PROMPT 00000000001", "PROMPT x", "PUSH 1 2 3 4 5", "STEP 1 2", "prompt 1", "QUIT", "CHECK", "GENERATE 1", "CLEAR"):
            with self.subTest(line):
                self.assertRaises(wire.Broken, wire.request, line, 4, 256)

    def test_marks(self):
        """The number of a mark and its position are no tokens. The vocabulary of 256 is no limit for them, and they don't count towards the 4 of a chunk."""
        for line, want in (("MARK 1 5", ("MARK", [], 1, 5)), ("MARK 4294967295 4294967295", ("MARK", [], 4294967295, 4294967295)), ("EDIT 7 300 255", ("EDIT", [255], 7, 300)),
                           ("EDIT 300 1 0 2 3 4", ("EDIT", [0, 2, 3, 4], 300, 1)), ("EDITPUSH 2 9 1 2 3 4", ("EDITPUSH", [1, 2, 3, 4], 2, 9))):
            with self.subTest(line):
                self.assertEqual(wire.request(line, 4, 256), want)
        for command, tokens in (("MARK", ""), ("EDIT", " 1"), ("EDITPUSH", " 1")):
            wire.request(f"{command} 1 5{tokens}", 4, 256)
            for mark in ("", " ", " 1", " 1 ", " 0 5", " 1 0", " 00 5", " -1 5", " 1 -5", " +1 5", " 1 +5", " 1.0 5", " 1 5.0", " 1_0 5", " ١ 5", " x 5", " 1 x", " 4294967296 5", " 1 4294967296",
                         " 00000000001 5", "  1 5", " 1  5", "\t1 5", " 1,5"):
                with self.subTest(command + mark + tokens):
                    self.assertRaises(wire.Broken, wire.request, command + mark + tokens, 4, 256)
        for line in ("MARK 1 5 7", "MARK 1 5 ", "MARK 1 5\r", "EDIT 1 5", "EDITPUSH 1 5", "EDIT 1 5 ", "EDITPUSH 1 5 ", "EDIT 1 5 256", "EDITPUSH 1 5 256", "EDIT 1 5 -1", "EDIT 1 5 1  2", "EDIT 1 5 1 2 3 4 5",
                     "EDITPUSH 1 5 1 2 3 4 5", "mark 1 5", "edit 1 5 1", "EDITSTEP 1 5 1", "REWIND 1 5", "STEP 1 5 1"):
            with self.subTest(line):
                self.assertRaises(wire.Broken, wire.request, line, 4, 256)


class Replies(unittest.TestCase):
    good = ["TOP", "2", "0.001", "0.5", "0", *(w for n in range(20) for w in (str(n), str(9 - n / 4)))]

    def test_good(self):
        top = [(n, 9 - n / 4) for n in range(20)]
        for command in ("PROMPT", "MORE", "STEP", "EDIT"):
            with self.subTest(command):
                self.assertEqual(wire.reply(" ".join(self.good), command, 2, 256), top)
        for command in ("FIRST", "PUSH", "MARK", "EDITPUSH"):
            with self.subTest(command):
                self.assertIsNone(wire.reply("OK 2 0.001", command, 2, 256))
        for at, word in ((3, "1.000001"), (3, "1e-30"), (2, "0"), (4, "4294967295"), (5, "255"), (8, "9.0"), (44, "-3e2")):  # the fifth: two scores can be equal
            with self.subTest(at=at, word=word):
                wire.reply(" ".join([*self.good[:at], word, *self.good[at + 1:]]), "STEP", 2, 256)

    def test_bad(self):
        for at, word in ((0, "OK"), (0, "top"), (0, ""), (1, "3"), (1, "2.0"), (1, "-2"), (1, ""), (2, "-1"), (2, "nan"), (2, ""), (3, "0"), (3, "1.1"), (3, "-0.5"), (3, "nan"), (3, "inf"),
                         (4, "-1"), (4, "x"), (4, "4294967296"), (5, "256"), (5, "-1"), (5, "1"), (6, "nan"), (6, "8"), (6, "1e39"), (6, ""), (8, "9.5"), (43, "18"), (44, "5")):
            with self.subTest(at=at, word=word):
                self.assertRaises(wire.Broken, wire.reply, " ".join([*self.good[:at], word, *self.good[at + 1:]]), "STEP", 2, 256)
        text = " ".join(self.good)
        for line, command in ((text, "PUSH"), (text, "FIRST"), ("OK 2 0.001", "STEP"), ("OK 2", "PUSH"), ("OK 2 0.001 5", "PUSH"), ("OK 3 0.001", "PUSH"), ("OK 2 -1", "PUSH"), ("", "PUSH"),
                              (" ".join(self.good[:-2]), "STEP"), (text + " 20 1", "STEP"), (text + " ", "STEP"), ("ERROR projection Lost", "STEP"),
                              (text, "MARK"), (text, "EDITPUSH"), ("OK 2 0.001", "EDIT"), ("OK 1 0.001", "MARK"), ("OK 3 0.001", "EDITPUSH"), ("ERROR no such mark", "MARK"),
                              ("ERROR no such mark", "EDIT"), ("ERROR no such mark", "EDITPUSH")):
            with self.subTest(line=line[:30], command=command):
                self.assertRaises(wire.Broken, wire.reply, line, command, 2, 256)

    def test_lines(self):
        lines = wire.Lines()
        self.assertTrue(lines.quiet())
        for data, ready, quiet in ((b"on", [], False), (b"e\ntwo\nth", ["one", "two"], False), (b"ree\n", ["three"], False), (b"\n", [""], False)):
            lines.feed(data)
            self.assertEqual((list(lines.ready), lines.quiet()), (ready, quiet))
            lines.ready.clear()
        self.assertTrue(lines.quiet())
        lines.feed(b"x" * wire.MOST_LINE + b"\n" + b"y" * wire.MOST_LINE)
        self.assertEqual((len(lines.ready[0]), len(lines.rest), lines.ended), (wire.MOST_LINE, wire.MOST_LINE, False))
        lines.feed(b"")
        self.assertTrue(lines.ended)
        for data in (b"x" * (wire.MOST_LINE + 1), b"x" * (wire.MOST_LINE + 1) + b"\n", b"\xff\n", "é\n".encode()):
            with self.subTest(data[:4]):
                self.assertRaises(wire.Broken, wire.Lines().feed, data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
