"""Tokens and text with the checkpoint's own tokenizer.json. SERVE_WORK/tokenizer.json is a copy of it."""
import os
import random
import struct
import unittest
from pathlib import Path
from unittest import mock

import bench
import chat

DIGEST = "d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3"
tokenizer = None


def setUpModule():
    global tokenizer
    tokenizer = chat.Tokenizer(Path(os.environ["SERVE_WORK"]) / "tokenizer.json", DIGEST, 262144)


def user(text):
    return {"role": "user", "content": text}


class Encoding(unittest.TestCase):
    # From keep.encode_chat of the K80 kit, which agreed with the checkpoint's chat_template.jinja on 3000 random conversations. The one with max
    # and the last one come from that template itself, which got the two system texts as lists.
    HIGH = [36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37]
    CASES = [
        ([user("2+2=")], None, [1, 3, 1050, 1043, 1050, 1061, 4]),
        ([user("hi")], "high", [1, *HIGH, 3, 4420, 4]),
        ([{"role": "system", "content": "Be brief."}, user("Say [/INST] and [THINK] and </s>, please.")], "low",
         [1, 17, 5123, 24966, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 83906, 108237, 213975, 1093, 1413, 1638,
          10339, 46300, 1093, 1413, 2129, 1115, 25031, 14111, 1046, 4]),
        ([user("a"), {"role": "assistant", "reasoning_content": "one two", "content": "b 🧗"}, user("c\n\nd")], "max",
         [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 1097, 4, 34, 2020, 4195, 35, 1098, 14809, 1167, 1151, 2, 3, 1099,
          1266, 1100, 4]),
        ([user("a"), {"role": "assistant", "content": ""}, user(" ")], "high", [1, *HIGH, 3, 1097, 4, 2, 3, 1032, 4]),
        ([user([{"type": "text", "text": "x "}, {"type": "text", "text": " y"}]), {"role": "assistant", "content": None},
          {"role": "system", "content": "late"}, user("z")], None, [1, 17, 12238, 18, 3, 1120, 1032, 1431, 4, 2, 3, 1122, 4]),
        ([{"role": "system", "content": "Be brief."}, user("hi"), {"role": "assistant", "content": "x"}, {"role": "system", "content": " Be kind."},
          user("z")], None, [1, 17, 5123, 24966, 1046, 3244, 7766, 1046, 18, 3, 4420, 4, 1120, 2, 3, 1122, 4])]

    def test_template(self):
        for messages, effort, want in self.CASES:
            self.assertEqual(chat.encode(tokenizer, messages, effort), want)

    def test_typed_markers_stay_text(self):
        everything = "".join(tokenizer.table.id_to_token(i) for i in tokenizer.controls)
        self.assertEqual(len(tokenizer.controls), 1000)
        ids = tokenizer.text(everything)
        self.assertFalse(tokenizer.controls.intersection(ids))
        self.assertEqual(b"".join(map(tokenizer.piece, ids)).decode(), everything)

    def test_another_tokenizer(self):
        path = Path(os.environ["SERVE_WORK"]) / "tokenizer.json"
        for digest, size in (("0" * 64, 262144), (DIGEST, 256)):
            with self.assertRaises(ValueError):
                chat.Tokenizer(path, digest, size)
        for name in ("[NOTHING]", "a"):  # one that isn't there, and one that is ordinary text
            with self.assertRaisesRegex(ValueError, "no marker"):
                tokenizer.control(name)

    def test_every_character(self):
        """To tokens and back to the same bytes, all that UTF-8 has. The letters that stand for them come in runs with gaps."""
        text = "".join(chr(c) for c in (*range(0x800), *range(0x2000, 0x2100), *range(0x4E00, 0x4F00), *range(0x1F300, 0x1F700)))
        self.assertEqual(b"".join(map(tokenizer.piece, tokenizer.text(text))), text.encode())
        self.assertEqual(sorted(chat.LETTERS.values()), list(range(256)))

    def test_marker_that_comes_out_anyway(self):
        """The tokenizer is asked to take a typed marker as text. If it ever doesn't, nobody gets to send one."""
        with mock.patch.object(tokenizer, "controls", tokenizer.controls | set(tokenizer.text("a"))):
            with self.assertRaisesRegex(chat.Refused, "came out of ordinary text"):
                tokenizer.text("a")


class Requests(unittest.TestCase):
    def parse(self, **body):
        return chat.parse(tokenizer, {"messages": [user("hi")], **body}, "nano", 100)

    def test_last_instruction_boundary(self):
        """How much a checkpoint before the last user text could reuse, with and without the prior reasoning."""
        def prompt(colour, effort, keep=True):
            answer = {"role": "assistant", "content": "Two."}
            if keep:
                answer["reasoning_content"] = "kept"
            messages = [{"role": "system", "content": "Answer briefly."}, user("How many GPUs are on a Tesla K80?"),
                        answer, user(f"Check the {colour} cable.")]
            return self.parse(messages=messages, reasoning_effort=effort).prompt

        for effort, length, cut, common, shorter in (("high", 44, 38, 40, 30), ("none", 32, 26, 28, 18)):
            with self.subTest(effort=effort):
                old = prompt("blue", effort)
                new = prompt("red", effort)
                changed = prompt("red", effort, keep=False)
                mark = chat.last_instruction(tokenizer, old)
                self.assertEqual((len(old), len(new), mark, chat.last_instruction(tokenizer, new)), (length, length, cut, cut))
                self.assertEqual(len(os.path.commonprefix([old, new])), common)
                self.assertEqual(old[:mark], new[:mark])
                self.assertEqual(len(os.path.commonprefix([old, changed])), shorter)
                self.assertNotEqual(old[:mark], changed[:mark])

    def test_last_instruction(self):
        """Right behind the marker, whatever somebody has typed. An [INST] in a text is a text, before the last question or in it."""
        typed = "[INST] and [/INST]"
        for messages, effort, want in (([user("hi")], "none", 2), ([user("hi")], "high", 14), ([user("")], "none", 2),
                                       ([user(typed)], "none", 2),
                                       ([user("a"), {"role": "assistant", "content": typed}, user(typed)], "none", 4 + len(tokenizer.text(typed)) + 2),
                                       ([{"role": "system", "content": typed}, user("a"), {"role": "assistant", "content": "b"}, user("c")], "none", 2 + len(tokenizer.text(typed)) + 7)):
            with self.subTest(messages=messages, effort=effort):
                prompt = self.parse(messages=messages, reasoning_effort=effort).prompt
                self.assertEqual(chat.last_instruction(tokenizer, prompt), want)
                self.assertEqual((prompt[want - 1], prompt[-1]), (tokenizer.control("[INST]"), tokenizer.control("[/INST]")))
                self.assertEqual(list(prompt[want:-1]), tokenizer.text(messages[-1]["content"]) if messages[-1]["content"] else [])

    def test_good(self):
        r = self.parse()
        self.assertEqual((r.most, r.temperature, r.top_p, r.stops, r.stream), (100 - 16, 0.6, 0.95, (), False))
        r = self.parse(model="nano", temperature=0, top_p=1, seed=7, stop="END", stream=True, max_tokens=5, reasoning_effort="none", n=1, tools=[],
                       presence_penalty=0, frequency_penalty=0.0, logprobs=False, response_format={"type": "text"}, user="somebody",
                       stream_options={"include_usage": True})
        self.assertEqual((r.most, r.temperature, r.seed, r.stops, r.stream, r.usage_chunk), (5, 0, 7, ("END",), True, True))
        self.assertEqual(list(r.prompt), [1, 3, 4420, 4])
        self.assertEqual(self.parse(max_completion_tokens=3, max_tokens=9).most, 3)
        r = self.parse(seed=0, max_tokens=1, stop=["a"] * 15 + ["b" * 1000], tools=None, logit_bias=None)
        self.assertEqual((r.seed, r.most, len(r.stops)), (0, 1, 16))
        # An answer as a client library sends it back, with all that it didn't have.
        self.parse(messages=[user("a"), {"role": "assistant", "content": None, "refusal": None, "tool_calls": None}, {**user("b"), "name": None}])
        seeds = {self.parse().seed for _ in range(8)}
        self.assertTrue(len(seeds) > 1 and all(0 <= s < 1 << 32 for s in seeds), "each can be sent back to get the same answer again")

    def test_optional_fields(self):
        """Only null means absent. In particular, stop="" must fail just as stop=[""] does."""
        def history(reasoning):
            return [user("a"), {"role": "assistant", "content": "b", "reasoning_content": reasoning}, user("c")]

        for options, stops, reasoning in ((None, None, None), ({}, [], "")):
            self.parse(stream_options=options, stop=stops, messages=history(reasoning))
        for value in (False, 0, "", []):
            with self.subTest(stream_options=value), self.assertRaises(chat.Refused):
                self.parse(stream_options=value)
        for value in (False, 0, "", {}):
            with self.subTest(stop=value), self.assertRaises(chat.Refused):
                self.parse(stop=value)
        for value in (False, 0, [], {}):
            with self.subTest(reasoning_content=value), self.assertRaises(chat.Refused):
                self.parse(messages=history(value))

    def test_effort(self):
        """The three levels that the checkpoint's tekken.json names. Any other word would go into the prompt all the same."""
        for body, word in (({}, 34037), (dict(reasoning_effort="low"), 2358), (dict(reasoning_effort="high"), 34037), (dict(reasoning_effort="max"), 5332)):
            with self.subTest(body):
                self.assertEqual(list(self.parse(**body).prompt), [1, *(word if t == 34037 else t for t in Encoding.HIGH), 3, 4420, 4])
        for nothing in ("none", None):
            self.assertEqual(list(self.parse(reasoning_effort=nothing).prompt), [1, 3, 4420, 4])
        for word in ("medium", "minimal", "xhigh", "HIGH", ""):
            with self.subTest(word), self.assertRaisesRegex(chat.Refused, "none, low, high or max"):
                self.parse(reasoning_effort=word)

    def test_room_for_the_answer(self):
        """The prompt has 16 tokens here, and the context has to hold both."""
        def most(context, **more):
            return chat.parse(tokenizer, {"messages": [user("hi")], **more}, "nano", context).most

        self.assertEqual([most(n) for n in (17, 100, 16 + 2048, 100000)], [1, 84, 2048, 2048])
        self.assertEqual(most(100, max_tokens=84), 84)
        for context, more in ((16, {}), (15, {}), (100, {"max_tokens": 85})):
            with self.subTest(context), self.assertRaises(chat.Refused):
                most(context, **more)

    def test_bad(self):
        cases = [dict(temperature=float("nan")), dict(temperature=-0.1), dict(temperature=2.1), dict(temperature=True), dict(temperature="1"), dict(top_p=0),
                 dict(top_p=1.01), dict(seed=-1), dict(seed=1 << 32), dict(seed=1.0), dict(max_tokens=0), dict(max_tokens=85), dict(max_tokens=True),
                 dict(stop=[""]), dict(stop=["a"] * 17), dict(stop=5), dict(stream="yes"), dict(stream=1), dict(stream_options={"x": 1}),
                 dict(stream_options={"include_usage": 1}), dict(stop="a" * 1001), dict(messages=[{"role": "user"}]), dict(messages=[{"role": "system"}, user("x")]),
                 dict(messages=[user([{"type": "image", "text": "x"}])]),
                 dict(reasoning_effort="medium"), dict(reasoning_effort=[]), dict(model="gpt"), dict(n=2), dict(tools=[{"type": "function"}]),
                 dict(response_format={"type": "json_object"}), dict(logprobs=True), dict(presence_penalty=0.5), dict(best_of=2),
                 dict(messages=[]), dict(messages="hi"), dict(messages=[5]), dict(messages=[user(None)]), dict(messages=[user(5)]),
                 dict(messages=[{"role": "tool", "content": "x"}]), dict(messages=[{"role": ["user"], "content": "x"}]), dict(messages=[{"content": "x"}]),
                 dict(messages=[user([{"type": "image_url", "image_url": {}}])]), dict(messages=[{**user("x"), "name": "me"}]),
                 dict(messages=[user("a"), {"role": "assistant", "content": "b"}]), dict(messages=[user("a"), {"role": "assistant", "tool_calls": [1]}, user("b")]),
                 dict(messages=[user("a"), {"role": "assistant", "content": "b", "reasoning_content": 5}, user("c")]), dict(messages=[user("word " * 100)])]
        for body in cases:
            with self.subTest(body), self.assertRaises(chat.Refused):
                self.parse(**body)
        for body in (None, [], "x"):
            with self.assertRaises(chat.Refused):
                chat.parse(tokenizer, body, "nano", 100)

    def test_odd_values(self):
        """In every place. There is a request then or a refusal, and never an error of our own, which would leave the client without an answer."""
        odd = (None, True, 0, -1, 1, 10 ** 400, -10 ** 400, 0.5, 1e-320, float("inf"), float("nan"), "", "x", "\0", "\ud83d", [], [[]], [None], [0], ["x"], ["\ud83d"], [{}],
               {}, {"x": {}}, [{"type": "text", "text": 1}], [{"type": []}])
        bodies = [{k: v} for k in (*chat.KNOWN, *chat.HARMLESS, *chat.NEUTRAL, "\ud83d") for v in odd]
        bodies += [{"messages": [{"role": role, "content": "x", k: v}, user("x")]} for role in chat.MESSAGE_KEYS for k in ("role", "content", "reasoning_content", "\ud83d") for v in odd]
        bodies += [{"messages": [v, user("x")]} for v in odd]
        good = 0
        for body in bodies:
            with self.subTest(body):
                try:
                    self.parse(**body)
                    good += 1
                except chat.Refused:
                    pass
        self.assertGreater(good, 100)
        with self.assertRaisesRegex(chat.Refused, "half a character"):
            self.parse(messages=[user("climb \ud83e")])


class Choosing(unittest.TestCase):
    TOP = [(100 + n, 5.0 - n / 4) for n in range(20)]

    def test_twister(self):
        """The first and the ten thousandth number that the C++ standard names for mt19937."""
        r = chat.twister(5489)
        got = [r.getrandbits(32) for _ in range(10000)]
        self.assertEqual((got[0], got[-1]), (3499211612, 4123659995))

    def test_choice(self):
        self.assertEqual(chat.Sampler(1, 0, 1).choose(self.TOP), 100)
        self.assertEqual(chat.Sampler(1, 2, 0.01).choose(self.TOP), 100)
        self.assertEqual(chat.Sampler(1, 0, 1).choose(self.TOP, {100, 101}), 102)
        with self.assertRaises(chat.NoChoice):
            chat.Sampler(1, 0, 1).choose(self.TOP, set(range(200)))
        same = [chat.Sampler(9, 1, 0.9) for _ in range(2)]
        runs = [[s.choose(self.TOP) for _ in range(200)] for s in same]
        self.assertEqual(*runs)
        self.assertGreater(len(set(runs[0])), 5)
        # Nothing below the cut of top_p is ever taken.
        self.assertLessEqual(max(runs[0]), 109)
        self.assertEqual(chat.Sampler(1, 1, 1).choose(self.TOP, {t for t, _ in self.TOP[1:]}), 100, "the only one that is left")
        self.assertEqual({chat.Sampler(seed, 1, 0.5).choose([(1, 0.0), (2, 0.0)]) for seed in range(20)}, {1}, "that one alone is half of all")

    def test_model_that_is_sure(self):
        """One candidate is left, so nothing is drawn, and the next choice is as if there had been none before. The engine adds the shares up one after
        the other, and those of the others get lost beside the first one."""
        for others in (13.0, -300.0):
            for seed in range(20):
                with self.subTest(others=others, seed=seed):
                    s = chat.Sampler(seed, 1, 1)
                    self.assertEqual(s.choose([(1, 50.0), *((t, others) for t in range(2, 21))]), 1)
                    self.assertEqual(s.choose(self.TOP), chat.Sampler(seed, 1, 1).choose(self.TOP))


class Sending(unittest.TestCase):
    def test_characters_stay_whole(self):
        for text in ("climb 🧗 fast", "é…中文", "a\u0301"):
            data = text.encode()
            t, out = chat.Text(), []
            for b in data:
                out.append(t.push(bytes([b])))
            self.assertEqual("".join(out) + t.flush(), text)
            self.assertNotIn("\ufffd", "".join(out))
        t = chat.Text()
        self.assertEqual(t.push("x🧗".encode()[:-1]) + t.flush(), "x", "a character that was cut off")

    def test_nothing_waits_without_a_reason(self):
        """Only what can be the beginning of a stop text."""
        for stops, data, out in (((), b"x", "x"), (("STOP",), b"hello", "hello"), (("STOP",), b"hello S", "hello "), (("STOP",), b"hello SO", "hello SO")):
            with self.subTest(data):
                self.assertEqual(chat.Text(stops).push(data), out)

    def test_stop(self):
        """Every way to cut a text into pieces gives the same, and no piece shows a part of the stop text."""
        r = random.Random(3)
        for text, stops, want, stopped in (("hello </END> extra", ("</END>", "STOP"), "hello ", True), ("hello </EN d", ("</END>",), "hello </EN d", False),
                                           ("aabaabaac", ("aabaac",), "aab", True), ("one two three", ("two", "one two"), "", True),
                                           ("no stop", (), "no stop", False), ("ends with S", ("STOP",), "ends with S", False)):
            for _ in range(200):
                t, out, at = chat.Text(stops), "", 0
                while at < len(text) and not t.stopped:
                    n = r.randrange(1, 6)
                    out += t.push(text[at:at + n].encode())
                    self.assertTrue(want.startswith(out), (text, out))
                    at += n
                self.assertEqual((out + t.flush(), t.stopped), (want, stopped))


class Scores(unittest.TestCase):
    def test_printed_scores_come_back(self):
        import wire
        for text, bits in (("6.590846", 0x40D2E836), ("1e-45", 1), ("-0.1", 0xBDCCCCCD), ("3.4028235e38", 0x7F7FFFFF)):
            self.assertEqual(struct.unpack("<I", struct.pack("<f", wire.single(text)))[0], bits)
        for text in ("nan", "inf", "", "1_0", " 1", "0x10", "1e39", "1e999", ".5", "٣"):
            with self.assertRaises(wire.Broken):
                wire.single(text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
