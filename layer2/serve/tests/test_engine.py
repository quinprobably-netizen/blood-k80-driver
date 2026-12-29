"""The whole server on the real decoder, with the engine's random fixture model. Compared with the same engine driven by hand.

SERVE_ENGINE is a folder like the work folder of engine/check.sh: `scalar` (fitq-decode), and for the class Simulated also `fake`
(fitq-run linked with the test device), `simulator/` and `projection/`. The class Native needs `real`, which is fitq-run as it would run
on a card. No K80 takes part. The model's words are nonsense, but which ones come is fixed.
"""
import codecs
import errno
import json
import os
import shutil
import subprocess
import threading
import unittest
from pathlib import Path

from bench import HERE, REAL, Bench, Watched, alive, sha, until
from test_native import Board
from test_server import Served

import chat
import session as sessions
import settings
import wire

ENGINE = Path(os.environ["SERVE_ENGINE"])
SCALAR = ENGINE / "scalar"
WORKER = ENGINE / "real"
MODEL = Path(os.environ["SERVE_SCRATCH"]) / "fixture"
FORMATS = "12 14 16 20 32 36 40 44 48".split()
PROMPT = [1, 3, 80, 90, 7, 200, 41, 60, 61, 62, 4]
TINY = {"name": "tiny", "config": str(MODEL / "config.json"), "index": str(MODEL / "index"), "root": str(MODEL)}
CHOICES = [(0, 1), (0.6, 0.95), (1, 1), (2, 0.5), (0.05, 0.99)]


def setUpModule():
    shutil.rmtree(MODEL, True)
    MODEL.mkdir()
    subprocess.run([SCALAR, "fixture", str(MODEL), "174", *FORMATS], check=True, timeout=60)


class Direct:
    """fitq-decode without anything of ours in between."""

    def __init__(self, test):
        self.p = subprocess.Popen([SCALAR, "serve", MODEL / "config.json", MODEL / "index", MODEL], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        test.addCleanup(self.stop)
        test.assertTrue(self.p.stdout.readline().startswith("READY cpu "))

    def stop(self):
        self.p.stdin.close()
        self.p.wait(10)
        self.p.stdout.close()

    def ask(self, command, *words):
        self.p.stdin.write(" ".join(map(str, (command, *words))) + "\n")
        return self.p.stdout.readline().split()

    def top(self, command, *tokens):
        words = self.ask(command, *tokens)
        assert words[0] == "TOP", words
        return [(int(t), wire.single(s)) for t, s in zip(words[5::2], words[6::2])]


class Engine:
    """What has to hold for either worker."""
    answers = 12  # tokens
    prompt = PROMPT
    choices = CHOICES

    def setUp(self):
        super().setUp()
        self.limits.update(load=60, first=300, step=120, batch=300, quit=60)
        self.row.update(model=TINY)
        self.outfit()

    def tokens(self):
        return chat.Tokenizer(self.at / "tokenizer.json", self.row["tokenizer"]["sha256"], 256)

    def expected(self, body):
        """(reasoning, content, finish) of a request, from the engine by hand and the choice of chat.py."""
        t = self.tokens()
        r = chat.parse(t, body, "tiny", 80)
        d, sampler = Direct(self), chat.Sampler(r.seed, r.temperature, r.top_p)
        top, thinking, texts, finish = d.top("PROMPT", *r.prompt), False, {True: b"", False: b""}, "length"
        for n in range(r.most):
            token = sampler.choose(top, t.controls - {t.end, t.unthink if thinking else t.think})
            if token == t.end:
                finish = "stop"
                break
            if token in (t.think, t.unthink):
                thinking = token == t.think
            else:
                texts[thinking] += t.piece(token)
            if n + 1 < r.most:
                top = d.top("STEP", token)
        # A character that was cut off at the end is dropped, a broken one in the middle is replaced.
        words = {k: codecs.utf_8_decode(v, "replace", False)[0] for k, v in texts.items()}
        return words[True], words[False], finish

    def test_forced_job(self):
        """One guarded worker, no sampling, and the last forced token gets a score too."""
        import forced
        self.limits["chunk"] = 2
        path = self.lay()
        prompt, continuation = [7, 15, 9], [4, 13]
        direct = Direct(self)
        expected = [direct.top("PROMPT", *prompt)] + [direct.top("STEP", t) for t in continuation]
        result = forced.run(path, prompt, continuation)
        self.assertEqual(result["tops"], expected)
        self.assertEqual((result["read"], result["write"], result["chunk"]), (3, 2, 2))
        self.assertEqual(result["mode"], self.row["mode"])
        for field in ("read_s", "write_s"):
            self.assertGreater(result[field], 0)
        self.clean()

    def test_scores_and_choices(self):
        """The same twenty candidates after each token, and GENERATE's own choice, for prompts read in one piece or in several."""
        path = self.lay()
        d = Direct(self)
        s = sessions.Session(path, settings.load(path))
        self.addCleanup(s.close)
        for n, (temperature, top_p) in enumerate(self.choices):
            seed = 1000 + n
            d.ask("PROMPT", *self.prompt[n:])
            want = d.ask("GENERATE", self.answers, temperature, top_p, seed)
            self.assertEqual((want.pop(0), len(want)), ("TOKENS", self.answers))
            top, got, sampler = d.top("PROMPT", *self.prompt[n:]), [], chat.Sampler(seed, temperature, top_p)
            with s.turn() as worker:
                worker.s.limits.__dict__["chunk"] = (16, 4, 3, 1, 5)[n]
                known, mine = worker.read(self.prompt[n:])
                self.assertEqual(known, 0)
                for _ in range(self.answers):
                    self.assertEqual(mine, top)
                    got.append(sampler.choose(mine))
                    mine, top = worker.step(got[-1]), d.top("STEP", got[-1])
            self.assertEqual(got, list(map(int, want)), (temperature, top_p))
        s.close()
        self.assertEqual((s.health()["last_session"]["end"], s.trouble), ("DONE", None))
        self.clean()

    def lose_the_lease(self, order):
        s = Served(self, self.lay())
        worker = self.pid()
        body = {"seed": 5, "max_tokens": 70, "reasoning_effort": "none", "temperature": 1.5}
        threading.Timer(0.8, self.order, (order,)).start()
        status, row = s.chat(**body)
        self.assertEqual((status, list(row)), (503, ["error"]), row)
        self.assertRegex(row["error"]["message"], "lease|supervisor")
        self.assertFalse(alive(worker))
        self.assertEqual(self.latch()["state"], "tripped")
        self.assertEqual(s.end(), 1)

    def pid(self):
        """The worker is the guard's child that isn't the supervisor."""
        for stat in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                words = stat.read_bytes().split(b"\0")
            except OSError:
                continue
            if words[0] == os.fsencode(self.binary) and b"serve" in words and os.fsencode(self.row["model"]["root"]) in words and self.belongs(int(stat.parent.name)):
                return int(stat.parent.name)
        raise AssertionError("no worker")

    def belongs(self, pid):
        try:
            return b"NANO_GUARD_FD=" in Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            return False


class Scalar(Engine, Bench):
    def outfit(self):
        self.binary = SCALAR
        self.row.update(mode="scalar", worker={"path": str(SCALAR), "sha256": sha(SCALAR)})
        del self.row["devices"]

    def clean(self):
        pass

    def test_forced_bad_request(self):
        import forced
        path = self.lay(latch=False)
        for prompt, continuation in (([], [1]), ([1], []), ([1], [True]), ([1], [-1]), ([256], [1]), ([0], [1] * 17920)):
            with self.assertRaises(ValueError):
                forced.run(path, prompt, continuation)
        self.assertFalse((self.at / "latch").exists())

    def test_forced_unclean_exit(self):
        import forced
        from unittest.mock import patch
        path = self.lay()
        # Session.close swallows Unavailable. A failed terminal receipt must still veto timings.
        with patch.object(sessions.Session, "health", return_value={"last_session": {"end": "FAILED"}}):
            with self.assertRaisesRegex(sessions.Unavailable, "clean shutdown"):
                forced.run(path, [7], [9])

    def test_follow_up_reuse(self):
        """Compare continuation, replay and an edit against a fresh decode at each turn."""
        self.limits["chunk"] = 4
        path = self.lay()
        session = sessions.Session(path, settings.load(path))
        self.addCleanup(session.close)
        fresh = Direct(self)
        prefix = list(range(50, 66))
        longer = prefix + [120, 121]
        edited = prefix[:-1] + [114, 120, 121]
        for tokens, reused in ((prefix, 0), (longer, 16), (longer, 18), (edited, 0)):
            with self.subTest(length=len(tokens), reused=reused), session.turn() as worker:
                self.assertEqual(worker.read(tokens), (reused, fresh.top("PROMPT", *tokens)))
        session.close()
        last = session.health()["last_session"]
        # Four initial chunks, one extension, no work on replay, five chunks after the edit.
        self.assertEqual((last["end"], last["operations"], last["tokens"]), ("DONE", 10, 16 + 2 + 18))
        self.assertEqual(self.latch()["state"], "armed")

    def test_replace_suffix(self):
        """Two edits at a saved position, after generation and after a cancelled multi-chunk edit."""
        self.row["prefix_reuse"] = True
        self.limits["chunk"] = 4
        path = self.lay()
        s = sessions.Session(path, settings.load(path))
        self.addCleanup(s.close)
        d = Direct(self)
        prefix = list(range(50, 65))
        mark = len(prefix)
        with s.turn() as w:
            original = prefix + [65, 120, 121]
            self.assertEqual(w.read(original, mark=mark), (0, d.top("PROMPT", *original)))
            self.assertEqual(w.step(201), d.top("STEP", 201))
        with s.turn() as w:
            first = prefix + [114, 120, 121]
            self.assertEqual(w.read(first, mark=mark), (mark, d.top("PROMPT", *first)))
        with s.turn() as w:
            partial = prefix + [150] * 9
            self.assertIsNone(w.read(partial, lambda: len(w.fed) == mark + 4, mark=mark)[1])
            self.assertEqual(w.fed, partial[:mark + 4])
        with s.turn() as w:
            second = prefix + [115] * 6
            top = d.top("PROMPT", *second)
            self.assertEqual(w.read(second, mark=mark), (mark, top))
            self.assertEqual(w.read(second, mark=mark), (len(second), top))
            changed = [49, *second[1:]]
            self.assertEqual(w.read(changed, mark=mark), (0, d.top("PROMPT", *changed)))
        s.close()
        last = s.health()["last_session"]
        self.assertEqual((last["end"], last["tokens"]), ("DONE", 18 + 1 + 3 + 4 + 6 + 21))
        self.assertEqual(self.latch()["state"], "armed")

    def test_edit_over_http(self):
        """The client supplies only chat text. The cached count is the saved prefix in encoded tokens."""
        self.row["prefix_reuse"] = True
        self.limits["chunk"] = 3
        s = Served(self, self.lay())
        t = self.tokens()
        for system, text, reuse in (("short", "blue", False), ("short", "red", True), ("other", "red", False)):
            body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
                    "seed": 5, "max_tokens": 3, "reasoning_effort": "none", "temperature": 0}
            prompt = chat.parse(t, body, "tiny", 80).prompt
            mark = len(prompt) - prompt[::-1].index(t.control("[INST]"))
            want = self.expected(body)
            status, row = s.chat(**body)
            self.assertEqual(status, 200, row)
            choice = row["choices"][0]
            msg = choice["message"]
            self.assertEqual((msg.get("reasoning_content", ""), msg["content"], choice["finish_reason"]), want)
            self.assertEqual(row["usage"]["prompt_tokens_details"]["cached_tokens"], mark if reuse else 0)
        self.assertEqual(s.end(), 0, s.words())
        self.assertEqual(self.latch()["state"], "armed")

    def test_chat(self):
        s = Served(self, self.lay())
        body = {"messages": [{"role": "user", "content": "hi"}], "seed": 5, "max_tokens": self.answers, "reasoning_effort": "none", "temperature": 0.9}
        want = self.expected(body)
        status, row = s.chat(**body)
        self.assertEqual(status, 200, row)
        choice = row["choices"][0]
        self.assertEqual((choice["message"].get("reasoning_content", ""), choice["message"]["content"], choice["finish_reason"]), want)
        self.assertEqual((row["x_k80"]["mode"], row["x_k80"]["telemetry"]), (self.row["mode"], "synthetic"))
        events = s.stream(**body)
        self.assertEqual(events[-1], "[DONE]")
        deltas = [e["choices"][0]["delta"] for e in events[:-1]]
        self.assertEqual(("".join(x.get("reasoning_content", "") for x in deltas), "".join(x.get("content", "") for x in deltas),
                          events[-2]["choices"][0]["finish_reason"]), want)
        self.assertEqual(s.end(), 0, s.words())
        self.assertEqual(self.latch()["state"], "armed")

    def test_context_to_the_end(self):
        """The last token that fits is answered, and the worker is still well."""
        s = Served(self, self.lay())
        body = {"messages": [{"role": "user", "content": "x" * 70}], "seed": 6, "reasoning_effort": "none"}
        self.assertEqual(s.chat(**body, max_tokens=8)[0], 400)
        want = self.expected({**body, "temperature": 0})
        status, row = s.chat(**body)
        self.assertEqual((status, row["choices"][0]["message"]["content"], row["choices"][0]["finish_reason"]), (200, *want[1:]))
        self.assertEqual(row["usage"]["prompt_tokens"], 73)
        self.assertEqual(s.chat(**body, max_tokens=1)[0], 200)
        self.assertEqual(s.end(), 0, s.words())

    def test_lease_lost(self):
        self.lose_the_lease("breach")

    def test_lease_frozen(self):
        self.lose_the_lease("freeze")


class Simulated(Engine, Bench):
    """fitq-run with every launch computed by the CPU interpreter from the machine code. A token takes many seconds, so these are short,
    and the edges of the context are left to the scalar worker."""
    answers = 2
    prompt = PROMPT[:3]
    choices = [(0.9, 1)]

    def outfit(self):
        self.binary = ENGINE / "fake"
        self.row.update(mode="simulated", worker={"path": str(self.at / "simulated.py"), "sha256": sha(HERE / "simulated.py")})
        shutil.copy(HERE / "simulated.py", self.at)
        self.plan()

    def plan(self, faults="", **env):
        (self.at / "simulated.json").write_text(json.dumps({"binary": str(ENGINE / "fake"), "device": str(ENGINE / "simulator/device.py"),
                                                            "record": str(self.at / "record"), "environment": {"FITQ_TEST_FAULTS": faults, **env}}))

    def record(self):
        """What the card saw. It writes that when its worker has ended."""
        def whole():
            try:
                return json.loads((self.at / "record").read_text())
            except ValueError:
                return None
        until(whole, 60)
        row = whole()
        self.assertEqual(row["unfired"], [], "a fault that never came")
        return row["launches"]

    def clean(self):
        launches = self.record()
        self.assertTrue(launches and all(x["error"] is None for x in launches))
        self.assertEqual({x["die"] for x in launches}, {0, 1}, "both dies had work")
        words = (self.at / "server.err").read_text() if (self.at / "server.err").exists() else None
        if words is not None:
            self.assertIn("left: files 0, channels 0, handles 0, card maps 0, cpu maps 0", words)
            self.assertIn("after hang 0, nonsense 0", words)

    def test_forced_corruption(self):
        import forced
        self.row["worker"].update(exact=True, fuse_pairs=True)
        result = forced.run(self.lay(), [7, 15], [9])
        self.assertEqual(len(result["tops"]), 2)
        launches = self.record()
        last = max(i for i, launch in enumerate(launches) if launch["kind"] == "project")
        (self.at / "record").unlink()
        self.plan(f"{last}:after:y:0:0")
        with self.assertRaises(sessions.Unavailable):
            forced.run(self.lay(), [7, 15], [9])
        self.assertTrue(self.record()[last]["faults"])
        self.assertEqual(self.latch()["state"], "tripped")

    def test_chat(self):
        """Replay a one-token answer. Only the first request has to compute the prompt."""
        body = {"messages": [{"role": "user", "content": "x"}], "seed": 42, "max_tokens": 1,
                "reasoning_effort": "none", "temperature": 0}
        want = self.expected(body)
        s = Served(self, self.lay())
        for repeat in (False, True):
            status, row = s.chat(**body)
            self.assertEqual(status, 200, (row, s.words()))
            choice = row["choices"][0]
            msg = choice["message"]
            self.assertEqual((msg.get("reasoning_content", ""), msg["content"], choice["finish_reason"]), want)
            self.assertEqual((row["x_k80"]["mode"], row["x_k80"]["telemetry"]), ("simulated", "synthetic"))
            usage = row["usage"]
            self.assertEqual(usage["completion_tokens"], 1)
            self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"] if repeat else 0)
        self.assertEqual(s.end(), 0, s.words())
        self.assertEqual(self.latch()["state"], "armed")
        self.clean()

    def test_answer_and_its_faults(self):
        """A good answer first. The number of its launches then says where the last step is, so that a fault in it comes after the
        first token is out. With this seed that token is a whole character. Half of one would rightly not be sent."""
        body = {"seed": 4, "max_tokens": 2, "reasoning_effort": "none", "temperature": 0.9}
        hi = {"messages": [{"role": "user", "content": "hi"}], **body}
        want, first = self.expected(hi), self.expected({**hi, "max_tokens": 1})[1]
        self.assertTrue(first and want[1] != first)
        s = Served(self, self.lay())
        events = s.stream(**body)
        deltas = [e["choices"][0]["delta"] for e in events[:-1]]
        self.assertEqual((events[-1], events[-2]["choices"][0]["finish_reason"], events[-2]["x_k80"]["mode"]), ("[DONE]", want[2], "simulated"))
        self.assertEqual(tuple("".join(d.get(k, "") for d in deltas) for k in ("reasoning_content", "content")), want[:2])
        self.assertEqual(s.end(), 0, s.words())
        self.assertEqual(self.latch()["state"], "armed")
        self.clean()
        last = len(self.record()) - 1
        for faults, stream in ((f"{last}:partial:0", True), ("0:fault", False)):
            with self.subTest(faults):
                for f in ("latch", "record", "server.err"):
                    (self.at / f).unlink()
                self.plan(faults)
                s = Served(self, self.lay())
                worker = self.pid()
                if stream:
                    events = s.stream(**body)
                    self.assertNotIn("[DONE]", events)
                    self.assertIn("error", events[-1])
                    self.assertTrue(all(e["choices"][0]["finish_reason"] is None for e in events[:-1]), events)
                    self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]), first, "what came before the fault")
                    self.assertIn("Unwritten", s.words())
                else:
                    status, row = s.chat(**body)
                    self.assertEqual((status, list(row)), (503, ["error"]), row)
                self.assertFalse(alive(worker))
                self.assertEqual((self.latch()["state"], self.latch()["reason"]), ("tripped", "worker"))
                self.assertEqual(s.chat(**body)[0], 503)
                self.assertEqual(s.end(), 1)
                self.record()

    def test_lease_frozen(self):
        """The worker and the guard both see this one, at about the same time. Whoever is first, the lease is named as the reason."""
        self.lose_the_lease("freeze")
        self.assertEqual(self.latch()["reason"], "lease")

    def test_native_worker_without_a_lease(self):
        """fitq-run itself refuses, so a guard that forgot the lease would get no answer either."""
        r = subprocess.run([self.binary, "serve", "/fake/nouveau", "/fake/peer", MODEL / "config.json", MODEL / "index", MODEL, settings.FLAG], input=b"QUIT\n",
                           capture_output=True, timeout=30, env={"LC_ALL": "C"})
        self.assertEqual((r.returncode, r.stdout), (2, b""))


if WORKER.exists():
    class Native(Board):
        """fitq-run itself, started by the guard as for a card, with a model that it can read. The nodes are the null and zero devices."""

        def test_nodes_that_are_no_card(self):
            """It takes the lease and the names of the dies, reads the model, opens the first node and asks no more, because that belongs to no
            graphics driver. No sandbox can make one that does. So this is as far as it gets without a card."""
            self.limits.update(load=60)
            self.row.update(model=TINY, worker={"path": str(WORKER), "sha256": sha(WORKER)})
            g = self.native()
            self.assertTrue(g.line().startswith("ADMITTED "))
            row = g.end("ABORT", 3)
            self.assertEqual(row["reason"], "worker", row)
            self.assertRegex(row["detail"], rf"exit status 1: fitq: opening .*Refused {{ 0: {errno.ENODEV} }}")
            self.assertEqual(self.latch()["state"], "tripped", "it had opened a node")


if REAL:
    class Supervised(Watched, Simulated):
        """All the programs that a card would have around it, and no card: k80-supervisor on a synthetic board, the guard, fitq-run, the server.
        The lease allows 30 to 44 percent of the time, and the worker waits for the rest. A token takes about three times as long, so there
        are two of them."""
        test_scores_and_choices = test_chat = test_answer_and_its_faults = test_lease_frozen = test_native_worker_without_a_lease = None
        test_forced_job = test_forced_corruption = None  # exercised by Simulated without the extra pacing delay

        def order(self, name):
            self.strike(name)

        def test_replace_suffix(self):
            """Overwrite the last row twice on the simulated card and compare every candidate with a fresh CPU decode."""
            self.row["prefix_reuse"] = True
            self.row["worker"].update(video_weights=True, video_kv=True, fuse_pairs=True, copy_engine=True)
            self.plan(FAKE_DRM_BAR="none")
            path = self.lay()
            s = sessions.Session(path, settings.load(path))
            self.addCleanup(s.close)
            d = Direct(self)
            for token, reused in ((80, 0), (90, 2), (80, 2)):
                prompt = [1, 3, token]
                with s.turn() as w:
                    self.assertEqual(w.read(prompt, mark=2), (reused, d.top("PROMPT", *prompt)))
            s.close()
            last = s.health()["last_session"]
            self.assertEqual((last["end"], last["tokens"], s.trouble), ("DONE", 5, None))
            self.assertEqual(self.latch()["state"], "armed")
            self.clean()

        def test_answer(self):
            """The scores of the scalar decoder, the same again from memory without a launch, and a clean end under a lease that is still good."""
            self.row["worker"].update(video_weights=True, video_kv=True, fuse_pairs=True, copy_engine=True)
            self.plan(FAKE_DRM_BAR="none")
            path = self.lay()
            want = Direct(self).top("PROMPT", *PROMPT[:2])
            s = sessions.Session(path, settings.load(path))
            self.addCleanup(s.close)
            with s.turn() as worker:
                self.assertEqual(worker.read(PROMPT[:2]), (0, want))
                self.assertEqual(worker.read(PROMPT[:2]), (2, want))
            s.close()
            last = s.health()["last_session"]
            self.assertEqual((last["end"], last["operations"], last["tokens"], s.trouble), ("DONE", 1, 2, None))
            self.assertIn(last["lowest_pace"], range(30, 45))
            self.assertEqual(self.latch()["state"], "armed")
            self.clean()
            launches = self.record()
            # Check what the supervised worker submitted, including options
            # that cannot be inferred from a numerically correct answer.
            paired = [v for v in launches if v["kind"] == "project" and len(v["tokens"]) == 2]
            self.assertEqual({v["die"] for v in paired}, {0, 1})
            self.assertTrue(all("streams" in v["video"] for v in paired))
            self.assertTrue(any(v["kind"] == "dot" and "streams" in v["video"] for v in launches))

        def test_lease_that_ends_in_an_answer(self):
            for name, words in (("stopped", "lease is [0-9]+ ms old"), ("temperature", "die.* at 45000 and 71000 mC"), ("driver hangs", "die 1 temp1_input didn't come back")):
                with self.subTest(name):
                    self.setUp()
                    self.lose_the_lease(name)
                    self.assertRegex(json.dumps(self.latch()), words)


if __name__ == "__main__":
    unittest.main(verbosity=2)
