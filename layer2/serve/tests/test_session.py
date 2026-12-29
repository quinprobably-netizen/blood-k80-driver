"""The server's side of the guard, with the scripted worker."""
import json
import os
import queue
import random
import select
import signal
import sys
import threading
import time
import unittest
from unittest import mock

from bench import Bench, alive, until

import session as sessions
import settings


class Sessions(Bench):
    def session(self):
        path = self.lay()
        s = sessions.Session(path, settings.load(path))
        self.addCleanup(s.close)
        return s

    def commands(self):
        return [(r["command"], r["tokens"]) for r in self.log("operation")]

    def saving(self):
        """A session whose worker may save a place."""
        self.row["prefix_reuse"] = True
        return self.session()

    def lines(self):
        """The operations as the worker got them, with the mark in front of the number of new tokens."""
        return [" ".join(map(str, (r["command"], *(r["mark"] or ()), f"+{r['tokens']}"))) for r in self.log("operation")]

    def test_a_conversation_goes_on(self):
        self.limits["chunk"] = 4
        s = self.session()
        prompt = list(range(50, 59))
        with s.turn() as worker:
            known, top = worker.read(prompt)
            self.assertEqual((known, top[0]), (0, (100, 9.5)))
            worker.step(100)
        self.assertEqual(self.commands(), [("FIRST", 4), ("PUSH", 4), ("STEP", 1), ("STEP", 1)])
        with s.turn() as worker:
            self.assertEqual(worker.read(prompt + [100, 60, 61])[0], 10)
            self.assertEqual(worker.read(prompt + [100, 60, 61])[0], 12)
        self.assertEqual(self.commands()[4:], [("MORE", 2)], "the same tokens again need no work")
        with s.turn() as worker:
            self.assertEqual(worker.read(prompt)[0], 0, "a shorter one begins again")
            self.assertEqual(worker.read([50, 51, 52])[0], 0)
        self.assertEqual(self.commands()[5:], [("FIRST", 4), ("PUSH", 4), ("STEP", 1), ("PROMPT", 3)])
        self.assertEqual(s.health()["tokens"], 3)
        s.close()
        self.assertEqual(self.latch()["state"], "armed")
        self.assertEqual(s.health()["last_session"]["operations"], 9)

    def test_a_different_conversation(self):
        """As long as the last one, or longer, and yet another. The worker has to forget."""
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51, 52])
            self.assertEqual(worker.read([50, 60, 52, 53])[0], 0)
            self.assertEqual(worker.read([51, 60, 52, 53, 54])[0], 0)
        self.assertEqual(self.commands(), [("PROMPT", 3), ("PROMPT", 4), ("PROMPT", 5)])

    def test_cancelled_prompt(self):
        self.limits["chunk"] = 4
        s = self.session()
        asked = []
        with s.turn() as worker:
            known, top = worker.read(range(50, 65), lambda: asked.append(1) or len(asked) > 2)
            self.assertIsNone(top)
            self.assertEqual(worker.fed, list(range(50, 58)))
            self.assertEqual(worker.read(range(50, 58))[0], 0, "what has no candidates can't be taken up again")
            self.assertEqual(worker.read(range(50, 60))[0], 8)
            self.assertEqual(worker.read(range(50, 60), lambda: True), (10, None), "nobody is there for the remembered answer")

    def test_edits(self):
        """Another last question behind the same conversation. Only that is read, however often somebody changes it, and after each answer. The
        worker says itself what it holds then."""
        self.limits["chunk"] = 4
        s = self.saving()
        prompt = list(range(50, 59))
        with s.turn() as worker:
            self.assertEqual(worker.read(prompt, mark=6)[0], 0)
            worker.step(100)
        self.assertEqual(self.lines(), ["FIRST +4", "PUSH +2", "MARK 1 6 +0", "MORE +3", "STEP +1"], "an operation ends where the question begins")
        for question, lines in (([70, 71, 72], ["EDIT 1 6 +3"]), ([70], ["EDIT 1 6 +1"]), ([57], ["EDIT 1 6 +1"]),
                                (range(70, 80), ["EDITPUSH 1 6 +4", "PUSH +4", "MORE +2"]), (range(80, 85), ["EDITPUSH 1 6 +4", "STEP +1"]),
                                ([56, 57, 58], ["EDIT 1 6 +3"])):
            edited, before = prompt[:6] + list(question), len(self.lines())
            with self.subTest(question), s.turn() as worker:
                known, top = worker.read(edited, mark=6)
                self.assertEqual((known, top[0], worker.fed), (6, (100, 9.5), edited))
                self.assertEqual((self.lines()[before:], self.log("operation")[-1]["fed"]), (lines, edited))
                self.assertEqual(worker.read(edited, mark=6)[0], len(edited), "the same again needs no work")
                worker.step(100)
                self.assertEqual(self.lines()[before:], lines + ["STEP +1"])
                self.assertEqual(worker.read(edited, mark=6)[0], 6, "and after an answer it is read from the place again")
                self.assertEqual(self.lines()[before + len(lines) + 1:], lines)
                worker.step(100)
        s.close()
        self.assertEqual((self.latch()["state"], s.health()["last_session"]["end"]), ("armed", "DONE"))

    def test_edits_that_nobody_wants(self):
        """The server says where the question begins, and the configuration doesn't let the worker save that. Then each line is what it was
        before there were marks."""
        self.limits["chunk"] = 4
        s = self.session()
        with s.turn() as worker:
            worker.read(range(50, 59), mark=6)
            self.assertEqual(worker.read([*range(50, 56), 70, 71, 72], mark=6)[0], 0)
        self.assertEqual(self.lines(), 2 * ["FIRST +4", "PUSH +4", "STEP +1"])

    def test_edit_of_an_earlier_question(self):
        """The conversation goes on, and so does the place. What comes before it can't be changed without a new beginning, even if all behind that
        is the same, and the place gets another number then. One prompt can change a question and ask the next one."""
        self.limits["chunk"] = 4
        s = self.saving()
        first = list(range(50, 59))
        with s.turn() as worker:
            worker.read(first, mark=6)
            worker.step(100)
            later = first + [100, 2, 3, 60, 61]
            for prompt, mark, known, lines in ((later, 12, 10, ["PUSH +2", "MARK 2 12 +0", "MORE +2"]),
                                               (later[:12] + [70, 71, 72], 12, 12, ["EDIT 2 12 +3"]),
                                               (later[:6] + [90] + later[7:], 12, 0, ["FIRST +4", "PUSH +4", "PUSH +4", "MARK 3 12 +0", "MORE +2"]),
                                               (first[:6] + [90, 91], 6, 0, ["FIRST +4", "PUSH +2", "MARK 4 6 +0", "MORE +2"]),
                                               (first[:6] + [90, 92, 2, 3, 60, 61], 10, 6, ["EDITPUSH 4 6 +4", "MARK 5 10 +0", "MORE +2"]),
                                               (first[:6] + [90, 92, 2, 3, 70], 10, 10, ["EDIT 5 10 +1"])):
                with self.subTest(lines):
                    before = len(self.lines())
                    self.assertEqual(worker.read(prompt, mark=mark)[0], known)
                    self.assertEqual((self.lines()[before:], self.log("operation")[-1]["fed"]), (lines, prompt))

    def test_place_at_the_end(self):
        """An edit has to have tokens. A prompt that ends where the saved place is has none left, so it is read from the beginning, and nothing is
        saved where nothing follows. Nor is anything saved at a place that no prompt has."""
        s = self.saving()
        prompt = list(range(50, 59))
        with s.turn() as worker:
            for mark in (0, 6, 7, None):
                worker.read(prompt[:6], mark=mark)
            self.assertEqual(self.lines(), ["PROMPT +6"])
            self.assertEqual(worker.read(prompt, mark=6)[0], 6)
            worker.step(100)
            self.assertEqual(worker.read(prompt[:6], mark=6)[0], 0)
            self.assertEqual(worker.read(prompt[:5] + [70], mark=5)[0], 0, "shorter than the saved place, and other tokens")
            self.assertEqual(worker.read(prompt[:5], mark=2)[0], 0, "shorter than the saved place")
            self.assertEqual(worker.read(prompt[:5] + [80], mark=5)[0], 5)
        self.assertEqual(self.lines()[1:], ["MARK 1 6 +0", "MORE +3", "STEP +1", "PROMPT +6", "FIRST +5", "MARK 2 5 +0", "STEP +1",
                                            "FIRST +2", "MARK 3 2 +0", "MORE +3", "MARK 4 5 +0", "STEP +1"])

    def test_cancelled_edits(self):
        """A client can leave before the place is saved, right after that, in the middle of its question or before that. What the worker has read by
        then counts for the next one, and the place stays as long as nobody begins again."""
        prompt, long = list(range(50, 59)), [*range(50, 56), *range(70, 80)]

        def after(n):
            """A client that has left by the time n operations are done."""
            left = iter(n * [False])
            return lambda: next(left, True)

        for n, lines in ((2, []), (3, ["MARK 1 6 +0"])):
            with self.subTest("around the place", operations=n):
                self.setUp()
                self.limits["chunk"] = 4
                s = self.saving()
                with s.turn() as worker:
                    self.assertEqual(worker.read(prompt, after(n), mark=6), (0, None))
                    self.assertEqual((worker.fed, self.lines()), (prompt[:6], ["FIRST +4", "PUSH +2", *lines]))
                    self.assertEqual(worker.read(prompt[:6] + [70], mark=6)[0], 6)
                    self.assertEqual(self.lines()[2:], ["MARK 1 6 +0", "STEP +1"], "saved once, and there is nothing to go back over")
                    self.assertEqual(worker.read(prompt, mark=6)[0], 6)
                    self.assertEqual((self.lines()[4:], worker.fed), (["EDIT 1 6 +3"], prompt))
        with self.subTest("in the question"), s.turn() as worker:
            self.assertEqual(worker.read(long, after(1), mark=6), (6, None))
            self.assertEqual((worker.fed, worker.top), (long[:10], None))
            self.assertEqual(worker.read(long, mark=6)[0], 10, "the same client asks again")
            self.assertEqual(self.lines()[5:], ["EDITPUSH 1 6 +4", "PUSH +4", "MORE +2"])
            self.assertEqual(worker.read(long[:6] + [80] * 9, after(1), mark=6), (6, None))
            self.assertEqual(worker.read(prompt, mark=6)[0], 6, "somebody else asks another question")
            self.assertEqual(self.lines()[8:], ["EDITPUSH 1 6 +4", "EDIT 1 6 +3"])
        with self.subTest("before it"), s.turn() as worker:
            self.assertEqual(worker.read(long, lambda: True, mark=6), (6, None))
            self.assertEqual((worker.fed, self.lines()[10:]), (prompt, []), "nothing has been sent")
            self.assertEqual(worker.read(prompt, mark=6)[0], 9)
            self.assertEqual(worker.read(long, mark=6)[0], 6)
            self.assertEqual(self.lines()[10:], ["EDITPUSH 1 6 +4", "PUSH +4", "MORE +2"])
        self.assertEqual(self.log("operation")[-1]["fed"], long)

    def test_any_order_of_prompts(self):
        """Questions, places and clients that leave, all at random, and few different tokens, so that many prompts begin alike. After each of them the
        worker holds what the session believes, and has read as many tokens as weren't called known."""
        self.limits["chunk"] = 3
        s, r, last, cut = self.saving(), random.Random(7), [], 0
        with s.turn() as worker:
            for n in range(200):
                cut = r.choice((cut, r.randrange(len(last) + 1)))  # the same question changes, or the conversation somewhere else
                prompt = (last[:cut] + r.choices((50, 51), k=r.randrange(1, 9)))[:20]
                mark, left = r.choice((cut, cut, r.randrange(22))), iter(r.randrange(12) * [False])
                before = len(self.log("operation"))
                with self.subTest(n=n, prompt=prompt, mark=mark):
                    known, top = worker.read(prompt, lambda: next(left, True), mark=mark)
                    if top is not None and r.random() < 0.5:
                        worker.step(100)
                        self.assertEqual(worker.fed, prompt + [100])
                    rows = self.log("operation")
                    self.assertEqual(rows[-1]["fed"] if rows else [], worker.fed)
                    self.assertEqual(worker.fed[:known], prompt[:known])
                    if top is not None:
                        self.assertEqual(worker.fed[:len(prompt)], prompt)
                        self.assertEqual(sum(x["tokens"] for x in rows[before:]), len(worker.fed) - known)
                    last = worker.fed
        commands = [x["command"] for x in self.log("operation")]
        self.assertGreater(min(commands.count(c) for c in ("MARK", "EDIT", "EDITPUSH", "FIRST", "PROMPT", "PUSH")), 5, "every way was taken")
        s.close()
        self.assertEqual((s.trouble, self.latch()["state"]), (None, "armed"))

    def test_place_of_a_worker_that_is_gone(self):
        """The next worker has saved nothing. Its places get numbers that the last one didn't use, so that no mix-up can go back to a wrong one."""
        self.limits["idle"] = 0.3
        s = self.saving()
        prompt = list(range(50, 59))
        with s.turn() as worker:
            worker.read(prompt, mark=6)
        until(lambda: s.health()["state"] == "closed")
        with s.turn() as worker:
            self.assertEqual(worker.read(prompt[:6] + [70, 71], mark=6)[0], 0)
            self.assertEqual(worker.read(prompt, mark=6)[0], 6)
        self.assertEqual(self.lines(), ["FIRST +6", "MARK 1 6 +0", "MORE +3", "FIRST +6", "MARK 2 6 +0", "MORE +2", "EDIT 2 6 +3"])

    def test_place_after_a_fault(self):
        """The worker fails while it saves the place, or while it goes back to it. Nothing is left that a next request could take for good."""
        prompt = list(range(50, 59))
        for command, question in (("MARK", None), ("EDIT", [70, 71]), ("EDITPUSH", range(70, 90))):
            for trouble in ("error", "exit 1", "position"):
                with self.subTest(command=command, trouble=trouble):
                    self.setUp()
                    self.worker["trouble"] = {command: trouble}
                    s = self.saving()
                    with s.turn() as worker:
                        if question:
                            worker.read(prompt, mark=6)
                        with self.assertRaises(sessions.Unavailable):
                            worker.read(prompt[:6] + list(question or [70]), mark=6)
                        self.assertEqual((worker.fed, worker.top, worker.saved), ([], None, None))
                    self.assertEqual((s.health()["state"], self.latch()["state"]), ("fault", "tripped"))
                    with self.assertRaises(sessions.Unavailable):
                        with s.turn():
                            self.fail("another worker was started")
                    self.assertEqual(self.log("operation")[-1]["command"], command)

    def test_one_at_a_time(self):
        s = self.session()
        with s.turn():
            with self.assertRaises(sessions.Busy):
                with s.turn():
                    pass
            self.assertEqual(s.health()["state"], "busy")
        self.assertEqual(s.health()["state"], "ready")

    def paused(self):
        """The idle watch takes the worker for a moment, five times a second. This moment lasts until go() is called."""
        real, looking, go = select.select, threading.Event(), threading.Event()

        def select_(*a):
            if threading.current_thread().name == "idle":
                looking.set()
                go.wait(10)
            return real(*a)

        self.enterContext(mock.patch("select.select", select_))
        self.addCleanup(go.set)
        self.assertTrue(looking.wait(5))
        return go.set

    def test_two_requests_behind_the_idle_watch(self):
        """The watch is nobody's request, so one of them waits for it and gets in. The other one is second and hears that at once."""
        s = self.session()
        with s.turn():
            pass
        got = queue.Queue()

        def ask():
            try:
                with s.turn():
                    got.put("in")
                    time.sleep(0.3)
            except sessions.Busy:
                got.put("busy")

        go = self.paused()
        clients = [threading.Thread(target=ask) for _ in range(2)]
        for c in clients:
            c.start()
        self.assertEqual(got.get(timeout=0.5), "busy", "while the watch still has the worker")
        go()
        self.assertEqual(got.get(timeout=5), "in")
        for c in clients:
            c.join()
        self.assertTrue(got.empty())

    def test_every_way_out_lets_the_next_one_in(self):
        s = self.session()
        with self.assertRaises(ZeroDivisionError):
            with s.turn():
                1 / 0
        with s.turn():
            with self.assertRaises(sessions.Busy):
                with s.turn():
                    self.fail("two at once")
        go = self.paused()
        with self.assertRaises(sessions.Busy):  # not a moment any more, as when the worker is being closed
            with s.turn():
                self.fail("it was still taken")
        go()
        with s.turn():
            pass
        s.close()
        for _ in range(2):
            with self.assertRaisesRegex(sessions.Unavailable, "the server is ending"):
                with s.turn():
                    self.fail("a worker was started")

    def test_request_while_the_server_ends(self):
        """To close a worker takes a while. Nobody waits for that, and nobody is told that the worker is only busy."""
        self.worker["quit"] = "slow 0.8"
        s = self.session()
        with s.turn():
            pass
        end = threading.Thread(target=s.close)
        end.start()
        until(lambda: self.log("quit"))
        began = time.monotonic()
        with self.assertRaisesRegex(sessions.Unavailable, "the server is ending"):
            with s.turn():
                self.fail("it was let in")
        self.assertLess(time.monotonic() - began, 0.3)
        end.join()
        self.assertEqual(self.latch()["state"], "armed")

    def test_request_that_gets_in_after_the_end(self):
        """It has asked before the end, waited for the idle watch, and by the time it has the slot everything is closed. There must not be
        another worker then, because nobody would close that one."""
        s = self.session()
        with s.turn():
            pass
        real = s.slot

        class Slot:
            release = real.release

            def acquire(self, **how):
                if "timeout" in how:
                    s.slot = real
                    s.close()
                return real.acquire(**how)

        s.slot = Slot()
        with self.assertRaisesRegex(sessions.Unavailable, "the server is ending"):
            with s.turn():
                self.fail("it was let in")
        self.assertEqual((len(self.log("start")), s.child, self.latch()["state"]), (1, None, "armed"))

    def test_idle(self):
        self.limits["idle"] = 0.3
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
        until(lambda: s.health()["state"] == "closed")
        until(lambda: self.latch()["state"] == "armed")
        self.assertEqual(s.health()["last_session"]["end"], "DONE")
        with s.turn() as worker:
            self.assertEqual(worker.read([50, 51, 52])[0], 0, "the new worker remembers nothing")
        self.assertEqual(len(self.log("start")), 2)

    def test_answers_from_memory_keep_the_worker(self):
        """They need no operation, and yet somebody is there."""
        self.limits["idle"] = 0.8
        s = self.session()
        for _ in range(14):
            with s.turn() as worker:
                worker.read([50, 51])
            time.sleep(0.1)
        self.assertEqual((len(self.log("start")), len(self.log("operation"))), (1, 1))

    def test_worker_that_is_closed_under_the_idle_watch(self):
        """The watch sees a worker, and by the time it has the slot somebody else has closed that. It goes on, and watches the next one."""
        s = self.session()
        with s.turn():
            pass
        real, met = s.slot, threading.Event()

        class Slot:
            release = real.release  # the watch can be about to call it

            def acquire(self, **how):
                got = real.acquire(**how)
                if got and threading.current_thread() is s.watch:
                    s._end()
                    s.slot = real
                    met.set()
                return got

        s.slot = Slot()
        self.assertTrue(met.wait(5))
        with s.turn() as worker:
            worker.read([50, 51])
        self.assertEqual(len(self.log("start")), 2)
        self.order("breach")
        until(lambda: s.health()["state"] == "fault")

    def test_fault_while_idle(self):
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
        self.order("breach")
        until(lambda: s.health()["state"] == "fault")
        with self.assertRaisesRegex(sessions.Unavailable, "lease|supervisor"):
            with s.turn():
                pass
        self.assertEqual(len(self.log("start")), 1)
        self.assertIn("71 degrees", s.health()["last_session"]["supervisor"])

    def test_fault_before_cached_reply(self):
        s = self.session()
        prompt = [50, 51]
        with s.turn() as worker:
            worker.read(prompt)
            self.order("breach")
            until(lambda: s.child.poll() is not None)
            self.assertEqual(self.latch()["state"], "tripped")
            with self.assertRaisesRegex(sessions.Unavailable, "lease|supervisor"):
                worker.read(prompt)
            self.assertIsNone(s.top)
        self.assertEqual(self.commands(), [("PROMPT", 2)])
        self.assertEqual(s.health()["state"], "fault")

    def test_reason_with_the_mark_of_an_answer(self):
        """` @ ` stands in each answer of the guard. A reason with the same letters is none."""
        self.worker["trouble"] = {"1": "late 1"}
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
            threading.Timer(0.3, self.order, ("breach die 1 @ 71 C @ 0 1",)).start()
            with self.assertRaisesRegex(sessions.Unavailable, "lease|supervisor"):
                worker.step(100)
        self.assertEqual(s.health()["state"], "fault")
        self.assertIn("die 1 @ 71 C", s.health()["last_session"]["supervisor"])

    def test_fault_while_it_closes(self):
        """Nobody needs the worker any more, and it doesn't end as it should. The answers before that were right. There won't be another."""
        self.limits["idle"] = 0.3
        self.worker["quit"] = "1"
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
        until(lambda: s.health()["state"] == "fault")
        with self.assertRaisesRegex(sessions.Unavailable, "didn't close cleanly"):
            with s.turn():
                self.fail("a worker was started")
        self.assertEqual((len(self.log("start")), self.latch()["state"]), (1, "tripped"))

    def test_guard_that_hangs(self):
        """Nobody watches the worker then. A remembered answer isn't given, and the guard and with it the worker are gone at once."""
        self.limits.update(check=0.5)
        s = self.session()
        prompt = [50, 51]
        with s.turn() as worker:
            worker.read(prompt)
            pids = [self.log("start")[0]["pid"], s.child.pid]
            os.kill(s.child.pid, signal.SIGSTOP)
            began = time.monotonic()
            with self.assertRaisesRegex(sessions.Unavailable, "said nothing"):
                worker.read(prompt)
            self.assertLess(time.monotonic() - began, 2)
            self.assertIsNone(s.top)
        # The kernel has sent the worker its signal by the time the guard's end is known. On a busy machine dying takes a moment longer.
        self.assertLess(until(lambda: not any(alive(p) for p in pids), 2), 0.3)
        self.assertEqual(s.health()["state"], "fault")
        self.assertEqual(self.latch()["state"], "running")
        with self.assertRaises(sessions.Unavailable):
            with s.turn():
                pass
        self.assertEqual(len(self.log("start")), 1)

    def test_guard_that_hangs_while_a_place_is_saved(self):
        """The guard gives that as long as one token, so nobody has to wait for it as long as for a batch."""
        self.limits.update(step=0.5, batch=20)
        self.worker["trouble"] = {"MARK": "late 5"}
        s = self.saving()
        s._patience = lambda: 0.3
        with s.turn() as worker:
            guard = s.child
            threading.Thread(target=lambda: (until(lambda: [r for r in self.log("operation") if r["command"] == "MARK"]), os.kill(guard.pid, signal.SIGSTOP))).start()
            began = time.monotonic()
            with self.assertRaisesRegex(sessions.Unavailable, "said nothing for 0.8 s"):
                worker.read(range(50, 59), mark=6)
            self.assertLess(time.monotonic() - began, 3)
        self.assertEqual((s.health()["state"], s.saved), ("fault", None))

    def test_guard_that_no_kill_ends(self):
        """It hangs in the kernel, on a disk that is gone. The client still hears why, and the server can end."""
        self.limits.update(check=0.3, reap=0.3)
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
            guard = s.child
            self.addCleanup(guard.wait)
            self.addCleanup(os.kill, guard.pid, signal.SIGKILL)
            guard.kill = lambda: None
            os.kill(guard.pid, signal.SIGSTOP)
            began = time.monotonic()
            with self.assertRaises(sessions.Unavailable):
                worker.read([50, 51])
            self.assertLess(time.monotonic() - began, 2)
        self.assertRegex(s.health()["trouble"], "still in the kernel after SIGKILL.*said nothing")
        self.assertEqual(s.health()["state"], "fault")

    def test_guard_of_another_mode(self):
        """What the guard admits is what the server would tell its clients. It has to be the same."""
        path = self.lay()
        s = settings.load(path)
        good = {"mode": "simulated", "source": "synthetic", "board": ["0000:03:00.0", "0000:04:00.0"], "covers": []}
        for change in ({"mode": "native"}, {"source": "live"}, {"mode": "scalar"}, {"source": None}, {"board": None}, {"board": good["board"][0]}, {"board": good["board"][:1]}):
            with self.subTest(change):
                other = self.at / "other.py"
                # The server closes the pipe as soon as it rejects ADMITTED.
                # Send both lines in one write so READY cannot race that close.
                other.write_text(f"import json, sys\nprint('ADMITTED ' + json.dumps({ {**good, **change}!r}) + "
                                 f"'\\n' + {s.ready()!r}, flush=True)\nsys.stdin.read()\n")
                session = sessions.Session(path, s, (sys.executable, "-IB", str(other)))
                with self.assertRaisesRegex(sessions.Unavailable, "not what the server has read"):
                    with session.turn():
                        self.fail("it was taken")
                self.assertEqual(session.health()["state"], "fault")
                session.close()

    def test_guard_that_talks_nonsense(self):
        """Its answers are read once more. One that can't be right ends it, because nobody knows then what else it does."""
        path = self.lay()
        s = settings.load(path)
        facts = {"mode": "simulated", "source": "synthetic", "board": ["0000:03:00.0", "0000:04:00.0"], "covers": []}
        begun = f"ADMITTED {json.dumps(facts)}\n{s.ready()}\n".encode()
        top = b"TOP %d 0.001 0.5 0 " + " ".join(f"{t} {9 - t / 40}" for t in range(20)).encode() + b" @ 1 1 0.1"
        for before, after, words in ((b"ADMITTED {\n", b"", "not what the server has read"), (b"", b"", "without a reason"), (b"\xff\n", b"", "not ASCII"), (begun, b"\xff", "not ASCII"),
                                     (begun.replace(b"native 3", b"native 4"), b"", "last line 'READY native 4'"),
                                     (begun, b"A" * 70000, "too long"), (begun, top % 7, "at token 7, not 2"), (begun, b"OK 2 0.001 @ 1 1 0.1", "PROMPT was answered with"),
                                     (begun, top % 2 + b"\n\xff", "not ASCII")):
            with self.subTest((before[:20], after[:20])):
                other = self.at / "other.py"
                other.write_text(f"import os, sys\nos.write(1, {before!r})\nif {bool(after)}:\n    sys.stdin.readline()\n    os.write(1, {after + b'\n'!r})\n    sys.stdin.read()\n")
                session = sessions.Session(path, s, (sys.executable, "-IB", str(other)))
                with self.assertRaisesRegex(sessions.Unavailable, words):
                    with session.turn() as worker:
                        worker.read([50, 51])
                self.assertEqual((session.health()["state"], session.top, session.fed), ("fault", None, []))
                session.close()

    def test_guard_that_ends_badly(self):
        """It says DONE and then ends as if something had been wrong. Nobody knows which is true, so it counts as a fault."""
        path = self.lay()
        s = settings.load(path)
        facts = {"mode": "simulated", "source": "synthetic", "board": ["0000:03:00.0", "0000:04:00.0"], "covers": []}
        for say, status, state, words in (("DONE {}\n", 0, "closed", "None"), ("DONE {}\n", 5, "fault", "ended with 5 after DONE"),
                                          ("DONE {}\n", None, "fault", "ended with -9 after DONE"), ("", 0, "fault", "ended without a reason")):
            with self.subTest(say=say, status=status):
                other = self.at / "other.py"
                other.write_text(f"import sys, time\nprint({f'ADMITTED {json.dumps(facts)}{chr(10)}{s.ready()}'!r}, flush=True)\nsys.stdin.readline()\n"
                                 f"print({say!r}, end='', flush=True)\n{'time.sleep(60)' if status is None else f'sys.exit({status})'}\n")
                session = sessions.Session(path, s, (sys.executable, "-IB", str(other)))
                session._patience = lambda: 0.5  # how long it waits for one that goes on living. It is 15 s and more
                with session.turn():
                    pass
                child = session.child
                session.close()
                self.assertEqual((session.health()["state"], session.health()["last_session"]["exit"]), (state, -9 if status is None else status))
                self.assertIn(words, str(session.trouble))
                self.assertIsNotNone(child.poll())

    def test_files_that_changed(self):
        """The worker had nothing to do and was closed. Before the next request somebody touches a file. Mode, board and number of tensors are
        as before, so nothing else would show that another model or other rules are in use than those the clients are told."""
        def model():
            self.row["model"].update(name="tuned", root=str(self.at / "other"))
            self.lay()

        def supervisor():
            self.row["supervisor"]["command"].append("--looser")
            self.lay()

        def limit():
            self.limits["step"] = 4
            self.lay()

        def link():
            (self.at / "new").symlink_to(self.at / "other")
            os.replace(self.at / "new", self.at / "root")

        def add(name, text):
            return lambda: (time.sleep(0.02), (self.at / name).write_text((self.at / name).read_text() + text))

        def replace(name):
            return lambda: (time.sleep(0.02), (self.at / name).write_bytes((self.at / name).read_bytes()[::-1]))

        weights = "model-00001-of-00010.safetensors"
        for name, change in {"another model": model, "another supervisor": supervisor, "a limit": limit, "the model's config": add("config.json", " "), "the index": add("index", "x\n"),
                             "weights": replace(weights), "a link to the model": link}.items():
            with self.subTest(name):
                self.setUp()
                (self.at / "other").mkdir()
                for folder in (self.at, self.at / "other"):
                    (folder / weights).write_bytes(b"one of two")
                (self.at / "root").symlink_to(self.at)
                self.row["model"]["root"] = str(self.at / "root")
                self.limits["idle"] = 0.1
                s = self.session()
                with s.turn() as worker:
                    worker.read([50, 51])
                until(lambda: s.health()["state"] == "closed")
                before = (self.at / "serve.json").read_bytes()
                change()
                now = settings.load(self.at / "serve.json")
                self.assertEqual((now.mode, now.board, now.ready(), now.vocabulary, now.context), (s.s.mode, s.s.board, s.s.ready(), s.s.vocabulary, s.s.context))
                for _ in range(2):
                    with self.assertRaisesRegex(sessions.Unavailable, "changed since the server read"):
                        with s.turn():
                            self.fail("a worker was started")
                self.assertEqual((len(self.log("start")), s.health()["state"], self.latch()["state"]), (1, "closed", "armed"), "no worker, and no fault")
                if (self.at / "serve.json").read_bytes() != before:
                    (self.at / "serve.json").write_bytes(before)
                    with s.turn() as worker:
                        worker.read([50, 51])

    def test_files_that_change_while_loading(self):
        """The worker reads the model itself, after the guard has compared. It is closed again before anybody can ask it."""
        self.worker["load"] = 0.5
        s = self.session()
        t = threading.Thread(target=lambda: (until(lambda: self.log("start")), (self.at / "index").write_text("nano1 3 0\nanother\n")))
        t.start()
        with self.assertRaisesRegex(sessions.Unavailable, "changed since the server read"):
            with s.turn():
                self.fail("it was taken")
        t.join()
        self.assertFalse(alive(self.log("start")[0]["pid"]))
        self.assertEqual((self.log("operation"), len(self.log("end")), self.latch()["state"]), ([], 1, "armed"), "the worker closed cleanly")
        self.assertEqual(s.health()["state"], "fault", "this server can't go on")

    def test_files_that_cannot_be_compared(self):
        """Whatever the reason is, that worker is closed. Otherwise the next request would find it and use it."""
        s = self.session()
        with mock.patch("settings.insist_same", side_effect=MemoryError("no room")):
            with self.assertRaisesRegex(sessions.Unavailable, "while the worker loaded: no room"):
                with s.turn():
                    self.fail("it was taken")
        self.assertEqual((s.child, s.health()["state"], self.latch()["state"]), (None, "fault", "armed"))

    def test_guard_that_cannot_be_started(self):
        path = self.lay()
        s = sessions.Session(path, settings.load(path), (str(self.at / "nothing"),))
        self.addCleanup(s.close)
        with self.assertRaisesRegex(sessions.Unavailable, "can't be started"):
            with s.turn():
                pass

    def test_refusal_is_no_fault(self):
        self.supervisor["now"] = "revoke"
        self.limits["grant"] = 0.2
        s = self.session()
        for _ in range(2):
            with self.assertRaisesRegex(sessions.Unavailable, "no lease"):
                with s.turn():
                    pass
        self.assertEqual(s.health()["state"], "closed")
        self.supervisor.clear()
        self.lay()
        with s.turn() as worker:
            worker.read([50])

    def test_guard_that_vanishes(self):
        self.worker["trouble"] = {"1": "late 5"}
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
            threading.Timer(0.3, lambda: s.child.kill()).start()
            began = time.monotonic()
            with self.assertRaisesRegex(sessions.Unavailable, "without a reason"):
                worker.step(100)
            self.assertLess(time.monotonic() - began, 2)
        self.assertEqual(s.health()["state"], "fault")
        self.assertEqual(self.latch()["state"], "running")

    def test_operator_who_ends_the_guard(self):
        s = self.session()
        with s.turn() as worker:
            worker.read([50, 51])
        os.kill(s.child.pid, 15)
        until(lambda: s.health()["state"] == "closed")
        with s.turn() as worker:
            worker.read([50, 51])


if __name__ == "__main__":
    unittest.main(verbosity=2)
