"""From the telemetry to the client: each way in which the watch over the card can fail, against each moment in which an answer could still
get out. Before the worker starts, while it loads, between two requests, for an answer that is only remembered, in the middle of a whole and
of a streamed one, and while the worker closes.

Double has double.py for a supervisor. Real has k80-supervisor on a synthetic board, and is only there with `check.sh --supervisor DIR`. No
sensor is read in either.
"""
import functools
import json
import os
import shutil
import signal
import threading
import time
from pathlib import Path

from bench import NODES, REAL, Bench, Guard, Watched, alive, child_of, until
from test_server import Served

import guard
import session as sessions
import settings

if REAL:
    import synthetic


def every_failure(test):
    @functools.wraps(test)
    def run(self):
        for name in self.fails:
            with self.subTest(name):
                self.setUp()  # a fault is final, so each needs a server of its own
                test(self, name)
    return run


class Moments:
    """For a subclass of Bench that says how its supervisor fails: `fails` has the words that the reason must have for each name, strike(name)
    brings it about, and `never` has what is wrong from the start: what sets it up, the words and the state of the latch afterwards."""
    slowest = 0.75  # seconds until nothing gets out any more. A lease that is only old ends at 480 ms
    guard_pid = None

    def strike(self, name):
        raise NotImplementedError

    def over(self, name, worker):
        """The worker is gone, the reason is on record, and nothing starts again."""
        self.assertFalse(alive(worker))
        latch = self.latch()
        self.assertEqual(latch["state"], "tripped")
        self.assertRegex(f"{latch['detail']} {latch['supervisor']}", self.fails[name])
        self.assertEqual(len(self.log("start")), 1)

    def test_good_run(self):
        """The handshake, an answer, the same one from memory, and the end in the right order."""
        s = Served(self, self.lay())
        status, row = s.chat(max_tokens=1)
        self.assertEqual((status, row["x_k80"]["telemetry"]), (200, "synthetic"), row)
        operations = len(self.log("operation"))
        status, row = s.chat(max_tokens=1)
        self.assertEqual((status, row["usage"]["prompt_tokens_details"]["cached_tokens"]), (200, 5), row)
        self.assertEqual(len(self.log("operation")), operations)
        health = json.loads(s.ask(path="/health")[1])
        self.assertEqual((health["state"], health["telemetry"], len(health["board"])), ("ready", "synthetic", 2))
        self.assertEqual(s.end(), 0, s.words())
        self.assertIn(self.log("end")[0]["pace"], range(1, 101), "the worker closed under a lease")
        self.assertEqual(self.latch()["state"], "armed")

    def test_never_good(self):
        for name, (prepare, words, state) in self.never().items():
            with self.subTest(name):
                self.setUp()
                self.never()[name][0]()
                s = Served(self, self.lay(), wait=False)
                self.assertEqual(s.process.wait(20), 1)
                self.assertNotIn("http://", s.words())
                self.assertRegex(s.words(), words)
                self.assertEqual((self.log(), self.latch()["state"]), ([], state))

    @every_failure
    def test_while_it_loads(self, name):
        self.worker["load"] = 3
        s = Served(self, self.lay(), wait=False)
        until(lambda: self.log("start"), 10)
        worker = self.log("start")[0]["pid"]
        self.guard_pid = child_of(s.process.pid, "guard.py")
        self.strike(name)
        self.assertLess(until(lambda: not alive(worker), 3), self.slowest)
        self.assertEqual(s.process.wait(20), 1)
        self.assertNotIn("http://", s.words())
        self.over(name, worker)

    @every_failure
    def test_between_requests(self, name):
        """Nobody asks, and the server knows all the same."""
        s = Served(self, self.lay())
        self.assertEqual(s.chat(max_tokens=1)[0], 200)
        worker = self.log("start")[0]["pid"]
        self.guard_pid = child_of(s.process.pid, "guard.py")
        self.strike(name)
        self.assertLess(until(lambda: not alive(worker), 3), self.slowest)
        until(lambda: s.ask(path="/health")[0] == 503, 10)
        self.assertEqual(s.chat(max_tokens=1)[0], 503, "the same request as before, which was in memory")
        self.over(name, worker)

    @every_failure
    def test_remembered(self, name):
        """The same prompt needs no launch, so no check of the worker stands in the way. The turn is held, so the idle watch doesn't help."""
        self.remembered(name)

    def remembered(self, name):
        path = self.lay()
        s = sessions.Session(path, settings.load(path))
        self.addCleanup(s.close)
        with s.turn() as worker:
            best = worker.read([50, 51])[1]
            pid = self.log("start")[0]["pid"]
            self.guard_pid = s.child.pid
            self.strike(name)
            began = last = time.monotonic()
            with self.assertRaises(sessions.Unavailable):
                while True:  # a lease is good until it is old
                    self.assertEqual(worker.read([50, 51]), (2, best))
                    last = time.monotonic()
                    self.assertLess(last - began, self.slowest)
                    time.sleep(0.002)
            self.assertIsNone(s.top)
        self.over(name, pid)
        self.assertEqual(len(self.log("operation")), 1)
        with self.assertRaises(sessions.Unavailable):
            with s.turn():
                pass

    def answer_cut_short(self, name, ask):
        self.worker.update(tokens=[74, 75, 76, 77, 2], trouble={"2": "late 3"})  # "AB", and the third token is on its way
        s = Served(self, self.lay())
        got = []
        t = threading.Thread(target=lambda: got.append(ask(s)))
        t.start()
        until(lambda: len(self.log("operation")) == 3)
        worker = self.log("start")[0]["pid"]
        self.guard_pid = child_of(s.process.pid, "guard.py")
        self.strike(name)
        self.assertLess(until(lambda: not alive(worker), 3), self.slowest)
        t.join()
        self.over(name, worker)
        self.assertEqual(s.chat()[0], 503)
        self.assertEqual(s.end(), 1)
        return got[0]

    @every_failure
    def test_whole(self, name):
        status, row = self.answer_cut_short(name, lambda s: s.chat())
        self.assertEqual((status, list(row)), (503, ["error"]), "no part of the answer")
        again = Served(self, self.lay())
        self.assertEqual(again.process.wait(20), 1, "nor does a new server start, before somebody has looked")
        self.assertEqual(len(self.log("start")), 1)

    @every_failure
    def test_streamed(self, name):
        events = self.answer_cut_short(name, lambda s: s.stream())
        self.assertNotIn("[DONE]", events)
        self.assertIn("error", events[-1])
        self.assertTrue(all(e["choices"][0]["finish_reason"] is None for e in events[:-1]))
        self.assertEqual("".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1]), "AB", "what came before the fault")

    @every_failure
    def test_while_it_closes(self, name):
        """The worker may close by itself, and that it does so cleanly hides nothing. An output counts as closed for good after a second. Here
        the worker is done before that, so the guard has to ask once more."""
        self.worker["quit"] = "slow 0.5" if name == "shut" else "slow 1"
        g = self.guard()
        g.begin()
        g.send("QUIT")
        until(lambda: self.log("quit"))
        worker = self.log("start")[0]["pid"]
        self.guard_pid = g.process.pid
        self.strike(name)
        self.assertIn("exit status 0", g.end("ABORT", 3)["worker"])
        self.over(name, worker)


class Double(Moments, Bench):
    fails = {"stopped": "lease is [0-9]+ ms old.*0-Temperature", "freeze": "lease is [0-9]+ ms old.*0-Temperature", "breach": "71 degrees",
             "gone": "ended on its own, exit status 0", "shut": "closed its output"}

    def setUp(self):
        super().setUp()
        self.limits["release"] = 0.5
        self.slowest = 0.75

    def strike(self, name):
        if name == "shut":
            self.slowest = 1.5  # it goes on renewing, and could only have been about to end
        if name == "stopped":
            os.kill(child_of(self.guard_pid, "double.py"), signal.SIGSTOP)
        else:
            self.order(name)

    def never(self):
        return {"breach": (lambda: self.supervisor.update(now="breach"), "71 degrees", "tripped"),
                "no lease": (lambda: (self.supervisor.update(now="revoke"), self.limits.update(grant=0.3)), "no lease within", "armed"),
                "a signal is missing": (lambda: self.supervisor.update(hello={"covers": ["temperature", "power"]}), "doesn't watch ecc", "armed"),
                "live": (lambda: self.supervisor.update(hello={"source": "live"}), "needs 'synthetic'", "armed"),
                "not the program": (lambda: self.row["supervisor"].update(sha256="0" * 64), "SHA-256", "armed")}


if REAL:
    class Real(Watched, Moments, Bench):
        """The program that a card would have, on a board of plain files. It has its own tests, in ../supervisor. These are about what becomes
        of an answer when it ends, falls silent or hangs in a read."""
        fails = {"stopped": "lease is [0-9]+ ms old", "killed": "ended by signal 9", "reader stopped": "didn't come back in time",
                 "driver hangs": "die 1 temp1_input didn't come back in time", "driver gone": "die 0 memory_health: its device is gone",
                 "another die": "die 1 config: it begins with ffffffff and not de102d10", "temperature": "dies at 45000 and 71000 mC, the limit is 70000 mC"}
        signals = {"temperature": "71000 mC, the limit is 70000 mC", "power": "die 0 at 98000000 uW, its limit is 97000000 uW",
                   "power_cap": "die 0 has a power cap of 150000000 uW, the config relies on 103000000 uW", "ecc": "die 1 volatile_uncorrected rose from 0 to 1",
                   "retired_pages": "die 0 retired_pending rose from 0 to 1", "pcie_errors": "0000:83:00.0 aer_dev_nonfatal: CmpltTO 1",
                   "kernel_log": "the kernel's log: nouveau 0000:83:00.0: fifo: fault 01"}

        def setUp(self):
            super().setUp()
            self.limits["release"] = 0.5

        def never(self):
            command = self.row["supervisor"]["command"]  # PROGRAM synthetic --root DIR --policy FILE --policy-sha256 HEX DIE0 DIE1

            def change(at, *words):
                return lambda: command.__setitem__(at, words)

            def loosen():
                file = self.board / "policy.json"
                file.write_text(file.read_text().replace('"stop": 70000', '"stop": 90000'))

            return {"another policy than the pinned one": (loosen, "exit status 2: .*the policy has the SHA-256 [0-9a-f]{64}, not", "armed"),
                    "a nouveau that can't tell": (lambda: synthetic.remove(self.board, "die0.memory_health"), "exit status 4: .*die 0 memory_health: it isn't there", "armed"),
                    "too hot already": (lambda: synthetic.put(self.board, "die0.temp1_input", 71_000), "exit status 3: .*dies at 71000 and 47000 mC", "tripped"),
                    "the dies the other way round": (change(slice(-2, None), *synthetic.DIES[::-1]), "exit status 2: .*the lower one first", "armed"),
                    "another die": (change(slice(-1, None), "0000:85:00.0"), "exit status 4: .*0000:85:00.0: it isn't there", "armed"),
                    "live on this machine": (change(slice(1, 4), "live"), "exit status 4: .*missing: ", "armed")}

        def test_first_line(self):
            """All that the native mode asks for, and no pace that nobody has measured."""
            g = self.guard()
            facts = g.begin()
            self.assertEqual((facts["source"], facts["board"], set(facts["covers"])), ("synthetic", list(synthetic.DIES), {*guard.SIGNALS, guard.POWER_CAP}))
            self.assertRegex(g.ask("PROMPT 50 51"), " @ 30 30 ")
            g.send("QUIT")
            self.assertEqual(g.end("DONE", 0)["lowest_pace"], 30)

        def test_each_signal(self):
            """Whatever goes bad after the lease was given takes it away again, and with it the answer that needs no launch."""
            self.assertEqual(set(self.signals), {*guard.SIGNALS, guard.POWER_CAP})
            for name in self.signals:
                with self.subTest(name):
                    self.setUp()
                    self.fails = self.signals
                    self.remembered(name)

        def test_live_on_files(self):
            """A native configuration with nothing wrong but the kernel: a healthy board below /sys, nouveau, the policy, the right command. The
            program sees that these files aren't the kernel's, so there is no way from here to a native worker."""
            sysfs = Path("/sys")
            shutil.copytree(self.board / "sys", sysfs, symlinks=True)  # an error on a host, which has one
            self.addCleanup(shutil.rmtree, sysfs)
            for number, die in zip(("1:3", "1:5"), synthetic.DIES):
                (sysfs / "dev/char" / number).mkdir(parents=True)
                (sysfs / "dev/char" / number / "device").symlink_to((sysfs / "bus/pci/devices" / die).resolve())
            self.row.update(mode="native", devices=NODES)
            path = self.lay(latch=False)
            with self.assertRaisesRegex(settings.Unusable, "needs `live`"):
                settings.load(path, True)
            self.row["supervisor"]["command"][1:4] = ["live"]
            row = Guard(self, self.lay(), settings.FLAG).end("REFUSED", 2)
            self.assertEqual(row["reason"], "supervisor")
            self.assertRegex(row["detail"], "exit status 4: .*missing: .*it isn't the kernel's own file")
            self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"))
