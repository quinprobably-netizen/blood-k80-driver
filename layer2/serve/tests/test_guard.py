"""The guard against a supervisor and a worker that fail in every way that is known. No model, no HTTP."""
import fcntl
import itertools
import json
import mmap
import os
import select
import signal
import socket
import stat
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from bench import DIES, FAKE, NODES, SERVE, Bench, Guard, alive, child_of, lay_cards, point_nodes, until

import guard
import latch
import lease
import settings


class Beginning(Bench):
    def test_no_worker_before_a_lease(self):
        self.supervisor["warm"] = 0.4
        before = time.monotonic()
        g = self.guard()
        facts = g.begin()
        start, = self.log("start")
        self.assertGreaterEqual(start["at"] - before, 0.4)
        self.assertEqual((facts["source"], facts["mode"]), ("synthetic", "simulated"))
        self.assertEqual(start["pace"], 100)
        self.assertLess(start["age"], 480)
        self.assertEqual(self.latch()["state"], "running")
        g.send("QUIT")
        g.end("DONE", 0)

    def test_what_the_worker_gets(self):
        """NANO_GUARD_BOARD is for a worker with a card. The others refuse it, even an empty one, so it isn't there at all."""
        for name, value in (("LD_PRELOAD", ""), ("LD_LIBRARY_PATH", "/nowhere"), ("NANO_GUARD_BOARD", "")):
            os.environ[name] = value
            self.addCleanup(os.environ.pop, name)
        model = [str(self.at / "config.json"), str(self.at / "index"), str(self.at)]
        for mode, devices, ready, argv in (("simulated", FAKE, "READY native 3", [*FAKE, *model, "--on-the-spare-k80"]), ("scalar", [], "READY cpu 3", model)):
            with self.subTest(mode):
                self.row.update(mode=mode, devices=devices)
                self.worker["ready"] = ready
                g = self.guard()
                g.begin()
                start, = self.log("start")
                self.assertEqual(start["argv"], ["serve", *argv])
                self.assertEqual(start["environment"].keys() - {"LC_CTYPE"}, {"NANO_GUARD_FD", "LC_ALL"})
                self.assertFalse(start["writable"], "the worker could renew its own lease")
                self.assertGreaterEqual(int(start["environment"]["NANO_GUARD_FD"]), 3)
                self.assertEqual(start["files"], [str(self.at / "log"), "/memfd:k80-lease (deleted)"], "neither the lock nor a pipe of somebody else")
                g.send("QUIT")
                g.end("DONE", 0)
                (self.at / "latch").unlink()
                (self.at / "log").unlink()

    def test_options_of_the_worker(self):
        """Every allowed combination, in worker order even when the keys arrive backwards."""
        flags = ("--video-weights", "--video-kv", "--fuse-pairs", "--copy-engine", "--parity", "--exact")
        self.assertEqual(tuple(settings.OPTIONS.values()), flags)
        for on in itertools.product((None, False, True), repeat=len(flags)):
            with self.subTest(on):
                given = {k: v for k, v in reversed(list(zip(settings.OPTIONS, on, strict=True))) if v is not None}
                self.row["worker"] = {**given, "path": self.row["worker"]["path"], "sha256": self.row["worker"]["sha256"]}
                path = self.lay(latch=False)
                if on[3] and not any(on[:2]):
                    with self.assertRaisesRegex(settings.Unusable, "copy_engine requires"):
                        settings.load(path)
                    continue
                if on[4] and on[5]:
                    with self.assertRaisesRegex(settings.Unusable, "exact and parity"):
                        settings.load(path)
                    continue
                command = settings.load(path).command()
                want = [f for f, v in zip(flags, on, strict=True) if v]
                self.assertEqual(command[1:command.index("serve")], want)
                self.assertEqual(command[command.index("serve"):], ["serve", *FAKE, *[str(self.at / n) for n in ("config.json", "index")], str(self.at), settings.FLAG])
        self.row["worker"]["parity"] = False
        g = self.guard()
        g.begin()
        expected = [*flags[:4], "--exact", "serve"]
        self.assertEqual(self.log("start")[0]["argv"][:len(expected)], expected, "and that is what the worker gets")
        g.send("QUIT")
        g.end("DONE", 0)

    def test_wrong_options_of_the_worker(self):
        plain = self.row["worker"]
        self.lay()
        (self.at / "log").unlink(missing_ok=True)
        for more, words in (({"video_kv": 1}, "worker.video_kv is neither"), ({"video_kv": 0}, "worker.video_kv is neither"), ({"fuse_pairs": "true"}, "worker.fuse_pairs is neither"),
                            ({"copy_engine": "false"}, "worker.copy_engine is neither"), ({"parity": 1}, "worker.parity is neither"),
                            ({"exact": 1}, "worker.exact is neither"), ({"exact": True, "parity": True}, "exact and parity"),
                            ({"copy_engine": True, "video_kv": False}, "worker.copy_engine requires"),
                            ({"video_weights": None}, "worker.video_weights is neither"), ({"video_weights": ["--fuse-pairs"]}, "neither"),
                            ({"video-kv": True}, "unknown keys"), ({"arguments": ["--video-kv"]}, "unknown keys"), ({"options": {}}, "unknown keys")):
            with self.subTest(more):
                self.row["worker"] = {**plain, **more}
                self.refused("configuration", words)
        self.row.update(mode="scalar", devices=[])
        for key in settings.OPTIONS:
            for value in (True, False):
                with self.subTest(key=key, value=value):
                    self.row["worker"] = {**plain, key: value}
                    self.refused("configuration", f"{key} belongs to fitq-run")

    def refused(self, reason, words, state="armed", flags=()):
        g = Guard(self, self.lay(), *flags)
        row = g.end("REFUSED", 2)
        self.assertEqual(row["reason"], reason, row)
        self.assertIn(words, row["detail"])
        self.assertEqual(self.log(), [], "a worker was started")
        if state:
            self.assertEqual(self.latch()["state"], state)

    def test_supervisor_that_is_not_believed(self):
        everything = ["temperature", "power", "ecc", "retired_pages", "pcie_errors", "kernel_log"]
        cases = [({"source": "live"}, "'live'"), ({"source": None}, "lacks source"), ({"schema": "k80-native-supervisor/2"}, "schema"),
                 ({"boot_id": "11111111-2222-4333-8444-555555555555"}, "another boot"), ({"board": ["0000:03:00.0"] * 2}, "two PCI"),
                 ({"board": "0000:03:00.0"}, "two PCI"), ({"board": ["0000:03:00.0", "0000:04:20.0"]}, "two PCI"), ({"board": ["0000:03:00.8", "0000:04:00.0"]}, "two PCI"),
                 ({"board": dict.fromkeys(DIES)}, "two PCI"), ({"board": [*DIES, "0000:05:00.0"]}, "two PCI"),
                 ({"board": [5, "0000:04:00.0"]}, "two PCI"), ({"covers": " ".join(everything)}, "list"), ({"covers": [*everything, 5]}, "list"),
                 ({"stale_ms": 480}, "stale_ms"), ({"stale_ms": True}, "stale_ms"), ({"authorized": True}, "unknown keys")]
        cases += [({"covers": [c for c in everything if c != lost]}, f"doesn't watch {lost}") for lost in everything]
        for hello, words in cases:
            with self.subTest(hello):
                self.supervisor = {"hello": hello}
                self.refused("supervisor", words)
        good = {"schema": "k80-native-supervisor/1", "source": "synthetic", "boot_id": guard.boot_id(), "board": DIES, "covers": everything, "stale_ms": 450}
        for say in ("hello", "WATCHING", "WATCHING {", "WATCHING []", 'WATCHING {"schema":1,"schema":1}', "", f"WATCHED {json.dumps(good)}",
                    f" WATCHING {json.dumps(good)}"):
            with self.subTest(say):
                self.supervisor = {"say": say}
                self.refused("supervisor", "not believed")

    def test_supervisor_that_gives_no_lease(self):
        self.limits.update(hello=0.3, grant=0.3)
        self.supervisor = {"mute": True}
        self.refused("timeout", "first line")
        for now, words in (("revoke", "no lease within"), ("wild", "pace of 101"), ("future", "ms old"), ("gone", "ended on its own"), ("freeze", "no lease")):
            with self.subTest(now):
                self.supervisor = {"now": now}
                self.refused("supervisor", words)

    def test_breach_before_the_worker(self):
        self.supervisor = {"now": "breach"}
        self.refused("supervisor", "71 degrees", state="tripped")
        self.supervisor = {}
        self.refused("latch", "71 degrees", state="tripped")

    def test_files_that_the_server_has_not_read(self):
        path = self.lay()
        seen = settings.load(path).seen
        for wrong in ("0" * 64, seen[:-1], seen.upper(), "-"):
            with self.subTest(wrong):
                row = Guard(self, path, seen=[wrong]).end("REFUSED", 2)
                self.assertEqual(row["reason"], "configuration")
                self.assertIn("changed since the server read it", row["detail"])
        for words in (["run", path, seen, seen], ["run"], [], ["latch-init", path, seen], [path, "run"], [seen, path, "run"]):
            with self.subTest(words):
                done = subprocess.run([sys.executable, "-IB", str(SERVE / "guard.py"), *words], capture_output=True, text=True, timeout=20)
                self.assertEqual((done.returncode, done.stdout), (2, ""))
                self.assertIn("guard.py run CONFIG [SEEN]", done.stderr)
        self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"))
        for right in ([seen], []):
            with self.subTest(right):
                g = Guard(self, path, seen=right)
                g.begin()
                g.send("QUIT")
                g.end("DONE", 0)

    def test_programs(self):
        good = json.loads(json.dumps(self.row))
        for who in ("worker", "supervisor"):
            with self.subTest(who):
                self.row = json.loads(json.dumps(good))
                self.row[who]["sha256"] = "0" * 64
                self.refused("configuration", "SHA-256")
        self.row = json.loads(json.dumps(good))
        foreign = self.at / "foreign"
        foreign.write_bytes(b"\x7fELF ... libcuda.so.1")
        import hashlib
        self.row["worker"] = {"path": str(foreign), "sha256": hashlib.sha256(foreign.read_bytes()).hexdigest()}
        self.refused("configuration", "no R470 path")

    def test_programs_that_cannot_be_started(self):
        """The digest is right. The lease has been granted by the time the worker's turn comes, and is given back."""
        for who, name in (("worker", "scripted.py"), ("supervisor", "double.py")):
            with self.subTest(who):
                self.setUp()
                (self.at / name).chmod(0o600)
                g = self.guard()
                if who == "worker":
                    self.assertTrue(g.line().startswith("ADMITTED "))
                row = g.end("REFUSED", 2)
                self.assertEqual((row["reason"], self.log(), self.latch()["state"]), (who, [], "armed"))
                self.assertIn("can't be started: [Errno 13]", row["detail"])
                (self.at / name).unlink()
                self.refused("configuration", f"{who}: [Errno 2]")

    def test_configuration(self):
        real = "/dev/null"
        good = json.loads(json.dumps(self.row))
        cases = [({"mode": "native"}, "--on-the-spare-k80", ()), ({}, "belongs to the native mode", ("--on-the-spare-k80",)),
                 ({"devices": [real, FAKE[1]]}, "below /fake/", ()), ({"devices": ["/fake/../dev/null", FAKE[1]]}, "below /fake/", ()),
                 ({"devices": [FAKE[0]] * 2}, "two different", ()), ({"mode": "scalar"}, "no devices", ()), ({"mode": "cuda"}, "none of", ()),
                 ({"limits": {"stepp": 3}}, "unknown keys", ()), ({"limits": {"step": 0}}, "out of range", ()), ({"limits": {"chunk": 300}}, "chunk", ()),
                 ({"fallback": True}, "unknown keys", ()), ({"mode": "native", "devices": [real, "/dev/zero"]}, "/dev/null", ("--on-the-spare-k80",))]
        self.lay()
        for change, words, flags in cases:
            with self.subTest(change):
                self.row = {**good, **change}
                (self.at / "serve.json").write_text(json.dumps(self.row))
                g = Guard(self, self.at / "serve.json", *flags)
                self.assertIn(words, g.end("REFUSED", 2)["detail"])
                self.assertEqual(self.log(), [])

    def test_files_that_make_no_sense(self):
        def model(**more):
            return json.dumps({"text_config": {"vocab_size": 256, "max_position_embeddings": 80, **more}})

        for name, text, words in (("serve.json", None, "[Errno 2]"), ("serve.json", "{", "serve.json: "), ("serve.json", '{"mode": "scalar", "mode": "native"}', "a key twice"),
                                  ("serve.json", "[]", "not an object"), ("config.json", None, "can't be read"), ("config.json", "{}", "can't be read"),
                                  ("config.json", model(vocab_size=0), "makes no sense"), ("config.json", model(vocab_size=True), "makes no sense"),
                                  ("config.json", model(max_position_embeddings="80"), "makes no sense"), ("config.json", model(max_position_embeddings=1), "makes no sense"),
                                  ("index", None, "can't be read"), ("index", "", "can't be read"),
                                  ("index", "nano2 3 0\n", "makes no sense"), ("index", "nano1 0 0\n", "makes no sense")):
            with self.subTest((name, text)):
                self.setUp()
                self.lay()
                (self.at / name).unlink()
                if text is not None:
                    (self.at / name).write_text(text)
                row = Guard(self, self.at / "serve.json").end("REFUSED", 2)
                self.assertEqual((row["reason"], self.log(), self.latch()["state"]), ("configuration", [], "armed"))
                self.assertIn(words, row["detail"])

    def test_latch(self):
        path = self.at / "latch"
        self.lay()
        armed = path.read_text()
        status, words = self.arm()
        self.assertEqual(status, 2)
        self.assertIn("never overwritten", words)
        row = json.loads(armed)
        for text, words in ((json.dumps({**row, "schema": "k80-serve-latch/2"}), "damaged"), (json.dumps({**row, "state": "running"}), "never finished"),
                            (json.dumps({**row, "state": "tripped", "reason": "lease"}), "lease"),
                            ("", "damaged"), ("[]", "damaged"), (armed[:-9], "damaged"), (json.dumps({**row, "state": "fine"}), "damaged"),
                            (json.dumps({**row, "devices": FAKE[::-1]}), "was made for")):
            with self.subTest(text):
                path.write_text(text)
                self.refused("latch", words, state=None)
                self.assertEqual(path.read_text(), text)
        path.unlink()
        g = Guard(self, self.at / "serve.json")
        self.assertIn("doesn't exist", g.end("REFUSED", 2)["detail"])
        path.symlink_to(self.at / "elsewhere")
        (self.at / "elsewhere").write_text(armed)
        g = Guard(self, self.at / "serve.json")
        self.assertIn("can't be read", g.end("REFUSED", 2)["detail"])
        self.row["latch"] = str(self.at / "\udcff")  # a file name can have any bytes, and the reason names it
        g = Guard(self, self.lay(latch=False))
        self.assertIn("doesn't exist", g.end("REFUSED", 2)["detail"])

    def test_one_guard_for_a_card(self):
        g = self.guard()
        g.begin()
        other = Guard(self, self.at / "serve.json")
        self.assertIn("another guard", other.end("REFUSED", 2)["detail"])
        self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "))
        g.send("QUIT")
        g.end("DONE", 0)

    def test_new_latch_while_a_guard_runs(self):
        """Both would write the same file. Somebody who makes a new latch at the moment of a trip could turn that into an armed one."""
        g = self.guard()
        g.begin()
        latch, half = self.at / "latch", self.at / "latch.partial"
        half.write_text("a trip that is about to be moved into its place")
        for there in (True, False):
            with self.subTest(there):
                status, words = self.arm()
                self.assertEqual((status, latch.exists(), half.exists() and half.read_text()[:6]), (2, there, "a trip"), words)
                self.assertIn("another guard", words)
                if there:
                    latch.rename(self.at / "record")
        g.send("QUIT")
        g.end("DONE", 0)
        self.assertEqual(self.latch()["state"], "armed")

    def test_worker_that_never_opens(self):
        self.worker["early"] = 2
        self.limits["release"] = 20
        g = self.guard()
        self.assertTrue(g.line().startswith("ADMITTED "))
        began = time.monotonic()
        self.assertIn("scripted end", g.end("REFUSED", 2)["detail"])
        self.assertLess(time.monotonic() - began, 5, "the supervisor was asked to end")
        self.assertEqual(self.latch()["state"], "armed")
        for status, words in ((1, "exit status 1"), (3, "Switch the machine off")):
            self.worker["early"] = status
            g = self.guard()
            g.line()
            self.assertIn(words, g.end("ABORT", 3)["worker"])
            self.assertEqual(self.latch()["state"], "tripped")
            (self.at / "latch").unlink()

    def test_worker_that_is_another_one(self):
        for ready in ("READY gpu 3", "READY cpu 3", "READY native 4", "READY native 3 ", "ready"):
            with self.subTest(ready):
                self.worker["ready"] = ready
                g = self.guard()
                g.line()
                self.assertIn("expected 'READY native 3'", g.end("ABORT", 3)["detail"])
                (self.at / "latch").unlink()

    def test_loading_has_a_limit(self):
        self.worker["load"] = 60
        self.limits["load"] = 0.3
        g = self.guard()
        g.line()
        row = g.end("ABORT", 3)
        self.assertEqual(row["reason"], "timeout")
        self.assertIn("signal 9", row["worker"])


class Middle(Bench):
    def test_clean_session(self):
        g = self.guard()
        g.begin()
        self.order("pace 40")
        until(lambda: g.ask("PROMPT 50 51 52").split(" @ ")[1].split()[:2] == ["40", "40"])
        self.assertRegex(g.ask("STEP 100"), r"^TOP 4 0\.001 0\.5 0 100 9\.5( \d+ -?\d+\.\d+){19} @ 40 40 0\.\d{6}$")
        self.assertRegex(g.ask("PUSH 1 2 3"), r"^OK 7 0\.001 @ ")
        self.assertRegex(g.ask("MORE 1 2 3"), r"^TOP 10 ")
        self.assertRegex(g.ask("FIRST 9"), r"^OK 1 ")
        g.send("QUIT")
        row = g.end("DONE", 0)
        self.assertEqual(row["lowest_pace"], 40)
        self.assertGreaterEqual(row["operations"], 5)
        self.assertEqual(row["tokens"], 3 * (row["operations"] - 4) + 1 + 3 + 3 + 1)
        end, = self.log("end")
        self.assertEqual(end["pace"], 40, "the worker closes under a lease")
        self.assertEqual(self.latch()["state"], "armed")
        # And the next one starts.
        g = self.guard()
        g.begin()
        g.send("QUIT")
        g.end("DONE", 0)

    def test_bad_lease(self):
        """In the middle of an operation and between two. The answer that was on its way goes nowhere."""
        cases = [("freeze", "lease", "ms old"), ("revoke", "lease", "revoked"), ("wild", "lease", "pace of 101"), ("future", "lease", "ms old"),
                 ("breach", None, "breach: die 1 reads 71 degrees"), ("gone", "supervisor", "ended on its own"), ("chatter", "supervisor", "wrote something")]
        for word, reason, words in cases:
            for idle in (False, True):
                with self.subTest(word=word, idle=idle):
                    self.worker["trouble"] = {} if idle else {"1": "late 2"}
                    g = self.guard()
                    g.begin()
                    pid = self.log("start")[-1]["pid"]
                    self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "))
                    if not idle:
                        g.send("STEP 100")
                        until(lambda: len(self.log("operation")) % 2 == 0)
                    self.order(word)
                    took = until(lambda: not alive(pid), 1.5)
                    # A lease that is only old ends at 480 ms. Everything else is seen at the next look.
                    self.assertLess(took, 0.75 if word == "freeze" else 0.3)
                    row = g.end("ABORT", 3)
                    self.assertIn(words, json.dumps(row))
                    if reason:
                        self.assertEqual(row["reason"], reason, row)
                    self.assertIn("signal 9", row["worker"])
                    self.assertEqual(self.latch()["state"], "tripped")
                    self.assertEqual(row["supervisor"].startswith("the guard took its lease away, then "), word in ("freeze", "wild", "future", "chatter"), row)
                    if word == "freeze":
                        self.assertIn("0-Temperature", row["detail"])
                    again = Guard(self, self.at / "serve.json")
                    self.assertEqual(again.end("REFUSED", 2)["reason"], "latch")
                    (self.at / "latch").unlink()
                    (self.at / "log").unlink()

    def test_bad_worker(self):
        cases = [("silent", "timeout", "longer than"), ("error", "protocol", "ERROR projection Lost"), ("exit 1", "worker", "stopped Launch(Fault)"),
                 ("exit 0", "worker", "exit status 0"), ("exit 3", "worker", "exit status 3"), ("garbage", "protocol", "not ASCII"),
                 ("exit 2", "worker", "exit status 2"),  # it had opened the card by then, so this isn't its word for `refused` any more
                 ("half", "worker", "ended on its own"), ("position", "protocol", "is at token 4, not 3"), ("double", "protocol", "nobody asked"),
                 ("twice", "protocol", "twice"), ("nan", "protocol", "not a finite number"), ("order", "protocol", "out of order"), ("after", None, "")]
        for trouble, reason, words in cases:
            with self.subTest(trouble):
                self.limits.update(step=0.4 if trouble == "silent" else 5)
                self.worker["trouble"] = {"1": trouble}
                g = self.guard()
                g.begin()
                g.ask("PROMPT 50 51")
                g.send("STEP 100")
                if trouble == "after":
                    # It answers and dies. Whether the guard sees the end before it passes the answer on is a race, and both are right:
                    # the answer had been complete under a good lease. The fault is never lost.
                    line = g.line()
                    if line.startswith("TOP 3 "):
                        g.end("ABORT", 3)
                    else:
                        self.assertTrue(line.startswith("ABORT "), line)
                else:
                    row = g.end("ABORT", 3)
                    self.assertEqual(row["reason"], reason, row)
                    self.assertIn(words, row["detail"])
                    self.assertEqual("Switch the machine off" in row["worker"], trouble == "exit 3", row)
                    self.assertRegex(row["supervisor"], "^the guard took its lease away, then exit status", "otherwise it reads as if the supervisor had found something")
                g.process.wait(10)
                self.assertEqual(self.latch()["state"], "tripped")
                (self.at / "latch").unlink()

    def test_worker_that_takes_no_input(self):
        """It answers once and closes its input. Nobody waits for the limit of the next operation, which can be an hour."""
        self.limits.update(step=60)
        self.worker["trouble"] = {"0": "deaf"}
        g = self.guard()
        g.begin()
        g.ask("PROMPT 50 51")
        pid = self.log("start")[0]["pid"]
        until(lambda: not os.path.lexists(f"/proc/{pid}/fd/0"))
        g.send("STEP 100")
        row = g.end("ABORT", 3)
        self.assertEqual(row["reason"], "protocol", row)
        self.assertIn("takes no input", row["detail"])
        self.assertFalse(alive(pid))

    def test_worker_that_does_not_read(self):
        """It answers as if it had, until its input is full. A write that waits for room there would hold up the watch."""
        self.limits.update(step=60, batch=60, chunk=80)
        self.worker["trouble"] = {"0": "blind"}
        g = self.guard()
        g.begin()
        line = "PROMPT " + " ".join(["255"] * 80)
        answers = list(itertools.takewhile(lambda a: a.startswith("TOP 80 "), (g.ask(line) for _ in range(1000))))
        self.assertGreater(len(answers), 1)
        self.assertLess(len(answers), 1000, "its input was never full")
        self.assertEqual((g.line(), g.process.wait(10), self.latch()["state"]), (None, 3, "tripped"))
        self.assertIn("takes no input", self.latch()["detail"])

    def test_nothing_waits_for_the_next_look(self):
        """The guard looks before each operation. There is nothing to wait for then, and it would be a tick for each token."""
        g = self.guard()
        g.begin()
        for line in ("PROMPT 50 51", "CHECK"):
            with self.subTest(line):
                took = []
                for _ in range(40):
                    began = time.monotonic()
                    g.ask(line)
                    took.append(time.monotonic() - began)
                self.assertLess(statistics.median(took), guard.TICK_MS / 2000)
        g.send("QUIT")
        g.end("DONE", 0)

    def test_lease_that_the_guard_takes_away(self):
        """Something of the worker can outlive it, in the kernel or as a helper. It finds the lease gone, even if the supervisor leaves it there."""
        self.supervisor["end"] = "keep"
        self.worker.update(stuck=20, trouble={"0": "garbage"})
        g = self.guard()
        g.begin()
        stuck = self.log("stuck")[0]["pid"]
        self.addCleanup(lambda: alive(stuck) and os.kill(stuck, signal.SIGKILL))
        g.send("PROMPT 50 51")
        self.assertEqual(g.end("ABORT", 3)["reason"], "protocol")
        until(lambda: self.log("revoked"), 2)
        self.assertLess(self.log("revoked")[0]["age"], 480, "taken away, and not only old")

    def test_word_that_nobody_asked_for(self):
        self.worker["unasked"] = True
        g = self.guard()
        g.begin()
        self.assertIn("nobody asked for", g.end("ABORT", 3)["detail"])

    def test_first_operation_has_its_own_limit(self):
        self.limits.update(first=3, step=0.3, batch=0.3)
        self.worker["trouble"] = {"0": "late 0.6", "1": "late 0.6"}
        g = self.guard()
        g.begin()
        self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "))
        self.assertTrue(g.ask("PUSH 50 51").startswith("ABORT "))

    def test_mistake_of_the_server(self):
        """The worker never sees such a line, and it is no fault of the card."""
        many = "PROMPT " + " ".join(["50"] * 17)
        for line in ("GENERATE 3 0 1 0", "CLEAR", "PROMPT", "PROMPT 256", "PROMPT -1", "PROMPT 1  2", "STEP 1 2", "STEP 5", "prompt 1", "", many, "PROMPT 5\r"):
            with self.subTest(line[:30]):
                g = self.guard()
                g.begin()
                g.send(line)
                self.assertEqual(g.end("DONE", 0)["operations"], 0)
                self.assertEqual(self.log("operation"), [])
                self.assertEqual(self.latch()["state"], "armed")

    def test_context(self):
        g = self.guard()
        g.begin()
        for n in range(5):
            self.assertTrue(g.ask(("PUSH " if n else "FIRST ") + " ".join(["50"] * 16)).startswith(f"OK {16 * n + 16} "))
        g.send("STEP 50")
        g.end("DONE", 0)
        self.assertEqual(len(self.log("operation")), 5)


class Edits(Bench):
    """MARK keeps a point of the prompt, and EDIT and EDITPUSH go back there. The guard knows which mark the worker has, so a mistake of the
    server doesn't get as far as the worker. What does get there is watched like any other operation."""

    def setUp(self):
        super().setUp()
        self.row["prefix_reuse"] = True

    def test_edits(self):
        """Other ends for one prompt, one of them only half there when the next comes. Then a mark further on, and one after a new prompt."""
        g = self.guard()
        g.begin()
        steps = [("FIRST 50 51 52", "OK 3 "), ("MARK 1 3", "OK 3 "), ("MORE 60 61", "TOP 5 "), ("STEP 100", "TOP 6 "), ("EDIT 1 3 70", "TOP 4 "), ("EDITPUSH 1 3 80 81", "OK 5 "),
                 ("EDITPUSH 1 3 82 83", "OK 5 "), ("MORE 84", "TOP 6 "), ("MARK 4 6", "OK 6 "), ("EDIT 4 6 90 91", "TOP 8 "), ("EDIT 4 6 92", "TOP 7 "), ("PROMPT 50 51", "TOP 2 "),
                 ("MARK 5 2", "OK 2 "), ("MARK 6 2", "OK 2 "), ("EDIT 6 2 93", "TOP 3 ")]
        for line, want in steps:
            self.assertRegex(g.ask(line), "^" + want + r"0\.001 .*@ 100 100 0\.\d{6}$", line)
        g.send("QUIT")
        row = g.end("DONE", 0)
        self.assertEqual((row["operations"], row["tokens"]), (15, 18), "a mark is an operation and feeds nothing")
        self.assertEqual([r["fed"] for r in self.log("operation")],
                         [[50, 51, 52], [50, 51, 52], [50, 51, 52, 60, 61], [50, 51, 52, 60, 61, 100], [50, 51, 52, 70], [50, 51, 52, 80, 81], [50, 51, 52, 82, 83], [50, 51, 52, 82, 83, 84],
                          [50, 51, 52, 82, 83, 84], [50, 51, 52, 82, 83, 84, 90, 91], [50, 51, 52, 82, 83, 84, 92], [50, 51], [50, 51], [50, 51], [50, 51, 93]])
        self.assertEqual(self.latch()["state"], "armed")

    def refused(self, before, line, words):
        """The worker never sees the line and closes as it should, and the guard says why. No fault of the card."""
        g = self.guard()
        g.begin()
        for good in before:
            self.assertRegex(g.ask(good), "^(OK|TOP) ")
        g.send(line)
        self.assertEqual(g.end("DONE", 0)["operations"], len(before))
        until(lambda: g.words().endswith("\n"))
        self.assertEqual(g.words(), f"guard: refused the server's line: {words}\n")
        self.assertEqual([r["command"] for r in self.log("operation")], [good.split()[0] for good in before])
        self.assertEqual((len(self.log("end")), self.latch()["state"]), (1, "armed"))
        (self.at / "log").unlink()

    def test_marks_that_cannot_be(self):
        prompt, marked = ["PROMPT 50 51 52"], ["PROMPT 50 51 52", "MARK 5 3"]
        for before, line, words in (
                ([], "MARK 1 1", "MARK without a conversation"), ([], "MARK 1 0", "a mark and its position are numbers from 1"), (prompt, "MARK 0 3", "a mark and its position are numbers from 1"),
                (prompt, "MARK 1", "MARK without a mark and its position"), (prompt, "MARK 1 3 60", "MARK takes no tokens"), (prompt, "MARK 4294967296 3", "'4294967296' is not a number below 4294967296"),
                (prompt, "MARK 1 2", "a mark at token 2, and the worker is at token 3"), (prompt, "MARK 1 4", "a mark at token 4, and the worker is at token 3"),
                (prompt, "MARK 1 81", "a mark at token 81, and the worker is at token 3"), ([*marked, "PUSH 60"], "MARK 6 3", "a mark at token 3, and the worker is at token 4"),
                ([*marked, "EDITPUSH 5 3 60 61"], "MARK 6 3", "a mark at token 3, and the worker is at token 5"),
                (marked, "MARK 5 3", "mark 5 after mark 5, and each needs a higher number"), ([*marked, "PUSH 60"], "MARK 4 4", "mark 4 after mark 5, and each needs a higher number"),
                ([*marked, "PROMPT 50 51 52"], "MARK 5 3", "mark 5 after mark 5, and each needs a higher number"), ([*marked, "FIRST 50"], "MARK 1 1", "mark 1 after mark 5, and each needs a higher number")):
            with self.subTest(before=before, line=line):
                self.refused(before, line, words)

    def test_edits_that_cannot_be(self):
        """To a mark that was never made, that stands elsewhere, that a later one has replaced, or that a new prompt has made useless, even one of the same length."""
        prompt, marked = ["PROMPT 50 51 52"], ["PROMPT 50 51 52", "MARK 5 3"]
        for command in ("EDIT", "EDITPUSH"):
            for before, mark, words in (
                    ([], "1 1 60", f"{command} without a conversation"), (prompt, "1 3 60", "the worker has no mark 1 at token 3"), (marked, "4 3 60", "the worker has no mark 4 at token 3"),
                    (marked, "6 3 60", "the worker has no mark 6 at token 3"), (marked, "5 2 60", "the worker has no mark 5 at token 2"), (marked, "5 4 60", "the worker has no mark 5 at token 4"),
                    ([*marked, "PUSH 60"], "5 4 60", "the worker has no mark 5 at token 4"), ([*marked, "PUSH 60", "MARK 6 4"], "5 3 60", "the worker has no mark 5 at token 3"),
                    ([*marked, "PUSH 60", "MARK 6 4"], "6 3 60", "the worker has no mark 6 at token 3"), ([*marked, "MARK 6 3"], "5 3 60", "the worker has no mark 5 at token 3"),
                    ([*marked, "PROMPT 50 51 52"], "5 3 60", "the worker has no mark 5 at token 3"), ([*marked, "FIRST 50 51 52"], "5 3 60", "the worker has no mark 5 at token 3"),
                    (marked, "5 3", "0 tokens in one operation, and 1 to 16 are allowed"), (marked, "5 3 " + " ".join(["60"] * 17), "17 tokens in one operation, and 1 to 16 are allowed"),
                    (marked, "5 3 256", "'256' is not a number below 256")):
                with self.subTest(before=before, line=f"{command} {mark}"):
                    self.refused(before, f"{command} {mark}", words)

    def test_only_where_it_is_switched_on(self):
        for off in ({}, {"prefix_reuse": False}):
            self.row.pop("prefix_reuse", None)
            self.row.update(off)
            for line in ("MARK 1 3", "EDIT 1 3 60", "EDITPUSH 1 3 60"):
                with self.subTest(off=off, line=line):
                    self.refused(["PROMPT 50 51 52"], line, f"{line.split()[0]} needs prefix_reuse in the configuration")

    def test_context(self):
        """All 80 positions are taken. What stands behind the mark makes room for the edit, and not for one token more."""
        full = ["FIRST " + " ".join(["50"] * 16), *["PUSH " + " ".join(["50"] * 16)] * 3, "PUSH 50 50 50 50 50 50", "MARK 1 70", "PUSH " + " ".join(["51"] * 10)]
        edit = "EDIT 1 70 " + " ".join(["52"] * 10)
        self.refused([*full, edit, edit], edit + " 52", "the context has 80 positions")
        self.refused([*full, "MARK 2 80"], "EDIT 2 80 52", "the context has 80 positions")

    def test_limits(self):
        """A mark and an edit with one token have the limit of a token, and an edit with more the one of several."""
        self.limits.update(step=0.5, batch=5)
        for before, line, late in (([], "MARK 1 2", True), (["MARK 1 2"], "EDIT 1 2 60", True), (["MARK 1 2"], "EDITPUSH 1 2 60", True), (["MARK 1 2"], "EDIT 1 2 60 61", False),
                                   (["MARK 1 2"], "EDITPUSH 1 2 60 61", False)):
            with self.subTest(line):
                self.worker["trouble"] = {line.split()[0]: "late 0.9"}
                g = self.guard()
                g.begin()
                for good in ("PROMPT 50 51", *before):
                    self.assertRegex(g.ask(good), "^(OK|TOP) 2 ")
                g.send(line)
                if late:
                    row = g.end("ABORT", 3)
                    self.assertEqual((row["reason"], row["detail"]), ("timeout", f"{line.split()[0]} took longer than 0.5 s"))
                    (self.at / "latch").unlink()
                else:
                    self.assertRegex(g.line(), "^(OK|TOP) 4 ")
                    g.send("QUIT")
                    g.end("DONE", 0)

    def test_server_that_leaves(self):
        """In the middle of each of them. The operation comes to its end, the worker closes, and the next one can start."""
        for line in ("MARK 2 2", "EDIT 1 2 60 61", "EDITPUSH 1 2 60 61"):
            with self.subTest(line):
                self.worker["trouble"] = {"2": "late 0.3"}
                g = self.guard()
                g.begin()
                g.ask("PROMPT 50 51")
                g.ask("MARK 1 2")
                g.send(line)
                until(lambda: len(self.log("operation")) == 3)
                g.process.stdin.close()
                self.assertRegex(g.line(), "^(OK|TOP) ")
                self.assertEqual(g.end("DONE", 0)["operations"], 3)
                self.assertEqual((len(self.log("quit")), self.latch()["state"]), (1, "armed"))
                (self.at / "log").unlink()

    def test_bad_lease(self):
        """In the middle of each of them. The answer that was on its way goes nowhere, and neither does the mark."""
        for line in ("MARK 2 2", "EDIT 1 2 60 61", "EDITPUSH 1 2 60 61"):
            for word, words in (("freeze", "ms old"), ("revoke", "revoked"), ("breach", "breach: die 1 reads 71 degrees")):
                with self.subTest(line=line, word=word):
                    self.worker["trouble"] = {"2": "late 2"}
                    g = self.guard()
                    g.begin()
                    pid = self.log("start")[-1]["pid"]
                    self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "))
                    self.assertTrue(g.ask("MARK 1 2").startswith("OK 2 "))
                    g.send(line)
                    until(lambda: len(self.log("operation")) == 3)
                    self.order(word)
                    self.assertLess(until(lambda: not alive(pid), 1.5), 0.75 if word == "freeze" else 0.3)
                    row = g.end("ABORT", 3)
                    self.assertIn(words, json.dumps(row))
                    self.assertEqual((row["operations"], self.latch()["state"]), (2, "tripped"))
                    (self.at / "latch").unlink()
                    (self.at / "log").unlink()

    def test_bad_worker(self):
        """It says that something went wrong, that it is somewhere else than it should be, too much, too little or nothing at all. That is no mistake of the
        server any more: the guard had found nothing wrong with the line."""
        for line in ("MARK 2 2", "EDIT 1 2 60 61", "EDITPUSH 1 2 60 61"):
            command, at = line.split()[0], 2 if line == "MARK 2 2" else 4
            for trouble, reason, words in (("error", "protocol", f"{command} was answered with 'ERROR projection Lost"), ("position", "protocol", f"the worker is at token {at + 1}, not {at}"),
                                           ("double", "protocol", "nobody asked"), ("half", "worker", "ended on its own"), ("garbage", "protocol", "not ASCII"), ("exit 1", "worker", "stopped Launch(Fault)")):
                with self.subTest(line=line, trouble=trouble):
                    self.worker["trouble"] = {"2": trouble}
                    g = self.guard()
                    g.begin()
                    g.ask("PROMPT 50 51")
                    g.ask("MARK 1 2")
                    g.send(line)
                    row = g.end("ABORT", 3)
                    self.assertEqual((row["reason"], row["operations"], self.latch()["state"]), (reason, 2, "tripped"), row)
                    self.assertIn(words, row["detail"])
                    (self.at / "latch").unlink()


class Scripted(Bench):
    def test_marks_that_a_worker_refuses(self):
        """The scripted worker without a guard. It looks at each mark again, so that one that the guard lets through by mistake shows in the other
        tests. After ERROR it has what it had before."""
        self.lay(latch=False)
        page = lease.Page()
        self.addCleanup(os.close, page.fd)
        self.addCleanup(os.close, page.readable)
        begun, now = [50, 51, 52], [50, 51, 52, 60]
        steps = [("MARK 1 1", "ERROR", []), ("FIRST 50 51 52", "OK", begun), ("MARK 5 3", "OK", begun), ("PUSH 60", "OK", now)]
        for mark in ("", " 5", " x 4", " 6 x", " 0 4", " 6 0", " -6 4", " 5 4", " 4 4", " 6 3", " 6 5", " 4294967296 4", " 6 4 60"):
            steps += [("MARK" + mark, "ERROR", now), ("PUSH 61", "OK", [*now, 61]), ("EDITPUSH 5 3 60", "OK", now)]  # the tokens and the mark are still there
        for mark in ("", " 5", " 5 3", " 5 3 x", " 5 4 60", " 6 3 60", " 0 3 60", " 4294967301 3 60"):
            steps += [("EDIT" + mark, "ERROR", now), ("EDITPUSH" + mark, "ERROR", now)]
        steps += [("PUSH x", "ERROR", now), ("CLEAR", "ERROR", now), ("EDIT 5 3 70", "TOP", [*begun, 70]), ("MARK 4294967295 4", "OK", [*begun, 70]),
                  ("EDITPUSH 4294967295 4 71", "OK", [*begun, 70, 71]), ("FIRST 50 51 52", "OK", begun), ("EDIT 4294967295 3 70", "ERROR", begun), ("MARK 4294967295 3", "ERROR", begun)]
        done = subprocess.run([sys.executable, "-IB", str(self.at / "scripted.py")], input="".join(f"{line}\n" for line, _, _ in steps) + "QUIT\n", capture_output=True, text=True, timeout=20,
                              env={"NANO_GUARD_FD": str(page.readable)}, pass_fds=(page.readable,))
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        did = zip(steps, done.stdout.splitlines()[1:], self.log("operation"), strict=True)
        self.assertEqual([(line, answer.split(" ")[0], row["fed"]) for (line, _, _), answer, row in did], steps)


class End(Bench):
    def test_worker_that_does_not_close(self):
        cases = [("1", "worker", "exit status 1"), ("3", "worker", "exit status 3"), ("chatter", "protocol", "while it closed"), ("hang", "timeout", "didn't close")]
        self.limits["quit"] = 0.5
        for end, reason, words in cases:
            with self.subTest(end):
                self.worker["quit"] = end
                g = self.guard()
                g.begin()
                g.ask("PROMPT 50 51")
                g.send("QUIT")
                row = g.end("ABORT", 3)
                self.assertEqual(row["reason"], reason, row)
                self.assertIn(words, row["detail"])
                self.assertEqual(self.latch()["state"], "tripped")
                (self.at / "latch").unlink()

    def test_worker_that_says_a_lot_while_it_closes(self):
        """More than fits into a pipe. Somebody has to read it, or the worker never ends and a good session looks like a fault."""
        self.worker["quit"] = "noisy"
        g = self.guard()
        g.begin()
        g.send("QUIT")
        g.end("DONE", 0)
        self.assertEqual(self.latch()["state"], "armed")

    def test_worker_that_closes_its_output_first(self):
        """Its last line has been said, so that is no fault, however long the rest takes. An output that has ended can always be read, and
        that must not keep the guard awake."""
        self.worker["quit"] = "shut 1.3"
        g = self.guard()
        g.begin()
        before = os.times()
        g.send("QUIT")
        g.end("DONE", 0)
        now = os.times()
        self.assertLess(now.children_user + now.children_system - before.children_user - before.children_system, 1, "seconds of a processor, for all three")
        self.assertEqual(self.latch()["state"], "armed")

    def test_lease_that_ends_while_the_worker_closes(self):
        """The worker is left alone until it has ended, and even an exit status of 0 doesn't hide the fault."""
        for word in ("freeze", "revoke", "breach"):
            with self.subTest(word):
                self.worker["quit"] = "slow 0.8"
                g = self.guard()
                g.begin()
                g.send("QUIT")
                until(lambda: self.log("quit"))
                self.order(word)
                row = g.end("ABORT", 3)
                self.assertIn(row["reason"], ("lease", "supervisor"))
                self.assertIn("exit status 0", row["worker"])
                self.assertEqual(self.latch()["state"], "tripped")
                (self.at / "latch").unlink()
                (self.at / "log").unlink()

    def test_supervisor_that_does_not_end(self):
        self.limits["release"] = 0.4
        for end, words in (("never", "didn't end"), ("keep", "without revoking"), ("3", "exit status 3")):
            with self.subTest(end):
                self.supervisor["end"] = end
                g = self.guard()
                g.begin()
                g.send("QUIT")
                row = g.end("ABORT", 3)
                self.assertEqual(row["reason"], "supervisor")
                self.assertIn(words, row["detail"])
                self.assertIn("exit status 0", row["worker"])
                self.assertEqual("ended by signal 9" in row["supervisor"], end == "never", row)
                (self.at / "latch").unlink()

    def test_server_that_leaves(self):
        for how in ("closes", "stops reading", "SIGTERM"):
            with self.subTest(how):
                self.worker["trouble"] = {"1": "late 0.4"}
                g = self.guard()
                g.begin()
                g.ask("PROMPT 50 51")
                g.send("STEP 100")
                until(lambda: len(self.log("operation")) == 2)
                if how == "SIGTERM":
                    g.process.send_signal(signal.SIGTERM)
                else:
                    (g.process.stdin if how == "closes" else g.process.stdout).close()
                self.assertEqual(g.process.wait(5), 0, g.words())
                self.assertEqual(len(self.log("quit")), 1, "the operation ended and the worker closed")
                self.assertEqual(self.latch()["state"], "armed")
                (self.at / "log").unlink()

    def test_server_that_does_not_read(self):
        """It lives, and the pipe from the guard is full. A write that waits for room there would hold up the watch."""
        g = self.guard()
        g.begin()
        try:
            for _ in range(200):
                g.process.stdin.write(b"CHECK\n" * 500)
        except BrokenPipeError:
            pass
        self.assertEqual(g.process.wait(10), 0, g.words())
        self.assertEqual((len(self.log("quit")), self.latch()["state"]), (1, "armed"))
        said = g.process.stdout.read()
        self.assertEqual(said, b"CURRENT\n" * (len(said) // 8), "whole lines, and none after the first that didn't fit")

    def test_guard_that_is_killed(self):
        self.worker["trouble"] = {"1": "late 5"}
        g = self.guard()
        g.begin()
        pid = self.log("start")[0]["pid"]
        g.ask("PROMPT 50 51")
        g.send("STEP 100")
        until(lambda: len(self.log("operation")) == 2)
        g.process.kill()
        self.assertLess(until(lambda: not alive(pid)), 0.3)
        g.process.wait()
        self.assertEqual(self.latch()["state"], "running")
        again = Guard(self, self.at / "serve.json")
        self.assertIn("never finished", again.end("REFUSED", 2)["detail"])

    def test_latch_that_cannot_be_written(self):
        """A full disk. The file still says `running`, so nothing starts again."""
        g = self.guard()
        g.begin()
        (self.at / "latch.partial").mkdir()
        g.send("QUIT")
        g.end("ABORT", 3)
        self.assertEqual(self.latch()["state"], "running")


class Watch(Bench):
    """Nothing may hold up the look at the lease. Where it was held up all the same, nobody can say that the lease was good."""

    def ends(self):
        """Standard errors that nobody reads. (name, what the guard gets)"""
        ours, theirs = os.pipe()
        yield "pipe", ours, theirs
        a, b = socket.socketpair()
        yield "socket", a.detach(), b.detach()
        yield "terminal", *os.openpty()

    def test_log_that_nobody_reads(self):
        """A pager, a stopped terminal, a journal that hangs. The worker's words stay where they are, and the watch goes on."""
        for name, ours, theirs in self.ends():
            with self.subTest(name):
                self.setUp()
                self.worker["trouble"] = {"1": "noisy 4000000"}
                g = self.guard(errors=theirs)
                g.begin()
                pid = self.log("start")[-1]["pid"]
                g.ask("PROMPT 50 51")
                g.send("STEP 100")
                until(lambda: len(self.log("operation")) == 2)
                time.sleep(0.5)
                self.order("revoke")
                self.assertLess(until(lambda: not alive(pid), 2), 0.3)
                row = g.end("ABORT", 3)
                self.assertEqual(row["reason"], "lease", row)
                self.assertTrue(os.get_blocking(theirs), "the terminal of whoever started the server is left as it was")
                os.close(ours)
                os.close(theirs)

    def test_log_that_somebody_reads(self):
        for name, ours, theirs in self.ends():
            with self.subTest(name):
                self.setUp()
                self.worker["trouble"] = {"0": "exit 1"}
                g = self.guard(errors=theirs)
                g.begin()
                g.send("PROMPT 50 51")
                g.end("ABORT", 3)
                self.assertTrue(select.select([ours], [], [], 0)[0], "nothing came")
                self.assertIn(b"fitq: stopped Launch(Fault)", os.read(ours, 4096))
                os.close(ours)
                os.close(theirs)

    def test_log_in_a_file(self):
        """A disk can hang as well, and nothing says so beforehand. So the guard writes to none while it watches."""
        with open(self.at / "errors", "wb") as f:
            self.worker["trouble"] = {"1": "noisy 4000"}
            g = self.guard(errors=f)
            g.begin()
            g.ask("PROMPT 50 51")
            g.send("STEP 100")
            until(lambda: len(self.log("operation")) == 2)
            time.sleep(0.2)
            self.order("revoke")
            self.assertEqual(g.end("ABORT", 3)["reason"], "lease")
            self.assertEqual(os.fstat(f.fileno()).st_size, 0)
        self.assertIn("a long story", self.latch()["worker"], "its last words are kept all the same")

    def test_output_that_ends(self):
        """Neither can say anything from here on, and both live on. Nobody waits for the limit of the operation, which can be an hour."""
        self.limits.update(step=60)
        self.worker["trouble"] = {"1": "shut"}
        g = self.guard()
        g.begin()
        pid = self.log("start")[0]["pid"]
        g.ask("PROMPT 50 51")
        g.send("STEP 100")
        row = g.end("ABORT", 3)
        self.assertEqual(row["reason"], "protocol", row)
        self.assertIn("closed its output", row["detail"])
        self.assertFalse(alive(pid))
        (self.at / "latch").unlink()
        self.worker["trouble"] = {}
        g = self.guard()
        g.begin()
        self.order("shut")
        row = g.end("ABORT", 3)
        self.assertEqual(row["reason"], "supervisor", row)
        self.assertIn("closed its output", row["detail"])

    def test_guard_that_was_away(self):
        """It is stopped. The supervisor falls silent for longer than a lease lasts, and is back before the guard is. Nothing on the page
        tells of that."""
        g = self.guard()
        g.begin()
        g.ask("PROMPT 50 51")
        pid, supervisor = self.log("start")[0]["pid"], child_of(g.process.pid, "double.py")
        os.kill(g.process.pid, signal.SIGSTOP)
        os.kill(supervisor, signal.SIGSTOP)
        time.sleep(0.8)
        os.kill(supervisor, signal.SIGCONT)
        time.sleep(0.1)
        os.kill(g.process.pid, signal.SIGCONT)
        row = g.end("ABORT", 3)
        self.assertRegex(row["detail"], "nobody looked at the lease for [0-9]{3,4} ms")
        self.assertFalse(alive(pid))
        self.assertEqual(self.latch()["state"], "tripped")

    def test_guard_that_was_away_at_the_end(self):
        """It is held up right after a look, the worker closes meanwhile, and nobody knows whether the lease was good for that long."""
        self.worker["quit"] = "slow 0.2"
        g = self.guard(program=self.patched("import time\nreal = guard.Guard.fault\ndef fault(self):\n    found = real(self)\n"
                                            "    if self.closing and self.worker.process.returncode is None:\n        time.sleep(0.6)\n    return found\nguard.Guard.fault = fault"))
        g.begin()
        g.send("QUIT")
        row = g.end("ABORT", 3)
        self.assertRegex(row["detail"], "nobody looked at the lease for [0-9]{3,4} ms")
        self.assertIn("exit status 0", row["worker"])
        self.assertEqual(self.latch()["state"], "tripped")

    def patched(self, line):
        """guard.main with one thing changed that no test can bring about from outside."""
        path = self.at / "patched.py"
        path.write_text(f"import sys\nsys.path.insert(0, {str(SERVE)!r})\nimport guard\n{line}\nsys.exit(guard.main(sys.argv[1:]))\n")
        return path

    def test_machine_that_slept(self):
        """The clock of the lease stands still meanwhile, so the lease looks as fresh as before. Here the other clock jumps."""
        jump = self.at / "slept"
        g = self.guard(program=self.patched("import os, time\nreal = time.clock_gettime\n"
                                            f"time.clock_gettime = lambda c: real(c) + 3600 * (c == time.CLOCK_BOOTTIME and os.path.exists({str(jump)!r}))"))
        g.begin()
        g.ask("PROMPT 50 51")
        jump.touch()
        self.assertRegex(g.end("ABORT", 3)["detail"], "nobody looked at the lease for 36[0-9]{5} ms")

    def test_server_that_leaves_before_the_worker_starts(self):
        g = self.guard(program=self.patched("import time\nimport latch\nreal = latch.Latch.write\n"
                                            "latch.Latch.write = lambda *a, **k: (time.sleep(0.3), real(*a, **k))"))
        self.assertTrue(g.line().startswith("ADMITTED "))
        g.process.stdin.close()
        g.end("DONE", 0)
        self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"))

    def test_server_that_leaves_before_the_lease(self):
        """It may take a minute until the first lease. Nobody waits for it without a server."""
        self.supervisor["now"] = "revoke"
        self.limits["grant"] = 30
        g = self.guard()

        def supervisor():
            try:
                return child_of(g.process.pid, "double.py")
            except AssertionError:
                return None  # not yet

        until(supervisor)
        g.process.stdin.close()
        g.end("DONE", 0)
        self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"))

    def test_lease_that_ends_before_the_worker_starts(self):
        """While the latch is being written. A disk can take its time over that."""
        word = self.at / "word"
        word.write_text("revoke")
        g = self.guard(program=self.patched("import os, time\nimport latch\nreal = latch.Latch.write\ndef write(self, state, **more):\n    if state == 'running':\n"
                                            f"        os.replace({str(word)!r}, {str(self.at / 'orders.now')!r})\n        time.sleep(0.3)\n"
                                            "    real(self, state, **more)\nlatch.Latch.write = write"))
        self.assertTrue(g.line().startswith("ADMITTED "))
        self.assertEqual(g.end("REFUSED", 2)["reason"], "lease")
        self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"))

    def test_lease_that_ends_beside_an_operation(self):
        """Right before the line goes to the worker, which must not see it then. Or right after the worker has answered, and then the server must not hear
        of it. Nobody was looking at that moment, so only the look that belongs to the operation can find it."""
        before = "real = guard.Guard.look\ndef look(self, wait=guard.TICK_MS):\n    real(self, wait)\n    if self.operations == 2 and not wait:\n        self.page.revoke()\nguard.Guard.look = look"
        after = "real = guard.Guard.line_of\ndef line_of(self, *a):\n    line = real(self, *a)\n    if self.operations == 2:\n        self.page.revoke()\n    return line\nguard.Guard.line_of = line_of"
        self.row["prefix_reuse"] = True
        for line in ("STEP 60", "MARK 2 2", "EDIT 1 2 60", "EDITPUSH 1 2 60"):
            for patch, seen in ((before, 2), (after, 3)):
                with self.subTest(line=line, seen=seen):
                    g = self.guard(program=self.patched(patch))
                    g.begin()
                    self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "))
                    self.assertTrue(g.ask("MARK 1 2").startswith("OK 2 "))
                    g.send(line)
                    row = g.end("ABORT", 3)
                    # The second one if the supervisor finds our word there before the guard has looked again.
                    self.assertRegex(row["detail"], "revoked the lease|somebody else wrote the lease")
                    self.assertEqual((row["operations"], len(self.log("operation")), self.latch()["state"]), (2, seen, "tripped"))
                    (self.at / "latch").unlink()
                    (self.at / "log").unlink()

    def test_supervisor_that_no_kill_ends(self):
        """It is in the kernel, in a read that doesn't come back. A second one would only hang there too, so this trips without a worker."""
        self.supervisor = {"now": "revoke", "end": "never"}
        self.limits.update(grant=0.2, release=0.2)
        g = self.guard(program=self.patched("guard.Child.kill = lambda self: None\nguard.LAST_WAIT = 0.3"))
        row = g.end("REFUSED", 2)
        self.assertIn("no lease", row["detail"])
        self.assertEqual(self.log(), [])
        self.assertEqual(self.latch()["state"], "tripped")
        self.assertIn("still in the kernel", self.latch()["supervisor"])

    def test_child_that_takes_a_moment_to_die(self):
        """The kernel ends a killed program when it gets to it. Only one that lives on for seconds hangs there, and that is what trips a card
        without a worker and tells somebody to switch the machine off."""
        program = self.patched("import threading\nreal = guard.Child.kill\nguard.Child.kill = lambda self: threading.Timer(0.3, real, (self,)).start()")
        self.worker["trouble"] = {"0": "garbage"}
        g = self.guard(program=program)
        g.begin()
        g.send("PROMPT 50 51")
        self.assertEqual(g.end("ABORT", 3)["worker"], "ended by signal 9")
        (self.at / "latch").unlink()
        self.supervisor = {"now": "revoke", "end": "never"}
        self.limits.update(grant=0.2, release=0.2)
        self.assertIn("no lease", self.guard(program=program).end("REFUSED", 2)["detail"])
        self.assertEqual(self.latch()["state"], "armed")

    def test_refused_is_never_said_after_a_worker(self):
        """An error in the guard itself, while it takes a worker down. The server must not read that as `no worker was started`."""
        self.worker["trouble"] = {"0": "exit 1"}
        g = self.guard(program=self.patched("def broken(*_): raise OSError(5, 'planted')\nguard.Guard.dismiss = broken"))
        g.begin()
        pid = self.log("start")[0]["pid"]
        g.send("PROMPT 50 51")
        line = g.line()
        self.assertFalse((line or "").startswith(("REFUSED", "DONE")), line)
        self.assertNotIn(g.process.wait(10), (0, 2))
        self.assertFalse(alive(pid))
        self.assertEqual(self.latch()["state"], "tripped")


class Files(unittest.TestCase):
    """What only shows after a power cut, or if a supervisor does something that none of ours does."""

    def test_order_of_a_durable_write(self):
        """First the bytes are on the disk, then the name, then the folder. Any other order can leave an empty latch or the old one."""
        with tempfile.TemporaryDirectory(dir=os.environ.get("SERVE_SCRATCH")) as at:
            path, did = Path(at) / "latch", []
            real = {name: getattr(os, name) for name in ("fsync", "replace", "link")}

            def fsync(fd):
                kind = os.fstat(fd)
                did.append("folder" if stat.S_ISDIR(kind.st_mode) else f"{kind.st_size} bytes")
                real["fsync"](fd)

            with mock.patch.multiple(os, fsync=fsync, replace=lambda *a: (did.append("name"), real["replace"](*a)),
                                     link=lambda *a: (did.append("name"), real["link"](*a))):
                latch._durable(path, "armed", new=True)
                latch._durable(path, "tripped")
            self.assertEqual(did, ["5 bytes", "name", "folder", "7 bytes", "name", "folder"])
            self.assertEqual(([p.name for p in Path(at).iterdir()], path.read_text(), path.stat().st_mode & 0o777), (["latch"], "tripped", 0o600))

    def test_page_that_keeps_its_size(self):
        """Whoever reads a page that has become shorter is killed. That would be the guard."""
        page = lease.Page()
        for size in (0, 100, 8192):
            self.assertRaises(PermissionError, os.ftruncate, page.fd, size)
        self.assertRaises(PermissionError, fcntl.fcntl, page.fd, lease.F_ADD_SEALS, 0x10)  # F_SEAL_FUTURE_WRITE, or any other
        with self.assertRaises(PermissionError):
            mmap.mmap(page.readable, lease.BYTES)

    def test_python_without_names_for_seals(self):
        """uv's was built against an older glibc. The kernel is the same."""
        code = "import fcntl; [delattr(fcntl, n) for n in dir(fcntl) if 'SEAL' in n]; import lease; lease.Page()"
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=SERVE, capture_output=True, text=True, timeout=20)
        self.assertEqual((done.returncode, done.stderr), (0, ""))


class Children(unittest.TestCase):
    """Two moments that no test can bring about from outside, because the kernel decides when they come."""

    def test_guard_that_died_first(self):
        """Between the fork and the child's request to the kernel to be killed with it. The child belongs to somebody else by then."""
        for parent, status in ((os.getpid(), 0), (os.getpid() + 1, 124)):
            self.assertEqual(subprocess.run(["/bin/true"], preexec_fn=guard.die_with_parent(parent)).returncode, status)

    def test_number_that_somebody_else_has(self):
        """A child that has ended and been waited for. Its number is free, and can be that of any other program."""
        with open("/dev/null", "rb") as f, mock.patch("os.killpg") as killpg:
            child = guard.Child("worker", ["/bin/true"], f.fileno(), None, {}, ())
            self.assertTrue(child.reap(10))
            child.kill()
            killpg.assert_not_called()
            for stream in (child.process.stdin, child.process.stdout, child.process.stderr):
                stream.close()


class Cards(Bench):
    """The way from two nodes to two PCI addresses, on a made-up /sys. What the native mode does with them is in test_native."""

    def test_cards(self):
        good = lay_cards(self.at / "good")
        self.assertEqual(settings.cards(NODES, good), DIES)
        point_nodes(good, DIES[::-1])
        self.assertEqual(settings.cards(NODES, good), DIES[::-1])
        last = ("0000:03:1f.7", "ffff:ff:1f.0")
        self.assertEqual(settings.cards(NODES, lay_cards(self.at / "last", dies=last)), last)
        for tree, nodes, words in ((lay_cards(self.at / "slot", dies=("0000:03:00.0", "0000:04:20.0")), NODES, "0000:04:20.0, which is no PCI address"),
                                   (lay_cards(self.at / "nvidia", driver="nvidia"), NODES, "not to nouveau"),
                                   (lay_cards(self.at / "other", device="0x2684"), NODES, "no K80 die"),
                                   (good, ["/dev/null", "/dev/null"], "one die"), (good, ["/dev/null", "/dev/full"], "/dev/full"),
                                   (good, ["/dev/null", str(self.at / "config.json")], "not a device")):
            with self.assertRaisesRegex(settings.Unusable, words):
                settings.cards(nodes, tree)


if __name__ == "__main__":
    unittest.main(verbosity=2)
