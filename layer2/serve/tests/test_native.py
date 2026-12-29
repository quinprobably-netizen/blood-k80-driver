"""The native mode of the unchanged guard.py, on a /sys that is written here, in the sandbox. The null and zero devices stand for the nodes and
scripts for both programs, so there is no card. The one in place of the supervisor says `live`, because the guard would never get to its other
rules otherwise. It exists only here: double.py by itself can't be started the way the native mode starts a supervisor.
"""
import json
import os
import shutil
import signal
import sys
import unittest
from pathlib import Path

from bench import DIES, NODES, Bench, Guard, alive, lay_cards, point_nodes, sha, until

import session as sessions
import settings

SYS = Path("/sys")
SEVEN = ["temperature", "power", "ecc", "retired_pages", "pcie_errors", "kernel_log", "power_cap"]


class Board(Bench):
    """Two made-up dies, and a supervisor that says `live` about them."""

    @classmethod
    def setUpClass(cls):
        SYS.mkdir()  # an error on a host, which has one

    @classmethod
    def tearDownClass(cls):
        SYS.rmdir()

    def setUp(self):
        super().setUp()
        self.addCleanup(lambda: [shutil.rmtree(p) for p in SYS.iterdir()])
        lay_cards(SYS)
        watcher = self.at / "watcher.py"
        watcher.write_text(f"""#!/usr/bin/python3 -IB
import json, os, sys
with open({str(self.at / "watched")!r}, "w") as f:
    json.dump({{"argv": sys.argv[1:], "environment": dict(os.environ)}}, f)
os.execv({str(self.at / "double.py")!r}, ["double.py", {str(self.at / "orders")!r}])
""")
        watcher.chmod(0o700)
        (self.at / "policy.json").write_text("{}")
        self.arguments = ["live", "--policy", str(self.at / "policy.json"), "--policy-sha256", sha(self.at / "policy.json"), *DIES]
        self.row.update(mode="native", devices=NODES, supervisor={"command": [str(watcher), *self.arguments], "sha256": sha(watcher)})
        self.supervisor = {"hello": {"source": "live", "covers": SEVEN}}

    def native(self):
        return Guard(self, self.lay(), settings.FLAG)


class Native(Board):
    def refused(self, reason, words):
        row = self.native().end("REFUSED", 2)
        self.assertEqual(row["reason"], reason, row)
        self.assertRegex(row["detail"], words)
        self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"), "no worker, and no fault")

    def test_what_both_programs_get(self):
        """The worker is told which dies it has to find behind the nodes. The supervisor isn't told by the environment, and says it itself."""
        self.row["worker"].update(video_weights=True, video_kv=False, fuse_pairs=True)
        os.environ["NANO_GUARD_BOARD"] = "0000:81:00.0,0000:82:00.0"
        self.addCleanup(os.environ.pop, "NANO_GUARD_BOARD")
        g = self.native()
        self.assertEqual(g.begin(), {"mode": "native", "source": "live", "board": list(DIES), "covers": SEVEN})
        start, = self.log("start")
        self.assertEqual(start["argv"][:5] + start["argv"][-1:], ["--video-weights", "--fuse-pairs", "serve", *NODES, settings.FLAG])
        self.assertEqual(start["environment"].keys() - {"LC_CTYPE"}, {"NANO_GUARD_FD", "LC_ALL", "NANO_GUARD_BOARD"})
        self.assertEqual(start["environment"]["NANO_GUARD_BOARD"], "0000:03:00.0,0000:04:00.0")
        cards = [f"/sys/devices/pci0000:00/{die}" for die in DIES]
        self.assertEqual(start["files"], [str(self.at / "log"), "/memfd:k80-lease (deleted)", *cards], "the lease and the locks on its two dies")
        watched = json.loads((self.at / "watched").read_text())
        self.assertEqual(watched["argv"], self.arguments)
        self.assertEqual(watched["environment"].keys() - {"LC_CTYPE"}, {"NANO_GUARD_FD", "LC_ALL"})
        self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "))
        g.send("QUIT")
        g.end("DONE", 0)
        self.assertEqual(self.latch()["state"], "armed")

    def test_the_other_way_round(self):
        """The first node belongs to the second die. All three name them in the order of the nodes."""
        self.lay()
        point_nodes(SYS, DIES[::-1])
        self.refused("configuration", "supervisor.command names")
        self.row["supervisor"]["command"][-2:] = DIES[::-1]
        self.refused("supervisor", "it watches .*, and the worker would use")
        self.supervisor["hello"]["board"] = DIES[::-1]
        g = self.native()
        g.begin()
        self.assertEqual(self.log("start")[0]["environment"]["NANO_GUARD_BOARD"], "0000:04:00.0,0000:03:00.0")
        g.send("QUIT")
        g.end("DONE", 0)

    def test_supervisor_that_is_not_enough(self):
        cases = [({"source": "synthetic"}, "its source is 'synthetic', and native needs 'live'"), ({"source": None}, "lacks source"),
                 ({"board": DIES[::-1]}, "it watches"), ({"board": ["0000:05:00.0", "0000:06:00.0"]}, "it watches"),
                 ({"board": [DIES[0], "0000:05:00.0"]}, "it watches"), ({"boot_id": "11111111-2222-4333-8444-555555555555"}, "another boot"),
                 ({"covers": ["temperature", "power", "pcie_errors", "kernel_log", "power_cap"]}, "doesn't watch ecc, retired_pages")]  # all that stock nouveau has
        cases += [({"covers": [c for c in SEVEN if c != lost]}, f"doesn't watch {lost}$") for lost in SEVEN]
        for change, words in cases:
            with self.subTest(change):
                self.supervisor = {"hello": {"source": "live", "covers": SEVEN, **change}}
                self.refused("supervisor", words)

    def test_command_of_the_supervisor(self):
        """Its policy is as fixed as its program, and it can't be started on recorded or invented readings."""
        policy = ["--policy", str(self.at / "policy.json")]
        pin = ["--policy-sha256", sha(self.at / "policy.json")]
        self.lay()
        for arguments, words in (
                ([], "needs `live`"), (["synthetic", "--root", str(self.at), *policy, *pin, *DIES], "needs `live`"), (["look", *policy, *pin, *DIES], "needs `live`"),
                ([str(self.at / "orders")], "needs `live`"), (["live", "--root", str(self.at), *policy, *pin, *DIES], "--root is unknown here"),
                (["live", *policy, *DIES], "--policy-sha256 is not a SHA-256"), (["live", *pin, *DIES], "--policy is not an absolute path"),
                (["live", "--policy", "policy.json", *pin, *DIES], "not an absolute path"), (["live", *policy, "--policy-sha256", "0", *DIES], "not a SHA-256"),
                (["live", *policy, *policy, *pin, *DIES], "there twice"), (["live", *policy, *pin, "--policy"], "there twice"), (["live", *policy, "--policy-sha256"], "not a SHA-256"),
                (["live", *policy, *pin], "not two PCI"), (["live", *policy, *pin, *DIES[::-1]], "belong to"), (["live", *policy, *pin, *DIES, DIES[0]], "not two PCI"),
                (["live", *policy, *pin, DIES[0], "0000:04:20.0"], "not two PCI"), (["live", *policy, *pin, DIES[0], "0000:04:3f.0"], "not two PCI"),
                (["live", *policy, *pin, DIES[0], "0000:05:00.0"], "belong to"), (["live", *DIES, *policy, *pin], "--policy is not an absolute path")):
            with self.subTest(arguments):
                self.row["supervisor"]["command"][1:] = arguments
                self.refused("configuration", words)
                self.assertFalse((self.at / "watched").exists(), "it was started")
        self.row["supervisor"]["command"][1:] = ["live", *pin, *policy, *DIES]
        g = self.native()
        g.begin()
        g.send("QUIT")
        g.end("DONE", 0)

    def test_nodes_that_move(self):
        """The names stay and the cards behind them change, before the worker starts and while it loads."""
        self.supervisor["warm"] = 0.6
        g = self.native()
        until(lambda: (self.at / "watched").exists())
        point_nodes(SYS, DIES[::-1])
        self.assertTrue(g.line().startswith("ADMITTED "))
        row = g.end("REFUSED", 2)
        self.assertRegex(row["detail"], "belong to .*'0000:04:00.0', '0000:03:00.0'.* now")
        self.assertEqual((self.log(), self.latch()["state"]), ([], "armed"))

        point_nodes(SYS, DIES)
        self.supervisor["warm"], self.worker["load"] = 0.05, 0.6
        for change, back, words in ((lambda: point_nodes(SYS, DIES[::-1]), lambda: point_nodes(SYS, DIES), "belong to"), (self.unbind, lambda: None, "driver")):
            with self.subTest(words):
                g = self.native()
                until(lambda: self.log("start"))
                pid = self.log("start")[0]["pid"]
                change()
                self.assertTrue(g.line().startswith("ADMITTED "))
                row = g.end("ABORT", 3)
                back()
                self.assertRegex(row["detail"], words)
                self.assertFalse(alive(pid))
                self.assertEqual((self.log("operation"), self.latch()["state"]), ([], "tripped"))
                (self.at / "latch").unlink()
                (self.at / "log").unlink()

    def unbind(self):
        (SYS / "devices/pci0000:00" / DIES[1] / "driver").unlink()

    def taken(self):
        """With a latch of its own, which knows nothing of the other one."""
        row = self.native().end("REFUSED", 2)
        self.assertEqual((row["reason"], row["detail"]), ("latch", f"another guard or its worker holds /sys/bus/pci/devices/{DIES[0]}"))

    def free(self):
        g = self.native()
        g.begin()
        g.send("QUIT")
        g.end("DONE", 0)

    def test_two_latches_for_one_card(self):
        g = self.native()
        g.begin()
        self.row["latch"] = str(self.at / "another")
        self.taken()
        self.assertTrue(g.ask("PROMPT 50 51").startswith("TOP 2 "), "the first one goes on")
        g.send("QUIT")
        g.end("DONE", 0)
        self.free()

    def test_worker_that_outlives_its_guard(self):
        """It hangs in the kernel, so it may still use the card. The latch says so to its own configuration, and the lock to every other."""
        for how, state in (("the guard is killed", "running"), ("the guard gives up", "tripped")):
            with self.subTest(how):
                self.worker["stuck"] = 60
                self.row["latch"] = str(self.at / state)
                g = self.native()
                g.begin()
                stuck = self.log("stuck")[0]["pid"]
                if state == "running":
                    g.process.kill()
                    g.process.wait()
                else:
                    self.order("breach")
                    g.end("ABORT", 3)
                self.assertEqual(json.loads((self.at / state).read_text())["state"], state)
                del self.worker["stuck"]
                self.row["latch"] = str(self.at / f"after {state}")
                self.taken()
                os.kill(stuck, signal.SIGKILL)
                until(lambda: not alive(stuck))
                self.free()
                (self.at / "log").unlink()

    def test_another_policy(self):
        """The server has read one policy. By the time a worker is wanted the file names another, with the right digest."""
        path = self.lay()
        s = sessions.Session(path, settings.load(path, True))
        self.addCleanup(s.close)
        (self.at / "looser.json").write_text('{"looser": true}')
        self.row["supervisor"]["command"][3:6] = [str(self.at / "looser.json"), "--policy-sha256", sha(self.at / "looser.json")]
        now = settings.load(self.lay(), True)
        self.assertEqual((now.board, now.ready()), (s.s.board, s.s.ready()))
        with self.assertRaisesRegex(sessions.Unavailable, "changed since the server read"):
            with s.turn():
                self.fail("a worker was started")
        self.assertFalse((self.at / "watched").exists(), "the supervisor was started")
        self.assertEqual((self.log(), s.health()["state"], self.latch()["state"]), ([], "closed", "armed"))

    def test_guard_of_another_card(self):
        """The server has read which two dies it is about. A guard that admits others, or the same the other way round, isn't its own."""
        path = self.lay()
        s = settings.load(path, True)
        for board in (DIES[::-1], (DIES[0], "0000:05:00.0")):
            with self.subTest(board):
                facts = json.dumps({"mode": "native", "source": "live", "board": board, "covers": SEVEN})
                other = self.at / "other.py"
                other.write_text(f"import sys\nprint({facts!r}.join(['ADMITTED ', {chr(10) + s.ready()!r}]), flush=True)\nsys.stdin.read()\n")
                session = sessions.Session(path, s, (sys.executable, "-IB", str(other)))
                with self.assertRaisesRegex(sessions.Unavailable, "not what the server has read"):
                    with session.turn():
                        self.fail("it was taken")
                self.assertEqual(session.health()["state"], "fault")
                session.close()

    def test_server(self):
        """What the server has read and what the guard admits are the same, and a remembered answer is as dead as a new one after a fault."""
        path = self.lay()
        s = sessions.Session(path, settings.load(path, True))
        self.addCleanup(s.close)
        with s.turn() as worker:
            worker.read([50, 51])
            self.assertEqual((s.health()["mode"], s.health()["telemetry"], s.health()["board"]), ("native", "live", list(DIES)))
            self.order("breach")
            until(lambda: s.child.poll() is not None)
            with self.assertRaisesRegex(sessions.Unavailable, "lease|supervisor"):
                worker.read([50, 51])
        self.assertEqual((s.health()["state"], self.latch()["state"]), ("fault", "tripped"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
