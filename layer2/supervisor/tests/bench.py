"""What the tests share: a synthetic board, the supervisor on it, and the two programs that read its lease.

SUPERVISOR_WORK is a folder that check.sh fills: the programs `k80-supervisor`, `ways-out` and `reader`, `bent.so`, and a copy of ../../serve."""
import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ["SUPERVISOR_WORK"])
sys.path[:0] = [str(HERE.parent), str(WORK / "serve")]
import lease
import synthetic

STALE = 0.45
# What a machine that does something else at the same time may add.
SLACK = 0.25
FIRST_LEASE = 0.7  # eight looks, a tenth of a second apart


def until(done, seconds=5, what="nothing happened"):
    """Seconds it took, or an error."""
    began = time.monotonic()
    while not done():
        if time.monotonic() - began > seconds:
            raise AssertionError(f"{what} within {seconds} s")
        time.sleep(0.0005)
    return time.monotonic() - began


def ended(pid):
    """True for a zombie too. Its parent just hasn't looked."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in "ZX"
    except (FileNotFoundError, ProcessLookupError):
        return True


class Program:
    """A child with three pipes and a session of its own, as serve/guard.py starts one."""

    def __init__(self, test, argv, environment=None, fds=(), **more):
        self.test, self.rest = test, b""
        self.process = subprocess.Popen([str(a) for a in argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, cwd="/",
                                        env={"LC_ALL": "C", **(environment or {})}, pass_fds=fds, start_new_session=True, **more)
        self.pid = self.process.pid
        test.addCleanup(self.stop)

    def stop(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        for f in (self.process.stdin, self.process.stdout, self.process.stderr):
            f.close()

    def line(self, seconds=5):
        """None at the end of the stream."""
        end = time.monotonic() + seconds
        while b"\n" not in self.rest:
            if not select.select([self.process.stdout], [], [], max(0, end - time.monotonic()))[0]:
                raise AssertionError(f"nothing on standard output for {seconds} s")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                return None
            self.rest += data
        line, self.rest = self.rest.split(b"\n", 1)
        return line.decode()


class Supervisor(Program):
    def __init__(self, test, argv, page=None, environment=None):
        self.page = page or lease.Page()
        super().__init__(test, [WORK / "k80-supervisor", *argv], environment or {"NANO_GUARD_FD": str(self.page.fd)}, (self.page.fd,))

    def hello(self):
        line = self.line()
        if line is None:
            self.process.wait(3)
            raise AssertionError(f"no first line: {self.process.stderr.read().decode()}")
        word, text = line.split(" ", 1)
        self.test.assertEqual(word, "WATCHING")
        return json.loads(text)

    def warm(self):
        """Until its first lease."""
        self.hello()
        until(lambda: self.page.read().pace, 5, "no lease")
        return self

    def reader(self):
        return synthetic.reader(self.pid)

    def end(self, status, *words, seconds=3, most=400):
        """It has to end like this, with a lease that is revoked, without another line on standard output, and with a reason that fits."""
        code = self.process.wait(seconds)
        said = self.process.stderr.read().decode()
        self.test.assertEqual(code, status, said)
        self.test.assertEqual(self.page.read().pace, 0, "it kept its lease")
        self.test.assertEqual((self.rest + self.process.stdout.read()).decode(), "")
        for w in words:
            self.test.assertIn(w, said)
        self.test.assertLessEqual(len(said), most, "serve/guard.py would cut the reason off")
        return said


class Worker(Program):
    """engine/lease/guard.c, the lease as a worker of Layer 2 sees it. It has a descriptor that can't be written."""

    def __init__(self, test, page):
        # This reader links the native guard. Give it the same ordered pair the supervisor watches.
        env = {"NANO_GUARD_FD": str(page.readable), "NANO_GUARD_BOARD": ",".join(synthetic.DIES)}
        super().__init__(test, [WORK / "reader"], env, (page.readable,))
        self.test.assertEqual(self.line(), "begin 0")

    def verdict(self, seconds=2):
        """The next change of mind: an errno and the time since the lease was good, in seconds."""
        number, after = self.line(seconds).split()
        return int(number), float(after)


class Case(unittest.TestCase):
    def setUp(self):
        self.at = Path(tempfile.mkdtemp(prefix="supervisor-", dir=WORK / "scratch"))
        self.addCleanup(shutil.rmtree, self.at, True)
        self.count = 0

    def board(self):
        self.count += 1
        return synthetic.make(self.at / f"board{self.count}")

    def policy(self, board, **guard):
        """Another policy for this board. `known_log` and `nouveau_build_id` go beside the guard's own keys."""
        row = synthetic.policy()
        for k in ("known_log", "nouveau_build_id"):
            if k in guard:
                row[k] = guard.pop(k)
        row["guard"].update(guard)
        (board / "policy.json").write_text(json.dumps(row))

    def start(self, board, bent=None, page=None):
        """`bent` is something that bent.c does to it."""
        page = page or lease.Page()
        more = {"LD_PRELOAD": str(WORK / "bent.so"), "BENT": bent} if bent else {}
        return Supervisor(self, synthetic.arguments(board), page, {"NANO_GUARD_FD": str(page.fd), **more})

    def all(self, one, cases, at_once=8):
        """Every case in a board of its own, several at a time. All failures together at the end."""
        def attempt(board, case):
            try:
                return one(board, *case)
            except (AssertionError, OSError, subprocess.SubprocessError) as e:
                return AssertionError(f"{case}: {e}")
        with ThreadPoolExecutor(at_once) as pool:
            results = list(pool.map(attempt, [self.board() for _ in cases], cases))
        wrong = [r for r in results if isinstance(r, AssertionError)]
        self.assertFalse(wrong, f"{len(wrong)} of {len(cases)} cases:\n" + "\n".join(str(w) for w in wrong))
        return results
