#!/usr/bin/python3 -IB
"""Owns the worker and stops it. One thread, no HTTP, no tokenizer, nothing that can hold it up.

  guard.py run CONFIG [SEEN] [--on-the-spare-k80]   started by server.py, which talks to it over standard input and output
  guard.py latch-init CONFIG [--on-the-spare-k80]   once for a card

SEEN is the digest that settings.load gives for what the server has read. If the files are others by now, nothing is started. Whoever starts
this without a server has read nothing else, and leaves it out.
The order is fixed: latch armed, supervisor started and believed, lease granted, latch running, worker started. The lease is
looked at 50 times a second and again right before an operation goes out and before its answer does. If nobody looked for as long
as a lease lasts, that is a fault too. On a real card the nodes are looked up again right before the worker starts and once it is ready.
CHECK asks for a fresh check before using cached scores. Only the guard handles it and replies CURRENT.
MARK, EDIT and EDITPUSH need prefix_reuse in CONFIG. The guard knows the one mark that the worker has, and no line that names another gets there.

To the server: ADMITTED JSON, the worker's READY line, each answer with ` @ PACE PACE SECONDS`, and at the end one of
  DONE JSON      the worker has closed everything, the supervisor has revoked its lease and ended, the latch is armed
  ABORT JSON     a worker had started. The latch is tripped
  REFUSED JSON   no worker has been started
Exit 0, 3 and 2 in that order. Any other status comes without a last word, and the latch then says what is known.
"""
import ctypes
import functools
import json
import os
import re
import select
import signal
import socket
import stat
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import latch as latches
import lease
import settings as configuration
import wire

TICK_MS = 20
HELLO = "k80-native-supervisor/1"
# PATCH_SPEC section 3 stops for each of these. A supervisor that lacks one can't tell that the card is well.
SIGNALS = ("temperature", "power", "ecc", "retired_pages", "pcie_errors", "kernel_log")
POWER_CAP = "power_cap"  # and on a real card, that its power limit is still the one of the policy
BREACH = 3  # the exit status with which a supervisor says that a person has to look
LAST_WAIT = 5  # seconds after SIGKILL. Whatever lives longer is in the kernel, in a call that doesn't come back
SHUT = 1  # second. The end of a process shows in its output a little before its exit status is there, which says more
OFF = "Switch the machine off before anything else"


class Stop(Exception):
    def __init__(self, reason, detail):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class Left(Exception):
    """The server is gone or wants to end. Not a fault."""


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def die_with_parent(parent):
    """A guard that is killed takes its children with it. Safe here because this process has one thread, which lives as long."""
    libc = ctypes.CDLL(None)

    def prepare():
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(124)
    return prepare


class Child:
    def __init__(self, name, argv, page_fd, log, environment, locks):
        self.name, self.lines, self.said, self.log = name, wire.Lines(), b"", log
        self.shut = None  # since when its output has ended
        # Nothing of the caller's environment, so no library path and no preloading.
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, cwd="/",
                                        env={"NANO_GUARD_FD": str(page_fd), "LC_ALL": "C", **environment}, pass_fds=(page_fd, *locks),
                                        start_new_session=True, preexec_fn=die_with_parent(os.getpid()))
        os.set_blocking(self.process.stdin.fileno(), False)

    def pull(self, fd):
        """False at the end of a stream."""
        data = os.read(fd, 65536)
        if fd == self.process.stdout.fileno():
            try:
                self.lines.feed(data)
            except wire.Broken as e:
                raise Stop("protocol", f"the {self.name} wrote {e}") from None
            if not data:
                self.shut = time.monotonic()
        elif data:
            self.said = (self.said + data)[-4096:]
            self.log(data)
        return bool(data)

    def mute(self):
        """It lives on without an output, so it can't answer any more. Otherwise that would only show at the limit of the operation."""
        return self.shut is not None and time.monotonic() - self.shut >= SHUT

    def send(self, line):
        data = (line + "\n").encode()
        try:
            wrote = os.write(self.process.stdin.fileno(), data)
        except OSError as e:
            raise Stop("protocol", f"the {self.name} takes no input: {e.strerror}") from None
        if wrote != len(data):
            raise Stop("protocol", f"the {self.name} doesn't read its input")

    def hang_up(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass

    def kill(self):
        """The whole session of the child, so that a helper goes too."""
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def reap(self, seconds):
        end = time.monotonic() + seconds
        while self.process.poll() is None and time.monotonic() < end:
            time.sleep(0.01)
        return self.process.returncode is not None

    def last_words(self):
        return self.said.decode("utf-8", "replace").strip()[-400:]

    def outcome(self):
        status = self.process.poll()
        if status is None:
            return f"still in the kernel after SIGKILL. {OFF}"
        text = f"ended by signal {-status}" if status < 0 else f"exit status {status}"
        words = self.last_words()
        return f"{text}: {words}" if words else text


def open_log():
    """Standard error, as a function that never waits. A stopped terminal, a pager or a journal that hangs would otherwise hold up the
    watch. What can't go out at once is dropped. A file gets nothing at all, because a disk that hangs can't be asked beforehand. The
    server gives us a pipe and writes its file itself. The latch keeps the last words of both programs."""
    write = None
    try:
        kind = os.fstat(2).st_mode
        if stat.S_ISSOCK(kind):
            end = socket.socket(fileno=os.dup(2))
            write = lambda data: end.send(data, socket.MSG_DONTWAIT)
        elif not stat.S_ISREG(kind):
            # Opened anew. The flag on the inherited one would change the terminal of whoever started the server.
            write = functools.partial(os.write, os.open("/proc/self/fd/2", os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC))
    except OSError:
        pass  # there is none, or it belongs to somebody else

    def log(data):
        try:
            if write:
                write(data)
        except OSError:
            pass
    return log


class Guard:
    def __init__(self, s, latch):
        self.s, self.latch, self.log = s, latch, open_log()
        self.page = lease.Page()
        self.supervisor = self.worker = None
        self.server = wire.Lines()
        self.server_reads = True
        self.leaving = False
        self.granted = False  # from here on a bad lease is a fault
        self.marked = False  # the latch says `running`
        self.loaded = self.closing = False
        self.waiting = True  # the worker owes a line
        self.looked = 0.0
        self.position = self.operations = self.tokens = 0
        self.kept = None  # [number, position] of the mark that the worker can go back to
        self.newest = 0  # the highest number that a mark has had. Each has to be higher, for as long as the worker lives
        self.lowest = 100
        self.facts = {}
        self.poller = select.poll()
        self.sources = {0: self._pull_server}
        self.poller.register(0, select.POLLIN)
        os.set_blocking(1, False)

    # ---- One look at everything

    def _pull_server(self, fd):
        data = os.read(fd, 65536)
        try:
            self.server.feed(data)
        except wire.Broken:
            data = b""
        if not data:
            self.leaving = True
        return bool(data)

    def _start(self, name, argv, page_fd, environment={}, locks=()):
        try:
            child = Child(name, argv, page_fd, self.log, environment, locks)
        except OSError as e:
            raise Stop(name, f"can't be started: {e}") from None
        for stream in (child.process.stdout, child.process.stderr):
            self.sources[stream.fileno()] = child.pull
            self.poller.register(stream.fileno(), select.POLLIN)
        return child

    def pull(self, wait=TICK_MS):
        for fd, _ in self.poller.poll(wait):
            if not self.sources[fd](fd):
                self.poller.unregister(fd)

    def fault(self):
        """The first thing that is wrong. The lease comes first, since a worker that reads it too may have ended over it."""
        # This clock goes on while the machine sleeps. The one of the lease doesn't, so a lease from before would look fresh.
        now = time.clock_gettime(time.CLOCK_BOOTTIME)
        away, self.looked = 1000 * (now - self.looked), now
        problem = self.page.read().problem() if self.granted else None
        ended = self.supervisor is not None and self.supervisor.process.poll() is not None
        if ended:
            return Stop("supervisor", f"it ended on its own, {self.supervisor.outcome()}")
        if problem:
            phase = self.page.phase()
            return Stop("lease", problem + (f". Last heard: {phase}" if phase else ""))
        if self.worker is not None and away >= lease.MOST_AGE_MS:
            return Stop("lease", f"nobody looked at the lease for {away:.0f} ms, so nobody knows whether it was good")
        if self.granted and not self.supervisor.lines.quiet():
            return Stop("supervisor", "it wrote something after its first line")
        if self.supervisor is not None and self.supervisor.mute():
            return Stop("supervisor", "it closed its output and lives on")
        if self.worker is not None:
            if self.worker.process.poll() is not None:
                return Stop("worker", f"it ended on its own, {self.worker.outcome()}")
            if not self.waiting and not self.worker.lines.quiet():
                return Stop("protocol", "the worker wrote something that nobody asked for")
            if self.worker.mute() and not self.closing:
                return Stop("protocol", "the worker closed its output and lives on")
        return None

    def look(self, wait=TICK_MS):
        """Whatever comes ends the wait. With an operation at hand there is nothing to wait for, and each token would take a tick longer."""
        self.pull(wait)
        problem = self.fault()
        if problem:
            raise problem

    def line_of(self, child, seconds, what):
        end = time.monotonic() + seconds
        while not child.lines.ready:
            self.look()
            if time.monotonic() >= end and not child.lines.ready:
                raise Stop("timeout", f"{what} took longer than {seconds:g} s")
        return child.lines.ready.popleft()

    def tell(self, line):
        """To the server. One that doesn't read must not hold up the watch, so a full pipe counts as a server that is gone."""
        data = (line + "\n").encode()
        if self.server_reads:
            try:
                self.server_reads = os.write(1, data) == len(data)
            except OSError:
                self.server_reads = False
        if not self.server_reads:
            self.leaving = True

    def stay(self):
        if self.leaving:
            raise Left

    # ---- Beginning

    def believe(self, line):
        """What the supervisor says about itself. Nothing here can prove it. The digest of the program is what an operator vouches for."""
        try:
            word, text = line.split(" ", 1)
            configuration.insist(word == "WATCHING", "it doesn't start with WATCHING")
            row = configuration.table(json.loads(text, object_pairs_hook=configuration.once), "the line",
                                      ("schema", "source", "boot_id", "board", "covers", "stale_ms"))
            configuration.insist(row["schema"] == HELLO, f"the schema is not {HELLO}")
            wanted = self.s.telemetry()
            configuration.insist(row["source"] == wanted, f"its source is {row['source']!r}, and {self.s.mode} needs {wanted!r}")
            configuration.insist(row["boot_id"] == boot_id(), "it speaks of another boot")
            board = row["board"]
            configuration.insist(isinstance(board, list) and len(board) == 2 and board[0] != board[1] and
                                 all(isinstance(b, str) and configuration.PCI.fullmatch(b) for b in board), "board is not two PCI addresses")
            configuration.insist(self.s.mode != "native" or tuple(board) == self.s.board,
                                 f"it watches {board}, and the worker would use {list(self.s.board)}")
            covers = row["covers"]
            configuration.insist(isinstance(covers, list) and all(isinstance(c, str) for c in covers), "covers is not a list of names")
            needed = (*SIGNALS, POWER_CAP) if self.s.mode == "native" else SIGNALS
            lacking = [n for n in needed if n not in covers]
            configuration.insist(not lacking, f"it doesn't watch {', '.join(lacking)}")
            configuration.insist(type(row["stale_ms"]) is int and 0 < row["stale_ms"] < lease.MOST_AGE_MS, "stale_ms")
        except (ValueError, configuration.Unusable) as e:
            raise Stop("supervisor", f"not believed: {e}") from None
        self.facts = {"source": row["source"], "board": board, "covers": covers}

    def same_cards(self):
        """A name such as renderD129 can go to another card when a driver is loaded again. Then the supervisor watches one and the worker
        would use the other."""
        if self.s.mode == "native":
            now = configuration.cards(self.s.devices)
            configuration.insist(now == self.s.board, f"the devices belong to {list(now)} now, and the supervisor watches {list(self.s.board)}")

    def begin(self):
        s = self.s
        configuration.check_program(s.worker, s.worker_sha256, "worker")
        configuration.check_program(s.supervisor[0], s.supervisor_sha256, "supervisor")
        self.supervisor = self._start("supervisor", list(s.supervisor), self.page.fd)
        self.believe(self.line_of(self.supervisor, s.limits.hello, "the supervisor's first line"))
        end = time.monotonic() + s.limits.grant
        while self.page.read().problem():
            self.look()
            self.stay()
            if time.monotonic() >= end:
                raise Stop("supervisor", f"no lease within {s.limits.grant:g} s: {self.page.read().problem()}")
        self.granted = True
        self.stay()
        self.tell("ADMITTED " + json.dumps({"mode": s.mode, **self.facts}))
        self.look()
        self.latch.write("running", boot_id=boot_id())
        self.marked = True
        self.same_cards()
        self.look()
        self.stay()
        self.worker = self._start("worker", s.command(), self.page.readable, s.environment(), self.latch.cards)
        ready = self.line_of(self.worker, s.limits.load, "loading")
        if ready != s.ready():
            raise Stop("protocol", f"expected {s.ready()!r} and got {ready[:160]!r}")
        self.same_cards()
        self.waiting = False
        self.loaded = True
        self.look()
        self.tell(ready)

    # ---- Middle

    def operate(self, line):
        s = self.s
        try:
            command, tokens, *mark = wire.request(line, s.limits.chunk, s.vocabulary)
            wire.insist(s.prefix_reuse or not mark, f"{command} needs prefix_reuse in the configuration")
            wire.insist(command in wire.STARTS or self.position, f"{command} without a conversation")
            if command == "MARK":
                wire.insist(mark[1] == self.position, f"a mark at token {mark[1]}, and the worker is at token {self.position}")
                wire.insist(mark[0] > self.newest, f"mark {mark[0]} after mark {self.newest}, and each needs a higher number")
            elif mark:
                wire.insist(mark == self.kept, f"the worker has no mark {mark[0]} at token {mark[1]}")
            position = (0 if command in wire.STARTS else mark[1] if mark else self.position) + len(tokens)
            wire.insist(position <= s.context, f"the context has {s.context} positions")
        except wire.Broken as e:
            # The server's mistake. The worker is well and never saw the line.
            self.log(f"guard: refused the server's line: {e}\n".encode())
            raise Left from None
        self.look(0)
        before = self.page.read()
        if before.problem():
            raise Stop("lease", before.problem())
        began = time.monotonic()
        self.waiting = True
        self.worker.send(line)
        # A mark feeds nothing, and gets the limit of one token.
        answer = self.line_of(self.worker, s.limits.operation(len(tokens) or 1, self.operations == 0), line.split(" ")[0])
        self.waiting = False
        # Everything once more, now that the answer is here. After a fault it goes nowhere.
        problem = self.fault()
        after = self.page.read()
        if problem or after.problem():
            raise problem or Stop("lease", after.problem())
        try:
            wire.reply(answer, command, position, s.vocabulary)
        except wire.Broken as e:
            raise Stop("protocol", str(e)) from None
        self.position = position
        if command in wire.STARTS:
            self.kept = None  # its number stays taken
        elif command == "MARK":
            self.kept, self.newest = mark, mark[0]
        self.operations += 1
        self.tokens += len(tokens)
        self.lowest = min(self.lowest, before.pace, after.pace)
        self.tell(f"{answer} @ {before.pace} {after.pace} {time.monotonic() - began:.6f}")

    def middle(self):
        while True:
            self.stay()
            if self.server.ready:
                line = self.server.ready.popleft()
                if line == "QUIT":
                    return
                if line == "CHECK":
                    self.look(0)
                    self.stay()
                    self.tell("CURRENT")
                    continue
                self.operate(line)
            else:
                self.look()

    # ---- End

    def finish(self):
        """The worker needs its lease until it has ended, because it makes no call without one, not even to close. So nothing is
        killed or revoked here before the time is up, and a lease that goes bad meanwhile is a fault all the same."""
        problem = None
        if self.worker is not None:
            self.waiting = self.closing = True  # its end is what comes next, and is no surprise
            self.worker.send("QUIT")
            self.worker.hang_up()
            end = time.monotonic() + self.s.limits.quit
            ended = False
            while not ended:
                # Asked first, so that one look comes after the end. Nobody would know of the time before that otherwise.
                ended = self.worker.process.poll() is not None
                self.pull(0 if ended else TICK_MS)
                found = self.fault()
                if found and found.reason != "worker":
                    problem = problem or found
                if not ended and time.monotonic() >= end:
                    raise problem or Stop("timeout", f"the worker didn't close within {self.s.limits.quit:g} s")
            while not self.worker.lines.ended and time.monotonic() < end:
                self.pull()
            if self.worker.process.returncode != 0:
                raise problem or Stop("worker", f"it didn't close cleanly, {self.worker.outcome()}")
            if not self.worker.lines.quiet():
                raise problem or Stop("protocol", "the worker wrote something while it closed")
        problem = problem or (self.fault_of_supervisor() if self.supervisor is not None else None)
        if problem:
            raise problem

    def fault_of_supervisor(self):
        """The supervisor goes last. It has to revoke its own lease."""
        ended, shut = self.supervisor.process.poll() is not None, self.supervisor.shut is not None
        self.supervisor.hang_up()
        if not self.supervisor.reap(self.s.limits.release):
            return Stop("supervisor", f"it didn't end within {self.s.limits.release:g} s")
        if ended or shut or self.supervisor.process.returncode != 0:
            self.pull()
            return Stop("supervisor", f"it {'had closed its output before' if shut and not ended else 'did not end as asked'}, {self.supervisor.outcome()}")
        if self.page.read().pace != 0:
            return Stop("supervisor", "it ended without revoking its lease")
        return None

    def note(self, state, **row):
        """A disk that is full doesn't make a fault any smaller. The file then still says `running`, which is refused as well."""
        try:
            self.latch.write(state, **row)
        except OSError as e:
            self.log(f"guard: the latch can't be written: {e}\n".encode())

    def abandon(self, stop):
        """Stop the worker first, then write, then wait, then tell. Whoever reads the latch in between finds the worse answer."""
        # A supervisor that lives may find our word in the page now and call that a breach. The record has to say whose word it was.
        ours = self.supervisor.process.poll() is None and self.page.read().pace != 0
        self.page.revoke()
        self.worker.kill()
        record = {"reason": stop.reason, "detail": stop.detail, "boot_id": boot_id(), "operations": self.operations}
        self.note("tripped", **record, worker="killed, and nobody has seen it end")
        self.worker.reap(self.s.limits.reap)
        record["worker"] = self.worker.outcome()
        if self.worker.process.returncode == 3:
            record["worker"] += f". A call never came back from the kernel. {OFF}"
        self.dismiss()
        record["supervisor"] = ("the guard took its lease away, then " if ours else "") + self.supervisor.outcome()
        self.note("tripped", **record)
        self.tell("ABORT " + json.dumps(record))
        return 3

    def refuse(self, stop):
        """No worker, or one that says it stopped before it opened a device. The lease isn't touched, since a supervisor that
        finds a foreign word in it would call that a breach. One that survives SIGKILL hangs in a read of the card. The next would too."""
        self.dismiss()
        if self.supervisor is not None and self.supervisor.process.returncode in (BREACH, None):
            self.note("tripped", reason=stop.reason, detail=stop.detail, boot_id=boot_id(), worker="never opened a device",
                      supervisor=self.supervisor.outcome())
        elif self.marked:
            self.note("armed")
        self.tell("REFUSED " + json.dumps({"reason": stop.reason, "detail": stop.detail}))
        return 2

    def dismiss(self):
        """Ends the supervisor and reads its last words."""
        child = self.supervisor
        if child is None:
            return
        child.hang_up()
        if not child.reap(self.s.limits.release):
            child.kill()
            child.reap(LAST_WAIT)
        try:
            for _ in range(3):
                self.pull()
        except Stop:
            pass  # it has nothing more to say that would count

    def run(self):
        def leave(*_):
            self.leaving = True
        for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(number, leave)
        try:
            try:
                self.begin()
                self.middle()
            except Left:
                pass
            self.finish()
            if self.marked:
                self.latch.write("armed")
        except (Stop, configuration.Unusable) as e:
            return self.fail(e if isinstance(e, Stop) else Stop("configuration", str(e)))
        except BaseException as e:
            # Our own mistake, or a full disk under the latch. The worker must not outlive it.
            return self.fail(Stop("guard", f"{type(e).__name__}: {e}"))
        self.tell("DONE " + json.dumps({"operations": self.operations, "tokens": self.tokens, "lowest_pace": self.lowest, **self.facts}))
        return 0

    def fail(self, stop):
        # Status 2 is the worker's word for "refused before a device was opened" (engine/README.md).
        opened = self.worker is not None and (self.loaded or self.worker.process.poll() != 2)
        try:
            return self.abandon(stop) if opened else self.refuse(stop)
        finally:
            if self.worker is not None:
                self.worker.kill()


def main(argv):
    flag = configuration.FLAG in argv
    words = [a for a in argv if a != configuration.FLAG]
    if (*words[:1], len(words)) not in (("run", 2), ("run", 3), ("latch-init", 2)):
        sys.stderr.write(__doc__)
        return 2
    os.umask(0o077)
    try:
        s = configuration.load(words[1], flag)
        if words[0] == "latch-init":
            latches.init(s.latch, s.devices)
            return 0
        if len(words) == 3:
            configuration.insist_same(s, words[2])
        latch = latches.Latch(s.latch, s.devices, s.board)
        latch.demand_armed()
        guard = Guard(s, latch)
    except (configuration.Unusable, latches.Refused, OSError) as e:
        if words[0] == "run":
            tell = "REFUSED " + json.dumps({"reason": "latch" if isinstance(e, latches.Refused) else "configuration", "detail": str(e)})
            sys.stdout.write(tell + "\n")
            open_log()(f"guard: {e}\n".encode(errors="backslashreplace"))
        else:
            sys.stderr.write(f"guard: {e}\n")
        return 2
    # Out here, because an error after this line can come with a worker. REFUSED would be wrong then.
    with latch:
        return guard.run()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
