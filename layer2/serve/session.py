"""The server's side of the guard: one worker, one conversation in it, one request at a time.

The guard decides whether the card may work. This file only decides which tokens to send, and it never starts a worker itself.
"""
import json
import os
import select
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import settings as configuration
import wire

GUARD = Path(__file__).resolve().parent / "guard.py"


class Busy(RuntimeError):
    """Somebody else has the worker. HTTP 429."""


class Unavailable(RuntimeError):
    """No worker, and why. HTTP 503."""


def forward(stream):
    """The guard's log into ours. In a thread of its own, because our log can be a file on a disk that hangs. Then this waits, the pipe fills,
    and the guard goes on without a log."""
    with stream:
        while data := stream.read(65536):
            try:
                while data:
                    data = data[os.write(2, data):]
            except OSError:
                pass  # nobody reads ours. The guard's still has to be emptied


class Session:
    def __init__(self, config_path, s, guard=(sys.executable, "-IB", str(GUARD))):
        self.s, self.config_path, self.guard = s, str(config_path), list(guard)
        self.door = threading.Lock()  # held by the one request that is in
        self.slot = threading.Lock()  # held by whoever deals with the guard: that request, the idle watch or the end
        self.child = None
        self.lines = self.log = None
        self.fed, self.top = [], None  # tokens that the worker remembers, and what it offers after the last one
        self.saved = None  # (number, position) of the place in `fed` that the worker can go back to
        self.numbers = 0  # given to such places. It goes on with another worker, so that no old number names a new place
        self.facts, self.last, self.trouble = {}, {}, None
        self.broken = None  # why the guard itself had to be killed
        self.used = 0.0
        self.busy = self.closing = False
        self.watch = threading.Thread(target=self._watch, name="idle", daemon=True)
        self.watch.start()

    # ---- What anybody may ask at any time

    def health(self):
        child = self.child
        state = "fault" if self.trouble else "closed" if child is None else "busy" if self.busy else "ready"
        return {"state": state, "mode": self.s.mode, "telemetry": self.facts.get("source"), "board": self.facts.get("board"),
                "tokens": len(self.fed), "trouble": self.trouble, "last_session": self.last}

    # ---- The guard process. All of this with the slot held.

    def _line(self, seconds):
        """The next line, or None if none will come. The guard has its own limits, so one that is silent for longer has stopped watching."""
        end = time.monotonic() + seconds
        try:
            while not self.lines.ready and not self.lines.ended:
                left = end - time.monotonic()
                if left <= 0:
                    self._break(f"the guard said nothing for {seconds:g} s")
                    return None
                if select.select([self.child.stdout], [], [], min(left, 1))[0]:
                    self.lines.feed(os.read(self.child.stdout.fileno(), 65536))
        except wire.Broken as e:
            self._break(f"the guard wrote {e}")
            return None
        return self.lines.ready.popleft() if self.lines.ready else None

    def _break(self, why):
        """Nobody watches the worker of a guard that hangs or writes nonsense. The kernel kills it together with the guard."""
        self.broken = why
        self.child.kill()

    def _drop(self, end, row, trouble):
        """Waits for the guard's end. Without a guard there is no worker: it is the worker's parent, and the kernel kills the worker
        with it. `child` goes last, so that nobody reads "closed" before the reason is there. trouble(status) is None if all is well."""
        for stream in (self.child.stdin, self.child.stdout):
            try:
                stream.close()
            except OSError:
                pass
        status = None  # as long as it hasn't ended
        for limit in (self.s.limits.reap,) if self.broken else (self._patience(), self.s.limits.reap):
            try:
                status = self.child.wait(limit)
                break
            except subprocess.TimeoutExpired:
                self.child.kill()
        self.log.join(1)  # so that its last words are out before ours
        self.last = {"end": end, "exit": status, **row}
        self.trouble = trouble(status) if status is not None else f"the guard is still in the kernel after SIGKILL. Before that: {self.broken or end}"
        self.fed, self.top, self.saved, self.child = [], None, None, None

    def _patience(self):
        """What the guard may need after the last operation: to kill, to wait for that, and to end the supervisor."""
        l = self.s.limits
        return l.quit + l.reap + 2 * l.release + 15

    def _lost(self, line, why=None):
        """The guard has said its last word, or nothing. Either way no worker is left."""
        word, _, text = (line or "").partition(" ")
        try:
            row = json.loads(text)
            why = f"{row['reason']}: {row['detail']}"
        except (ValueError, LookupError, TypeError):
            row, why = {}, why or self.broken or f"the guard ended without a reason, last line {line!r}"
        # Only a new server gets past a fault, after somebody has looked at the latch.
        self._drop(word or "nothing", row, lambda status: None if (word, status) in (("DONE", 0), ("REFUSED", 2)) else why)
        raise Unavailable("somebody ended the guard. The next request starts another" if word == "DONE" and not self.trouble else why)

    def start(self):
        if self.trouble:
            raise Unavailable(self.trouble)
        if self.closing:
            raise Unavailable("the server is ending")
        if self.child is not None:
            return
        command = [*self.guard, "run", self.config_path, self.s.seen] + ([configuration.FLAG] if self.s.flag else [])
        self.lines, self.fed, self.top, self.saved, self.broken = wire.Lines(), [], None, None, None
        try:
            self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, start_new_session=True)
        except OSError as e:
            raise Unavailable(f"the guard can't be started: {e}") from None
        self.log = threading.Thread(target=forward, args=(self.child.stderr,), name="log", daemon=True)
        self.log.start()
        l = self.s.limits
        line = self._line(l.hello + l.grant + self._patience())
        if line is None or not line.startswith("ADMITTED "):
            self._lost(line)
        self.facts = self._admitted(line)
        line = self._line(l.load + self._patience())
        if line != self.s.ready():
            self._lost(line)
        self._same_files()
        self.used = time.monotonic()

    def _same_files(self):
        """The guard has compared them before it started the worker, which read the model after that. So once more. The guard can't do it now,
        because a disk that hangs would hold up the watch. Here it holds up a request."""
        try:
            configuration.insist_same(configuration.load(self.config_path, self.s.flag), self.s.seen)
        except Exception as e:  # any at all, because otherwise the next request would find this worker and use it
            self._lost(None, f"while the worker loaded: {e}")  # which closes it as it should

    def _admitted(self, line):
        """The guard reads the configuration again for each worker. Our clients are told what we have read, so it has to be the same."""
        try:
            facts = json.loads(line.partition(" ")[2])
            board = facts["board"]
            same = (facts["mode"], facts["source"]) == (self.s.mode, self.s.telemetry()) and isinstance(board, list) and len(board) == 2
            if same and (self.s.mode != "native" or tuple(board) == self.s.board):
                return facts
        except (ValueError, LookupError, TypeError):
            pass
        # That guard watches its worker as it should, so it may close it. It only isn't ours.
        self._lost(None, f"the guard's mode, telemetry or board is not what the server has read: {line[:200]}")

    def _end(self):
        """The clean end. Anything but DONE is a fault."""
        if self.child is None:
            return
        try:
            self.child.stdin.write(b"QUIT\n")
        except OSError:
            pass
        line = self._line(self._patience())
        if line is None or not line.startswith("DONE "):
            self._lost(line)
        self._drop("DONE", json.loads(line[5:]), lambda status: f"the guard ended with {status} after DONE" if status else None)
        if self.trouble:
            raise Unavailable(self.trouble)

    def _watch(self):
        """Closes an idle worker, and notices one that ended while nobody was asking."""
        while not self.closing:
            time.sleep(0.2)
            if self.child is None or not self.slot.acquire(blocking=False):
                continue
            try:
                if self.child is None:
                    continue
                if select.select([self.child.stdout], [], [], 0)[0]:
                    self._lost(self._line(5))
                if time.monotonic() - self.used >= self.s.limits.idle:
                    self._end()
            except Unavailable:
                pass
            finally:
                self.slot.release()

    def close(self):
        """Waits for the operation in progress. The caller has told its requests to stop."""
        self.closing = True
        with self.slot:
            try:
                self._end()
            except Unavailable:
                pass

    # ---- One request

    @contextmanager
    def turn(self):
        """One request is in, and a second one hears so at once. The one that is in waits for the idle watch, which has the slot for a moment
        five times a second. If only the slot were asked, that moment would look like another request."""
        if not self.door.acquire(blocking=False):
            raise Busy("the worker is busy with another request")
        try:
            if self.closing:
                raise Unavailable("the server is ending")
            if not self.slot.acquire(timeout=1):
                raise Busy("the worker is being closed")
            try:
                self.busy = True
                self.start()
                yield self
                self.used = time.monotonic()
            finally:
                self.busy = False
                self.slot.release()
        finally:
            self.door.release()

    def _ask(self, request, limit):
        try:
            self.child.stdin.write(request)
        except OSError:
            pass  # its last line says why
        return self._line(limit)

    def _operate(self, command, tokens, place=()):
        """The answer of one operation. An operation that fails has no answer, and takes the guard with it. `place` is what MARK saves, or
        where EDIT and EDITPUSH go back to before they read their tokens. The worker keeps it until the next MARK or a new beginning."""
        limit = self.s.limits.operation(len(tokens) or 1, not self.fed) + self._patience()  # MARK has that of one token, as in the guard
        before = [] if command in wire.STARTS else self.fed[:place[1]] if place else self.fed
        saved = None if command in wire.STARTS else place or self.saved
        self.fed, self.top, self.saved = [], None, None
        line = self._ask(f"{command} {' '.join(map(str, (*place, *tokens)))}\n".encode(), limit)
        # By its first word. A reason can hold any text, and with it the mark that stands behind an answer.
        if (line or "").split(" ")[0] not in wire.ANSWERS:
            self._lost(line)
        try:
            self.top = wire.reply(line.partition(" @ ")[0], command, len(before) + len(tokens), self.s.vocabulary)
        except wire.Broken as e:
            self._break(f"the guard passed on a wrong answer: {e}")
            self._lost(None)
        self.fed, self.saved = before + list(tokens), saved
        self.used = time.monotonic()

    def read(self, prompt, cancelled=lambda: False, *, mark=None):
        """Brings the worker to the end of `prompt`. (tokens it knew already, candidates), or None for the latter if cancelled.

        The recurrent layers can't go back, so a conversation can only be continued or begun again. With `prefix_reuse` the worker also saves
        what it knows at the position `mark`. A later prompt that has the same tokens up to there, and any others behind it, goes on from there.
        Which of these it is gets decided before anything is sent. The place stays until the next one is saved or a prompt begins again.
        """
        prompt = list(prompt)
        known = len(self.fed) if self.fed and prompt[:len(self.fed)] == self.fed else 0
        if known == len(prompt):
            if self.top is None:
                known = 0
            else:
                # No worker call will check the lease. The idle watch cannot
                # consume a fault while a request holds the session lock.
                if cancelled():
                    return known, None
                line = self._ask(b"CHECK\n", self.s.limits.check)
                if line != "CURRENT":
                    self._lost(line)
        _, position = self.saved or (0, 0)
        back = not known and 0 < position < len(prompt) and prompt[:position] == self.fed[:position]
        if back:
            known = position
        # Only what isn't saved yet, and has tokens behind it that an edit could replace. A new beginning forgets the old place.
        if not (self.s.prefix_reuse and mark and known <= mark < len(prompt)) or known and mark == position:
            mark = None
        at = known
        while at < len(prompt):
            if cancelled():
                return known, None
            if at == mark:
                self.numbers += 1
                self._operate("MARK", [], (self.numbers, at))
                mark = None
                continue
            end = min(at + self.s.limits.chunk, mark or len(prompt))
            some, last = prompt[at:end], end == len(prompt)
            if back:
                self._operate("EDIT" if last else "EDITPUSH", some, self.saved)
                back = False
            elif at == 0:
                self._operate("PROMPT" if last else "FIRST", some)
            else:
                self._operate(("STEP" if len(some) == 1 else "MORE") if last else "PUSH", some)
            at = end
        return known, self.top

    def step(self, token):
        self._operate("STEP", [token])
        return self.top

