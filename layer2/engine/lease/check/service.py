"""The lease inside the real Blood worker, `fitq-run serve`, on the simulated card.

Runs in the build folder of engine/check.sh, next to ./fake, verify_service.py and the model that verify.py makes. What
verify_service.py covers is not repeated: a lease before the first call, and answers at pace 100."""
import ctypes
import os
from pathlib import Path
import re
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_service import call, page, require, stamp

REQUEST = b"PROMPT 7\nQUIT\n"


def words(reply):
    # TOP has the elapsed time in its third field.
    return [w[:2] + w[3:] if w[0] == b"TOP" else w for w in (line.split() for line in reply.splitlines())]


class Supervisor:
    """Renews the lease every 40 ms. After `end` seconds it writes the word `last` once, or goes without a word."""
    def __init__(self, word, pace, end=None, last=None):
        self.word, self.pace, self.end, self.last = word, pace, end, last
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.work)

    def work(self):
        began = time.monotonic()
        while not self.stop.wait(.04):
            if self.end is not None and time.monotonic() - began >= self.end:
                if self.last is not None:
                    self.word.value = stamp(self.last)
                return
            self.word.value = stamp(self.pace)

    def __enter__(self):
        self.word.value = stamp(self.pace)
        self.thread.start()

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def timed(worker, fd, **env):
    began = time.monotonic()
    for name, value in env.items():
        os.environ[name] = value
    try:
        r = call(worker, REQUEST, fd)
    finally:
        for name in env:
            del os.environ[name]
    return r, time.monotonic() - began


def verify(worker="./fake"):
    fd, mapping = page()
    word = ctypes.c_uint64.from_buffer(mapping)
    try:
        with Supervisor(word, 100):
            full, whole = timed(worker, fd)
        require(full.returncode == 0 and len(words(full.stdout)) == 2, full.stdout, full.stderr)
        ready = full.stdout.splitlines(True)[0]

        with Supervisor(word, 40):
            slow, longer = timed(worker, fd)
        require(slow.returncode == 0 and words(slow.stdout) == words(full.stdout), slow.stdout, slow.stderr)
        require([(x["die"], x["kind"]) for x in slow.launches if x["die"] == 0] ==
                [(x["die"], x["kind"]) for x in full.launches if x["die"] == 0], "other launches at another pace")
        print(f"lease: the same scores at pace 100 in {whole:.1f} s and at pace 40 in {longer:.1f} s, {len(full.launches)} launches")

        for last, name, why in ((0, "revoked", b"Trouble.Refused { 0: 128 }"), (101, "above 100", b"Trouble.Refused { 0: 129 }"), (None, "abandoned", b"Trouble.Refused { 0: 127 }")):
            with Supervisor(word, 100, whole / 2, last):
                r, took = timed(worker, fd)
            left = re.search(rb"left: files (\d+), channels (\d+)", r.stderr)
            require(r.returncode == 1 and r.stdout in (b"", ready) and why in r.stderr, name, r.returncode, r.stdout, r.stderr)
            require(len(r.launches) < len(full.launches) and left and left.groups() == (b"2", b"2"), name, len(r.launches), r.stderr)
            print(f"lease: {name} after {whole / 2:.1f} s, exit 1 after {took:.1f} s and {len(r.launches)} launches, no answer and no cleanup")

        # A call that never comes back, with a good lease all the time. The limit for one call is 30 s.
        with Supervisor(word, 100):
            r, took = timed(worker, fd, FAKE_DRM_FAULT="200:hang")
        require(r.returncode == 3 and r.stdout in (b"", ready) and 30 <= took < 60, r.returncode, took, r.stdout, r.stderr)
        print(f"lease: exit 3 after {took:.1f} s for a call that never came back, no answer")
    finally:
        os.close(fd)
        del word
        mapping.close()


if __name__ == "__main__":
    verify()
