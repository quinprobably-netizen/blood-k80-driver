"""The file that remembers a fault, with the rules of hwmon/latch.blood.

  armed     nothing has happened. `init` writes it once for a card, and only where no file is yet and no guard runs.
  running   written before a worker starts. Finding it later means that the guard died, and that counts as a fault.
  tripped   a worker had started and something went wrong. Nothing in this program changes it back.

A person looks at the cause, moves the file away and makes a new one. A file that is missing or unreadable is never armed.
"""
import fcntl
import json
import os
import time
from pathlib import Path

SCHEMA = "k80-serve-latch/1"
MOST_BYTES = 65536


class Refused(Exception):
    pass


def _durable(path, text, new=False):
    """Survives a power cut: the bytes, then the name, then the directory."""
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(text.encode())
        f.flush()
        os.fsync(f.fileno())
    if new:
        try:
            os.link(partial, path)
        except FileExistsError:
            raise Refused(f"{path} exists already and is never overwritten") from None
        finally:
            os.unlink(partial)
    else:
        os.replace(partial, path)
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY | os.O_CLOEXEC)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def init(path, devices):
    """Under the guard's own lock, because both write the same file. A trip that is just being recorded could otherwise become `armed`."""
    with Latch(path, devices):
        _durable(path, json.dumps({"schema": SCHEMA, "state": "armed", "devices": list(devices)}, indent=1) + "\n", new=True)


class Latch:
    """Holds the lock on the file, and on a real card one on the folder of each die in /sys. That folder is the same for every
    configuration, so two guards can't have one card even with a latch each. The worker gets `cards`, the locks on the dies, as well. A lock
    lasts for as long as anybody has it, so a worker that its guard couldn't end, or that has lost it, still keeps the card."""

    def __init__(self, path, devices, board=()):
        self.path, self.devices, self.locks, self.cards = Path(path), list(devices), [], ()
        try:
            self._hold(f"{path}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW)
            for die in board:
                self._hold(f"/sys/bus/pci/devices/{die}", os.O_RDONLY | os.O_DIRECTORY)
            self.cards = tuple(self.locks[1:])
        except BaseException:
            self.__exit__()
            raise

    def _hold(self, path, flags):
        self.locks.append(os.open(path, flags | os.O_CLOEXEC, 0o600))
        try:
            fcntl.flock(self.locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"another guard or its worker holds {path}") from None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        while self.locks:
            os.close(self.locks.pop())

    def demand_armed(self):
        try:
            with os.fdopen(os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC), "rb") as f:
                text = f.read(MOST_BYTES + 1)
        except FileNotFoundError:
            raise Refused(f"{self.path} doesn't exist. Make it once for a card: guard.py latch-init CONFIG") from None
        except OSError as e:
            raise Refused(f"{self.path} can't be read: {e.strerror}") from None
        try:
            row = json.loads(text) if len(text) <= MOST_BYTES else None
        except ValueError:
            row = None
        if not isinstance(row, dict) or row.get("schema") != SCHEMA or row.get("state") not in ("armed", "running", "tripped"):
            raise Refused(f"{self.path} is damaged, which counts as a fault")
        if row["state"] == "running":
            raise Refused(f"the guard that wrote {self.path} never finished, so nobody knows how its worker ended")
        if row["state"] == "tripped":
            raise Refused(f"an earlier fault in {self.path}: {row.get('reason')}: {row.get('detail')}")
        if row.get("devices") != self.devices:
            raise Refused(f"{self.path} was made for {row.get('devices')}, not for {self.devices}")

    def write(self, state, **more):
        row = {"schema": SCHEMA, "state": state, "devices": self.devices, "utc": time.strftime("%FT%TZ", time.gmtime()), **more}
        _durable(self.path, json.dumps(row, indent=1) + "\n")
