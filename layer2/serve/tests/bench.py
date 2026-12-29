"""What the tests share: a directory with everything a server needs, and a guard to talk to."""
import hashlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE = HERE.parent
SUPERVISOR = Path(os.environ.get("SERVE_SUPERVISOR", HERE / "none"))  # what `check.sh --supervisor DIR` lays there
sys.path[:0] = [str(HERE), str(SERVE), str(SUPERVISOR)]
import chat
import settings
import tiny

REAL = (SUPERVISOR / "k80-supervisor").exists()
if REAL:
    import synthetic

FAKE = ["/fake/nouveau", "/fake/peer"]
NODES = ["/dev/null", "/dev/zero"]  # in place of two render nodes. Every sandbox has them, and nobody can do harm with them
DIES = ("0000:03:00.0", "0000:04:00.0")
QUICK = {"hello": 3, "grant": 3, "load": 5, "check": 3, "first": 5, "step": 5, "batch": 5, "quit": 3, "reap": 5, "release": 3, "idle": 60, "chunk": 16}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def until(done, seconds=5):
    """Seconds it took, or an error."""
    began = time.monotonic()
    while not done():
        if time.monotonic() - began > seconds:
            raise AssertionError(f"nothing happened within {seconds} s")
        time.sleep(0.002)
    return time.monotonic() - began


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie has ended. Whoever is its parent just hasn't looked.
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] not in "ZX"
    except (FileNotFoundError, ProcessLookupError):
        return False


def children(parent):
    """{pid: command}. One that has ended and that nobody has waited for has an empty command."""
    found = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            if int(stat.read_text().rsplit(")", 1)[1].split()[1]) == parent:
                found[int(stat.parent.name)] = (stat.parent / "cmdline").read_bytes()
        except (OSError, ValueError):
            continue
    return found


def child_of(parent, name):
    """The pid of the one child of `parent` with `name` in its command."""
    found = [pid for pid, command in children(parent).items() if name.encode() in command]
    assert len(found) == 1, (parent, name, found)
    return found[0]


def lay_cards(root, vendor="0x10de", device="0x102d", driver="nouveau", dies=DIES):
    """A made-up /sys in which NODES belong to two dies."""
    root = Path(root)
    (root / "dev/char").mkdir(parents=True)
    (root / "bus/pci/drivers" / driver).mkdir(parents=True)
    (root / "bus/pci/devices").mkdir()
    for die in dies:
        card = root / "devices/pci0000:00" / die
        (card / "drm/renderD128").mkdir(parents=True)
        (card / "vendor").write_text(vendor + "\n")
        (card / "device").write_text(device + "\n")
        (card / "driver").symlink_to(root / "bus/pci/drivers" / driver)
        (card / "drm/renderD128/device").symlink_to(f"../../../{die}")  # as the kernel writes it. The worker compares the text
        (root / "bus/pci/devices" / die).symlink_to(card)
    point_nodes(root, dies)
    return root


def point_nodes(root, dies):
    """The first node to the first die. At no moment is there none."""
    for number, die in zip(("1:3", "1:5"), dies):
        new = Path(root) / "dev/char/new"
        new.symlink_to(Path(root) / "devices/pci0000:00" / die / "drm/renderD128")
        os.replace(new, new.with_name(number))


class Bench(unittest.TestCase):
    """The scripted worker and a model of 256 tokens, unless a test wants something else."""

    def setUp(self):
        self.at = Path(tempfile.mkdtemp(prefix="serve-", dir=os.environ.get("SERVE_SCRATCH")))
        self.addCleanup(shutil.rmtree, self.at, True)
        self.supervisor = {}
        self.worker = {"log": str(self.at / "log"), "ready": "READY native 3", "tokens": [100]}
        self.limits = dict(QUICK)
        (self.at / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 256, "max_position_embeddings": 80}}))
        (self.at / "index").write_text("nano1 3 0\n")
        tiny.write(self.at / "tokenizer.json", chat.LETTERS)
        for name in ("double", "scripted"):
            shutil.copy(HERE / f"{name}.py", self.at)
        self.row = {
            "schema": settings.SCHEMA, "mode": "simulated", "devices": FAKE,
            "worker": {"path": str(self.at / "scripted.py"), "sha256": sha(self.at / "scripted.py")},
            "model": {"name": "tiny", "config": str(self.at / "config.json"), "index": str(self.at / "index"), "root": str(self.at)},
            "tokenizer": {"path": str(self.at / "tokenizer.json"), "sha256": sha(self.at / "tokenizer.json")},
            "supervisor": {"command": [str(self.at / "double.py"), str(self.at / "orders")], "sha256": sha(self.at / "double.py")},
            "latch": str(self.at / "latch"), "port": 0, "limits": self.limits}

    def lay(self, latch=True):
        """Writes the files as they are now. Returns the path of the configuration."""
        (self.at / "orders").write_text(json.dumps(self.supervisor))
        (self.at / "orders.now").unlink(missing_ok=True)
        (self.at / "scripted.json").write_text(json.dumps(self.worker))
        path = self.at / "serve.json"
        path.write_text(json.dumps(self.row))
        if latch and not Path(self.row["latch"]).exists():
            self.assertEqual(self.arm(), (0, ""))
        return path

    def arm(self):
        """What somebody does once for a card. (exit status, what it says)"""
        flag = [settings.FLAG] if self.row["mode"] == "native" else []
        done = subprocess.run([sys.executable, "-IB", str(SERVE / "guard.py"), "latch-init", str(self.at / "serve.json"), *flag], capture_output=True, text=True, timeout=20)
        return done.returncode, done.stderr

    def order(self, word):
        partial = self.at / "orders.partial"
        partial.write_text(word)
        os.replace(partial, self.at / "orders.now")

    def latch(self):
        return json.loads((self.at / "latch").read_text())

    def log(self, event=None):
        try:
            rows = [json.loads(line) for line in (self.at / "log").read_text().splitlines()]
        except FileNotFoundError:
            return []
        return [r for r in rows if event in (None, r["event"])]

    def guard(self, *flags, **how):
        return Guard(self, self.lay(), *flags, **how)


class Watched:
    """Before a subclass of Bench: k80-supervisor in the place of double.py, on a healthy synthetic board. strike(name) breaks something."""

    def setUp(self):
        super().setUp()
        self.board = synthetic.make(self.at / "board")
        program = SUPERVISOR / "k80-supervisor"
        self.row["supervisor"] = {"command": [str(program), *synthetic.arguments(self.board)], "sha256": sha(program)}

    def supervisor_pid(self):
        """By its board, which no other has. Its reader has the same command line and another name."""
        found = []
        for comm in Path("/proc").glob("[0-9]*/comm"):
            try:
                if comm.read_text() == "k80-supervisor\n" and os.fsencode(self.board) in (comm.parent / "cmdline").read_bytes().split(b"\0"):
                    found.append(int(comm.parent.name))
            except OSError:
                continue
        assert len(found) == 1, found
        return found[0]

    def strike(self, name):
        board = self.board
        match name:
            case "stopped":
                os.kill(self.supervisor_pid(), signal.SIGSTOP)
            case "killed":
                os.kill(self.supervisor_pid(), signal.SIGKILL)
            case "reader stopped":
                os.kill(synthetic.reader(self.supervisor_pid()), signal.SIGSTOP)
            case "driver hangs":
                self.enterContext(synthetic.held(board, "die1.temp1_input"))
            case "driver gone":
                synthetic.remove(board, "die0.memory_health")
            case "another die":
                synthetic.put(board, "die1.config", "ffffffff")
            case "temperature":
                synthetic.put(board, "die1.temp1_input", 71_000)
            case "power":
                synthetic.put(board, "die0.power1_input", 98_000_000)
            case "power_cap":
                synthetic.put(board, "die0.power1_cap", 150_000_000)
            case "ecc":
                synthetic.put(board, "die1.volatile_uncorrected", 1)
            case "retired_pages":
                synthetic.put(board, "die0.retired_pending", 1)
            case "pcie_errors":
                synthetic.put(board, "die0.aer_dev_nonfatal.CmpltTO", 1)
            case "kernel_log":
                synthetic.log(board, "nouveau 0000:83:00.0: fifo: fault 01", 3, synthetic.DIES[0])
            case _:
                raise ValueError(name)


class Guard:
    """guard.py as server.py starts it. `errors` can be another end than a pipe that is read, `program` another one that runs guard.main, and
    `seen` another digest than that of the files, in a list, or none."""

    def __init__(self, test, path, *flags, errors=None, program=SERVE / "guard.py", seen=None):
        self.test, self.rest, self.said = test, b"", b""
        try:
            seen = [settings.load(path, settings.FLAG in flags).seen] if seen is None else seen
        except settings.Unusable:
            seen = ["0" * 64]  # the guard won't get as far as this
        self.process = subprocess.Popen([sys.executable, "-IB", str(program), "run", str(path), *seen, *flags], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE if errors is None else errors, bufsize=0, start_new_session=True)
        if errors is None:
            threading.Thread(target=self.listen, daemon=True).start()
        test.addCleanup(self.stop)

    def listen(self):
        with self.process.stderr as f:
            while data := f.read(65536):
                self.said += data

    def stop(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        for f in (self.process.stdin, self.process.stdout):
            f.close()

    def words(self):
        return self.said.decode(errors="replace")

    def line(self, seconds=10):
        """None at the end of the stream."""
        end = time.monotonic() + seconds
        while b"\n" not in self.rest:
            if not select.select([self.process.stdout], [], [], max(0, end - time.monotonic()))[0]:
                raise AssertionError(f"the guard said nothing for {seconds} s: {self.words()}")
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                return None
            self.rest += data
        line, self.rest = self.rest.split(b"\n", 1)
        return line.decode()

    def begin(self):
        word, text = self.line().split(" ", 1)
        self.test.assertEqual(word, "ADMITTED", text)
        self.test.assertEqual(self.line(), self.test.worker["ready"])
        return json.loads(text)

    def send(self, line):
        self.process.stdin.write(line.encode() + b"\n")

    def ask(self, line):
        self.send(line)
        return self.line()

    def end(self, word, status):
        """The last line has to be this one, and nothing may come after it."""
        line = self.line(20)
        self.test.assertIsNotNone(line, self.words())
        got, text = line.split(" ", 1)
        self.test.assertEqual(got, word, (text, self.words()))
        self.test.assertIsNone(self.line())
        self.test.assertEqual(self.process.wait(10), status, self.words())
        return json.loads(text)
