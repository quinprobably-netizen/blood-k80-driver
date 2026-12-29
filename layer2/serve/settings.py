"""One JSON file says everything about a server. Unknown keys are refused, so a misspelled limit can't be ignored.

Three modes, and nothing falls back from one to another:
  native      fitq-run on two render nodes. Needs a live supervisor and the flag on the command line.
  simulated   fitq-run linked with the test device. The nodes are /fake/... names that don't exist.
  scalar      fitq-decode on the CPU. It has no device.
Synthetic telemetry is accepted only in the last two, and those can't name a device.
"""
import hashlib
import json
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "k80-serve/1"
MODES = ("native", "simulated", "scalar")
FLAG = "--on-the-spare-k80"
ENGINE_CONTEXT = 17920  # MOST_CONTEXT in engine/decode/config.blood
FOREIGN = (b"libcuda.so", b"libnvidia")
OPTIONS = {  # of fitq-run, in its order
    "video_weights": "--video-weights", "video_kv": "--video-kv", "fuse_pairs": "--fuse-pairs",
    "copy_engine": "--copy-engine", "parity": "--parity", "exact": "--exact",
}
PCI = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")  # five bits for the slot and three for the function


class Unusable(Exception):
    """The configuration can't be used, and why. Nothing has been started."""


@dataclass(frozen=True)
class Limits:
    """Seconds, but for `chunk`. A longer limit never keeps a bad lease alive: that is looked at 50 times a second."""
    hello: float = 10  # until the supervisor says what it watches
    grant: float = 60  # until its first lease
    load: float = 600  # until the worker is ready
    check: float = 5  # until the guard has looked once more before a remembered answer. It looks every 20 ms
    first: float = 3600  # the first operation, which uploads the weights it touches. Nobody has measured it
    step: float = 120  # one token
    batch: float = 900  # several tokens
    quit: float = 120  # until the worker has closed everything
    reap: float = 40  # after a kill. The driver itself waits 15 s for a fence
    release: float = 10  # until the supervisor has revoked its lease and ended
    idle: float = 600  # without a request, then the worker and the supervisor are closed
    chunk: int = 16  # most tokens in one operation. A client that leaves is noticed between two

    def operation(self, tokens, first):
        return self.first if first else self.step if tokens == 1 else self.batch


@dataclass(frozen=True)
class Settings:
    mode: str
    worker: str
    worker_sha256: str
    devices: tuple
    name: str
    config: str
    index: str
    root: str
    tokenizer: str
    tokenizer_sha256: str
    supervisor: tuple
    supervisor_sha256: str
    latch: str
    port: int
    limits: Limits
    flag: bool
    prefix_reuse: bool = False
    # Read from the model's own files.
    vocabulary: int = 0
    context: int = 0
    tensors: int = 0
    board: tuple = field(default=())
    options: tuple = field(default=())  # of the worker, as they stand on its command line
    seen: str = ""  # a digest of all the files behind this. Another one means that somebody has changed them

    def command(self):
        if self.mode == "scalar":
            return [self.worker, "serve", self.config, self.index, self.root]
        return [self.worker, *self.options, "serve", *self.devices, self.config, self.index, self.root, FLAG]

    def environment(self):
        """What the worker gets besides its lease: the dies that are being watched, so that it can compare the nodes it has opened. Only
        the native one, because a worker without a card has nothing to compare."""
        return {"NANO_GUARD_BOARD": ",".join(self.board)} if self.mode == "native" else {}

    def telemetry(self):
        return "live" if self.mode == "native" else "synthetic"

    def ready(self):
        return f"READY {'cpu' if self.mode == 'scalar' else 'native'} {self.tensors}"


def insist(right, what):
    if not right:
        raise Unusable(what)


def once(pairs):
    out = dict(pairs)
    insist(len(out) == len(pairs), "a key twice")
    return out


def table(value, what, keys, optional=()):
    insist(isinstance(value, dict), f"{what} is not an object")
    extra, missing = value.keys() - {*keys, *optional}, set(keys) - value.keys()
    insist(not extra, f"{what} has unknown keys: {', '.join(sorted(extra))}")
    insist(not missing, f"{what} lacks {', '.join(sorted(missing))}")
    return value


def absolute(value, what):
    insist(isinstance(value, str) and value.startswith("/") and "\0" not in value, f"{what} is not an absolute path")
    return value


def digest(value, what):
    insist(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), f"{what} is not a SHA-256")
    return value


def read_options(worker, mode):
    """Only the options we know, and only true or false. Nothing else gets onto the worker's command line."""
    given = [k for k in OPTIONS if k in worker]
    insist(mode != "scalar" or not given, f"worker: {', '.join(given)} belongs to fitq-run, and the scalar worker is another program")
    for k in given:
        insist(type(worker[k]) is bool, f"worker.{k} is neither true nor false")
    if worker.get("copy_engine"):
        insist(worker.get("video_weights") or worker.get("video_kv"), "worker.copy_engine requires video_weights or video_kv")
    insist(not (worker.get("exact") and worker.get("parity")), "worker.exact and parity are mutually exclusive")
    return tuple(OPTIONS[k] for k in given if worker[k])


def read_limits(given):
    keys = Limits.__dataclass_fields__
    table(given, "limits", (), keys)
    for k, v in given.items():
        insist(type(v) in (int, float) and 0 < v <= 86400, f"limits.{k} is out of range")
    out = Limits(**given)
    insist(type(out.chunk) is int and out.chunk <= 256, "limits.chunk is a whole number up to 256")
    return out


def read_model(s):
    """Vocabulary, context, number of tensors, and what the files are. The weights are too large to be read for each worker, so of them it is
    the name, the inode, the size and the time of the last change. Two trainings of one model can have the same config and the same index."""
    try:
        config, index = Path(s.config).read_bytes(), Path(s.index).read_bytes()
        weights = [(p.name, i.st_ino, i.st_size, i.st_mtime_ns) for p in sorted(Path(s.root).glob("*.safetensors")) for i in [p.stat()]]
        text = json.loads(config)["text_config"]
        vocabulary, positions = text["vocab_size"], text["max_position_embeddings"]
        head = index[:4096].split(b"\n", 1)[0].split()
        tensors = int(head[1])
    except (OSError, ValueError, LookupError, TypeError, RecursionError) as e:
        raise Unusable(f"the model's config or index can't be read: {e!r}") from None
    insist(type(vocabulary) is int and type(positions) is int and vocabulary > 0 and positions > 1 and head[0] == b"nano1" and tensors > 0,
           "the model's config or index makes no sense")
    return vocabulary, min(positions, ENGINE_CONTEXT), tensors, [hashlib.sha256(config).hexdigest(), hashlib.sha256(index).hexdigest(), weights]


def cards(devices, sysfs="/sys"):
    """The PCI addresses behind two render nodes, which have to be two K80 dies under nouveau. Opens no node."""
    out = []
    for path in devices:
        try:
            node = os.stat(path)
            insist(stat.S_ISCHR(node.st_mode), f"{path} is not a device")
            at = Path(os.path.realpath(f"{sysfs}/dev/char/{os.major(node.st_rdev)}:{os.minor(node.st_rdev)}/device", strict=True))
            ids = [(at / n).read_text().strip() for n in ("vendor", "device")]
            driver = os.path.basename(os.path.realpath(at / "driver", strict=True))
        except (OSError, ValueError) as e:
            raise Unusable(f"{path}: {e}") from None
        insist(PCI.fullmatch(at.name), f"{path} belongs to {at.name}, which is no PCI address")
        insist(ids == ["0x10de", "0x102d"], f"{path} belongs to {at.name}, which is {ids} and no K80 die")
        insist(driver == "nouveau", f"{path} belongs to the driver {driver}, not to nouveau")
        out.append(at.name)
    insist(out[0] != out[1], "both nodes belong to one die")
    return tuple(out)


def live_only(command, board):
    """The one way to start the supervisor of a real card: PROGRAM live --policy FILE --policy-sha256 HEX DIE0 DIE1. It reads the policy
    and compares the digest itself, so the limits are as fixed as the program. `synthetic`, `--root` and other dies end here."""
    word, rest, given = command[1:2], list(command[2:]), {}
    insist(word == ["live"], "supervisor.command: the native mode needs `live` after the program")
    while rest and rest[0].startswith("-"):
        name, value = rest[0], rest[1] if len(rest) > 1 else None
        insist(name in ("--policy", "--policy-sha256") and name not in given, f"supervisor.command: {name} is unknown here, or there twice")
        given[name], rest = value, rest[2:]
    absolute(given.get("--policy"), "supervisor.command: --policy")
    digest(given.get("--policy-sha256"), "supervisor.command: --policy-sha256")
    insist(len(rest) == 2 and all(PCI.fullmatch(d) for d in rest), f"supervisor.command: {rest} is not two PCI addresses")
    insist(tuple(rest) == board, f"supervisor.command names {rest}, and the devices belong to {list(board)}")


def load(path, flag=False, sysfs="/sys"):
    try:
        text = Path(path).read_bytes()
        row = json.loads(text, object_pairs_hook=once)
        os.fsencode(json.dumps(row, ensure_ascii=False))  # half a character is JSON, and can't be in a path
    except (OSError, ValueError, RecursionError) as e:
        raise Unusable(f"{path}: {e}") from None
    table(row, "the configuration", ("schema", "mode", "worker", "model", "tokenizer", "supervisor", "latch"),
          ("devices", "port", "limits", "prefix_reuse"))
    insist(row["schema"] == SCHEMA, f"the schema is not {SCHEMA}")
    prefix_reuse = row.get("prefix_reuse", False)
    insist(type(prefix_reuse) is bool, "prefix_reuse must be true or false")
    mode = row["mode"]
    insist(mode in MODES, f"the mode is none of {', '.join(MODES)}")
    worker = table(row["worker"], "worker", ("path", "sha256"), OPTIONS)
    model = table(row["model"], "model", ("name", "config", "index", "root"))
    tokenizer = table(row["tokenizer"], "tokenizer", ("path", "sha256"))
    supervisor = table(row["supervisor"], "supervisor", ("command", "sha256"))
    insist(isinstance(model["name"], str) and re.fullmatch(r"[\w.:/-]{1,100}", model["name"]), "model.name")
    command = supervisor["command"]
    insist(isinstance(command, list) and command and all(isinstance(a, str) and "\0" not in a for a in command), "supervisor.command")
    absolute(command[0], "supervisor.command[0]")
    port = row.get("port", 8093)
    insist(type(port) is int and 0 <= port < 65536, "port")

    devices = row.get("devices", [])
    if mode == "scalar":
        insist(devices == [], "the scalar worker has no devices")
    else:
        insist(isinstance(devices, list) and len(devices) == 2 and devices[0] != devices[1], "devices needs two different paths")
        for d in devices:
            absolute(d, "a device")
    if mode == "simulated":
        insist(all(os.path.normpath(d) == d and d.startswith("/fake/") and not os.path.lexists(d) for d in devices),
               "a simulated device is a name below /fake/ that doesn't exist")
    if mode == "native":
        insist(flag, f"the operator has to give {FLAG}. It is no protection against the wrong machine")
    else:
        insist(not flag, f"{FLAG} belongs to the native mode")

    s = Settings(
        prefix_reuse=prefix_reuse,
        mode=mode, worker=absolute(worker["path"], "worker.path"), worker_sha256=digest(worker["sha256"], "worker.sha256"), devices=tuple(devices),
        name=model["name"], **{k: absolute(model[k], f"model.{k}") for k in ("config", "index", "root")},
        tokenizer=absolute(tokenizer["path"], "tokenizer.path"), tokenizer_sha256=digest(tokenizer["sha256"], "tokenizer.sha256"),
        supervisor=tuple(command), supervisor_sha256=digest(supervisor["sha256"], "supervisor.sha256"),
        latch=absolute(row["latch"], "latch"), port=port, limits=read_limits(row.get("limits", {})), flag=flag, options=read_options(worker, mode))
    vocabulary, context, tensors, files = read_model(s)
    seen = hashlib.sha256(json.dumps([hashlib.sha256(text).hexdigest(), files]).encode()).hexdigest()
    fields = {**{k: getattr(s, k) for k in Settings.__dataclass_fields__}, "vocabulary": vocabulary, "context": context, "tensors": tensors, "seen": seen}
    if mode == "native":
        fields["board"] = cards(devices, sysfs)
        live_only(command, fields["board"])
    return Settings(**fields)


def insist_same(s, seen):
    """The server reads these files once and the guard for each worker. In between, another model or policy could have the same mode, board
    and number of tensors, and no other check would see it."""
    insist(s.seen == seen, "the configuration or the model has changed since the server read it. Start the server again")


def check_program(path, sha256, what):
    """Right before it is started. NVIDIA's libraries don't belong on this path, so a program that names them is refused even
    if somebody has written its digest into the configuration."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise Unusable(f"{what}: {e}") from None
    insist(hashlib.sha256(data).hexdigest() == sha256, f"{what}: {path} doesn't have the configured SHA-256")
    for name in FOREIGN:
        insist(name not in data, f"{what}: {path} names {name.decode()}. There is no R470 path here")
