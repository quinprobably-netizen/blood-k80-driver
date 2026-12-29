"""Observe the real Blood/C boundary inside box.sh with memfd-backed devices."""
import hashlib
import importlib.util
import os
import re
import selectors
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location("checker", Path(__file__).with_name("check_sweep.py"))
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)

CARD, PEER = "/fake/nouveau", "/fake/peer"
ACK = "--on-the-spare-k80"
REPORT = re.compile(rb"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)")
PROGRAM = Path(sys.argv[1]).resolve()
if not __debug__ or Path("/dev/dri").exists() or b"fake: calls " not in PROGRAM.read_bytes():
    raise SystemExit("requires assertions and the sandbox test executable")


def call(*args, data=b"", status=0, **env):
    p = subprocess.run([PROGRAM, *map(str, args), ACK], input=data, capture_output=True,
                       env=dict(os.environ, FAKE_DRM_REPORT="1", FAKE_DRM_TRACE="1", **env), timeout=45)
    m = REPORT.search(p.stderr)
    assert p.returncode == status and m, (args, p.returncode, p.stderr[-500:])
    counts = tuple(map(int, m.groups()))
    assert not any(counts[1:3]), (args, counts)
    if status:
        assert not p.stdout, (args, p.stdout[:100])
    else:
        assert not any(counts[4:]), (args, counts)
    return p, counts


def fp(n):
    return struct.unpack("<f", struct.pack("<f", n))[0]


def evaluate(name, q, scale, x):
    out = []
    for val, factor in zip(q, x, strict=True):
        if val >= 128 and not name.startswith("unsigned"):
            val -= 256
        scaled = fp(val * scale)
        out.append(fp(scaled + factor if name.endswith("offset") else scaled * factor))
    return out


def sweep(route, name, lanes, rounds):
    dual = route != "probe"
    streams = 2 if dual else 1
    digest = hashlib.sha256()
    prev = [None, None]
    for i in range(rounds):
        current = [None, None]
        for side in range(streams):
            q = bytes((253 + 37*j + 19*i + 83*side) % 256 for j in range(lanes))
            x = prev[1-side] if dual and i % 4 else [2 - 0.25*((j+i+3*side) % 32) for j in range(lanes)]
            current[side] = evaluate(name, q, 0.5, x)
            digest.update(struct.pack(f"<{lanes}f", *current[side]))
        prev = current
    args = [route, CARD] + ([PEER] if route == "dual" else [])
    p, c = call(*args, name, lanes, rounds)
    last = 2*rounds if dual else 0
    first = last - 1 if dual else rounds
    want = f"{name} {lanes} {rounds} {first},0,0,0 {last},0,0,0 {digest.hexdigest()}\n"
    assert p.stdout == want.encode() and c[3] == rounds*streams, (p.stdout, want, c)
    checker.check(route, name, lanes, rounds, p.stdout)
    trace = re.findall(rb"launch die=(\d) code=(\d+) out=(\d+) lanes=(\d+)", p.stderr)
    assert len(trace) == c[3]
    for side in range(streams):
        jobs = [tuple(map(int, row)) for row in trace[side::streams]]
        assert all(d == (side if route == "dual" else 0) and n == lanes for d, _, _, n in jobs)
        assert all(earlier[2] < later[1] for earlier, later in zip(jobs, jobs[1:]))
    if dual:
        assert trace[0][1:] == trace[1][1:]  # identical VAs, different file namespaces
    return c[0]


def batch():
    for name in ("dequant", "offset", "unsigned_weight", "unsigned_offset"):
        args = ("batch", CARD, name, 257, 7)
        data, want = bytearray(), bytearray()
        for frame in range(7):
            x = [fp((i - 128) / 11) for i in range(257)]
            scale = fp((frame-3) / 13)
            q = bytes((i*31 + frame) % 256 for i in range(257))
            data.extend(struct.pack("<258f", scale, *x) + q)
            want.extend(struct.pack("<257f", *evaluate(name, q, scale, x)))
        result, c = call(*args, data=data)
        assert result.stdout == want and c[3] == 7
        for bad in (data[:-1], data+b"x", data[:-5*257-4]+struct.pack("<f",float("nan"))+data[-5*257:]):
            assert call(*args, data=bad, status=2)[1][0] == 0
        for fault in ({"FAKE_DRM_STAGE": "late", "FAKE_DRM_AT": "6"}, {"FAKE_DRM_FAULT": f"{c[0]-1}:errno:5"}):
            assert call(*args, data=data, status=1, **fault)[1][3] == 7
    print("batch: all four programs, seven frames each, bad input rejected before open, late failures silent")


def interrupted():
    # This process is a fresh child running only the memfd backend. The fake
    # stops after the arithmetic but before the semaphore. No host GPU is used.
    cmd = [PROGRAM, "probe", CARD, "offset", "257", "2", ACK]
    with subprocess.Popen(cmd, env=dict(os.environ, FAKE_DRM_STAGE="pause"),
                          stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(p.stderr, selectors.EVENT_READ)
                assert sel.select(timeout=5)
                assert p.stderr.readline() == b"fake: work before fence\n"
            sweep("probe", "offset", 257, 2)
        finally:
            p.kill()
            data, _ = p.communicate(timeout=5)
        assert p.returncode == -signal.SIGKILL and not data
    sweep("probe", "offset", 257, 2)
    base, c = call(*cmd[1:-1])
    before = time.monotonic()
    p, delayed = call(*cmd[1:-1], FAKE_DRM_STAGE="delay")
    assert delayed[0] > c[0] and p.stdout == base.stdout
    assert time.monotonic() - before >= 1 and b"work before fence" in p.stderr
    print("process exit: paused before fence, independent peer and fresh process verified, delayed release waited")


def main():
    sweep("probe", "dequant", 1024, 65)
    for mode in ("dual", "contexts"):
        for name in ("dequant", "offset", "unsigned_weight", "unsigned_offset"):
            sweep(mode, name, 257, 5)
    args = ("dual", CARD, PEER, "offset", 33, 3)
    total = sweep("dual", "offset", 33, 3)
    print("sessions: 65 launches on one channel, two contexts and dual dies, data, routing, fence words and fresh addresses verified")
    for dev, status in [(CARD, 2), ("/fake/alias", 1)]:
        p, c = call("dual", CARD, dev, "offset", 33, 3, status=status)
        assert not any(c[3:]) and (status == 2 or b"Refused { 0: 17 }" in p.stderr)
    # A 16-byte release permits nonzero metadata in the other 12 bytes.
    p, _ = call("probe", CARD, "dequant", 33, 1, FAKE_DRM_STAGE="tail")
    assert b"1,0,0,1 " in p.stdout
    checker.check("probe", "dequant", 33, 1, p.stdout)
    for bad in (p.stdout[:-1], p.stdout+b"!", p.stdout.replace(b"1,0", b"2,0"),
                p.stdout.replace(b"1,0", b"1,4294967296"), p.stdout[:-2]+b"z\n"):
        try:
            checker.check("probe", "dequant", 33, 1, bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    sweep("dual", "offset", 1, 257)
    for mode, failure in (("early", b"Visibility"), ("foreign", b"Foreign"), ("trap", b"Faulted"), ("late", b"Faulted")):
        for index in (0, 1, 5):
            p, c = call(*args, status=1, FAKE_DRM_STAGE=mode, FAKE_DRM_AT=str(index))
            assert failure in p.stderr and c[3:] == (index+1, 2, 2, 9, 9, 8), (mode, c, p.stderr)
        for one in (("verify", CARD, "dequant"), ("run", CARD, "dequant", 1)):
            p, c = call(*one, status=1, FAKE_DRM_STAGE=mode)
            assert failure in p.stderr and c[3] == 1
    for i in range(total-4, total):
        assert call(*args, status=1, FAKE_DRM_FAULT=f"{i}:errno:5")[1][3] == 6
    for invalid in ("0", "-1", "01", "100001", "18446744073709551616"):
        assert call(*args[:-1], invalid, status=2)[1][0] == 0
    print("faults: early and foreign fences, immediate and delayed kill, alias and close failures rejected")
    batch()
    interrupted()


if __name__ == "__main__":
    main()
