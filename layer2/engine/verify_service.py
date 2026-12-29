"""The supervised, persistent worker on the offline card. A synthetic lease, never a live one."""
from contextlib import ExitStack
import ctypes
import errno
import fcntl
import mmap
import os
from pathlib import Path
import re
import select
import struct
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulator import device


def require(condition, *context):
    if not condition:
        raise AssertionError(context)


def command(worker, options=()):
    return [worker, *options, "serve", "/fake/nouveau", "/fake/peer", "model/config.json", "model/index", "model", "--on-the-spare-k80"]


def call(worker, request, lease, faults="", *, options=()):
    env = {"FAKE_DRM_REPORT": "1", "FITQ_TEST_FAULTS": faults, "NANO_GUARD_FD": ""}
    r = device.run(command(worker, options), request, env, timeout=300, lease_fd=lease)
    require(not r.unfired and b"after hang 0, nonsense 0" in r.stderr, r.unfired, r.stderr)
    if not r.returncode:
        require(b"left: files 0, channels 0, handles 0, card maps 0, cpu maps 0" in r.stderr, r.stderr)
    return r


def page():
    fd = os.memfd_create("offline-page", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, 4096)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
        return os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC), mmap.mmap(fd, 4096)
    finally:
        os.close(fd)


def stamp(pace, age=0):
    return ((time.monotonic_ns() // 1000000 - age) & 0xffffffff) << 32 | pace


def directory_lock(stack, path):
    handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    stack.callback(os.close, handle)
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def require_locks(paths, *, busy):
    for path in paths:
        with ExitStack() as probe:
            try:
                directory_lock(probe, path)
            except BlockingIOError:
                require(busy, "lock survived worker exit", path)
            else:
                require(not busy, "worker dropped inherited lock", path)


def revoke(worker, fd, mapping):
    # The fake holds its first submission pending. Revoke while the worker
    # is still polling it, before it can reach the interpreter.
    ctypes.c_uint64.from_buffer(mapping).value = stamp(100)
    env = dict(os.environ, FAKE_DRM_STAGE="delay", FAKE_DRM_REPORT="1", NANO_GUARD_FD=str(fd))
    with tempfile.TemporaryDirectory(dir=".") as board, ExitStack() as guard:
        # Model the two PCI directory locks without opening sysfs.
        paths = [Path(board) / die for die in ("left", "right")]
        for path in paths:
            path.mkdir()
        locks = [directory_lock(guard, path) for path in paths]
        with subprocess.Popen(command(worker), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=env, pass_fds=[fd, *locks]) as child:
            guard.close()  # The worker is the only remaining owner.
            try:
                child.stdin.write(b"PROMPT 7\nCLEAR\nQUIT\n")
                child.stdin.flush()
                until = time.monotonic() + 10
                while time.monotonic() < until:
                    ctypes.c_uint64.from_buffer(mapping).value = stamp(100)
                    if select.select([child.stderr], [], [], .04)[0]:
                        break
                else:
                    raise AssertionError("worker never submitted")
                first = child.stderr.readline()
                require_locks(paths, busy=True)
                ctypes.c_uint64.from_buffer(mapping).value = stamp(0)
                out, err = child.communicate(timeout=5)
                require(first == b"fake: work before fence\n" and child.returncode == 1 and
                        re.fullmatch(rb"READY native [0-9]+\n", out) and b"Trouble.Refused { 0: 128 }" in err and b"launches 0," in err,
                        first, child.returncode, out, err)
            finally:
                if child.poll() is None:
                    child.kill()
        require_locks(paths, busy=False)
    print("serve: both inherited die locks held until the worker exited")
    print("serve: lease revoked with the first submission pending, no completion or subsequent reply")


def boards(worker, real, fd):
    """A valid lease alone cannot authorize the real worker. The sandbox has no render nodes."""
    board = "0000:03:00.0,0000:04:00.0"
    reason = f"(errno {errno.EDESTADDRREQ})".encode()
    for value in ("", board):
        env = {"FAKE_DRM_REPORT": "1", "NANO_GUARD_BOARD": value}
        r = device.run(command(worker), b"QUIT\n", env, timeout=10, lease_fd=fd)
        require(r.returncode == 2 and not r.stdout and b"fake: calls 0," in r.stderr and
                b"NANO_GUARD_BOARD" in r.stderr and reason in r.stderr, value, r.returncode, r.stderr)
    for value in (None, "", board[:12], "0000:03:00.0,0000:03:00.0", "0000:03:00.0,0000:04:20.0", board):
        env = {"NANO_GUARD_FD": str(fd)}
        if value is not None:
            env["NANO_GUARD_BOARD"] = value
        r = subprocess.run(command(real), input=b"QUIT\n", capture_output=True, timeout=10, env=env, pass_fds=[fd])
        if value == board:
            require(r.returncode == 1 and not r.stdout and b"Trouble.Refused { 0: 2 }" in r.stderr, r.returncode, r.stderr)
        else:
            require(r.returncode == 2 and not r.stdout and b"NANO_GUARD_BOARD" in r.stderr and reason in r.stderr,
                    value, r.returncode, r.stderr)
    print("serve: only a valid board reaches the real node lookup, and the simulator refuses any board")


def warm(worker, fd, mapping, scalar, real):
    stop = threading.Event()

    def renew():
        while not stop.wait(.04):
            ctypes.c_uint64.from_buffer(mapping).value = stamp(100)

    ctypes.c_uint64.from_buffer(mapping).value = stamp(100)
    heartbeat = threading.Thread(target=renew)
    heartbeat.start()
    try:
        boards(worker, real, fd)
        end = b"QUIT\n"
        for request in (end, b""):
            r = call(worker, request, fd)
            require(r.returncode == 0 and re.fullmatch(rb"READY native [0-9]+\n", r.stdout), r.stdout, r.stderr)
        ready = r.stdout
        for request in (b"CLEAR", b"\xff\n", b"X"*200000 + b"\n", b"PROMPT 256\nCLEAR\n", b"GENERATE 1 0 1 0\n"):
            r = call(worker, request, fd)
            require(r.returncode == 1 and r.stdout == ready and not r.launches, r.stdout, r.stderr)
        print("serve: fresh lease required before open, clean QUIT and EOF, malformed or partial request retires the worker")
        if scalar is None:
            return
        request = b"PROMPT 7\nGENERATE 1 0.85 0.92 13\nCLEAR\nPROMPT 7\nQUIT\n"
        result = call(worker, request, fd)
        require(result.returncode == 0 and result.stdout.startswith(ready), result.stdout, result.stderr)
        reference = subprocess.run([scalar, "serve", "model/config.json", "model/index", "model"],
                                   input=request, capture_output=True, check=True, timeout=60)
        def lines(data):
            # TOP and OK include elapsed time, which differs even for identical prompts and marks.
            return [w[:2] + w[3:] if w[0] in (b"TOP", b"OK") else w for w in (line.split() for line in data.splitlines()[1:])]
        got = lines(result.stdout)
        require(len(got) == 4 and got == lines(reference.stdout) and got[0] == got[3] and got[2] == [b"CLEARED"], result.stdout)
        # Fail during generation, with the preceding prompt already acknowledged.
        prompt = call(worker, b"PROMPT 7\nQUIT\n", fd)
        require(prompt.returncode == 0 and prompt.launches, prompt.stderr)
        n = len(prompt.launches)
        require([x["arguments"] for x in result.launches[:n]] == [x["arguments"] for x in result.launches[-n:]], "model was remapped")
        damaged = call(worker, request, fd, f"{n}:partial:0")
        require(damaged.returncode == 1 and lines(damaged.stdout) == got[:1] and b"Unwritten" in damaged.stderr,
                damaged.stdout, damaged.stderr)
        print("serve: repeated prompt and sample match scalar, CLEAR reuses weights, partial launch emits no tokens or later reply")

        # Retain the same allocations across an odd batch, an explicit reset,
        # a different prefix and a shortened replacement without CLEAR.
        modes = ("--video-weights", "--video-kv", "--fuse-pairs")
        changed = b"PROMPT 7 15 9\nCLEAR\nPROMPT 15 7\nSTEP 9\nPROMPT 7\nQUIT\n"
        reused = call(worker, changed, fd, options=modes)
        require(reused.returncode == 0 and reused.stdout.startswith(ready), reused.stdout, reused.stderr)
        answers = lines(reused.stdout)
        expected = subprocess.run([scalar, "serve", "model/config.json", "model/index", "model"],
                                  input=changed, capture_output=True, check=True, timeout=60)
        require(len(answers) == 5 and answers == lines(expected.stdout) and
                answers[0] != answers[3] and answers[-1] == got[0], answers, expected.stdout)
        projections = [v for v in reused.launches if v["kind"] == "project"]
        require({len(v["tokens"]) for v in projections} == {1, 2} and
                all("streams" in v["video"] for v in projections), "missing paired or single video launch")
        print("serve: video cache and paired prefill match scalar after CLEAR and prompt replacement")

        # Exact mode: host compat math + compat SM37 kernels (1- and 2-vector) + compat CPU replay,
        # including MARK/EDIT prompt reuse and retirement on fault, matched bitwise to `scalar compat`.
        exact_opts = ("--video-weights", "--video-kv", "--fuse-pairs", "--copy-engine", "--exact")
        exact_req = b"PROMPT 7 15 9\nMARK 1 3\nEDIT 1 3 4\nSTEP 9\nCLEAR\nPROMPT 7\nQUIT\n"
        exact_run = call(worker, exact_req, fd, options=exact_opts)
        require(exact_run.returncode == 0 and exact_run.stdout.startswith(ready), exact_run.stdout, exact_run.stderr)
        exact_lines = lines(exact_run.stdout)
        require(len(exact_lines) == 6 and exact_lines[1][:2] == [b"OK", b"3"] and exact_lines[4] == [b"CLEARED"], exact_lines)
        exact_proj = [v for v in exact_run.launches if v["kind"] == "project"]
        require({len(v["tokens"]) for v in exact_proj} == {1, 2} and
                {v["die"] for v in exact_proj} == {0, 1} and
                all("streams" in v["video"] for v in exact_proj), "exact serve missing paired/single video launches")

        def compat_top(runs):
            raw = subprocess.run([scalar, "compat", "model/config.json", "model/index", "model", *runs],
                                 capture_output=True, check=True, timeout=60).stdout
            out = []
            for k in range(len(runs)):
                logits = struct.unpack_from("<256f", raw, k * 256 * 4)
                ranked = sorted(range(256), key=lambda t: (-logits[t], t))[:20]
                out.append([(t, struct.unpack("<I", struct.pack("<f", logits[t]))[0]) for t in ranked])
            return out

        def top_of(words):
            require(words[0] == b"TOP", words)
            return [(int(words[i]), struct.unpack("<I", struct.pack("<f", float(words[i + 1])))[0]) for i in range(4, len(words), 2)]

        want_p = compat_top(["7,15,9"])[0]
        want_e, want_s = compat_top(["7,15,9,4", "9"])
        want_c = compat_top(["7"])[0]
        require(top_of(exact_lines[0]) == want_p, "exact PROMPT mismatch", exact_lines[0], want_p)
        require(top_of(exact_lines[2]) == want_e, "exact EDIT mismatch", exact_lines[2], want_e)
        require(top_of(exact_lines[3]) == want_s, "exact STEP mismatch", exact_lines[3], want_s)
        require(top_of(exact_lines[5]) == want_c, "exact CLEAR+PROMPT mismatch", exact_lines[5], want_c)
        # Also verify EDIT replaces a token before the end (at position 2 of 3) — exact match with [7, 15, 4, 9].
        def check_exact_edit():
            req2 = b"PROMPT 7 15\nMARK 1 2\nSTEP 9\nEDIT 1 2 4\nSTEP 9\nQUIT\n"
            r2 = call(worker, req2, fd, options=exact_opts)
            require(r2.returncode == 0 and r2.stdout.startswith(ready), r2.stdout, r2.stderr)
            l2 = lines(r2.stdout)
            we, ws = compat_top(["7,15,4", "9"])
            require(l2[1][:2] == [b"OK", b"2"] and top_of(l2[3]) == we and top_of(l2[4]) == ws, l2, we, ws)
        check_exact_edit()
        # Fault during EDIT retires the session after PROMPT/MARK with no later reply.
        first_prompt = call(worker, b"PROMPT 7 15 9\nQUIT\n", fd, options=exact_opts)
        require(first_prompt.returncode == 0 and first_prompt.launches, first_prompt.stderr)
        edit_projection = next(i for i, launch in enumerate(exact_run.launches)
                               if i >= len(first_prompt.launches) and launch["kind"] == "project")
        edit_bad = call(worker, exact_req, fd, f"{edit_projection}:after:y:0:0", options=exact_opts)
        require(edit_bad.returncode == 1 and lines(edit_bad.stdout) == exact_lines[:2] and b"Mismatch" in edit_bad.stderr,
                edit_bad.stdout, edit_bad.stderr)
        print("serve: exact mode (single + paired + video + copy-engine + MARK/EDIT/CLEAR) matches decode compat bitwise; fault retires session")
    finally:
        stop.set()
        heartbeat.join()


def verify(worker="./fake", scalar="./scalar", real="./real"):
    fd, mapping = page()
    try:
        for lease, pace, age, why in ((None, 100, 0, errno.ENOKEY), (fd, 0, 0, errno.EKEYREVOKED),
                                      (fd, 101, 0, errno.EKEYREJECTED), (fd, 100, 500, errno.EKEYEXPIRED)):
            ctypes.c_uint64.from_buffer(mapping).value = stamp(pace, age)
            r = call(worker, b"QUIT\n", lease)
            require(r.returncode == 2 and not r.stdout and b"fake: calls 0," in r.stderr, r.returncode, r.stdout, r.stderr)
            require(f"(errno {why})".encode() in r.stderr, why, r.stderr)
        revoke(worker, fd, mapping)
        warm(worker, fd, mapping, scalar, real)
    finally:
        os.close(fd)
        mapping.close()


if __name__ == "__main__":
    verify()
