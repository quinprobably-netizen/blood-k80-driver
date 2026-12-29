"""Offline checks of `qmodel serve` in box.sh against the emulated dual-die R470 driver.

Runs after verify.py (which builds ./qmodel-run, ./scalar, and creates mixed/ and sparse/).
Nothing here touches real hardware.
"""
import math
import os
import re
import select
import struct
import subprocess
import sys
import time
from pathlib import Path

from verify import CLEAN, ENVIRONMENT, LAUNCH, Guard, calls, insist, scalar

# Load wire.py from the staged folder (or repo root when run directly).
HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent.parent / "layer2" / "serve"):
    if (candidate / "wire.py").exists():
        sys.path.insert(0, str(candidate))
        break
import progress
import wire

MOST_LINE = 32 + 11 * 17920
WORK_RE = re.compile(rb"(\d+) projections, (\d+) rows compared, (\d+) matrices loaded, (\d+) displaced")


class ServeSession:
    """Interactive handle to one `qmodel serve` child process."""

    def __init__(self, args, *, env=None, guard=None, log=None, progress_path=None):
        self.log = Path(log or "serve-calls.log")
        self.log.unlink(missing_ok=True)
        self.progress_path = Path(progress_path) if progress_path else None
        if self.progress_path:
            self.progress_path.unlink(missing_ok=True)
        self.guard = guard or Guard()
        full_args = ["./qmodel-run"]
        if self.progress_path:
            full_args += ["--progress", str(self.progress_path)]
        full_args += [*map(str, args)]
        self.proc = subprocess.Popen(
            full_args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(self.guard.fd,),
            env={
                **os.environ,
                **ENVIRONMENT,
                "NANO_GUARD_FD": str(self.guard.fd),
                "LD_LIBRARY_PATH": "emulate",
                "FAKE_CUDA_LOG": str(self.log),
                **(env or {}),
            },
        )

        self._stdout_fd = self.proc.stdout.fileno()
        self._buf = bytearray()
        self._eof = False

    def _abort(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.close_stdin()
        self.guard.close()

    def read_line(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[: nl + 1])
                del self._buf[: nl + 1]
                return line
            if self._eof:
                line = bytes(self._buf)
                self._buf.clear()
                return line
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._abort()
                raise TimeoutError(f"ServeSession.read_line timed out after {timeout}s")
            readable, _, _ = select.select([self._stdout_fd], [], [], remaining)
            if not readable:
                self._abort()
                raise TimeoutError(f"ServeSession.read_line timed out after {timeout}s")
            chunk = os.read(self._stdout_fd, 4096)
            if not chunk:
                self._eof = True
            else:
                self._buf.extend(chunk)

    def write_raw(self, data: bytes):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def send(self, line: str, timeout=60.0) -> str:
        self.write_raw((line + "\n").encode("ascii"))
        got = self.read_line(timeout=timeout)
        insist(got.endswith(b"\n"), "missing reply line", line, got, self.proc.poll())
        return got[:-1].decode("ascii")

    def close_stdin(self):
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()

    def finish(self, timeout=180):
        self.close_stdin()
        try:
            rest_out, err = self.proc.communicate(timeout=timeout)
        finally:
            self.guard.close()
        leftover = bytes(self._buf) + rest_out
        self._buf.clear()
        text = self.log.read_text() if self.log.exists() else ""
        launches = LAUNCH.findall(text)
        work = WORK_RE.search(err)
        return (
            self.proc.returncode,
            leftover,
            err,
            text,
            launches,
            tuple(map(int, work.groups())) if work else None,
        )


def scalar_serve(files):
    p = subprocess.Popen(
        ["./scalar", "serve", *map(str, files)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    ready = p.stdout.readline().decode("ascii").strip()
    insist(ready.startswith("READY cpu "), ready)
    return p


def scalar_ask(proc, line: str) -> str:
    proc.stdin.write((line + "\n").encode("ascii"))
    proc.stdin.flush()
    return proc.stdout.readline().decode("ascii").rstrip("\n")


def f32_bits(value_str: str) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value_str)))[0]


def assert_replies_bitwise(got_line: str, want_line: str, command: str, position: int, vocab: int):
    """Compare a qmodel serve reply against scalar `decode serve` bitwise (ignoring wall-time field)."""
    if command == "CLEAR":
        insist(got_line == "CLEARED" == want_line, got_line, want_line)
        return None
    top_got = wire.reply(got_line, command, position, vocab)
    top_want = wire.reply(want_line, command, position, vocab)
    gw = got_line.split(" ")
    ww = want_line.split(" ")
    insist(gw[0] == ww[0] and gw[1] == ww[1], gw[:4], ww[:4])
    if command in wire.SCORED:
        insist(len(gw) == len(ww) == 5 + 2 * wire.CANDIDATES, len(gw), len(ww))
        insist(gw[3] == ww[3] and gw[4] == ww[4], "prob or fault count mismatch", gw[3:5], ww[3:5])
        insist(f32_bits(gw[3]) == f32_bits(ww[3]), gw[3], ww[3])
        for idx in range(wire.CANDIDATES):
            ti = 5 + 2 * idx
            si = ti + 1
            insist(gw[ti] == ww[ti], f"candidate {idx} token mismatch", gw[ti], ww[ti])
            insist(gw[si] == ww[si], f"candidate {idx} score string mismatch", gw[si], ww[si])
            insist(f32_bits(gw[si]) == f32_bits(ww[si]), f"candidate {idx} score bits mismatch", gw[si], ww[si])
    return top_got


def compat_top(files, runs, vocab):
    """Compute exact expected top-20 (token, f32_bits) and inverse-softmax prob from `decode compat`."""
    raw = scalar("compat", *files, *runs)
    count = len(runs)
    expected = []
    for i in range(count):
        chunk = raw[4 * i * vocab : 4 * (i + 1) * vocab]
        scores = struct.unpack(f"<{vocab}f", chunk)
        bits = struct.unpack(f"<{vocab}I", chunk)
        order = sorted(range(vocab), key=lambda t: (-scores[t], t))[: wire.CANDIDATES]
        most = scores[order[0]]
        # Match decode/main.blood:top: f32 exp(v - most) accumulated in f64 across the full vocabulary.
        total = 0.0
        for s in scores:
            diff = struct.unpack("<f", struct.pack("<f", s - most))[0]
            total += struct.unpack("<f", struct.pack("<f", math.exp(diff)))[0]
        expected.append(([(t, bits[t]) for t in order], 1.0 / total))
    return expected


def assert_top_matches_compat(got_line: str, command: str, position: int, vocab: int, want_top):
    top_got = wire.reply(got_line, command, position, vocab)
    gw = got_line.split(" ")
    want_pairs, want_prob = want_top
    got_prob = float(gw[3])
    tol = 1e-6 * max(1.0, abs(want_prob))
    insist(math.isfinite(got_prob) and abs(got_prob - want_prob) <= tol,
           f"compat prob mismatch: got {gw[3]} ({got_prob}), want {want_prob}")
    for idx, (wt, wb) in enumerate(want_pairs):
        ti = 5 + 2 * idx
        si = ti + 1
        insist(int(gw[ti]) == wt, f"compat candidate {idx} token mismatch", gw[ti], wt)
        insist(f32_bits(gw[si]) == wb, f"compat candidate {idx} score bits mismatch", gw[si], wb)
    return top_got


def check_admission(files):
    bad = [
        ["--unchecked", "serve", *files],
        ["--exact", "--unchecked", "serve", *files],
        ["--unchecked", "--exact", "serve", *files],
        ["--parallel-replay", "--unchecked", "serve", *files],
        ["--group-experts", "--unchecked", "serve", *files],
        ["serve", *files[:2]],
        ["serve", *files, "extra"],
    ]
    for args in bad:
        s = ServeSession(args)
        rc, out, err, log, _, _ = s.finish()
        insist(rc == 2 and out == b"" and calls(log) == 0, args, rc, out, err)
    print(f"serve admission: {len(bad)} invalid serve invocations refused with exit 2 and 0 driver calls")


def check_protocol_and_default_parity(files, tensors, vocab=256):
    """Exercise READY, PROMPT, FIRST/PUSH/MORE, STEP, MARK/EDIT/EDITPUSH, CLEAR, QUIT, and clean EOF."""
    ref = scalar_serve(files)
    prog = Path("serve-default.progress")
    s = ServeSession(["serve", *files], progress_path=prog)
    ready = s.read_line()
    insist(ready == f"READY qepler {tensors}\n".encode("ascii"), ready)

    script = [
        ("PROMPT 7 15 3", "PROMPT", 3),
        ("STEP 9", "STEP", 4),
        ("MARK 1 4", "MARK", 4),
        ("EDIT 1 4 11 12", "EDIT", 6),
        ("EDITPUSH 1 4 21", "EDITPUSH", 5),
        ("MORE 22", "MORE", 6),
        ("CLEAR", "CLEAR", 0),
        ("FIRST 5 6", "FIRST", 2),
        ("PUSH 7 8", "PUSH", 4),
        ("MORE 9", "MORE", 5),
        ("STEP 10", "STEP", 6),
        ("MARK 2 6", "MARK", 6),
        ("EDIT 2 6 13", "EDIT", 7),
    ]
    for line, cmd, pos in script:
        want = scalar_ask(ref, line)
        got = s.send(line)
        assert_replies_bitwise(got, want, cmd, pos, vocab)

    s.write_raw(b"QUIT\n")
    rc, rest, err, log, launches, work = s.finish()
    ref.stdin.write(b"QUIT\n")
    ref.stdin.flush()
    ref.wait(30)
    insist(rc == 0 and rest == b"" and CLEAN in log, rc, rest, err, log[-400:])
    insist(work is not None and work[0] > 0 and work[1] > 0 and len(launches) == 4 * work[0], work, len(launches))

    row = progress.read(prog.read_bytes())
    insist(row["schema"] == "qmodel-progress-1" and row["exit"] == 0, row)
    insist(row["in_flight"] is None and row["stopped_in"] is None, row)
    insist(row["progress"]["planned"] == 0, row["progress"])
    insist(row["progress"]["projections"] == work[0] and row["progress"]["rows_compared"] == work[1], row["progress"], work)
    insist(row["progress"]["loaded"] == work[2] and row["progress"]["displaced"] == work[3], row["progress"], work)
    insist(row["phases"]["write"]["n"] >= len(script) + 1, row["phases"]["write"])

    # Clean EOF (no QUIT line) must also exit 0 with clean teardown.
    s_eof = ServeSession(["serve", *files])
    insist(s_eof.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    ref2 = scalar_serve(files)
    want_eof = scalar_ask(ref2, "PROMPT 7")
    got_eof = s_eof.send("PROMPT 7")
    assert_replies_bitwise(got_eof, want_eof, "PROMPT", 1, vocab)
    rc2, rest2, err2, log2, _, _ = s_eof.finish()
    ref2.stdin.write(b"QUIT\n")
    ref2.stdin.flush()
    ref2.wait(30)
    insist(rc2 == 0 and rest2 == b"" and CLEAN in log2, rc2, rest2, err2, log2[-400:])
    print(f"serve default: {len(script)} protocol ops + QUIT + clean EOF matched decode serve bitwise ({work[0]} projections, {work[1]} rows, {work[2]} loaded, {work[3]} displaced); progress ok")
    return work


def check_warm_bank_reuse(files, tensors):
    """After an initial PROMPT, CLEAR + same PROMPT must load zero additional matrices when the bank holds the model."""
    p_cold = Path("serve-cold.progress")
    s1 = ServeSession(["serve", *files], progress_path=p_cold)
    insist(s1.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    s1.send("PROMPT 7 15 3")
    s1.write_raw(b"QUIT\n")
    rc1, _, err1, log1, _, w1 = s1.finish()
    insist(rc1 == 0 and CLEAN in log1, rc1, err1)
    r1 = progress.read(p_cold.read_bytes())

    p_warm = Path("serve-warm.progress")
    s2 = ServeSession(["serve", *files], progress_path=p_warm)
    insist(s2.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    s2.send("PROMPT 7 15 3")
    insist(s2.send("CLEAR") == "CLEARED")
    s2.send("PROMPT 7 15 3")
    insist(s2.send("CLEAR") == "CLEARED")
    s2.send("PROMPT 7 15 3")
    s2.write_raw(b"QUIT\n")
    rc2, _, err2, log2, _, w2 = s2.finish()
    insist(rc2 == 0 and CLEAN in log2, rc2, err2)
    r2 = progress.read(p_warm.read_bytes())

    insist(w1[3] == 0 and w2[3] == 0, w1, w2)
    insist(w2[0] == 3 * w1[0], "expected 3x projections for 3 identical prompts", w1, w2)
    insist(w2[2] == w1[2], "warm replay reloaded already-resident matrices", w1, w2)
    insist(r2["progress"]["loaded"] == r1["progress"]["loaded"], r1["progress"], r2["progress"])
    # Check warm-bank reuse across repeated identical prompts with CLEAR, plus an extra STEP.
    p_warm_step = Path("serve-warm-step.progress")
    s3 = ServeSession(["serve", *files], progress_path=p_warm_step)
    insist(s3.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    s3.send("PROMPT 7 15 3")
    insist(s3.send("CLEAR") == "CLEARED")
    s3.send("PROMPT 7 15 3")
    s3.send("STEP 9")
    s3.write_raw(b"QUIT\n")
    rc3, _, err3, log3, _, w3 = s3.finish()
    insist(rc3 == 0 and CLEAN in log3 and w3[3] == 0, rc3, err3, w3)
    # Note: STEP 9 may route to previously unchosen experts, so loaded stays bounded and displaced stays 0.
    insist(w3[2] >= w1[2] and w3[0] > 2 * w1[0], w1, w3)
    print(f"serve warm bank: 1 prompt loaded {w1[2]} matrices ({w1[0]} proj); 3 prompts with CLEAR still loaded {w2[2]} matrices ({w2[0]} proj, 0 displaced); +STEP 9 loaded {w3[2]} ({w3[0]} proj, 0 displaced)")


def check_exact_modes(files, tensors, vocab=256):
    """Verify --exact alone, with --group-experts, and with --parallel-replay bitwise against decode compat."""
    runs = ["7,15,3", "9", "4"]
    want = compat_top(files, runs, vocab)
    # Also compute mark/edit exact expectation: [7, 15, 3, 9, 11]
    want_edit = compat_top(files, ["7,15,3,9", "11"], vocab)[1]

    modes = [
        ("exact", ["--exact"]),
        ("exact+group", ["--exact", "--group-experts"]),
        ("exact+parallel", ["--exact", "--parallel-replay"]),
    ]
    checked = 0
    for label, flags in modes:
        env = {"BLOOD_THREADS": "2"} if "--parallel-replay" in flags else None
        s = ServeSession([*flags, "serve", *files], env=env)
        insist(s.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
        r0 = s.send("PROMPT 7 15 3")
        assert_top_matches_compat(r0, "PROMPT", 3, vocab, want[0])
        r1 = s.send("STEP 9")
        assert_top_matches_compat(r1, "STEP", 4, vocab, want[1])
        r_mark = s.send("MARK 1 4")
        wire.reply(r_mark, "MARK", 4, vocab)
        r_edit = s.send("EDIT 1 4 11")
        assert_top_matches_compat(r_edit, "EDIT", 5, vocab, want_edit)
        r_clear = s.send("CLEAR")
        insist(r_clear == "CLEARED", r_clear)
        r_first = s.send("FIRST 7 15")
        wire.reply(r_first, "FIRST", 2, vocab)
        r_push = s.send("PUSH 3")
        wire.reply(r_push, "PUSH", 3, vocab)
        r_more = s.send("MORE 9")
        assert_top_matches_compat(r_more, "MORE", 4, vocab, want[1])
        r_step = s.send("STEP 4")
        assert_top_matches_compat(r_step, "STEP", 5, vocab, want[2])
        s.write_raw(b"QUIT\n")
        rc, rest, err, log, _, work = s.finish()
        insist(rc == 0 and rest == b"" and CLEAN in log, label, rc, err, log[-400:])
        checked += 5
        print(f"serve {label}: 5 scored replies matched decode compat bitwise ({work[0]} projections, {work[2]} loaded)")
    return checked


def run_forced_continuation(files, tensors, prompt, continuation, *, vocab=256, chunk=2, flags=()):
    """Time a fresh forced continuation (FIRST/PUSH/MORE + STEP) strictly between READY and QUIT."""
    if not prompt or not continuation:
        raise ValueError("expected non-empty prompt and continuation")
    s = ServeSession([*flags, "serve", *files])
    ready = s.read_line()
    if ready != f"READY qepler {tensors}\n".encode("ascii"):
        s.finish()
        raise RuntimeError(f"missing READY: {ready!r}")
    start = time.monotonic_ns()
    pieces = [prompt[i : i + chunk] for i in range(0, len(prompt), chunk)]
    if len(pieces) == 1:
        first_line = s.send("PROMPT " + " ".join(map(str, pieces[0])))
        tops = [wire.reply(first_line, "PROMPT", len(prompt), vocab)]
    else:
        for idx, piece in enumerate(pieces):
            is_first = idx == 0
            is_last = idx == len(pieces) - 1
            cmd = ("FIRST" if is_first else ("MORE" if is_last else "PUSH"))
            pos = sum(len(p) for p in pieces[: idx + 1])
            ans = s.send(f"{cmd} " + " ".join(map(str, piece)))
            parsed = wire.reply(ans, cmd, pos, vocab)
            if is_last:
                tops = [parsed]
    middle = time.monotonic_ns()
    pos = len(prompt)
    for tok in continuation:
        pos += 1
        ans = s.send(f"STEP {tok}")
        tops.append(wire.reply(ans, "STEP", pos, vocab))
    end = time.monotonic_ns()
    s.write_raw(b"QUIT\n")
    rc, rest, err, log, _, work = s.finish()
    if rc != 0 or rest != b"" or CLEAN not in log:
        raise RuntimeError(f"unclean forced continuation exit rc={rc} err={err!r}")
    if len(tops) != 1 + len(continuation) or any(t is None for t in tops):
        raise RuntimeError("incomplete forced continuation")
    return {
        "read": len(prompt),
        "write": len(continuation),
        "read_s": (middle - start) / 1e9,
        "write_s": (end - middle) / 1e9,
        "tops": tops,
        "work": work,
    }


def check_forced_continuation(files, tensors, vocab=256):
    prompt = [7, 15, 3, 9, 11]
    continuation = [4, 13, 2]
    ref = scalar_serve(files)
    want = [wire.reply(scalar_ask(ref, "PROMPT " + " ".join(map(str, prompt))), "PROMPT", len(prompt), vocab)]
    for i, tok in enumerate(continuation, 1):
        want.append(wire.reply(scalar_ask(ref, f"STEP {tok}"), "STEP", len(prompt) + i, vocab))
    ref.stdin.write(b"QUIT\n")
    ref.stdin.flush()
    ref.wait(30)

    res = run_forced_continuation(files, tensors, prompt, continuation, vocab=vocab, chunk=2)
    insist(res["tops"] == want, "forced continuation mismatch", res["tops"], want)
    insist(res["read"] == 5 and res["write"] == 3, res)
    insist(res["read_s"] > 0 and res["write_s"] > 0, res)
    print(f"serve forced: read={res['read']} ({res['read_s']:.3f}s) write={res['write']} ({res['write_s']:.3f}s) matched scalar bitwise ({res['work'][0]} proj)")

    # Also verify run_forced_continuation rejects empty prompt/continuation before opening driver.
    for p, c in (([], [1]), ([1], [])):
        try:
            run_forced_continuation(files, tensors, p, c, vocab=vocab)
            raise AssertionError(("expected ValueError", p, c))
        except ValueError:
            pass
    # Corrupted forced step must fail cleanly without emitting a reply.
    bad_s = ServeSession(["serve", *files])
    insist(bad_s.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    bad_s.send("FIRST 7 15")
    bad_s.write_raw(b"STEP 99999\n")
    insist(bad_s.read_line() == b"", "corrupted forced step emitted a reply")
    rc, _, err, _, _, _ = bad_s.finish()
    insist(rc in (1, 3), rc, err)


def check_faults(files, tensors):
    # Reuse revoke.so built by verify.py (or compile it if run standalone).
    revoke_so = Path("revoke.so").resolve()
    if not revoke_so.exists():
        from verify import REVOKE
        Path("revoke.c").write_text(REVOKE)
        subprocess.run(["clang", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "revoke.c", "-o", str(revoke_so), "-ldl"], check=True)
    revoke_env = {"LD_PRELOAD": str(revoke_so)}

    # 1. Expired lease before READY: NO READY line emitted, non-zero exit.
    expired = Guard(pace=100, until=lambda: True)
    expired.page[:8] = struct.pack("<II", 100, (time.monotonic_ns() // 1_000_000 - 1000) & 0xFFFFFFFF)
    s_exp = ServeSession(["serve", *files], guard=expired)
    first = s_exp.read_line()
    rc, rest, err, log, _, _ = s_exp.finish()
    insist(first == b"" and rest == b"" and rc in (1, 3), first, rest, rc, err)
    insist(CLEAN in log and b"LeaseExpired" in err, err, log[-300:])

    # 2. Lease revoked deterministically mid-PROMPT (at cuCtxSetCurrent #40): NO reply emitted, exit 1 or 3.
    s_lp = ServeSession(
        ["serve", *files],
        log="serve-lease-prompt.log",
        env={**revoke_env, "REVOKE": "after cuCtxSetCurrent 40 0 0"},
    )
    insist(s_lp.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    s_lp.write_raw(b"PROMPT 7 15 3\n")
    reply_lp = s_lp.read_line()
    rc_lp, rest_lp, err_lp, _, _, _ = s_lp.finish()
    insist(reply_lp == b"" and rest_lp == b"" and rc_lp in (1, 3), reply_lp, rest_lp, rc_lp, err_lp)
    insist(b"revoked after cuCtxSetCurrent 40" in err_lp and b"LeaseExpired" in err_lp, err_lp)

    # Measure baseline call counts for PROMPT 7 then STEP 9.
    s_base = ServeSession(["serve", *files])
    insist(s_base.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    s_base.send("PROMPT 7")
    base_after_prompt = s_base.log.read_text()
    prompt_launches = len(LAUNCH.findall(base_after_prompt))
    prompt_ctx = len(re.findall(r"^cuCtxSetCurrent\b", base_after_prompt, re.M))
    s_base.send("STEP 9")
    full_base_log = s_base.log.read_text()
    all_launches = [(int(m[1]), int(m[2]), m[3]) for m in LAUNCH.finditer(full_base_log)]
    s_base.write_raw(b"QUIT\n")
    rc_b, _, _, _, _, _ = s_base.finish()
    insist(rc_b == 0, rc_b)

    # 3. Lease revoked deterministically mid-STEP after a valid PROMPT succeeded: NO reply emitted for STEP.
    step_ctx = prompt_ctx + 20
    s_ls = ServeSession(
        ["serve", *files],
        log="serve-lease-step.log",
        env={**revoke_env, "REVOKE": f"after cuCtxSetCurrent {step_ctx} 0 0"},
    )
    insist(s_ls.read_line() == f"READY qepler {tensors}\n".encode("ascii"))
    ok_prompt = s_ls.send("PROMPT 7")
    wire.reply(ok_prompt, "PROMPT", 1, 256)
    s_ls.write_raw(b"STEP 9\n")
    reply_ls = s_ls.read_line()
    rc_ls, rest_ls, err_ls, _, _, _ = s_ls.finish()
    insist(reply_ls == b"" and rest_ls == b"" and rc_ls in (1, 3), reply_ls, rest_ls, rc_ls, err_ls)
    insist(f"revoked after cuCtxSetCurrent {step_ctx}".encode("ascii") in err_ls and b"LeaseExpired" in err_ls, err_ls)

    # 4. Corrupted GPU word (FAKE_CUDA_FLIP) mid-session on both die 0 and die 1: PROMPT succeeds, STEP gets flipped -> NO reply, exit 1.
    for die in (0, 1):
        step_proj = next(num for num, d, fn in all_launches[prompt_launches:] if d == die and fn != "fitq_input")
        s_flip = ServeSession(["serve", *files], env={"FAKE_CUDA_FLIP": f"{step_proj} 0 0"})
        insist(s_flip.read_line() == f"READY qepler {tensors}\n".encode("ascii"), die)
        ok_p2 = s_flip.send("PROMPT 7")
        wire.reply(ok_p2, "PROMPT", 1, 256)
        s_flip.write_raw(b"STEP 9\n")
        reply_flip = s_flip.read_line()
        rc_flip, rest_flip, err_flip, log_flip, _, _ = s_flip.finish()
        insist(reply_flip == b"" and rest_flip == b"" and rc_flip == 1, die, reply_flip, rest_flip, rc_flip, err_flip)
        insist(b"Mismatch" in err_flip and "flipped bit" in log_flip, die, err_flip)

    # 5. Malformed command, overlong line, invalid UTF-8, partial trailing EOF -> NO reply, exit 1.
    bad_inputs = [
        ("unknown op", b"BOGUS 1\n"),
        ("bad mark", b"EDIT 99 1 2\n"),
        ("overlong", b"PROMPT " + b"1 " * ((MOST_LINE // 2) + 10) + b"\n"),
        ("bad utf8", b"PROMPT \xff\xfe\n"),
        ("partial eof", b"PROMPT 7"),
    ]
    for label, payload in bad_inputs:
        s_bad = ServeSession(["serve", *files])
        insist(s_bad.read_line() == f"READY qepler {tensors}\n".encode("ascii"), label)
        s_bad.write_raw(payload)
        if label == "partial eof":
            s_bad.close_stdin()
        reply_bad = s_bad.read_line()
        rc_bad, rest_bad, err_bad, log_bad, _, _ = s_bad.finish()
        insist(reply_bad == b"" and rest_bad == b"" and rc_bad == 1, label, reply_bad, rest_bad, rc_bad, err_bad)
        insist(CLEAN in log_bad, label, log_bad[-300:])

    # 6. Idle client after READY and partial-line client (no '\n', stdin stays open) must retire promptly
    #    after the lease expires (revoked strictly AFTER READY so startup time cannot race the lease).
    for label, partial in (("idle", b""), ("partial", b"PROMPT 7")):
        g_wait = Guard()
        s_wait = ServeSession(["serve", *files], guard=g_wait, log=f"serve-{label}.log")
        insist(s_wait.read_line(timeout=10.0) == f"READY qepler {tensors}\n".encode("ascii"), label)
        if partial:
            s_wait.write_raw(partial)
        # Stop guard renewals strictly AFTER READY/partial-write and measure retirement from expiry.
        g_wait.stop.set()
        g_wait.thread.join()
        t_stopped = time.monotonic()
        extra = s_wait.read_line(timeout=3.0)
        elapsed = time.monotonic() - t_stopped
        rc_w, rest_w, err_w, log_w, _, _ = s_wait.finish(timeout=5.0)
        insist(extra == b"" and rest_w == b"" and rc_w in (1, 3), label, extra, rest_w, rc_w, err_w)
        insist(0.30 <= elapsed < 1.0 and CLEAN in log_w and b"LeaseExpired" in err_w, label, elapsed, err_w, log_w[-300:])

    print("serve faults: expired-before-READY, mid-PROMPT revoke, mid-STEP revoke, mid-session GPU flips (die 0 & 1), idle & partial-line lease expiry, and 5 malformed/overlong/UTF-8/EOF drills all withheld replies and exited cleanly")


def main():
    started = time.monotonic()
    mixed = [Path("mixed/config.json"), Path("mixed/index"), Path("mixed")]
    tensors = len(mixed[1].read_text().splitlines()) - 1
    check_admission(mixed)
    check_protocol_and_default_parity(mixed, tensors)
    check_warm_bank_reuse(mixed, tensors)
    check_exact_modes(mixed, tensors)
    check_forced_continuation(mixed, tensors)
    check_faults(mixed, tensors)
    print(f"ok serve: all checks passed in {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
