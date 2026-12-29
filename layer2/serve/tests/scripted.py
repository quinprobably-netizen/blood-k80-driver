#!/usr/bin/python3 -IB
"""Takes the place of the worker: the same protocol, no model. What it answers and how it fails is in a JSON file beside it.

It keeps its tokens and one mark like the real one, and answers ERROR to a line that the real one would refuse. Only the sizes of the vocabulary
and of the context it doesn't know, and it takes what is beyond them. The guard should have stopped all of these, and nothing here relies on that.
In the log, `fed` is all that it has after an operation, `tokens` only how many of them were new, and `mark` the number and the position on the
line. `trouble` in the JSON file goes by the number of an operation, from 0 and with MARK counted, or by a command, and then it is for each of
that kind.
"""
import fcntl
import json
import mmap
import os
import re
import struct
import sys
import termios
import time
from pathlib import Path

orders = json.loads(Path(__file__).with_suffix(".json").read_text())
log = open(orders["log"], "a", buffering=1)


def note(event, **more):
    log.write(json.dumps({"event": event, "at": time.monotonic(), **more}) + "\n")


def say(text):
    os.write(1, text.encode())


fd = int(os.environ["NANO_GUARD_FD"])
page = mmap.mmap(fd, 4096, prot=mmap.PROT_READ)
pace, stamp = struct.unpack_from("<II", page, 0)
try:
    mmap.mmap(fd, 4096)
    writable = True
except PermissionError:
    writable = False
note("start", pid=os.getpid(), argv=sys.argv[1:], environment=dict(os.environ), pace=pace, writable=writable, cwd=os.getcwd(),
     age=(time.monotonic_ns() // 1_000_000 - stamp) & 0xFFFFFFFF, files=sorted({os.readlink(f"/proc/self/fd/{f}") for f in range(3, 100) if os.path.lexists(f"/proc/self/fd/{f}")}))
if "stuck" in orders:  # in place of a worker in the kernel, where no signal reaches it: this has all that the worker has, and outlives it
    helper = os.fork()
    if helper == 0:
        os.setsid()
        os.closerange(0, 3)
        end = time.monotonic() + orders["stuck"]
        while time.monotonic() < end and struct.unpack_from("<I", page, 0)[0] != 0:
            time.sleep(0.005)
        note("revoked", age=(time.monotonic_ns() // 1_000_000 - struct.unpack_from("<I", page, 4)[0]) & 0xFFFFFFFF)
        time.sleep(max(0, end - time.monotonic()))
        os._exit(0)
    note("stuck", pid=helper)
if "early" in orders:
    sys.stderr.write("fitq: scripted end\n")
    sys.exit(orders["early"])
time.sleep(orders.get("load", 0))
say(orders["ready"] + "\n")
if orders.get("unasked"):
    time.sleep(0.2)
    say("TOP of the morning\n")

fed, mark, newest = [], None, 0  # its tokens, the mark that it can go back to, and the highest number that one has had


def numbers(words):
    """None if one of them is no number that fits into 32 bits."""
    return [int(w) for w in words] if all(re.fullmatch("[0-9]{1,10}", w) and int(w) < 1 << 32 for w in words) else None


def take(command, words):
    """What a real worker does to its tokens and its mark. False if it would refuse the line, and then nothing has changed."""
    global fed, mark, newest
    row = numbers(words)
    if not row:
        return False
    if command == "MARK":
        if len(row) != 2 or row[0] <= newest or row[1] != len(fed) or not fed:
            return False
        mark, newest = row, row[0]
    elif command in ("EDIT", "EDITPUSH"):
        if len(row) < 3 or row[:2] != mark:
            return False
        fed = fed[:mark[1]] + row[2:]
    elif command in ("PROMPT", "FIRST"):
        fed, mark = row, None  # the number of the mark stays taken
    elif command in ("PUSH", "MORE", "STEP"):
        fed = fed + row
    else:
        return False
    return True


count = given = 0
for line in sys.stdin:
    command, *words = line.split()
    if command == "QUIT":
        note("quit")
        end = orders.get("quit", "")
        if end == "hang":
            time.sleep(3600)
        if end == "chatter":
            say("goodbye\n")
        if end == "noisy":
            os.write(2, b"fitq: a long story\n" * 20000)
        if end.startswith("shut "):
            os.close(1)
        if end.startswith(("slow ", "shut ")):
            time.sleep(float(end[5:]))
        note("end", pace=struct.unpack_from("<I", page, 0)[0])
        sys.exit(int(end) if end.isdigit() else 0)
    asked = words[:2] if command in ("MARK", "EDIT", "EDITPUSH") else None
    right = take(command, words)
    note("operation", command=command, tokens=len(words) - len(asked or ()), mark=numbers(asked or ()) or asked, fed=fed)
    troubles = orders.get("trouble", {})
    trouble = troubles.get(str(count), troubles.get(command, ""))
    count += 1
    if not right:
        say("ERROR a real worker refuses this line\n")
        continue
    if trouble.startswith("late "):
        time.sleep(float(trouble[5:]))
    elif trouble == "silent":
        time.sleep(3600)
    elif trouble == "shut":
        os.close(1)
        time.sleep(3600)
    elif trouble.startswith("noisy "):
        os.write(2, b"fitq: a long story\n" * (int(trouble[6:]) // 19))
        time.sleep(3600)
    elif trouble == "error":
        say("ERROR projection Lost in layer 3, stage 1\n")
        continue
    elif trouble.startswith("exit "):
        sys.stderr.write("fitq: stopped Launch(Fault)\n")
        sys.stderr.flush()
        os._exit(int(trouble[5:]))
    elif trouble == "garbage":
        os.write(1, b"\xff\xfe\n")
        continue
    text = f"OK {len(fed) + (trouble == 'position')} 0.001"
    if command in ("PROMPT", "MORE", "STEP", "EDIT"):
        script = orders["tokens"]
        best = script[given % len(script)]
        given += 1
        top = list(orders.get("top") or [best] + [t for t in range(200, 240) if t != best][:19])
        if trouble == "twice":
            top[7] = top[8]
        scores = [str(9.5 - n / 4) for n in range(20)]
        if trouble == "nan":
            scores[3] = "NaN"
        if trouble == "order":
            scores[3] = "10.0"
        text = f"TOP {len(fed) + (trouble == 'position')} 0.001 0.5 0 " + " ".join(f"{t} {s}" for t, s in zip(top, scores))
    if trouble == "half":
        say(text[:len(text) // 2])
        os._exit(0)
    say(text + ("\n" + text if trouble == "double" else "") + "\n")
    if trouble == "after":
        os._exit(1)
    if trouble == "deaf":
        os.close(0)
        time.sleep(3600)
    if trouble == "blind":  # sees that there is more, says the same again and never reads it
        seen = 0
        while True:
            there, = struct.unpack("i", fcntl.ioctl(0, termios.FIONREAD, bytes(4)))
            if there > seen:
                seen = there
                say(text + "\n")
            time.sleep(0.0002)
note("eof")
