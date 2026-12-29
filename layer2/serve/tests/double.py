#!/usr/bin/python3 -IB
"""Takes the place of a supervisor in the tests: double.py ORDERS

It reads no sensor and says so. Its source is `synthetic`, which the guard accepts only for a worker that has no card. ORDERS is a
JSON file for the start. A word in ORDERS.now changes what it does while it runs.
"""
import ctypes
import json
import mmap
import os
import select
import struct
import sys
import time
from pathlib import Path

orders = json.loads(Path(sys.argv[1]).read_text())
live = Path(sys.argv[1] + ".now")
page = mmap.mmap(int(os.environ["NANO_GUARD_FD"]), 4096)
word = ctypes.c_uint64.from_buffer(page)
held = 0


def breach(why):
    write(0)
    sys.stderr.write(f"breach: {why}\n")
    sys.stderr.flush()
    os._exit(3)


def write(pace, ahead=0):
    global held
    if word.value != held:
        sys.stderr.write("breach: somebody else wrote the lease\n")
        sys.stderr.flush()
        os._exit(3)
    held = (time.monotonic_ns() // 1_000_000 + ahead & 0xFFFFFFFF) << 32 | pace
    word.value = held


hello = {"schema": "k80-native-supervisor/1", "source": "synthetic", "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
         "board": ["0000:03:00.0", "0000:04:00.0"],
         "covers": ["temperature", "power", "ecc", "retired_pages", "pcie_errors", "kernel_log"], "stale_ms": 450, **orders.get("hello", {})}
hello = {k: v for k, v in hello.items() if v is not None}
if "say" in orders:
    print(orders["say"], flush=True)
elif not orders.get("mute"):
    print("WATCHING " + json.dumps(hello), flush=True)

began, pace, chattered = time.monotonic(), orders.get("pace", 100), False
while True:
    now = live.read_text().strip() if live.exists() else orders.get("now", "")
    struct.pack_into("<d56s", page, 64, time.monotonic(), b"0-Temperature")
    warm = time.monotonic() - began >= orders.get("warm", 0.05)
    if now.startswith("pace "):
        pace = int(now[5:])
    if now.startswith("breach"):
        breach(now[7:] or "die 1 reads 71 degrees")
    elif now == "gone":
        os._exit(0)
    elif now == "chatter" and not chattered:
        chattered = True
        print("all is well", flush=True)
    elif now == "shut" and not chattered:
        chattered = True
        os.close(1)
    if now != "freeze":
        write(0 if now == "revoke" or not warm else 101 if now == "wild" else pace, 60000 if now == "future" else 0)
    if select.select([0], [], [], 0.01)[0] and not os.read(0, 4096):
        end = orders.get("end", "revoke")
        if end == "never":
            time.sleep(3600)
        if end == "keep":
            os._exit(0)
        write(0)
        sys.exit(int(end) if end.isdigit() else 0)
