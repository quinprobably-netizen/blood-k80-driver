"""Replay only the worker and sensor contract. GC owns request policy and the lease."""
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import time


def load():
    source = Path("gc")
    fixture = json.loads((source / "vectors.json").read_bytes())
    if fixture["format"] != 1 or fixture["target_w"] != [90, 103]:
        raise ValueError("wrong GC fixture format or targets")
    for file in ("v4.py", "base_guard.py", "sensors.py", "pace2.py"):
        if hashlib.sha256((source / file).read_bytes()).hexdigest() != fixture["sources"][file]:
            raise ValueError(f"{file} no longer matches the reviewed lease fixtures")
    return [(c["id"], op) for c in fixture["cases"] if c["scope"] != "quirk" for op in c["ops"]]


def check_reader(ops, fd, driver, image, start, report):
    clock = (str(Path("tmp/clock.so").resolve()), "/clock.so")
    env = {"NANO_GUARD_FD": str(fd), "LD_PRELOAD": "/clock.so"}
    counts = collections.Counter()
    errors = []
    for case, op in ops:
        if op["op"] == "phase":
            os.pwrite(fd, struct.pack("<II", *op["page"]), 0)
            env["K80_TEST_NOW_NS"] = str(op["now"])
            r = start(str(Path("tmp/locked").resolve()), "fake-nvml-lock", ["phase", str(fd), op["tag"]],
                      env, [clock], pass_fds=(fd,))
            good = r.returncode == 0 and not r.stderr and os.pread(fd, 128, 0) == bytes.fromhex(op["bytes"])
            report(good, f"GC watchdog phase, {len(op['tag'])} input bytes, exit {r.returncode} {r.stderr.strip()}")
            counts["phase"] += 1
        elif op["op"] == "read" or case == "store-order":
            # Also check both words a reader can see during the Python writer's two stores.
            pages = op.get("stores", [op["page"]])
            for pace, stamp in pages:
                pair = struct.pack("<II", pace, stamp)
                os.pwrite(fd, pair, 0)
                env["K80_TEST_NOW_NS"] = str(op["now"])
                r = start(driver, "fake-cuda", ["lease-page", "/fitq.cubin", str(fd)], env,
                          [clock, (image, "/fitq.cubin")], pass_fds=(fd,))
                if op.get("ok", True):
                    good = r.returncode == 0 and not r.stderr and r.stdout == f"lease ok pace={op.get('pace', pace)}\n"
                    counts["store" if case == "store-order" else "accepted"] += 1
                else:
                    good = r.returncode == 3 and not r.stdout and "LeaseExpired" in r.stderr
                    counts["refused"] += 1
                if not good or os.pread(fd, 8, 0) != pair:
                    errors.append((case, pace, stamp, op["now"], r.returncode, r.stdout, r.stderr))
    report(not errors and counts == {"accepted": 23, "refused": 21, "store": 2, "phase": 2},
           f"GC lease replay {dict(counts)}, differences {errors}")


def check_samples(ops, fd, supervisor, host, binds, start, report):
    # Use the real 10 Hz scheduler. Group by clocks since the fake trace varies temperature and power.
    # The four stale arrivals belong to v4.Paced. Their physical readings are still valid.
    groups = collections.defaultdict(list)
    for case, op in ops:
        if op["op"] == "sample":
            a, b = op["rows"]
            breach = op.get("fault") in ("limit", "card", "board")
            groups[(case if breach else "", *a[3:5], *b[3:5])].append([a, b])
    count = stopped = 0
    for (fault, g0, m0, g1, m1), rows in groups.items():
        trace = Path("tmp/sensor-trace").resolve()
        trace.write_text("".join(f"{a[0]} {a[1]} {b[0]} {b[1]}\n" for a, b in rows))
        pair = struct.pack("<II", 47, 346893054)
        os.pwrite(fd, pair, 0)
        env = {"NANO_GUARD_FD": str(fd), "FAKE_NVML_TRACE": "/trace",
               "FAKE_NVML_SET": f"0.gr={g0},0.mem={m0},1.gr={g1},1.mem={m1}"}
        before = time.monotonic_ns()
        r = start(supervisor, "fake-nvml", ["sense", str(2 + len(rows) // 10), *host], env,
                  [*binds, (str(trace), "/trace")], pass_fds=(fd,))
        after = time.monotonic_ns()
        samples = r.stdout.splitlines()
        stamps = [int("".join(re.match(r"^\[(\d+)\.(\d{9}),", s).groups())) for s in samples]
        wire = [json.loads(line)[1] for line in samples]
        matches = not wire if fault else wire[:len(rows)] == rows and all(extra == rows[-1] for extra in wire[len(rows):])
        timed = all(before <= t <= after for t in stamps) and all(b > a for a, b in zip(stamps, stamps[1:]))
        status = (r.returncode == 3 and "breach" in r.stderr if fault
                  else r.returncode == 0 and not r.stderr)
        report(matches and timed and status and os.pread(fd, 8, 0) == pair,
               f"GC sensor rows {fault or str(g0) + ' MHz'}, {len(rows)} expected, {len(samples)} emitted, "
               f"exit {r.returncode} {r.stderr.strip()}")
        count += len(rows)
        stopped += bool(fault)
    report((count, stopped) == (155, 7), f"GC sensor replay {count} samples, {stopped} injected sensor breaches")


def replay(driver, image, supervisor, host, binds, start, report):
    ops = load()
    with os.fdopen(os.memfd_create("offline-gc-wire"), "rb+") as shared:
        shared.truncate(4096)
        check_reader(ops, shared.fileno(), driver, image, start, report)
        check_samples(ops, shared.fileno(), supervisor, host, binds, start, report)
