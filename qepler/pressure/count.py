"""Runs a command on one processor and counts what it does in user mode: cycles, instructions and integer divisions.

usage: count.py OUT CPU COMMAND [ARGUMENT]...      writes the counts to OUT as JSON and exits like the command

The division counters are those of AMD's family 17h and later: PMCx0D4 operations and PMCx0D3 busy cycles of the divider.
Elsewhere they are left out. Needs /proc/sys/kernel/perf_event_paranoid at 2 or lower.
"""
import ctypes
import json
import os
import struct
import sys
import time

HARDWARE, RAW = 0, 4
EVENTS = {"cycles": (HARDWARE, 0), "instructions": (HARDWARE, 1)}
AMD = {"divisions": (RAW, 0xD4), "divider_busy": (RAW, 0xD3)}
OPEN = 298  # perf_event_open on x86-64
DISABLED, INHERIT, NO_KERNEL, NO_HYPERVISOR, ON_EXEC = 1, 1 << 1, 1 << 5, 1 << 6, 1 << 12


def counter(pid, kind, config):
    # struct perf_event_attr, its first published size. read_format 3 adds the time enabled and the time running.
    attributes = struct.pack("<IIQQQQQIIQ", kind, 64, config, 0, 0, 3,
                             DISABLED | INHERIT | NO_KERNEL | NO_HYPERVISOR | ON_EXEC, 0, 0, 0)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(OPEN, ctypes.create_string_buffer(attributes, 64), pid, -1, -1, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "perf_event_open")
    return fd


def main():
    out, cpu, command = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    os.sched_setaffinity(0, {cpu})
    go, told = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(told)
        if os.read(go, 1) != b"x":
            os._exit(98)
        os.execvp(command[0], command)
    os.close(go)
    events = dict(EVENTS)
    if "AuthenticAMD" in open("/proc/cpuinfo").read(4096):
        events.update(AMD)
    fds = {name: counter(pid, *event) for name, event in events.items()}
    began = time.monotonic()
    os.write(told, b"x")
    _, status, usage = os.wait4(pid, 0)
    row = dict(seconds=time.monotonic() - began, user=usage.ru_utime, major_faults=usage.ru_majflt)
    for name, fd in fds.items():
        value, enabled, running = struct.unpack("<QQQ", os.read(fd, 24))
        if running != enabled:
            raise RuntimeError(f"{name} shared its counter with something else")
        row[name] = value
    with open(out, "w") as f:
        json.dump(row, f)
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())
