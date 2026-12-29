"""The lease page of NANO_GUARD_FD, as in cuda/launch.c and sense/nvml/nvml_shim.c.

4096 bytes of shared memory. At 0 one aligned 64-bit word: the pace in the low half (1 to 100, 0 is a revoked lease), and
CLOCK_MONOTONIC in milliseconds modulo 2^32 in the high half. At 64 the time and the name of what the supervisor began last.
The supervisor writes it. The guard only ever revokes. The worker gets a descriptor that can't be written.
"""
import ctypes
import fcntl
import mmap
import os
import struct
import time
from dataclasses import dataclass

BYTES = 4096
MOST_AGE_MS = 480
# From linux/fcntl.h. The module fcntl has them only if Python was built against a newer glibc, and uv's wasn't.
F_ADD_SEALS, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_GROW = 1024 + 9, 1, 2, 4


def now_ms():
    return time.monotonic_ns() // 1_000_000 & 0xFFFFFFFF


@dataclass(frozen=True)
class Reading:
    pace: int
    age_ms: int

    def problem(self):
        if self.pace == 0:
            return "the supervisor has revoked the lease or never gave one"
        if self.pace > 100:
            return f"the lease has a pace of {self.pace}"
        if self.age_ms >= MOST_AGE_MS:
            return f"the lease is {self.age_ms} ms old, and {MOST_AGE_MS} is too old"
        return None


class Page:
    def __init__(self):
        self.fd = os.memfd_create("k80-lease", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        os.ftruncate(self.fd, BYTES)
        # A supervisor that shortens the file would otherwise kill whoever reads the page next.
        fcntl.fcntl(self.fd, F_ADD_SEALS, F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)
        self.map = mmap.mmap(self.fd, BYTES)
        # One 8-byte load or store on x86-64. struct with a byte order goes byte by byte.
        self.word = ctypes.c_uint64.from_buffer(self.map)
        self.readable = os.open(f"/proc/self/fd/{self.fd}", os.O_RDONLY | os.O_CLOEXEC)

    def read(self):
        word = self.word.value
        return Reading(word & 0xFFFFFFFF, (now_ms() - (word >> 32)) & 0xFFFFFFFF)

    def revoke(self):
        self.word.value = now_ms() << 32

    def phase(self):
        """What the supervisor was doing. A stale lease comes from an operation that hangs, and this names it."""
        began, tag = struct.unpack_from("<d56s", self.map, 64)
        text = tag.split(b"\0")[0].decode("ascii", "replace")
        return f"{text}, {time.monotonic() - began:.3f} s ago" if text else ""
