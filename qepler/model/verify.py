"""Offline checks of qmodel at its command line. Runs in box.sh, in the folder that check.sh prepares.

The binary is the real one. Its libcuda.so.1 is the emulator of qepler/emulate, which runs the kernels from the bytes that
the binary loads. Nothing here has been near a graphics card.
"""
import collections
import hashlib
import json
import math
import mmap
import os
import random
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import oracle

PIN = "d69e05f92a48e4ade1376504d29bcb96ed1c308b577a4b018214fb02b7b8f2d5"
COMPAT_PIN = "7f9d5f9f939a4f18bcac106b414783755603322f46f648df198abdbbdd946206"
CLEAN = "context=0 module=0 memory=0 host_memory=0 streams=0 events=0"
WORDS = [12, 14, 16, 20, 32, 36, 40, 44, 48]
NAMES = ["fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"]
UNITS = ["0.150325134", "0.161062643", "0.125244856", "0.130254656", "0.120198838", "0.12347699", "0.0330174901",
         "0.0385400467", "0.0354977548"]
LAUNCH = re.compile(r"^\s*blood launch=(\d+) die=(\d) func=(\w+) grid=(\d+) code=(\w+) instructions=(\d+) stored=(\d+) output=(\w+)", re.M)
ENVIRONMENT = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_AUTO_BOOST": "0"}

# Loaded in front of the driver, it ends the lease at an exact call. It asks the guard's thread for the page and waits for the
# answer, so nothing renews the page afterwards and no test depends on timing. It can also make unmapping the page fail.
#   REVOKE = "before|after FUNCTION COUNT PACE AGE"    FAIL_UNMAP = 1
REVOKE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int guard = -1, count, seen, fails;
static char when[8], name[64];
static unsigned pace, age;
static void *watched;

__attribute__((constructor)) static void start(void) {
    const char *plan = getenv("REVOKE"), *fd = getenv("NANO_GUARD_FD");
    if (fd) guard = atoi(fd);
    fails = getenv("FAIL_UNMAP") != NULL;
    if (plan && sscanf(plan, "%7s %63s %d %u %u", when, name, &count, &pace, &age) != 5) _exit(97);
}

static uint32_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint32_t)((uint64_t)t.tv_sec * 1000 + (uint64_t)t.tv_nsec / 1000000);
}

static void end_lease(void) {
    void *at = (void *)syscall(SYS_mmap, 0L, 4096L, (long)(PROT_READ | PROT_WRITE), (long)MAP_SHARED, (long)guard, 0L);
    if (at == MAP_FAILED) _exit(96);
    _Atomic uint32_t *word = at;
    atomic_store(word + 16, 1);
    for (int i = 0; !atomic_load(word + 17); ++i) {
        if (i == 10000) _exit(95);
        usleep(1000);
    }
    atomic_store((_Atomic uint64_t *)at, (uint64_t)(now() - age) << 32 | pace);
    dprintf(2, "revoked %s %s %d\n", when, name, count);
}

static int through(const char *function, uint64_t argument) {
    int (*next)(uint64_t) = (int (*)(uint64_t))dlsym(RTLD_NEXT, function);
    int here = !strcmp(function, name) && ++seen == count;
    if (here && *when == 'b') end_lease();
    int code = next(argument);
    if (here && *when == 'a') end_lease();
    return code;
}

#define WRAP(function) int function(uint64_t a) { return through(#function, a); }
WRAP(cuCtxSetCurrent) WRAP(cuEventDestroy_v2) WRAP(cuStreamDestroy_v2) WRAP(cuMemFreeHost) WRAP(cuMemFree_v2) WRAP(cuModuleUnload)
WRAP(cuCtxDestroy_v2)

void *mmap(void *at, size_t bytes, int access, int flags, int fd, off_t from) {
    void *got = (void *)syscall(SYS_mmap, at, bytes, (long)access, (long)flags, (long)fd, (long)from);
    if (fd >= 0 && fd == guard && got != MAP_FAILED) watched = got;
    return got;
}
int munmap(void *at, size_t bytes) {
    if (fails && at && at == watched) { dprintf(2, "refused to unmap\n"); errno = EINVAL; return -1; }
    return (int)syscall(SYS_munmap, at, bytes);
}
"""
WRAPPED = set(re.findall(r"WRAP\((cu\w+)\)", REVOKE))

Run = collections.namedtuple("Run", "code out err log launches work")
Launch = collections.namedtuple("Launch", "number die func grid code instructions stored output")


def insist(ok, *why):
    if not ok:
        raise AssertionError(why)


class Guard:
    """The page of the guard: a pace and the time it was written, renewed while `alive`."""

    def __init__(self, pace=100, until=None):
        self.fd = os.memfd_create("guard")
        os.ftruncate(self.fd, 4096)
        self.page = mmap.mmap(self.fd, 4096)
        self.pace, self.until = pace, until
        self.stop = threading.Event()
        self.renew()
        self.thread = threading.Thread(target=self.keep, daemon=True)
        self.thread.start()

    def renew(self):
        self.page[:8] = struct.pack("<II", self.pace, time.monotonic_ns() // 1_000_000 & 0xffffffff)

    def keep(self):
        while not self.stop.wait(0.05):
            if self.page[64]:  # REVOKE wants the page for itself
                self.page[68] = 1
                return
            if self.until is not None and self.until():
                return
            self.renew()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.page.close()
        os.close(self.fd)


def card(*args, data=b"", want=0, env=None, guard=None, timeout=120, prefix=()):
    """One run of the binary. Whatever happens, only exit 0 may have output and only a clean teardown may have exit 0."""
    log = Path("calls.log")
    log.unlink(missing_ok=True)
    guard = guard or Guard()
    try:
        r = subprocess.run([*prefix, "./qmodel-run", *map(str, args)], input=data, capture_output=True, timeout=timeout, pass_fds=(guard.fd,),
                           env={**os.environ, **ENVIRONMENT, "NANO_GUARD_FD": str(guard.fd), "LD_LIBRARY_PATH": "emulate",
                                "FAKE_CUDA_LOG": str(log), **(env or {})})
    finally:
        guard.close()
    text = log.read_text()
    launches = [Launch(int(m[1]), int(m[2]), m[3], int(m[4]), m[5], int(m[6]), int(m[7]), m[8]) for m in LAUNCH.finditer(text)]
    work = re.search(rb"(\d+) projections, (\d+) rows compared, (\d+) matrices loaded, (\d+) displaced", r.stderr)
    out = Run(r.returncode, r.stdout, r.stderr, text, launches, tuple(map(int, work.groups())) if work else None)
    insist(r.returncode == want, args, env, r.returncode, r.stderr, text[-1500:])
    insist((want == 0) == bool(r.stdout), "output of a run that did not end well, or none of one that did", args, env, len(r.stdout))
    if want == 0:
        insist(CLEAN in text, "left something behind", text[-500:])
    if want == 2:
        insist(calls(text) == 0, "called the driver before refusing", text)
    return out


def calls(log):
    found = re.search(r"^exit calls=(\d+)", log, re.M)
    insist(found, log)
    return int(found[1])


def scalar(*args, data=b""):
    r = subprocess.run(["./scalar", *map(str, args)], input=data, capture_output=True, timeout=300)
    insist(r.returncode == 0, args, r.stderr)
    return r.stdout


def model(name, seed, formats=WORDS, **changes):
    root = Path(name)
    root.mkdir()
    scalar("fixture", root, seed, *formats)
    if changes:
        config = json.loads((root / "config.json").read_text())
        config["text_config"].update(changes)
        (root / "config.json").write_text(json.dumps(config))
    return [root / "config.json", root / "index", root]


def image(*, exact=False):
    args = ["--exact", "cubin"] if exact else ["cubin"]
    pin = COMPAT_PIN if exact else PIN
    cubin = Path("emulate/fitq37-compat.cubin" if exact else "emulate/fitq37.cubin")
    prefix = "fitq_compat" if exact else "fitq"
    r = subprocess.run(["./qmodel-run", *args], capture_output=True, env={**os.environ, "LD_LIBRARY_PATH": "emulate"})
    insist(r.returncode == 0 and hashlib.sha256(r.stdout).hexdigest() == pin, r.returncode, r.stderr)
    insist(r.stdout == cubin.read_bytes(), "another image than the emulator was built for")
    codes = {}
    for kernel in [f"{prefix}_input", *(f"{prefix}_project_{n}" for n in NAMES)]:
        code = subprocess.run(["emulate/fitq37", "code", kernel], capture_output=True, check=True).stdout
        codes[kernel] = hashlib.sha256(code).hexdigest()
    print(f"image{' (exact)' if exact else ''}: {len(r.stdout)} bytes, the pinned digest, ten kernels")
    return codes


def refuse(files):
    trace = ["trace", *files, "7"]
    bad = [
        [], ["trace"], ["trace", *files], ["serve", *files[:2]], ["--unchecked", "serve", *files], ["--bank", *trace], ["--bank", "x", *trace], ["--unchecked", "--unchecked", *trace],
        ["--exact", "--exact", *trace], ["--exact", "--unchecked", *trace], ["--unchecked", "--exact", *trace], ["--exact", "check", *files[:2]],
        ["--parallel-replay", "--parallel-replay", *trace], ["--parallel-replay", "--unchecked", *trace], ["--unchecked", "--parallel-replay", *trace],
        ["--parallel-replay", "check", *files[:2]], ["--parallel-replay", "cubin"],
        ["--bank", "4096", *trace], ["--bank", "0", *trace], ["trace", *files, "256"], ["trace", *files, "7,"], ["trace", *files, "-1"],
        ["trace", *files, ",".join(["1"] * 81)], ["trace", *files, *(["1"] * 81)], ["trace", *files[:2], "nowhere", "7"],
        ["trace", files[1], files[1], files[2], "7"], ["generate", *files, "7", "0", "1", "0", "1"], ["generate", *files, "7", "80", "1", "0", "1"],
        ["generate", *files, "7", "4", "1", "3", "1"], ["generate", *files, "7", "4", "1", "0", "0"], ["generate", *files, "", "4", "1", "0", "1"],
        ["matrix", *files[1:], "norm.weight"], ["matrix", *files[1:], "nothing"], ["matrix", *files[1:], "lm_head"],
        ["check", *files[:2], "more"], ["--unchecked", "check", *files[:2]], ["--bank", "4096", "check", *files[:2]],
    ]
    for args in bad:
        card(*args, want=2)
    for env in ({"CUDA_AUTO_BOOST": "1"}, {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}, {"NANO_GUARD_FD": "0"}, {"NANO_GUARD_FD": "x"}, {"NANO_GUARD_FD": "99"}):
        card(*trace, want=2, env=env)
    print(f"admission: {len(bad) + 5} requests refused without a driver call")


def published():
    out = card("check", "published/config.json", "published/layout.txt").out.decode()
    insist("layers 40," in out and "bytes a die 12243672384 12243672384, largest half 303080320" in out and "make room" in out, out)
    print("published index:", "; ".join(out.strip().splitlines()))


def tokens(name, files, codes, runs, tensors, *, exact=False):
    """Scores and caches, bit for bit as the scalar decoder (or `compat` when exact) and close to an independent dense one."""
    input_name = "fitq_compat_input" if exact else "fitq_input"
    project_prefix = "fitq_compat_project_" if exact else "fitq_project_"
    want = scalar("compat" if exact else "trace", *files, *runs)
    mode = ["--exact"] if exact else []
    r = card(*mode, "trace", *files, *runs, timeout=300)
    insist(r.out == want, name, "differs from the scalar decoder", r.err)
    ids = [int(t) for run in runs for t in run.split(",")]
    ends, n = [], 0
    for run in runs:
        n += len(run.split(","))
        ends.append(n - 1)
    scores, saved = oracle.fixture(files[2]).run(ids)
    truth = oracle.flatten(scores, saved, ends)
    far = max(oracle.distance(values, numbers) for (_, values), (_, numbers) in zip(oracle.pieces(r.out, truth), truth, strict=True))
    insist(far <= 1e-4, name, far)
    projections, rows, placed, displaced = r.work
    insist(len(r.launches) == 4 * projections and projections > 0 and rows > 0 and displaced == 0, r.work, len(r.launches))
    insist(all(l.code == codes[l.func] for l in r.launches), "the card ran other code than the compiler gives")
    insist(all({a.die, b.die} == {0} and {c.die, d.die} == {1} and a.func == c.func == input_name and b.func == d.func
               and b.func.startswith(project_prefix)
               for a, b, c, d in zip(*[iter(r.launches)] * 4)), "not both dies for each projection")
    used = {l.func.removeprefix(project_prefix) for l in r.launches} - {input_name}
    print(f"{name}: {len(ids)} tokens, {len(want)} bytes equal the scalar {'compat ' if exact else ''}decoder, dense reference within {far:.2g}, {projections} projections, "
          f"{placed} of {tensors} matrices, formats {' '.join(sorted(used))}")
    return r, used


def exact_checks(files, sparse, compat_codes, tensors):
    """Exact mode: Blood host compat math + exact SM37 device kernels + project_compat CPU replay."""
    import grouped
    clean, used = tokens("exact nine formats", files, compat_codes, ["7", "15"], tensors, exact=True)
    # Cross the 64-token forward group boundary (small model context is 80).
    boundary = [",".join(str((13 * i + 5) % 256) for i in range(66)), "4"]
    _, more = tokens("exact across 64-token boundary", files, compat_codes, boundary, tensors, exact=True)
    _, other = tokens("exact attention that picks one", sparse, compat_codes, ["9,8,7,6,5", "4"], len(packed(sparse)), exact=True)
    insist(used | more | other == set(NAMES), "a format was never projected in exact mode", used | more | other)
    grouped.exercise(files, 3, exact=True)
    # Inject a corrupted output word on die 0 and on die 1, plus input kernels on both dies.
    args = ["--exact", "trace", *files, "7", "15"]
    project = [l for l in clean.launches if l.func != "fitq_compat_input"]
    for l, word in [(project[0], 0), (project[1], 0), (project[-1], l_last(project[-1])),
                    (clean.launches[0], 3), (clean.launches[2], 3)]:
        r = card(*args, want=1, env={"FAKE_CUDA_FLIP": f"{l.number} {word} 0"})
        insist(b"Mismatch" in r.err and "flipped bit" in r.log, l, r.err)
    log = Path("calls.log")
    r = card("--exact", "trace", *files, LONG, want=3, timeout=300, guard=Guard(until=lambda: log.exists() and "launch=40 " in log.read_text()))
    insist(b"LeaseExpired" in r.err and 40 <= len(r.launches), r.err, len(r.launches))
    print(f"exact mode: corrupted words on both dies withheld output, lease expiry stopped after {len(r.launches)} launches")


def packed(files):
    lines = [l.split() for l in files[1].read_text().splitlines()[1:]]
    return [l for l in lines if l[1] == "P"]


def generated(files):
    prompt = ",".join(str(7 * i % 256) for i in range(21))
    for seed, temperature, top_p in ((13, "0.85", "0.92"), (14, "1.7", "1"), (1, "0", "1")):
        reply = scalar("serve", *files, data=f"PROMPT {prompt.replace(',', ' ')}\nGENERATE 12 {temperature} {top_p} {seed}\nQUIT\n".encode())
        want = [int(t) for t in re.search(rb"^TOKENS ([\d ]+)$", reply, re.M)[1].split()]
        got = card("generate", *files, prompt, 12, seed, temperature, top_p)
        insist(list(struct.unpack(f"<{len(got.out) // 4}I", got.out)) == want and len(want) == 12, want, got.out)
        print(f"generate: 21 tokens of prompt, temperature {temperature}: {want}")


def small_bank(files, runs):
    """A bank that holds a few matrices gives the same bytes, and the bank is really that small."""
    told = card("check", *files[:2]).out.decode()
    # Die 1 has more if halves are unequal.
    whole = max(map(int, re.search(r"bytes a die (\d+) (\d+)", told).groups()))
    largest = int(re.search(r"largest half (\d+)", told)[1])
    want = scalar("trace", *files, *runs)
    for bank in (largest + 16, 2 * largest + 16, whole // 2, whole + 16):
        r = card("--bank", bank, "trace", *files, *runs)
        insist(r.out == want, bank, "eviction changed the result")
        # A little less than all is enough as long as some expert is never chosen.
        insist(r.work[3] > 0 if bank <= whole // 2 else bank < whole + 16 or r.work[3] == 0, bank, r.work)
        print(f"bank of {bank} bytes a die ({whole} for all): {r.work[2]} loads, {r.work[3]} displaced, same bytes")
    card("--bank", largest + 15, "trace", *files, *runs, want=2)


def wrong_bits(files, clean):
    """One wrong bit anywhere withholds everything. The same bit gets out if nobody compares, so the comparison is what caught it."""
    args = ["trace", *files, "7", "15"]
    total = len(clean.launches)
    project = [l for l in clean.launches if l.func != "fitq_input"]
    for l, word in [(project[0], 0), (project[1], l_last(project[1])), (project[len(project) // 2], 5), (project[-1], l_last(project[-1])),
                    (clean.launches[0], 3), (clean.launches[total // 2 // 4 * 4 + 2], 64)]:
        r = card(*args, want=1, env={"FAKE_CUDA_FLIP": f"{l.number} {word} 0"})
        insist(b"Mismatch" in r.err and "flipped bit" in r.log, l, r.err)
    # The first one of a matrix of 256 rows or more, so that the dies don't give the same rows.
    l = next(b for b, d in zip(project[::2], project[1::2]) if b.output != d.output)
    r = card("--unchecked", *args, env={"FAKE_CUDA_FLIP": f"{l.number} 0 0"})
    insist(r.out != clean.out and r.work[1] == 0, "the flipped bit had no effect")
    # A matrix of 128 rows is on both dies, which have to agree even then.
    l = next(b for b, d in zip(project[::2], project[1::2]) if b.output == d.output)
    r = card("--unchecked", *args, want=1, env={"FAKE_CUDA_FLIP": f"{l.number} 0 0"})
    insist(b"Mismatch" in r.err, r.err)
    print("wrong bits: six places withheld, one shown to matter without the comparison, dies compared on 128 rows")


def l_last(l):
    return l.stored - 1


def driver_faults(files, clean):
    args = ["trace", *files, "7", "15"]
    # The emulator counts its calls from 1 and writes a line for each.
    at = collections.defaultdict(list)
    for number, name in enumerate(re.findall(r"^cu\w+", clean.log, re.M), 1):
        at[name].append(number)
    insist(len(at["cuLaunchKernel"]) == len(clean.launches), {k: len(v) for k, v in at.items()})
    tried = 0
    for name, which in (("cuInit", 0), ("cuCtxCreate_v2", 1), ("cuModuleLoadData", 0), ("cuMemAlloc_v2", 1), ("cuLaunchKernel", 0), ("cuLaunchKernel", -1),
                        ("cuMemcpyHtoDAsync_v2", 9), ("cuMemcpyDtoHAsync_v2", -1), ("cuEventQuery", 20)):
        r = card(*args, want=wanted(name), env={"FAKE_CUDA_FAULT": f"{at[name][which]} refuse 999"})
        insist(b"999" in r.err, "the cause is not told", r.err)
        tried += 1
    for name in ("cuMemFree_v2", "cuModuleUnload", "cuCtxDestroy_v2"):
        r = card(*args, want=3, env={"FAKE_CUDA_FAULT": f"{at[name][-1]} refuse 999"})
        insist(b"no output" in r.err, r.err)
        tried += 1
    print(f"driver: {tried} faults, from the first call to the last of the teardown, withhold the whole result")


def wanted(name):
    # Before anything runs a failed opening is undone. After that the owner cannot know what is still in flight.
    return 1 if name in ("cuInit", "cuCtxCreate_v2", "cuModuleLoadData", "cuMemAlloc_v2") else 3


# All 80 tokens that the small model remembers. If the guard falls silent at the start of this, its page is too old long
# before the worker is done. A short request can be over within the 480 ms, and then the result is right.
LONG = ",".join(["7"] * 80)


def leases(files):
    args = ["trace", *files, "7,1,2,3,4,5,6,8", "15"]
    for pace in (0, 101):
        r = card(*args, want=1, guard=Guard(pace=pace))
        insist(calls(r.log) == 0 and b"LeaseExpired" in r.err, r.err)
    log = Path("calls.log")
    r = card("trace", *files, LONG, want=3, guard=Guard(until=lambda: log.exists() and "launch=40 " in log.read_text()))
    insist(b"LeaseExpired" in r.err and 40 <= len(r.launches), r.err, len(r.launches))
    slow = time.monotonic()
    full = card(*args)
    full_time = time.monotonic() - slow
    half = card(*args, guard=Guard(pace=50), timeout=300)
    insist(half.out == full.out, "the pace changed the result")
    print(f"lease: refused at pace 0 and 101, stopped after {len(r.launches)} launches when it ran out, same bytes at half pace "
          f"({full_time:.1f} s at 100)")


def revoked(files, clean):
    """The lease ends after the last look that k80 takes at it. Whatever is left to do, the result has to stay inside."""
    Path("revoke.c").write_text(REVOKE)
    subprocess.run(["clang", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "revoke.c", "-o", "revoke.so", "-ldl"], check=True)
    here = {"LD_PRELOAD": str(Path("revoke.so").resolve())}
    trace = ["trace", *files, "7", "15"]
    vector = struct.pack("<128f", *(math.sin(i) for i in range(128)))
    requests = [(trace, b""), (["--unchecked", *trace], b""), (["generate", *files, "7", 2, 13, "0.85", "0.92"], b""),
                (["matrix", *files[1:], "lm_head"], vector)]

    names = re.findall(r"^cu\w+", clean.log, re.M)
    first = max(i for i, n in enumerate(names) if n not in WRAPPED) + 1
    teardown = [(n, names[:i + 1].count(n)) for i, n in enumerate(names) if i >= first]
    insist(teardown[-1] == ("cuCtxDestroy_v2", 2) and [n for n, _ in teardown].count("cuCtxDestroy_v2") == 2, teardown)

    def stopped(args, data, plan, **more):
        r = card(*args, data=data, want=1, env={**here, "REVOKE": plan, **more})
        insist(b"revoked " + " ".join(plan.split()[:3]).encode() in r.err and b"no output, " in r.err and b"LeaseExpired" in r.err, plan, r.err)
        insist(CLEAN in r.log and r.log.count("cuCtxDestroy_v2") == 2, "the teardown was not completed", plan, r.log[-500:])

    # The wrapper alone changes nothing: a third destroyed context never comes.
    for args, data in requests:
        insist(card(*args, data=data, env={**here, "REVOKE": "after cuCtxDestroy_v2 3 0 0"}).out == card(*args, data=data).out, "the wrapper interferes", args)
    # During the host's work on the last answer, then after every single call of the teardown.
    stopped(trace, b"", "before {} {} 0 0".format(*teardown[0]))
    for name, count in teardown:
        stopped(trace, b"", f"after {name} {count} 0 0")
    # Every command, and every way in which a page can be no lease: no pace, too much of it, too old.
    for args, data in requests:
        for pace, age in ((0, 0), (101, 0), (100, 480)):
            stopped(args, data, f"after cuCtxDestroy_v2 2 {pace} {age}")
        r = card(*args, data=data, want=1, env={**here, "FAIL_UNMAP": "1"})
        insist(b"refused to unmap" in r.err and b"no output, " in r.err and CLEAN in r.log, args, r.err)
    print(f"lease at the end: withheld when it ends before the teardown or after any of its {len(teardown)} calls, for {len(requests)} commands with "
          "no pace, a wrong one or an old page, and when the page cannot be unmapped")


def index_text(name, files):
    """An index is words with anything up to a space between them, and a mask is a number. Its layout must not matter."""
    text = files[1].read_text()
    want = card("trace", *files, "7", "15").out
    told = card("check", *files[:2]).out
    lines = text.splitlines()
    zeros = [l[:-1] + "00" if l.split()[1] == "P" and l.endswith(" 0") else l for l in lines]
    insist(zeros != lines, "no matrix without a mask")
    many = [l[:-1] + "0" * 18 if l.split()[1] == "P" and l.endswith(" 0") else l for l in lines]
    variants = {
        "tabs": text.replace(" ", "\t"), "CRLF": text.replace("\n", "\r\n"), "00": "\n".join(zeros) + "\n", "18 zeros, no last line end": "\n".join(many),
        "one line": " ".join(lines), "other control characters": "\v\f " + text.replace("\n", " \x1f\x01\n\n").replace(" ", "\0 "),
        "all of it": "\r\n\t".join(zeros).replace(" ", " \t") + "\r\n",
    }
    other = Path(name)
    for label, changed in variants.items():
        other.write_bytes(changed.encode())
        insist(scalar("trace", files[0], other, files[2], "7", "15") == want, "the decoder reads another index", label)
        insist(card("check", files[0], other).out == told, label, "check tells something else")
        insist(card("trace", files[0], other, files[2], "7", "15").out == want, label)
    print(f"index: the same model from {len(variants)} other layouts of its text: {', '.join(variants)}")


def one_reading(files):
    """INDEX is replaced while it is being read. Both sides have to number the tensors by the text that was read first."""
    lines = files[1].read_text().splitlines()
    # Two matrices of the host with one shape. Swapped, they give a valid index and other scores.
    a, b = (next(i for i, l in enumerate(lines) if l.startswith(f"layers.{n}.mixer.beta_proj.weight F16 ")) for n in (0, 1))
    insist(lines[a].split()[1:4] == lines[b].split()[1:4], lines[a], lines[b])
    later = list(lines)
    later[a], later[b] = later[b], later[a]
    want = scalar("trace", *files, "7", "15")
    for args, expected in ((["trace"], want), (["generate"], None)):
        path, waiting = Path("moving"), Path("moving.later")
        path.unlink(missing_ok=True)
        os.mkfifo(path)
        waiting.write_text("\n".join(later) + "\n")

        def give():
            with path.open("w") as f:  # waits for a reader
                waiting.rename(path)
                f.write("\n".join(lines) + "\n")
        giver = threading.Thread(target=give, daemon=True)
        giver.start()
        rest = ["7", "15"] if expected else ["7", 6, 13, "1.7", "1"]
        r = card(*args, files[0], path, files[2], *rest)
        giver.join(10)
        insist(not giver.is_alive() and path.is_file(), "the index was not replaced")
        insist(r.out == (expected or card(*args, *files, *rest).out), args, "the two sides read different indexes")
    print("index: replaced while it was read, the first text counts for the card and for the decoder")


def shape(rows, inputs, code, masked, seed):
    """One matrix as the published files store it, with signs that start two bytes into a word."""
    numbers = random.Random(seed)
    root = Path("shape")
    root.mkdir(exist_ok=True)
    base = 1 << 40
    path = root / "model-00001-of-00010.safetensors"
    with path.open("wb") as f:
        left = rows // 16 * (inputs // 16) * WORDS[code] * 4
        while left:
            n = min(left, 1 << 24)
            f.write(numbers.randbytes(n))
            left -= n
        scales = f.tell()
        f.write(struct.pack(f"<{rows}f", *(numbers.uniform(0.5, 1.5) / math.sqrt(inputs) for _ in range(rows))))
        f.write(b"XX")
        input_signs = f.tell()
        f.write(numbers.randbytes(inputs // 8))
        output_signs = f.tell()
        f.write(numbers.randbytes(rows // 8))
        mask = f.tell()
        if masked:
            f.write(bytes(numbers.random() > 0.1 for _ in range(rows)))
        size = f.tell()
    (root / "index").write_text(f"nano1 1 0 {size}" + " 0" * 9 + f"\nmatrix P {rows} {inputs} {WORDS[code]} {UNITS[code]} {base} {base + scales} "
                                f"{base + input_signs} {base + output_signs} {base + mask if masked else 0}\n")
    x = struct.pack(f"<{inputs}f", *(numbers.gauss(0, 1) for _ in range(inputs)))
    started = time.monotonic()
    r = card("matrix", root / "index", root, "matrix", data=x, timeout=1500)
    insist(len(r.out) == 4 * rows and r.work[:2] == (1, rows) and len(r.launches) == 4, r.work)
    left, right = r.launches[1], r.launches[3]
    insist(left.stored == rows // 256 * 128 and left.stored + right.stored == rows, r.launches)
    y = struct.unpack(f"<{rows}f", r.out)
    insist(all(map(math.isfinite, y)) and len(set(y)) > rows // 2, "a dull answer")
    path.unlink()
    return time.monotonic() - started


def published_shapes(largest):
    """Every (rows, inputs, format, mask) of the published index once, with random weights."""
    seen = {}
    words = Path("published/layout.txt").read_text().split()
    at = 13
    while at < len(words):
        if words[at + 1] == "P":
            key = int(words[at + 2]), int(words[at + 3]), WORDS.index(int(words[at + 4])), words[at + 10] != "0"
            seen[key] = seen.get(key, 0) + 1
            at += 11
        else:
            at += 5
    todo = sorted(seen, key=lambda k: k[0] * k[1])
    skipped = [k for k in todo if k[0] * k[1] > largest]
    spent = 0.0
    for i, k in enumerate(todo):
        if k not in skipped:
            spent += shape(*k, seed=1000 + i)
    print(f"published shapes: one matrix with random weights for {len(todo) - len(skipped)} of {len(todo)} kinds, to which "
          f"{sum(seen[k] for k in todo if k not in skipped)} of the {sum(seen.values())} matrices of the index belong, {spent:.0f} s. Not run: {skipped or 'none'}")


def parallel_replay_checks(files, default_clean):
    """Opt-in --parallel-replay matches serial bit-for-bit (default & exact), reports mismatches, and honors leases."""
    from verify_progress import recorded
    args = ["trace", *files, "7", "15"]
    par_path = Path("parallel.progress")
    par = card("--progress", par_path, "--parallel-replay", *args, env={"BLOOD_THREADS": "2"})
    insist(par.out == default_clean.out and par.work == default_clean.work and len(par.launches) == len(default_clean.launches), par.work)
    recorded(par_path.read_bytes(), par, files[0], [1, 1], 2)
    one = card("--parallel-replay", *args, env={"BLOOD_THREADS": "1"})
    insist(one.out == default_clean.out and one.work == default_clean.work, one.work)
    ser_exact = card("--exact", *args)
    par_exact_path = Path("parallel-exact.progress")
    par_exact = card("--progress", par_exact_path, "--exact", "--parallel-replay", *args, env={"BLOOD_THREADS": "2"})
    insist(par_exact.out == ser_exact.out and par_exact.work == ser_exact.work and len(par_exact.launches) == len(ser_exact.launches), par_exact.work)
    recorded(par_exact_path.read_bytes(), par_exact, files[0], [1, 1], 2, exact=True)
    grp_exact = card("--exact", "--parallel-replay", "--group-experts", *args, env={"BLOOD_THREADS": "2"})
    insist(grp_exact.out == ser_exact.out and grp_exact.work == ser_exact.work, grp_exact.work)
    for mode, clean in (([], default_clean), (["--exact"], ser_exact)):
        prefix = "fitq_compat_input" if mode else "fitq_input"
        proj = [l for l in clean.launches if l.func != prefix]
        for l in (proj[0], proj[1]):
            r = card(*mode, "--parallel-replay", *args, want=1, env={"FAKE_CUDA_FLIP": f"{l.number} 0 0", "BLOOD_THREADS": "2"})
            insist(b"Mismatch" in r.err and "flipped bit" in r.log, mode, l, r.err)
    log = Path("calls.log")
    r = card("--exact", "--parallel-replay", "trace", *files, LONG, want=3, timeout=300,
             env={"BLOOD_THREADS": "2"}, guard=Guard(until=lambda: log.exists() and "launch=40 " in log.read_text()))
    insist(b"LeaseExpired" in r.err and 40 <= len(r.launches), r.err, len(r.launches))
    print("parallel replay: matches serial (default, exact, grouped, 1 & 2 threads), catches flips on both dies, stops on lease expiry")


def main():
    started = time.monotonic()
    codes = image()
    compat_codes = image(exact=True)
    mixed = model("mixed", 174)
    refuse(mixed)
    published()
    tensors = len(packed(mixed))
    clean, used = tokens("nine formats", mixed, codes, ["7", "15"], tensors)
    import grouped
    grouped.exercise(mixed, 3)
    # Three feeds, the first longer than a group of tokens, and more positions than attention picks.
    long = [",".join(str(37 * i % 256) for i in range(19)), "250", "3,3"]
    _, more = tokens("three feeds", mixed, codes, long, tensors)
    sparse = model("sparse", 175, WORDS[::-1], dsa_topk=1)
    _, other = tokens("attention that picks one", sparse, codes, ["9,8,7,6,5", "4"], len(packed(sparse)))
    insist(used | more | other == set(NAMES), "a format was never projected", used | more | other)
    exact_checks(mixed, sparse, compat_codes, tensors)
    parallel_replay_checks(mixed, clean)
    signs = [int(l[8]) % 4 == 2 and int(l[9]) % 4 == 2 for l in packed(mixed)]
    masked = [l[10] != "0" for l in packed(mixed)]
    insist(all(signs) and any(masked) and not all(masked), "the fixture has aligned signs")
    print(f"signs: {len(signs)} matrices with both sign arrays 2 bytes into a word, {sum(masked)} of them masked")
    generated(mixed)
    small_bank(mixed, ["7,15,3", "9"])
    insist(card("trace", *mixed, "7", "15", prefix=("taskset", "-c", str(min(os.sched_getaffinity(0))))).out == clean.out, "one processor")
    print("one processor: the two threads still finish")
    wrong_bits(mixed, clean)
    driver_faults(mixed, clean)
    leases(mixed)
    revoked(mixed, clean)
    index_text("other-index", mixed)
    one_reading(mixed)
    if "--no-shapes" not in sys.argv:
        published_shapes(1 << 40 if "--head" in sys.argv else 1 << 26)
    print(f"ok: all of it in {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
