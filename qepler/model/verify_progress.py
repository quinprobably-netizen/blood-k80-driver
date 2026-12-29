"""Offline checks of qmodel --progress, in the folder that check.sh prepares and after verify.py, which makes its model.

What a record says is compared with things that the worker does not control: the driver calls in the emulator's log, the
decoder's order of stages worked out here from the names in the index, and the moment at which a run was killed.
"""
import ast
import collections
import json
import os
import random
import re
import signal
import stat
import struct
import subprocess
import sys
import time
import types
from pathlib import Path

import progress
from verify import ENVIRONMENT, LONG, NAMES, UNITS, WORDS, Guard, card, insist

SIZE = 8 * progress.WORDS
FILE = Path("progress")
FILES = ["mixed/config.json", "mixed/index", "mixed"]
SHORT = ["trace", *FILES, "7", "15"]

# Loaded in front of libc. It keeps every record in RECORDS and notes its number in the log of driver calls, so the order of
# both is known. It can end the process right after a record or in the middle of one, and it can make writes fail.
#   AT = "kill N" | "tear N BYTES" | "refuse N" | "short N"     COUNTS = PATH, written at the end of a run
WATCH = r"""
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int records = -1, calls = -1, at, torn, puts_, usages;
static char what[8];
static uint64_t slept;

static uint64_t now(void) {
    struct timespec t;
    syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

__attribute__((constructor)) static void start(void) {
    const char *plan = getenv("AT"), *kept = getenv("RECORDS"), *log = getenv("FAKE_CUDA_LOG");
    if (kept) records = open(kept, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (log) calls = open(log, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    if (plan && sscanf(plan, "%7s %d %d", what, &at, &torn) < 2) _exit(97);
}

__attribute__((destructor)) static void stop(void) {
    const char *path = getenv("COUNTS");
    int fd = path ? open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600) : -1;
    if (fd >= 0) dprintf(fd, "{\"writes\": %d, \"usages\": %d, \"slept\": %.9f}\n", puts_, usages, (double)slept / 1e9);
}

ssize_t pwrite(int fd, const void *data, size_t n, off_t from) {
    int here = ++puts_;
    if (!strcmp(what, "refuse") && here >= at) { errno = ENOSPC; return -1; }
    if (!strcmp(what, "short") && here >= at) return syscall(SYS_pwrite64, fd, data, n / 2, from);
    if (!strcmp(what, "tear") && here == at) {
        syscall(SYS_pwrite64, fd, data, (size_t)torn, from);
        kill(getpid(), SIGKILL);
    }
    ssize_t done = syscall(SYS_pwrite64, fd, data, n, from);
    if (records >= 0 && write(records, data, n) != (ssize_t)n) _exit(96);
    if (calls >= 0) dprintf(calls, "record %d\n", here);
    if (!strcmp(what, "kill") && here == at) kill(getpid(), SIGKILL);
    return done;
}
int getrusage(__rusage_who_t who, struct rusage *used) {
    usages += who == RUSAGE_SELF;
    return (int)syscall(SYS_getrusage, who, used);
}
int nanosleep(const struct timespec *want, struct timespec *left) {
    uint64_t began = now();
    int code = (int)syscall(SYS_nanosleep, want, left);
    slept += now() - began;
    return code;
}
"""

Seen = collections.namedtuple("Seen", "run data last records calls counts")


def watched(*args, env=None, **how):
    """A run with the option and what it left: the newest record, all of them, each driver call with the record before it,
    and what the library counted."""
    FILE.unlink(missing_ok=True)
    Path("counts").unlink(missing_ok=True)
    run = card("--progress", FILE, *args, env={"LD_PRELOAD": str(Path("watch.so").resolve()), "RECORDS": "records", "COUNTS": "counts", **(env or {})}, **how)
    data = Path("records").read_bytes()
    insist(len(data) % SIZE == 0, len(data))
    records = [progress.describe(progress.whole(data[at:at + SIZE]), None) for at in range(0, len(data), SIZE)]
    made, last = [], None
    for line in run.log.splitlines():
        if line.startswith("record "):
            last = records[int(line.split()[1]) - 1]
        elif re.match(r"cu[A-Z]", line):
            made.append((line, last))
    data = FILE.read_bytes()
    return Seen(run, data, progress.read(data), records, made, json.loads(Path("counts").read_text()) if Path("counts").exists() else None)


def told(log):
    """The driver calls without the addresses that the host's allocator gives."""
    return [re.sub(r"ptr=\S+", "", line) for line in log.splitlines() if not line.startswith("record ")]


def unchanged(requests):
    """The option changes neither the output nor what is said nor one driver call. Without it there is no file and no clock."""
    for args, data in requests:
        plain = card(*args, data=data, env={"LD_PRELOAD": str(Path("watch.so").resolve()), "COUNTS": "counts"})
        counts = json.loads(Path("counts").read_text())
        # The clock of the meter always asks for the usage too. Blood's own threads look at the CPU clock now and then.
        insist(counts["writes"] == counts["usages"] == 0, "the default run keeps records", args, counts)
        seen = watched(*args, data=data)
        insist((seen.run.out, seen.run.err) == (plain.out, plain.err), "the option shows in the output", args, plain.err, seen.run.err)
        insist(told(seen.run.log) == told(plain.log), "the option changes the driver calls", args)
        insist(seen.last == seen.records[-1] and seen.last["exit"] == 0 and seen.last["in_flight"] is seen.last["stopped_in"] is None, seen.last)
    print(f"progress: same output, same messages and same driver calls with and without the option, for {len(requests)} requests")


def recorded(data, run, config, groups, scores, *, combined=0, exact=False):
    """The last record of a complete run, against the network, the worker's own counts and the emulated driver's log. `groups`
    has the tokens that go through the layers together, and `scores` says how often the output head runs."""
    input_name = "fitq_compat_input" if exact else "fitq_input"
    row = progress.read(data)
    insist(row["exit"] == 0 and row["in_flight"] is row["stopped_in"] is None and len(json.dumps(row)) < 16384, row)
    config = json.loads(Path(config).read_text())["text_config"]
    blocks = re.findall(r"[M*][-E]?", config["hybrid_layer_pattern"])
    # Four products and the output of a recurrent mixer, one less for attention, two dense ones or the shared expert, then
    # the way down and up and two for each chosen expert.
    each = [5 - ("*" in b) + 2 * (len(b) == 2) + (2 + 2 * config["moe_num_experts_per_tok"]) * ("E" in b) for b in blocks]
    insist([layer["projections"] for layer in row["layers"]] == [sum(groups) * n for n in each] + [scores], row["layers"], each)
    # What went to the dies, less the vector and the two fills that each projection starts with.
    inputs = [128 * launch.grid for launch in run.launches if launch.func == input_name]
    halves = [launch.stored for launch in run.launches if launch.func != input_name]
    sent = sum(map(int, re.findall(r"^cuMemcpyHtoDAsync_v2 .* bytes=(\d+)", run.log, re.M))) - 4 * sum(halves) - 4 * sum(2 * n + 128 for n in inputs)
    projections, rows, loaded, displaced = run.work
    want = {"stages": len(groups) * sum(2 + 2 * (len(b) == 2) + ("E" in b) for b in blocks) + scores, "projections": projections, "planned": projections,
            "rows_compared": rows, "loaded": loaded, "displaced": displaced, "loaded_bytes": sent, "pace": 100}
    insist(row["progress"] == want, row["progress"], want)
    phases = row["phases"]
    insist(phases["project"]["n"] == projections - combined and phases["replay"]["n"] == (projections if rows else 0), phases)
    insist(abs(sum(phase["s"] for phase in phases.values()) - row["elapsed_s"]) < 1e-3, row)
    return row


def order(groups):
    """Every projection of a run as the decoder asks for them, from the names in the index: layer, stage, call, calls, name.
    A routed expert has no name here. `groups` has the tokens that go through the layers together and whether scores follow."""
    config = json.loads(Path(FILES[0]).read_text())["text_config"]
    blocks = re.findall(r"[M*][-E]?", config["hybrid_layer_pattern"])
    chosen = config["moe_num_experts_per_tok"]
    out = []

    def stage(layer, number, names):
        out.extend((layer, number, i, len(names), name) for i, name in enumerate(names, 1))
    for count, scores in groups:
        for layer, block in enumerate(blocks):
            at = f"layers.{layer}."
            routed = "E" in block
            first = [at + "mixer." + n for n in (("q_proj", "k_proj", "v_proj") + (() if "*" in block else ("o_gate_proj",)))]
            stage(layer, 1, count * (first + [at + "ffn.routed_expert_down_proj"] * routed))
            if routed:
                stage(layer, 2, count * [None] * chosen)
            stage(layer, 3, count * ([at + "mixer.o_proj"] + [None] * chosen * routed))
            if len(block) == 2:
                stage(layer, 4, count * ([at + "ffn." + ("shared_w1" if routed else "w1")] + [at + "ffn.routed_expert_up_proj"] * routed))
                stage(layer, 5, count * [at + "ffn." + ("shared_w2" if routed else "w2")])
        if scores:
            stage(len(blocks), 0, ["lm_head"])
    return out


def in_flight(seen, groups):
    """Each record names the projection that the card gets next, and says nothing about which expert was chosen."""
    lines = [line.split() for line in Path(FILES[1]).read_text().splitlines()[1:]]
    known = {line[0]: (number, int(line[2]), int(line[3]), NAMES[WORDS.index(int(line[4]))]) for number, line in enumerate(lines) if line[1] == "P"}
    routed = {number for name, (number, *_) in known.items() if ".experts." in name}
    began = [r for r in seen.records if r["in_flight"] and r["in_flight"]["phase"] == "project"]
    want = order(groups)
    insist(len(began) == len(want) == seen.run.work[0] == seen.last["progress"]["planned"], len(began), len(want), seen.run.work, seen.last["progress"])
    for i, (record, (layer, stage, call, calls_, name)) in enumerate(zip(began, want)):
        now = record["in_flight"]
        insist((now["layer"], now["stage"], now["call"], now["calls"]) == (layer, stage, call, calls_), i, now, layer, stage, call, calls_)
        insist(record["progress"]["projections"] == i, i, record["progress"])
        a, b, c, d = seen.run.launches[4 * i:4 * i + 4]
        rows = b.stored + d.stored if b.stored + d.stored > 256 or b.output != d.output else b.stored
        insist((now["rows"], now["inputs"]) == (rows, 128 * a.grid), i, now, a, b, d)
        if name is None:
            insist(now["matrix"] is now["format"] is None, "a routed expert is told", now)
        else:
            insist((now["matrix"], now["rows"], now["inputs"], now["format"]) == known[name], i, now, name)
            insist(b.func == f"fitq_project_{now['format']}", i, now, b)
    for record in seen.records:
        now = record["in_flight"] or {}
        insist(now.get("matrix") not in routed and (now.get("matrix") is None) == (now.get("format") is None), "a routed expert is told", now)
    return len([1 for w in want if w[4] is None])


# Which driver calls a phase may make, and the ones that only it may make.
MAY = {"open": {"cuInit", "cuDeviceGetCount", "cuDeviceGet", "cuDeviceGetAttribute", "cuCtxCreate_v2", "cuCtxSetCurrent", "cuModuleLoadData", "cuModuleGetFunction",
                "cuFuncGetAttribute", "cuStreamCreate", "cuEventCreate", "cuMemGetInfo_v2", "cuMemAlloc_v2", "cuMemAllocHost_v2"},
       "upload": {"cuCtxSetCurrent", "cuMemcpyHtoDAsync_v2", "cuEventRecord", "cuEventQuery"},
       "project": {"cuCtxSetCurrent", "cuMemcpyHtoDAsync_v2", "cuLaunchKernel", "cuEventRecord", "cuEventQuery", "cuMemcpyDtoHAsync_v2"},
       "close": {"cuCtxSetCurrent", "cuEventDestroy_v2", "cuStreamDestroy_v2", "cuMemFreeHost", "cuMemFree_v2", "cuModuleUnload", "cuCtxDestroy_v2"}}


def adds_up(seen):
    """Phases against the driver's log, and every record against the ones before it."""
    sent = 0
    for line, record in seen.calls:
        name, now = line.split()[0], record["in_flight"]
        insist(name in MAY.get(now["phase"], ()), name, now)
        if name == "cuMemcpyHtoDAsync_v2" and now["phase"] == "upload":
            sent += int(re.search(r"bytes=(\d+)", line)[1])
            insist(f"die={now['die']} " in line, line, now)
    last = seen.last
    projections, rows, loaded, displaced = seen.run.work
    want = dict(projections=projections, rows_compared=rows, loaded=loaded, displaced=displaced, loaded_bytes=sent)
    insist({k: last["progress"][k] for k in want} == want, last["progress"], want)
    insist(last["phases"]["project"]["n"] == projections and last["phases"]["replay"]["n"] == (projections if rows else 0), last["phases"])
    if last["layers"]:
        insist(sum(row["projections"] for row in last["layers"]) == projections and last["progress"]["stages"] == last["phases"]["check"]["n"], last)
    before = None
    for number, record in enumerate(seen.records, 1):
        insist(record["records"] == number and len(json.dumps(record, allow_nan=False)) < 16384, number, record)
        spent = sum(phase["s"] for phase in record["phases"].values())
        # A record in the middle of a phase is as old as that phase. What it adds up to is short by that.
        running = record["elapsed_s"] - spent
        insist(-1e-4 < running and (running < 1e-4 or record["in_flight"]["phase"] in ("read", "replay")), record)
        if before:
            for old, new in zip(numbers(before), numbers(record), strict=True):
                insist(new >= old, "a counter or a clock went back", number, before, record)
        before = {**record, "in_flight": None, "stopped_in": None}
    insist(abs(sum(phase["s"] for phase in last["phases"].values()) - last["elapsed_s"]) < 1e-4, last)


def numbers(record):
    """All counters and times of a record in a fixed order."""
    out = [record["records"], record["elapsed_s"]]
    out += [v for k, v in record["progress"].items() if k not in ("pace", "planned")]
    for row in [*record["phases"].values(), *record["layers"]]:
        out += row.values()
    # The first records know nothing about the network yet.
    return out if record["layers"] else out + [0] * 6 * 5


def cut_off(args, end, ready, env=None):
    """Starts a run and ends it with a signal as soon as `ready` holds, as a guard does. Returns the record, read with the
    time of that signal."""
    FILE.unlink(missing_ok=True)
    log = Path("calls.log")
    log.unlink(missing_ok=True)
    guard = Guard()
    try:
        with subprocess.Popen(["./qmodel-run", "--progress", FILE, *map(str, args)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              pass_fds=(guard.fd,), env={**os.environ, **ENVIRONMENT, "NANO_GUARD_FD": str(guard.fd), "LD_LIBRARY_PATH": "emulate",
                                                         "FAKE_CUDA_LOG": str(log), **(env or {})}) as run:
            limit = time.monotonic() + 60
            while not ready():
                insist(run.poll() is None and time.monotonic() < limit, "ended too early or never got there", args, env)
                time.sleep(0.002)
            stopped = time.monotonic()
            run.send_signal(end)
            out, err = run.communicate(timeout=20)
    finally:
        guard.close()
    insist(run.returncode == -end and not out and not err, run.returncode, err)
    return progress.read(FILE.read_bytes(), stopped)


def places(seen):
    """Which driver calls of a run are launches, and which copy weights."""
    return ([i for i, (line, _) in enumerate(seen.calls) if line.startswith("cuLaunchKernel")],
            [i for i, (line, record) in enumerate(seen.calls) if line.startswith("cuMemcpyHtoD") and record["in_flight"]["phase"] == "upload"])


def hangs(seen):
    """A driver call that never returns, in every phase that makes any. The run is killed, and the file tells which work it was."""
    log = Path("calls.log")
    names = [line.split()[0] for line, _ in seen.calls]
    launches, copies = places(seen)
    where = [names.index("cuModuleLoadData"), copies[0], copies[-1], launches[1], launches[len(launches) // 2], launches[-1],
             names.index("cuMemcpyDtoHAsync_v2"), len(names) - 1]
    shown = []
    for at, end in zip(where, [signal.SIGTERM, signal.SIGKILL, signal.SIGALRM] * 3):
        def there(want=at + 1):
            return log.exists() and len(re.findall(r"^cu[A-Z]", log.read_text(), re.M)) == want
        row = cut_off(SHORT, end, there, {"FAKE_CUDA_FAULT": f"{at + 1} hang 0"})
        now, want = row["in_flight"], seen.calls[at][1]["in_flight"]
        insist({**now, "for_s": None, "done": None} == {**want, "done": None}, names[at], now, want)
        insist(row["exit"] is row["stopped_in"] is None, row)
        insist(0 <= now["for_s"] < 60 and abs(sum(p["s"] for p in row["phases"].values()) + now["for_s"] - row["elapsed_s"]) < 1e-4, row)
        shown.append(now["phase"])
    print(f"progress: a driver call that hangs is found in {len(where)} places after SIGTERM, SIGKILL or SIGALRM: {' '.join(shown)}")


def least(seen):
    """Records that every such run writes: the first and one for each change of phase. Slow phases can have more."""
    return 1 + sum(phase["n"] for phase in seen.last["phases"].values())


def killed(seen):
    """Killed right after a record, in the middle of one, and at any time."""
    total = least(seen)
    # The last record comes after the output, so a run that is killed there has given all of it.
    for at in (1, 2, 3, total // 3, total // 2, total - 2):
        cut = watched(*SHORT, want=-9, env={"AT": f"kill {at}"})
        insist(len(cut.records) == at and cut.last == cut.records[-1], at, cut.last)
        for some in (8, 1000, SIZE - 8):
            cut = watched(*SHORT, want=-9, env={"AT": f"tear {at + 1} {some}"})
            insist(len(cut.records) == at and cut.last == cut.records[-1], "a torn record hides the whole one before it", at, some, cut.last)
    phases = collections.Counter()
    random.seed(29)
    long = ["trace", *FILES, ",".join("7" * 40), "15"]
    for i in range(24):
        until = time.monotonic() + random.uniform(0.005, 0.9)
        row = cut_off(long, (signal.SIGKILL, signal.SIGTERM, signal.SIGALRM)[i % 3], lambda: time.monotonic() >= until and FILE.exists() and FILE.stat().st_size)
        phases[row["in_flight"]["phase"]] += 1
    print(f"progress: killed at 6 records and in the middle of 18, and at 24 random times: always the last whole record. In flight then: {dict(phases)}")


def broken_writes(seen):
    """The channel can fail. The run cannot notice."""
    plain = card(*SHORT)
    total = least(seen)
    for kind in ("refuse", "short"):
        for at in (2, 3, total // 2, total):
            cut = watched(*SHORT, env={"AT": f"{kind} {at}"})
            insist((cut.run.out, cut.run.err, told(cut.run.log)) == (plain.out, plain.err, told(plain.log)), kind, at)
            insist(cut.counts["writes"] == at and len(cut.records) == at - 1, "went on after a failed write", kind, at, cut.counts)
            insist(cut.last == cut.records[-1], kind, at, cut.last)
        FILE.unlink()
        card("--progress", FILE, *SHORT, want=2, env={"LD_PRELOAD": str(Path("watch.so").resolve()), "AT": f"{kind} 1"})
    print("progress: a write that fails or stops halfway ends the records and nothing else. The very first one refuses the run")


def stops(seen):
    """A failure keeps the work that failed, although the teardown goes on after it."""
    launches, copies = places(seen)
    for at in (launches[1], launches[-1], copies[len(copies) // 2]):
        row = watched(*SHORT, want=3, env={"FAKE_CUDA_FAULT": f"{at + 1} refuse 999"}).last
        want = seen.calls[at][1]["in_flight"]
        insist({**row["stopped_in"], "done": None} == {**without(want), "done": None} and row["exit"] == 3 and row["in_flight"] is None, row, want)
    names = [line.split()[0] for line, _ in seen.calls]
    row = watched(*SHORT, want=1, env={"FAKE_CUDA_FAULT": f"{names.index('cuInit') + 1} refuse 999"}).last
    insist(row["stopped_in"]["phase"] == "open" and row["exit"] == 1, row)
    row = watched(*SHORT, want=3, env={"FAKE_CUDA_FAULT": f"{len(names)} refuse 999"}).last
    insist(row["stopped_in"]["phase"] == "close" and row["exit"] == 3, row)
    # The last word of the last matrix.
    flip = seen.run.launches[-1]
    row = watched(*SHORT, want=1, env={"FAKE_CUDA_FLIP": f"{flip.number} {flip.stored - 1} 0"}).last
    insist([row["stopped_in"][k] for k in ("phase", "layer", "stage", "done")] == ["replay", 4, 0, 128], row)
    insist(row["progress"]["projections"] == seen.run.work[0] and row["progress"]["rows_compared"] < seen.run.work[1], row)
    # The guard gives up while the work goes on, and its clock is read before the worker has noticed.
    log = Path("calls.log")
    FILE.unlink(missing_ok=True)
    card("--progress", FILE, "trace", *FILES, LONG, want=3, guard=Guard(until=lambda: log.exists() and "launch=40 " in log.read_text()))
    late = progress.read(FILE.read_bytes(), time.monotonic() - 0.4)
    insist(late["exit"] == 3 and late["stopped_in"] and late["in_flight"] is None and 0 < late["progress"]["projections"] < late["progress"]["planned"], late)
    insist(late == progress.read(FILE.read_bytes()), "the time of the reader counts after the end", late)
    FILE.unlink()
    card("--progress", FILE, "trace", *FILES, "999", want=2)
    row = progress.read(FILE.read_bytes())
    insist(row["exit"] == 2 and row["stopped_in"]["phase"] == "load", row)
    where = late["stopped_in"]
    print(f"progress: what failed is told after a driver fault, a wrong bit, a lost lease ({where['phase']} of layer {where['layer']}), "
          "a failed opening or teardown and a refused request")


def without(now):
    return {k: v for k, v in now.items() if k != "for_s"}


def pacing():
    """At a low pace k80 sleeps between projections, and nothing else in the worker does."""
    shown = []
    for pace in (100, 10):
        seen = watched(*SHORT, guard=Guard(pace=pace))
        phases = seen.last["phases"]
        idle = {name: phase["s"] - phase["cpu_s"] for name, phase in phases.items()}
        slept = seen.counts["slept"]
        # All threads count for the CPU time, so without a rest it can be a little more than the time that passed.
        insist((slept == 0) == (pace == 100) and idle["project"] > 0.95 * slept - 0.005 and seen.last["progress"]["pace"] == pace, pace, slept, idle)
        others = sum(idle.values()) - idle["project"]
        shown.append(f"at pace {pace} {slept:.3f} s asleep, {idle['project']:.3f} s without CPU in project and {others:.3f} s in all other phases")
    print("progress:", "; ".join(shown))


def refusals():
    """No file with content, no other kind of file, and nothing that was not asked for."""
    Path("full").write_text("something to keep")
    Path("linked").symlink_to("full")
    Path("folder").mkdir()
    os.mkfifo("pipe")
    used = Path("used")
    card("--progress", used, *SHORT)
    old = used.read_bytes()
    bad = [["--progress", path, *SHORT] for path in ("full", "linked", "folder", "pipe", "/dev/null", "/dev/full", "nowhere/file", "", used)]
    bad += [["--progress", "new", "--progress", "new", *SHORT], ["--progress"], ["--progress", "new"], ["--progress", "new", "check", *FILES[:2]],
            ["--progress", "new", "cubin"], [*SHORT[:1], "--progress", "new", *FILES]]
    for args in bad:
        card(*args, want=2)
    insist(Path("full").read_text() == "something to keep" and used.read_bytes() == old and not Path("new").exists(), "a refused request left something")
    # A closed standard descriptor would lend its number to the file. The emulator's log takes the first one.
    for closed in ("0<&- 1>&-", "0<&- 2>&-", "1>&- 2>&-"):
        card("--progress", "new", *SHORT, want=2, prefix=("bash", "-c", f'exec "$@" {closed}', "bash"))
        Path("new").unlink(missing_ok=True)
    # Both would write into the same file, and the last record comes after the output.
    for same in ('< "$3"', '> "$3"', '2> "$3"'):
        Path("new").touch()
        card("--progress", "new", *SHORT, want=2, prefix=("bash", "-c", f'exec "$@" {same}', "bash"))
        Path("new").unlink()
    empty = Path("empty")
    empty.touch()
    empty.chmod(0o640)
    for args in (["--progress", empty, "--unchecked", *SHORT], ["--unchecked", "--progress", "new", *SHORT]):
        card(*args)
    insist(stat.S_IMODE(empty.stat().st_mode) == 0o640 and stat.S_IMODE(Path("new").stat().st_mode) == 0o600)
    insist(empty.stat().st_size == Path("new").stat().st_size == 8192)
    kept = os.memfd_create("progress")
    want = card(*SHORT).out
    insist(card("--progress", f"/proc/{os.getpid()}/fd/{kept}", *SHORT).out == want and progress.read(os.pread(kept, 8193, 0))["exit"] == 0)
    os.close(kept)
    print(f"progress: {len(bad) + 6} requests refused without a driver call and without a change to a file. A new file, an empty one and the "
          "memory of another process work")


def one_processor():
    alone = ("taskset", "-c", str(min(os.sched_getaffinity(0))))
    seen = watched(*SHORT, prefix=alone)
    insist(seen.last["exit"] == 0 and seen.last["progress"]["projections"] == seen.last["progress"]["planned"], seen.last)
    print("progress: one processor gives a whole record as well")


def reader(seen):
    """The reader takes the newest whole record, and anything else is a ValueError."""
    good, want = seen.data, seen.last
    FILE.write_bytes(good)

    def refused(data):
        try:
            progress.read(data, 5.0)
        except ValueError:
            return True
        return False
    insist(all(refused(d) for d in (b"", good[:-1], good + b"\0", bytes(8192), bytes(range(256)) * 32, b"\xff" * 8192)), "read something that is no file of ours")
    random.seed(30)
    insist(all(refused(random.randbytes(8192)) for _ in range(200)), "read random bytes")
    slot = 4096 * (want["records"] % 2)
    older = progress.read(good[:slot] + bytes(4096) + good[slot + 4096:])
    insist(older["records"] == want["records"] - 1, older)
    for at in range(SIZE):
        torn = bytearray(good)
        torn[slot + at] ^= 1 << at % 8
        insist(progress.read(bytes(torn)) == older, "a changed record was read", at)
    # Numbers that no run writes, under a checksum that fits.
    words = list(struct.unpack_from(f"<{progress.WORDS}Q", good, slot))
    whole = 0
    for at in range(progress.WORDS - 1):
        for value in (0, 2 ** 63, 2 ** 64 - 1):
            changed = words[:-1]
            changed[at] = value
            record = struct.pack(f"<{progress.WORDS}Q", *changed, progress.checksum(changed))
            try:
                row = progress.read(record.ljust(4096, b"\0") + bytes(4096), 5.0)
                insist(len(json.dumps(row, allow_nan=False)) < 32768, row)
                whole += 1
            except ValueError:
                pass
    text = Path("progress.py").read_text()
    ast.parse(text, feature_version=(3, 9))
    bare = types.ModuleType("bare")
    exec(compile(text, "progress", "exec"), vars(bare))
    insist(bare.read(good) == want and "bare" not in sys.modules, "needs more than its text")
    shown = subprocess.run([sys.executable, "-IB", "progress.py", FILE], capture_output=True, check=True)
    insist(json.loads(shown.stdout) == want, shown)
    for args in ([], ["nowhere"], [FILE, "--later"], ["full"]):
        insist(subprocess.run([sys.executable, "-IB", "progress.py", *args], capture_output=True).returncode == 1, args)
    # A live look at a run that hangs.
    live = {}

    def look():
        if FILE.exists() and FILE.stat().st_size and "launch=40 " in Path("calls.log").read_text():
            live.update(json.loads(subprocess.run([sys.executable, "-IB", "progress.py", FILE, "--now"], capture_output=True, check=True).stdout))
        return bool(live)
    launch = places(seen)[0][40]
    after = cut_off(SHORT, signal.SIGKILL, look, {"FAKE_CUDA_FAULT": f"{launch + 1} hang 0"})
    live, after = live["in_flight"], after["in_flight"]
    insist(without(live) == without(after) and 0 < live["for_s"] <= after["for_s"], live, after)
    print(f"progress: the reader takes no garbage, {SIZE} changed records fall back to the older one, {whole} odd but whole records stay "
          "bounded JSON, and it loads from its bare text")


def shape():
    """A large output head, whose replay takes long enough to be seen halfway."""
    root = Path("head")
    root.mkdir()
    rows, inputs, code, base = 65536, 512, 8, 1 << 40
    streams = rows // 16 * (inputs // 16) * WORDS[code] * 4
    with (root / "model-00001-of-00010.safetensors").open("wb") as f:
        f.write(random.Random(1).randbytes(streams) + struct.pack("<f", 0.03) * rows + bytes((inputs + rows) // 8))
        size = f.tell()
    scales, signs = base + streams, base + streams + 4 * rows
    (root / "index").write_text(f"nano1 1 0 {size}" + " 0" * 9 + f"\nmatrix P {rows} {inputs} {WORDS[code]} {UNITS[code]} {base} {scales} "
                                f"{signs} {signs + inputs // 8} 0\n")
    seen = watched("matrix", root / "index", root, "matrix", data=struct.pack("<f", 0.5) * inputs)
    adds_up(seen)
    steps = {phase: sorted({r["in_flight"]["done"] for r in seen.records if r["in_flight"] and r["in_flight"]["phase"] == phase}) for phase in ("upload", "replay")}
    insist(len(steps["replay"]) > 3 and steps["replay"][0] == 0 and steps["replay"][-1] < rows and all(s % 128 == 0 for s in steps["replay"]), steps)
    insist(steps["upload"][-1] == inputs and 0 < steps["upload"][0] < inputs, steps)
    insist(all(r["in_flight"]["layer"] is r["in_flight"]["stage"] is None and r["layers"] == [] for r in seen.records[:-1]), "a single matrix has no layer")
    insist({r["in_flight"]["matrix"] for r in seen.records[:-1] if r["in_flight"]["call"]} == {0}, "another matrix")
    insist(seen.last["progress"]["planned"] == 0, seen.last)
    print(f"progress: one matrix of {rows} x {inputs}, {len(steps['replay'])} looks at its replay and {len(steps['upload'])} at its loads, "
          f"{seen.last['progress']['loaded_bytes']} bytes loaded as the driver counted them")


def main():
    started = time.monotonic()
    Path("watch.c").write_text(WATCH)
    subprocess.run(["clang", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "watch.c", "-o", "watch.so"], check=True)
    vector = struct.pack("<128f", *(0.01 * i for i in range(128)))
    long = ["trace", *FILES, ",".join(str(37 * i % 256) for i in range(19)), "250", "3,3"]
    small = ["--bank", 28480, "trace", *FILES, "7,15,3", "9"]
    made = ["generate", *FILES, "7,9,11", 4, 13, "0.85", "0.92"]
    unchanged([(SHORT, b""), (["--unchecked", *SHORT], b""), (small, b""), (made, b""), (["matrix", *FILES[1:], "lm_head"], vector)])
    seen = watched(*SHORT)
    unnamed = 0
    for run, groups in ((seen, [(1, True), (1, True)]), (watched(*long), [(19, True), (1, True), (2, True)]), (watched(*small), [(3, True), (1, True)]),
                        (watched(*made), [(3, True)] + 4 * [(1, True)]), (watched("--unchecked", *SHORT), [(1, True), (1, True)])):
        unnamed += in_flight(run, groups)
        adds_up(run)
        insist(recorded(run.data, run.run, FILES[0], [n for n, _ in groups], len(groups)) == run.last)
    # More tokens than go through the layers together: the scores come once.
    many = watched("trace", *FILES, ",".join(str(i) for i in range(70)))
    in_flight(many, [(64, False), (6, True)])
    adds_up(many)
    recorded(many.data, many.run, FILES[0], [64, 6], 1)
    print(f"progress: every record of 6 runs agrees with the driver's log and the decoder's order. {unnamed} projections of routed experts "
          "in five of them, none named")
    shape()
    hangs(seen)
    killed(seen)
    broken_writes(seen)
    stops(seen)
    pacing()
    refusals()
    one_processor()
    reader(seen)
    print(f"ok: progress in {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
