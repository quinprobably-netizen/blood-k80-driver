#!/usr/bin/env python3
"""Checks the offline guard of layer2/hwmon from outside, in ../../box.sh. check.sh runs it.

  guard_check.py PACKAGE EVIDENCE BINARY   evidence, the command line, the latch, and random traces
                                           against a second implementation of the policy
  guard_check.py PACKAGE --mutants         plants one mistake at a time and sees that a test notices
"""
import fcntl
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BOOT = "11111111-2222-4333-8444-555555555555"
DIES = ("0000:03:00.0", "0000:04:00.0")
MS = 1_000_000
T0 = 7_000_000_000
CAPS = (97_000_000, 111_000_000)


def fail(message):
    print(f"FAILED: {message}", file=sys.stderr, flush=True)
    sys.exit(1)


def expect(ok, message):
    if not ok:
        fail(message)


# --- Where the limits come from

def check_evidence(package, evidence):
    """The shipped configs are exactly the numbers of Layer 1, read out of its sources."""
    limits, pace, supervisor, profile, camp2 = (
        (evidence / name).read_text() for name in ("limits.blood", "pace.blood", "supervisor.blood", "profile.blood", "camp2.md"))

    def number(text, pattern):
        found = re.findall(pattern, text)
        expect(len(found) == 1, f"evidence: {len(found)} matches for {pattern}")
        return int(found[0].replace("_", ""))

    def line(text, wanted):
        expect(wanted in text, f"evidence: '{wanted}' is gone")

    stops = [int(x) for x in re.findall(r"Limit \{ cap: \d+, milliwatts: (\d+) \}", limits)]
    board = number(limits, r"BOARD_MILLIWATTS: u32 = (\d+)")
    t0, t1 = number(pace, r"die0: i64 = (\d+)"), number(pace, r"die1: i64 = (\d+)")
    for wanted in ("let t_sum = least(t.die0 + t.die1, 200000)", "let band0 = t0 - 2000.0", "let band1 = t1 - 2000.0",
                   "let band_sum = t_sum.to_f64() - 4000.0", "let halve0 = least(94500, t.die0 + 4500)",
                   "let halve1 = least(108500, t.die1 + 4500)", "let halve_sum = least(202000, t_sum + 8000)",
                   "let idle_cap = least(44, most(35, (standby / 1.10).to_i64()))", "if temp >= 68 ||", "if temp <= 63 {",
                   "temp == 66 && step % 8 == 0", "let next = most(5, previous / 2)", "if cut_power > 0 { s.hold = 5 }"):
        line(pace, wanted)
    total = min(t0 + t1, 200000)
    standby = min((t0 - 59500) / 630, (t1 - 73000) / 660)
    period = number(supervisor, r"PERIOD_NS: u64 = ([\d_]+)") // MS
    step = period * number(supervisor, r"SAMPLES_PER_STEP: u64 = (\d+)")

    def ladder(unit, *rungs):
        return dict(zip(("hold", "trim", "halve", "stop"), (r * unit for r in rungs)))

    want = {
        "schema": "k80-guard-config/1",
        "heat_millicelsius": ladder(1000, 64, 66, 68, number(limits, r"CELSIUS: u32 = (\d+)")),
        "die0_microwatts": ladder(1000, t0 - 2000, t0, min(94500, t0 + 4500), stops[0]),
        "die1_microwatts": ladder(1000, t1 - 2000, t1, min(108500, t1 + 4500), stops[1]),
        "board_microwatts": ladder(1000, total - 4000, total, min(202000, total + 8000), board),
        "stale_ms": number(supervisor, r"STALE_NS: u64 = ([\d_]+)") // MS,
        "step_ms": step,
        "settle_ms": 5 * step,
        "warm_samples": number(supervisor, r"WARM: u64 = (\d+)"),
        "start_pace_percent": number(supervisor, r"FIRST_PACE: i64 = (\d+)"),
        "max_pace_percent": min(44, max(35, int(standby / 1.10))),
        "require_enforced_cap": False,
        "require_ecc": True,
        "corrected_rise_max": 0,
        "ecc_baseline": {},
    }
    for die in (0, 1):
        row = re.findall(rf"^\| {die} \| GPU-\S+ \| (\d+)/0 \| (\d+)/(\d+) \| (\d+)/(\d+) \| No \|$", camp2, re.M)
        expect(len(row) == 1, f"evidence: no Camp 2 memory-error row for die {die}")
        names = ("volatile_corrected", "lifetime_dram_corrected", "lifetime_dram_uncorrected", "retired_single_bit", "retired_double_bit")
        want["ecc_baseline"][f"die{die}"] = dict(zip(names, map(int, row[0])))
    expect(number(profile, r"DIE1_MAX_SBE: u64 = (\d+)") == 8, "evidence: the corrected-error allowance changed")
    card = json.loads((package / "guard-camp2-card.json").read_text())
    expect(card == want, f"guard-camp2-card.json differs from the evidence:\n{card}\n{want}")
    plain = json.loads((package / "guard-no-ecc.json").read_text())
    expect(plain == {**want, "require_ecc": False, "ecc_baseline": None}, "guard-no-ecc.json differs from the evidence")
    print("evidence: both configs match limits, pace, supervisor and the Camp 2 record")
    return want


# --- Captures

class Capture:
    """One capture on disk. `samples` are (began, ended, (mC0, mC1), (uW0, uW1)), with None for no power file.
    `caps` has (uW0, uW1) for each sample, None for no cap file.

    A capture that is already at `root` is written over. Snapshots past the last sample stay and nothing reads them."""

    def __init__(self, root, samples, end=None, ecc=None, caps=None):
        self.root, self.capped = root, caps is not None
        root.mkdir(parents=True, exist_ok=True)
        fixed = {}
        for name, text in (("vendor", "0x10de\n"), ("device", "0x102d\n"), ("name", "nouveau\n")):
            fixed[name] = root / f"same-{name}"
            fixed[name].write_text(text)
        lines = [{"schema": "k80-hwmon-trace/1", "boot_id": BOOT, "die0": DIES[0], "die1": DIES[1]}]
        for i, (began, ended, heat, power) in enumerate(samples):
            for die in (0, 1):
                device = root / "samples" / f"{i:06d}" / DIES[die]
                chip = device / "hwmon" / f"hwmon{die}"
                if not chip.exists():
                    chip.mkdir(parents=True)
                    os.link(fixed["vendor"], device / "vendor")
                    os.link(fixed["device"], device / "device")
                    os.link(fixed["name"], chip / "name")
                (chip / "temp1_input").write_text(f"{heat[die]}\n")
                if power[die] is None:
                    (chip / "power1_input").unlink(missing_ok=True)
                else:
                    (chip / "power1_input").write_text(f"{power[die]}\n")
                if caps is None or caps[i][die] is None:
                    (chip / "power1_cap").unlink(missing_ok=True)
                else:
                    (chip / "power1_cap").write_text(f"{caps[i][die]}\n")
            lines.append({"seq": i, "began_ns": began, "ended_ns": ended})
        lines.append({"end_ns": samples[-1][1] if end is None else end, "records": len(samples)})
        write_lines(root / "trace.jsonl", lines)
        self.ecc = None
        if ecc is not None:
            self.ecc = root / "ecc.jsonl"
            head = {"schema": "k80-ecc-capture/1", "boot_id": BOOT, "die0": DIES[0], "die1": DIES[1], "source": "synthetic"}
            write_lines(self.ecc, [head, *ecc, {"end_ns": 0, "records": len(ecc)}])

    def file(self, sample, die, name):
        return self.root / "samples" / f"{sample:06d}" / DIES[die] / "hwmon" / f"hwmon{die}" / name


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def tree(root):
    """Everything below a directory that a write would change."""
    return sorted((str(p.relative_to(root)), p.lstat().st_mtime_ns, p.lstat().st_size) for p in root.rglob("*"))


class Guard:
    def __init__(self, binary, work, config):
        self.binary, self.work, self.config = str(binary), work, config
        self.latch = work / "latch"

    def call(self, *args):
        return subprocess.run([self.binary, *map(str, args)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)

    def arm(self):
        self.latch.unlink(missing_ok=True)
        done = self.call("latch-init", self.latch)
        expect(done.returncode == 0 and not done.stdout and not done.stderr, f"latch-init: {done}")

    def arguments(self, capture):
        ecc = ["--ecc", capture.ecc] if capture.ecc else []
        return ["replay", "--root", capture.root, "--config", self.config, "--latch", self.latch, *ecc, "--steps", *DIES]

    def replay(self, capture, code):
        done = self.call(*self.arguments(capture))
        expect(done.returncode == code, f"replay exit {done.returncode}, want {code}: {done.stdout[-600:]} {done.stderr}")
        if code in (1, 2):
            expect(not done.stdout and done.stderr, f"a refused replay printed {done.stdout!r}")
            return done.stderr
        expect(bool(done.stderr) == (code == 3), f"stderr on exit {code}: {done.stderr!r}")
        report = json.loads(done.stdout)
        expect(report["authorized"] is False and report["lease_written"] is False, "the report grants something")
        expect(capture.capped or report["power_cap_enforced"] is False, "a cap that no snapshot has")
        return report


def steady(n, heat=(45000, 40000), power=(80_000_000, 90_000_000)):
    return [(T0 + i * 100 * MS, T0 + (i * 100 + 10) * MS, heat, power) for i in range(n)]


def errors(card, times):
    baseline = {die: {**counts, "volatile_uncorrected": 0, "retired_pending": 0} for die, counts in card["ecc_baseline"].items()}
    return [{"at_ns": at, **json.loads(json.dumps(baseline))} for at in times]


def check_command_line(binary, package, work, card):
    plain, strict = package / "guard-no-ecc.json", package / "guard-camp2-card.json"
    guard = Guard(binary, work, plain)

    cap = Capture(work / "good", steady(40))
    guard.arm()
    before = tree(cap.root)
    good = guard.replay(cap, 0)
    expect(good["verdict"] == "no_trip" and good["trip"] is None and good["latch_saved"] is True, f"good trace: {good}")
    expect(good["ecc"]["status"] == "missing" and len(good["ecc"]["missing"]) == 14 and good["ecc"]["last"] is None, f"absent ECC: {good['ecc']}")
    expect({"ecc_counters", "retired_pages", "power_cap_enforcement"} <= set(good["hwmon_missing"]), "hwmon gaps are not listed")
    expect(tree(cap.root) == before, "the replay changed the capture")
    expect(sorted(p.name for p in work.iterdir()) == ["good", "latch", "latch.lock"], "the replay left other files behind")
    expect(guard.replay(cap, 0) == good, "the same replay gave another report")
    expect(guard.call("latch-init", guard.latch).returncode == 1, "latch-init overwrote a latch")

    # The shipped card config: nouveau alone is refused, and the separate capture satisfies it.
    guard.config = strict
    expect(guard.replay(cap, 3)["trip"]["reason"] == "ecc_missing", "required ECC was not missed")
    guard.arm()
    cap = Capture(work / "ecc", steady(10), ecc=errors(card, [T0 + i * 200 * MS for i in range(5)]))
    report = guard.replay(cap, 0)
    expect(report["ecc"]["status"] == "complete" and report["ecc"]["claimed_source"] == "synthetic", f"ECC: {report['ecc']}")
    expect(report["ecc"]["last"]["die1"]["lifetime_dram_uncorrected"] == 161 and set(report["ecc"]["die1_rise"].values()) == {0}, "ECC deltas")
    # A policy that relies on a cap goes by what each snapshot says.
    capped = json.loads(strict.read_text()) | {"require_enforced_cap": True, "enforced_cap": {"die0_microwatts": CAPS[0], "die1_microwatts": CAPS[1]}}
    guard.config = work / "capped.json"
    guard.config.write_text(json.dumps(capped))
    ecc = errors(card, [T0 + i * 200 * MS for i in range(5)])
    guard.arm()
    report = guard.replay(Capture(work / "capped", steady(10), ecc=ecc, caps=[CAPS] * 10), 0)
    expect(report["power_cap_enforced"] is True and "power_cap_enforcement" not in report["hwmon_missing"], f"caps: {report}")
    guard.arm()
    report = guard.replay(Capture(work / "capped", steady(10), ecc=ecc, caps=[CAPS] * 6 + [(CAPS[0], CAPS[1] - 1)] * 4), 3)
    expect((report["trip"]["reason"], report["trip"]["sample"]) == ("cap_changed", 6), f"moved cap: {report['trip']}")
    expect(report["power_cap_enforced"] is True, "the report isn't about the first snapshot")
    guard.arm()
    expect(guard.replay(Capture(work / "capped", steady(10), ecc=ecc), 3)["trip"]["reason"] == "cap_unsupported", "a missing cap was not missed")
    guard.config = strict
    # A later record can report a fault, never repair the age of a previous sample.
    sample = [(1100*MS, 1110*MS, (43000, 44000), (70_000_000, 71_000_000))]
    for first, when in ((711, 1160), (710, 1160), (710, 1161), (700, 6000)):
        guard.arm()
        cap = Capture(work / "at_end", sample, end=1160*MS, ecc=errors(card, [first*MS, when*MS]))
        if first == 711:
            expect(guard.replay(cap, 0)["trip"] is None, "reading on boundary did not count")
        else:
            trip = guard.replay(cap, 3)["trip"]
            expect(trip["reason"] == "ecc_stale" and trip["at_ns"] == 1160*MS, "future reading masked stale ECC")
    guard.arm()
    records = errors(card, [1100*MS, 1200*MS])
    records[-1]["die0"]["volatile_uncorrected"] = 1
    cap = Capture(work / "after_end", sample, end=1160*MS, ecc=records)
    expect(guard.replay(cap, 3)["trip"]["reason"] == "ecc_rose", "late ECC fault ignored")
    guard.config = plain

    # A trip outlives the process, the fault and a second attempt.
    cap = Capture(work / "hot", steady(10))
    cap.file(4, 0, "temp1_input").write_text("70000\n")
    guard.arm()
    hot = guard.replay(cap, 3)
    expect(hot["trip"]["reason"] == "overheated" and hot["trip"]["sample"] == 4 and hot["last_pace_percent"] == 0, f"hot: {hot['trip']}")
    expect([s["pace_percent"] for s in hot["steps"]][4:] == [0] * 6, "work was allowed after the trip")
    cap.file(4, 0, "temp1_input").write_text("45000\n")
    saved = guard.latch.read_bytes()
    again = guard.replay(cap, 3)
    expect(again["verdict"] == "latched" and again["trip"] == hot["trip"] and again["samples"] == 0, f"the latch did not hold: {again}")
    expect(guard.latch.read_bytes() == saved, "the latch file changed after the trip")

    # A sensor nobody may read.
    guard.arm()
    os.chmod(cap.file(7, 1, "power1_input"), 0)
    report = guard.replay(cap, 3)
    expect(report["trip"]["reason"] == "sensor_failed" and "denied" in report["trip"]["detail"], f"unreadable: {report['trip']}")

    # Killed in the middle: the latch was marked before the first sample, so the next replay refuses.
    slow = Capture(work / "slow", steady(3000))
    guard.arm()
    p = subprocess.Popen([guard.binary, *map(str, guard.arguments(slow))], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 30
    while b"replaying" not in guard.latch.read_bytes() and time.monotonic() < deadline:
        pass
    p.send_signal(signal.SIGKILL)
    expect(p.wait() == -signal.SIGKILL, "the replay ended before it could be killed")
    report = guard.replay(slow, 3)
    expect(report["verdict"] == "latched" and report["trip"]["reason"] == "interrupted", f"after a kill: {report['trip']}")
    guard.arm()
    began = time.monotonic()
    expect(guard.replay(slow, 0)["samples"] == 3000, "3000 samples")
    print(f"3000 samples replayed in {time.monotonic() - began:.2f} s")

    # Two replays can't share a latch, and one that can't be written stops the replay before it starts.
    with open(f"{guard.latch}.lock", "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expect("another replay" in guard.replay(slow, 1), "a second replay got the latch")
    shut = work / "shut"
    shut.mkdir()
    guard.latch = shut / "latch"
    guard.arm()
    os.chmod(shut, 0o500)
    expect("latch" in guard.replay(slow, 1), "a replay without a writable latch")
    os.chmod(shut, 0o700)
    guard.latch = work / "never-made"
    expect("latch-init" in guard.replay(slow, 1) and not guard.latch.exists(), "a missing latch let the replay start")
    expect(not (work / "never-made.lock").exists(), "a mistyped latch path left a file")

    for args in (["replay"], ["replay", "--root", "/x", *DIES], ["latch-init"], ["latch-init", "a", "b"], ["latch-clear", "a"]):
        done = guard.call(*args)
        expect(done.returncode == 2 and "usage:" in done.stderr and not done.stdout, f"usage: {args} {done}")
    print("command line: reports, exit codes, latch, kill, lock and unwritable latch: ok")


# --- A second implementation of the policy, written from the README

def model(config, samples, end, ecc, caps):
    """Answers (pace after each sample, trip reason or None, index of the tripping sample or None)."""
    stale, step, settle = (config[k] * MS for k in ("stale_ms", "step_ms", "settle_ms"))
    zones = ("hold", "trim", "halve", "stop")
    paces, trip = [], None
    ecc = list(ecc or [])
    needed = config["require_ecc"] or bool(ecc)
    seen = None
    pace, streak, moved, clear_from, zone_before = 0, 0, 0, None, 0

    def judge_ecc(record):
        nonlocal seen
        if seen is not None and record["at_ns"] - seen["at_ns"] >= stale:
            return "ecc_stale"
        for die in ("die0", "die1"):
            base = {**config["ecc_baseline"][die], "volatile_uncorrected": 0, "retired_pending": 0}
            for name in ("volatile_corrected", "volatile_uncorrected", "lifetime_dram_corrected", "lifetime_dram_uncorrected",
                         "retired_single_bit", "retired_double_bit", "retired_pending"):
                now, old = record[die][name], base[name] if seen is None else seen[die][name]
                if now < base[name] or now < old:
                    return "ecc_regressed"
                if now - base[name] > (config["corrected_rise_max"] if name.endswith("_corrected") else 0):
                    return "ecc_rose"
        seen = record
        return None

    def judge(i):
        nonlocal pace, streak, moved, clear_from, zone_before
        began, ended, heat, power = samples[i]
        if i and began < samples[i - 1][1]:
            return "clock_regressed"
        if ended - began >= stale:
            return "sample_stale"
        if i and ended - samples[i - 1][0] >= stale:
            return "sample_gap"
        if needed and seen is None:
            return "ecc_missing"
        if needed and ended - seen["at_ns"] >= stale:
            return "ecc_stale"
        for die in (0, 1) if config["require_enforced_cap"] else ():
            if caps[i][die] is None:
                return "cap_unsupported"
            if caps[i][die] != config["enforced_cap"][f"die{die}_microwatts"]:
                return "cap_changed"
        if None in power:
            return "power_unsupported"
        signals = [("overheated", max(heat), config["heat_millicelsius"]), ("die_power", power[0], config["die0_microwatts"]),
                   ("die_power", power[1], config["die1_microwatts"]), ("board_power", sum(power), config["board_microwatts"])]
        for reason, value, rungs in signals:
            if value >= rungs["stop"]:
                return reason
        zone = max(sum(value >= rungs[z] for z in zones) for _, value, rungs in signals)
        clear_from = (began if clear_from is None else clear_from) if zone == 0 else None
        rising, zone_before = zone > zone_before, zone
        if pace == 0:
            streak = streak + 1 if zone == 0 else 0
            if streak >= config["warm_samples"]:
                pace, moved = config["start_pace_percent"], began
            return None
        wanted, due = pace, began - moved >= step
        if zone == 3 and (rising or due):
            wanted = max(5, pace // 2)
        elif zone == 2 and (rising or due):
            wanted = max(5, pace - 2)
        elif zone == 0 and due and began - clear_from >= settle:
            wanted = min(config["max_pace_percent"], pace + 1)
        if wanted != pace:
            pace, moved = wanted, began
        return None

    at = None
    for i, sample in enumerate(samples):
        while trip is None and ecc and ecc[0]["at_ns"] <= sample[1]:
            trip = judge_ecc(ecc.pop(0))
        if trip is None:
            trip = judge(i)
            at = i if trip else None
        paces.append(0 if trip else pace)
    while trip is None and ecc and ecc[0]["at_ns"] <= end:
        trip = judge_ecc(ecc.pop(0))
    if trip is None and end - samples[-1][0] >= stale:
        trip = "sample_gap"
    if trip is None and needed and end - seen["at_ns"] >= stale:
        trip = "ecc_stale"
    while trip is None and ecc:
        trip = judge_ecc(ecc.pop(0))
    return paces, trip, at


def random_trace(rng, card):
    """A walk that spends most of its time around the rungs. Three traces in five get a planted fault."""
    config = json.loads(json.dumps(card))
    config["require_ecc"] = rng.random() < 0.5
    config["corrected_rise_max"] = rng.choice((0, 3))
    config["warm_samples"] = rng.choice((8, 12))
    n = rng.randint(30, 110)
    now, samples = T0, []
    heat, power = [rng.randint(45, 62), rng.randint(40, 62)], [rng.randint(70, 88), rng.randint(80, 100)]
    drift = rng.choice((-1, 0, 0, 1))
    for i in range(n):
        for die in (0, 1):
            heat[die] = min(max(heat[die] + rng.choice((-1, 0, 0, 0, 1)) + (drift if rng.random() < 0.1 else 0), 35), 69)
            power[die] = min(max(power[die] + rng.randint(-3, 3), 60), (96, 110)[die])
        if rng.random() < 0.08:
            power = [rng.randint(60, 92), rng.randint(70, 100)]
        took = rng.randint(1, 40) * MS + rng.randint(0, MS)
        watts = [p * 1_000_000 + rng.randint(-400_000, 400_000) for p in power]
        samples.append((now, now + took, tuple(h * 1000 for h in heat), tuple(watts)))
        now += took + rng.randint(40, 180) * MS
    end = samples[-1][1] + rng.randint(0, 200) * MS
    ecc = None
    if config["require_ecc"] or rng.random() < 0.5:
        times, at = [], T0 - rng.randint(0, 100) * MS
        while at < end:
            times.append(at)
            at += rng.randint(20, 300) * MS
        ecc = errors(card, times)
    caps = [CAPS] * n if rng.random() < 0.5 else None
    config["require_enforced_cap"] = caps is not None and rng.random() < 0.8
    config["enforced_cap"] = {"die0_microwatts": CAPS[0], "die1_microwatts": CAPS[1]} if caps else None
    if rng.random() < 0.6:
        i = rng.randrange(n)
        began, ended, heat_i, power_i = samples[i]
        kind = rng.choice(("hot", "die", "board", "none", "slow", "gap", "back", "ecc", "cleared", "quiet", "end", "cap", "cap"))
        if kind == "hot":
            samples[i] = (began, ended, (heat_i[0], rng.randint(70, 90) * 1000), power_i)
        elif kind == "die":
            samples[i] = (began, ended, heat_i, (rng.randint(97, 140) * 1_000_000, power_i[1]))
        elif kind == "board":
            samples[i] = (began, ended, heat_i, (96_500_000, 110_500_000))
        elif kind == "none":
            samples[i] = (began, ended, heat_i, (power_i[0], None))
        elif kind in ("slow", "gap") and i:
            shift = rng.randint(200, 600) * MS
            late = [(b + shift, e + shift, h, p) for b, e, h, p in samples[i + 1:]]
            samples[i:] = [(began + (shift if kind == "gap" else 0), ended + shift, heat_i, power_i), *late]
            end += shift
        elif kind == "back" and i:
            samples[i] = (samples[i - 1][1] - 1, ended, heat_i, power_i)
        elif kind == "ecc" and ecc:
            record = rng.choice(ecc)
            name = rng.choice(list(record["die0"]))
            record[rng.choice(("die0", "die1"))][name] += rng.choice((1, 2, 4, 2**32 - 1))
        elif kind == "cleared" and ecc:
            rng.choice(ecc)["die1"]["lifetime_dram_uncorrected"] = 0
        elif kind == "quiet" and ecc:
            del ecc[rng.randint(1, len(ecc)):]
        elif kind == "end":
            end += rng.randint(100, 500) * MS
        elif kind == "cap" and caps:
            caps[i] = rng.choice(((None, CAPS[1]), (CAPS[0], None), (CAPS[0] + 1, CAPS[1]), (CAPS[0], CAPS[1] - 1_000_000)))
    return config, samples, end, ecc, caps


def check_random(binary, work, card, count):
    rng = random.Random(20261227)
    reasons, judged, moves = {}, 0, 0
    config_path = work / "random.json"
    guard = Guard(binary, work, config_path)
    # Every replay flushes its latch three times. The sandbox's own /dev/shm makes that free.
    guard.latch = Path("/dev/shm/latch")
    for i in range(count):
        config, samples, end, ecc, caps = random_trace(rng, card)
        config_path.write_text(json.dumps(config))
        cap = Capture(work / "random", samples, end, ecc, caps)
        paces, trip, at = model(config, samples, end, ecc, caps)
        guard.arm()
        report = guard.replay(cap, 3 if trip else 0)
        got = [s["pace_percent"] for s in report["steps"]]
        reason = report["trip"] and report["trip"]["reason"]
        where = report["trip"] and report["trip"]["sample"]
        expect((got, reason, where) == (paces, trip, at), f"trace {i}: {reason} at {where}, the model says {trip} at {at}\n{got}\n{paces}")
        reasons[trip] = reasons.get(trip, 0) + 1
        judged += report["judged"]
        moves += sum(a != b for a, b in zip(paces, paces[1:]))
    expect(len(reasons) >= 13 and reasons[None] >= count // 4 and moves > 4 * count, f"the random traces are too tame: {reasons}, {moves} pace changes")
    shown = ", ".join(f"{name or 'no trip'} {n}" for name, n in sorted(reasons.items(), key=lambda x: -x[1]))
    print(f"{count} random traces, {judged} samples judged, {moves} pace changes, same pace and same trip as the second implementation: {shown}")


# --- One mistake at a time

MUTANTS = [
    ("guard.blood", "if g.trip is .Some(_) { return g.pass_over() }", "", 1),
    ("guard.blood", "let entered = zone > g.zone", "let entered = false", 1),
    ("guard.blood", "if due && clear_for >=", "if due || clear_for >=", 1),
    ("guard.blood", "clear_for >= g.config.settle_ms * NS_PER_MS", "clear_for >= g.config.step_ms * NS_PER_MS", 1),
    ("guard.blood", "    } else {\n        g.clear_ns = .None\n    }", "    }", 1),
    ("guard.blood", "{ g.warm + 1 } else { 0 }", "{ g.warm + 1 } else { g.warm }", 1),
    ("guard.blood", "hold_to(took < stale", "hold_to(took <= stale", 1),
    ("guard.blood", "hold_to(since < stale,", "hold_to(since <= stale,", 1),
    ("guard.blood", "hold_to(since < stale_ns(g)", "hold_to(since <= stale_ns(g)", 1),
    ("guard.blood", "hold_to(silent < stale_ns(g)", "hold_to(silent <= stale_ns(g)", 1),
    ("guard.blood", "hold_to(age < stale_ns(g)", "hold_to(age <= stale_ns(g)", 1),
    ("guard.blood", "hold_to(last.ended_ns <= s.began_ns", "hold_to(last.began_ns <= s.began_ns", 1),
    ("guard.blood", "zone(std.num.max(t0, t1).to_u64())", "zone(t0.to_u64())", 1),
    ("guard.blood", "c.board_microwatts.zone(sum)", "c.board_microwatts.zone(p0)", 1),
    ("guard.blood", "c.die1_microwatts.zone(p1)", "c.die1_microwatts.zone(p0)", 1),
    ("guard.blood", "if value >= l.stop", "if value > l.stop", 1),
    ("guard.blood", "if corrected { c.corrected_rise_max } else { 0 }", "c.corrected_rise_max", 1),
    ("guard.blood", "hold_to((before ?? floor) <= v", "hold_to(floor <= v", 1),
    ("guard.blood", "hold_to(before is .None, .EccLost", "hold_to(true, .EccLost", 1),
    ("guard.blood", "if !g.config.require_ecc && !g.ecc_given { return }", "if !g.ecc_given { return }", 1),
    ("guard.blood", "hold_to(chip0 == b.die0.hwmon_chip && chip1 == b.die1.hwmon_chip", "hold_to(chip0 == b.die0.hwmon_chip", 1),
    ("guard.blood", "if g.config.require_enforced_cap {", "if false {", 1),
    ("guard.blood", "let .Some(cap) = g.config.enforced_cap else {\n            fail Fault { reason: .CapUnsupported, detail: \"the config relies on an enforced power cap and doesn't say which\" }\n        }",
     "let cap = g.config.enforced_cap ?? EnforcedCap { die0_microwatts: 97000000, die1_microwatts: 111000000 }", 1),
    ("guard.blood", 'check_cap("die 1", b.die1.power_cap_microwatts, cap.die1_microwatts)?', "", 1),
    ("guard.blood", "hold_to(now == want, .CapChanged", "hold_to(now <= want, .CapChanged", 1),
    ("reader.blood", "let capped = die0.power_cap_microwatts is .Some(_) &&", "let capped = die0.power_cap_microwatts is .Some(_) ||", 1),
    ("replay.blood", "if first is .None && reading is .Ok(board) {", "if reading is .Ok(board) {", 1),
    ("replay.blood", "first is .Some(c) && c.power_cap_enforcement", "first is .Some(_)", 1),
    ("replay.blood", "if dir.path != want {", "if false {", 1),
    ("replay.blood", 'check_address("die0", board.die0.pci_dir, in_.address0)?', "", 1),
    ("replay.blood", "    while pending is .Some(r) {\n        g.ecc_record(r)", "    while pending is .Some(_) {", 1),
    ("replay.blood", "if line.seq != g.samples {", "if false {", 1),
    ("replay.blood", "if in_.ecc_given { let _ended = in_.ecc.end()? }", "", 1),
    ("replay.blood", "address0 < address1", "address0 != address1", 1),
    ("latch.blood", ".Replaying => .Some(latch_trip(.Interrupted, \"an earlier replay on '$path' never saved its result\"))", ".Replaying => .None", 1),
    ("latch.blood", "if file.schema != LATCH_SCHEMA {", "if false {", 1),
    ("latch.blood", "demand(!taken,", "demand(true,", 1),
    ("latch.blood", "read_regular_bounded_nofollow(path, LATCH_MAX_BYTES)", "read_regular_bounded(path, LATCH_MAX_BYTES)", 1),
    ("capture.blood", 'else { lines.push("") }', "else { }", 1),
    ("capture.blood", "if t.records != at - 1", "if false", 1),
    ("config.blood", "&& l.stop <= ceiling.stop", "", 1),
    ("config.blood", "0 < l.hold && l.hold < l.trim", "0 < l.hold", 1),
    ("config.blood", 'demand(!c.require_ecc || c.ecc_baseline is .Some(_), "config: require_ecc needs an ecc_baseline")?', "", 1),
    ("config.blood", 'demand(!c.require_enforced_cap || c.enforced_cap is .Some(_), "config: require_enforced_cap needs an enforced_cap")?', "", 1),
    ("config.blood", "POWER_MIN_MICROWATTS, DIE1_CAP_MAX)?", "POWER_MIN_MICROWATTS, DIE1_CAP_MAX + 1)?", 1),
]


def check_mutants(package):
    copy = package.parent / "mutant"
    for name, old, new, times in MUTANTS:
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(package, copy, ignore=shutil.ignore_patterns(".blood"))
        path = copy / name
        text = path.read_text()
        expect(text.count(old) == times, f"mutant: {text.count(old)} places for {old!r} in {name}")
        path.write_text(text.replace(old, new))
        done = subprocess.run(["blood", "test", "--engine", "native"], cwd=copy, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
        out = done.stdout + done.stderr
        expect(re.search(r" refused=0$", out, re.M), f"mutant does not compile: {old!r} -> {new!r}\n{out}")
        failed = re.search(r" failed=(\d+) ", out)
        expect(done.returncode != 0 and failed and int(failed[1]) > 0, f"no test noticed {old!r} -> {new!r} in {name}")
        print(f"noticed by {failed[1]}: {name}: {' '.join(old.split())[:90]}", flush=True)
    print(f"{len(MUTANTS)} mutants, all noticed")


def main():
    package = Path(sys.argv[1])
    if sys.argv[2:] == ["--mutants"]:
        return check_mutants(package)
    evidence, binary = Path(sys.argv[2]), Path(sys.argv[3])
    work = package.parent / "guard-work"
    work.mkdir()
    card = check_evidence(package, evidence)
    check_command_line(binary, package, work, card)
    random_work = package.parent / "random-work"
    random_work.mkdir()
    check_random(binary, random_work, card, 150)


main()
