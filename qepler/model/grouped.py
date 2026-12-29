"""Offline only. Check real submission order and output bytes, never infer hardware timing from the interpreter."""
import re
import subprocess
from pathlib import Path

import progress
from verify import WORDS, card, calls, insist, scalar
from verify_progress import recorded


def groups(run, width=None, *, exact=False):
    """Each window is bounded by host queries. A serial projection has four launches in its window."""
    input_name = "fitq_compat_input" if exact else "fitq_input"
    project_prefix = "fitq_compat_project_" if exact else "fitq_project_"
    windows = []
    seen, count = [], 0
    for n, line in enumerate(re.findall(r"^cu\w+.*", run.log, re.M), 1):
        if line.startswith("cuLaunchKernel "):
            die, stream = re.search(r"die=(\d).* stream=(\w+)", line).groups()
            job = run.launches[count]
            insist(job.die == int(die), line, job)
            seen.append((n, stream, job))
            count += 1
        elif line.startswith("cuEventQuery ") and seen:
            if len(seen) != 4:
                insist(len(seen) % 4 == 0 and len(seen) >= 8, seen)
                if width is not None:
                    insist(len(seen) == 4 * width, seen)
                windows.append((seen, n))
            seen = []
        elif seen:
            insist(line.startswith(("cuCtxSetCurrent ", "cuEventRecord ")), "intervening driver work", line)
    insist(count == len(run.launches) and not seen, count, len(run.launches))
    for batch, _ in windows:
        size = len(batch) // 4
        for die in (0, 1):
            work = [(stream, job) for _, stream, job in batch if job.die == die]
            inputs, outputs = work[:size], work[size:]
            insist(len(outputs) == size and len({s for s, _ in inputs}) == size, "shared expert stream", work)
            for (s, x), (t, y) in zip(inputs, outputs, strict=True):
                insist(s == t and x.func == input_name and y.func.startswith(project_prefix), x, y, s, t)
    return windows


def exercise(files, width, large=False, *, exact=False):
    input_name = "fitq_compat_input" if exact else "fitq_input"
    mode = ["--exact"] if exact else []
    args = ["trace", *files, "7"]
    ref_args = ["compat" if exact else "trace", *files, "7"]
    ordinary = card(*mode, *args, timeout=600)
    grouped = [*mode, "--group-experts", *args]
    path = Path(f"group-{'exact-' if exact else ''}{width}.progress")
    trial = card("--progress", path, *grouped, timeout=600)
    insist(trial.out == ordinary.out == scalar(*ref_args), "scores or decoder state changed")
    insist(trial.work == ordinary.work and trial.work[1] > 0, trial.work, ordinary.work)
    insist(len(ordinary.launches) == len(trial.launches) == 4 * trial.work[0], trial.work)
    insist(not groups(ordinary, width, exact=exact), "serial baseline was grouped")
    batches = groups(trial, width, exact=exact)
    insist(len(batches) == 2, "one batch for each routed layer", len(batches))
    recorded(path.read_bytes(), trial, files[0], [1], 1, combined=len(batches) * (width - 1), exact=exact)
    for batch, _ in batches:
        if large:
            insist(all(j.grid == (32 if j.func == input_name else 3) for _, _, j in batch), "wrong expert size", batch)
            insist(len({j.func for _, _, j in batch}) > 2, "only one weight format")
    print(f"experts{' (exact)' if exact else ''}: {len(batches)} groups of {width}, {4 * width} launches before polling, {trial.work[1]} rows checked, "
          f"{len(trial.out)} bytes identical to serial and scalar")
    if large:
        return
    first, wait = batches[0]
    lines = re.findall(r"^cu\w+", trial.log, re.M)
    # Creation happens lazily, after work on both dies. Any error from here on must quarantine.
    for at in [lines.index("cuStreamCreate", lines.index("cuLaunchKernel")) + 1,
               lines.index("cuEventCreate", lines.index("cuLaunchKernel")) + 1,
               first[0][0], first[-1][0], lines.index("cuEventRecord", first[0][0]) + 1, wait, wait + 2]:
        failed = card(*grouped, want=3, env={"FAKE_CUDA_FAULT": f"{at} refuse 999"})
        insist(calls(failed.log) == at and b"999" in failed.err, at, failed.err, failed.log[-300:])
    positions = []
    for i, (_, _, job) in enumerate((first[2 * width], first[-1])):
        record = Path(f"flip-{'exact-' if exact else ''}{i}.progress")
        failed = card("--progress", record, *grouped, want=1, env={"FAKE_CUDA_FLIP": f"{job.number} 0 0"})
        insist(b"Mismatch" in failed.err and "flipped bit" in failed.log, job, failed.err)
        row = progress.read(record.read_bytes())
        stop = row["stopped_in"]
        insist(row["exit"] == 1 and stop["matrix"] is None and stop["format"] is None, row)
        positions.append(stop["call"])
    insist(positions[1] - positions[0] == width - 1, positions)
    pending = card(*grouped, env={"FAKE_CUDA_PENDING": "2"})
    insist(pending.out == trial.out and len(groups(pending, width, exact=exact)) == len(batches), pending.err)
    bank = 16 + int(re.search(rb"largest half (\d+)", card("check", *files[:2]).out)[1])
    # Reconsider the remaining experts after eviction. Count only batches actually submitted.
    tight = Path(f"tight-{'exact-' if exact else ''}.progress")
    short = card("--progress", tight, "--bank", bank, *mode, "--group-experts", *args[:-1], "7,15,3")
    insist(short.work[3] > 0 and short.out == scalar(*ref_args[:-1], "7,15,3"), short.work)
    widths = [len(batch) // 4 for batch, _ in groups(short, exact=exact)]
    insist(set(widths) == {2, 3}, "expected partial and full groups", widths)
    recorded(tight.read_bytes(), short, files[0], [3], 1, combined=sum(widths) - len(widths), exact=exact)
    generate = [*mode, "generate", *files, "7,15", "3", "13", "0.85", "0.92"]
    insist(card(*mode, "--group-experts", *generate[len(mode):]).out == card(*generate).out, "changed sampling")
    print(f"experts{' (exact)' if exact else ''}: either die corrupted and seven driver failures withheld output, delayed fences, eviction and sampling checked")


def published():
    root = Path("ten")
    root.mkdir()
    subprocess.run(["./wide", "fixture", root, "174", *map(str, WORDS)], check=True, timeout=300)
    exercise([root / "config.json", root / "index", root], 10, large=True)
