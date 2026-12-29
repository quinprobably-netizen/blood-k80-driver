"""Runs inside ../box.sh, on the scratch copy that check.sh made. Ends with status 1 at the first thing that is wrong."""
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE = "--release" if "--release" in sys.argv else "--dev"
TESTS = {"submission": 75, "queue": 43, "drm_ffi": 15}
KERNELS = ["dequant", "offset", "unsigned_weight", "unsigned_offset"]
SIZES = [1, 33, 257, 1024]
# All that `blood lint` finds here, each once. The first is in the frozen package, which stays as it is. The two others have their only
# caller in engine/resident, and that is no part of this workspace.
KNOWN_LINT = [
    "sm37.Inst: advice lint[large_copy_struct]",
    "queue.Nouveau.start_copies: warning lint[unwired_export]",
    "submission.copy_commands: warning lint[unwired_export]",
]
FAKE = "/fake/nouveau"
SPARE = "--on-the-spare-k80"


def stop(what: str) -> None:
    print(f"FAILED: {what}", flush=True)
    sys.exit(1)


def run(*args: str, cwd: Path = HERE, env: dict | None = None, code: int | None = 0, limit: float = 900) -> subprocess.CompletedProcess:
    p = subprocess.run(args, cwd=cwd, env={**os.environ, **(env or {})}, stdin=subprocess.DEVNULL, capture_output=True, timeout=limit)
    if code is not None and p.returncode != code:
        print(p.stdout.decode(errors="replace")[-6000:], p.stderr.decode(errors="replace")[-6000:], sep="\n")
        stop(f"status {p.returncode} from {' '.join(args)}")
    return p


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digests(path: Path) -> dict[str, str]:
    return {name: value for value, name in (line.split() for line in path.read_text().splitlines())}


def test(package: str, *more: str, cwd: Path = HERE, code: int | None = 0, limit: int = 600) -> tuple[int, int, str]:
    """What names a package also runs every test that reaches into it. An empty name runs them all."""
    p = run("blood", "test", *([f"{package}.*"] if package else []), *more, "--engine", "native", MODE, "--timeout", str(limit), cwd=cwd, code=code)
    out = p.stdout.decode() + p.stderr.decode()
    m = re.search(r"executed=(\d+) passed=(\d+) failed=\d+ skipped=0 refused=0", out)
    return (int(m[1]), int(m[2]), out) if m else (0, 0, out)


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        stop(f"{path}: {text.count(old)} times: {old[:80]}")
    path.write_text(text.replace(old, new))


def link_fake(root: Path) -> None:
    edit(root / "drm_ffi/package.blood", 'c_sources: ["drm_worker.c", "linux_ops.c"]', 'c_sources: ["drm_worker.c", "fake_drm.c"]')


def shorten(root: Path) -> None:
    edit(root / "drm_ffi/linux_kernel.blood", "CALL_LIMIT_MS: u32 = 30000", "CALL_LIMIT_MS: u32 = 300")


def build(entry: str, out: str, cwd: Path = HERE) -> str:
    run("blood", "build", MODE, entry, "-o", f"./{out}", cwd=cwd)
    return str(cwd / out)


def no_devices() -> None:
    for name in ["/dev/dri", "/dev/nvidia0", "/dev/nvidiactl"]:
        if os.path.exists(name):
            stop(f"{name} is visible in here")
    if [n for n in os.listdir("/sys/class/net") if n != "lo"] if os.path.isdir("/sys/class/net") else []:
        stop("there is a network in here")
    print("no /dev/dri, no /dev/nvidia*, no network")


def frozen() -> None:
    for name, value in digests(HERE / "frozen.sha256").items():
        if digest((HERE / name).read_bytes()) != value:
            stop(f"{name} is not the frozen one")
    print("dispatch/ and sm37/ are the frozen files")


def check_and_lint() -> None:
    run("blood", "check")
    # Status 1 stands for a warning, and there are two.
    p = run("blood", "lint", code=1)
    lines = [x for x in (p.stdout + p.stderr).decode().splitlines() if x.strip()]
    # A line starts with the name and the kind. What is known has to be there too, so that nothing stays on the list for good.
    if sorted(x.split(" (", 1)[0] for x in lines) != sorted(KNOWN_LINT):
        stop("lint, not exactly " + ", ".join(KNOWN_LINT) + ":\n" + "\n".join(lines))
    print(f"blood check: ok. blood lint: exactly the {len(KNOWN_LINT)} known findings")


def has_fake(program: str) -> bool:
    """By a text of fake_drm.c, because an optimized program has no symbols left."""
    return b"fake: calls " in Path(program).read_bytes()


def production() -> None:
    """The program as it ships: no fake in it, and it goes to the real kernel."""
    program = build("drm_ffi.main", "real")
    if has_fake(program):
        stop("the program as it ships has something of the fake in it")
    dynamic = run("readelf", "-Wd", program).stdout.decode()
    libs = re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic)
    if not libs or set(libs) - {"libpthread.so.0", "libc.so.6", "libm.so.6", "libgcc_s.so.1"}:
        stop(f"unexpected dependencies in native worker: {libs}")
    imports = run("readelf", "--dyn-syms", "-W", program).stdout
    # Blood's runtime imports dlsym. Reject library loaders, GPU API imports
    # and driver sonames even if an attempted lookup is compiled as a string.
    if (re.search(rb"UND (cu[A-Z]|nvml|dlopen|dlmopen|fake_drm_)", imports)
            or re.search(rb"lib(cuda|nvidia|cudart|nvrtc)[-\.]", Path(program).read_bytes())):
        stop("native worker references a GPU driver library or library loader")
    print(f"native worker: {', '.join(libs)}, no CUDA or NVML imports")
    for device, want in [("/nonexistent", "Refused { 0: 2 }"), ("/dev/null", "Refused { 0: 19 }"), ("/usr", "Refused { 0: 21 }")]:
        p = run(program, "ask", device, code=1)
        if want not in p.stderr.decode() or p.stdout:
            stop(f"ask {device}: {p.stderr.decode()}")
    for args in [[], ["run", "/dev/null", "dequant", "257"], ["run", "/dev/null", "dequant", "0", SPARE],
                 ["run", "/dev/null", "swap", "1", SPARE], ["verify", "/dev/null", "dequant"],
                 ["verify", "/dev/null", "dequant", "256", SPARE], ["verify", "/dev/null", "swap", SPARE]]:
        run(program, *args, code=2)
    print("drm_ffi as it ships: no fake linked, open(2) reaches the real kernel, /dev/null is not taken for nouveau")


def address_lab() -> None:
    # Keep the exception to single-use addresses out of the normal binary.
    lab = HERE.parent / "address-lab"
    shutil.copytree(HERE, lab, ignore=shutil.ignore_patterns(".blood", "real"))
    with (lab / "queue/session.blood").open("a") as f:
        f.write((HERE / "probes/reuse.inc").read_text())
    shutil.copyfile(HERE / "probes/lab.inc", lab / "drm_ffi/main.blood")
    (lab / "drm_ffi/persistent.blood").unlink()
    real = build("drm_ffi.main", "real", lab)
    if has_fake(real) or b"reuse test failed" in (HERE / "real").read_bytes():
        stop("lab and normal builds are mixed")
    for mode in ("rewrite", "rebind"):
        run(str(HERE / "real"), mode, "/dev/null", SPARE, code=2)
        run(real, mode, "/dev/null", code=2)
        run(real, mode, "/dev/null", SPARE, code=1)
    link_fake(lab)
    fake = build("drm_ffi.main", "testlab", lab)
    print(run(sys.executable, "-IB", "probes/addresses.py", fake, limit=45).stdout.decode().strip())


def tests() -> None:
    names = run("blood", "test", "--list").stdout.decode().splitlines()
    for package, count in TESTS.items():
        have = sum(line.startswith(f"{package}.") for line in names)
        if have != count:
            stop(f"{package} has {have} tests, not {count}")
    executed, passed, out = test("")
    if executed != sum(TESTS.values()) or passed != executed:
        stop(f"tests: {out[-3000:]}")
    print(f"tests: {passed} of {executed} passed, " + ", ".join(f"{count} in {package}" for package, count in TESTS.items()))
    executed, passed, out = test("", "-k", "review ")
    if (executed, passed) != (5, 5):
        stop(f"probes: {out[-3000:]}")
    print("probes 1 to 5 of review-queue-v1: 5 of 5 passed, by themselves")


def submission_bytes() -> dict[str, str]:
    program = build("submission.main", "submission_main")
    want = digests(HERE / "submission/reference/expected.sha256") | digests(HERE / "submission/reference/dispatch.sha256")
    seen = 0
    for kernel in KERNELS:
        for lanes in SIZES:
            case = f"{kernel}-{lanes}"
            for part in ["descriptor", "bank", "commands"]:
                data = run(program, part, kernel, str(lanes)).stdout
                seen += 1
                if digest(data) != want[f"{case}.{part}"]:
                    stop(f"{case}.{part}")
                if part == "commands":
                    seen += 1
                    if digest(data[360:384]) != want[f"{case}.methods"]:
                        stop(f"{case}.methods")
            said = run(program, "rehearse", kernel, str(lanes)).stdout.decode().splitlines()
            seen += 1
            # The output is the last line, and the digest is of that line.
            if digest((said[-1] + "\n").encode()) != want[f"{case}.output"]:
                stop(f"{case}.output")
    if seen != len(want):
        stop(f"{seen} files for {len(want)} digests")
    print(f"submission: {seen} descriptors, banks, launch words, command streams and outputs have the digests they had before")
    return want


def layout() -> None:
    program = build("queue.main", "queue_main")
    ours = run(program, "layout").stdout.decode().splitlines()
    ref = HERE / "queue/reference"
    run("cc", "-std=gnu11", "-Wall", "-Werror", "layout.c", "-o", "layout", cwd=ref)
    theirs = run(str(ref / "layout")).stdout.decode().splitlines()
    if ours != theirs or len(ours) != 79:
        stop(f"layout: {len(ours)} lines against {len(theirs)}: {[(a, b) for a, b in zip(ours, theirs) if a != b]}")
    print(f"layout: {len(ours)} lines equal /usr/include/drm/nouveau_drm.h, sha256 {digest(Path('/usr/include/drm/nouveau_drm.h').read_bytes())[:12]}")


COUNTS = re.compile(r"fake: calls (\d+), after hang (\d+), nonsense (\d+), launches (\d+), left: files (\d+), channels (\d+), handles (\d+), card maps (\d+), cpu maps (\d+)")


def launch(program: str, kernel: str, lanes: int, fault: str = "") -> tuple[int, str, str, list[int]]:
    env = {"FAKE_DRM_REPORT": "1"} | ({"FAKE_DRM_FAULT": fault} if fault else {})
    p = run(program, "run", FAKE, kernel, str(lanes), SPARE, env=env, code=None, limit=120)
    said = p.stderr.decode()
    m = COUNTS.search(said)
    if m is None:
        stop(f"no report from {kernel} {lanes} {fault}: status {p.returncode}, {said}")
    return p.returncode, p.stdout.decode(), said, [int(x) for x in m.groups()]


def verify_camp2(program: str) -> int:
    """Independent CPU reference for the inputs in camp2/probe/pointwise.blood."""
    def probe(kernel, extra=None, status=0):
        env = {"FAKE_DRM_REPORT": "1", **(extra or {})}
        p = run(program, "verify", FAKE, kernel, SPARE, env=env, code=status)
        m = COUNTS.search(p.stderr.decode())
        if not m or (status and p.stdout):
            stop(f"verify {kernel}: {p.stdout!r} {p.stderr!r}")
        return p, [int(v) for v in m.groups()]

    for kernel in KERNELS:
        data = bytearray()
        for i in range(256):
            q = (253 + 37*i) % 256
            if not kernel.startswith("unsigned") and q >= 128:
                q -= 256
            x = 2.0 - (i % 32) * 0.25
            data.extend(struct.pack("<f", q*0.5 + x if kernel.endswith("offset") else q*0.5 * x))
        p, n = probe(kernel)
        if p.stdout.decode() != f"{kernel} 256 {digest(data)}\n" or n[1:] != [0, 0, 1, 0, 0, 0, 0, 0]:
            stop(f"Camp 2 mismatch {kernel}: {p.stdout!r} {p.stderr!r}")
        print("native Camp 2 replay:", p.stdout.decode().strip())
        if kernel == "dequant":
            verify_errors(program, n[0], p.stdout)
        for index in (0, 127, 255):
            bad, counts = probe(kernel, {"FAKE_DRM_FLIP": str(index)}, 1)
            if counts[1:] != n[1:] or f"wrong output at lane {index}\n".encode() not in bad.stderr:
                stop(f"one bit changed in {kernel} {index}: {bad.stderr!r}")
        # Even correct output cannot stand as evidence after a failed close.
        bad, _ = probe(kernel, {"FAKE_DRM_FAULT": f"{n[0]-1}:errno:5"}, 1)
        if b"verification failed" not in bad.stderr:
            stop(f"close failure escaped on {kernel}: {bad.stderr!r}")
    for flag in ("FAKE_DRM_GK110B", "FAKE_DRM_WRONG_UNITS"):
        for mode in ("verify", "run"):
            args = ["256"] if mode == "run" else []
            p = run(program, mode, FAKE, "dequant", *args, SPARE, code=1, env={flag: "1", "FAKE_DRM_REPORT": "1"})
            m = COUNTS.search(p.stderr.decode())
            if p.stdout or not m or any(map(int, m.groups()[1:])) or b"WrongCard" not in p.stderr:
                stop(f"{mode} admitted {flag}: {p.stderr!r}")
    print("12 bit flips, 4 late close errors and 4 wrong card reports rejected without output")
    return n[0]


def verify_errors(program: str, calls: int, good: bytes) -> None:
    """A transient EBUSY during polling can recover. No other error may publish."""
    def inject(fault: str) -> int:
        p = run(program, "verify", FAKE, "dequant", SPARE, code=None,
                env={"FAKE_DRM_FAULT": fault, "FAKE_DRM_REPORT": "1"})
        report = COUNTS.search(p.stderr.decode())
        if not report:
            stop(f"verify {fault} missing report: {p.stderr!r}")
        n = [int(x) for x in report.groups()]
        if p.returncode == 1 and not p.stdout and n[1:3] == [0, 0]:
            return 0
        if (p.returncode == 0 and fault.endswith(":errno:16") and p.stdout == good
                and n[0] > calls and n[1:] == [0, 0, 1, 0, 0, 0, 0, 0]):
            return 1
        stop(f"verify {fault}: status {p.returncode}, {p.stdout!r} {p.stderr!r}")

    faults = [f"{i}:errno:{err}" for err in (4, 5, 16, 19) for i in range(calls)]
    with ThreadPoolExecutor(4) as pool:
        recovered = sum(pool.map(inject, faults))
    print(f"verify: {len(faults)} errors, {recovered} busy retries with exact output, {len(faults) - recovered} refused with empty stdout")


def ffi(want: dict[str, str]) -> None:
    program = build("drm_ffi.main", "fake")
    if not has_fake(program):
        stop("the fake is not where has_fake looks for it")
    checked_calls = verify_camp2(program)
    print(run(sys.executable, "-IB", "probes/persistent.py", program, limit=150).stdout.decode().strip())
    print(run(sys.executable, "-IB", "probes/exchanges.py", program, limit=150).stdout.decode().strip())
    calls = 0
    for kernel in KERNELS:
        for lanes in SIZES:
            code, out, said, n = launch(program, kernel, lanes)
            if code != 0 or digest(out.encode()) != want[f"{kernel}-{lanes}.output"]:
                stop(f"{kernel} {lanes} through the worker: status {code}, {said}")
            if n[1:] != [0, 0, 1, 0, 0, 0, 0, 0]:
                stop(f"{kernel} {lanes}: {said}")
            calls = n[0]
    print(f"drm_ffi: 16 launches through Blood, the worker thread and the fake device, each output has its digest, {calls} calls in one, nothing left over")

    # The limit as it ships takes half a minute, so one run of that goes beside the others.
    pool = ThreadPoolExecutor(8)
    start = time.monotonic()
    slow = pool.submit(lambda: (launch(program, "dequant", 257, "60:hang"), time.monotonic() - start))

    short = HERE.parent / "short"
    shutil.copytree(HERE, short, ignore=shutil.ignore_patterns(".blood"))
    shorten(short)
    quick = build("drm_ffi.main", "fake", short)
    good = launch(quick, "dequant", 257)[1]

    # All modes must stay silent even if the GPU
    # finished correctly and a later call into the driver timed out.
    def stalled_verify(i):
        p = run(quick, "verify", FAKE, "dequant", SPARE, env={"FAKE_DRM_FAULT": f"{i}:hang",
                "FAKE_DRM_REPORT": "1"}, code=3, limit=10)
        m = COUNTS.search(p.stderr.decode())
        if (p.stdout or not m or [int(v) for v in m.groups()[:3]] != [i+1, 0, 0]
                or b"verification failed" not in p.stderr):
            stop(f"verification hang {i}: {p.stdout!r} {p.stderr!r}")

    list(pool.map(stalled_verify, range(checked_calls)))
    print(f"verify: {checked_calls} separate hangs, always exit 3, no stdout and no later GPU call")

    published = 0
    for i, (code, out, said, n) in enumerate(pool.map(lambda i: launch(quick, "dequant", 257, f"{i}:hang"), range(calls))):
        # Whatever the output is, it is all of it or none.
        if code != 3 or out or n[0] != i + 1 or n[1] != 0 or n[2] != 0 or "Silent" not in said and "Over" not in said:
            stop(f"hang in call {i}: status {code}, {said}")
        published += out == good
    print(f"drm_ffi: a hang in each of {calls} calls: status 3 every time, no call behind the one that hung, right output or none ({published} came after it)")

    published = refused = 0
    for number in [4, 5, 16, 19]:
        for i, (code, out, said, n) in enumerate(pool.map(lambda i: launch(quick, "dequant", 257, f"{i}:errno:{number}"), range(calls))):
            if code not in (0, 1) or out not in ("", good) or (code == 0) != (out == good) or n[2] != 0:
                stop(f"errno {number} in call {i}: status {code}, {said}")
            published += out == good
            refused += out == ""
    print(f"drm_ffi: errno 4, 5, 16 and 19 in each of {calls} calls: {refused} times nothing published, {published} times the right output, never a wrong one")

    (code, out, said, n), took = slow.result()
    if code != 3 or out or not 30 <= took < 60 or n[1] != 0:
        stop(f"hang with the limit as it ships: status {code} after {took:.1f} s, {said}")
    print(f"drm_ffi: with the limit as it ships a hang ends in status 3 after {took:.1f} s")


def sanitizers(root: Path = HERE, code: int | None = 0) -> bool:
    d = root / "drm_ffi"
    for name in ["thread", "address,undefined"]:
        run("clang", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-g", "-O1", f"-fsanitize={name}", "-fno-sanitize-recover=all",
            "drm_worker.c", "fake_drm.c", "worker_check.c", "-Wl,--wrap=clock_gettime", "-lpthread", "-o", "worker_check", cwd=d)
        # Clean pass enforces detect_leaks=1; abandoned-job hang passes intentionally keep their hung job allocated.
        for mode, leaks in [("clean", "1"), ("clock", "1"), ("rollback", "1"), ("hang", "0"), ("hang-before", "0")]:
            p = run("./worker_check", mode, cwd=d,
                    env={"ASAN_OPTIONS": f"detect_leaks={leaks}", "TSAN_OPTIONS": "halt_on_error=1"}, code=code, limit=120)
            if p.returncode != 0:
                return False
    return True


# File, what is there, what is planted, and which tests have to notice.
MUTANTS = [
    ("finding 6: 13 bits of a method", "submission/card.blood", "(header & 0xfff).to_u64()", "(header & 0x1fff).to_u64()"),
    ("q5 1: fence that does not wait", "submission/methods.blood", "const RELEASE: u32 = 0x2", "const RELEASE: u32 = 0x2 | RELEASE_WFI_DIS"),
    ("q5 2: fence without its interrupt", "submission/plan.blood", "submission, RELEASE, 0])", "submission, RELEASE])"),
    ("finding 1: the host hears the size that was asked for", "queue/session.blood", "bytes: buffer.bytes - lead,", "bytes: block.bytes,"),
    ("finding 1: addresses by the size that was asked for", "queue/session.blood", "s.room(buffer.bytes)", "s.room(lead + block.bytes)"),
    ("finding 2: every launch starts at the same address", "queue/session.blood", "    r.units = s.units\n", "    r.units = s.units\n    s.next = FIRST_AT\n"),
    ("finding 3: names without the generation", "queue/session.blood", "owner.generation << 32 | s.names", "1 << 32 | s.names"),
    ("finding 4, q5 4: only the last word", "queue/session.blood", "for i in 0..bytes.len() / 4 { if", "for i in bytes.len() / 4 - 1..bytes.len() / 4 { if"),
    ("finding 4, q5 3: any vendor", "queue/session.blood", "facts.vendor != 0x10de || ", ""),
    ("finding 5: mapped before there is an address", "queue/session.blood", "buffer, at: 0, mapped: false })", "buffer, at: KERNEL_AT, mapped: true })"),
    ("finding 6: no wait behind the last question", "queue/session.blood", "let quiet = try s.quiet(d, held)", "let quiet: Result<bool, Stopped> = Result.Ok(true)"),
    ("finding 6: health by CPU_PREP", "queue/nouveau.blood", "    n.exec(.None) catch { Trouble.Refused(ENODEV) => return .Faulted, why => fail why }", "    let _ = n.param(PARAM_UNITS)?"),
    ("finding 6: a dead channel is trouble like any other", "queue/nouveau.blood", "return .Faulted, why", "return .Clean, why"),
    ("q5 5: unmap with a handle", "queue/nouveau.blood", "n.bind(BIND_UNMAP, 0, at", "n.bind(BIND_UNMAP, b.handle, at"),
    ("memory back although the kernel is busy", "queue/session.blood", "if quiet is .Ok(true) && ticket", "if quiet.is_ok() && ticket"),
    ("another call after a silent one", "queue/session.blood", "if why is .Silent { s.silent = true }", ""),
    ("code block with a tail that nobody knows", "queue/session.blood", "    r.code.append_move(move rest)\n", ""),
    ("no gap between two buffers", "queue/session.blood", "/ STEP * STEP + STEP", "/ STEP * STEP"),
    ("no quarantine after a timeout", "drm_ffi/drm_worker.c", "    atomic_store_explicit(&quarantined, 1, memory_order_release);\n", ""),
    ("the worker goes on after a timeout", "drm_ffi/drm_worker.c", "#define DEVICE(call) (is_quarantined() ? (errno = ESHUTDOWN, -1) : (call))", "#define DEVICE(call) (call)"),
    ("one errno for all", "drm_ffi/drm_worker.c", "return errno > 0 ? -errno : -EIO;", "return -EIO;"),
    ("any DRM driver", "drm_ffi/drm_worker.c", 'return strcmp(name, "nouveau") == 0 ? 0 : -ENODEV;', "return 0;"),
    ("any character device", "drm_ffi/drm_worker.c", "    if (!S_ISCHR(st.st_mode) || major(st.st_rdev) != DRM_MAJOR_NUMBER || minor(st.st_rdev) < 128)\n        return -ENODEV;\n", ""),
    ("pointers left empty", "drm_ffi/drm_worker.c", "        memcpy(j->record + j->pointers[2 * i], &address, sizeof address);\n", "        (void)address;\n"),
    ("plain access to a mapping", "drm_ffi/drm_worker.c", "    result = through(1, at + j->from, j->data_bytes);\n", "    memcpy(j->data, at + j->from, j->data_bytes);\n    return 0;\n"),
    ("a mapping that outlives its handle", "drm_ffi/linux_kernel.blood", "try number(DrmWorker.unmap(file, w.at, limit_ms))", "try number(if w.at == 0 { -1 } else { 0 })"),
    ("a mapping of another size", "drm_ffi/linux_kernel.blood", 'bytes: r.get("info.size") }', 'bytes: p.record.get("info.size") + 4096 }'),
    ("memory of a call that may still be written to", "drm_ffi/drm_worker.c", "if (j == NULL || j->abandoned) return;", "if (j == NULL) return;"),
    ("close stops on a failed unmap", "drm_ffi/drm_worker.c", "if (wrong == 0) wrong = result;", "return result;"),
    ("close keeps the fd on error", "drm_ffi/drm_worker.c",
     "    files[j->file - 1].fd = -1;\n#ifdef K80_SERVE_LEASE\n    k80_guard_closing(j->file);\n#endif\n    int64_t closed = DEVICE(sys->close((int)fd)) == 0 ? 0 : refusal();",
     "#ifdef K80_SERVE_LEASE\n    k80_guard_closing(j->file);\n#endif\n    int64_t closed = DEVICE(sys->close((int)fd)) == 0 ? 0 : refusal();\n    if (closed == 0) files[j->file - 1].fd = -1;"),
]


def mutant(i: int) -> bool:
    name, path, old, new = MUTANTS[i]
    root = HERE.parent / f"mutant-{i}"
    shutil.copytree(HERE, root, ignore=shutil.ignore_patterns(".blood"))
    link_fake(root)
    edit(root / path, old, new)
    package = path.split("/")[0]
    by = []
    if package == "drm_ffi" and path.endswith(".c") and not sanitizers(root, code=None):
        by.append("sanitizers and worker_check.c")
    checked = run("blood", "check", cwd=root, code=None)
    if checked.returncode != 0:
        stop(f"{name}: does not even compile, so it says nothing:\n{(checked.stdout + checked.stderr).decode()[-2000:]}")
    # Some mistakes keep a search busy for good. A test that runs out of time has noticed nothing.
    executed, passed, out = test(package, cwd=root, code=None, limit=60)
    by += [t.split(".", 1)[1] for t in re.findall(r"^(\S+\..+?) \(depth .*\n  fail ", out, re.M)]
    if executed == 0:
        stop(f"{name}: no tests ran:\n{out[-2000:]}")
    print(f"{'caught ' if by else 'ESCAPED'} {name}: {', '.join(by[:4])}{f' and {len(by) - 4} more' if len(by) > 4 else ''}", flush=True)
    shutil.rmtree(root)
    return bool(by)


def mutants() -> None:
    with ThreadPoolExecutor(3) as pool:
        caught = sum(pool.map(mutant, range(len(MUTANTS))))
    if caught != len(MUTANTS):
        stop(f"{len(MUTANTS) - caught} of {len(MUTANTS)} mistakes escaped")
    print(f"{caught} of {len(MUTANTS)} planted mistakes caught")


def main() -> None:
    no_devices()
    frozen()
    if "--mutants" in sys.argv:
        mutants()
        return
    print(run("blood", "--version").stdout.decode().strip(), MODE)
    check_and_lint()
    production()
    address_lab()
    link_fake(HERE)
    tests()
    want = submission_bytes()
    layout()
    ffi(want)
    sanitizers()
    print("drm_worker.c: no data race and no memory error under Clang's sanitizers, a late answer included")


main()
