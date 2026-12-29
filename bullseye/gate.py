"""Cross-links the K80 programs for Debian 11 and checks that glibc 2.31 can start them. Runs inside box.sh."""
import contextlib
import mmap
import os
import re
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import time

WORK = os.getcwd()
ROOT = f"{WORK}/deb"
GLIBC = (2, 31)
LIBC = {"libc.so.6", "libm.so.6", "libpthread.so.0"}
LOADER = "/lib64/ld-linux-x86-64.so.2"
CC = ["clang", "--target=x86_64-linux-gnu", f"--sysroot={ROOT}", f"--gcc-install-dir={ROOT}/usr/lib/gcc/x86_64-linux-gnu/10"]
failures = 0


def report(ok, what):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {what}", flush=True)


def sh(*command, cwd=WORK, env=None):
    done = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode:
        sys.exit(f"{' '.join(command)[:300]} exited {done.returncode}\n{done.stdout[-4000:]}")
    return done.stdout


def names(path):
    with open(path) as f:
        return sorted(line.split()[0] for line in f if line.strip() and not line.startswith("#"))


def stub(path, soname, exports):
    """A library with only names in it, so that a link can't reach a real driver."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    source = f"{WORK}/tmp/stub.c"
    with open(source, "w") as f:
        f.writelines(f"int {n}(void) {{ return 34; }}\n" for n in exports)
    sh("clang", "-shared", "-fPIC", "-nostdlib", f"-Wl,-soname,{soname}", "-o", path, source)


def fake(source, soname, exports, folder, *extra):
    """The offline test library, built for Debian 11 too."""
    script = f"{WORK}/tmp/exports"
    os.makedirs(f"{WORK}/{folder}")
    with open(script, "w") as f:
        f.write("{ global: " + " ".join(n + ";" for n in exports) + " local: *; };\n")
    sh(*CC, "-fuse-ld=bfd", "-shared", "-fPIC", "-O1", "-ffp-contract=off", f"-Wl,--version-script={script}",
       f"-Wl,-soname,{soname}", "-Wl,-z,now", "-o", f"{WORK}/{folder}/{soname}", source, *extra, "-lm")


def build(tree, entry, out, cc=f"{WORK}/cc.sh"):
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as home:
        copy = shutil.copytree(f"{WORK}/{tree}", f"{home}/tree")
        env = dict(os.environ, HOME=home, XDG_CACHE_HOME=f"{home}/cache", BLOOD_CC=cc, BULLSEYE_ROOT=ROOT,
                   BULLSEYE_HOOKS=f"{WORK}/tmp/hooks.o")
        sh("blood", "build", "--release", entry, "-o", out, cwd=copy, env=env)


def unlock_driver():
    """Exercise all 31 imports in a temporary smoke copy for the legacy ABI gate.
    Camp 2 builds probe.main directly and never enters this function."""
    edits = {
        "smoke/smoke.blood": [
            (r"(?:///[^\n]*\n)*priv extern service Lock \{\n[^}]*\}\n", ""),
            (r"        if Lock\.fake\(\) != 1 \{ return 4 \}\n", ""),
            (r"provide \{ std\.sys\.Host, cuda\.Api, Lock \}", "provide { std.sys.Host, cuda.Api }"),
        ],
        "smoke/package.blood": [(r'symbols: \["k80_fake_driver"\]', "")],
    }
    for path, changes in edits.items():
        with open(f"{WORK}/driver/{path}") as f:
            text = f.read()
        for pattern, new in changes:
            text, count = re.subn(pattern, new, text)
            if count != 1:
                sys.exit(f"{path}: {pattern} found {count} times")
        if re.search(r"\bLock\b|= \"k80_fake", text):
            sys.exit(f"{path} still names the lock")
        with open(f"{WORK}/driver/{path}", "w") as f:
            f.write(text)


def problems(path, driver, wanted):
    """Why Debian 11 would refuse this binary, or why it isn't the one we mean to ship."""
    found = []
    versions = set(re.findall(r"\bName: (\S+)", sh("readelf", "-VW", path)))
    newest = (0,)
    for version in sorted(versions):
        number = re.fullmatch(r"GLIBC_(\d+(?:\.\d+)+)", version)
        if not number:
            found.append(f"needs {version}")
            continue
        parts = tuple(map(int, number.group(1).split(".")))
        newest = max(newest, parts)
        if parts > GLIBC:
            found.append(f"needs {version}")
    if not versions:
        found.append("no symbol versions read")
    dynamic = sh("readelf", "-dW", path)
    headers = sh("readelf", "-lW", path)
    sections = sh("readelf", "-SW", path)
    if "RELR" in dynamic or ".relr" in sections:
        found.append("DT_RELR")
    if not re.search(r"\(FLAGS\).*BIND_NOW|\(BIND_NOW\)", dynamic) or not re.search(r"\(FLAGS_1\).*NOW", dynamic):
        found.append("not BIND_NOW")
    if "GNU_RELRO" not in headers:
        found.append("no RELRO")
    if re.search(r"GNU_STACK.*RWE", headers) or "TEXTREL" in dynamic:
        found.append("executable stack or text relocations")
    if "RPATH" in dynamic or "RUNPATH" in dynamic:
        found.append("RPATH or RUNPATH")
    if f"interpreter: {LOADER}]" not in headers:
        found.append("another loader")
    needed = re.findall(r"\(NEEDED\).*\[(.*)\]", dynamic)
    if driver not in needed or "libc.so.6" not in needed or not set(needed) <= LIBC | {driver}:
        found.append(f"needs {needed}")
    every = {line.split()[-1].split("@")[0] for line in sh("nm", "-a", path).splitlines()}
    lock = sorted(n for n in every if "fake" in n)
    if lock:
        found.append(f"test lock {lock}")
    imports = {line.split()[-1].split("@")[0] for line in sh("nm", "-D", "--undefined-only", path).splitlines()}
    drivers = {n for n in imports if re.match(r"(cu[A-Z]|nvml[A-Z]|k80_)", n)}
    if drivers != set(wanted):
        found.append(f"driver symbols differ: {sorted(drivers ^ set(wanted))}")
    return found, f"{', '.join(needed)}, newest GLIBC_{'.'.join(map(str, newest))}, {len(drivers)} driver symbols"


def start(*args, **kwargs):
    with spawn(*args, **kwargs) as proc:
        try:
            out, err = proc.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def spawn(binary, folder, args, env=(), binds=(), pass_fds=()):
    """Starts a binary on Debian 11's own loader and C library without waiting for exit."""
    lib = f"{ROOT}/lib/x86_64-linux-gnu"
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--proc", "/proc", "--dev", "/dev",
           "--ro-bind", os.path.realpath(f"{ROOT}/lib64/ld-linux-x86-64.so.2"), LOADER,
           "--ro-bind", binary, "/program", "--ro-bind", f"{WORK}/{folder}", "/fake", "--setenv", "LD_LIBRARY_PATH", "/fake:/lib"]
    for name in sorted(LIBC):
        cmd += ["--ro-bind", os.path.realpath(f"{lib}/{name}"), f"/lib/{name}"]
    for source, at in binds:
        cmd += ["--ro-bind", source, at]
    for key, value in dict(env).items():
        cmd += ["--setenv", key, value]
    return subprocess.Popen([*cmd, "--chdir", "/", "/program", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            pass_fds=pass_fds)


def make_host():
    root = f"{WORK}/tmp/host"
    for device in ("01:00.0", "02:08.0", "02:10.0", "03:00.0", "04:00.0"):
        os.makedirs(f"{root}/pci/0000:{device}")
        for kind in ("correctable", "fatal", "nonfatal"):
            with open(f"{root}/pci/0000:{device}/aer_dev_{kind}", "w") as f:
                f.write("RxErr 0\nTOTAL_ERR_X 0\n")
    with open(f"{root}/kmsg.log", "w") as f:
        f.write("6,1,0,-;boot\n")
    with open(f"{root}/meminfo", "w") as f:
        f.write("MemAvailable:    9000000 kB\n")
    return root


def check_admission(supervisor, host, binds, baseline=""):
    """Exercise the shipping binary's /proc lookup and second NVML snapshot on glibc 2.31."""
    engine = "/engine/llama-server.bin"
    args = ["admission", *host, "--proc", "/owners", "--engine", engine]
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as proc:
        for pid in (4100, 4242):
            os.mkdir(f"{proc}/{pid}")
            os.symlink(engine, f"{proc}/{pid}/exe")
        for label, setting, expected, message in (
            ("verified owners", "", 0, "admitted "),
            ("missing executable", "", 3, "breach:"),
            ("still on one die", "0.pids_next=4100", 3, "breach:"),
            ("left both dies", "0.pids_next=4100,1.pids_next=4100", 4, "not yet:"),
        ):
            env = {"FAKE_NVML_LOOK": "loaded"}
            if baseline or setting:
                env["FAKE_NVML_SET"] = ",".join(filter(None, [baseline, setting]))
            done = start(supervisor, "fake-nvml", args, env, [*binds, (proc, "/owners")])
            text, other = (done.stderr, done.stdout) if expected else (done.stdout, done.stderr)
            report(done.returncode == expected and text.startswith(message) and not other,
                   f"admission {label}, exit {done.returncode} {done.stderr.strip()[:180]}")
            if expected == 0:
                os.unlink(f"{proc}/4242/exe")


def check_gc(supervisor, host, binds, driver, image):
    """Blood sense -> original GC v4.Paced -> Blood lease reader. No service entry points."""
    with os.fdopen(os.memfd_create("offline-gc"), "rb+") as shared:
        fd = shared.fileno()
        shared.truncate(4096)
        with mmap.mmap(fd, 4096) as page:
            with contextlib.chdir(f"{WORK}/gc"):
                gc = runpy.run_path("v4.py")
                base = gc["base"]
                guard = gc["Paced"](page, base.module("sensors"), [90, 103])

            env = {"NANO_GUARD_FD": str(fd)}
            def probe(expected, phase):
                result = start(driver, "fake-cuda", ["lease-page", "/fitq.cubin", str(fd)],
                               env, [(image, "/fitq.cubin")], pass_fds=(fd,))
                if expected:
                    good = result.returncode == 0 and not result.stderr and result.stdout == f"lease ok pace={expected}\n"
                else:
                    good = result.returncode == 3 and not result.stdout and "LeaseExpired" in result.stderr
                report(good, f"v4 {phase}, expected {expected}%, driver exit {result.returncode} "
                             f"{result.stdout.strip()} {result.stderr.strip()}")

            def request(cmd, count, expected):
                stamp = page[4:8]
                guard.request([cmd] + [b"1"] * count)
                report(page[4:8] == stamp and guard.pct == expected, f"{cmd!r} preserves the telemetry timestamp")
                probe(expected, cmd.decode())

            # The 17th sample straddles both a HostPolicy refresh and expiry of
            # the initial answer. Only the Python guard gets to relax telemetry
            # timing during leave, and its lease must stay revoked throughout.
            unload = dict(env, FAKE_NVML_FAULT="nvmlDeviceGetTemperature:33:delay:2600")
            with spawn(supervisor, "fake-nvml", ["sense", "5", *host], unload, binds, pass_fds=(fd,)) as proc:
                def receive_until(n):
                    while guard.n < n:
                        gc["pump"](proc.stdout.fileno(), guard, 0.1)

                receive_until(8)
                probe(30, "warmup")
                guard.online = True
                # Seed a high preceding decode pace. Only the reference guard writes the lease.
                guard.pct = 52
                receive_until(guard.n + 1)
                probe(52, "prior decode")
                request(b"FIRST", 64, 44)
                # Exercise the real five-sample decision with a high proposed pace.
                # No prefill request is dispatched at this synthetic proposal.
                while guard.n % 5:
                    receive_until(guard.n + 1)
                guard.pct = 52
                receive_until(guard.n + 1)
                probe(47, "prefill tick")
                request(b"PUSH", 64, 47)
                request(b"STEP", 1, 44)
                done = start(driver, "fake-cuda", ["dual-proj", "/fitq.cubin", "1", "256", "256"],
                             env, [(image, "/fitq.cubin")], pass_fds=(fd,))
                report(done.returncode == 0 and not done.stderr and len(done.stdout.splitlines()) == 513,
                       f"v4 STEP dual-die fq1p75 exit {done.returncode} {done.stderr.strip()}")
                guard.leave()
                probe(0, "leave while sense still running")
                receive_until(18)
                report(2.6 <= guard.slowest < gc["LEAVE"] and page[:4] == bytes(4),
                       f"v4 leave, NVML gap {guard.slowest:.3f} s, pace {int.from_bytes(page[:4], 'little')}")
                guard.back()
                receive_until(guard.n + 1)
                probe(0, "back after fresh sample")
                out, err = proc.communicate(timeout=10)
                entered, raw_tag = struct.unpack_from("<d56s", page, 64)
                report(proc.returncode == 0 and not err and guard.n + out.count("\n") >= 14
                       and page[:4] == bytes(4) and entered > 0 and raw_tag.rstrip(b"\0") == b"nvml-shutdown",
                       f"v4 still revoked after sense shutdown, exit {proc.returncode} {err.strip()}")


def main(policy):
    sh("bash", f"{WORK}/sysroot.sh", f"{WORK}/debs", ROOT)
    libc = sh("strings", f"{ROOT}/lib/x86_64-linux-gnu/libc.so.6")
    report("GNU C Library (Debian GLIBC 2.31-13+deb11u11)" in libc, "sysroot is Debian 11's glibc 2.31")
    sh(*CC, "-c", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror", "-o", f"{WORK}/tmp/hooks.o", f"{WORK}/runtime_symbols.c")
    cuda, nvml = names(f"{WORK}/abi.txt"), names(f"{WORK}/nvml_abi.txt")
    report(len(cuda) == 31 and len(nvml) == 24, f"{len(cuda)} CUDA and {len(nvml)} NVML symbols pinned")
    stub(f"{WORK}/driver/cuda/link/libk80_cuda_link.so", "libcuda.so.1", cuda)
    stub(f"{WORK}/sense/nvml/link/libk80_nvml_link.so", "libnvidia-ml.so.1", nvml)
    if sys.argv[1:] == ["--camp2"]:
        runpy.run_path(f"{WORK}/qualify.py")["qualify"](sys.modules[__name__], policy, cuda, nvml)
        print(f"{'FAIL' if failures else 'PASS'} Camp 2 Debian 11 offline gate, {failures} failed")
        return 1 if failures else 0
    unlock_driver()

    # Keep the unlocked smoke stand-in out of out/ so OUT exports only the shipping supervisor binary.
    driver, supervisor = f"{WORK}/tmp/k80-driver-smoke-unlocked", f"{WORK}/out/supervisor"
    for tree, entry, out, soname, wanted in (("driver", "smoke.main", driver, "libcuda.so.1", cuda),
                                             ("sense", "supervisor.main", supervisor, "libnvidia-ml.so.1", nvml)):
        build(tree, entry, out)
        found, summary = problems(out, soname, wanted)
        report(not found, f"{os.path.basename(out)}: {summary}" + (f" PROBLEMS {found}" if found else ""))

    # The gate has to refuse what the desktop links by default, and a binary with the test lock.
    build("sense", "supervisor.main", f"{WORK}/tmp/desktop", cc="/usr/bin/clang")
    found, _ = problems(f"{WORK}/tmp/desktop", "libnvidia-ml.so.1", nvml)
    report("DT_RELR" in found and "needs GLIBC_ABI_DT_RELR" in found and any(re.match(r"needs GLIBC_2\.3[2-9]", p) for p in found),
           f"control, the desktop's own link is refused: {found}")
    with open(f"{WORK}/sense/workspace.blood", "w") as f:
        f.write('Workspace { members: ["nvml", "supervisor", "smoke"] }\n')
    stub(f"{WORK}/sense/nvml/link/libk80_nvml_link.so", "libnvidia-ml.so.1", [*nvml, "k80_fake_nvml"])
    build("sense", "smoke.main", f"{WORK}/tmp/locked")
    found, _ = problems(f"{WORK}/tmp/locked", "libnvidia-ml.so.1", nvml)
    report(any("test lock" in p for p in found), f"control, the test binary is refused: {found}")

    fake(f"{WORK}/driver/fake/fake_cuda.c", "libcuda.so.1", cuda, "fake-cuda")
    fake(f"{WORK}/sense/fake/fake_nvml.c", "libnvidia-ml.so.1", nvml, "fake-nvml")
    fake(f"{WORK}/sense/fake/fake_nvml.c", "libnvidia-ml.so.1", [*nvml, "k80_fake_nvml"], "fake-nvml-lock")
    sh(*CC, "-fuse-ld=bfd", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
       "-o", f"{WORK}/tmp/clock.so", f"{WORK}/clock.c")
    done = start(driver, "fake-cuda", ["widths"])
    report(done.returncode == 0 and len(done.stdout.split()) == 15 and not done.stderr,
           f"k80-driver runs on glibc 2.31 with the fake libcuda: exit {done.returncode} {done.stderr.strip()[:300]}")
    host = ["--kmsg", "/host/kmsg.log", "--pci", "/host/pci", "--meminfo", "/host/meminfo"]
    binds = [(make_host(), "/host"), (policy, "/run/hostpolicy")]
    check_admission(supervisor, host, binds)
    done = start(supervisor, "fake-nvml", ["vacancy", *host], {"FAKE_NVML_LOOK": "vacant"}, binds)
    report(done.returncode == 0 and done.stdout.startswith("vacant "),
           f"supervisor vacancy runs on glibc 2.31 with the fake NVML: exit {done.returncode} {done.stderr.strip()[:300]}")
    done = start(supervisor, "fake-nvml", ["sense", "1", *host], (), binds)
    report(done.returncode == 0 and done.stdout.count("\n") >= 7,
           f"supervisor sense runs on glibc 2.31: exit {done.returncode}, {done.stdout.count(chr(10))} samples {done.stderr.strip()[:300]}")
    make_cubin = runpy.run_path(f"{WORK}/driver/fake/cubin.py")["make_cubin"]
    image = make_cubin(f"{WORK}/tmp/fitq.cubin", ["fitq_input", "fitq_project_fq1p75", "fitq_project_fq4"])
    fd = os.memfd_create("bullseye-guard-test", 0)
    try:
        os.ftruncate(fd, 4096)
        guard = {"NANO_GUARD_FD": str(fd)}
        def project():
            return start(driver, "fake-cuda", ["dual-proj", "/fitq.cubin", "1", "256", "256"],
                         guard, [(image, "/fitq.cubin")], pass_fds=(fd,))

        proc = spawn(supervisor, "fake-nvml", ["supervise", "2", *host], guard, binds, pass_fds=(fd,))
        seen_pace = 0
        deadline = time.monotonic() + 10.0
        while proc.poll() is None and time.monotonic() < deadline:
            pace, _ = struct.unpack("<II", os.pread(fd, 8, 0))
            if pace > 0:
                seen_pace = pace
                break
            time.sleep(0.02)
        done = project()
        report(done.returncode == 0 and not done.stderr and len(done.stdout.splitlines()) == 513,
               f"supervised dual-die fq1p75 on glibc 2.31: exit {done.returncode} {done.stderr.strip()}")
        out, err = proc.communicate(timeout=15)
        end_pace, end_stamp = struct.unpack("<II", os.pread(fd, 8, 0))
        entered, raw_tag = struct.unpack("<d56s", os.pread(fd, 64, 64))
        tag = raw_tag.rstrip(b"\0").decode()
        report(proc.returncode == 0 and not err and out.count("\n") >= 14 and 30 <= seen_pace <= 100
               and end_pace == 0 and end_stamp > 0 and entered > 0 and tag == "nvml-shutdown",
               f"supervisor supervise + memfd lease on glibc 2.31: exit {proc.returncode}, samples={out.count(chr(10))}, "
               f"seen_pace={seen_pace}, end=({end_pace},{end_stamp}), phase={tag!r} {err.strip()[:300]}")
        done = project()
        report(done.returncode == 3 and not done.stdout and "LeaseExpired" in done.stderr,
               f"same projection refused after supervisor exit: exit {done.returncode} {done.stderr.strip()}")
    finally:
        os.close(fd)
    runpy.run_path(f"{WORK}/lease.py")["replay"](driver, image, supervisor, host, binds, start, report)
    check_gc(supervisor, host, binds, driver, image)
    print(f"{'FAIL' if failures else 'PASS'} Debian 11 (glibc 2.31) link gate, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    with runpy.run_path(f"{WORK}/sense/fake/hostpolicy.py")["serve"]() as (policy, _):
        sys.exit(main(policy))
