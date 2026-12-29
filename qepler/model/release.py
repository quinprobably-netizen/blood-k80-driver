"""Links qmodel for the K80 host, Debian 11 with glibc 2.31, and runs the released file on Debian's own loader. In box.sh,
after verify.py. The gate and the pinned packages are those of ../../bullseye."""
import hashlib
import mmap
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import gate as g
import progress

# The driver symbols that nothing here reaches: blocking copies and the side stream.
UNUSED = {"cuCtxSynchronize", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2", "cuStreamWaitEvent"}


def run(binary, args, fd=None):
    """One run on Debian's loader. It can write in the folder `out` and nowhere else."""
    lib = f"{g.ROOT}/lib/x86_64-linux-gnu"
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--proc", "/proc", "--dev", "/dev",
           "--ro-bind", os.path.realpath(f"{g.ROOT}/lib64/ld-linux-x86-64.so.2"), g.LOADER, "--ro-bind", binary, "/program",
           "--ro-bind", f"{g.WORK}/fake-cuda", "/fake", "--ro-bind", f"{g.WORK}/mixed", "/model", "--bind", f"{g.WORK}/release/out", "/out",
           "--setenv", "LD_LIBRARY_PATH", "/fake:/lib",
           "--setenv", "CUDA_DEVICE_ORDER", "PCI_BUS_ID", "--setenv", "CUDA_AUTO_BOOST", "0", "--setenv", "NANO_GUARD_FD", str(fd)]
    for name in sorted(g.LIBC):
        cmd += ["--ro-bind", os.path.realpath(f"{lib}/{name}"), f"/lib/{name}"]
    return subprocess.run([*cmd, "--chdir", "/", "/program", *args], capture_output=True, timeout=120, pass_fds=() if fd is None else (fd,))


def main():
    os.makedirs("tmp", exist_ok=True)
    g.sh("bash", "sysroot.sh", "debs", g.ROOT)
    g.sh(*g.CC, "-c", "-fPIC", "-O2", "runtime_symbols.c", "-o", "tmp/hooks.o")
    symbols = g.names("abi.txt")
    pin = Path("fitq37.sha256").read_text().split()[0]
    compat_pin = Path("fitq37-compat.sha256").read_text().split()[0]
    g.fake("fake-source/fake/fake_cuda.c", "libcuda.so.1", symbols, "fake-cuda",
           f"-DK80_BLOOD_CUBIN={pin}", f"-DK80_BLOOD_COMPAT_CUBIN={compat_pin}", "fake-source/fake/sm37_cpu.c")
    out = f"{g.WORK}/release/qmodel"
    os.makedirs("release/out")
    g.build("release-tree", "qmodel.main", out)
    found, summary = g.problems(out, "libcuda.so.1", set(symbols) - UNUSED)
    g.report(not found, f"qmodel.main {summary} {found or ''}")

    image = run(out, ["cubin"])
    g.report(image.returncode == 0 and hashlib.sha256(image.stdout).hexdigest() == pin, f"the pinned image from the released file {image.stderr[:300]}")
    compat_image = run(out, ["--exact", "cubin"])
    g.report(compat_image.returncode == 0 and hashlib.sha256(compat_image.stdout).hexdigest() == compat_pin,
             f"the pinned compat image from the released file {compat_image.stderr[:300]}")
    files = ["/model/config.json", "/model/index", "/model"]
    want = subprocess.run(["./scalar", "trace", "mixed/config.json", "mixed/index", "mixed", "7", "15"], capture_output=True, check=True).stdout
    want_exact = subprocess.run(["./scalar", "compat", "mixed/config.json", "mixed/index", "mixed", "7", "15"], capture_output=True, check=True).stdout
    with os.fdopen(os.memfd_create("guard"), "rb+") as shared:
        shared.truncate(4096)
        with mmap.mmap(shared.fileno(), 4096) as page:
            stale = run(out, ["trace", *files, "7", "15"], shared.fileno())
            g.report(stale.returncode == 1 and not stale.stdout and b"LeaseExpired" in stale.stderr, f"no lease, no output: exit {stale.returncode}")
            stop = threading.Event()

            def keep():
                while not stop.is_set():
                    page[:8] = struct.pack("<II", 100, time.monotonic_ns() // 1_000_000 & 0xffffffff)
                    time.sleep(0.05)
            keeper = threading.Thread(target=keep)
            keeper.start()
            time.sleep(0.1)
            try:
                done = run(out, ["trace", *files, "7", "15"], shared.fileno())
                done_exact = run(out, ["--exact", "trace", *files, "7", "15"], shared.fileno())
                kept = run(out, ["--progress", "/out/progress", "trace", *files, "7", "15"], shared.fileno())
                again = run(out, ["--progress", "/out/progress", "trace", *files, "7", "15"], shared.fileno())
            finally:
                stop.set()
                keeper.join()
    g.report(done.returncode == 0 and done.stdout == want,
             f"{len(want)} bytes equal the scalar decoder on glibc 2.31: exit {done.returncode} {done.stderr.decode(errors='replace').strip()[:300]}")
    g.report(done_exact.returncode == 0 and done_exact.stdout == want_exact,
             f"{len(want_exact)} exact bytes equal scalar compat on glibc 2.31: exit {done_exact.returncode} {done_exact.stderr.decode(errors='replace').strip()[:300]}")
    row = progress.read(Path("release/out/progress").read_bytes())
    counts = "{projections} projections, {rows_compared} rows compared, {loaded} matrices loaded, {displaced} displaced".format(**row["progress"])
    g.report((kept.returncode, kept.stdout, kept.stderr) == (0, done.stdout, done.stderr) and row["exit"] == 0 and counts in done.stderr.decode()
             and row["progress"]["planned"] == row["progress"]["projections"], f"the same bytes and messages with --progress, whose record has {counts}")
    g.report(again.returncode == 2 and not again.stdout, f"no second run into the same file: exit {again.returncode}")
    print(f"{'FAIL' if g.failures else 'ok'}: Debian 11 release, sha256 {hashlib.sha256(Path(out).read_bytes()).hexdigest()}")
    return 1 if g.failures else 0


if __name__ == "__main__":
    sys.exit(main())
