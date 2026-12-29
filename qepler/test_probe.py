"""Exercise the fixed probe against the emulated driver inside the offline build."""
import json
from contextlib import contextmanager
import os
from pathlib import Path
import runpy
import struct
import tempfile
import threading
import time

MODE = "vectors-qepler"
FILES = ("qepler.cubin", "vectors.bin")
CLEAN = "context=0 module=0 memory=0 host_memory=0 streams=0 events=0"


def validate(output, lines, expected, exact=False):
    mode = "vectors-qepler-exact" if exact else MODE
    prefix = "fitq_compat_" if exact else "fitq_"
    info = json.loads(output)
    pairs = info["relative_l2_squared"]
    if (info["camp"] != 2 or info["probe"] != mode or info["ok"] is not True or info["quarantined"] is not False
            or (info["halves"], info["rows"], info["masked"]) != (18, 2432, 215)
            or info["output_sha256"] != expected or len(pairs) != 9
            or any(len(pair) != 2 or not all(0 <= v <= 1e-8 for v in pair) for pair in pairs)):
        raise ValueError(f"bad result {output}")
    launches = [line for line in lines if line.startswith("cuLaunchKernel ")]
    executed = [line.split() for line in lines if line.startswith("  blood launch=")]
    if len(executed) != 36 or len(launches) != len(executed):
        raise ValueError(f"{len(launches)} launches, {len(executed)} emulated from code")
    for index, (called, done) in enumerate(zip(launches, executed), 1):
        if done[1] != f"launch={index}" or done[2:4] != called.split()[1:3]:
            raise ValueError(f"wrong execution record for {called}: {done}")
    wanted = []
    read = runpy.run_path("compare.py")["read"]
    for name in runpy.run_path("pack.py")["NAMES"]:
        meta, _ = read(Path("verify/vectors") / (name + ".txt"))
        for die in (0, 1):
            for entry, size in (("input", "n_in"), ("project_" + name, f"d{die}.rows")):
                wanted.append(f"cuLaunchKernel die={die} func={prefix}{entry} grid={int(meta[size]) // 128},1,1 "
                              "block=32,1,1 shared=0")
    if [line.partition(" stream=")[0] for line in launches] != wanted:
        raise ValueError(f"wrong kernels, order or launch dimensions: {launches}")


@contextmanager
def simulated_lease(age):
    # Only the isolated child sees this file. Pace is constant throughout a case.
    with os.fdopen(os.memfd_create("qepler-test"), "rb+") as lease:
        lease.truncate(4096)
        stop = threading.Event()

        def publish():
            stamp = time.monotonic_ns() // 1_000_000 - age
            os.pwrite(lease.fileno(), struct.pack("<II", 100, stamp & 0xffffffff), 0)

        def renew():
            while not stop.wait(0.05):
                publish()

        publish()
        writer = threading.Thread(target=renew)
        writer.start()
        try:
            yield lease.fileno()
        finally:
            stop.set()
            writer.join()


def exercise(g, binary, exact=False):
    mode = "vectors-qepler-exact" if exact else MODE
    cubin_name = "qepler-compat.cubin" if exact else "qepler.cubin"
    files = (cubin_name, "vectors.bin")
    cubin_refuse = "Qepler compat cubin digest mismatch" if exact else "Qepler cubin digest mismatch"
    expected = Path("expected.sha256").read_text().strip()
    fixtures = {name: str(Path("out", name).resolve()) for name in files}

    def probe(label, *, age=0, swap=None, extra=None, refuse=None, no_calls=False):
        binds = [(src, "/" + name) for name, src in (fixtures | (swap or {})).items()]
        with simulated_lease(age) as fd, tempfile.TemporaryFile(dir="tmp") as log:
            env = dict(CUDA_AUTO_BOOST="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", NANO_GUARD_FD=str(fd),
                       FAKE_CUDA_LOG=f"/proc/self/fd/{log.fileno()}") | (extra or {})
            proc = g.start(binary, "fake-cuda", [mode], env, binds, pass_fds=(fd, log.fileno()))
            log.seek(0)
            lines = log.read().decode().splitlines()
        calls = [line for line in lines if line.startswith("cu")]
        if not lines or (no_calls and calls):
            raise ValueError(f"{label}: unexpected trace {lines[:4]}")
        if refuse is not None:
            ok = proc.returncode == 3 and not proc.stdout and refuse in proc.stderr
        else:
            ok = (proc.returncode == 0 and not proc.stderr and proc.stdout.count("\n") == 1
                  and lines[-1].endswith(CLEAN))
        if not ok:
            raise ValueError(f"{label}: exit {proc.returncode}, {proc.stdout!r} {proc.stderr!r} {lines[-6:]}")
        if refuse is None:
            validate(proc.stdout, lines, expected, exact=exact)
        print(f"ok {label}: {len(calls)} API calls", flush=True)
        return calls

    for args in ([], [mode], ["vectors"], [mode, "extra"]):
        rejected = g.start(binary, "fake-cuda", args)
        if rejected.returncode != 2 or rejected.stdout:
            raise ValueError(f"unexpected CLI or unguarded execution: {rejected!r}")
    print("ok unsupported arguments and missing lease", flush=True)
    probe("expired lease", age=1000, refuse="LeaseExpired", no_calls=True)
    for name, src in fixtures.items():
        bad = Path("tmp", name).resolve()
        data = bytearray(Path(src).read_bytes())
        data[-1] ^= 1
        bad.write_bytes(data)
        probe("altered " + name, swap={name: str(bad)}, refuse=cubin_refuse if name == cubin_name else "wrong vectors", no_calls=True)
    calls = probe("36 launches, 2432 exact words, clean shutdown")
    for which in ("cuLaunchKernel die=1", "cuCtxDestroy_v2"):
        ordinal = next(n for n, line in enumerate(calls, 1) if line.startswith(which))
        probe(which + " error", extra={"FAKE_CUDA_FAULT": f"{ordinal} refuse 719"}, refuse="719")
    flip_env = {"FAKE_CUDA_FLIP": "2 0 0"} if exact else {"FAKE_CUDA_FLIP_BIT": "1"}
    wrong = probe("one wrong bit", extra=flip_env, refuse="projection 0 differs")
    if sum(line.startswith("cuLaunchKernel ") for line in wrong) != 4:
        raise ValueError("continued after the first incorrect projection")
    probe("last output on die 1", extra={"FAKE_CUDA_FLIP": "36 127 0"}, refuse="projection 8 differs")
    probe("unwritten output", extra={"FAKE_CUDA_SKIP_ROW": "1"}, refuse="OutputInvalid")
    probe("wrong finite value", extra={"FAKE_CUDA_BAD_RESULT": "1"}, refuse="OutputInvalid")
