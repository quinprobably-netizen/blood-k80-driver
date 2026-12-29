"""Debian 11 qualification inside box.sh. Never contact a live R470 host or start a service."""
import hashlib
from collections import Counter
import json
import mmap
import os
from pathlib import Path
import runpy
import select
import struct
import tempfile
import time

BASE = "1.vcorr=0,1.acorr=1281"
HOST = ["--kmsg", "/host/kmsg.log", "--pci", "/host/pci", "--meminfo", "/host/meminfo"]
POINTWISE = ("dequant", "offset", "unsigned_weight", "unsigned_offset")
FIXTURES = ("s30.cubin", "v4c.cubin", "vectors.bin")
OUT = Path("out").resolve()
DRIVER = str(OUT / "k80")
SENSE = str(OUT / "supervisor")


def prepare_vectors(g, cuda):
    pack = runpy.run_path("pack.py")
    read = runpy.run_path("compare.py")["read"]
    data = pack["pack"](read, Path("vectors"))
    if hashlib.sha256(data).hexdigest() != "15afe63a669387f7e5f67179b7507d39dfe4b71fbbd9712e0b72abea3e50865b":
        raise ValueError("reviewed vector pack changed")
    (OUT / "vectors.bin").write_bytes(data)
    for source, target in (("fitq_cpu.cpp", "tmp/cpu.o"), ("s30_cpu.cpp", "tmp/s30.o")):
        g.sh("clang++", "-c", "-fPIC", "-O2", "-ffp-contract=off", "-std=c++17", "-fno-exceptions",
             "-fno-rtti", "-Wno-unknown-pragmas", source, "-o", target)
    g.fake("driver/fake/fake_cuda.c", "libcuda.so.1", cuda, "fake-cuda",
           "-DK80_V4C_CPU", "-DK80_S30_CPU", "tmp/cpu.o", "tmp/s30.o")
    g.sh("g++", "-std=c++14", "-O2", "-fPIC", "-shared", "ptxsim.cpp", "pack.cpp", "-o", "tmp/sim.so")
    return runpy.run_path("ptx.py")["compare"](pack["NAMES"], read)


def qualify(g, policy, cuda, nvml):
    reference = prepare_vectors(g, cuda)
    g.fake("sense/fake/fake_nvml.c", "libnvidia-ml.so.1", nvml, "fake-nvml")
    wanted = set(cuda) - {"cuCtxSynchronize", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2", "cuStreamWaitEvent"}
    for tree, entry, path, lib, imports in (
        ("sense", "supervisor.main", SENSE, "libnvidia-ml.so.1", nvml),
        ("driver", "probe.main", DRIVER, "libcuda.so.1", wanted),
    ):
        g.build(tree, entry, path)
        errors, summary = g.problems(path, lib, imports)
        g.report(not errors, f"{entry} {summary} {errors or ''}")
    binds = [(g.make_host(), "/host"), (policy, "/run/hostpolicy")]
    check_sense(g, binds)
    with os.fdopen(os.memfd_create("camp2-offline"), "rb+") as shared:
        shared.truncate(4096)
        with mmap.mmap(shared.fileno(), 4096) as page:
            check_probe(g, shared.fileno(), page, binds, reference)


def check_sense(g, binds):
    g.check_admission(SENSE, HOST, binds, BASE)
    for args, expected, message in (
        (["vacancy"], 0, "vacant "),
        (["vacancy", "--corrected", "0,0,0,1281"], 0, "vacant "),
        (["admission", "--engine", "/engine/llama-server.bin"], 4, "not yet:"),
    ):
        r = g.start(SENSE, "fake-nvml", [*args, *HOST], {"FAKE_NVML_LOOK": "vacant", "FAKE_NVML_SET": BASE}, binds)
        g.report(r.returncode == expected and (r.stderr if expected else r.stdout).startswith(message),
                 f"vacant board {args}, exit {r.returncode} {r.stderr.strip()}")
    for fault in ("1.acorr=1280", "1.acorr=1282", "1.aunc=162", "1.sbe=2", "1.dbe=8", "1.pending=1",
                  "1.vcorr=1", "0.vcorr=1", "0.vunc=1", "1.vunc=1", "1.uuid=GPU-foreign", "0.uuid=GPU-foreign"):
        r = g.start(SENSE, "fake-nvml", ["sense", "1", *HOST], {"FAKE_NVML_SET": BASE + "," + fault}, binds)
        g.report(r.returncode == 3 and not r.stdout and "breach" in r.stderr,
                 f"preflight {fault}: exit {r.returncode} {r.stderr.strip()}")
    trace = Path("tmp/trace").resolve()
    for good in (0, 7):
        trace.write_text("48 80000 43 91000\n" * good + "48 97000 43 91000\n48 80000 43 91000\n")
        r = g.start(SENSE, "fake-nvml", ["sense", "2", *HOST], {"FAKE_NVML_SET": BASE, "FAKE_NVML_TRACE": "/trace"},
                    [*binds, (str(trace), "/trace")])
        g.report(r.returncode == 3 and "97000" in r.stderr and len(r.stdout.splitlines()) == good
                 and all(json.loads(s)[1][0][1] == 80000 for s in r.stdout.splitlines()),
                 f"withhold 97 W row {good+1}, published {len(r.stdout.splitlines())}, exit {r.returncode} {r.stderr.strip()}")
    r = g.start(SENSE, "fake-nvml", ["sense", "2", *HOST],
                {"FAKE_NVML_SET": BASE, "FAKE_NVML_FAULT": "nvmlDeviceGetTemperature:15:sbe"}, binds)
    g.report(r.returncode == 3 and "corrected ECC 1" in r.stderr and len(r.stdout.splitlines()) == 7,
             f"volatile SBE on row eight, published {len(r.stdout.splitlines())}, exit {r.returncode} {r.stderr.strip()}")


def check_probe(g, fd, page, binds, reference):
    ref = runpy.run_path("frank_guard.py")
    # Inject a duplicate into a disposable guard. No new lease may be published.
    trial = ref["Guard"](bytearray(4096), (90, 103), max_run=30, sbe_delta_max=0)
    line = json.dumps([time.monotonic(), [[49, 82000, 103000, 562, 2505, 0, 0, 0],
                                          [42, 95000, 117000, 562, 2505, 0, 0, 0]]])
    trial.tick(line)
    trial.stop()
    try:
        trial.tick(line)
    except RuntimeError as error:
        g.report("duplicate" in str(error) and trial.n == 1 and trial.page[:4] == bytes(4),
                 "duplicate guard timestamp cannot renew the revoked lease")
    else:
        g.report(False, "duplicate guard timestamp accepted")
    guard = ref["Guard"](page, (90, 103), max_run=30, sbe_delta_max=0)
    env = {"NANO_GUARD_FD": str(fd), "CUDA_AUTO_BOOST": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    fixture = {name: str(OUT / name) for name in FIXTURES}
    buf = b""

    def receive():
        nonlocal buf
        buf = ref["pump_fd"](sampler.stdout.fileno(), guard, buf)
        guard.timely()

    def probe(mode, expected=0, *, extra=None, replace=None, active=True, omit_fd=False):
        files = [(source, "/" + name) for name, source in (fixture | (replace or {})).items()]
        with tempfile.TemporaryFile(dir="tmp") as trace:
            settings = dict(env, FAKE_CUDA_LOG=f"/proc/self/fd/{trace.fileno()}") | (extra or {})
            passed = (trace.fileno(), fd)
            if omit_fd:
                del settings["NANO_GUARD_FD"]
                passed = (trace.fileno(),)
            with g.spawn(DRIVER, "fake-cuda", [mode], settings, files, pass_fds=passed) as proc:
                try:
                    if active:
                        while True:
                            ready, _, _ = select.select([sampler.stdout, proc.stdout], [], [], 0.1)
                            guard.timely()
                            if sampler.stdout in ready:
                                receive()
                            if proc.stdout in ready:
                                break
                    out, err = proc.communicate(timeout=3)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            trace.seek(0)
            log = trace.read().decode().splitlines()
        calls = [line for line in log if line.startswith("cu")]
        clean = bool(log) and log[-1].endswith("context=0 module=0 memory=0 host_memory=0 streams=0 events=0")
        info = {}
        if expected == 0 and out:
            info = json.loads(out)
        ok = (proc.returncode == expected and bool(log) and (not out if expected else
              clean and not err and out.count("\n") == 1 and out.endswith("\n") and len(out) < 4096
              and info.get("camp") == 2 and info.get("ok") is True and info.get("probe") == mode
              and info.get("quarantined") is False))
        g.report(ok, f"{mode} exit={proc.returncode} CUDA calls={len(calls)} {out.strip()} {err.strip()}")
        if not ok:
            print("driver log tail", log[-14:])
        if expected == 0 and mode == "reject-s30":
            g.report([s for s in log if s.startswith("  = ") and s != "  = 0"] == ["  = 500"],
                     "only nonzero CUDA return was 500")
        return info, calls, err

    for why, pace, age, missing in (("no fd", 0, 0, True), ("revoked", 0, 0, False),
                                    ("stale", 30, 480, False), ("invalid", 101, 0, False)):
        stamp = (time.monotonic_ns() // 1000000 - age) & 0xffffffff
        struct.pack_into("=II", page, 0, pace, stamp)
        _, calls, _ = probe("vectors", 2 if missing else 3, active=False, omit_fd=missing)
        g.report(not calls, f"{why} guard prevents CUDA initialization")
    page[:8] = bytes(8)
    with g.spawn(SENSE, "fake-nvml", ["sense", "10", *HOST], dict(env, FAKE_NVML_SET=BASE),
                 binds, pass_fds=(fd,)) as sampler:
        try:
            while guard.n < 8:
                if not select.select([sampler.stdout], [], [], 2)[0]:
                    raise RuntimeError("missing warm-up samples")
                receive()
            guard.online = True
            g.report(guard.base_sbe == [0, 0] and guard.pct == 30, "eight validated samples, initial pace 30")
            for mode, settings in (("vectors", {"CUDA_AUTO_BOOST": "1"}),
                                   ("vectors", {"CUDA_DEVICE_ORDER": "FASTEST_FIRST"}),
                                   ("other", {})):
                _, calls, _ = probe(mode, 2, extra=settings)
                g.report(not calls, f"refused {mode} {settings} before cuInit")
            for mode, name, other in (("reject-s30", "s30.cubin", "v4c.cubin"),
                                      ("vectors-s30", "s30.cubin", "v4c.cubin"),
                                      ("vectors", "v4c.cubin", "s30.cubin"),
                                      ("vectors", "vectors.bin", "s30.cubin")):
                _, calls, err = probe(mode, 3, replace={name: fixture[other]})
                g.report(not calls and "digest" in err, f"wrong {name} refused before cuInit")
            info, calls, _ = probe("reject-s30")
            symbols = [call.split()[0] for call in calls]
            g.report(info.get("cuda") == 500 and info.get("lookup") == "fitq_input"
                     and sum("name=fitq_input" in c for c in calls) == 1
                     and symbols.count("cuModuleGetFunction") == symbols.count("cuModuleUnload") ==
                     symbols.count("cuCtxDestroy_v2") == 1
                     and not any(s.startswith(("cuMemAlloc", "cuStream", "cuLaunch")) for s in symbols),
                     f"S30 missing fitq_input, no allocations or launches, clean rollback {symbols}")
            for step in ("cuModuleUnload", "cuCtxDestroy_v2"):
                if step in symbols:
                    fault = f"{symbols.index(step)+1} refuse 719"
                    _, _, err = probe("reject-s30", 3, extra={"FAKE_CUDA_FAULT": fault})
                    g.report("Quarantined" in err, f"{step} rollback failure disqualifies CUDA 500")
            for step, code in (("cuModuleLoadData", 500), ("cuModuleGetFunction", 719)):
                fault = f"{symbols.index(step)+1} refuse {code}"
                _, _, err = probe("reject-s30", 3, extra={"FAKE_CUDA_FAULT": fault})
                g.report(step in err and str(code) in err, f"refused unrelated error {step} {code}")
            metadata, expected = reference
            for mode, prefix in (("vectors", "fitq_"), ("vectors-s30", "fitq_s30_")):
                info, calls, _ = probe(mode)
                ratios = info.get("relative_l2_squared", [])
                g.report(info.get("halves") == 18 and info.get("rows") == 2432 and info.get("masked") == 215
                         and len(ratios) == 9 and all(len(pair) == 2 and all(0 <= x <= 1e-8 for x in pair) for pair in ratios)
                         and info.get("output_sha256") == expected, f"{mode}: 18 halves, exact CPU output digest")
                if mode == "vectors-s30":
                    g.report(info.get("metadata_sha256") == metadata, f"19 S30 blocks match scale30.h {metadata}")
                entries = [prefix + "input"] * 9 + [prefix + "project_" + n for n in runpy.run_path("pack.py")["NAMES"]]
                for die in (0, 1):
                    launches = Counter(s.split("func=")[1].split()[0] for s in calls
                                       if s.startswith(f"cuLaunchKernel die={die} func="))
                    g.report(launches == Counter(entries), f"{mode} die {die}: 9 inputs, 9 matching projections")
                _, _, err = probe(mode, 3, extra={"FAKE_CUDA_BAD_RESULT": "1"})
                g.report("OutputInvalid" in err, f"{mode}: finite but wrong CPU output detected")
            _, _, err = probe("vectors-s30", 3, extra={"FAKE_S30_NEGATIVE_ZERO": "1"})
            g.report("masked row" in err, "S30 rejects negative zero on a masked row")
            info, calls, _ = probe("exchange")
            copies = [s for s in calls if s.startswith("cuMemcpy2DAsync_v2")]
            g.report(info.get("rows") == 3 and info.get("scatter") is True and len(copies) == 6
                     and all("w=12288 h=3" in c for c in copies)
                     and sum("sp=36864 dp=12800" in c for c in copies) == 2, f"pitched copies {copies}")
            for mode in POINTWISE:
                info, calls, _ = probe(mode)
                g.report(info.get("words_per_die") == 256 and info.get("dies") == 2
                         and sum(s.startswith("cuLaunchKernel ") for s in calls) == 2,
                         f"both dies, {mode}, exact results")
            close = next(n for n, call in enumerate(calls, 1) if call.startswith("cuCtxDestroy_v2"))
            _, _, err = probe("unsigned_offset", 3, extra={"FAKE_CUDA_FAULT": f"{close} refuse 719"})
            g.report("teardown" in err and "quarantine=true" in err, "explicit close failure suppresses success")
            _, _, err = probe("dequant", 3, extra={"FAKE_CUDA_OP": "unsigned-add"})
            g.report("OutputInvalid" in err, "wrong pointwise operation detected")
            guard.leave()
            _, calls, _ = probe("vectors", 3, active=False)
            g.report(not calls, "revoked lease after leave prevents cuInit")
        finally:
            guard.stop()
            out, err = sampler.communicate(timeout=15)
            g.report(sampler.returncode == 0 and not err and guard.n + len(out.splitlines()) >= 80 and page[:4] == bytes(4),
                     f"sense 10 + Guard, samples={guard.n + len(out.splitlines())} exit={sampler.returncode} {err.strip()}")
