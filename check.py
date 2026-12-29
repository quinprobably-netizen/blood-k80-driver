"""Offline test suite for the 31-symbol Blood K80 driver binding and unified dual-die owner.
Runs inside box.sh (no network, no GPU devices, all host NVIDIA libraries masked)."""
import collections
import glob
import os
import re
import resource
import runpy
import shutil
import struct
import subprocess
import sys
import tempfile
import time

RELEASE = "--release" in sys.argv
WORK = os.getcwd()
cap = 0 if resource.getrlimit(resource.RLIMIT_CORE)[1] == 0 else 1
resource.setrlimit(resource.RLIMIT_CORE, (cap, cap))

LOCK = "k80_fake_driver"
OLD = [
    "cuCtxCreate", "cuCtxDestroy", "cuMemAlloc", "cuMemFree",
    "cuMemAllocHost", "cuMemGetInfo",
    "cuMemcpyHtoD", "cuMemcpyDtoH", "cuMemcpyHtoDAsync", "cuMemcpyDtoHAsync",
    "cuMemcpy2DAsync", "cuStreamDestroy", "cuEventDestroy",
]
# Opaque CUDA handles cross Blood -> C as u64 (i64 in LLVM IR) vs C ptr; identical 64-bit register on x86-64.
# Symbols called via launch.c keep exact C `ptr` parameters directly.
HANDLE_POSITIONS = {
    "cuCtxDestroy_v2": {0},
    "cuCtxSetCurrent": {0},
    "cuModuleUnload": {0},
    "cuModuleGetFunction": {1},
    "cuFuncGetAttribute": {2},
    "cuMemFreeHost": {0},
    "cuStreamDestroy_v2": {0},
    "cuStreamWaitEvent": {0, 1},
    "cuEventDestroy_v2": {0},
    "cuEventRecord": {0, 1},
    "cuEventQuery": {0},
}
TILE_WORDS = [12, 14, 16, 20, 32, 36, 40, 44, 48]
FORMATS = ("fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")
# All entry points of the pinned v4c projection module, including clients that
# consume an existing scratch buffer without ever looking up fitq_input.
V4C_ENTRIES = (
    "fitq_input", *(f"fitq_{op}_{fmt}" for fmt in FORMATS for op in ("project", "project8")),
    "fitq_input_many", "fitq_many", "fitq_many2", "fitq_many4", "fitq_many8",
)
CLEAN = "context=0 module=0 memory=0 host_memory=0 streams=0 events=0"
NEEDED = {"libc.so.6", "libm.so.6"}

tally = collections.OrderedDict()


def check(group, ok, what):
    passed, total = tally.get(group, (0, 0))
    tally[group] = (passed + bool(ok), total + 1)
    if not ok:
        print(f"FAIL {group}: {what}", flush=True)
    return ok


def sh(*command, cwd=WORK, ok=True, env=None):
    started = time.monotonic()
    done = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if "--times" in sys.argv:
        print(f"{time.monotonic() - started:6.1f} s  {' '.join(command)[:100]}")
    if ok and done.returncode:
        sys.exit(f"{' '.join(command)} exited {done.returncode}\n{done.stdout[-3000:]}")
    return done.stdout if ok else done


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


# --- Sandbox checks

def isolation():
    masked = []
    for folder in ("/usr/lib", "/usr/lib32", "/usr/local/lib", "/opt"):
        if not os.path.exists(folder):
            continue
        for path, folders, files in os.walk(folder):
            if path.count("/") - folder.count("/") >= 3:
                folders.clear()
            masked += [os.path.join(path, f) for f in files
                       if re.match(r"lib(cuda|nvidia.*|nvcuvid)\.so", f)]
    readable = [p for p in masked if os.path.exists(p) and os.stat(p).st_size]
    check("isolation", not readable, f"readable NVIDIA libraries {readable[:3]}")
    nodes = [n for n in os.listdir("/dev") if "nvidia" in n or n in ("dri", "kfd")]
    check("isolation", not nodes, f"device nodes {nodes}")
    with open("/proc/net/dev") as f:
        links = [line.split(":")[0].strip() for line in f if ":" in line]
    check("isolation", links == ["lo"], f"network links {links}")
    check("isolation", "SSH_AUTH_SOCK" not in os.environ, "SSH agent")
    print(f"sandbox: {len(masked)} NVIDIA library names masked")


# --- Builds

def link_stub(names):
    path = f"{WORK}/driver/cuda/link/libk80_cuda_link.so"
    source = write(f"{WORK}/tmp/stub.c", "".join(f"int {n}(void) {{ return 34; }}\n" for n in names))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sh("clang", "-shared", "-fPIC", "-nostdlib", "-Wl,-soname,libcuda.so.1", "-o", path, source)


def build_fake(folder, exports, objects=("fake.o",)):
    script = write(f"{WORK}/tmp/exports", "{ global: " + " ".join(n + ";" for n in exports) + " local: *; };\n")
    os.makedirs(f"{WORK}/{folder}", exist_ok=True)
    sh("clang", "-shared", f"-Wl,--version-script={script}", "-Wl,-soname,libcuda.so.1", "-Wl,-z,now",
       "-Wl,-z,defs", "-o", f"{WORK}/{folder}/libcuda.so.1", *(f"{WORK}/tmp/{o}" for o in objects), "-lm")


def blood(*command, ok=True):
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as home:
        tree = shutil.copytree(f"{WORK}/driver", f"{home}/driver",
                               ignore=shutil.ignore_patterns(".blood", "__pycache__"))
        env = {k: v for k, v in os.environ.items() if k not in ("BLOOD_DB", "BLOOD_DAEMON", "LD_PRELOAD")}
        env.update(HOME=home, XDG_CACHE_HOME=f"{home}/cache", BLOOD_NO_VERDICT_CACHE="1")
        return sh("blood", *command, cwd=tree, ok=ok, env=env)


# --- Running smoke in an isolated chroot-like bwrap root

Run = collections.namedtuple("Run", "code out err calls log")


def run_smoke(args, fake_dir="fake", binds=(), env_extra=None, system=None, patience=30, pass_fds=(), binary="smoke"):
    log = f"{WORK}/tmp/log"
    os.makedirs(log, exist_ok=True)
    log_file = f"{log}/calls"
    if os.path.exists(log_file):
        os.remove(log_file)
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr/lib/ld-linux-x86-64.so.2", "/lib64/ld-linux-x86-64.so.2",
           "--proc", "/proc", "--dev", "/dev", "--ro-bind", f"{WORK}/{binary}", "/smoke"]
    for name in sorted(NEEDED):
        cmd += ["--ro-bind", f"/usr/lib/{name}", f"/usr/lib/{name}"]
    if fake_dir:
        cmd += ["--ro-bind", f"{WORK}/{fake_dir}", "/fake", "--setenv", "LD_LIBRARY_PATH", "/fake"]
    if system:
        cmd += ["--ro-bind", f"{WORK}/{system}/libcuda.so.1", "/usr/lib/libcuda.so.1"]
    for src, dst in binds:
        cmd += ["--ro-bind", src, dst]
    cmd += ["--bind", log, "/log", "--setenv", "FAKE_CUDA_LOG", "/log/calls"]
    if env_extra:
        for k, v in env_extra.items():
            cmd += ["--setenv", k, str(v)]
    cmd += ["/smoke", *args]
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              timeout=patience, pass_fds=pass_fds)
    except subprocess.TimeoutExpired:
        done = subprocess.CompletedProcess([], "timeout", "", f"timeout after {patience} s")
    lines = []
    if os.path.exists(log_file):
        with open(log_file) as f:
            lines = f.read().splitlines()
    calls = [line for line in lines if line.startswith(("cu", "old "))]
    return Run(done.returncode, done.stdout, done.stderr, calls, lines)


def entry(call):
    return call.split()[0]


# --- Independent reference math

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def expected_pointwise(op, n):
    bits = []
    for i in range(n):
        q = (0xFD + 37 * i) % 256
        if op.startswith("signed") and q > 127:
            q -= 256
        x = 2.0 - 0.25 * (i % 32)
        scaled = f32(q * 0.5)
        y = f32(scaled + x) if op.endswith("add") else f32(scaled * x)
        bits.append(f32_bits(y))
    return "".join(f"{b}\n" for b in bits)


def expected_dual_proj(code, rows, cols, masked=True):
    tile_w = TILE_WORDS[code]
    tiles_per_col = rows // 16
    last_col_base = ((cols // 16) - 1) * tiles_per_col * tile_w
    in_signs = [(0xa5a55a5a ^ (k * 13)) & 0xffffffff for k in range(cols // 32)]
    x = [f32(1.0 - (j % 32) * 0.0625) for j in range(cols)]
    scratch = [f32(x[j] * (-1.0 if ((in_signs[j // 32] >> (j % 32)) & 1) else 1.0)) for j in range(cols)]
    block_sums = []
    for b in range(cols // 128):
        s = f32(0.0)
        for k in range(128):
            s = f32(s + scratch[b * 128 + k])
        block_sums.append(s)
    total_x = f32(0.0)
    for bs in block_sums:
        total_x = f32(total_x + bs)

    out = []
    for die_i in (0, 1):
        out_signs = [(0x3c3cc3c3 ^ (k * 19 + die_i)) & 0xffffffff for k in range(rows // 32)]
        for r in range(rows):
            if masked and ((r + die_i) % 5 == 0):
                out.append(f32_bits(0.0))
                continue
            tr = r // 16
            idx0 = tr * tile_w + (r % tile_w)
            idx1 = last_col_base + tr * tile_w + ((r + 3) % tile_w)
            w_first = (idx0 * 2654435761 + die_i * 97 + 17) & 0xffffffff
            w_last = (idx1 * 2654435761 + die_i * 97 + 17) & 0xffffffff
            sign = -1.0 if ((out_signs[r // 32] >> (r % 32)) & 1) else 1.0
            scale = f32(0.25 + ((r + die_i * 7) % 16) * 0.0625)
            weight = f32((((w_first ^ w_last) & 0xff) - 128) * 0.0625)
            val = f32(sign * scale * f32(f32(total_x * 0.015625) + weight))
            out.append(f32_bits(val))
    return out


def expected_lm_head_probes(stage_bytes):
    code, rows, cols = 8, 131072, 3072
    tile_w = TILE_WORDS[code]
    tiles_per_col = rows // 16
    last_col_base = ((cols // 16) - 1) * tiles_per_col * tile_w
    piece_words = stage_bytes // 4
    in_signs = [(0xa5a55a5a ^ (k * 13)) & 0xffffffff for k in range(cols // 32)]
    out_signs = [(0x3c3cc3c3 ^ (k * 19)) & 0xffffffff for k in range(rows // 32)]
    x = [f32(0.5 - (j % 16) * 0.0625) for j in range(cols)]
    scratch = [f32(x[j] * (-1.0 if ((in_signs[j // 32] >> (j % 32)) & 1) else 1.0)) for j in range(cols)]
    total_x = f32(0.0)
    for b in range(cols // 128):
        s = f32(0.0)
        for k in range(128):
            s = f32(s + scratch[b * 128 + k])
        total_x = f32(total_x + s)

    def stream_word(die_i, w_idx):
        k = w_idx % piece_words
        return ((0x11223344 ^ (k * 7)) if die_i == 0 else (0x55667788 ^ (k * 11))) & 0xffffffff

    probes = [0, 1, 131071, 131072, 131073, 262143]
    out = []
    for gidx in probes:
        die_i = 0 if gidx < rows else 1
        r = gidx if die_i == 0 else gidx - rows
        tr = r // 16
        w_first = stream_word(die_i, tr * tile_w + (r % tile_w))
        w_last = stream_word(die_i, last_col_base + tr * tile_w + ((r + 3) % tile_w))
        sign = -1.0 if ((out_signs[r // 32] >> (r % 32)) & 1) else 1.0
        scale = f32(0.5 + (r % 8) * 0.125)
        weight = f32((((w_first ^ w_last) & 0xff) - 128) * 0.0625)
        val = f32(sign * scale * f32(f32(total_x * 0.015625) + weight))
        out.append(f32_bits(val))
    return out


# --- Test groups

def check_abi(names, wanted):
    sigs_fn = runpy.run_path(f"{WORK}/driver/signatures.py")["signatures"]

    def read_ll(paths, prefix="cu", kind="both"):
        found = {}
        for p in paths:
            with open(p) as f:
                found.update(sigs_fn(f.read(), prefix=prefix, kind=kind))
        return found

    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as out:
        blood("build", "--dev", "--emit", "ir", "smoke.main", "-o", f"{out}/ir")
        ir_paths = glob.glob(f"{out}/ir/*.ll")
        blood_cu = read_ll(ir_paths, prefix="cu", kind="declare")
        blood_k80 = read_ll(ir_paths, prefix="k80_", kind="declare")
    for src in ("cuda/launch.c", "fake/fake_cuda.c"):
        sh("clang", "-S", "-emit-llvm", "-O0", "-o", f"{WORK}/tmp/{os.path.basename(src)}.ll", f"{WORK}/driver/{src}")
    launch_cu = read_ll([f"{WORK}/tmp/launch.c.ll"], prefix="cu", kind="declare")
    launch_k80 = read_ll([f"{WORK}/tmp/launch.c.ll"], prefix="k80_", kind="define")
    double = read_ll([f"{WORK}/tmp/fake_cuda.c.ll"], prefix="cu", kind="define")

    # Assert overlapping cu* declarations between Blood IR and launch.c match identically (no silent overwrite).
    for sym in sorted(set(blood_cu) & set(launch_cu)):
        check("binding matches cuda.h", blood_cu[sym] == launch_cu[sym],
              f"Blood vs launch.c mismatch on {sym}: {blood_cu[sym]} vs {launch_cu[sym]}")

    binding = dict(blood_cu)
    binding.update(launch_cu)
    for name in names:
        types = list(wanted[name])
        check("fake matches cuda.h", double.get(name) == types, f"{name} {double.get(name)}, wanted {types}")
        expected_b = list(types)
        for pos in HANDLE_POSITIONS.get(name, ()):
            expected_b[1 + pos] = "i64"
        check("binding matches cuda.h", binding.get(name) == expected_b,
              f"{name} got {binding.get(name)}, wanted {expected_b}")
    extra = set(binding) - set(names)
    check("binding matches cuda.h", not extra, f"unexpected cu* declarations {extra}")

    # Cross-check ALL k80_* Blood FFI declarations against C definitions in launch.c!
    blood_k80.pop(LOCK, None)
    check("k80_* C shims match", set(blood_k80) == set(launch_k80),
          f"k80_* set diff {sorted(set(blood_k80) ^ set(launch_k80))}")
    for name in sorted(launch_k80):
        check("k80_* C shims match", blood_k80.get(name) == launch_k80[name],
              f"{name}: Blood {blood_k80.get(name)} vs C {launch_k80[name]}")


def check_imports(names):
    table = sh("nm", "-D", "--undefined-only", f"{WORK}/smoke")
    found = {line.split()[-1] for line in table.splitlines() if re.search(r" (cu[A-Z]|k80_fake_driver)", line)}
    check("imports", found == set(names) | {LOCK}, f"sym diff {sorted(found ^ (set(names) | {LOCK}))}")
    dynamic = sh("readelf", "-dW", f"{WORK}/smoke")
    needed = set(re.findall(r"NEEDED.*\[(.*)\]", dynamic))
    check("imports", needed <= NEEDED | {"libcuda.so.1"} and "libcuda.so.1" in needed, f"needed {needed}")
    check("imports", "RPATH" not in dynamic and "RUNPATH" not in dynamic, "unexpected RPATH/RUNPATH")
    versions = set(re.findall(r"GLIBC_[A-Z0-9_.]+", sh("readelf", "-VW", f"{WORK}/smoke")))
    print("glibc versions:", *sorted(versions, key=lambda v: (len(v), v)))


def check_missing(names, pw_cubin):
    every = names + OLD + [LOCK]
    args = ["pointwise", "/pw.cubin", "dequant", "33"]
    binds = [(pw_cubin, "/pw.cubin")]
    for name in names:
        build_fake(f"without/{name}", [n for n in every if n != name])
        run = run_smoke(args, fake_dir=f"without/{name}", binds=binds)
        check("missing symbol (-z now)",
              run.code == 127 and not run.out and f"undefined symbol: {name}" in run.err and not run.log,
              f"{name}: exit {run.code}, {len(run.calls)} calls, {run.err.strip()}")

    run = run_smoke(args, fake_dir=None, binds=binds)
    check("no library", run.code == 127 and not run.out and "libcuda.so.1: cannot open" in run.err,
          f"exit {run.code} {run.err.strip()}")

    os.makedirs(f"{WORK}/empty", exist_ok=True)
    run = run_smoke(args, fake_dir="empty", binds=binds, system="fake")
    check("system library", run.code == 0 and run.log and run.log[-1].endswith(CLEAN),
          f"control exit {run.code} {run.err.strip()}")
    run = run_smoke(args, fake_dir="without/cuMemcpy2DAsync_v2", binds=binds, system="fake")
    check("system library", run.code == 127 and not run.log, f"fallback leaked: exit {run.code}")

    build_fake("real", names + OLD)
    for fdir in ("real", "empty"):
        run = run_smoke(args, fake_dir=fdir, binds=binds, system="real")
        check("fake lock", run.code == 127 and f"undefined symbol: {LOCK}" in run.err and not run.log,
              f"{fdir}: started without lock, exit {run.code}")


def check_ownership():
    """A caller may borrow a CUDA resource, but cannot duplicate its release authority."""
    path = f"{WORK}/driver/smoke/ownership.blood"

    def reject(label, expected, source):
        write(path, "namespace smoke\n" + source)
        try:
            done = blood("check", ok=False)
            check("single CUDA owner", done.returncode != 0 and "smoke/ownership.blood" in done.stdout
                  and any(f"rejected {why}:" in done.stdout for why in expected),
                  f"{label} exit={done.returncode} {done.stdout[:300]}")
        finally:
            os.remove(path)

    for kind in ("cuda.Pinned", "cuda.ControlPage", "k80.K80"):
        for op in ("copy", "clone"):
            value = "p" if op == "copy" else "p.clone()"
            expected = ("live_view", "use_after_move") if op == "copy" else ("not_copyable", "copy_of_handle")
            reject(f"{kind} {op}", expected, f"""priv fn duplicate(move p: {kind}) -> ({kind}, {kind}) {{
    let other = {value}
    (p, other)
}}
""")
    reject("unmap during lease", ("live_view",), """
priv fn release_early(move page: cuda.ControlPage, mut k: k80.K80) needs { cuda.Api } {
    k.set_lease(.ControlPage(page))
    let _ = (try cuda.ControlPage.unmap(move page)).is_ok()
    let _ = (try k.lease_pace()).is_ok()
}
""")
    reject("unmap after open", ("live_view",), """
priv fn early(move page: cuda.ControlPage, cfg: k80.Config) needs { cuda.Api } {
    let local = cfg.clone()
    local.lease = .ControlPage(page)
    match (try k80.K80.open(local)) {
        .Ok(dev) => {
            let _ = (try cuda.ControlPage.unmap(move page)).is_ok()
            let _ = (try dev.lease_pace()).is_ok()
            k80.K80.release(move dev)
        }
        .Err(_) => { let _ = (try cuda.ControlPage.unmap(move page)).is_ok() }
    }
}
""")


def check_deferred_release(image):
    run = run_smoke(["timeout", "/fitq.cubin", "defer"], binds=[(image, "/fitq.cubin")])
    frees = [entry(c) for c in run.calls if entry(c) == "cuMemFreeHost"]
    check("deferred release", run.code == 0 and not run.err and len(frees) == 2 and run.log[-1].endswith(CLEAN),
          f"exit={run.code} frees={len(frees)} err={run.err!r} log={run.log[-1:]}")


def check_exchange_close(image):
    for mode in ("queued", "arrived", "in-flight", "sync"):
        run = run_smoke(["pipelined", "/fitq.cubin", mode], binds=[(image, "/fitq.cubin")],
                        env_extra={"FAKE_CUDA_PENDING": "1"})
        scatter = any("cuMemcpy2DAsync_v2 die=1 srcType=2 dstType=2" in c for c in run.calls)
        teardown = [c for c in run.calls if entry(c).startswith(
            ("cuEventDestroy", "cuStreamDestroy", "cuMemFree", "cuModuleUnload", "cuCtxDestroy"))]
        if mode == "sync":
            ok = scatter and run.code == 0 and run.out == "pipelined ok\n" and not run.err and run.log[-1].endswith(CLEAN)
        else:
            ok = (run.code == 3 and not run.out and "Fault.Order" in run.err and not teardown
                  and (mode == "in-flight" or (scatter and "unwaited async work" in run.err)))
        check("exchange close", ok, f"{mode}: exit={run.code} scatter={scatter} err={run.err!r} teardown={teardown[:1]}")


def check_switch_lease(image):
    # zero_bank has made the owner live on die 0. The switch to die 1
    # in sync_both takes 10 ms, crossing the 32-bit lease clock wrap.
    for age in (469, 470):
        fd = os.memfd_create("switch-lease", 0)
        try:
            os.ftruncate(fd, 4096)
            os.pwrite(fd, struct.pack("<II", 73, (1 << 32) - 5 - age), 0)
            run = run_smoke(["lease-page", "/fitq.cubin", str(fd)], pass_fds=(fd,),
                            binds=[(image, "/fitq.cubin"), (f"{WORK}/tmp/clock.so", "/clock.so")],
                            env_extra={"LD_PRELOAD": "/clock.so", "FAKE_CUDA_SLOW_SWITCH": "1"})
        finally:
            os.close(fd)
        switched = run.log.count("sleep_ns 10000000") == 1
        if age == 469:
            ok = run.code == 0 and run.out == "lease ok pace=73\n" and run.log[-1].endswith(CLEAN)
        else:
            ok = (run.code == 3 and not run.out and "LeaseExpired" in run.err
                  and run.calls and entry(run.calls[-1]) == "cuCtxSetCurrent")
        check("switch lease", switched and ok,
              f"age={age} exit={run.code} err={run.err!r} last={run.calls[-3:]}")


def check_wait_clocks(image):
    for which in ("single", "sync", "exchange"):
        # No pending event. Delay each successful query in turn, including
        # both downloads and both uploads in a blocking exchange.
        for query in range(1, {"single": 1, "sync": 2, "exchange": 4}[which] + 1):
            ticks = "0," * query + "26"
            run = run_smoke(["timeout", "/fitq.cubin", which],
                            binds=[(image, "/fitq.cubin"), (f"{WORK}/tmp/clock.so", "/clock.so")],
                            env_extra={"FAKE_CUDA_PENDING": "0", "LD_PRELOAD": "/clock.so", "K80_WAIT_MS": ticks})
            calls = [entry(c) for c in run.calls]
            check("late completion", run.code == 3 and not run.out and "Fault.Timeout" in run.err
                  and "timed out" in run.err and calls.count("cuEventQuery") == query and calls[-1] == "cuEventQuery",
                  f"{which} query={query} exit={run.code} err={run.err!r} last={run.calls[-1:]}")
        for ticks, fault in (("0,25", None), ("0,26", "timed out"), ("-1", "clock unavailable"),
                             ("0,-1", "clock unavailable"), ("0,10,5", "clock regressed")):
            run = run_smoke(["timeout", "/fitq.cubin", which],
                            binds=[(image, "/fitq.cubin"), (f"{WORK}/tmp/clock.so", "/clock.so")],
                            env_extra={"FAKE_CUDA_PENDING": "3", "LD_PRELOAD": "/clock.so", "K80_WAIT_MS": ticks})
            if fault:
                ok = (run.code == 3 and not run.out and "Fault.Timeout" in run.err and fault in run.err
                      and not any(entry(c).startswith(("cuEventDestroy", "cuMemFree", "cuCtxDestroy"))
                                  for c in run.calls))
            else:
                ok = run.code == 0 and not run.err and run.log[-1].endswith(CLEAN)
            check("wait clock", ok, f"{which} ticks={ticks} exit={run.code} err={run.err!r} log={run.log[-1:]}")


def check_retired_tickets(image):
    def run(mode):
        return run_smoke(["pipelined", "/fitq.cubin", mode], binds=[(image, "/fitq.cubin")],
                         env_extra={"FAKE_CUDA_PENDING": "2"})

    # Collecting a completion already proved by stream order must add no
    # context switch or query, even after both current uploads arrive.
    control = run("unclaimed")
    late = run("retired")
    for mode, r in (("unclaimed", control), ("retired", late)):
        check("retired upload", r.code == 0 and not r.err and r.out == "pipelined ok\n"
              and r.log[-1].endswith(CLEAN), f"{mode}: exit={r.code} err={r.err!r}")
    check("retired upload", list(map(entry, late.calls)) == list(map(entry, control.calls)),
          f"late={len(late.calls)} vs control={len(control.calls)} driver calls")
    for mode in ("replay", "too-old", "wrong-generation"):
        r = run(mode)
        check("invalid prior upload", r.code == 3 and not r.out and "foreign exchange ticket" in r.err
              and not any(entry(c).startswith(("cuStreamDestroy", "cuCtxDestroy", "cuMemFree")) for c in r.calls),
              f"{mode}: exit={r.code} err={r.err!r}")


def check_module_names(make_cubin, baseline):
    """Check name isolation without assuming a renamed module can compute v4c outputs."""
    renamed = tuple(name.replace("fitq_", "fitq_s30_", 1) for name in V4C_ENTRIES)
    check("packed module names", len(set(V4C_ENTRIES) | set(renamed)) == 48 and len(renamed) == 24,
          "expected 24 disjoint names per module")
    s30 = f"{WORK}/s30.cubin" if "--s30" in sys.argv else make_cubin(f"{WORK}/tmp/s30.cubin", renamed)
    partial = make_cubin(f"{WORK}/tmp/input-only.cubin", [renamed[0], *V4C_ENTRIES[1:]])
    old_input = make_cubin(f"{WORK}/tmp/old-input.cubin", [V4C_ENTRIES[0], *renamed[1:]])

    def lookups(run):
        return [c.split(" name=")[-1] for c in run.calls if entry(c) == "cuModuleGetFunction"]

    def clean(run):
        ops = [entry(c) for c in run.calls]
        return (not run.out and run.log and run.log[-1].endswith(CLEAN)
                and ops.count("cuModuleUnload") == ops.count("cuCtxDestroy_v2") == 1
                and not any(op.startswith(("cuMemAlloc", "cuMemcpy", "cuLaunch", "cuStream", "cuEvent"))
                            for op in ops))

    def direct(label, image, name, present):
        run = run_smoke(["lookup", "/fitq.cubin", name], binds=[(image, "/fitq.cubin")])
        expected = (0, "") if present else (3, "lookup 500\n")
        check(label, (run.code, run.err) == expected and lookups(run) == [name] and clean(run),
              f"{name} expected {expected}, exit={run.code} err={run.err!r} calls={run.calls}")

    for old, new in zip(V4C_ENTRIES, renamed, strict=True):
        direct("v4c direct lookup", baseline, old, True)
        direct("v4c refuses S30 names", baseline, new, False)
        direct("S30 direct lookup", s30, new, True)
        direct("S30 refuses v4c names", s30, old, False)

    # The old owner stops at fitq_input even on the unsafe partial rename.
    # Positive controls show why a direct client also needs all symbols isolated.
    for name in ("fitq_project_fq1p75", "fitq_project8_fq1p75", "fitq_many"):
        direct("input-only rename still resolves direct clients", partial, name, True)
    for image, expected in ((s30, ["fitq_input"]), (partial, ["fitq_input"]),
                            (old_input, ["fitq_input", "fitq_project_fq1p75"])):
        run = run_smoke(["dual-proj", "/fitq.cubin", "1", "256", "256"], binds=[(image, "/fitq.cubin")])
        check("v4c owner refuses mismatched entries", run.code == 3 and "cuModuleGetFunction" in run.err
              and "code: 500" in run.err and lookups(run) == expected and clean(run),
              f"{os.path.basename(image)} exit={run.code} err={run.err!r} calls={run.calls}")


def check_projections(fitq_cubin):
    seen = set()
    for code, fmt in enumerate(FORMATS):
        rows, cols = (1280, 1024) if code == 8 else (256, 256)
        run = run_smoke(["dual-proj", "/fitq.cubin", str(code), str(rows), str(cols)],
                        binds=[(fitq_cubin, "/fitq.cubin")], env_extra={"FAKE_CUDA_PENDING": "2"})
        lines = run.out.splitlines()
        got = [int(x) for x in lines[1:]]
        # smoke reads every uploaded word back and checks it in stored order.
        # The fake's two-word formula below assumes no v4 reshuffle.
        unchanged = code in (2, 4, 8)
        if unchanged:
            output_ok = got == expected_dual_proj(code, rows, cols)
        else:
            output_ok = len(got) == 2 * rows and all(
                any(got[d * rows:(d + 1) * rows]) and
                all(got[d * rows + r] == 0 for r in range(rows) if (r + d) % 5 == 0)
                for d in (0, 1))
        unit = 1 if unchanged else 8 * TILE_WORDS[code] * 4
        capacity = 4096 // unit * unit
        size = (rows // 16) * (cols // 16) * TILE_WORDS[code] * 4
        chunks = (size + capacity - 1) // capacity + sum(
            (n + 4095) // 4096 for n in (rows * 4, cols // 8, rows // 8, rows, cols * 4))
        launches = [c for c in run.calls if entry(c) == "cuLaunchKernel"]
        check("dual-die projection", run.code == 0 and lines[:1] == [f"chunks {chunks} {chunks}"]
              and output_ok and not run.err and len(launches) == 4 and
              all(any(f"die={d} func=fitq_project_{fmt} " in c for c in launches) for d in (0, 1)),
              f"{fmt} exit={run.code} hdr={lines[:1]} words={len(got)} err={run.err.strip()}")
        check("dual-die projection clean", bool(run.log) and run.log[-1].endswith(CLEAN), f"{run.log[-1:]}")
        check("event pending poll (600)", any("  = 600" in l for l in run.log), "no CUDA_ERROR_NOT_READY seen")
        seen |= {entry(c) for c in run.calls}
    return seen


def check_vectors(names, fitq_cubin, formats=FORMATS):
    # A separate library keeps the existing synthetic fault-injection tests intact.
    flags = ["-c", "-fPIC", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"]
    sh("clang++", *flags, "-std=c++17", "-fno-exceptions", "-fno-rtti", "-Wno-unknown-pragmas",
       "fitq_cpu.cpp", "-o", "tmp/cpu.o")
    sh("clang", *flags, "-DK80_V4C_CPU", "-Wno-unused-value", "driver/fake/fake_cuda.c", "-o", "tmp/vector.o")
    build_fake("cpu", names + [LOCK], ("vector.o", "cpu.o"))
    blood("build", "--release" if RELEASE else "--dev", "v4c.main", "-o", f"{WORK}/vector")

    def run(path, mode):
        return run_smoke([mode], "cpu", [(fitq_cubin, "/fitq.cubin"), (path, "/vector")], binary="vector")

    compare = runpy.run_path(f"{WORK}/driver/v4c/compare.py")["compare"]
    for name in sorted(formats, key=lambda name: name != "fq1p75"):
        compare(name, FORMATS.index(name), run, check, CLEAN)
    if "--s30" in sys.argv:
        sh("clang++", "-std=c++17", "-O2", "-fPIC", "-shared", "pack.cpp", "-o", "tmp/pack.so")
        runpy.run_path("pressure.py")["check_uploads"](run_smoke, check, CLEAN)


def check_pacing(fitq_cubin):
    # Charge both dies over one interval. Die 0 sets the bound for fq4 and die 1 for fq2.
    rows, cols = 4096, 6144
    for code, pace, age, fault in ((4, 1, 0, ""), (2, 1, 0, ""), (4, 2, 0, ""),
                                  (4, 1, 470, "LeaseExpired"), (4, 1, 468, "LeaseExpired"),
                                  (4, 1, 0, "interrupted")):
        fd = os.memfd_create("projection-lease", 0)
        try:
            os.ftruncate(fd, 4096)
            os.pwrite(fd, struct.pack("<II", pace, (1 << 32) - 5 - age), 0)
            env = {"NANO_GUARD_FD": fd, "LD_PRELOAD": "/clock.so"}
            if fault == "interrupted":
                env["FAKE_SLEEP_INTERRUPT"] = "1"
            run = run_smoke(["dual-proj", "/fitq.cubin", str(code), str(rows), str(cols)],
                            binds=[(fitq_cubin, "/fitq.cubin"), (f"{WORK}/tmp/clock.so", "/clock.so")],
                            env_extra=env, pass_fds=(fd,))
        finally:
            os.close(fd)
        sleeps = [int(l.split()[1]) for l in run.log if l.startswith("sleep_ns ")]
        if fault:
            count = 2 if age == 468 else 1
            ok = (run.code == 3 and fault in run.err and not run.out and len(sleeps) == count
                  and sleeps[0] == 10000000 and not any("Destroy" in c or "Free" in c for c in run.calls))
        else:
            rate = max(345/63, 361/66) * 351/361 if code == 4 else max(280/63, 296/66) * 547/569
            expected_ns = rows * cols * rate * 0.1 / pace
            ok = (not run.code and not run.err and len(run.out.splitlines()) == rows * 2 + 1
                  and abs(sum(sleeps) - expected_ns) <= 2 and run.log[-1].endswith(CLEAN))
        check("paced projection", ok, f"code={code} pace={pace} age={age} fault={fault} "
              f"exit={run.code} sleeps={sleeps} err={run.err.strip()}")


def check_functional(names, pw_cubin, fitq_cubin, res_cubin):
    seen = set()

    # 1. Pointwise compatibility
    for name, op in (("dequant", "signed-mul"), ("offset", "signed-add"),
                     ("unsigned_weight", "unsigned-mul"), ("unsigned_offset", "unsigned-add")):
        for n in (1, 33, 257):
            run = run_smoke(["pointwise", "/pw.cubin", name, str(n)], binds=[(pw_cubin, "/pw.cubin")])
            check("pointwise", run.code == 0 and run.out == expected_pointwise(op, n) and not run.err,
                  f"{name} n={n} exit {run.code} {run.err.strip()}")
            check("pointwise clean", bool(run.log) and run.log[-1].endswith(CLEAN), f"{name} {run.log[-1:]}")
            seen |= {entry(c) for c in run.calls}

    # 2. Full-width argument survival
    run = run_smoke(["widths"])
    want_codes = [1, 0, 0, 101, 0, 1, 0, 0, 2, 0, 1, 1, 400, 0, 0]
    check("full widths", run.code == 0 and run.out == "".join(f"{c}\n" for c in want_codes),
          f"exit {run.code} got {run.out.split()} err {run.err.strip()}")
    for line in ("cuInit flags=0x80000001", "cuDeviceGet ordinal=-5", "cuCtxCreate_v2 flags=0x80000004 device=0",
                 "cuMemAlloc_v2 die=0 bytes=68719476736",
                 "cuLaunchKernel function=0xf00000000000000f grid=2,3,4 block=5,6,2147483655 shared=0 stream=0 "
                 "extra=0 q=0xb scale=0xbe000000 x=0xc out=0xd"):
        check("full widths", line in run.calls, f"missing {line}")
    seen |= {entry(c) for c in run.calls}

    # 3. Unified dual-die FITQ2 projection (multi-chunk upload + multi-chunk fill_bank_u32_async + 600 polling)
    seen |= check_projections(fitq_cubin)
    check_pacing(fitq_cubin)

    # 4. Real 289 MiB / 303 MB per die lm_head (131,072 x 3,072 fq6) chunked upload + projection
    stage = 8 * 1024 * 1024
    run = run_smoke(["lm-head", "/fitq.cubin", str(stage)], binds=[(fitq_cubin, "/fitq.cubin")])
    lines = run.out.splitlines()
    want_probes = expected_lm_head_probes(stage)
    got_probes = [int(x) for x in lines[1:]] if len(lines) > 1 else []
    hdr_ok = bool(lines) and "lm_head rows=262144 bank=303080336 " in lines[0]
    chunks_ok = bool(lines) and "up=40,40 dn=1,1" in lines[0]
    check("lm_head 289 MiB/die",
          run.code == 0 and hdr_ok and chunks_ok and got_probes == want_probes and not run.err,
          f"exit={run.code} hdr={lines[:1]} got={got_probes} want={want_probes} err={run.err.strip()}")
    check("lm_head clean", bool(run.log) and run.log[-1].endswith(CLEAN), f"{run.log[-1:]}")
    seen |= {entry(c) for c in run.calls}

    # 5. Unified dual-die exchanges (scalar 1D async + 16-row and 64-row 2D batch async + DtoD scatter)
    for rows in (1, 16, 64):
        run = run_smoke(["exchange", "/fitq.cubin", str(rows)],
                        binds=[(fitq_cubin, "/fitq.cubin")],
                        env_extra={"FAKE_CUDA_PENDING": "1"})
        check("dual-die exchange",
              run.code == 0 and run.out == f"exchange ok rows={rows}\n" and not run.err,
              f"rows={rows} exit={run.code} out={run.out!r} err={run.err.strip()}")
        check("dual-die exchange clean", bool(run.log) and run.log[-1].endswith(CLEAN),
              f"rows={rows} {run.log[-1:]}")
        if rows == 1:
            check("scalar uses 1D async", any("cuMemcpyDtoHAsync_v2" in c for c in run.calls)
                  and any("cuMemcpyHtoDAsync_v2" in c for c in run.calls), "missing 1D async copies")
        else:
            check("batch uses 2D async", sum("cuMemcpy2DAsync_v2" in c for c in run.calls) >= 9,
                  f"expected >=9 2D copies, got {sum('cuMemcpy2DAsync_v2' in c for c in run.calls)}")
        seen |= {entry(c) for c in run.calls}

    # 6. Pipelined mixed batch->scalar exchange (`prior` + `next_side` non-aliasing + all 6 edges)
    run = run_smoke(["pipelined", "/fitq.cubin"],
                    binds=[(fitq_cubin, "/fitq.cubin")],
                    env_extra={"FAKE_CUDA_PENDING": "2"})
    check("pipelined mixed exchange & 6 edges",
          run.code == 0 and run.out == "pipelined ok\n" and not run.err and run.log[-1].endswith(CLEAN),
          f"exit={run.code} out={run.out!r} err={run.err.strip()} log={run.log[-1:]}")
    seen |= {entry(c) for c in run.calls}

    # 7. Inter-stream fork/join + secondary resident module via cuModuleLoadData
    run = run_smoke(["fork-join", "/fitq.cubin", "/res.cubin"],
                    binds=[(fitq_cubin, "/fitq.cubin"), (res_cubin, "/res.cubin")],
                    env_extra={"FAKE_CUDA_PENDING": "1"})
    check("stream fork/join", run.code == 0 and run.out == "123\n173\n" and not run.err,
          f"exit={run.code} out={run.out!r} err={run.err.strip()}")
    check("stream fork/join clean", bool(run.log) and run.log[-1].endswith(CLEAN), f"{run.log[-1:]}")
    check("stream wait event", sum("cuStreamWaitEvent" in c for c in run.calls) == 4, "expected 4 cuStreamWaitEvent calls")
    seen |= {entry(c) for c in run.calls}

    # 8. Real 4 KiB NANO_GUARD_FD shared-memory lease page (incl. pace readout, boundaries & 32-bit wrap)
    for label, pace, age_offset_ms, want_ok in (
        ("fresh lease pace=73", 73, 10, True),
        ("revoked pace=0", 0, 10, False),
        ("invalid pace=101", 101, 10, False),
        ("boundary age=480ms", 80, 480, False),
        ("stale age=600ms", 80, 600, False),
    ):
        fd = os.memfd_create("nano-guard-test", 0)
        try:
            os.ftruncate(fd, 4096)
            now_ms = int(time.monotonic() * 1000) & 0xffffffff
            stamp = (now_ms - age_offset_ms) & 0xffffffff
            os.pwrite(fd, struct.pack("<II", pace, stamp), 0)
            run = run_smoke(["lease-page", "/fitq.cubin", str(fd)],
                            binds=[(fitq_cubin, "/fitq.cubin")], pass_fds=(fd,))
            if want_ok:
                check("memfd lease",
                      run.code == 0 and run.out == f"lease ok pace={pace}\n" and run.log[-1].endswith(CLEAN),
                      f"{label}: exit={run.code} out={run.out!r} err={run.err.strip()} log={run.log[-1:]}")
            else:
                check("memfd lease", run.code == 3 and "LeaseExpired" in run.err and not run.calls,
                      f"{label}: exit={run.code} calls={len(run.calls)} err={run.err.strip()}")
        finally:
            os.close(fd)

    # 9. Every single one of the 31 Driver API symbols must have been reached in good runs!
    for name in names:
        check("all 31 symbols reached", name in seen, f"unreached symbol: {name}")


def check_safety_and_faults(pw_cubin, fitq_cubin):
    # 1. Unwritten row NaN sentinel caught
    run = run_smoke(["dual-proj", "/fitq.cubin", "4", "256", "256"],
                    binds=[(fitq_cubin, "/fitq.cubin")],
                    env_extra={"FAKE_CUDA_SKIP_ROW": "17"})
    check("unwritten NaN caught", run.code == 3 and not run.out and "OutputInvalid" in run.err,
          f"exit={run.code} out={run.out[:30]!r} err={run.err.strip()}")

    # 2. cuFuncGetAttribute thread limit clamping
    run = run_smoke(["dual-proj", "/fitq.cubin", "4", "256", "256"],
                    binds=[(fitq_cubin, "/fitq.cubin")],
                    env_extra={"FAKE_CUDA_MAX_THREADS": "256"})
    check("func max_threads clamp", run.code == 0 and any("block=32,8,1" in c for c in run.calls)
          and run.log[-1].endswith(CLEAN), f"exit={run.code} err={run.err.strip()}")

    # 3. OOM / headroom check via cuMemGetInfo_v2 rolls back cleanly before allocation
    run = run_smoke(["lm-head", "/fitq.cubin", str(8 * 1024 * 1024)],
                    binds=[(fitq_cubin, "/fitq.cubin")],
                    env_extra={"FAKE_CUDA_VRAM_MB": "200"})
    check("vram headroom OOM", run.code == 3 and not run.out and "OutOfMemory" in run.err
          and run.log[-1].endswith(CLEAN), f"exit={run.code} err={run.err.strip()} log={run.log[-1:]}")

    # 4. Pre-live setup fault injection on Die 1 must roll back BOTH dies cleanly (0 leaks!)
    probe = run_smoke(["dual-proj", "/fitq.cubin", "4", "256", "256"], binds=[(fitq_cubin, "/fitq.cubin")])
    first_copy = next(i for i, c in enumerate(probe.calls) if entry(c) == "cuMemcpyHtoDAsync_v2")
    # A lookup failure on the second die must release resources already
    # reserved on the first die without sending either die any work.
    input_lookups = [i + 1 for i, c in enumerate(probe.calls[:first_copy])
                     if entry(c) == "cuModuleGetFunction" and c.endswith(" name=fitq_input")]
    if check("dual-die input lookup", len(input_lookups) == 2, f"input lookups at {input_lookups}"):
        run = run_smoke(["dual-proj", "/fitq.cubin", "4", "256", "256"],
                        binds=[(fitq_cubin, "/fitq.cubin")],
                        env_extra={"FAKE_CUDA_FAULT": f"{input_lookups[1]} refuse 500"})
        ops = [entry(c) for c in run.calls]
        check("second die missing input", run.code == 3 and not run.out and "cuModuleGetFunction" in run.err
              and "code: 500" in run.err and run.log and run.log[-1].endswith(CLEAN)
              and ops.count("cuModuleUnload") == ops.count("cuCtxDestroy_v2") == 2
              and not any(op.startswith(("cuMemcpy", "cuLaunch")) for op in ops),
              f"exit={run.code} err={run.err!r} calls={run.calls} log={run.log[-1:]}")
    setup_targets = [
        ("cuDeviceGetCount", "refuse"),
        ("cuCtxCreate_v2", "refuse"),
        ("cuModuleLoad", "refuse"),
        ("cuFuncGetAttribute", "refuse"),
        ("cuMemGetInfo_v2", "hollow"),
        ("cuMemAlloc_v2", "refuse"),
        ("cuMemAllocHost_v2", "refuse"),
        ("cuStreamCreate", "refuse"),
        ("cuEventCreate", "refuse"),
    ]
    for sym, mode in setup_targets:
        hits = [i + 1 for i, c in enumerate(probe.calls[:first_copy]) if entry(c) == sym]
        k = hits[-1]
        code = 0 if mode == "hollow" else 300 + k
        run = run_smoke(["dual-proj", "/fitq.cubin", "4", "256", "256"],
                        binds=[(fitq_cubin, "/fitq.cubin")],
                        env_extra={"FAKE_CUDA_FAULT": f"{k} {mode} {code}"})
        check("setup rollback", run.code == 3 and not run.out and run.log[-1].endswith(CLEAN),
              f"{sym}@{k} ({mode}): exit={run.code} err={run.err.strip()} log={run.log[-1:]}")

    # 5. Live-time faults fail closed with no output and no premature teardown
    for sym in ("cuMemcpyHtoDAsync_v2", "cuLaunchKernel", "cuEventQuery"):
        k = next(i + 1 for i, c in enumerate(probe.calls) if entry(c) == sym)
        run = run_smoke(["dual-proj", "/fitq.cubin", "4", "256", "256"],
                        binds=[(fitq_cubin, "/fitq.cubin")],
                        env_extra={"FAKE_CUDA_FAULT": f"{k} refuse 719"})
        check("live fault fails closed",
              run.code == 3 and not run.out and "719" in run.err
              and not any(entry(c) in ("cuMemFree_v2", "cuMemFreeHost", "cuCtxDestroy_v2") for c in run.calls),
              f"{sym}@{k}: exit={run.code} err={run.err.strip()}")

    xprobe = run_smoke(["exchange", "/fitq.cubin", "16"], binds=[(fitq_cubin, "/fitq.cubin")])
    k2d = next(i + 1 for i, c in enumerate(xprobe.calls) if entry(c) == "cuMemcpy2DAsync_v2")
    run = run_smoke(["exchange", "/fitq.cubin", "16"], binds=[(fitq_cubin, "/fitq.cubin")],
                    env_extra={"FAKE_CUDA_FAULT": f"{k2d} refuse 700"})
    check("2D exchange fault fails closed", run.code == 3 and not run.out and "700" in run.err,
          f"2d@{k2d}: exit={run.code} err={run.err.strip()}")

    # 6. Quarantine persistence: after live fault, 0 teardown calls and 0 driver calls on follow-up ops
    run = run_smoke(["quarantine", "/fitq.cubin"], binds=[(fitq_cubin, "/fitq.cubin")])
    err_lines = run.err.splitlines()
    teardown_syms = {"cuMemFree_v2", "cuMemFreeHost", "cuStreamDestroy_v2", "cuEventDestroy_v2", "cuCtxDestroy_v2"}
    check("quarantine persistence",
          run.code == 3 and not run.out and len(err_lines) == 3
          and "Order" in err_lines[0] and "Quarantined" in err_lines[1] and "Quarantined" in err_lines[2]
          and not (teardown_syms & {entry(c) for c in run.calls})
          and sum(entry(c) == "cuInit" for c in run.calls) == 1,
          f"exit={run.code} err={err_lines} calls={len(run.calls)}")

    # 7. GPU wait timeout enforcement
    run = run_smoke(["timeout", "/fitq.cubin"],
                    binds=[(fitq_cubin, "/fitq.cubin")],
                    env_extra={"FAKE_CUDA_PENDING": "999999"})
    check("wait timeout", run.code == 3 and not run.out and "Timeout" in run.err,
          f"exit={run.code} err={run.err.strip()}")

    # 8. Bad ELF images refused BEFORE cuModuleLoadData AND BEFORE cuModuleLoad!
    with open(pw_cubin, "rb") as f:
        whole = f.read()
    for label, data in (
        ("empty", b""),
        ("truncated", whole[:-1]),
        ("PTX text", b".version 7.4\n.target sm_37\n" + b" " * 100),
    ):
        bad = f"{WORK}/tmp/bad.cubin"
        with open(bad, "wb") as f:
            f.write(data)
        run = run_smoke(["pointwise", "/bad.cubin", "dequant", "33"], binds=[(bad, "/bad.cubin")])
        check("bad image not sent",
              run.code == 3 and run.err == "fault -1\n" and "cuModuleLoadData image=set" not in run.calls
              and run.log[-1].endswith(CLEAN),
              f"loadData {label}: exit={run.code} err={run.err.strip()!r}")
        run_f = run_smoke(["dual-proj", "/bad.cubin", "4", "256", "256"], binds=[(bad, "/bad.cubin")])
        check("bad image not sent",
              run_f.code == 3 and not run_f.out and not any(entry(c) == "cuModuleLoad" for c in run_f.calls)
              and run_f.log[-1].endswith(CLEAN),
              f"loadFile {label}: exit={run_f.code} err={run_f.err.strip()!r}")


# --- Mutation checks

CUDA, LAUNCH, K80DEV, SMOKE = "cuda/cuda.blood", "cuda/launch.c", "k80/device.blood", "smoke/smoke.blood"
MUTANTS = [
    ("32-bit context handle in cuCtxSetCurrent", "binding matches cuda.h", CUDA,
     [("fn set_current(context: u64) -> i32", "fn set_current(context: u32) -> i32"),
      ("check(Api.set_current(context))?", "check(Api.set_current((context & 0xffffffff).to_u32()))?")]),
    ("cuMemAllocHost without _v2", "link", CUDA, [('"cuMemAllocHost_v2"', '"cuMemAllocHost"')]),
    ("cuMemcpy2DAsync without _v2", "link-c", LAUNCH, [("cuMemcpy2DAsync_v2(&desc", "cuMemcpy2DAsync(&desc")]),
    ("drop wait_die after fill_bank_u32_async (STAGE overwrite race)", "dual-die projection", K80DEV,
     [("        k.wait_die(die)?\n        done_words += chunk_words", "        done_words += chunk_words")]),
    ("skip close on early return", "deferred release", K80DEV,
     [("if !k.closed { let _ = (try k.close()).is_ok() }", "")]),
    ("allow clock rollback between polls", "wait clock", K80DEV,
     [("if now < k.last_wait_ms", "if false")]),
    ("forget an upload proved by a later event", "retired upload", K80DEV,
     [("k.xchg.prior[di] = .Complete(prior)", "k.xchg.prior[di] = .None")]),
    ("clear work submitted after the upload record", "exchange close", K80DEV,
     [("k.xchg.phase[si] = if down { .Visible } else { .Arrived }",
       "k.xchg.phase[si] = if down { .Visible } else { .Arrived }\n            k.dies[di].main_pending = false")]),
    ("drop cuCtxSetCurrent in K80.select", "dual-die projection", K80DEV,
     [('drv_unit("cuCtxSetCurrent", try cuda.set_current(ctx))', 'drv_unit("cuCtxSetCurrent", .Ok(()))')]),
    ("upload stored words without v4 reorder", "dual-die projection", K80DEV,
     [("reorder_streams(mut chunk, n / slab * 128, 16, p.code)?", "")]),
    ("discard projection energy", "paced projection", K80DEV,
     [("k.rest.worked(began, ended, pace)", "k.rest.clear_stretch()\n    k.rest.worked(began, ended, pace)")]),
    ("ignore expiry during projection rest", "paced projection", K80DEV,
     [("        let _ = k.lease_pace()?\n        left -= slice", "        left -= slice")]),
    ("swap width and pitch in 2D HtoD", "dual-die exchange", K80DEV,
     [("copy_2d_htod_async(dev_addr, pitch_bytes, pinned, src_off, width_bytes, width_bytes, rows, stream)",
       "copy_2d_htod_async(dev_addr, width_bytes, pinned, src_off, width_bytes, width_bytes, rows, stream)")]),
    ("skip UNWRITTEN NaN check", "unwritten NaN caught", K80DEV,
     [("if raw.len() != p.y_bytes || !all_finite_le_bytes(raw.view_of())", "if raw.len() != p.y_bytes")]),
    ("skip is_whole_elf guard", "bad image not sent", CUDA, [("if !is_whole_elf(image)", "if false")]),
    ("skip validate_cubin_file guard", "bad image not sent", CUDA,
     [("if Api.validate_cubin_file(c_path) != 0", "if false")]),
    ("drop fake lock in smoke", "fake lock", SMOKE, [("        if Lock.fake() != 1 { return 4 }\n", "")]),
]


def run_mutants(names, wanted, pw_cubin, fitq_cubin, res_cubin):
    runners = {
        "binding matches cuda.h": lambda: check_abi(names, wanted),
        "dual-die projection": lambda: check_projections(fitq_cubin),
        "deferred release": lambda: check_deferred_release(fitq_cubin),
        "wait clock": lambda: check_wait_clocks(fitq_cubin),
        "retired upload": lambda: check_retired_tickets(fitq_cubin),
        "exchange close": lambda: check_exchange_close(fitq_cubin),
        "paced projection": lambda: check_pacing(fitq_cubin),
        "dual-die exchange": lambda: check_functional(names, pw_cubin, fitq_cubin, res_cubin),
        "unwritten NaN caught": lambda: check_safety_and_faults(pw_cubin, fitq_cubin),
        "bad image not sent": lambda: check_safety_and_faults(pw_cubin, fitq_cubin),
        "fake lock": lambda: check_missing(names, pw_cubin),
        "missing symbol (-z now)": lambda: check_missing(names, pw_cubin),
    }
    survivors = 0

    def judge(name, group):
        tally.clear()
        with open(os.devnull, "w") as quiet:
            sys.stdout, saved = quiet, sys.stdout
            try:
                runners[group]()
            finally:
                sys.stdout = saved
        passed, total = tally[group]
        print(f"{'caught' if passed < total else 'SURVIVED'}  {name}: {group} {passed}/{total}", flush=True)
        return passed == total

    for name, group, rel_file, edits in MUTANTS:
        path = f"{WORK}/driver/{rel_file}"
        with open(path) as f:
            orig = text = f.read()
        for old, new in edits:
            if text.count(old) != 1:
                sys.exit(f"mutant {name}: {old!r} count={text.count(old)}")
            text = text.replace(old, new)
        write(path, text)
        if group == "link":
            manifest = f"{WORK}/driver/cuda/package.blood"
            with open(manifest) as f:
                m_orig = f.read()
            write(manifest, m_orig.replace('"cuMemAllocHost_v2"', '"cuMemAllocHost"'))
            done = blood("build", "--dev", "smoke.main", "-o", f"{WORK}/smoke", ok=False)
            write(manifest, m_orig)
            caught = done.returncode != 0 and "undefined symbol: cuMemAllocHost" in done.stdout
            print(f"{'caught' if caught else 'SURVIVED'}  {name}: link stub refused legacy symbol", flush=True)
            survivors += not caught
        elif group == "link-c":
            hdr = f"{WORK}/driver/cuda/cu_abi.h"
            with open(hdr) as f:
                h_orig = f.read()
            write(hdr, h_orig.replace("cuMemcpy2DAsync_v2", "cuMemcpy2DAsync"))
            done = blood("build", "--dev", "smoke.main", "-o", f"{WORK}/smoke", ok=False)
            write(hdr, h_orig)
            caught = done.returncode != 0 and "undefined symbol: cuMemcpy2DAsync" in done.stdout
            print(f"{'caught' if caught else 'SURVIVED'}  {name}: link stub refused legacy C symbol", flush=True)
            survivors += not caught
        else:
            blood("build", "--dev", "smoke.main", "-o", f"{WORK}/smoke")
            survivors += judge(name, group)
        write(path, orig)

    os.environ["BLOOD_CC"] = write(
        f"{WORK}/tmp/lazy",
        '#!/bin/bash\nexec /usr/bin/clang "${@/-Wl,-z,relro,-z,now/-Wl,-z,lazy}"\n',
    )
    os.chmod(os.environ["BLOOD_CC"], 0o700)
    blood("build", "--dev", "smoke.main", "-o", f"{WORK}/smoke")
    survivors += judge("symbols bound lazily", "missing symbol (-z now)")
    print(f"{'FAIL' if survivors else 'PASS'} {len(MUTANTS) + 1} mutants, {survivors} survived")
    return 1 if survivors else 0


def finish():
    failed = sum(total - passed for passed, total in tally.values())
    for group, (passed, total) in tally.items():
        print(f"{passed:4}/{total:<4} {group}")
    total_ok = sum(p for p, _ in tally.values())
    print(f"{'FAIL' if failed else 'PASS'} dual-die K80 Blood driver ABI + owner, fake libcuda only "
          f"({'release' if RELEASE else 'dev'} build, {total_ok} checks passed, {failed} failed)")
    return 1 if failed else 0


def main():
    isolation()
    with open(f"{WORK}/driver/abi.txt") as f:
        wanted = {w[0]: w[1:] for w in (line.split() for line in f if line.strip() and not line.startswith("#"))}
    names = sorted(wanted)
    check("symbol list", len(names) == 31, f"expected 31 CUDA symbols in abi.txt, got {len(names)}")

    stopped = blood("build", "--dev", "smoke.main", "-o", f"{WORK}/smoke", ok=False)
    check("no stub, no link", stopped.returncode != 0 and "k80_cuda_link" in stopped.stdout, stopped.stdout[-300:])

    link_stub(names + [LOCK])
    sh("clang", "-c", "-fPIC", "-O1", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-Wno-unused-value",
       "-o", f"{WORK}/tmp/fake.o", f"{WORK}/driver/fake/fake_cuda.c")
    build_fake("fake", names + OLD + [LOCK])

    blood("check")
    print("lint", blood("lint").strip())
    print("vm tests:", blood("test", "--engine", "vm").strip().splitlines()[-1])

    make_cubin = runpy.run_path(f"{WORK}/driver/fake/cubin.py")["make_cubin"]
    pw_cubin = make_cubin(f"{WORK}/tmp/pw.cubin", ["dequant", "offset", "unsigned_weight", "unsigned_offset"])
    sh("clang", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-o", f"{WORK}/tmp/clock.so",
       f"{WORK}/driver/fake/clock.c")
    if "--v4c" in sys.argv:
        # check.sh pins both the GC image and its matching ABI header. The fake
        # resolves the actual ELF entry names but never runs a GPU instruction.
        fitq_cubin = f"{WORK}/v4c.cubin"
    else:
        fitq_cubin = make_cubin(f"{WORK}/tmp/fitq.cubin", V4C_ENTRIES)
    res_cubin = make_cubin(f"{WORK}/tmp/res.cubin", ["side_mark", "main_combine"])

    if "--mutants" in sys.argv:
        return run_mutants(names, wanted, pw_cubin, fitq_cubin, res_cubin)

    blood("build", "--release" if RELEASE else "--dev", "smoke.main", "-o", f"{WORK}/smoke")
    check_abi(names, wanted)
    check_imports(names)
    check_ownership()
    check_module_names(make_cubin, fitq_cubin)
    check_exchange_close(fitq_cubin)
    check_retired_tickets(fitq_cubin)
    check_deferred_release(fitq_cubin)
    check_switch_lease(fitq_cubin)
    check_wait_clocks(fitq_cubin)
    check_functional(names, pw_cubin, fitq_cubin, res_cubin)
    if "--v4c" in sys.argv:
        check_vectors(names, fitq_cubin)
    check_safety_and_faults(pw_cubin, fitq_cubin)
    check_missing(names, pw_cubin)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
