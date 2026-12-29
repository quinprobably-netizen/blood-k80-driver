"""Offline tests of the NVML binding and the supervisor. check.sh runs this inside ../box.sh."""
import collections
import glob
import hashlib
import io
import json
import mmap
import os
import random
import re
import resource
import runpy
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types

WORK = os.getcwd()
TREE = f"{WORK}/tree"
hostpolicy = runpy.run_path(f"{TREE}/fake/hostpolicy.py")
serve_hostpolicy, status = hostpolicy["serve"], hostpolicy["status"]
RELEASE = "--release" in sys.argv
MODE = "--release" if RELEASE else "--dev"
hard = 0 if resource.getrlimit(resource.RLIMIT_CORE)[1] == 0 else 1
resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))

LOCK = "k80_fake_nvml"
SONAME = "libnvidia-ml.so.1"
LIBC = {"libc.so.6", "libm.so.6"}
ENGINE = "/engine/llama-server.bin"
DEVICES = ("0000:01:00.0", "0000:02:08.0", "0000:02:10.0", "0000:03:00.0", "0000:04:00.0")
# Lines as HostPolicy writes them.
BOOT_LOG = (b"[    1.250000] NVRM: loading NVIDIA UNIX x86_64 Kernel Module  470.256.02\n"
            b"[    1.310000] pcieport 0000:00:01.0: AER: enabled with IRQ 30\n")
XID = b"[ 5123.456789] NVRM: Xid (PCI:0000:03:00): 79, GPU has fallen off the bus.\n"
AER = b"[ 5123.456790] pcieport 0000:02:08.0: AER: Corrected error received: 0000:03:00.0\n"

tally = collections.OrderedDict()


def check(group, ok, what=""):
    passed, total = tally.get(group, (0, 0))
    tally[group] = (passed + bool(ok), total + 1)
    if not ok:
        print(f"FAIL {group}: {what}", flush=True)
    return ok


def sh(*command, cwd=WORK, ok=True, env=None):
    done = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if ok and done.returncode:
        sys.exit(f"{' '.join(command)} exited {done.returncode}\n{done.stdout[-3000:]}")
    return done.stdout if ok else done


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if isinstance(text, bytes) else "w") as f:
        f.write(text)
    return path


def write_atomic(path, text):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb" if isinstance(text, bytes) else "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return path


def read(path):
    with open(path) as f:
        return f.read()


def load(path, name):
    module = types.ModuleType(name)
    exec(compile(read(path), path, "exec"), vars(module))
    return module


# --- Builds

def isolation():
    readable, masked = [], 0
    for folder in ("/usr/lib", "/usr/lib32", "/usr/local/lib", "/opt"):
        for path, folders, files in os.walk(folder):
            if path.count("/") - folder.count("/") >= 3:
                folders.clear()
            for f in files:
                if re.match(r"lib(cuda|nvidia.*|nvcuvid)\.so", f):
                    masked += 1
                    p = os.path.join(path, f)
                    if os.path.exists(p) and os.stat(p).st_size:
                        readable.append(p)
    check("isolation", not readable, f"readable NVIDIA libraries {readable[:3]}")
    nodes = [n for n in os.listdir("/dev") if "nvidia" in n or n in ("dri", "kfd")]
    check("isolation", not nodes, f"device nodes {nodes}")
    with open("/proc/net/dev") as f:
        links = [line.split(":")[0].strip() for line in f if ":" in line]
    check("isolation", links == ["lo"], f"network links {links}")
    print(f"sandbox: {masked} NVIDIA library names masked")


def link_stub(names):
    source = write(f"{WORK}/tmp/stub.c", "".join(f"int {n}(void) {{ return 34; }}\n" for n in names))
    os.makedirs(f"{TREE}/nvml/link", exist_ok=True)
    sh("clang", "-shared", "-fPIC", "-nostdlib", f"-Wl,-soname,{SONAME}", "-o",
       f"{TREE}/nvml/link/libk80_nvml_link.so", source)


def build_fake(folder, exports):
    script = write(f"{WORK}/tmp/exports", "{ global: " + " ".join(n + ";" for n in exports) + " local: *; };\n")
    os.makedirs(f"{WORK}/{folder}", exist_ok=True)
    sh("clang", "-shared", f"-Wl,--version-script={script}", f"-Wl,-soname,{SONAME}", "-Wl,-z,now",
       "-o", f"{WORK}/{folder}/{SONAME}", f"{WORK}/tmp/fake.o")


def blood(*command, ok=True, shipping=False):
    """Runs blood with an empty cache on a fresh copy of the tree. A shipping tree has no smoke package."""
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as home:
        skip = [".blood", "fake"] + (["smoke"] if shipping else [])
        tree = shutil.copytree(TREE, f"{home}/tree", ignore=shutil.ignore_patterns(*skip))
        if not shipping:
            write(f"{tree}/workspace.blood", 'Workspace { members: ["nvml", "supervisor", "smoke"] }\n')
        env = {k: v for k, v in os.environ.items() if k not in ("BLOOD_DB", "BLOOD_DAEMON", "LD_PRELOAD")}
        env.update(HOME=home, XDG_CACHE_HOME=f"{home}/cache", BLOOD_NO_VERDICT_CACHE="1")
        return sh("blood", *command, cwd=tree, ok=ok, env=env)


def build_reader():
    """A C program around cuda/launch.c, whose k80_lease_read is what the GPU worker uses."""
    source = write(f"{WORK}/reader/reader.c", r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
int32_t k80_lease_map_fd(int32_t fd, uint64_t *out_addr);
int32_t k80_lease_read(uint64_t addr, uint32_t *out_pace, uint32_t *out_age_ms);
int cuLaunchKernel(void) { return 999; }
int cuMemcpyHtoDAsync_v2(void) { return 999; }
int cuMemcpyDtoHAsync_v2(void) { return 999; }
int cuMemcpy2DAsync_v2(void) { return 999; }
int main(int argc, char **argv) {
    uint64_t at = 0;
    if (argc != 3 || k80_lease_map_fd(atoi(argv[1]), &at) != 0) return 1;
    for (int i = 0; i < atoi(argv[2]); ++i) {
        uint32_t pace = 0, age = 0;
        double entered;
        char tag[57] = {0};
        if (k80_lease_read(at, &pace, &age) != 0) return 2;
        memcpy(&entered, (char *)(uintptr_t)at + 64, 8);
        memcpy(tag, (char *)(uintptr_t)at + 72, 56);
        printf("%u %u %.9f %s\n", pace, age, entered, *tag ? tag : "-");
        fflush(stdout);
        nanosleep(&(struct timespec){0, 20000000}, NULL);
    }
    return 0;
}
''')
    sh("clang", "-O1", "-o", f"{WORK}/reader/reader", source, f"{WORK}/reader/launch.c")


def build_clock_fault():
    """Preload injector for watch_loop CLOCK_MONOTONIC failures and rollbacks."""
    source = write(f"{WORK}/tmp/clock_fault.c", r'''
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static const char *cfg_mode;
static const char *cfg_phase;
static uint32_t cfg_min_pace;
static int cfg_nth;
static int cfg_wait_sleep;
static int cfg_fd = -1;

static int armed, seen, slept, triggered, saw_other;
static uint64_t last_ns;
static uint64_t back_ns;

__attribute__((constructor)) static void init_clock_fault(void) {
    cfg_mode = getenv("K80_CLOCK_MODE");
    cfg_phase = getenv("K80_CLOCK_PHASE");
    const char *p = getenv("K80_CLOCK_MIN_PACE");
    if (p) cfg_min_pace = (uint32_t)strtoul(p, NULL, 10);
    const char *n = getenv("K80_CLOCK_NTH");
    if (n) cfg_nth = atoi(n);
    const char *w = getenv("K80_CLOCK_WAIT_SLEEP");
    if (w) cfg_wait_sleep = atoi(w);
    const char *f = getenv("NANO_GUARD_FD");
    if (f) cfg_fd = atoi(f);
    if (cfg_min_pace == 0) saw_other = 1;
}

static int phase_ready(void) {
    if (cfg_fd < 0 || !cfg_phase) return 0;
    uint32_t pair[2] = {0, 0};
    char tag[57] = {0};
    if (pread(cfg_fd, pair, sizeof pair, 0) != (ssize_t)sizeof pair ||
        pread(cfg_fd, tag, 56, 72) != 56) return 0;
    if (pair[0] < cfg_min_pace) return 0;
    if (!saw_other) {
        if (strcmp(tag, cfg_phase) != 0) saw_other = 1;
        return 0;
    }
    return strcmp(tag, cfg_phase) == 0;
}

int usleep(useconds_t usec) {
    if (cfg_mode && cfg_wait_sleep && syscall(SYS_gettid) == getpid() && phase_ready()) armed = 1;
    struct timespec ts = { .tv_sec = usec / 1000000, .tv_nsec = (long)(usec % 1000000) * 1000L };
    int rc = (int)syscall(SYS_nanosleep, &ts, NULL);
    if (armed && syscall(SYS_gettid) == getpid()) slept = 1;
    return rc;
}

int clock_gettime(clockid_t id, struct timespec *ts) {
    if (id != CLOCK_MONOTONIC || !cfg_mode || syscall(SYS_gettid) != getpid())
        return (int)syscall(SYS_clock_gettime, id, ts);
    if (triggered) {
        if (strcmp(cfg_mode, "fail") == 0) {
            errno = EINVAL;
            return -1;
        }
        if (strcmp(cfg_mode, "regress") == 0 && cfg_wait_sleep) {
            ts->tv_sec = (time_t)(back_ns / UINT64_C(1000000000));
            ts->tv_nsec = (long)(back_ns % UINT64_C(1000000000));
            return 0;
        }
    }
    int rc = (int)syscall(SYS_clock_gettime, id, ts);
    if (rc != 0) return rc;
    uint64_t cur = (uint64_t)ts->tv_sec * UINT64_C(1000000000) + (uint64_t)ts->tv_nsec;
    if (!triggered) {
        int ready = phase_ready();
        int hit = cfg_wait_sleep ? slept : (cfg_nth > 0 && ready && ++seen == cfg_nth);
        if (hit) {
            triggered = 1;
            if (strcmp(cfg_mode, "fail") == 0) {
                errno = EINVAL;
                return -1;
            }
            if (strcmp(cfg_mode, "regress") == 0) {
                uint64_t base = last_ns > 0 ? last_ns : cur;
                back_ns = base > UINT64_C(50000000) ? base - UINT64_C(50000000) : 1;
                ts->tv_sec = (time_t)(back_ns / UINT64_C(1000000000));
                ts->tv_nsec = (long)(back_ns % UINT64_C(1000000000));
                return 0;
            }
        }
    }
    if (cur > last_ns) last_ns = cur;
    return 0;
}
''')
    sh("clang", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-o", f"{WORK}/tmp/clock_fault.so", source)


def build_sock_fault():
    """Preload injector for HostPolicy socket EINTR, EAGAIN and short writes."""
    source = write(f"{WORK}/tmp/sock_fault.c", r'''
#define _GNU_SOURCE
#include <errno.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static _Atomic int connect_eintr_left = -1;
static _Atomic int connect_eagain_left = -1;
static _Atomic int connect_eagain_ms = -1;
static _Atomic uint64_t first_connect_ns = 0;
static _Atomic int send_eintr_left = -1;
static _Atomic int send_eagain_left = -1;
static _Atomic int send_max = -1;
static _Atomic int send_eagain_at = -1;
static _Atomic int send_eintr_at = -1;
static _Atomic int send_calls = 0;
static _Atomic int recv_eintr_left = -1;

__attribute__((constructor)) static void init_sock_fault(void) {
    const char *v;
    if ((v = getenv("K80_SOCK_CONNECT_EINTR"))) atomic_store(&connect_eintr_left, atoi(v));
    if ((v = getenv("K80_SOCK_CONNECT_EAGAIN"))) atomic_store(&connect_eagain_left, atoi(v));
    if ((v = getenv("K80_SOCK_CONNECT_EAGAIN_MS"))) atomic_store(&connect_eagain_ms, atoi(v));
    if ((v = getenv("K80_SOCK_SEND_EINTR"))) atomic_store(&send_eintr_left, atoi(v));
    if ((v = getenv("K80_SOCK_SEND_EAGAIN"))) atomic_store(&send_eagain_left, atoi(v));
    if ((v = getenv("K80_SOCK_SEND_MAX"))) atomic_store(&send_max, atoi(v));
    if ((v = getenv("K80_SOCK_SEND_EAGAIN_AT"))) atomic_store(&send_eagain_at, atoi(v));
    if ((v = getenv("K80_SOCK_SEND_EINTR_AT"))) atomic_store(&send_eintr_at, atoi(v));
    if ((v = getenv("K80_SOCK_RECV_EINTR"))) atomic_store(&recv_eintr_left, atoi(v));
}

static int take(_Atomic int *counter) {
    int cur = atomic_load(counter);
    while (cur > 0) {
        if (atomic_compare_exchange_weak(counter, &cur, cur - 1)) return 1;
    }
    return cur == -2;
}

static uint64_t mono_ns(void) {
    struct timespec ts;
    if (syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

int connect(int fd, const struct sockaddr *addr, socklen_t len) {
    if (addr && addr->sa_family == AF_UNIX) {
        int delay = atomic_load(&connect_eagain_ms);
        if (delay > 0) {
            uint64_t now = mono_ns(), zero = 0;
            atomic_compare_exchange_strong(&first_connect_ns, &zero, now);
            uint64_t start = atomic_load(&first_connect_ns);
            if (now >= start && now - start < (uint64_t)delay * UINT64_C(1000000)) {
                errno = EAGAIN;
                return -1;
            }
        }
        if (take(&connect_eintr_left)) { errno = EINTR; return -1; }
        if (take(&connect_eagain_left)) { errno = EAGAIN; return -1; }
    }
    return (int)syscall(SYS_connect, fd, addr, len);
}

ssize_t send(int fd, const void *buf, size_t len, int flags) {
    int call = atomic_fetch_add(&send_calls, 1) + 1;
    if (take(&send_eintr_left)) { errno = EINTR; return -1; }
    if (take(&send_eagain_left)) { errno = EAGAIN; return -1; }
    if (call == atomic_load(&send_eagain_at)) { errno = EAGAIN; return -1; }
    if (call == atomic_load(&send_eintr_at)) { errno = EINTR; return -1; }
    int cap = atomic_load(&send_max);
    if (cap > 0 && len > (size_t)cap) len = (size_t)cap;
    return (ssize_t)syscall(SYS_sendto, fd, buf, len, flags, NULL, 0);
}

ssize_t recv(int fd, void *buf, size_t len, int flags) {
    if (take(&recv_eintr_left)) { errno = EINTR; return -1; }
    return (ssize_t)syscall(SYS_recvfrom, fd, buf, len, flags, NULL, 0);
}
''')
    sh("clang", "-shared", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-o", f"{WORK}/tmp/sock_fault.so", source)


# --- Running a binary in a root that holds the C library, the binary, the fake and one host's files

Run = collections.namedtuple("Run", "code out err calls")
HOST_ARGS = ["--kmsg", "/host/kmsg.log", "--pci", "/host/pci", "--meminfo", "/host/meminfo", "--proc", "/host/proc"]


def make_host(name="host"):
    root = f"{WORK}/hosts/{name}"
    shutil.rmtree(root, ignore_errors=True)
    write(f"{root}/kmsg.log", BOOT_LOG)
    write(f"{root}/meminfo", "MemTotal:       32768000 kB\nMemFree:          900000 kB\nMemAvailable:    9000000 kB\n")
    for device in DEVICES:
        write(f"{root}/pci/{device}/vendor", "0x10de\n")
        for kind, last in (("correctable", "COR"), ("fatal", "FATAL"), ("nonfatal", "NONFATAL")):
            write(f"{root}/pci/{device}/aer_dev_{kind}", f"RxErr 0\nBadTLP 0\nTOTAL_ERR_{last} 0\n")
    for pid in (4100, 4242):
        os.makedirs(f"{root}/proc/{pid}")
        os.symlink(ENGINE, f"{root}/proc/{pid}/exe")
    return root


def command_line(args, host, fake="fake", binary="smoke", env=(), system=None, policy=None, binds=()):
    os.makedirs(f"{WORK}/log", exist_ok=True)
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr/lib/ld-linux-x86-64.so.2", "/lib64/ld-linux-x86-64.so.2",
           "--proc", "/proc", "--dev", "/dev", "--ro-bind", f"{WORK}/{binary}", "/program",
           "--ro-bind", policy or default_policy, "/run/hostpolicy",
           "--ro-bind", host, "/host", "--bind", f"{WORK}/log", "/log", "--setenv", "FAKE_NVML_LOG", "/log/calls"]
    for lib in sorted(LIBC):
        cmd += ["--ro-bind", f"/usr/lib/{lib}", f"/usr/lib/{lib}"]
    if fake:
        cmd += ["--ro-bind", f"{WORK}/{fake}", "/fake", "--setenv", "LD_LIBRARY_PATH", "/fake"]
    if system:
        cmd += ["--ro-bind", f"{WORK}/{system}/{SONAME}", f"/usr/lib/{SONAME}"]
    for src, dst in binds:
        cmd += ["--ro-bind", src, dst]
    for key, value in dict(env).items():
        cmd += ["--setenv", key, str(value)]
    return cmd + ["/program", *args]


def calls():
    path = f"{WORK}/log/calls"
    return read(path).splitlines() if os.path.exists(path) else []


def forget_calls():
    if os.path.exists(f"{WORK}/log/calls"):
        os.remove(f"{WORK}/log/calls")


def run(args, host=None, patience=20, pass_fds=(), **where):
    forget_calls()
    cmd = command_line(args, host or f"{WORK}/hosts/host", **where)
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=patience,
                              pass_fds=pass_fds)
    except subprocess.TimeoutExpired:
        return Run("timeout", "", f"no end in {patience} s", calls())
    return Run(done.returncode, done.stdout, done.stderr, calls())


def start(args, host, pass_fds=(), **where):
    forget_calls()
    return subprocess.Popen(command_line(args, host, **where), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, pass_fds=pass_fds)


def finish(p, patience):
    """Output of a started program, which is killed if it doesn't end by itself."""
    try:
        return p.communicate(timeout=patience)
    except subprocess.TimeoutExpired:
        p.kill()
        return p.communicate()


def symbol(call):
    return call.split()[0]


class PageFd:
    """A 4096-byte memfd like the one guard.py makes."""

    def __enter__(self):
        self.fd = os.memfd_create("nano-guard-test", 0)
        os.ftruncate(self.fd, 4096)
        self.page = mmap.mmap(self.fd, 4096)
        self.env = {"NANO_GUARD_FD": self.fd}
        return self

    def __exit__(self, *_):
        self.page.close()
        os.close(self.fd)

    def lease(self):
        """(pace, stamp) as guard.py's readers take them."""
        return struct.unpack("<II", os.pread(self.fd, 8, 0))

    def phase(self):
        entered, tag = struct.unpack("<d56s", os.pread(self.fd, 64, 64))
        return entered, tag.rstrip(b"\0").decode()


# --- Test groups

def check_layout(names):
    """nvml_abi.h, the constants in nvml.blood and nvml_abi.txt against NVIDIA's own nvml.h."""
    pinned = re.search(r"sha256 ([0-9a-f]{64})", read(f"{WORK}/nvml_abi.txt")).group(1)
    with open(f"{WORK}/reference/nvml.h", "rb") as f:
        check("nvml.h", hashlib.sha256(f.read()).hexdigest() == pinned, "not the header behind nvml_abi.txt")
    fields = {"nvmlMemory_t": ("total", "free", "used"), "nvmlUtilization_t": ("gpu", "memory"),
              "nvmlProcessInfo_t": ("pid", "usedGpuMemory", "gpuInstanceId", "computeInstanceId")}
    body = "#include <stddef.h>\n#include <stdio.h>\nint main(void) {\n"
    for struct_name, members in fields.items():
        body += f'  printf("{struct_name} %zu %zu\\n", sizeof({struct_name}), _Alignof({struct_name}));\n'
        for m in members:
            body += (f'  printf("{struct_name}.{m} %zu %zu\\n", offsetof({struct_name}, {m}), '
                     f'sizeof((({struct_name} *)0)->{m}));\n')
    source = write(f"{WORK}/tmp/layout.c", body + "  return 0;\n}\n")
    printed = []
    for header in (f"{WORK}/reference/nvml.h", f"{TREE}/nvml/nvml_abi.h"):
        sh("clang", "-w", "-include", header, "-o", f"{WORK}/tmp/layout", source)
        printed.append(sh(f"{WORK}/tmp/layout").splitlines())
    check("struct layout", len(printed[0]) == 12 and len(printed[0]) == len(printed[1]), f"{len(printed[0])} lines")
    for ours, theirs in zip(printed[1], printed[0]):
        check("struct layout", ours == theirs, f"nvml.h says {theirs}, nvml_abi.h {ours}")

    consts = dict(re.findall(r"const (\w+): u(?:32|64) = (\w+)", read(f"{TREE}/nvml/nvml.blood")))
    consts.update(re.findall(r"const (ENABLED): u32 = (\w+)", read(f"{TREE}/supervisor/cards.blood")))
    meaning = {
        "SENSOR_GPU": "NVML_TEMPERATURE_GPU", "CLOCK_GRAPHICS": "NVML_CLOCK_GRAPHICS", "CLOCK_MEMORY": "NVML_CLOCK_MEM",
        "CORRECTED": "NVML_MEMORY_ERROR_TYPE_CORRECTED", "UNCORRECTED": "NVML_MEMORY_ERROR_TYPE_UNCORRECTED",
        "VOLATILE": "NVML_VOLATILE_ECC", "AGGREGATE": "NVML_AGGREGATE_ECC",
        "DEVICE_MEMORY": "NVML_MEMORY_LOCATION_DEVICE_MEMORY",
        "RETIRED_SINGLE_BIT": "NVML_PAGE_RETIREMENT_CAUSE_MULTIPLE_SINGLE_BIT_ECC_ERRORS",
        "RETIRED_DOUBLE_BIT": "NVML_PAGE_RETIREMENT_CAUSE_DOUBLE_BIT_ECC_ERROR",
        "SW_POWER_CAP": "nvmlClocksThrottleReasonSwPowerCap", "HW_SLOWDOWN": "nvmlClocksThrottleReasonHwSlowdown",
        "SW_THERMAL_SLOWDOWN": "nvmlClocksThrottleReasonSwThermalSlowdown",
        "TEXT": "NVML_DEVICE_UUID_V2_BUFFER_SIZE", "ENABLED": "NVML_FEATURE_ENABLED",
    }
    for ours, theirs in meaning.items():
        text = f'#include "{WORK}/reference/nvml.h"\n_Static_assert({theirs} == {consts.get(ours, "missing")}, "{ours}");\n'
        done = sh("clang", "-w", "-fsyntax-only", write(f"{WORK}/tmp/const.c", text), ok=False)
        check("constants", done.returncode == 0, f"{ours} = {consts.get(ours)} is not {theirs}")
    enums = (
        f'#include "{WORK}/reference/nvml.h"\n'
        '_Static_assert(sizeof(nvmlReturn_t) == 4 && sizeof(nvmlEnableState_t) == 4 && sizeof(nvmlPstates_t) == 4\n'
        '               && sizeof(nvmlTemperatureSensors_t) == 4 && sizeof(nvmlClockType_t) == 4\n'
        '               && sizeof(nvmlMemoryErrorType_t) == 4 && sizeof(nvmlEccCounterType_t) == 4\n'
        '               && sizeof(nvmlMemoryLocation_t) == 4 && sizeof(nvmlPageRetirementCause_t) == 4,\n'
        '               "32-bit NVML enums");\n'
    )
    done = sh("clang", "-w", "-fsyntax-only", write(f"{WORK}/tmp/enums.c", enums), ok=False)
    check("constants", done.returncode == 0, f"NVML enum widths: {done.stdout}")

    plain = [re.sub(r"_v2$", "", n) for n in names]
    write(f"{WORK}/tmp/use.c", f'#include "{WORK}/reference/nvml.h"\nvoid *use[] = {{ {", ".join(plain)} }};\n')
    sh("clang", "-S", "-emit-llvm", "-w", "-o", f"{WORK}/tmp/use.ll", f"{WORK}/tmp/use.c")
    return runpy.run_path(f"{WORK}/signatures.py")["signatures"](read(f"{WORK}/tmp/use.ll"), prefix="nvml")


def check_signatures(names, wanted):
    signatures = runpy.run_path(f"{WORK}/signatures.py")["signatures"]

    def table(paths, prefix, kind):
        found = {}
        for p in paths:
            found.update(signatures(read(p), prefix=prefix, kind=kind))
        return found

    header = check_layout(names)
    for name in names:
        check("nvml_abi.txt matches nvml.h", header.get(name) == wanted[name], f"{name}: {header.get(name)}")
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as out:
        blood("build", "--dev", "--emit", "ir", "smoke.main", "-o", f"{out}/ir")
        ir = glob.glob(f"{out}/ir/*.ll")
        ours = table(ir, "nvml", "declare")
        ours_shims = table(ir, "k80_nvml_", "declare")
        hostpolicy_api = table(ir, "k80_hostpolicy_", "declare")
    sh("clang", "-S", "-emit-llvm", "-O0", "-Wall", "-Wextra", "-Werror", "-o",
       f"{WORK}/tmp/hostpolicy.ll", f"{TREE}/supervisor/hostpolicy.c")
    hostpolicy_impl = table([f"{WORK}/tmp/hostpolicy.ll"], "k80_hostpolicy_", "define")
    check("HostPolicy socket ABI", len(hostpolicy_api) == 4 and hostpolicy_api == hostpolicy_impl,
          f"Blood {hostpolicy_api}, C {hostpolicy_impl}")
    for source in ("nvml/nvml_shim.c", "fake/fake_nvml.c"):
        sh("clang", "-S", "-emit-llvm", "-O0", "-o", f"{WORK}/tmp/{os.path.basename(source)}.ll", f"{TREE}/{source}")
    shim = table([f"{WORK}/tmp/nvml_shim.c.ll"], "nvml", "declare")
    shims = table([f"{WORK}/tmp/nvml_shim.c.ll"], "k80_nvml_", "define")
    fake = table([f"{WORK}/tmp/fake_nvml.c.ll"], "nvml", "define")
    check("binding matches nvml.h", not set(ours) & set(shim), f"called from both sides: {set(ours) & set(shim)}")
    check("binding matches nvml.h", set(ours) | set(shim) == set(names),
          f"{sorted((set(ours) | set(shim)) ^ set(names))}")
    for name in names:
        want = list(wanted[name])
        check("fake matches nvml.h", fake.get(name) == want, f"{name}: {fake.get(name)}")
        if name in shim:
            check("binding matches nvml.h", shim[name] == want, f"{name} in the shim: {shim[name]}")
        else:
            # Blood holds an nvmlDevice_t as u64: the same register as a pointer on x86-64.
            if name.startswith("nvmlDeviceGet") and "HandleBy" not in name:
                want[1] = "i64"
            check("binding matches nvml.h", ours.get(name) == want, f"{name}: {ours.get(name)}, wanted {want}")
    check("k80_nvml_* shims match", set(ours_shims) == set(shims), f"{sorted(set(ours_shims) ^ set(shims))}")
    for name in shims:
        check("k80_nvml_* shims match", ours_shims.get(name) == shims[name],
              f"{name}: Blood {ours_shims.get(name)}, C {shims[name]}")


def check_binary(names, binary, lock):
    group = f"{binary} imports"
    table = sh("nm", "-D", "--undefined-only", f"{WORK}/{binary}")
    found = {line.split()[-1].split("@")[0] for line in table.splitlines()}
    nvml = {n for n in found if re.match(r"nvml|k80_", n)}
    check(group, nvml == set(names) | ({LOCK} if lock else set()), f"{sorted(nvml ^ set(names))}")
    dynamic = sh("readelf", "-dW", f"{WORK}/{binary}")
    needed = set(re.findall(r"NEEDED.*\[(.*)\]", dynamic))
    check(group, SONAME in needed and needed <= LIBC | {SONAME}, f"needed {needed}")
    check(group, "RPATH" not in dynamic and "RUNPATH" not in dynamic, "RPATH or RUNPATH")
    check(group, "BIND_NOW" in dynamic or re.search(r"FLAGS_1.*NOW", dynamic), "not bound at start")
    check(group, "GNU_RELRO" in sh("readelf", "-lW", f"{WORK}/{binary}"), "no RELRO")


def check_missing(names):
    every = names + [LOCK]
    args = ["vacancy", *HOST_ARGS]
    for name in names:
        build_fake(f"without/{name}", [n for n in every if n != name])
        for binary in ("smoke", "supervisor"):
            r = run(args, fake=f"without/{name}", binary=binary, env={"FAKE_NVML_LOOK": "vacant"})
            check("missing symbol", r.code == 127 and not r.out and f"undefined symbol: {name}" in r.err and not r.calls,
                  f"{binary} without {name}: exit {r.code}, {len(r.calls)} calls, {r.err.strip()}")
    r = run(args, fake=None)
    check("no library", r.code == 127 and f"{SONAME}: cannot open" in r.err, f"exit {r.code} {r.err.strip()}")
    # A library without the lock stands for a real one. The test binary must not start on it.
    build_fake("unlocked", names)
    r = run(args, fake="unlocked", env={"FAKE_NVML_LOOK": "vacant"})
    check("lock", r.code == 127 and f"undefined symbol: {LOCK}" in r.err and not r.calls, f"exit {r.code}")
    r = run(args, fake="unlocked", binary="supervisor", env={"FAKE_NVML_LOOK": "vacant"})
    check("lock", r.code == 0 and r.out.startswith("vacant "), f"shipping binary: exit {r.code} {r.err.strip()}")


def row(t, p, cap, corrected):
    return [t, p, cap, 562, 2505, corrected, 0, 0]


def rows_of(t0, p0, t1, p1):
    return [row(t0, p0, 103000, 0), row(t1, p1, 117000, 1)]


def replay(mode, lines):
    host = make_host("replay")
    write(f"{host}/lines", "".join(" ".join(map(str, line)) + "\n" for line in lines))
    r = run([mode, "/host/lines"], host=host, patience=120)
    if r.code != 0:
        sys.exit(f"smoke {mode} exited {r.code}: {r.err}")
    return r.out.splitlines()


def check_limits(sensors):
    rng = random.Random(7)
    good = rows_of(49, 65000, 40, 75000)
    samples = [good, [], good[:1], good + good[1:], good[::-1]]
    edges = [(0, 1, 68, 69, 70, 71), (0, 1, 96999, 97000, 97001, 110999, 111000), (0, 102999, 103000, 116999, 117000),
             (0, 1, 324, 561, 562, 563), (0, 1, 324, 2505, 2506), (0, 1, 2, 9), (0, 1), (0, 1)]
    for die in range(2):
        for column, values in enumerate(edges):
            for value in values:
                changed = [r[:] for r in good]
                changed[die][column] = value
                samples.append(changed)
    for p0 in (95999, 96000, 96001, 96999):
        for p1 in (110001, 110999, 110499, 110500, 111000):
            samples.append(rows_of(50, p0, 50, p1))
    for _ in range(4000):
        samples.append([[rng.choice(edges[c]) if rng.random() < 0.04 else v for c, v in enumerate(r)] for r in good])
    got = replay("check", [[v for r in rows for v in r] for rows in samples])
    passed = 0
    for rows, answer in zip(samples, got, strict=True):
        try:
            sensors.check(rows)
            want = "1"
        except RuntimeError:
            want = "0"
        passed += want == "1"
        check("check() like sensors.py", answer == want, f"{rows}: {answer}")
    check("check() like sensors.py", 100 < passed < len(samples) - 100, f"{passed} of {len(samples)} pass")


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def state_line(now, s, max_pace_unset="-"):
    line = [now, s.get("step", 0), s.get("hold", 0), s.get("up_hold", 0), str(s.get("idle", False)).lower(),
            bits(s.get("e0", 0.0)), bits(s.get("e1", 0.0)), s.get("tcap", max_pace_unset)]
    if s.get("sat") is not None:
        step, pace, e0, e1, locked = s["sat"]
        line += [step, pace, bits(e0), bits(e1), str(locked).lower()]
    return " ".join(map(str, line))


def traces(pace):
    """Readings for several long runs. The first ones answer to the pace like the real card does."""
    rng = random.Random(27)
    for t0, t1, load, warm in ((92000, 105000, 1.0, 45), (92000, 105000, 1.12, 52), (91000, 104000, 0.55, 48),
                               (93000, 106000, 1.0, 58), (86500, 98500, 1.05, 50), (92000, 105000, 0.3, 40)):
        out, state, now, heat = [], {}, 30, float(warm)
        for i in range(700):
            work = 0.0 if i % 230 < 12 else load * (1.0 + 0.25 * (i % 97 > 80))
            watts0 = 57.3 + 0.63 * now * work + rng.gauss(0, 0.8)
            watts1 = 71.6 + 0.66 * now * work + rng.gauss(0, 0.8)
            heat += (warm - 8 + (watts0 - 57.3) * 0.55 - heat) * 0.02
            reading = (int(heat), round(watts0 / 0.24) * 240, int(heat * 0.85), round(watts1 / 0.24) * 240, t0, t1)
            out.append(reading)
            now = pace(rows_of(*reading[:4]), now, state, t0, t1)
        yield out
    for t0, t1 in ((92000, 105000), (92000, 105000), (90000, 103000)):
        out, temp, p0, p1 = [], 60, 80000, 92000
        for i in range(2500):
            temp = min(69, max(40, temp + rng.choice((-1, 0, 0, 0, 1))))
            if rng.random() < 0.02:
                p0, p1 = rng.choice(((57000, 71000), (62999, 76499), (75000, 88000), (89000, 101000), (92500, 105500)))
                temp = rng.choice((45, 60, 63, 64, 65, 66, 67))
            p0 = min(96999, max(56000, p0 + rng.randint(-400, 400)))
            p1 = min(110999, max(70000, p1 + rng.randint(-400, 400)))
            out.append((temp, p0, rng.randint(35, 60), p1, t0, t1))
        yield out


def check_pace(sensors):
    code = sensors.pace.__code__
    lines = set()

    def tracer(frame, event, _):
        if frame.f_code is not code:
            return None
        lines.add(frame.f_lineno)
        return tracer

    steps, moved = 0, set()
    all_traces = list(traces(sensors.pace))
    sys.settrace(tracer)
    try:
        expected = []
        for trace in all_traces:
            state, now, out = {}, 30, []
            for t0, p0, t1, p1, target0, target1 in trace:
                now = sensors.pace(rows_of(t0, p0, t1, p1), now, state, target0, target1)
                out.append(state_line(now, state))
                moved.add(now)
            expected.append(out)
        rng = random.Random(3)
        single = []
        for _ in range(6000):
            single.append((rng.choice((45, 60, 63, 64, 65, 66, 67, 68, 69)),
                           rng.choice((57000, 62999, 63000, 80000, 86500, 90000, 92000, 93999, 94001, 94500, 94501)) + rng.randint(-2, 2),
                           rng.randint(35, 60),
                           rng.choice((71000, 76499, 76500, 90000, 99500, 103000, 105000, 107999, 108001, 108500, 108501)) + rng.randint(-2, 2),
                           rng.randint(5, 100),
                           rng.choice((86500, 91000, 92000, 93000)), rng.choice((98500, 104000, 105000, 106000))))
        once = [sensors.pace(rows_of(*s[:4]), s[4], None, s[5], s[6]) for s in single]
    finally:
        sys.settrace(None)
    for trace, want in zip(all_traces, expected):
        got = replay("pace", trace)
        differ = next((i for i, (g, w) in enumerate(zip(got, want, strict=True)) if g != w), None)
        steps += len(want)
        check("pace() like sensors.py", differ is None,
              "" if differ is None else f"step {differ} {trace[differ]}: Blood {got[differ]}, Python {want[differ]}")
    got = replay("once", single)
    wrong = [(s, g, w) for s, g, w in zip(single, got, once, strict=True) if g != str(w)]
    check("pace() without history", not wrong, f"{len(wrong)} differ, first {wrong[:1]}")
    # The traces only mean something if they reached every line of the reference.
    unreached = {n for _, _, n in code.co_lines() if n} - lines - {code.co_firstlineno}
    check("pace() lines reached", not unreached, f"lines {sorted(unreached)} of sensors.py")
    check("pace() lines reached", len(moved) > 30, f"only {len(moved)} different paces")
    print(f"pace(): {steps} steps in {len(all_traces)} runs and {len(single)} single ticks, "
          f"{len(lines)} lines of sensors.py reached, paces {min(moved)} to {max(moved)}")


def parse_rows(text):
    """The telemetry lines, with the start time in whole nanoseconds."""
    out = []
    for line in text.splitlines():
        stamp, rows = json.loads(line)
        seconds, fraction = re.match(r"\[(\d+)\.(\d{9}), ", line).groups()
        out.append((int(seconds) * 10**9 + int(fraction), stamp, rows))
    return out


def check_sense(sensors, seen):
    host = make_host("sense")
    with PageFd() as page:
        os.pwrite(page.fd, struct.pack("<II", 77, 12345), 0)
        r = run(["sense", "2", *HOST_ARGS], host=host, env=page.env, pass_fds=(page.fd,))
        now = time.monotonic()
        samples = parse_rows(r.out)
        check("sense", r.code == 0 and not r.err, f"exit {r.code} {r.err.strip()}")
        check("sense", 15 <= len(samples) <= 20, f"{len(samples)} samples in 2 s")
        check("sense", all(rows == rows_of(49, 82000, 42, 95000) for _, _, rows in samples), f"{samples[:1]}")
        check("sense", samples and 0 <= now - samples[-1][1] < 1.5, "stamps are not time.monotonic()")
        gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
        check("sense", gaps and min(gaps) >= 99_000_000, f"shortest period {min(gaps or [0])} ns")
        for _, _, rows in samples[:1]:
            sensors.check(rows)
        # guard.py owns the lease in this mode.
        check("sense leaves the lease alone", page.lease() == (77, 12345), f"{page.lease()}")
        entered, tag = page.phase()
        check("phase", tag == "nvml-shutdown" and 0 <= now - entered < 1.5, f"{tag} {now - entered}")
        seen |= {symbol(c) for c in r.calls}
    fast = [c for c in r.calls if symbol(c) not in ("nvmlInit_v2", "nvmlShutdown") and "HandleBy" not in c]
    check("sense", len(fast) == len(samples) * 16, f"{len(fast)} calls for {len(samples)} samples, not 16 each")

    refused = run(["sense", "1", *HOST_ARGS], host=host, env={"NANO_GUARD_FD": 9})
    check("page", refused.code == 3 and not refused.calls, f"closed fd: exit {refused.code}")
    with open(write(f"{WORK}/tmp/short", b"\0" * 64), "rb") as f:
        refused = run(["sense", "1", *HOST_ARGS], host=host, env={"NANO_GUARD_FD": f.fileno()}, pass_fds=(f.fileno(),))
        check("page", refused.code == 3 and not refused.calls, f"64-byte file: exit {refused.code}")
    refused = run(["supervise", "1", *HOST_ARGS], host=host)
    check("page", refused.code == 3 and not refused.calls, f"no page: exit {refused.code}")
    for args in ([], ["sense"], ["sense", "0"], ["sense", "x"], ["fly"], ["sense", "1", "--kmsg"],
                 ["sense", "1", "--hope", "1"], ["supervise", "1", "--targets", "92"],
                 ["supervise", "1", "--targets", "92000,200000"], ["supervise", "1", "--targets", "97000,105000"],
                 ["supervise", "1", "--targets", "92000,111000"], ["admission", *HOST_ARGS],
                 ["vacancy", *HOST_ARGS, "--log", "7"], ["vacancy", *HOST_ARGS, "--log", "7,abc"],
                 ["vacancy", *HOST_ARGS, "--log", "0," + "0" * 64]):
        refused = run(args, host=host)
        check("usage", refused.code == 2 and not refused.calls and "usage" in refused.err, f"{args}: exit {refused.code}")


def guard_paces(pace, samples, targets=(92000, 105000)):
    """What guard.py stores for these samples: {stamp in ms: pace}. The lease starts at the eighth."""
    out, state, now = {}, {}, 30
    for n, (ns, _, rows) in enumerate(samples):
        if n > 8 and n % 5 == 0:
            now = pace(rows, now, state, *targets)
        out[ns // 1_000_000 & 0xffffffff] = now if n + 1 >= 8 else 0
    return out


PHASES = {"hostpolicy-status", "nvml-init", "nvml-handles", "kernel-log", "aer-counters", "memory", "timer", "nvml-shutdown"} | {
    f"{i}-{name}" for i in (0, 1) for name in ("Temperature", "PowerUsage", "EnforcedPowerLimit", "ClockInfo",
                                               "TotalEccErrors", "RetiredPagesPendingStatus")}


def check_supervise(sensors, seen):
    host = make_host("supervise")
    readings = []
    for i in range(80):
        if i < 14:
            readings.append((45, 57300, 40, 71600))
        elif i < 45:
            readings.append((50, 75000 + 40 * i, 44, 88000))
        elif i < 55:
            readings.append((64, 93500, 50, 104000))
        elif i < 60:
            readings.append((68, 92000, 52, 100000))
        else:
            readings.append((66, 85000, 52, 97000))
    write(f"{host}/trace", "".join(" ".join(map(str, r)) + "\n" for r in readings))
    with PageFd() as page:
        env = dict(page.env, FAKE_NVML_TRACE="/host/trace")
        p = start(["supervise", "7", *HOST_ARGS], host, env=env, pass_fds=(page.fd,))
        time.sleep(0.3)
        reader = subprocess.Popen([f"{WORK}/reader/reader", str(page.fd), "150"], stdout=subprocess.PIPE, text=True,
                                  pass_fds=(page.fd,))
        words = []
        while p.poll() is None:
            word = page.lease()
            if not words or words[-1] != word:
                words.append(word)
            time.sleep(0.004)
        out, err = p.communicate()
        seen |= {symbol(c) for c in calls()}
        samples = parse_rows(out)
        want = guard_paces(sensors.pace, samples)
        check("supervise", p.returncode == 0 and not err and len(samples) > 50, f"exit {p.returncode} {err.strip()} {len(samples)}")
        during = [w for w in words if w != (0, 0)][:-1]
        wrong = [(pace, stamp) for pace, stamp in during if want.get(stamp) != pace]
        check("lease like guard.py", len(during) > 40 and not wrong, f"{len(during)} words, wrong {wrong[:3]}")
        check("lease like guard.py", len(set(want.values())) >= 6, f"paces {sorted(set(want.values()))}")
        check("lease ends revoked", page.lease()[0] == 0, f"{page.lease()}")
        polls = [line.split() for line in reader.communicate()[0].splitlines()]
        granted = [(int(x[0]), int(x[1])) for x in polls if int(x[0]) > 0]
        check("read by cuda/launch.c", len(granted) > 60, f"{len(granted)} polls with a lease of {len(polls)}")
        check("read by cuda/launch.c", all(0 < pace <= 100 and age < 480 for pace, age in granted),
              f"oldest {max((a for _, a in granted), default=None)} ms")
        check("read by cuda/launch.c", {x[0] for x in polls} <= {str(v) for v in want.values()}, "a pace nobody computed")
        tags = {x[3] for x in polls}
        # A sample is over in a millisecond or two and the reader looks every 20 ms, so it may see no phase but
        # "timer". That it can see the others is shown by the hung driver below.
        check("phase", "timer" in tags and tags <= PHASES, f"{tags}")

    with PageFd() as page:
        p = start(["supervise", "20", *HOST_ARGS], host, env=page.env, pass_fds=(page.fd,))
        while page.lease()[0] == 0 and p.poll() is None:
            time.sleep(0.01)
        os.pwrite(page.fd, struct.pack("<I", 0), 0)
        out, err = finish(p, 5)
        check("a revoked lease stays revoked", p.returncode == 3 and "somebody else" in err and page.lease()[0] == 0,
              f"exit {p.returncode} {err.strip()} {page.lease()}")
        first = page.lease()
        r = run(["supervise", "2", *HOST_ARGS], host=host, env=page.env, pass_fds=(page.fd,))
        check("a revoked lease stays revoked", r.code == 3 and page.lease()[0] == 0, f"second start: exit {r.code} {first}")

    # A driver call that never returns. Nothing can end this process, so the lease has to run out by itself.
    with PageFd() as page:
        p = start(["supervise", "20", *HOST_ARGS], host, pass_fds=(page.fd,),
                  env=dict(page.env, FAKE_NVML_FAULT="nvmlDeviceGetTotalEccErrors:75:hang"))
        time.sleep(2.9)
        check("hung driver", page.lease()[0] > 0, "no lease before the hang")
        found = subprocess.run([f"{WORK}/reader/reader", str(page.fd), "1"], stdout=subprocess.PIPE, text=True,
                               pass_fds=(page.fd,)).stdout.split()
        check("hung driver", int(found[1]) >= 480 and found[3] == "1-TotalEccErrors" and p.poll() is None, f"{found}")
        p.send_signal(signal.SIGKILL)
        p.communicate()

    # If nvmlShutdown hangs after a normal run ends, the lease must already be revoked before entering shutdown.
    with PageFd() as page:
        p = start(["supervise", "1", *HOST_ARGS], host, pass_fds=(page.fd,),
                  env=dict(page.env, FAKE_NVML_FAULT="nvmlShutdown:1:hang"))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and p.poll() is None:
            if page.phase()[1] == "nvml-shutdown":
                break
            time.sleep(0.02)
        check("lease revoked before shutdown", page.phase()[1] == "nvml-shutdown" and page.lease()[0] == 0
              and p.poll() is None, f"phase={page.phase()} lease={page.lease()} rc={p.poll()}")
        p.send_signal(signal.SIGKILL)
        p.communicate()


def check_breaches():
    """One change each. `sense` has to stop at the sample that shows it, and say why."""
    host = make_host("breach")
    for change, why in (
        ("0.temp=70", "temperature"), ("1.temp=70", "temperature"), ("0.temp=0", "temperature"),
        ("0.power=97000", "power"), ("1.power=111000", "power"), ("0.power=96500,1.power=110500", "combined"),
        ("0.limit=102000", "cap"), ("1.limit=149000", "cap"), ("0.gr=875", "graphics"), ("1.mem=3004", "memory clock"),
        ("0.vcorr=1", "corrected"), ("1.vcorr=2", "corrected"), ("1.vcorr=0", "corrected"),
        ("0.vunc=1", "uncorrected"), ("1.vunc=1", "uncorrected"), ("1.pending=1", "retired"),
    ):
        with PageFd() as page:
            r = run(["supervise", "3", *HOST_ARGS], host=host, env=dict(page.env, FAKE_NVML_SET=change), pass_fds=(page.fd,))
            check("breach", r.code == 3 and why in r.err and not r.out and page.lease()[0] == 0,
                  f"{change}: exit {r.code} {r.err.strip()} {r.out.count(chr(10))} lines, lease {page.lease()}")
    write(f"{host}/trace", "48 80000 43 91000\n" * 7 + "48 97000 43 91000\n")
    for mode in ("sense", "supervise"):
        with PageFd() as page:
            r = run([mode, "2", *HOST_ARGS], host=host, env=dict(page.env, FAKE_NVML_TRACE="/host/trace"),
                    pass_fds=(page.fd,))
            check("never publish a failing warmup row", r.code == 3 and "97000" in r.err
                  and len(r.out.splitlines()) == 7 and " 97000," not in r.out and page.lease()[0] == 0,
                  f"{mode}: exit {r.code} {r.err.strip()} {r.out!r} lease {page.lease()}")
    for name in ("Temperature", "PowerUsage", "EnforcedPowerLimit", "ClockInfo", "TotalEccErrors",
                 "RetiredPagesPendingStatus"):
        r = run(["sense", "3", *HOST_ARGS], host=host, env={"FAKE_NVML_FAULT": f"nvmlDeviceGet{name}:9:hollow"})
        check("success without an answer", r.code == 3, f"{name}: exit {r.code} {r.err.strip()}")
    for name, nth in (("nvmlInit_v2", 1), ("nvmlDeviceGetHandleByIndex_v2", 2), ("nvmlDeviceGetHandleByPciBusId_v2", 1),
                      ("nvmlDeviceGetTemperature", 7), ("nvmlDeviceGetPowerUsage", 8), ("nvmlDeviceGetClockInfo", 13),
                      ("nvmlDeviceGetTotalEccErrors", 16), ("nvmlDeviceGetRetiredPagesPendingStatus", 3)):
        r = run(["sense", "3", *HOST_ARGS], host=host, env={"FAKE_NVML_FAULT": f"{name}:{nth}:refuse:15"})
        check("a refused call is the last one", r.code == 5 and "returned 15" in r.err and symbol(r.calls[-1]) == name
              and sum(symbol(c) == name for c in r.calls) == nth, f"{name}: exit {r.code} {r.err.strip()} {r.calls[-1:]}")
    r = run(["sense", "1", *HOST_ARGS], host=host, env={"FAKE_NVML_SET": "1.bus=00000000:05:00.0"})
    check("PCI identity", r.code == 5 and not r.out, f"moved: exit {r.code}")
    r = run(["sense", "1", *HOST_ARGS], host=host, env={"FAKE_NVML_SET": "0.bus=00000000:04:00.0,1.bus=00000000:03:00.0"})
    check("PCI identity", r.code == 5 and "identity" in r.err and not r.out, f"swapped: exit {r.code} {r.err.strip()}")


def check_hostpolicy():
    host = make_host("policy")
    good = status()
    for bad in (good.replace(b"600", b"599"), status(guard_stop="hot"), status(policy_ok=False),
                status(monitored=False), status(cap_accepted=False), status(cap_verified=None),
                status(thermal_cap_lowered=True), status(app_clock_mhz=563), status(power_limits_w=[117, 103]),
                good.replace(b'"ok": true', b'"ok": false'), good[:-1], b"bad json\n", b"x" * 262144, None):
        with serve_hostpolicy([bad]) as (policy, requests):
            r = run(["sense", "1", *HOST_ARGS], host=host, policy=policy, patience=4)
            check("HostPolicy before NVML", r.code == 3 and not r.out and not r.calls and "HostPolicy" in r.err
                  and len(requests) == 1, f"exit {r.code} {r.err.strip()} calls {r.calls[:1]}")
    r = run(["sense", "1", *HOST_ARGS], host=host, policy=host)
    check("HostPolicy before NVML", r.code == 3 and "HostPolicy" in r.err and not r.calls, f"absent socket {r.err}")

    # A partial initial response may finish before startup. A later slow refresh
    # must never stop the 10 Hz loop or leave the lease valid on failure.
    for second, reason in ((None, "timed out"), (status(guard_stop="hot"), "policy or fan")):
        with serve_hostpolicy([(good[:17], good[17:]), second]) as (policy, requests), PageFd() as page:
            p = start(["supervise", "5", *HOST_ARGS], host, policy=policy, env=page.env, pass_fds=(page.fd,))
            deadline = time.monotonic() + 4
            while page.lease()[0] == 0 and p.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            granted = page.lease()[0]
            out, err = finish(p, 6)
            samples = parse_rows(out)
            check("HostPolicy refresh", p.returncode == 3 and reason in err and len(requests) == 2 and
                  granted > 0 and page.lease()[0] == 0, f"{reason}: exit {p.returncode} {err} lease={page.lease()}")
            if second is None:
                gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
                check("HostPolicy never blocks sampling", len(samples) >= 24 and max(gaps) < 450_000_000,
                      f"{len(samples)} samples, longest gap {max(gaps or [0])} ns")


def check_hostpolicy_stall():
    """Exercise the real 2 s refresh and 4 s expiry while NVML holds the sampler."""
    host = make_host("unload")
    # Tick 16 starts at ~1.6 s, returns at ~4.2 s. The previous policy is
    # now expired unless an independent refresh completed during the stall.
    fault = "nvmlDeviceGetTemperature:33:delay:2600"
    for healthy in (True, False):
        replies = [status(), status() if healthy else None]
        with serve_hostpolicy(replies) as (policy, requests):
            began = time.monotonic()
            r = run(["sense", "5", *HOST_ARGS], host=host, policy=policy,
                    env={"FAKE_NVML_FAULT": fault}, patience=8)
            elapsed = time.monotonic() - began
        samples = parse_rows(r.out)
        if healthy:
            ok = (r.code == 0 and not r.err and len(requests) >= 2 and len(samples) >= 18
                  and 2.6 <= samples[17][1] - samples[16][1] < 5)
        else:
            ok = (r.code == 3 and len(requests) == 2 and elapsed >= 4 and len(samples) == 16
                  and "stale HostPolicy policy" in r.err)
        check("HostPolicy during NVML stall", ok, f"healthy={healthy} exit={r.code} samples={len(samples)} "
              f"requests={len(requests)} elapsed={elapsed:.2f} err={r.err.strip()}")

    # A standalone controller still has to revoke a granted lease at the
    # ordinary 450 ms limit. Only the external guard knows when the worker exits.
    with serve_hostpolicy() as (policy, _), PageFd() as page:
        r = run(["supervise", "3", *HOST_ARGS], host=host, policy=policy, pass_fds=(page.fd,),
                env=dict(page.env, FAKE_NVML_FAULT="nvmlDeviceGetTemperature:19:delay:600"))
        check("standalone deadline", r.code == 3 and "telemetry took" in r.err and page.lease()[0] == 0,
              f"exit={r.code} lease={page.lease()} err={r.err.strip()}")


def check_clock_faults():
    """Failed or regressing CLOCK_MONOTONIC in watch_loop must fail closed, revoke owned lease, spare external owner."""
    host = make_host("clock")
    clock_bind = [(f"{WORK}/tmp/clock_fault.so", "/clock_fault.so")]
    # Supervise (owned lease): every clock read in watch_loop (started, tick-0 began, now, ended, post-sleep began).
    supervise_cases = [
        ("started", "nvml-handles", 0, 1, 0),
        ("began-0", "nvml-handles", 0, 2, 0),
        ("now", "timer", 1, 1, 0),
        ("ended", "timer", 1, 2, 0),
        ("began-next", "timer", 1, 0, 1),
    ]
    for label, phase, min_pace, nth, wait_sleep in supervise_cases:
        for mode in ("fail", "regress"):
            with PageFd() as page:
                env = dict(page.env, LD_PRELOAD="/clock_fault.so", K80_CLOCK_MODE=mode, K80_CLOCK_PHASE=phase,
                           K80_CLOCK_MIN_PACE=str(min_pace), K80_CLOCK_NTH=str(nth), K80_CLOCK_WAIT_SLEEP=str(wait_sleep))
                r = run(["supervise", "5", *HOST_ARGS], host=host, env=env, pass_fds=(page.fd,), binds=clock_bind, patience=8)
                pace, stamp = page.lease()
                check("watch_loop clock (supervise)", r.code == 3 and "monotonic clock" in r.err and pace == 0 and stamp > 0,
                      f"{label}/{mode}: exit={r.code} lease=({pace},{stamp}) err={r.err.strip()!r}")
    # Sense (external owner holds (77, 12345)): must reject failed/regressing clock and leave lease untouched.
    sense_cases = [
        ("started", "nvml-handles", 1, 0),
        ("began-0", "nvml-handles", 2, 0),
        ("ended", "timer", 1, 0),
        ("began-next", "timer", 0, 1),
    ]
    for label, phase, nth, wait_sleep in sense_cases:
        for mode in ("fail", "regress"):
            with PageFd() as page:
                os.pwrite(page.fd, struct.pack("<II", 77, 12345), 0)
                env = dict(page.env, LD_PRELOAD="/clock_fault.so", K80_CLOCK_MODE=mode, K80_CLOCK_PHASE=phase,
                           K80_CLOCK_MIN_PACE="0", K80_CLOCK_NTH=str(nth), K80_CLOCK_WAIT_SLEEP=str(wait_sleep))
                r = run(["sense", "5", *HOST_ARGS], host=host, env=env, pass_fds=(page.fd,), binds=clock_bind, patience=8)
                check("watch_loop clock (sense)", r.code == 3 and "monotonic clock" in r.err and page.lease() == (77, 12345),
                      f"{label}/{mode}: exit={r.code} lease={page.lease()} err={r.err.strip()!r}")


def check_hostpolicy_retries():
    """Bounded retries of transient EINTR, AF_UNIX backlog EAGAIN and short writes within the 1 s query deadline."""
    host = make_host("qretry")
    sock_bind = [(f"{WORK}/tmp/sock_fault.so", "/sock_fault.so")]

    # 1. Real kernel AF_UNIX full listen backlog EAGAIN (no LD_PRELOAD): transient recovery vs 1 s timeout.
    for drain_after, want_code in ((0.15, 0), (1.6, 3)):
        with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as root, socket.socket(socket.AF_UNIX) as listener:
            sock_path = f"{root}/ctl.sock"
            listener.bind(sock_path)
            listener.listen(1)
            fillers = []
            while len(fillers) < 32:
                c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM | socket.SOCK_NONBLOCK)
                try:
                    c.connect(sock_path)
                    fillers.append(c)
                except BlockingIOError:
                    c.close()
                    break
            check("HostPolicy backlog setup", len(fillers) > 0, "could not saturate AF_UNIX backlog")
            stopped = threading.Event()
            served = []

            def serve_after_drain():
                if stopped.wait(drain_after):
                    return
                for f in fillers:
                    f.close()
                listener.settimeout(0.05)
                while not stopped.is_set():
                    try:
                        conn, _ = listener.accept()
                    except socket.timeout:
                        continue
                    with conn:
                        conn.settimeout(1)
                        try:
                            with conn.makefile("rb") as stream:
                                req = stream.readline(64)
                            if req == b'{"cmd":"status"}\n':
                                served.append(req)
                                conn.sendall(status())
                        except OSError:
                            pass

            t = threading.Thread(target=serve_after_drain)
            t.start()
            try:
                began = time.monotonic()
                r = run(["sense", "1", *HOST_ARGS], host=host, policy=root, patience=5)
                elapsed = time.monotonic() - began
            finally:
                stopped.set()
                t.join()
                for f in fillers:
                    f.close()
            if want_code == 0:
                check("HostPolicy backlog EAGAIN recovery", r.code == 0 and not r.err and len(served) >= 1
                      and len(parse_rows(r.out)) >= 7, f"exit={r.code} served={len(served)} err={r.err.strip()!r}")
            else:
                check("HostPolicy backlog EAGAIN timeout", r.code == 3 and "timed out" in r.err and not r.calls
                      and 0.9 <= elapsed < 1.8, f"exit={r.code} elapsed={elapsed:.2f} err={r.err.strip()!r}")

    # 2. Transient EINTR on connect, send and recv, plus short writes with mid-write EAGAIN and EINTR.
    with serve_hostpolicy() as (policy, requests):
        env = dict(LD_PRELOAD="/sock_fault.so", K80_SOCK_CONNECT_EINTR="2", K80_SOCK_CONNECT_EAGAIN="2",
                   K80_SOCK_SEND_MAX="3", K80_SOCK_SEND_EAGAIN_AT="2", K80_SOCK_SEND_EINTR_AT="4",
                   K80_SOCK_RECV_EINTR="2")
        r = run(["sense", "1", *HOST_ARGS], host=host, policy=policy, env=env, binds=sock_bind, patience=6)
        check("HostPolicy EINTR and short writes", r.code == 0 and not r.err and len(requests) >= 1
              and all(req == b'{"cmd":"status"}\n' for req in requests) and len(parse_rows(r.out)) >= 7,
              f"exit={r.code} requests={requests} err={r.err.strip()!r}")

    # 3. Persistent EINTR / EAGAIN on connect, send, or recv must all stop at the original 1 s deadline.
    for label, extra in (
        ("connect EINTR", {"K80_SOCK_CONNECT_EINTR": "-2"}),
        ("connect EAGAIN", {"K80_SOCK_CONNECT_EAGAIN": "-2"}),
        ("send EINTR", {"K80_SOCK_SEND_EINTR": "-2"}),
        ("send EAGAIN after short write", {"K80_SOCK_SEND_MAX": "3", "K80_SOCK_SEND_EAGAIN_AT": "2",
                                           "K80_SOCK_SEND_EAGAIN": "-2"}),
        ("recv EINTR", {"K80_SOCK_RECV_EINTR": "-2"}),
    ):
        with serve_hostpolicy() as (policy, _):
            env = dict(LD_PRELOAD="/sock_fault.so", **extra)
            began = time.monotonic()
            r = run(["sense", "1", *HOST_ARGS], host=host, policy=policy, env=env, binds=sock_bind, patience=5)
            elapsed = time.monotonic() - began
            check("HostPolicy retry deadline", r.code == 3 and "timed out" in r.err and not r.calls
                  and 0.9 <= elapsed < 1.8, f"{label}: exit={r.code} elapsed={elapsed:.2f} err={r.err.strip()!r}")

    # 4. Combined connect EAGAIN (600 ms) + slow reply (550 ms) exceeds original 1 s deadline -> must time out.
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as root, socket.socket(socket.AF_UNIX) as listener:
        listener.bind(f"{root}/ctl.sock")
        listener.listen(4)
        listener.settimeout(0.05)
        stopped = threading.Event()

        def slow_after_connect():
            while not stopped.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(1)
                    try:
                        with conn.makefile("rb") as stream:
                            req = stream.readline(64)
                        if req == b'{"cmd":"status"}\n' and not stopped.wait(0.55):
                            conn.sendall(status())
                    except OSError:
                        pass

        t = threading.Thread(target=slow_after_connect)
        t.start()
        try:
            env = dict(LD_PRELOAD="/sock_fault.so", K80_SOCK_CONNECT_EAGAIN_MS="600")
            began = time.monotonic()
            r = run(["sense", "1", *HOST_ARGS], host=host, policy=root, env=env, binds=sock_bind, patience=5)
            elapsed = time.monotonic() - began
        finally:
            stopped.set()
            t.join()
        check("HostPolicy combined 1 s deadline", r.code == 3 and "timed out" in r.err and not r.calls
              and 0.9 <= elapsed < 1.6, f"exit={r.code} elapsed={elapsed:.2f} err={r.err.strip()!r}")

    # 5. Retries during refresh must not block 10 Hz sampling or drop a bad policy.
    with serve_hostpolicy([status(), status()]) as (policy, requests), PageFd() as page:
        env = dict(page.env, LD_PRELOAD="/sock_fault.so", K80_SOCK_CONNECT_EAGAIN="3",
                   K80_SOCK_SEND_MAX="4", K80_SOCK_RECV_EINTR="3")
        r = run(["supervise", "3", *HOST_ARGS], host=host, policy=policy, env=env, pass_fds=(page.fd,),
                binds=sock_bind, patience=8)
        samples = parse_rows(r.out)
        gaps = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
        check("HostPolicy retries never block sampler", r.code == 0 and not r.err and len(requests) >= 2
              and len(samples) >= 24 and max(gaps) < 450_000_000 and page.lease()[0] == 0,
              f"exit={r.code} reqs={len(requests)} samples={len(samples)} max_gap={max(gaps or [0])} err={r.err.strip()!r}")

    with serve_hostpolicy([status(guard_stop="hot")]) as (policy, requests):
        env = dict(LD_PRELOAD="/sock_fault.so", K80_SOCK_CONNECT_EINTR="2", K80_SOCK_SEND_MAX="4",
                   K80_SOCK_RECV_EINTR="2")
        r = run(["sense", "1", *HOST_ARGS], host=host, policy=policy, env=env, binds=sock_bind, patience=5)
        check("HostPolicy retries keep bad policy fatal", r.code == 3 and "policy or fan" in r.err
              and not r.calls and len(requests) == 1, f"exit={r.code} reqs={len(requests)} err={r.err.strip()!r}")

    # Permanent ECONNREFUSED (unbound/closed socket path) must fail immediately, not wait 1 s.
    with tempfile.TemporaryDirectory(dir=f"{WORK}/tmp") as root:
        dead = socket.socket(socket.AF_UNIX)
        dead.bind(f"{root}/ctl.sock")
        dead.close()
        began = time.monotonic()
        r = run(["sense", "1", *HOST_ARGS], host=host, policy=root, patience=5)
        elapsed = time.monotonic() - began
        check("HostPolicy permanent connect error", r.code == 3 and "cannot request HostPolicy status" in r.err
              and not r.calls and elapsed < 0.5, f"exit={r.code} elapsed={elapsed:.2f} err={r.err.strip()!r}")


def check_missing_proc_exe():
    """Missing /proc/<pid>/exe only allows NotYet when a fresh NVML enumeration proves the PID gone on both dies."""
    admission = ["admission", *HOST_ARGS, "--engine", ENGINE]
    loaded = {"FAKE_NVML_LOOK": "loaded"}

    def proc_calls(calls_list):
        return [c for c in calls_list if symbol(c) == "nvmlDeviceGetComputeRunningProcesses_v2"]

    # 1. Missing /proc/4242/exe, PID 4242 still present on both dies -> breach (exit 3).
    host = make_host("proc-still-both")
    os.unlink(f"{host}/proc/4242/exe")
    r = run(admission, host=host, env=loaded)
    check("missing exe still on both dies", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 4,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 2. Missing /proc/4242/exe, gone on only one die -> breach (exit 3).
    for which, setting in (("die0 only", "0.pids_next=4100"), ("die1 only", "1.pids_next=4100")):
        host = make_host("proc-one-die")
        os.unlink(f"{host}/proc/4242/exe")
        r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET=setting))
        check("missing exe gone on one die only", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 4,
              f"{which}: exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 3. Missing /proc/4242/exe (or whole /proc/4242 dir), proved gone on BOTH dies -> NotYet (exit 4).
    for label, rm_dir, setting in (
        ("missing exe -> 4100 remains", False, "0.pids_next=4100,1.pids_next=4100"),
        ("missing proc dir -> both empty", True, "0.pids_next=,1.pids_next="),
    ):
        host = make_host("proc-gone-both")
        if rm_dir:
            shutil.rmtree(f"{host}/proc/4242")
        else:
            os.unlink(f"{host}/proc/4242/exe")
        r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET=setting))
        check("missing exe proved gone on both dies", r.code == 4 and not r.out and "not yet:" in r.err
              and len(proc_calls(r.calls)) == 4,
              f"{label}: exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 4. Fresh re-enumeration refused by driver -> exit 5 and refused call MUST be the last NVML call.
    for nth in (3, 4):
        host = make_host("proc-refused")
        os.unlink(f"{host}/proc/4242/exe")
        r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=4100,1.pids_next=4100",
                                               FAKE_NVML_FAULT=f"nvmlDeviceGetComputeRunningProcesses_v2:{nth}:refuse:15"))
        check("missing exe fresh enum refused", r.code == 5 and not r.out and "returned 15" in r.err
              and symbol(r.calls[-1]) == "nvmlDeviceGetComputeRunningProcesses_v2" and len(proc_calls(r.calls)) == nth,
              f"nth={nth}: exit={r.code} last={r.calls[-1:]} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 5. Permission denied (EACCES) -> breach (exit 3), no re-enumeration even if PID would vanish.
    host = make_host("proc-eacces")
    os.chmod(f"{host}/proc/4242", 0)
    try:
        r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=4100,1.pids_next=4100"))
    finally:
        os.chmod(f"{host}/proc/4242", 0o700)
    check("proc exe EACCES fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 6. Non-symlink /proc/4242/exe (EINVAL) and non-dir /proc/4242 (ENOTDIR) -> breach (exit 3), no re-enumeration.
    host = make_host("proc-einval")
    os.unlink(f"{host}/proc/4242/exe")
    write(f"{host}/proc/4242/exe", "not a symlink\n")
    r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=4100,1.pids_next=4100"))
    check("proc exe EINVAL fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    host = make_host("proc-enotdir")
    shutil.rmtree(f"{host}/proc/4242")
    write(f"{host}/proc/4242", "file\n")
    r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=4100,1.pids_next=4100"))
    check("proc pid ENOTDIR fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 7. Wrong engine -> breach (exit 3), even if PID would drop on next enumeration.
    host = make_host("proc-wrong")
    os.unlink(f"{host}/proc/4242/exe")
    os.symlink("/engine/rogue", f"{host}/proc/4242/exe")
    r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=4100,1.pids_next=4100"))
    check("wrong engine fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 8. One PID missing & gone, while another PID on die 1 has wrong engine -> breach (exit 3).
    host = make_host("proc-mixed")
    os.unlink(f"{host}/proc/4242/exe")
    os.makedirs(f"{host}/proc/5000")
    os.symlink("/engine/rogue", f"{host}/proc/5000/exe")
    r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="1.pids=4100+5000,0.pids_next=4100,1.pids_next=4100"))
    check("missing + wrong engine fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 9. Missing PID gone on both dies, but fresh enum reveals a new rogue or unverifiable PID -> breach (exit 3).
    for label, setting in (
        ("new rogue PID", "0.pids_next=4100,1.pids_next=4100+5000"),
        ("new missing PID", "0.pids_next=4100,1.pids_next=4100+5001"),
    ):
        host = make_host("proc-new-bad")
        os.unlink(f"{host}/proc/4242/exe")
        os.makedirs(f"{host}/proc/5000")
        os.symlink("/engine/rogue", f"{host}/proc/5000/exe")
        r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET=setting))
        check("fresh enum new bad PID fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 4,
              f"{label}: exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 10. Broken --proc root -> breach (exit 3), never NotYet even if PIDs disappear.
    host = make_host("proc-bad-root")
    bad_args = ["admission", "--kmsg", "/host/kmsg.log", "--pci", "/host/pci", "--meminfo", "/host/meminfo",
                "--proc", "/host/no-such-proc", "--engine", ENGINE]
    r = run(bad_args, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=,1.pids_next="))
    check("missing proc root fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 11. Two missing PIDs, only one gone on fresh enum -> breach (exit 3).
    host = make_host("proc-two-missing")
    os.unlink(f"{host}/proc/4100/exe")
    os.unlink(f"{host}/proc/4242/exe")
    r = run(admission, host=host, env=dict(loaded, FAKE_NVML_SET="0.pids_next=,1.pids_next=4242"))
    check("two missing PIDs one remains", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 4,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")

    # 12. Hollow compute_processes (PID 0) -> breach (exit 3), no re-enumeration.
    host = make_host("proc-hollow")
    r = run(admission, host=host, env=dict(loaded, FAKE_NVML_FAULT="nvmlDeviceGetComputeRunningProcesses_v2:1:hollow"))
    check("hollow PID 0 fails closed", r.code == 3 and not r.out and len(proc_calls(r.calls)) == 2,
          f"exit={r.code} proc_calls={len(proc_calls(r.calls))} err={r.err.strip()!r}")


def check_host_faults():
    """The host's state changes while `supervise` runs."""
    def append(line):
        def act(host):
            with open(f"{host}/kmsg.log", "ab") as f:
                f.write(line)
        return act

    def in_two(host):
        append(XID[:21])(host)
        time.sleep(0.25)
        append(XID[21:])(host)

    def rotate(host):
        os.link(f"{host}/kmsg.log", f"{host}/kmsg.log.1")
        write_atomic(f"{host}/kmsg.log", BOOT_LOG * 2)

    def counter(text):
        return lambda host: write_atomic(f"{host}/pci/0000:02:10.0/aer_dev_nonfatal", text)

    def memory(kib):
        return lambda host: write_atomic(f"{host}/meminfo", f"MemTotal:       32768000 kB\nMemAvailable:    {kib} kB\n")

    cases = [
        ("an Xid", append(XID), "Xid"), ("an Xid in two writes", in_two, "Xid"), ("an AER message", append(AER), "AER"),
        ("a rotated log", rotate, "rotated"), ("a cut log", lambda h: os.truncate(f"{h}/kmsg.log", 10), "rotated or cut"),
        ("a PCIe error", counter("RxErr 1\nTOTAL_ERR_NONFATAL 1\n"), "aer_dev_nonfatal"),
        ("no PCIe total", counter("RxErr 0\n"), "14 PCIe"),
        ("little memory", memory(1500000), "host memory"),
    ]
    for name, act, why in cases:
        host = make_host("fault")
        with PageFd() as page:
            p = start(["supervise", "20", *HOST_ARGS], host, env=page.env, pass_fds=(page.fd,))
            while page.lease()[0] == 0 and p.poll() is None:
                time.sleep(0.01)
            check("host fault", 30 <= page.lease()[0] <= 100, f"{name}: no lease before it ({page.lease()})")
            act(host)
            began = time.monotonic()
            _, err = finish(p, 5)
            took = time.monotonic() - began
            check("host fault", p.returncode == 3 and why in err and took < 1 and page.lease()[0] == 0,
                  f"{name}: exit {p.returncode} after {took:.2f} s, {err.strip()!r}, lease {page.lease()}")
    # Harmless lines go on, and an error from before the start counts.
    host = make_host("fault")
    p = start(["sense", "1", *HOST_ARGS], host)
    time.sleep(0.3)
    append(b"[ 5124.000000] NVRM: something about AER: and nothing else\n[ 5124.000001] usb error\n")(host)
    _, err = finish(p, 5)
    check("host fault", p.returncode == 0, f"harmless lines: exit {p.returncode} {err}")
    append(AER)(host)
    r = run(["sense", "1", *HOST_ARGS], host=host)
    check("host fault", r.code == 3 and not r.out and not r.calls, f"old error: exit {r.code}, calls {r.calls}")
    host = make_host("fault")
    os.remove(f"{host}/pci/0000:01:00.0/aer_dev_fatal")
    r = run(["sense", "1", *HOST_ARGS], host=host)
    check("host fault", r.code == 3 and "14 PCIe" in r.err and not r.calls, f"14 counter files: exit {r.code}, calls {r.calls}")


def log_mark(log):
    return f"{len(log)},{hashlib.sha256(log).hexdigest()}"


def check_looks(seen):
    """`admission` and `vacancy`: a good look, then one change each."""
    host = make_host("looks")
    admission = ["admission", *HOST_ARGS, "--engine", ENGINE]
    vacancy = ["vacancy", *HOST_ARGS]
    loaded, vacant = {"FAKE_NVML_LOOK": "loaded"}, {"FAKE_NVML_LOOK": "vacant"}
    r = run(admission, host=host, env=loaded)
    check("admission", r.code == 0 and not r.err and r.out ==
          "admitted corrected=0,0,1,1283 die=49C,57300mW,0%,11000MiB,P0 die=42C,71600mW,0%,11000MiB,P0 "
          f"log={log_mark(BOOT_LOG)}\n", f"exit {r.code} {r.out!r} {r.err.strip()}")
    seen |= {symbol(c) for c in r.calls}
    counts, log_id = ([w.split("=")[1] for w in r.out.split() if w.startswith(("corrected=", "log="))]
                      if r.code == 0 else ("0,0,0,0", log_mark(BOOT_LOG)))
    r = run([*vacancy, "--corrected", counts, "--log", log_id], host=host, env=vacant)
    check("vacancy", r.code == 0 and not r.err and r.out ==
          "vacant corrected=0,0,1,1283 die=49C,57300mW,0%,0MiB,P8 die=42C,71600mW,0%,0MiB,P8\n",
          f"exit {r.code} {r.out!r} {r.err.strip()}")
    seen |= {symbol(c) for c in r.calls}
    r = run(vacancy, host=host, env=dict(vacant, FAKE_NVML_SET="1.acorr=1288,1.vcorr=8"))
    check("vacancy", r.code == 0, f"a few more corrected errors on die 1: exit {r.code}")

    # 3: a person has to look. 4: another look may pass.
    both = [
        ("0.name=Tesla K40", 3), ("1.uuid=GPU-0", 3), ("driver=470.223.02", 3), ("0.limit=149000", 3), ("1.appgr=875", 3),
        ("0.appmem=324", 3), ("1.width=8", 3), ("0.eccmode=0", 3), ("1.eccpend=0", 3), ("0.pending=1", 3),
        ("0.vunc=1", 3), ("1.vunc=1", 3), ("0.vcorr=1", 3), ("1.vcorr=9", 3), ("0.acorr=1", 3), ("1.acorr=1279", 3),
        ("1.acorr=1289", 3), ("0.aunc=1", 3), ("1.aunc=162", 3), ("0.sbe=1", 3), ("1.sbe=2", 3), ("0.dbe=1", 3),
        ("1.dbe=8", 3), ("1.dbe=64", 3), ("1.dbe=70", 5), ("0.temp=61", 4), ("1.util=1", 4), ("0.throttle=0x4", 4),
        ("1.throttle=0x8", 4), ("0.throttle=0x20", 4),
    ]
    for args, look, changes in (
        (admission, loaded, both + [("0.power=92000", 4), ("1.power=106000", 4), ("0.pstate=8", 4), ("1.gr=324", 4),
                                    ("0.mem=324", 4), ("1.gen=2", 4), ("0.pids=4100", 4), ("0.pids=,1.pids=", 4),
                                    ("0.pids=4100+4100,1.pids=4100+4100", 4), ("1.pids=4100+5000", 3)]),
        (vacancy, vacant, both + [("0.power=70000", 4), ("1.power=85000", 4), (f"0.used={201 << 20}", 4),
                                  ("1.pids=4100", 4), ("0.pids=1", 4)]),
    ):
        for change, code in changes:
            r = run(args, host=host, env=dict(look, FAKE_NVML_SET=change))
            check(args[0] + " refuses", r.code == code and not r.out and r.err, f"{change}: exit {r.code}, wanted {code} {r.err.strip()}")
    r = run([*vacancy, "--corrected", "0,0,1,1282"], host=host, env=vacant)
    check("vacancy refuses", r.code == 3 and "moved" in r.err, f"a counter moved: exit {r.code}")
    r = run([*admission[:-1], "/engine/other"], host=host, env=loaded)
    check("admission refuses", r.code == 3, f"another program: exit {r.code}")
    for name in sorted({symbol(c) for c in run(admission, host=host, env=loaded).calls}):
        for args, look in ((admission, loaded), (vacancy, vacant)):
            for mode, codes in (("refuse:999", (5,)), ("hollow", (3, 4, 5))):
                if mode == "hollow" and name in ("nvmlInit_v2", "nvmlShutdown"):
                    continue
                r = run(args, host=host, env=dict(look, FAKE_NVML_FAULT=f"{name}:1:{mode}"))
                check(f"{args[0]} with a bad driver", r.code in codes and not r.out,
                      f"{name} {mode}: exit {r.code} {r.err.strip()}")
                if mode != "hollow":
                    check("a refused call is the last one", symbol(r.calls[-1]) == name, f"{name}: {r.calls[-1]}")

    # The kernel log between admission and vacancy, also when HostPolicy rotates it meanwhile. `then` was the log
    # at admission, `old` and `new` are what lies in kmsg.log.1 and kmsg.log at vacancy.
    line = b"[ 9.000000] something harmless that fills the log\n"
    filler = line * 440_000
    for name, then, old, new, code in (
        ("grown", BOOT_LOG, None, BOOT_LOG + line, 0), ("grown by an Xid", BOOT_LOG, None, BOOT_LOG + XID, 3),
        ("rotated", BOOT_LOG, BOOT_LOG + line, line, 0), ("rotated with an Xid in the old file", BOOT_LOG, BOOT_LOG + XID, line, 3),
        ("rotated with an Xid in the new file", BOOT_LOG, BOOT_LOG, XID, 3), ("rotated twice", BOOT_LOG, line, line * 2, 3),
        ("replaced", BOOT_LOG, None, line * 100, 3), ("cut", BOOT_LOG + line, None, BOOT_LOG, 3),
        ("20 MB of old log", BOOT_LOG, BOOT_LOG + filler, line, 0), ("20 MB before admission", filler, None, filler + line, 0),
        ("an Xid behind 20 MB", BOOT_LOG, BOOT_LOG + filler + XID, line, 3),
    ):
        host = make_host("looks")
        if old is not None:
            write(f"{host}/kmsg.log.1", old)
        write(f"{host}/kmsg.log", new)
        r = run([*vacancy, "--log", log_mark(then)], host=host, env=vacant)
        check("kernel log since admission", r.code == code and (code == 0 or not r.calls), f"{name}: exit {r.code} {r.err.strip()}")
    host = make_host("looks")
    write(f"{host}/kmsg.log", b"")
    r = run(admission, host=host, env=loaded)
    check("kernel log since admission", r.code == 4 and not r.out, f"an empty log at admission: exit {r.code} {r.err.strip()}")
    host = make_host("looks")
    write(f"{host}/kmsg.log", filler)
    r = run(["sense", "1", *HOST_ARGS], host=host)
    check("kernel log since admission", r.code == 3 and "bytes of kernel log" in r.err and not r.calls,
          f"too much news for sense: exit {r.code}, calls {r.calls}")

    host = make_host("looks")
    write(f"{host}/meminfo", "MemAvailable:    1500000 kB\n")
    r = run(vacancy, host=host, env=vacant)
    check("vacancy refuses", r.code == 4 and not r.calls, f"little memory: exit {r.code}, {len(r.calls)} calls")
    for path, text in (("kmsg.log", XID), ("kmsg.log", AER), ("pci/0000:03:00.0/aer_dev_correctable", b"TOTAL_ERR_COR 3\n")):
        for args, look in ((admission, loaded), (vacancy, vacant)):
            host = make_host("looks")
            write(f"{host}/{path}", text)
            r = run(args, host=host, env=look)
            check(args[0] + " refuses", r.code == 3 and not r.calls, f"{path}: exit {r.code}, {len(r.calls)} driver calls")


# --- Broken sources that the tests have to notice

SHIM, BIND, PACE, LIMITS, HOST, CARDS, MAIN = (
    "nvml/nvml_shim.c", "nvml/nvml.blood", "supervisor/pace.blood", "supervisor/limits.blood", "supervisor/host.blood",
    "supervisor/cards.blood", "supervisor/supervisor.blood")
MUTANTS = [
    ("handle cut to 32 bits", BIND, "fn temperature(device: u64,", "fn temperature(device: u32,",
     [("Api.temperature(d.handle,", "Api.temperature(d.handle.to_u32(),")]),
    ("16-byte process rows", SHIM, "nvmlDeviceGetComputeRunningProcesses_v2(", "nvmlDeviceGetComputeRunningProcesses(", []),
    ("pace and stamp swapped", SHIM, "((uint64_t)stamp_ms << 32) | pace;", "((uint64_t)pace << 32) | stamp_ms;", []),
    ("lease written without looking", SHIM, "if (!atomic_compare_exchange_strong_explicit(word, &expected, next, memory_order_acq_rel, memory_order_acquire))\n        return 1;",
     "(void)expected;\n    atomic_store(word, next);", []),
    ("phase stamp left out", SHIM, "atomic_store_explicit((_Atomic uint64_t *)(void *)(page + PHASE_AT), bits, memory_order_release);", "(void)bits;", []),
    ("temperature limit 1 higher", LIMITS, "const CELSIUS: u32 = 70", "const CELSIUS: u32 = 71", []),
    ("smoothing of a rising die", PACE, "if p1 > t.die1 { 0.30 }", "if p1 > t.die1 { 0.10 }", []),
    ("shorter wait after a cut", PACE, "if cut_power > 0 { s.hold = 5 }", "if cut_power > 0 { s.hold = 4 }", []),
    ("no wait after waking", PACE, "if woke { up_hold = 2 }", "", []),
    ("weaker power cut", PACE, "over * 1.5 + 999.0", "over * 1.4 + 999.0", []),
    ("probe never locks", PACE, "locked: true })", "locked: false })", []),
    ("AER lines ignored", HOST, 'b"AER:"', 'b"AXR:"', []),
    ("no overlap between looks", HOST, "const OVERLAP: u64 = 1024", "const OVERLAP: u64 = 0", []),
    ("rotated log not searched", HOST, "        old.scan()?\n", "", []),
    ("any older log will do", HOST, 'need(old.mark() == since, "the kernel log since admission is incomplete")?', "", []),
    ("aggregate count of all memories", BIND, "pub const DEVICE_MEMORY: u32 = 2", "pub const DEVICE_MEMORY: u32 = 0", []),
    ("lease not revoked on the way out", MAIN, "    defer revoke_if(owner, page)\n", "", []),
    ("lease from the first sample", MAIN, "if clean >= WARM { pace_now.to_u32() } else { 0 }", "pace_now.to_u32()", []),
    ("HostPolicy fan ignored", "supervisor/hostpolicy.blood", ">= 600", ">= 0", []),
    ("HostPolicy never refreshed", "supervisor/hostpolicy.blood", "now - p.checked < REFRESH_NS", "p.checked > 0", []),
    ("clock regression ignored", MAIN, 'need(now >= prev, "monotonic clock regressed")?', "", []),
    ("HostPolicy backlog EAGAIN not retried", "supervisor/hostpolicy.c",
     "if (err == EINTR || err == EAGAIN || err == EWOULDBLOCK) return -2;", "if (err == EINTR) return -2;", []),
    ("missing exe skips die1 check", CARDS,
     "if has_pid(die0, pid) || has_pid(die1, pid) { return .Some(pid) }",
     "if has_pid(die0, pid) { return .Some(pid) }", []),
]


def check_vm():
    tests = blood("test", "--engine", "vm", shipping=True, ok=False)
    last = (tests.stdout.strip().splitlines() or [""])[-1]
    check("vm tests", tests.returncode == 0 and re.search(r"passed=(\d+) failed=0 skipped=0 refused=0", last), last)
    return last


def run_mutants(names, wanted, sensors, only):
    """Breaks one thing at a time. `only` picks those with this text in their title."""
    survived = crashed = 0
    chosen = [m for m in MUTANTS if only in m[0]]
    for title, path, old, new, more in chosen:
        with open(f"{TREE}/{path}") as f:
            original = f.read()
        text = original
        for a, b in [(old, new), *more]:
            if text.count(a) < 1:
                sys.exit(f"mutant {title}: {a!r} not found")
            text = text.replace(a, b)
        write(f"{TREE}/{path}", text)
        tally.clear()
        caught = None
        header = None
        if path == SHIM and "RunningProcesses(" in new:
            with open(f"{TREE}/nvml/nvml_abi.h") as f:
                header = f.read()
            write(f"{TREE}/nvml/nvml_abi.h", header.replace("RunningProcesses_v2(", "RunningProcesses("))
        built = blood("build", MODE, "smoke.main", "-o", f"{WORK}/smoke", ok=False)
        if built.returncode:
            caught = "refused by the build"
        else:
            with io.StringIO() as quiet:
                saved, sys.stdout = sys.stdout, quiet
                try:
                    steps = (lambda: check_signatures(names, wanted), lambda: check_limits(sensors),
                             lambda: check_pace(sensors), check_vm, lambda: check_sense(sensors, set()),
                             lambda: check_supervise(sensors, set()), check_clock_faults, check_host_faults,
                             lambda: check_looks(set()), check_missing_proc_exe)
                    if path in ("supervisor/hostpolicy.blood", "supervisor/hostpolicy.c"):
                        steps = (check_vm, check_hostpolicy, check_hostpolicy_retries)
                    for step in steps:
                        step()
                        failing = [g for g, (p, t) in tally.items() if p < t]
                        if failing:
                            said = [line[5:] for line in quiet.getvalue().splitlines() if line.startswith("FAIL ")]
                            caught = f"{said[0]:.200}"
                            break
                except Exception as wrong:  # neither caught nor survived: the test itself is broken
                    crashed += 1
                    caught = f"THE TEST CRASHED: {wrong!r:.300}"
                finally:
                    sys.stdout = saved
        write(f"{TREE}/{path}", original)
        if header is not None:
            write(f"{TREE}/nvml/nvml_abi.h", header)
        survived += caught is None
        print(f"{'caught' if caught else 'SURVIVED'}  {title}: {caught}", flush=True)
    print(f"{'FAIL' if survived or crashed else 'PASS'} {len(chosen)} mutants, {survived} survived, {crashed} crashed the test")
    return 1 if survived or crashed else 0


def main():
    isolation()
    wanted = {w[0]: w[1:] for w in (line.split() for line in read(f"{WORK}/nvml_abi.txt").splitlines())
              if w and w[0] != "#"}
    names = sorted(wanted)
    check("symbol list", len(names) == 24, f"{len(names)} symbols in nvml_abi.txt")
    sensors = load(f"{WORK}/reference/sensors.py", "sensors")
    make_host()

    stopped = blood("build", "--dev", "smoke.main", "-o", f"{WORK}/smoke", ok=False)
    check("no stub, no link", stopped.returncode != 0 and "k80_nvml_link" in stopped.stdout, stopped.stdout[-300:])
    link_stub(names + [LOCK])
    sh("clang", "-c", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-o", f"{WORK}/tmp/fake.o", f"{TREE}/fake/fake_nvml.c")
    sh("clang", "-c", "-std=c11", "-O1", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-o", f"{WORK}/tmp/shim.o",
       f"{TREE}/nvml/nvml_shim.c")
    build_fake("fake", names + [LOCK])
    build_reader()
    build_clock_fault()
    build_sock_fault()
    if "--mutants" in sys.argv:
        return run_mutants(names, wanted, sensors, " ".join(sys.argv[sys.argv.index("--mutants") + 1:]))

    for shipping in (True, False):
        what = "shipping workspace" if shipping else "with smoke"
        blood("check", shipping=shipping)
        lint = blood("lint", shipping=shipping).strip().splitlines()[-1]
        check("lint", lint == "ok: 0 lint findings", f"{what}: {lint}")
    print("vm tests:", check_vm())

    blood("build", MODE, "smoke.main", "-o", f"{WORK}/smoke")
    link_stub(names)  # the shipping binary links without the lock even existing
    blood("build", MODE, "supervisor.main", "-o", f"{WORK}/supervisor", shipping=True)
    link_stub(names + [LOCK])

    seen = set()
    check_signatures(names, wanted)
    check_binary(names, "smoke", True)
    check_binary(names, "supervisor", False)
    check_missing(names)
    check_limits(sensors)
    check_pace(sensors)
    check_sense(sensors, seen)
    check_supervise(sensors, seen)
    check_hostpolicy()
    check_hostpolicy_stall()
    check_clock_faults()
    check_hostpolicy_retries()
    check_breaches()
    check_host_faults()
    check_looks(seen)
    check_missing_proc_exe()
    for name in names:
        check("all 24 symbols reached", name in seen, name)

    failed = sum(total - passed for passed, total in tally.values())
    for group, (passed, total) in tally.items():
        print(f"{passed:5}/{total:<5} {group}")
    print(f"{'FAIL' if failed else 'PASS'} NVML binding and supervisor, fake library only "
          f"({'release' if RELEASE else 'dev'} build, {sum(p for p, _ in tally.values())} checks passed, {failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    with serve_hostpolicy() as (default_policy, _):
        sys.exit(main())
