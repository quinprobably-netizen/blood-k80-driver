"""Starts a kernel in a virtual machine with a PCIe switch and two devices behind it, runs the supervisor there and compares what it says.
Started by check.sh --guest KERNEL. No network, no disk, no card, and nothing of the host's but the kernel's image and two libraries."""
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(os.environ["SUPERVISOR_WORK"])
sys.path.insert(0, str(WORK))
import synthetic

DIES = ("0000:03:00.0", "0000:04:00.0")
# Seconds until the host wakes the machine.
SLEEPS = {"short-sleep": 0, "long-sleep": 4}
DEVICES = ("0000:00:02.0", "0000:01:00.0", "0000:02:08.0", DIES[0], "0000:02:10.0", DIES[1])
# The same places as on the reference R470 K80 card: a root port, a switch, and a die behind each of its two lower ports. QEMU's own network cards can't
# report an error, so a random number generator stands in for a die.
MACHINE = ["-device", "pcie-root-port,id=top,bus=pcie.0,addr=2,chassis=1", "-device", "x3130-upstream,id=upper,bus=top",
           "-device", "xio3130-downstream,id=lower0,bus=upper,addr=8,chassis=2", "-device", "xio3130-downstream,id=lower1,bus=upper,addr=10,chassis=3",
           "-device", "virtio-rng-pci,aer=on,id=die0,bus=lower0", "-device", "virtio-rng-pci,aer=on,id=die1,bus=lower1"]


def ramfs(steps):
    root = WORK / "ramfs"
    shutil.rmtree(root, True)
    for folder in ("dev", "proc", "sys", "usr/lib"):
        (root / folder).mkdir(parents=True)
    for name in ("lib", "lib64"):
        (root / name).symlink_to("usr/lib")
    for name in ("init", "k80-supervisor", "probe"):
        shutil.copy(WORK / name, root / name)
        (root / name).chmod(0o755)
    for library in ("ld-linux-x86-64.so.2", "libc.so.6"):
        shutil.copy(f"/usr/lib/{library}", root / "usr/lib" / library)
    (root / "policy.json").write_text(json.dumps(synthetic.policy()))
    (root / "steps").write_text("".join(f"{s}\n" for s in steps))
    files = sorted(root.rglob("*"))
    for path in (root, *files):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | (0o555 if path.is_dir() else 0o444))
    names = "\n".join([".", *(str(p.relative_to(root)) for p in files)])
    made = subprocess.run(["cpio", "-o", "-H", "newc", "--owner=+0:+0", "--quiet"], cwd=root, input=names.encode(), stdout=subprocess.PIPE, check=True)
    (WORK / "ramfs.cpio").write_bytes(made.stdout)


def monitor(command):
    """What QEMU's own console answers to this."""
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(WORK / "monitor"))
        with s.makefile("rw") as f:
            f.readline()
            for row in ({"execute": "qmp_capabilities"}, {"execute": "human-monitor-command", "arguments": {"command-line": command}}):
                f.write(json.dumps(row) + "\n")
                f.flush()
                # Events may come before the answer.
                while "return" not in (answer := json.loads(f.readline())):
                    if "error" in answer:
                        raise SystemExit(f"{command}: {answer}")
    return str(answer["return"]).strip()


def serve(request):
    """What the guest asks its host for."""
    if request in SLEEPS:
        until = time.monotonic() + 20
        while "suspended" not in monitor("info status"):
            if time.monotonic() > until:
                raise SystemExit("the guest didn't go to sleep")
            time.sleep(0.2)
        time.sleep(SLEEPS[request])
        monitor("system_wakeup")
    elif re.fullmatch("inject die[01]", request):
        said = monitor(f"pcie_aer_inject_error {request.split()[1]} UNSUP")
        if not said.startswith("OK "):
            raise SystemExit(f"{request}: {said}")


def boot(kernel, steps, parameters="", seconds=90):
    """What each step said, and how it ended."""
    ramfs(steps)
    command = ["qemu-system-x86_64", "-accel", "tcg", "-cpu", "max", "-smp", "2", "-m", "768", "-machine", "q35", "-nodefaults", "-no-reboot", "-nic", "none",
               "-display", "none", "-monitor", "none", "-qmp", f"unix:{WORK / 'monitor'},server=on,wait=off", "-serial", "stdio", *MACHINE, "-kernel", kernel,
               "-initrd", str(WORK / "ramfs.cpio"), "-append", f"console=ttyS0,115200 panic=1 quiet loglevel=1 {parameters}"]
    print(f"\nboot {parameters}".rstrip(), flush=True)
    said, rest, end = [], b"", time.monotonic() + seconds
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as q:
        try:
            while True:
                if not select.select([q.stdout], [], [], max(0, end - time.monotonic()))[0]:
                    raise SystemExit("the guest took too long")
                data = os.read(q.stdout.fileno(), 65536)
                if not data:
                    raise SystemExit("the guest ended early")
                *lines, rest = (rest + data).replace(b"\r", b"").split(b"\n")
                for line in (raw.decode(errors="replace") for raw in lines):
                    print(f"  {line}", flush=True)
                    if line.startswith("STEP "):
                        said.append([])
                    elif line == "GUEST DONE":
                        return said
                    elif line.startswith("PROBE HOST "):
                        serve(line[11:])
                    elif said and re.match("PROBE |EXIT |k80-supervisor: |{", line):
                        said[-1].append(line)
        finally:
            q.kill()


def expect(said, *patterns):
    for i, pattern in enumerate(patterns):
        if i >= len(said) or not re.fullmatch(pattern, said[i]):
            raise SystemExit(f"\nit says   {said[i] if i < len(said) else 'nothing'}\ninstead of {pattern}")
    if len(said) > len(patterns):
        raise SystemExit(f"\nmore than expected: {said[len(patterns)]}")


def look(said, lacking):
    """A look that ended for these reasons and no other."""
    expect(said, "{.*}", "EXIT 4, no lease")
    report = json.loads(said[0])
    if (report["source"], report["complete"], report["problem"], report["dies"]) != ("live", False, None, []) or report["lacking"] != lacking:
        raise SystemExit(f"\nit lacks   {json.dumps(report['lacking'], indent=1)}\ninstead of {json.dumps(lacking, indent=1)}")


def main(kernel):
    tail = f"--policy /policy.json {' '.join(DIES)}"
    # All of this is about nouveau and the K80. The rest of a live watch's sources are there.
    driver = ["the driver nouveau: it isn't there", "nouveau's build ID: it isn't there"]
    dies = []
    for i in (0, 1):
        dies += [f"die {i} vendor: '0x1af4' instead of '0x10de'", f"die {i} device: '0x1044' instead of '0x102d'", f"die {i} class: '0x00ff00' instead of '0x030200'",
                 f"die {i} driver: it leads to '../../../../../../bus/pci/drivers/virtio-pci'", f"die {i} hwmon: it isn't there", f"die {i} memory_health: it isn't there"]
    print(f"kernel {Path(kernel).parent.name}")

    root, nobody, live, granted, errors = boot(kernel, [f"/k80-supervisor look {tail}", f"nobody /k80-supervisor look {tail}", f"/k80-supervisor live {tail}",
                                                        f"granted /k80-supervisor live {tail}", f"/probe errors {' '.join(DIES)} /policy.json"])
    look(root, driver + dies)
    look(nobody, ["the kernel's log: it can't be read without more rights", *driver,
                  *(f"{d} config: its registers of PCIe errors can't be read without more rights" for d in DEVICES), *dies])
    for said in (live, granted):
        expect(said, "k80-supervisor: 14 missing: the driver nouveau: it isn't there, .*", "EXIT 4, no lease")
    start = (f"PROBE found {' '.join(DEVICES)}", "PROBE rights: 0{16} and 0{16}", r"PROBE the log had [1-9]\d\d records", "PROBE a look: nothing is wrong")
    expect(errors, *start, "PROBE a program wrote BUG: nothing is wrong, 1 record",
           *(line for how in ("told not to report", "masked") for line in (
               f"PROBE {how}: breach, {DIES[1]} config: PCIe errors in its registers, uncorrectable 00100000 and correctable 00000000",
               "PROBE counters above zero: 0", "PROBE cleared: nothing is wrong")),
           f"PROBE a device that reports: breach, the kernel's log: pcieport {DEVICES[0]}: AER: Uncorrectable \\(Non-Fatal\\) Error message received from {DIES[0]}",
           f"PROBE counter {DIES[0]} aer_dev_nonfatal: UnsupReq 1", f"PROBE counter {DEVICES[0]} aer_rootport_total_err_nonfatal: 1",
           f"PROBE removed: {DIES[1]} aer_dev_fatal: its device is gone",
           f"PROBE another in its place: true, and the open file: {DIES[1]} aer_dev_fatal: its device is gone", "EXIT 0, no lease")

    # The registers are out of reach until the chipset has its setting back. The clocks are up to 2 s wrong about the length of a sleep, so
    # they may miss the short one. A watch that starts later isn't concerned with it.
    log = (r"PM: suspend entry \(deep\)", "Freezing user space processes", r"Freezing user space processes completed \(elapsed \d\.\d{3} seconds\)")
    for length, clocks in (("short-sleep", r"(nothing is wrong|breach, the machine slept for \d+ ms)"), ("long-sleep", r"breach, the machine slept for \d{4,5} ms")):
        slept, later = boot(kernel, [f"/probe {what} {' '.join(DIES)} /policy.json" for what in (length, "look")])
        expect(slept, *start, *(f"PROBE {length}: breach, the kernel's log: {line}" for line in log),
               f"PROBE {length}: refused, {DEVICES[0]} config: its registers of PCIe errors are gone",
               f"PROBE {length}, with the registers: {clocks}", "EXIT 0, no lease")
        expect(later, *start, "EXIT 0, no lease")

    # Without the kernel's own service for PCIe errors all the counters are there, and nothing would ever count.
    alone, = boot(kernel, [f"/k80-supervisor look {tail}"], "pcie_ports=compat")
    look(alone, [*driver, f"{DEVICES[0]} error service: it isn't there", *dies])
    print("\nguest: all as expected")


if __name__ == "__main__":
    main(*sys.argv[1:])
