#!/usr/bin/python3 -IB
"""A synthetic K80 for tests: a tree of plain files that `k80-supervisor synthetic` reads in place of the kernel's.

  synthetic.py make DIR                 a healthy board and DIR/policy.json. Prints the supervisor's arguments and the policy's SHA-256
  synthetic.py set DIR NAME VALUE       such as die1.temp1_input 71000, die0.volatile_uncorrected 1, port.aer_dev_fatal.DLP 1, taint 512
  synthetic.py remove DIR NAME          the file is gone, as when the driver has left
  synthetic.py log DIR TEXT [LEVEL [ADDRESS]]   another record of the kernel's log. Level 6 is information, 4 a warning, 3 an error
  synthetic.py hold DIR NAME SECONDS    a read of this file hangs that long, as in a driver that waits for its card
  synthetic.py block PID | unblock PID  stops the reader of the supervisor PID wherever it is, and lets it go on

DIR must not exist yet. DEVICE is port, switch, lower0, lower1, die0 or die1. A NAME is one of
  DEVICE.aer_dev_correctable.RxErr      one counter. aer_dev_nonfatal and aer_dev_fatal are the other two files
  port.aer_rootport_total_err_cor       and _nonfatal, _fatal
  DEVICE.uncorrectable                  the device's own register of PCIe errors, such as 0x100000. correctable is the other one
  DEVICE.config                         the first bytes of its configuration space, in hex. The rest stays
  DIE.temp1_input  DIE.power1_input  DIE.power1_cap
  DIE.ecc_enabled                       or another line of memory_health
  DIE.memory_health  DEVICE.aer_dev_fatal   the whole file, for remove and hold
  taint  build_id  log

A running supervisor sees a change at its next look, a tenth of a second later. Files are changed in place and under a lock, so it never
reads half a change. Nothing here is a measurement, and the supervisor says `synthetic` about all of it.
"""
import contextlib
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

MARK = "k80-synthetic/1\n"
DIES = ("0000:83:00.0", "0000:84:00.0")
_UPPER = "pci0000:80/0000:80:02.0/0000:81:00.0"
DEVICES = {"port": "pci0000:80/0000:80:02.0", "switch": _UPPER, "lower0": f"{_UPPER}/0000:82:08.0", "lower1": f"{_UPPER}/0000:82:10.0",
           "die0": f"{_UPPER}/0000:82:08.0/{DIES[0]}", "die1": f"{_UPPER}/0000:82:10.0/{DIES[1]}"}
CHIPS = {"die0": "hwmon3", "die1": "hwmon4"}
# drivers/pci/pcie/aer.c
CORRECTABLE = "RxErr BadTLP BadDLLP Rollover Timeout NonFatalErr CorrIntErr HeaderOF".split()
UNCORRECTABLE = ("Undefined DLP SDES TLP FCP CmpltTO CmpltAbrt UnxCmplt RxOF MalfTLP ECRC UnsupReq ACSViol UncorrIntErr BlockedTLP AtomicOpBlocked "
                 "TLPBlockedErr PoisonTLPBlocked DMWrReqBlocked IDECheck MisIDETLP PCRC_CHECK TLPXlatBlocked").split()
AER = {"aer_dev_correctable": [*CORRECTABLE, "TOTAL_ERR_COR"], "aer_dev_nonfatal": [*UNCORRECTABLE, "TOTAL_ERR_NONFATAL"],
       "aer_dev_fatal": [*UNCORRECTABLE, "TOTAL_ERR_FATAL"]}
TOTALS = ("aer_rootport_total_err_cor", "aer_rootport_total_err_nonfatal", "aer_rootport_total_err_fatal")
# include/uapi/linux/pci_regs.h: where each device has its registers of errors, and the places of the two in there.
ERRORS_AT = {"port": 0x100, "switch": 0xfb4, "lower0": 0xfb4, "lower1": 0xfb4, "die0": 0x420, "die1": 0x420}
REGISTERS = {"uncorrectable": 4, "correctable": 16}
SENSORS = ("name", "temp1_input", "power1_input", "power1_cap")
HEALTH = ("abi", "sampled_ns", "ecc_enabled", "volatile_corrected", "volatile_uncorrected", "lifetime_dram_corrected", "lifetime_dram_uncorrected",
          "retired_single_bit", "retired_double_bit", "retired_pending", "retired_excluded")
# No module has this build ID, so this policy opens no real one.
BUILD_ID = hashlib.sha1(b"synthetic nouveau").digest()
# The limits and the history of the reference R470 K80 card in ../hwmon/guard-camp2-card.json, and the caps that R470 enforced there. check.sh compares.
GUARD = {
    "schema": "k80-guard-config/1",
    "heat_millicelsius": {"hold": 64000, "trim": 66000, "halve": 68000, "stop": 70000},
    "die0_microwatts": {"hold": 90000000, "trim": 92000000, "halve": 94500000, "stop": 97000000},
    "die1_microwatts": {"hold": 103000000, "trim": 105000000, "halve": 108500000, "stop": 111000000},
    "board_microwatts": {"hold": 193000000, "trim": 197000000, "halve": 202000000, "stop": 207000000},
    "stale_ms": 450, "step_ms": 500, "settle_ms": 2500, "warm_samples": 8, "start_pace_percent": 30, "max_pace_percent": 44,
    "require_enforced_cap": True, "enforced_cap": {"die0_microwatts": 103000000, "die1_microwatts": 117000000},
    "require_ecc": True, "corrected_rise_max": 0,
    "ecc_baseline": {
        "die0": {"volatile_corrected": 0, "lifetime_dram_corrected": 0, "lifetime_dram_uncorrected": 0, "retired_single_bit": 0, "retired_double_bit": 0},
        "die1": {"volatile_corrected": 0, "lifetime_dram_corrected": 1281, "lifetime_dram_uncorrected": 161, "retired_single_bit": 1, "retired_double_bit": 7}}}
LOG = [(6, "Linux version 0.0.0-synthetic (nobody) #1", None), (6, "ACPI: PM: Sleep states S0 S5", None),
       (6, "pci 0000:83:00.0: [10de:102d] type 00 class 0x030200 PCIe Endpoint", DIES[0]),
       (6, "pci 0000:84:00.0: [10de:102d] type 00 class 0x030200 PCIe Endpoint", DIES[1]),
       (4, "ata1: a warning about something else", None),
       (6, "nouveau 0000:83:00.0: NVIDIA GK210 (0f22d0a1)", DIES[0]), (6, "nouveau 0000:84:00.0: NVIDIA GK210 (0f22d0a1)", DIES[1])]


def policy():
    return {"schema": "k80-supervisor-policy/1", "nouveau_build_id": BUILD_ID.hex(), "known_log": [], "guard": json.loads(json.dumps(GUARD))}


def arguments(top):
    """What follows the program's name. The digest is of the policy as it is now."""
    file = Path(top).resolve() / "policy.json"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    return ["synthetic", "--root", str(file.parent), "--policy", str(file), "--policy-sha256", digest, *DIES]


def folder(top, device):
    return Path(top) / "sys/devices" / DEVICES[device]


def find(top, name):
    """The file that holds NAME, and which line of it, or None for the whole file."""
    top = Path(top)
    alone = {"taint": "proc/sys/kernel/tainted", "build_id": "sys/module/nouveau/notes/.note.gnu.build-id", "log": "dev/kmsg"}
    if name in alone:
        return top / alone[name], None
    device, _, rest = name.partition(".")
    file, _, row = rest.partition(".")
    if device in DEVICES:
        if file in AER and (not row or row in AER[file]):
            return folder(top, device) / file, row or None
        if device == "port" and file in TOTALS and not row:
            return folder(top, device) / file, None
        if (file == "config" or file in REGISTERS) and not row:
            return folder(top, device) / "config", None if file == "config" else file
        if device in CHIPS and not row:
            if file in SENSORS:
                return folder(top, device) / "hwmon" / CHIPS[device] / file, None
            if file in HEALTH:
                return folder(top, device) / "memory_health", file
            if file in ("memory_health", "vendor", "device", "class"):
                return folder(top, device) / file, None
    raise ValueError(f"there is no {name!r}")


@contextlib.contextmanager
def held(top, name):
    """Meanwhile a read of this file hangs, and only that one. Others go on until they come to it."""
    with open(find(top, name)[0], "r+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield f


def write(top, name, content):
    """The whole file, whatever it says. In place, because the supervisor keeps its files open."""
    with held(top, name) as f:
        f.truncate(0)
        f.write(content if isinstance(content, bytes) else content.encode())
        f.flush()


def put(top, name, value):
    file, row = find(top, name)
    if file.name == "config":
        at = ERRORS_AT[name.partition(".")[0]] + REGISTERS[row] if row else 0
        with held(top, name) as f:
            f.seek(at)
            f.write(int(value, 0).to_bytes(4, "little") if row else bytes.fromhex(value))
            f.flush()
        return None
    if row is None:
        return write(top, name, f"{value}\n")
    lines = [f"{row} {value}" if line.split(" ")[0] == row else line for line in file.read_text().splitlines()]
    return write(top, name, "\n".join(lines) + "\n")


def config(device):
    """A configuration space. All that nobody reads is zero."""
    space, at = bytearray(4096), ERRORS_AT[device]
    if device in CHIPS:
        space[:4] = bytes.fromhex("de102d10")
    if at != 0x100:
        # The list begins with something else, a virtual channel, and goes on at `at`.
        space[0x100:0x104] = (at << 20 | 1 << 16 | 2).to_bytes(4, "little")
    space[at:at + 4] = (2 << 16 | 1).to_bytes(4, "little")
    return bytes(space)


def remove(top, name):
    find(top, name)[0].unlink()


def record(number, level, text, device=None, facility=0):
    """As /dev/kmsg gives it. Only the kernel can write facility 0 there."""
    more = f" SUBSYSTEM=pci\n DEVICE=+pci:{device}\n" if device else ""
    return f"{facility << 3 | level},{number},{number * 1000},-;{text}\n{more}"


def log(top, text, level=6, device=None, facility=0):
    with held(top, "log") as f:
        number = sum(not line.startswith(b" ") for line in f.read().splitlines())
        f.write(record(number, level, text, device, facility).encode())
        f.flush()


def reader(supervisor):
    """The child of a supervisor that does its reading."""
    for child in Path(f"/proc/{supervisor}/task/{supervisor}/children").read_text().split():
        if Path(f"/proc/{child}/comm").read_text() == "k80-reader\n":
            return int(child)
    raise ValueError(f"process {supervisor} has no reader")


def make(top):
    top = Path(top)
    top.mkdir()

    def lay(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode())

    def link(path, target):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(target, path.parent))

    lay(top / "SYNTHETIC", MARK)
    bus = top / "sys/bus"
    for driver in ("pci/drivers/nouveau", "pci/drivers/pcieport", "pci_express/drivers/aer"):
        (bus / driver).mkdir(parents=True)
    link(bus / "pci/drivers/nouveau/module", top / "sys/module/nouveau")
    for device in DEVICES:
        at = folder(top, device)
        for file, rows in AER.items():
            lay(at / file, "".join(f"{row} 0\n" for row in rows))
        lay(at / "config", config(device))
        link(bus / "pci/devices" / at.name, at)
        link(at / "driver", bus / "pci/drivers" / ("nouveau" if device in CHIPS else "pcieport"))
    port = folder(top, "port")
    for file in TOTALS:
        lay(port / file, "0\n")
    link(port / f"{port.name}:pcie002" / "driver", bus / "pci_express/drivers/aer")
    for i, (device, chip) in enumerate(CHIPS.items()):
        at = folder(top, device)
        for file, content in (("vendor", "0x10de\n"), ("device", "0x102d\n"), ("class", "0x030200\n")):
            lay(at / file, content)
        cap = GUARD["enforced_cap"][f"{device}_microwatts"]
        for file, content in zip(SENSORS, ("nouveau", 45000 + 2000 * i, 28_400_000 + 3_100_000 * i, cap)):
            lay(at / "hwmon" / chip / file, f"{content}\n")
        was = GUARD["ecc_baseline"][device]
        numbers = [1, "now", 1, was["volatile_corrected"], 0, was["lifetime_dram_corrected"], was["lifetime_dram_uncorrected"],
                   was["retired_single_bit"], was["retired_double_bit"], 0, was["retired_single_bit"] + was["retired_double_bit"]]
        lay(at / "memory_health", "".join(f"{row} {n}\n" for row, n in zip(HEALTH, numbers)))
    lay(find(top, "build_id")[0], bytes.fromhex("040000001400000003000000474e5500") + BUILD_ID)
    lay(find(top, "taint")[0], "0\n")
    lay(find(top, "log")[0], "".join(record(i, *row) for i, row in enumerate(LOG)))
    lay(top / "policy.json", json.dumps(policy(), indent=1) + "\n")
    return top


def main(argv):
    try:
        match argv:
            case ["make", top]:
                command = arguments(make(top))
                print(json.dumps({"command": command, "policy_sha256": command[6]}))
            case ["set", top, name, value]:
                put(top, name, value)
            case ["remove", top, name]:
                remove(top, name)
            case ["log", top, text, *more] if len(more) <= 2:
                log(top, text, *(int(more[0]), *more[1:]) if more else ())
            case ["hold", top, name, seconds]:
                with held(top, name):
                    time.sleep(float(seconds))
            case ["block", supervisor]:
                os.kill(reader(int(supervisor)), signal.SIGSTOP)
            case ["unblock", supervisor]:
                os.kill(reader(int(supervisor)), signal.SIGCONT)
            case _:
                sys.stderr.write(__doc__)
                return 2
    except (OSError, ValueError) as e:
        sys.stderr.write(f"synthetic.py: {e}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
