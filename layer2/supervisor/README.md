# `layer2/supervisor`: the lease for a K80 under nouveau

`k80-supervisor` watches both dies of one K80 and gives [the server's guard](../serve/README.md) and [the worker](../engine/lease/README.md) a lease for as long as everything is well. It is the program behind `supervisor.command` in the server's configuration.

**It gives no lease on any kernel that exists today.** nouveau in Linux 7.4-rc7 reports no memory errors, no retired pages and no enforced power cap. `live` then names the missing files and ends. Nothing in a policy or on the command line replaces them. All leases so far were given on synthetic boards. No K80 has been read.

## One second of a watch

The guard starts the program with a lease page. The program opens every file it needs and looks at all of them once. If one is missing it ends with status 4, and there never was a lease. Otherwise it prints one line, `WATCHING {…}`.

It then looks ten times a second. After eight good looks it writes the first lease: a pace of 30 percent and the time when that look **began**. Each good look renews it.

Now die 1 reads 70 °C. The next look finds that, revokes the lease, prints `k80-supervisor: breach: dies at 45000 and 70000 mC, the limit is 70000 mC` and ends with status 3. The worker makes no further device call, and the guard kills it and trips its latch. If the driver hangs instead and a read doesn't come back, the lease is revoked 450 ms after the last good look began.

## Commands

    k80-supervisor live --policy FILE [--policy-sha256 HEX] DIE0 DIE1
    k80-supervisor synthetic --root DIR --policy FILE [--policy-sha256 HEX] DIE0 DIE1
    k80-supervisor look [--root DIR] --policy FILE [--policy-sha256 HEX] DIE0 DIE1

`DIE0` and `DIE1` are PCI addresses such as `0000:83:00.0`, the lower one first, because each die has its own limits. `live` and `synthetic` need the lease page in `NANO_GUARD_FD`. `look` looks once without a lease and prints what it found as JSON, with everything that is missing in `lacking`. It is the way to see what a kernel still lacks.

| Exit | Meaning |
|---:|---|
| 0 | Standard input ended, and the lease is revoked. For `look`: complete, and nothing is wrong |
| 2 | The arguments, the policy or the lease page can't be used, or somebody wrote to standard input |
| 3 | A breach. The lease is revoked, and a person has to look |
| 4 | A source is missing, isn't the kernel's or has a form this program doesn't know. There never was a lease |
| signal | After a signal such as SIGTERM it revokes the lease and ends by that signal |

The reason is on standard error, in at most 400 characters, which is what the guard keeps.

On a real machine the program needs two rights: `CAP_SYSLOG` for the kernel's log, wherever `kernel.dmesg_restrict` is 1, and `CAP_SYS_ADMIN` for the registers of PCIe errors. Without them it names both as missing. root has them. For a server that isn't root the file can have them, and then only the server's user should be able to run it:

    setcap cap_syslog,cap_sys_admin=ep k80-supervisor

The kernel then doesn't pass on the guard's wish that the program dies with it. If the guard is killed, the program notices the end of its input instead.

The supervisor gives both rights up before it touches the lease, and its reader as soon as every file is open. The kernel goes by the rights that a file was opened with.

## What it looks at

In this order. All files stay open from the start, so a later look asks the same device, and a device that was removed answers `ENODEV` even if another has come to its place.

| Source | A breach |
|---|---|
| `/dev/kmsg` | An AER or DPC report, an IOMMU fault, `WARNING`, `BUG`, `Oops`, a hung task, a stall, a hardware error, a channel that was killed or may still be running, anything from the NVIDIA driver, the machine going to sleep. Any warning or error about the six devices or from nouveau. A gap in the record numbers |
| `aer_dev_correctable`, `_nonfatal`, `_fatal` of the root port, the switch's three ports and both dies, `aer_rootport_total_err_*` | Any counter above zero |
| `config` of the same six devices | A PCIe error in the device's own registers, or registers that are out of reach |
| `/proc/sys/kernel/tainted` | Any change. At the start also: a machine check, a bad page, an oops, a warning or a soft lockup since the machine started |
| The machine's sleep, `CLOCK_BOOTTIME` against `CLOCK_MONOTONIC` | More than 10 ms |
| `config` of each die | It doesn't begin with 10de 102d |
| `temp1_input` | 70 °C, or no plausible reading |
| `power1_input` | 97 W on die 0, 111 W on die 1, 207 W together, or no plausible reading |
| `power1_cap` | Another cap than in the policy, or none |
| `memory_health` | [See below](#memory_health) |

Only the kernel can write a log record of facility 0, so a program that writes `BUG:` into the log changes nothing. nouveau passes some errors on as if they were readings, so a read that succeeds isn't enough: -22 or 0 is refused like a failed read.

The kernel counts a PCIe error that it hears about and takes it out of the device's registers. An error stays there if it is masked, if the device was told not to report it or if the message got lost. All counters are then at zero, so they alone prove nothing. An error from before the start counts as well. The kernel clears the registers when it starts, so it goes away with a restart of the machine.

The clocks alone can miss a sleep. Most machines count it in whole seconds, and a short one comes out as none. The log tells of every sleep. One from before the start doesn't matter, because every reading is younger.

The limits, the pace and its rules are [hwmon's](../hwmon/README.md#limits), which is also the code that judges.

At the start it also checks that

- `/sys` and `/proc` are the roots of a real sysfs and procfs and `/dev/kmsg` is the character device 1:11. Every path below them is opened without following a link, leaving the folder or crossing into another file system.
- Both addresses are K80 dies (10de:102d, class 0302) on nouveau, below two ports of one switch.
- The kernel itself handles PCIe errors on that root port: the service `<port>:pcie002` runs on the driver `aer`. Without it the counters are there and stay at zero whatever happens, and the firmware may clear the registers.
- The driver comes from the module `nouveau`, and that has the build ID in the policy.
- The kernel's log is complete from its first record. On a machine that has been up for long, start with a larger `log_buf_len`. All of it has to be read within 5 s, which is enough for about 200,000 records.

## What the kernel has to provide

Two files that no nouveau has yet. An absent file is the honest answer for a kernel that can't tell.

### `power1_cap`

In the die's `hwmon/hwmonN/`, in microwatts, as `Documentation/ABI/testing/sysfs-class-hwmon` has it. That document allows the file only for a cap that the hardware enforces.

### `memory_health`

In the die's PCI folder, mode 0444. Exactly these eleven lines in this order, each a name, one space and a decimal number:

    abi 1
    sampled_ns 5140900123456
    ecc_enabled 1
    volatile_corrected 0
    volatile_uncorrected 0
    lifetime_dram_corrected 1281
    lifetime_dram_uncorrected 161
    retired_single_bit 1
    retired_double_bit 7
    retired_pending 0
    retired_excluded 8

**Persistent records**: `lifetime_dram_*`, `retired_single_bit` and `retired_double_bit`. They say what happened to this card before, not that it is well. They have to equal the policy's baseline. Only `lifetime_dram_corrected` may be above it, by at most `corrected_rise_max`.

**Live values**: `ecc_enabled`, `volatile_*`, `retired_pending` and `retired_excluded`. `sampled_ns` is `CLOCK_MONOTONIC` right before the first of them was read off the card. It covers only these, and it has to lie within the very read that returns it, so an older sample is refused. `ecc_enabled` has to be 1, `volatile_uncorrected` and `retired_pending` 0, and `volatile_corrected` may be above the baseline by at most `corrected_rise_max`. `retired_excluded` has to equal both retired counts together, because each retired page has to be out of use.

### What a provider has to prove

This program reads what the kernel says and can't see whether it is true. Whoever adds these files shows the following on real hardware before anybody writes that build into a policy:

1. `power1_cap` is read back from what the card enforces now, not from what was requested. Shown under load at two or more caps. The file goes away if enforcement stops.
2. `ecc_enabled` is the mode in effect, not the setting for the next start.
3. Reading the volatile counters doesn't clear them, they can't wrap unseen, and an injected error shows up.
4. The persistent records come from this card's InfoROM with their checksums verified, and equal what R470 reports for the same card. A missing or broken object is an errno.
5. `retired_pending` must include newly identified bad pages as well as any retirement record the allocator has yet to honor. Track new retirements as errors occur and preserve them across driver reloads until the allocator excludes those pages. Nouveau does not update the InfoROM list, so comparing that list alone with the allocator can miss a new failure. If either source is incomplete, the read must fail. See the [telemetry audit](../nouveau-gk210/telemetry/README.md).
6. `retired_excluded` counts pages that the allocator withheld before its first allocation, and every retired address is among them. Only the count is visible here.
7. One failure fails the whole read.

**A build ID in a policy means that a person has seen these seven for that build.** It is no evidence by itself.

## Policy

A JSON file. Unknown keys are refused. `--policy-sha256` ties it to a digest, taken from the same bytes that are parsed. No policy for a live board is shipped, because none could be true today.

    {"schema": "k80-supervisor-policy/1",
     "nouveau_build_id": "40 hex digits",
     "known_log": [],
     "guard": {…}}

- `guard` is a [guard config of hwmon](../hwmon/README.md#limits). `require_ecc` and `require_enforced_cap` have to be true, and `stale_ms` at least 200, which is two looks. It can tighten the limits and not loosen them.
- `nouveau_build_id` is in `/sys/module/nouveau/notes/.note.gnu.build-id`, and `modinfo` and `file` show it for a module.
- `known_log` holds texts of warnings or errors that were in the log before the watch and that a person accepted, letter for letter. Each counts for one record. What the table above lists as a breach for everybody can't be accepted.

## Tests without a card

[synthetic.py](synthetic.py) makes a board out of plain files, with a policy, and changes it while a supervisor runs. It works as a command and as a Python module and needs nothing but Python. `make` prints the arguments that follow the program's name.

    bash build.sh OUT                                       # OUT/k80-supervisor and its SHA-256
    python3 -IB synthetic.py make BOARD                     # {"command": ["synthetic", "--root", …], "policy_sha256": "…"}
    python3 -IB synthetic.py set BOARD die1.temp1_input 71000
    python3 -IB synthetic.py remove BOARD die0.memory_health
    python3 -IB synthetic.py log BOARD "nouveau 0000:83:00.0: fifo: SCHED_ERROR" 3 0000:83:00.0
    python3 -IB synthetic.py hold BOARD die0.temp1_input 2  # a read that hangs for two seconds

Its first line says `"source": "synthetic"`, which the guard accepts only for a worker without a card. The folder needs the file `SYNTHETIC`, and a synthetic watch refuses any file that lies on a real sysfs or procfs. A live watch refuses every file that doesn't. `"boot_id"` is that of the machine in both cases, because the guard compares it.

## How it is built

Two processes. The supervisor owns the lease, standard input and the signals, and makes no call that a driver could hold up. Its child `k80-reader` opens and reads the files, and has neither the lease nor the guard's pipes. A hanging driver keeps the child. The supervisor still sees its deadline, the end of its input and a signal.

The alternative was one process with a watchdog thread. It is smaller, but a process with a thread stuck in the kernel can't end, and the guard waits for the end of the supervisor before it reports anything. The price is about 40 short messages for each look. Reconsider if a look ever takes more than a tenth of its period.

[shim.c](shim.c) has what Blood can't do: the page, the child, the clocks, the signals. It revokes on every way out, also when Blood traps or the program crashes. SIGKILL leaves the lease to grow too old, 480 ms after the last look began.

- Each lease is written only if the page still holds the lease before it. A word from somebody else ends the watch.
- A lease that was revoked is never given again by the same process.
- If a read doesn't come back, no other question is put to that reader.
- When standard input ends during a read, the lease goes at once. The program ends with 0 if the read still comes back in time and with 3 if it doesn't.

| File | |
|---|---|
| `main.blood` | Command line, exit status, `look` |
| `policy.blood` | The policy and its digest |
| `board.blood` | Finds the board, opens the files |
| `watch.blood` | One look, the lease |
| `log.blood`, `texts.blood` | The kernel's log and its other text formats |
| `files.blood`, `shim.c` | Questions to the reader, and the reader |

## What this doesn't show

- **No K80 was read.** [A virtual machine](guest.log) with the kernel 7.4-rc7 confirmed the log, the PCIe errors, the taint mask, the sleep and the way to a device. The formats of nouveau's sensors come from its source. Whether they are right on a K80 is not known, and hwmon's limits were measured under R470.
- **A value that never changes** looks like a steady one. Only `memory_health` has a time of its own.
- **The last record of the log** may be one that the kernel hasn't finished. It shows once the next one begins.
- **Between two looks** nothing is seen. A sleep of the machine shows at the next look, before the lease is renewed. Until then the lease counts as young, because its clock stood still as well.
- **Which card it is.** No serial number is visible. The wrong card is noticed if its history differs from the baseline.
- **A reader stuck in the kernel** can't be killed. The supervisor says so and ends without it.

## Checks

From the root of the project:

    bash layer2/supervisor/check.sh --release

[check.sh](check.sh) builds twice and compares, runs the unit tests and then the program on synthetic boards, together with the real [guard.py](../serve/guard.py) and the worker's own [lease reader](../engine/lease/guard.c). `check.sh --mutants` plants mistakes and sees whether a test notices. The [release](release.log) and [mutation](mutants.log) logs record the run at `deed1b2`. The integration rerun at `d363ec7` rebuilt the same supervisor twice and caught all four changed cases. It holds a sensor read open to check the reported phase and closes the extra lease descriptors after the test. The [guest log](guest.log) covers the kernel checks.

`check.sh --guest` boots the kernel of this machine in QEMU, with a switch and two devices in the places of the reference R470 K80 card, and lets the live code read the real files there. It injects a PCIe error into a device that reports it, into one that was told not to and into one that masks it, removes a device, puts the machine to sleep for a moment and for seconds, begins a new watch after that, and starts the machine without the kernel's own error service. It takes a minute on the desktop and isn't for remote build host.
