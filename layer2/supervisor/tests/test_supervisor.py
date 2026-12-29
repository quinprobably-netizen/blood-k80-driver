"""The supervisor as a program, on synthetic boards, with the lease readers of the server and of the worker. No model, no card."""
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from bench import FIRST_LEASE, SLACK, STALE, WORK, Case, Program, Supervisor, Worker, ended, until

import lease
import synthetic
from synthetic import AER, DEVICES, DIES, HEALTH, TOTALS

EKEYEXPIRED, EKEYREVOKED = 127, 128
COVERS = ["temperature", "power", "ecc", "retired_pages", "pcie_errors", "kernel_log", "power_cap"]


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


class Healthy(Case):
    def test_first_line_and_leases(self):
        board = self.board()
        began = time.monotonic()
        s = self.start(board)
        self.assertEqual(s.hello(), {"schema": "k80-native-supervisor/1", "source": "synthetic", "boot_id": boot_id(), "board": list(DIES),
                                     "covers": COVERS, "stale_ms": 450})
        self.assertEqual(s.page.read().pace, 0, "a lease before the first line")
        until(lambda: s.page.read().pace, 5, "no lease")
        self.assertGreater(time.monotonic() - began, FIRST_LEASE, "it didn't wait for eight looks")
        w = Worker(self, s.page)
        words, oldest, phases, end = set(), 0, set(), time.monotonic() + 1.2
        while time.monotonic() < end:
            reading = s.page.read()
            self.assertIsNone(reading.problem())
            self.assertEqual(reading.pace, 30)
            words.add(s.page.word.value)
            oldest = max(oldest, reading.age_ms)
            phases.add(s.page.phase().split(",")[0])
            time.sleep(0.0005)
        self.assertGreaterEqual(len(words), 10, "a lease every tenth of a second")
        self.assertLess(oldest, 300)
        self.assertIn("waiting", phases)
        self.assertTrue(phases - {"waiting"} <= set(self.names()), phases)
        print(f"\n  {len(words)} leases in 1.2 s, the oldest was {oldest} ms old", flush=True)
        s.process.stdin.close()
        self.assertEqual(w.verdict()[0], EKEYREVOKED)
        s.end(0)

    def names(self):
        """All that a phase may say in a watch."""
        devices = [Path(p).name for p in DEVICES.values()]
        yield from ("the kernel's log", "the taint mask", *(f"{d} {f}" for d in devices for f in (*AER, "config")), *(f"{devices[0]} {t}" for t in TOTALS))
        yield from (f"die {i} {f}" for i in (0, 1) for f in ("config", "temp1_input", "power1_input", "power1_cap", "memory_health"))

    def test_pace(self):
        """Up once every look since the first has been clear for 2.5 s, one percent every half second, and down at once."""
        board = self.board()
        self.policy(board, max_pace_percent=32)
        began = time.monotonic()
        s = self.start(board).warm()
        until(lambda: s.page.read().pace == 32, 6)
        self.assertGreater(time.monotonic() - began, 2.5 + 0.5)
        end = time.monotonic() + 1
        while time.monotonic() < end:
            self.assertEqual(s.page.read().pace, 32, "above the most that the policy allows")
            time.sleep(0.01)
        synthetic.put(board, "die1.temp1_input", 66_500)
        until(lambda: s.page.read().pace == 30, SLACK + 0.1)
        synthetic.put(board, "die0.temp1_input", 68_500)
        until(lambda: s.page.read().pace == 15, SLACK + 0.1)
        until(lambda: s.page.read().pace == 5, 2)
        synthetic.put(board, "die0.temp1_input", 45_000)
        synthetic.put(board, "die1.temp1_input", 45_000)
        time.sleep(1)
        self.assertEqual(s.page.read().pace, 5, "it rose before the die had settled")
        s.process.stdin.close()
        s.end(0)

    def test_no_lease_while_it_is_warm(self):
        board = self.board()
        synthetic.put(board, "die0.temp1_input", 64_000)
        s = self.start(board)
        s.hello()
        time.sleep(1.5)
        self.assertEqual(s.page.word.value, 0)
        began = time.monotonic()
        synthetic.put(board, "die0.temp1_input", 63_000)
        until(lambda: s.page.read().pace, 3)
        self.assertGreater(time.monotonic() - began, FIRST_LEASE)

    def test_look(self):
        board = self.board()

        def look(status, page=None, stdin=subprocess.DEVNULL):
            done = subprocess.run([WORK / "k80-supervisor", "look", *synthetic.arguments(board)[1:]], capture_output=True, text=True, stdin=stdin, timeout=10,
                                  env={"NANO_GUARD_FD": str(page.fd)} if page else {}, pass_fds=(page.fd,) if page else ())
            self.assertEqual((done.returncode, done.stderr), (status, ""))
            return json.loads(done.stdout)
        page = lease.Page()
        row = look(0, page)
        self.assertEqual(page.map[:], bytes(4096), "a look touched the lease page")
        self.assertEqual((row["complete"], row["lacking"], row["problem"], row["source"]), (True, [], None, "synthetic"))
        self.assertEqual([d["temp_millicelsius"] for d in row["dies"]], [45000, 47000])
        self.assertEqual(row["dies"][1]["memory"]["lifetime_dram_corrected"], 1281)
        synthetic.put(board, "die0.temp1_input", 71_000)
        row = look(3)
        self.assertEqual((row["complete"], row["lacking"], row["dies"]), (False, [], []))
        self.assertIn("71000", row["problem"])
        # What the kernel of today would answer: no memory health and no cap on either die.
        for name in ("die0.memory_health", "die1.memory_health", "die0.power1_cap", "die1.power1_cap"):
            synthetic.remove(board, name)
        row = look(4)
        self.assertEqual(row["lacking"], [f"die {i} {f}: it isn't there" for i in (0, 1) for f in ("power1_cap", "memory_health")])


class Breaches(Case):
    """After a lease: the supervisor revokes it, says why and ends with 3."""

    def breach(self, board, change, words):
        s = self.start(board).warm()
        began = time.monotonic()
        change(board)
        until(lambda: not s.page.read().pace, 2, "the lease wasn't revoked")
        took = time.monotonic() - began
        s.end(3, "breach: ", *([words] if isinstance(words, str) else words))
        self.assertLess(took, 0.1 + SLACK)
        return took

    def run_table(self, rows):
        took = self.all(self.breach, rows)
        print(f"\n  {len(rows)} breaches, revoked after {max(took) * 1000:.0f} ms at most", flush=True)

    @staticmethod
    def put(name, value):
        return lambda board: synthetic.put(board, name, value)

    @staticmethod
    def write(name, content):
        return lambda board: synthetic.write(board, name, content)

    @staticmethod
    def append(name, content):
        return lambda board: synthetic.write(board, name, synthetic.find(board, name)[0].read_text() + content)

    @staticmethod
    def remove(name):
        return lambda board: synthetic.remove(board, name)

    def test_readings(self):
        put, write = self.put, self.write
        self.run_table([
            (put("die0.temp1_input", 70_000), "dies at 70000 and 47000 mC"), (put("die1.temp1_input", 150_000), "150000"),
            (put("die0.power1_input", 97_000_000), "die 0 at 97000000 uW"), (put("die1.power1_input", 111_000_000), "die 1 at 111000000 uW"),
            (lambda b: (put("die0.power1_input", 96_900_000)(b), put("die1.power1_input", 110_900_000)(b)), "both dies together"),
            (put("die0.power1_cap", 104_000_000), "power cap of 104000000"), (put("die1.power1_cap", 90_000_000), "power cap of 90000000"),
            # nouveau passes an errno on as if it were the reading, and a dead sensor reads 0 or 255.
            (put("die0.temp1_input", -22), "die 0 temp1_input: '-22' is no reading"), (put("die1.temp1_input", 0), "die 1 temp1_input: '0' is no reading"),
            (put("die0.temp1_input", 255_000), "'255000' is no reading"), (put("die0.temp1_input", 45), "'45' is no reading"),
            (put("die1.power1_input", -110), "die 1 power1_input: '-110' is no reading"), (put("die0.power1_input", 0), "die 0 power1_input: '0'"),
            (put("die0.power1_cap", 0), "die 0 power1_cap: '0' is no reading"),
            (write("die0.temp1_input", ""), "die 0 temp1_input: '' is no reading"), (write("die0.temp1_input", "45000"), "is no reading"),
            (write("die0.temp1_input", "45000\n45000\n"), "'45000?45000' is no reading"), (write("die1.power1_input", "28.4\n"), "is no reading"),
            (write("die0.temp1_input", b"\xff\xfe\n"), "it isn't text"), (write("die0.temp1_input", "4" * 20000), "longer than anything known"),
            (put("die0.config", "ff" * 4), "begins with ffffffff"), (put("die1.config", "de102910"), "begins with de102910")])

    def test_memory(self):
        put = self.put
        rows = [(put(f"die{die}.{name}", value), words) for die in (0, 1) for name, value, words in (
            ("volatile_corrected", 1, "volatile_corrected rose"), ("volatile_uncorrected", 1, "volatile_uncorrected rose"),
            ("lifetime_dram_corrected", 1282, "lifetime_dram_corrected rose"), ("lifetime_dram_uncorrected", 162, "lifetime_dram_uncorrected rose"),
            ("retired_pending", 1, "retired_pending rose"), ("retired_excluded", 7, "pages are retired and nouveau keeps 7 out of use"),
            ("ecc_enabled", 0, "nobody counts memory errors"), ("abi", 2, "its abi is 2"), ("sampled_ns", 12345, "weren't read off the card for this question"),
            ("sampled_ns", 2 ** 63, "weren't read off the card for this question"), ("volatile_corrected", 2 ** 64, "is no 64-bit number"),
            ("volatile_corrected", -1, "is no plain number"))]
        whole = lambda die, single, double: lambda b: synthetic.write(b, f"die{die}.memory_health", "".join(
            f"{k} {dict(abi=1, sampled_ns='now', ecc_enabled=1, retired_single_bit=single, retired_double_bit=double, retired_excluded=single + double).get(k, 0)}\n"
            for k in HEALTH))
        rows += [(whole(0, 1, 0), "die 0 retired_single_bit rose from 0 to 1"), (whole(0, 0, 1), "die 0 retired_double_bit rose from 0 to 1"),
                 (put("die1.lifetime_dram_corrected", 1280), "below its baseline 1281"), (whole(1, 1, 7), "below its baseline"),
                 (self.write("die0.memory_health", "abi 1\n"), "1 lines instead of 11"), (self.write("die0.memory_health", ""), "die 0 memory_health: it is empty")]
        self.run_table(rows)

    def test_a_driver_that_samples(self):
        """memory_health as a kernel would write it: the time when it read the card, which has to lie within the question."""
        board = self.board()
        d = Driver(board)
        self.addCleanup(d.leave)
        d.serve()
        s = self.start(board).warm()
        time.sleep(0.5)
        self.assertIsNone(s.page.read().problem())
        self.assertGreater(d.samples, 20)
        for ahead in (-5_000_000, 5_000_000):
            with self.subTest(ahead):
                if ahead > 0:
                    d.ahead = 0
                    d.serve()
                    s = self.start(board).warm()
                d.ahead = ahead
                s.end(3, "memory_health: its numbers weren't read off the card for this question")

    def test_pcie_errors(self):
        rows = [(self.put(f"{device}.{file}.{row}", 1), f"{Path(path).name} {file}: {row} 1")
                for i, (device, path) in enumerate(DEVICES.items()) for file, names in AER.items() for row in (names[i], names[-1])]
        rows += [(self.put(f"port.{total}", 1), f"0000:80:02.0 {total}: 1") for total in TOTALS]
        rows += [(self.write("die0.aer_dev_fatal", ""), "0000:83:00.0 aer_dev_fatal: it is empty"),
                 (self.append("port.aer_dev_correctable", "Bit31 1\n"), "'Bit31 1' after the last counter")]
        # No message reached the root port, so every counter is still at zero.
        for device, path in DEVICES.items():
            name = f"{Path(path).name} config: "
            rows += [(self.put(f"{device}.uncorrectable", "0x100000"), f"{name}PCIe errors in its registers, uncorrectable 00100000 and correctable 00000000"),
                     (self.put(f"{device}.correctable", "0x40"), "uncorrectable 00000000 and correctable 00000040"),
                     # A device that has fallen off the bus reads as ones, and one whose registers are out of reach as zeros.
                     (self.put(f"{device}.config", "ff" * 4096), f"{name}its registers of PCIe errors are gone"),
                     (self.write(f"{device}.config", bytes(4096)), f"{name}its registers of PCIe errors are gone")]
        self.run_table(rows)

    def test_kernel_log(self):
        log = lambda text, level=6, device=None: lambda b: synthetic.log(b, text, level, device)
        self.run_table([
            (log("nouveau 0000:83:00.0: fifo: SCHED_ERROR 0a [CTXSW_TIMEOUT]", 3, DIES[0]), "SCHED_ERROR"),
            (log("nouveau 0000:84:00.0: gr: something odd", 4, DIES[1]), "something odd"), (log("nouveau: something without a device", 4), "without a device"),
            (log("pcieport 0000:82:08.0: the link is slower", 4, "0000:82:08.0"), "the link is slower"),
            (log("pcieport 0000:80:02.0: AER: Correctable Error message received from 0000:83:00.0", 6, "0000:80:02.0"), "AER"),
            (log("pcieport 0000:00:01.0: AER: Multiple Correctable Error messages received, first one from 0000:01:00.0", 6), "AER"),
            (log("pcieport 0000:80:02.0: DPC: containment event, status:0x1f01 source:0x0000", 6), "containment"),
            (log("WARNING: drivers/gpu/drm/nouveau/nouveau_sched.c:1 at nouveau_job_run+0x1/0x2, CPU#1: x/1", 4), "WARNING"),
            (log("PM: suspend entry (deep)", 6), "log: PM: suspend entry (deep)"), (log("PM: hibernation: hibernation entry", 6), "hibernation entry"),
            (log("Freezing user space processes", 6), "log: Freezing user space processes"),
            (log("WARNING: possible circular locking dependency detected", 4), "circular"), (log("BUG: sleeping function called from invalid context", 3), "sleeping"),
            (log("Oops: 0000 [#1] SMP", 4), "Oops"), (log("INFO: task fitq:12 blocked for more than 122 seconds.", 3), "blocked"),
            (log("rcu: INFO: rcu_preempt self-detected stall on CPU", 3), "stall"), (log("mce: [Hardware Error]: Machine check events logged", 0), "Hardware Error"),
            (log("DMAR: [DMA Read NO_PASID] Request device [83:00.0] fault addr 0x0", 3), "DMAR"),
            (log("nouveau 0000:83:00.0: channel 5 may still be running", 6, DIES[0]), "still be running"),
            (log("NVRM: loading NVIDIA UNIX x86_64 Kernel Module", 5), "NVRM"),
            (self.append("log", "6,99,5,-;out of turn\n"), "record 99 came instead of 7"), (self.append("log", "nonsense\n"), "is no record"),
            (lambda b: os.truncate(synthetic.find(b, "log")[0], 10), "records were overwritten"),
            (self.put("taint", 512), "went from 0 to 512"), (self.put("taint", 1), "went from 0 to 1"), (self.put("taint", "x"), "is no plain number")])

    def test_words_that_mean_nothing(self):
        board = self.board()
        s = self.start(board).warm()
        for text, level, device, facility in (("usb 1-1: new device", 6, None, 0), ("ata1: a warning about something else", 4, None, 0),
                                              ("nouveau 0000:83:00.0: DRM: some information", 6, DIES[0], 0), ("WARNING: a program says so", 4, None, 1),
                                              ("DMAR: IOMMU enabled", 6, None, 0), ("pcieport 0000:80:02.0: AER: enabled with IRQ 24", 6, "0000:80:02.0", 0)):
            synthetic.log(board, text, level, device, facility)
        time.sleep(0.5)
        self.assertIsNone(s.page.read().problem())
        s.process.stdin.close()
        s.end(0)

    def test_source_that_goes_away(self):
        names = [f"die{die}.{file}" for die in (0, 1) for file in ("temp1_input", "power1_input", "power1_cap", "memory_health", "config")]
        self.run_table([(self.remove(name), "its device is gone") for name in [*names, "switch.aer_dev_fatal", "port.aer_rootport_total_err_cor", "taint", "log"]])

    def test_nobody_grants_it_again(self):
        """A reading that is well again changes nothing."""
        board = self.board()
        s = self.start(board).warm()
        w = Worker(self, s.page)
        synthetic.put(board, "die0.temp1_input", 71_000)
        until(lambda: not s.page.read().pace)
        synthetic.put(board, "die0.temp1_input", 45_000)
        self.assertEqual(w.verdict()[0], EKEYREVOKED)
        s.end(3, "71000")
        self.assertEqual(s.page.read().pace, 0)


def waited_for(f):
    """Whether somebody waits for the lock on this file. The phase in the lease page doesn't tell, because it has the same name while a file
    is only being opened."""
    inode = f":{os.fstat(f.fileno()).st_ino} "
    return any("->" in line and inode in line for line in Path("/proc/locks").read_text().splitlines())


class Driver:
    """Takes a sample whenever the supervisor reads memory_health, by keeping the file locked until somebody waits for it."""

    def __init__(self, board):
        self.board, self.ahead, self.samples = board, 0, 0
        self.on, self.thread = False, None
        # Whoever asks before there is a driver gets an old sample, and is refused.
        for die in ("die0", "die1"):
            synthetic.put(board, f"{die}.sampled_ns", 1)

    def serve(self):
        """Whoever reads memory_health from now on has to wait for the driver."""
        self.leave()
        self.on, ready = True, threading.Event()
        self.thread = threading.Thread(target=self.run, args=(ready,))
        self.thread.start()
        ready.wait()

    def leave(self):
        self.on = False
        if self.thread:
            self.thread.join()

    def run(self, ready):
        with contextlib.ExitStack() as stack:
            files = [stack.enter_context(synthetic.held(self.board, f"die{i}.memory_health")) for i in (0, 1)]
            ready.set()
            while self.on:
                time.sleep(0.0002)
                for f in filter(waited_for, files):
                    text = f.seek(0) or f.read().decode()
                    text = re.sub("sampled_ns .*", f"sampled_ns {time.monotonic_ns() + self.ahead}", text)
                    f.seek(0)
                    f.truncate()
                    f.write(text.encode())
                    f.flush()
                    self.samples += 1
                    fcntl.flock(f, fcntl.LOCK_UN)
                    # The reader's turn. If it doesn't come to it, it waits again and gets a new sample.
                    time.sleep(0.001)
                    fcntl.flock(f, fcntl.LOCK_EX)


class Beginnings(Case):
    """Without a complete first look there is no first line and no lease."""

    def refused(self, board, change, status, words):
        change(board)
        s = self.start(board)
        self.assertIsNone(s.line())
        s.end(status, *([words] if isinstance(words, str) else words))
        self.assertEqual(s.page.word.value & 0xFFFFFFFF, 0)

    def test_missing_source(self):
        put, write = Breaches.put, Breaches.write
        names = [f"die{die}.{file}" for die in (0, 1) for file in ("name", "temp1_input", "power1_input", "power1_cap", "memory_health", "vendor")]
        names += [f"{device}.{file}" for device in DEVICES for file in (*AER, "config")] + [f"port.{t}" for t in TOTALS] + ["taint", "build_id"]
        rows = [(Breaches.remove(name), 4, ["1 missing: ", "it isn't there"]) for name in names]

        def link(device, to):
            def change(board):
                at = synthetic.folder(board, device) / "driver"
                at.unlink()
                if to:
                    (board / "sys/bus/pci/drivers" / to).mkdir()
                    at.symlink_to(os.path.relpath(board / "sys/bus/pci/drivers" / to, at.parent))
            return change

        def second_chip(board):
            (synthetic.folder(board, "die0") / "hwmon/hwmon9").mkdir()

        def no_service(board):
            """The firmware kept the errors to itself. All counters are there, and nothing would ever count."""
            at = synthetic.folder(board, "port") / "0000:80:02.0:pcie002"
            (at / "driver").unlink()
            at.rmdir()

        def no_driver_for_it(board):
            (synthetic.folder(board, "port") / "0000:80:02.0:pcie002/driver").unlink()

        def module(to):
            """The driver's name says nothing about who registered it."""
            def change(board):
                at = board / "sys/bus/pci/drivers/nouveau/module"
                at.unlink()
                if to:
                    at.symlink_to(f"../../../../module/{to}")
            return change

        def list_of(device, head):
            """Its list of capabilities begins with `head`."""
            space = bytearray(synthetic.config(device))
            space[0x100:0x104] = head.to_bytes(4, "little")
            return write(f"{device}.config", bytes(space))

        def linked_file(board):
            at = synthetic.find(board, "die0.temp1_input")[0]
            at.rename(at.with_name("elsewhere"))
            at.symlink_to("elsewhere")

        def fifo(board):
            at = synthetic.find(board, "die0.temp1_input")[0]
            at.unlink()
            os.mkfifo(at)
        rows += [(link("die0", "vfio-pci"), 4, "die 0 driver: it leads to"), (link("die1", None), 4, "die 1 driver: it isn't there"),
                 (second_chip, 4, "die 0 hwmon: "), (no_service, 4, "0000:80:02.0 error service: it isn't there"),
                 (no_driver_for_it, 4, "0000:80:02.0 error service: it isn't there"), (linked_file, 4, "a link is in the way"),
                 (module("nouveau_k80"), 4, "it leads to '../../../../module/nouveau_k80'"), (module(None), 4, "the module of the driver nouveau: it isn't there"),
                 (fifo, 4, "it isn't the kernel's own file"),
                 # The kernel gives 64 bytes of it to everybody and the rest only to root.
                 (write("lower1.config", synthetic.config("lower1")[:64]), 4, "1 missing: 0000:82:10.0 config: its registers of PCIe errors can't be read without more rights"),
                 *((list_of("die0", head), 4, "1 missing: 0000:83:00.0 config: the device has no registers of PCIe errors")
                   for head in (0, 0xffffffff, 0x00010002, 0x10010002, 0x04010002)),
                 (write("die0.vendor", "0x1002\n"), 4, "'0x1002' instead of '0x10de'"), (write("die1.device", "0x1023\n"), 4, "'0x1023' instead of '0x102d'"),
                 (write("die1.class", "0x030000\n"), 4, "die 1 class"), (write("die0.name", "amdgpu\n"), 4, "'amdgpu' instead of 'nouveau'"),
                 (write("build_id", bytes.fromhex("040000001400000003000000474e5500") + bytes(20)), 4, "the policy is for"), (write("build_id", b""), 4, "it has no SHA-1"),
                 # In the first look a source that says nothing usable is one that isn't there.
                 (put("die0.temp1_input", -22), 4, "is no reading"), (put("die0.ecc_enabled", 0), 4, "nobody counts memory errors"),
                 (put("die1.sampled_ns", 5), 4, "weren't read off the card"), (write("log", "6,40,1,-;late\n"), 4, "its first 40 records are gone"),
                 (write("log", "6,0,1,-;a\n6,2,1,-;b\n"), 4, "record 2 came instead of 1"),
                 (lambda b: os.chmod(synthetic.find(b, "die0.power1_cap")[0], 0), 4, "without more rights"),
                 (lambda b: (b / "SYNTHETIC").unlink(), 4, "3 missing: /sys: it isn't in a synthetic tree, /proc: "),
                 (lambda b: (b / "SYNTHETIC").write_text("k80-synthetic/2\n"), 4, "the kernel's log: it isn't in a synthetic tree"),
                 # Whoever may not read the log learns that, and what else is missing.
                 (lambda b: (os.chmod(synthetic.find(b, "log")[0], 0), synthetic.remove(b, "die1.power1_cap")), 4,
                  "2 missing: the kernel's log: it can't be read without more rights, die 1 power1_cap: it isn't there")]
        self.all(self.refused, rows)

    def test_kernel_of_today(self):
        """nouveau in Linux 7.4-rc7 has neither file. All four gaps are named, and there is no lease."""
        def change(board):
            for name in ("die0.memory_health", "die1.memory_health", "die0.power1_cap", "die1.power1_cap"):
                synthetic.remove(board, name)
        self.refused(self.board(), change, 4, ["4 missing: ", "die 0 power1_cap", "die 0 memory_health", "die 1 power1_cap", "die 1 memory_health"])

    def test_long_reason(self):
        """More is missing than the guard keeps. It still learns how much, and what came first."""
        def change(board):
            for device in DEVICES:
                for file in AER:
                    synthetic.remove(board, f"{device}.{file}")
        self.refused(self.board(), change, 4, ["18 missing: 0000:80:02.0 aer_dev_correctable: it isn't there"])

    def test_wrong_from_the_start(self):
        put = Breaches.put
        log = lambda text, level, device=None: lambda b: synthetic.log(b, text, level, device)
        self.all(self.refused, [
            (put("die1.temp1_input", 75_000), 3, "75000"), (put("switch.aer_dev_correctable.BadTLP", 3), 3, "BadTLP 3"), (put("taint", 4096 + 512), 3, "a warning"),
            (put("switch.correctable", "0x2000"), 3, "0000:81:00.0 config: PCIe errors in its registers, uncorrectable 00000000 and correctable 00002000"),
            (put("die0.retired_pending", 1), 3, "retired_pending rose"), (put("die1.retired_excluded", 0), 3, "nouveau keeps 0 out of use"),
            (put("die0.power1_cap", 100_000_000), 3, "relies on 103000000"), (log("nouveau 0000:83:00.0: DRM: no display", 4, DIES[0]), 3, "no display"),
            (log("nvidia: Oops: 0000 [#1]", 3), 3, "Oops")])

    def test_accepted_records(self):
        line = "nouveau 0000:83:00.0: DRM: VGA BIOS has no display table"
        board = self.board()
        self.policy(board, known_log=[line])
        synthetic.log(board, line, 4, DIES[0])
        s = self.start(board).warm()
        synthetic.log(board, line, 4, DIES[0])
        s.end(3, "no display table")
        # It was accepted once, and the second one is news.
        self.refused(board, lambda b: None, 3, "no display table")

    def test_sleep_before_the_watch(self):
        """It says nothing about the card now, and the next one ends the watch."""
        board = self.board()
        for line in ("PM: suspend entry (deep)", "Freezing user space processes", "PM: suspend exit"):
            synthetic.log(board, line, 6)
        for _ in range(2):
            s = self.start(board).warm()
            synthetic.log(board, "PM: suspend entry (s2idle)", 6)
            s.end(3, "the kernel's log: PM: suspend entry (s2idle)")

    def test_another_way(self):
        """Two dies that aren't behind one switch, or a link that leads elsewhere."""
        def move(board):
            at = synthetic.folder(board, "die1")
            to = at.parents[2] / "0000:82:11.0/0000:85:00.0" / at.name
            to.parent.mkdir(parents=True)
            at.rename(to)
            link = board / "sys/bus/pci/devices" / at.name
            link.unlink()
            link.symlink_to(os.path.relpath(to, link.parent))

        def astray(board):
            link = board / "sys/bus/pci/devices" / DIES[0]
            link.unlink()
            link.symlink_to("../../../../elsewhere/" + DIES[0])
        self.all(self.refused, [(move, 4, "aren't behind two ports of one switch"), (astray, 4, f"{DIES[0]}: it leads to"),
                                (lambda b: (b / "sys/bus/pci/devices" / DIES[1]).unlink(), 4, f"{DIES[1]}: it isn't there")])


class Arguments(Case):
    def refused(self, argv, words, **more):
        s = Supervisor(self, argv, **more)
        self.assertIsNone(s.line())
        s.end(2, words)

    def test_command_line(self):
        board = self.board()
        good = synthetic.arguments(board)
        policy = good[3:5]
        for argv, words in ((["watch"], "none of live"), (good[:7], "two PCI addresses"), ([*good, DIES[1]], "two PCI addresses"), (good[:7] + [DIES[1], DIES[0]], "lower one first"),
                            (good[:7] + [DIES[0], DIES[0]], "lower one first"), (good[:7] + ["83:00.0", DIES[1]], "two PCI addresses"),
                            (good[:7] + ["0000:04:20.0", DIES[1]], "two PCI addresses"), (good[:7] + [DIES[0], "0000:84:20.0"], "two PCI addresses"), (["synthetic", *good[3:]], "--root"),
                            (["live", *good[1:]], "takes no --root"), (["synthetic", "--root", str(board), *DIES], "no --policy"), ([*good, "--root", "/"], "twice"),
                            (["live", *policy, "--authorize", *DIES], "two PCI addresses"), ([*good[:5], "--policy-sha256", "12", *DIES], "64 hex"), ([*good, "--policy-sha256"], "twice"),
                            (["live", *DIES, "--policy"], "needs a value")):
            with self.subTest(argv):
                self.refused(argv, words)

    def test_policy(self):
        board = self.board()
        file = board / "policy.json"

        def bad(words, **guard):
            with self.subTest(guard):
                self.policy(board, **guard)
                self.refused(synthetic.arguments(board), words)
        bad("doesn't need ECC", require_ecc=False)
        bad("doesn't need an enforced power cap", require_enforced_cap=False)
        bad("needs an enforced_cap", enforced_cap=None)
        bad("allowed are 1000000 to 103000000", enforced_cap={"die0_microwatts": 110_000_000, "die1_microwatts": 117_000_000})
        bad("needs an ecc_baseline", ecc_baseline=None)
        bad("looser than the evidence", heat_millicelsius={"hold": 64000, "trim": 66000, "halve": 68000, "stop": 71000})
        bad("stale_ms is 480", stale_ms=480)
        bad("stale_ms of 199", stale_ms=199)
        bad("max_pace_percent is 60", max_pace_percent=60)
        bad("40 hex digits", nouveau_build_id="")
        bad("nobody can accept", known_log=["nouveau 0000:83:00.0: AER: error"])
        bad("the policy: ", authorized=True)
        self.policy(board)
        good = synthetic.arguments(board)
        self.refused([*good[:6], "0" * 64, *DIES], "SHA-256")
        file.write_text(file.read_text() + " ")
        self.refused(good, "SHA-256")
        for content in (b"", b"{}", b"\xff", b"[" * 60000, b" " * 70000):
            with self.subTest(content[:5]):
                file.write_bytes(content)
                self.refused(["synthetic", "--root", str(board), "--policy", str(file), *DIES], "the policy")
        file.rename(board / "elsewhere")
        file.symlink_to("elsewhere")
        self.refused(["synthetic", "--root", str(board), "--policy", str(file), *DIES], "can't be read as a regular file")

    def test_page(self):
        good = synthetic.arguments(self.board())

        class Page:
            """Something else behind NANO_GUARD_FD."""
            def __init__(self, fd, content=b""):
                self.fd, self.content = fd, content

            def read(self):
                return lease.Reading(0, 0)

        def memory(size, seals):
            fd = os.memfd_create("page", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            os.ftruncate(fd, size)
            if seals:
                fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
            self.addCleanup(os.close, fd)
            return Page(fd)
        fixed = fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW
        for page in (memory(4096, 0), memory(4096, fcntl.F_SEAL_GROW), memory(4096, fcntl.F_SEAL_SHRINK), memory(8192, fixed), memory(0, fixed),
                     memory(4096, fixed | fcntl.F_SEAL_WRITE)):
            self.refused(good, "sealed against a change of size", page=page)
        real = lease.Page()
        self.refused(good, "sealed against a change of size", page=Page(real.readable))
        used = lease.Page()
        used.word.value = lease.now_ms() << 32 | 40
        s = Supervisor(self, good, page=used)
        self.assertIsNone(s.line())
        self.assertIn("somebody else's lease", s.process.stderr.read().decode())
        self.assertEqual((s.process.wait(3), used.read().pace), (2, 40), "it wrote to somebody else's lease")
        for text in ("", "0", "2", "03", "3x", "-3", "99999", "99999999999999999999"):
            with self.subTest(text):
                self.refused(good, "NANO_GUARD_FD", environment={"NANO_GUARD_FD": text})

    def test_limits_of_the_fixture(self):
        """They are those of the only card that was ever measured, and stay so."""
        guard = dict(synthetic.GUARD)
        cap = guard.pop("enforced_cap")
        self.assertEqual({**guard, "require_enforced_cap": False}, json.loads((WORK / "guard-camp2-card.json").read_text()))
        self.assertEqual(cap, {"die0_microwatts": 103_000_000, "die1_microwatts": 117_000_000})


class Ends(Case):
    """However it ends, the lease is revoked or too old, and stays so."""

    def test_end_of_input(self):
        s = self.start(self.board()).warm()
        reader = s.reader()
        s.process.stdin.close()
        self.assertLess(until(lambda: not s.page.read().pace), 0.05 + SLACK)
        self.assertEqual(s.end(0), "")
        self.assertTrue(ended(reader))

    def test_end_of_input_before_the_first_lease(self):
        s = self.start(self.board())
        s.hello()
        s.process.stdin.close()
        self.assertEqual(s.end(0), "")
        s = self.start(self.board())
        s.process.stdin.close()
        self.assertIsNone(s.line())
        self.assertEqual(s.end(0), "")

    def test_input_that_talks(self):
        s = self.start(self.board()).warm()
        s.process.stdin.write(b"QUIT\n")
        s.end(2, "standard input")

    def test_signals(self):
        asked = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGUSR1, signal.SIGALRM, signal.SIGXCPU, signal.SIGIO, signal.SIGRTMAX)
        for number in (*asked, signal.SIGSEGV, signal.SIGBUS, signal.SIGABRT, signal.SIGILL, signal.SIGFPE, signal.SIGSYS):
            with self.subTest(number):
                s = self.start(self.board()).warm()
                reader = s.reader()
                s.process.send_signal(number)
                self.assertLess(until(lambda: not s.page.read().pace), 0.05 + SLACK)
                # After most faults Blood says more about it than fits.
                said = s.end(-number, most=400 if number in asked else 4000)
                if number in asked:
                    self.assertEqual(said, "")
                until(lambda: ended(reader), 1, "the reader lives on")

    def test_killed(self):
        """Nothing can revoke it then, so it has to grow old for both who read it."""
        s = self.start(self.board()).warm()
        w, reader = Worker(self, s.page), s.reader()
        s.process.kill()
        s.process.wait()
        killed = time.monotonic()
        number, _ = w.verdict()
        self.assertEqual(number, EKEYEXPIRED)
        self.assertLess(time.monotonic() - killed, 0.48 + SLACK)
        self.assertIn("too old", s.page.read().problem())
        until(lambda: ended(reader), 1, "the reader lives on")

    def test_stopped(self):
        """It stands still for longer than a lease lasts. When it goes on it must not renew."""
        s = self.start(self.board()).warm()
        w = Worker(self, s.page)
        s.process.send_signal(signal.SIGSTOP)
        self.assertEqual(w.verdict()[0], EKEYEXPIRED)
        time.sleep(0.2)
        s.process.send_signal(signal.SIGCONT)
        s.end(3, "breach: ")
        time.sleep(0.1)
        self.assertEqual(s.page.read().pace, 0)

    def test_short_stop(self):
        """Shorter than a lease lasts, so nobody notices."""
        s = self.start(self.board()).warm()
        w = Worker(self, s.page)
        until(lambda: s.page.phase().startswith("waiting"))
        s.process.send_signal(signal.SIGSTOP)
        time.sleep(0.2)
        s.process.send_signal(signal.SIGCONT)
        time.sleep(0.6)
        self.assertIsNone(s.page.read().problem())
        s.process.stdin.close()
        self.assertEqual(w.verdict()[0], EKEYREVOKED)
        s.end(0)

    def test_foreign_word(self):
        for foreign in (lambda p: p.revoke(), lambda p: setattr(p.word, "value", lease.now_ms() << 32 | 100), lambda p: setattr(p.word, "value", 0)):
            s = self.start(self.board()).warm()
            foreign(s.page)
            s.end(3, "somebody else wrote the lease")
            time.sleep(0.15)
            self.assertEqual(s.page.read().pace, 0)

    def test_reader_that_dies(self):
        s = self.start(self.board()).warm()
        os.kill(s.reader(), signal.SIGKILL)
        self.assertLess(until(lambda: not s.page.read().pace), 0.1 + SLACK)
        s.end(3, "the reader ended")

    def test_what_the_reader_has(self):
        """A hanging driver keeps this process. It must have neither the lease nor the pipes that the guard waits for."""
        page = lease.Page()
        # Any number but 3, where the reader puts its socket.
        original = page.fd
        page.fd = fcntl.fcntl(original, fcntl.F_DUPFD_CLOEXEC, 30)
        os.close(original)
        self.addCleanup(os.close, page.fd)
        self.addCleanup(os.close, page.readable)
        s = self.start(self.board(), page=page).warm()
        at = Path(f"/proc/{s.reader()}")
        files = {f.name: os.readlink(f) for f in (at / "fd").iterdir()}
        self.assertEqual([files[n] for n in "012"], ["/dev/null"] * 3)
        self.assertFalse([f for f in files.values() if "memfd" in f or "pipe" in f], files)
        self.assertNotIn("k80-lease", (at / "maps").read_text())
        self.assertIn("k80-lease", Path(f"/proc/{s.pid}/maps").read_text())
        s.process.stdin.close()
        s.end(0)

    def test_machine_that_slept(self):
        """CLOCK_MONOTONIC stood still meanwhile, so the lease still looks young."""
        s = self.start(self.board(), "slept").warm()
        said = s.end(3, "the machine slept for ")
        self.assertAlmostEqual(int(re.search(r"for (\d+) ms", said)[1]), 60_000, delta=10)

    def test_clock_that_stops(self):
        s = self.start(self.board(), "stopped").warm()
        until(lambda: not s.page.read().pace, 2 + SLACK)
        s.end(3, "didn't come back in time", seconds=SLACK)

    def test_reader_that_survives(self):
        s = self.start(self.board(), "undead").warm()
        reader = s.reader()
        s.process.stdin.close()
        s.end(0, f"the reader, process {reader}, is still in the kernel after SIGKILL")
        until(lambda: ended(reader), 1, "the reader lives on")

    def test_ways_out_that_nobody_takes(self):
        for way, status in (("return", 7), ("trap", 101), ("overflow", 101), ("crash", -signal.SIGSEGV), ("late", 3), ("again", 2), ("timeless", 0)):
            with self.subTest(way):
                page = lease.Page()
                clock = {"LD_PRELOAD": str(WORK / "bent.so"), "BENT": "stopped"} if way == "timeless" else {}
                p = Program(self, [WORK / "ways-out", way, self.board()], {"NANO_GUARD_FD": str(page.fd), **clock}, (page.fd,))
                self.assertEqual(p.line(), "leased")
                self.assertEqual(page.read().pace, 50)
                self.assertEqual(p.process.wait(3), status, p.process.stderr.read())
                self.assertEqual(page.read().pace, 0, "it kept its lease")


class Hanging(Case):
    """A read that doesn't come back."""

    def test_driver_that_hangs(self):
        board = self.board()
        s = self.start(board).warm()
        w = Worker(self, s.page)
        with synthetic.held(board, "die1.power1_input"):
            began = time.monotonic()
            until(lambda: "die 1 power1_input" in s.page.phase(), 0.1 + SLACK)
            number, _ = w.verdict()
            took = time.monotonic() - began
            self.assertEqual(number, EKEYREVOKED)
            self.assertLess(took, STALE + 0.1 + SLACK)
            s.end(3, "die 1 power1_input didn't come back in time")
        print(f"\n  a read that hangs: revoked after {took * 1000:.0f} ms", flush=True)

    def test_driver_that_hangs_for_a_moment(self):
        """The look is still in time. Its lease says when it began."""
        board = self.board()
        s = self.start(board).warm()
        for _ in range(3):
            with contextlib.ExitStack() as stack:
                with synthetic.held(board, "switch.aer_dev_fatal"):
                    until(lambda: "0000:81:00.0 aer_dev_fatal" in s.page.phase(), 0.1 + SLACK)
                    before = s.page.word.value
                    time.sleep(0.2)
                    # The next look follows at once and would renew this lease before it was seen. It waits here.
                    stack.enter_context(synthetic.held(board, "port.aer_dev_correctable"))
                until(lambda: s.page.word.value != before, 0.15)
                self.assertGreaterEqual(s.page.read().age_ms, 199)
            time.sleep(0.2)
        self.assertIsNone(s.page.read().problem())
        s.process.stdin.close()
        s.end(0)

    def test_reader_that_stands_still(self):
        """As `synthetic.py block` does it, wherever the reader is at the time."""
        s = self.start(self.board()).warm()
        os.kill(s.reader(), signal.SIGSTOP)
        until(lambda: not s.page.read().pace, STALE + 0.1 + SLACK)
        s.end(3, "didn't come back in time")

    def test_end_of_input_meanwhile(self):
        """The lease goes at once. Whether the read comes back decides between a clean end and a breach."""
        for comes_back in (True, False):
            with self.subTest(comes_back):
                board = self.board()
                s = self.start(board).warm()
                with synthetic.held(board, "die0.memory_health"):
                    until(lambda: "die 0 memory_health" in s.page.phase(), 0.1 + SLACK)
                    s.process.stdin.close()
                    self.assertLess(until(lambda: not s.page.read().pace), 0.05 + SLACK)
                    if not comes_back:
                        s.end(3, "die 0 memory_health didn't come back in time")
                if comes_back:
                    self.assertEqual(s.end(0), "")

    def test_signal_meanwhile(self):
        board = self.board()
        s = self.start(board).warm()
        with synthetic.held(board, "die0.temp1_input"):
            until(lambda: "die 0 temp1_input" in s.page.phase(), 0.1 + SLACK)
            began = time.monotonic()
            s.process.terminate()
            s.end(-signal.SIGTERM)
            self.assertLess(time.monotonic() - began, 0.05 + SLACK)

    def test_killed_meanwhile(self):
        """The reader hangs and can't notice by itself that the supervisor is gone."""
        board = self.board()
        s = self.start(board).warm()
        reader = s.reader()
        with synthetic.held(board, "die0.temp1_input"):
            until(lambda: "die 0 temp1_input" in s.page.phase(), 0.1 + SLACK)
            s.process.kill()
            s.process.wait()
            until(lambda: ended(reader), 1, "the reader lives on")

    def test_hang_at_the_start(self):
        board = self.board()
        with synthetic.held(board, "die0.temp1_input"):
            s = self.start(board)
            self.assertIsNone(s.line())
            s.end(3, "die 0 temp1_input didn't come back in time")


class Live(Case):
    """The sandbox has no /sys, so all of this ends before the first question to a card."""

    def test_nothing_there(self):
        self.assertFalse(Path("/sys").exists() or Path("/dev/kmsg").exists(), "this isn't the sandbox")
        board = self.board()
        argv = ["live", "--policy", str(board / "policy.json"), *DIES]
        s = Supervisor(self, argv)
        self.assertIsNone(s.line())
        s.end(4, "2 missing: /sys: it isn't there, the kernel's log: it isn't there")
        # The same tree in the place of sysfs is still no sysfs, neither as a link nor as a copy. The copy goes with the sandbox.
        os.symlink(board / "sys", "/sys")
        s = Supervisor(self, argv)
        self.assertIsNone(s.line())
        s.end(4, "2 missing: /sys: it isn't a folder, the kernel's log: ")
        os.unlink("/sys")
        shutil.copytree(board / "sys", "/sys", symlinks=True)
        s = Supervisor(self, argv)
        self.assertIsNone(s.line())
        s.end(4, "2 missing: /sys: it isn't the kernel's own file, the kernel's log: ")


class Serve(Case):
    """The real serve/guard.py with this supervisor and a scripted worker."""

    def guard(self, board, limits=None):
        serve = WORK / "serve"
        worker = self.at / "scripted.py"
        worker.write_bytes((serve / "tests/scripted.py").read_bytes())
        worker.chmod(0o700)
        worker.with_suffix(".json").write_text(json.dumps({"log": str(self.at / "log"), "ready": "READY native 3", "tokens": [100]}))
        (self.at / "config").write_text(json.dumps({"text_config": {"vocab_size": 256, "max_position_embeddings": 80}}))
        (self.at / "index").write_text("nano1 3 0\n")
        digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        row = {"schema": "k80-serve/1", "mode": "simulated", "devices": ["/fake/nouveau", "/fake/peer"], "worker": {"path": str(worker), "sha256": digest(worker)},
               "model": {"name": "tiny", "config": str(self.at / "config"), "index": str(self.at / "index"), "root": str(self.at)},
               "tokenizer": {"path": str(self.at / "config"), "sha256": digest(self.at / "config")},
               "supervisor": {"command": [str(WORK / "k80-supervisor"), *synthetic.arguments(board)], "sha256": digest(WORK / "k80-supervisor")},
               "latch": str(self.at / "latch"), "port": 0, "limits": {"hello": 3, "grant": 3, "load": 5, "first": 5, "step": 5, "quit": 3, "reap": 5, "release": 3, **(limits or {})}}
        path = self.at / "serve.json"
        path.write_text(json.dumps(row))
        guard = [sys.executable, "-IB", str(serve / "guard.py")]
        if not (self.at / "latch").exists():
            subprocess.run([*guard, "latch-init", path], check=True, timeout=20)
        return Program(self, [*guard, "run", path])

    def last(self, g, word, status):
        line = g.line(10)
        self.assertEqual(line.split(" ", 1)[0], word, line)
        self.assertEqual(g.process.wait(10), status)
        return json.loads(line.split(" ", 1)[1])

    def latch(self):
        return json.loads((self.at / "latch").read_text())["state"]

    def test_session(self):
        g = self.guard(self.board())
        word, text = g.line().split(" ", 1)
        self.assertEqual((word, json.loads(text)["source"]), ("ADMITTED", "synthetic"))
        self.assertEqual(g.line(), "READY native 3")
        for _ in range(3):
            g.process.stdin.write(b"PROMPT 1 2 3\n")
            answer = g.line()
            self.assertTrue(answer.startswith("TOP 3 ") and " @ 30 30 " in answer, answer)
        g.process.stdin.write(b"QUIT\n")
        self.assertEqual(self.last(g, "DONE", 0)["lowest_pace"], 30)
        self.assertEqual(self.latch(), "armed")

    def test_breach_under_a_worker(self):
        board = self.board()
        g = self.guard(board)
        g.line()
        g.line()
        synthetic.put(board, "die0.volatile_uncorrected", 1)
        row = self.last(g, "ABORT", 3)
        self.assertIn("volatile_uncorrected rose from 0 to 1", row["supervisor"])
        self.assertEqual(self.latch(), "tripped")

    def test_driver_that_hangs_under_a_worker(self):
        board = self.board()
        g = self.guard(board)
        g.line()
        g.line()
        with synthetic.held(board, "die0.temp1_input"):
            row = self.last(g, "ABORT", 3)
        self.assertIn("die 0 temp1_input", row["detail"] + row["supervisor"])

    def test_missing_source_leaves_the_latch_armed(self):
        board = self.board()
        synthetic.remove(board, "die0.memory_health")
        g = self.guard(board)
        self.assertIn("memory_health: it isn't there", self.last(g, "REFUSED", 2)["detail"])
        self.assertEqual(self.latch(), "armed")
        self.assertFalse((self.at / "log").exists(), "a worker was started")

    def test_breach_at_the_start_trips_the_latch(self):
        board = self.board()
        synthetic.put(board, "die0.temp1_input", 80_000)
        self.last(self.guard(board), "REFUSED", 2)
        self.assertEqual(self.latch(), "tripped")
