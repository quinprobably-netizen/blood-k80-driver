#!/usr/bin/env python3
"""Offline unit tests for mmiotrace.py (synthetic traces only; zero hardware assumptions)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mmiotrace

# Synthetic Linux 7.4-rc7 PCIDEV lines (kernel/trace/trace_mmiotrace.c:mmio_print_pcidev):
#   03:00.0 (busdevfn=0300) NVIDIA GK210 (10de102d), BAR0=0xf0000000, len=0x1000000
#   04:00.0 (busdevfn=0400) NVIDIA GK210 (10de102d), BAR0=0xf2000000, len=0x1000000
#   05:00.0 (busdevfn=0500) unrelated non-NVIDIA device (80861234) with a 16 MiB BAR0=0xf4000000
PCIDEV_HEADER = [
    "VERSION 20070824",
    "PCIDEV 0300 10de102d 10 f0000000 0 0 0 0 0 0 1000000 0 0 0 0 0 0 nvidia",
    "PCIDEV 0400 10de102d 11 f2000000 0 0 0 0 0 0 1000000 0 0 0 0 0 0 nvidia",
    "PCIDEV 0500 80861234 12 f4000000 0 0 0 0 0 0 1000000 0 0 0 0 0 0 other",
]

SYNTH_SMI = """\
GPU 00000000:03:00.0
    Temperature
        GPU Current Temp                  : 42 C

GPU 00000000:03:00.0
    ECC Mode
        Current                           : Enabled
        Pending                           : Enabled
    ECC Errors
        Volatile
            SRAM Correctable              : 0
            SRAM Uncorrectable            : 0
            DRAM Correctable              : 17
            DRAM Uncorrectable            : 0
        Aggregate
            DRAM Correctable              : 42
            DRAM Uncorrectable            : 0

GPU 00000000:04:00.0
    Temperature
        GPU Current Temp                  : 40 C

GPU 00000000:04:00.0
    ECC Mode
        Current                           : Enabled
        Pending                           : Enabled
    ECC Errors
        Volatile
            DRAM Correctable              : 0
            DRAM Uncorrectable            : 0
"""


class MmioTraceTests(unittest.TestCase):
    def test_pci_attributed_counter_candidates_and_filters_foreign_and_peer_traffic(self):
        trace = "\n".join([
            *PCIDEV_HEADER,
            "MAP 1.000 1 0xf0000000 0xffffc90000000000 0x1000000 0x0 100",
            "MAP 1.010 2 0xf2000000 0xffffc90002000000 0x1000000 0x0 100",
            "MAP 1.020 3 0xf4000000 0xffffc90004000000 0x1000000 0x0 100",
            "W 4 1.100 1 0xf0140100 0x1 0x0 100",
            "W 4 1.110 1 0xf0419e00 0x3 0x0 100",
            "MARK 2.000 die 0 TEMPERATURE",
            "R 4 2.010 1 0xf0020400 0x2a 0x0 101",
            "MARK 2.100 die 0 ECC",
            "R 4 2.110 1 0xf0020400 0x2a 0x0 102",
            "R 4 2.120 1 0xf0140100 0x11 0x0 102",   # die 0: 17 == DRAM Correctable
            "R 4 2.125 2 0xf2140999 0x11 0x0 999",   # peer die 1 chatter: MUST BE IGNORED
            "R 4 2.126 3 0xf4140888 0x11 0x0 999",   # unrelated 16 MiB PCI device: MUST BE IGNORED
            "R 4 2.130 1 0xf0140104 0x0 0x0 102",
            "MARK 2.200 die 0 ECC",
            "R 4 2.210 1 0xf0020400 0x2a 0x0 103",
            "R 4 2.220 1 0xf0140100 0x11 0x0 103",
            "R 4 2.230 1 0xf0140104 0x0 0x0 103",
            "MARK 3.000 die 1 TEMPERATURE",
            "R 4 3.010 2 0xf2020400 0x28 0x0 104",
            "MARK 3.100 die 1 ECC",
            "R 4 3.110 2 0xf2020400 0x28 0x0 105",
            "R 4 3.120 2 0xf2140100 0x0 0x0 105",
            "MARK 3.200 die 1 ECC",
            "R 4 3.210 2 0xf2140100 0x0 0x0 106",
            "MARK 4.000 end",
        ])
        res = mmiotrace.analyze(trace, SYNTH_SMI)
        self.assertFalse(res["proven"])
        self.assertEqual(res["init_subsystem_writes"]["PLTC"], 1)
        self.assertEqual(res["init_subsystem_writes"]["PGRAPH"], 1)

        d0 = res["dies"]["0"]
        self.assertEqual(d0["bdf"], "03:00.0")
        self.assertTrue(d0["pci_attributed"])
        self.assertEqual(d0["classification"], "counter_candidates")
        self.assertEqual(d0["ecc_exclusive_reads"], 2)
        self.assertEqual(d0["ecc_other_device_accesses"], 1)
        self.assertEqual(d0["ecc_non_bar0_accesses"], 1)
        self.assertEqual(d0["clears_on_read"], [])
        c0 = d0["candidates"][0]
        self.assertEqual(c0["offset"], "0x140100")
        self.assertEqual(c0["subsystem"], "PLTC")
        self.assertEqual(c0["init_writes"], ["0x1"])
        self.assertIn("ECC Errors / Volatile / DRAM Correctable", c0["matches_smi"])

        d1 = res["dies"]["1"]
        self.assertEqual(d1["bdf"], "04:00.0")
        self.assertEqual(d1["classification"], "addresses_only_unproven")
        self.assertFalse(d1["proven"])

    def test_subrange_bar0_mapping_and_remap_unify_by_bar0_offset(self):
        # Map 1 covers full BAR0 during init/TEMP; map 9 covers only BAR0+0x140000..+0x1000 during ECC#2.
        # Both MUST normalize 0xf0140100 to offset 0x140100 (NOT 0x100) and unify across map_ids!
        trace = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "W 4 1.1 1 0xf0140100 0x7 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0020400 0x2a 0x0 12",
            "R 4 2.4 1 0xf0140100 0x11 0x0 12",
            "UNMAP 2.5 1 0x0 12",
            "MAP 2.6 9 0xf0140000 0x200000 0x1000 0x0 12",
            "MARK 2.7 die 0 ECC",
            "R 4 2.8 9 0xf0140100 0x11 0x0 13",
            "MARK 3.0 end",
        ])
        res = mmiotrace.analyze(trace, SYNTH_SMI)
        d0 = res["dies"]["0"]
        self.assertEqual(d0["classification"], "counter_candidates")
        self.assertEqual(d0["ecc_exclusive_reads"], 1)
        c0 = d0["candidates"][0]
        self.assertEqual(c0["offset"], "0x140100")
        self.assertEqual(c0["subsystem"], "PLTC")
        self.assertEqual(c0["values_per_query"], [["0x11"], ["0x11"]])
        self.assertEqual(c0["init_writes"], ["0x7"])

    def test_interrupt_or_memory_counted_when_shared_reads_observed_in_both_phases(self):
        trace = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "W 4 1.1 1 0xf0140020 0xff 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0020400 0x2a 0x0 12",
            "MARK 3.0 end",
        ])
        res = mmiotrace.analyze(trace)
        self.assertEqual(res["dies"]["0"]["classification"], "interrupt_or_memory_counted")
        self.assertEqual(res["init_subsystem_writes"]["PLTC"], 1)

    def test_detects_read_to_clear_hazard(self):
        trace = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0140200 0x11 0x0 12",
            "MARK 2.4 die 0 ECC",
            "R 4 2.5 1 0xf0140200 0x0 0x0 13",
            "MARK 3.0 end",
        ])
        res = mmiotrace.analyze(trace, SYNTH_SMI)
        self.assertEqual(len(res["dies"]["0"]["clears_on_read"]), 1)
        self.assertEqual(res["dies"]["0"]["clears_on_read"][0]["offset"], "0x140200")

    def test_refuses_real_linux_mark_lost_events_format(self):
        linux_lost = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 0.000000 Lost 17 events.",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0140100 0x11 0x0 12",
            "MARK 3.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError) as ctx:
            mmiotrace.analyze(linux_lost)
        self.assertIn("lost events", str(ctx.exception))

    def test_refuses_missing_pcidev_and_ambiguous_multi_gpu_without_smi(self):
        no_pcidev = "\n".join([
            "VERSION 20070824",
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0020400 0x2a 0x0 12",
            "MARK 3.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError) as ctx:
            mmiotrace.analyze(no_pcidev)
        self.assertIn("PCIDEV", str(ctx.exception))

        multi_no_smi = "\n".join([
            *PCIDEV_HEADER,
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MAP 1.1 2 0xf2000000 0x200000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0020400 0x2a 0x0 12",
            "MARK 3.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError) as ctx:
            mmiotrace.analyze(multi_no_smi)
        self.assertIn("ambiguous PCI attribution", str(ctx.exception))

    def test_refuses_missing_bar0_mapping_and_uncaptured_ecc_phase(self):
        unmapped_die1 = "\n".join([
            *PCIDEV_HEADER,
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0020400 0x2a 0x0 12",
            "MARK 3.0 die 1 TEMPERATURE",
            "MARK 3.2 die 1 ECC",
            "MARK 4.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError) as ctx:
            mmiotrace.analyze(unmapped_die1, SYNTH_SMI)
        self.assertIn("no BAR0 MAP", str(ctx.exception))

        # Valid TEMPERATURE read followed by ZERO reads during ECC -> MUST refuse (not interrupt_or_memory_counted!).
        empty_ecc = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "MARK 3.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError) as ctx:
            mmiotrace.analyze(empty_ecc)
        self.assertIn("zero BAR0 reads captured during ECC", str(ctx.exception))

        # ECC #1 captured, ECC #2 uncaptured (e.g. unmapped mid-trace) -> MUST also refuse!
        empty_ecc2 = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0140100 0x11 0x0 12",
            "MARK 2.4 die 0 ECC",
            "MARK 3.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError) as ctx:
            mmiotrace.analyze(empty_ecc2)
        self.assertIn("ECC query #2", str(ctx.exception))

    def test_refuses_truncation_and_missing_phases(self):
        no_end = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 2.2 die 0 ECC",
            "R 4 2.3 1 0xf0020400 0x2a 0x0 12",
        ])
        with self.assertRaises(mmiotrace.TraceError):
            mmiotrace.analyze(no_end)

        missing_ecc = "\n".join([
            *PCIDEV_HEADER[:2],
            "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
            "MARK 2.0 die 0 TEMPERATURE",
            "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
            "MARK 3.0 end",
        ])
        with self.assertRaises(mmiotrace.TraceError):
            mmiotrace.analyze(missing_ecc)

    def test_cli_json_and_refusal(self):
        with tempfile.TemporaryDirectory(dir=Path.home() / ".cache/tmp") as td:
            mmio = Path(td) / "r470.mmio"
            smi = Path(td) / "r470.txt"
            mmio.write_text("\n".join([
                *PCIDEV_HEADER[:2],
                "MAP 1.0 1 0xf0000000 0x100000 0x1000000 0x0 10",
                "MARK 2.0 die 0 TEMPERATURE",
                "R 4 2.1 1 0xf0020400 0x2a 0x0 11",
                "MARK 2.2 die 0 ECC",
                "R 4 2.3 1 0xf0140100 0x11 0x0 12",
                "MARK 2.4 die 0 ECC",
                "R 4 2.5 1 0xf0140100 0x11 0x0 13",
                "MARK 3.0 end",
            ]) + "\n")
            smi.write_text(SYNTH_SMI)
            ok = subprocess.run(
                [sys.executable, "-IB", str(HERE / "mmiotrace.py"), "--json", str(mmio), str(smi)],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(ok.stdout)
            self.assertEqual(data["dies"]["0"]["classification"], "counter_candidates")
            self.assertEqual(data["dies"]["0"]["bdf"], "03:00.0")
            self.assertFalse(data["proven"])

            mmio.write_text("MARK 0.000000 Lost 4 events.\n")
            bad = subprocess.run(
                [sys.executable, "-IB", str(HERE / "mmiotrace.py"), str(mmio)],
                capture_output=True, text=True,
            )
            self.assertEqual(bad.returncode, 1)
            self.assertIn("refused:", bad.stderr)


if __name__ == "__main__":
    unittest.main()
