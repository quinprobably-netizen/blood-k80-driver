"""Offline unit and adverse tests for the Layer 2 pre-nouveau host evidence checker.

All scratch fixtures are created under ~/.cache/tmp (never /tmp) and cleaned up
automatically. Never reads live /sys, /proc, or GPU devices.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import checker
import fixture

HERE = Path(__file__).resolve().parent
EVAL_NOW = datetime(2026, 12, 27, 12, 5, 0, tzinfo=timezone.utc)

D0_REL = "sys/devices/pci0000:80/0000:80:02.0/0000:81:00.0/0000:82:08.0/0000:83:00.0"
D1_REL = "sys/devices/pci0000:80/0000:80:02.0/0000:81:00.0/0000:82:10.0/0000:84:00.0"
DN0_REL = "sys/devices/pci0000:80/0000:80:02.0/0000:81:00.0/0000:82:08.0"
DN1_REL = "sys/devices/pci0000:80/0000:80:02.0/0000:81:00.0/0000:82:10.0"
UP_REL = "sys/devices/pci0000:80/0000:80:02.0/0000:81:00.0"
RP_REL = "sys/devices/pci0000:80/0000:80:02.0"

EXPECTED_HUMAN_GATE_IDS = {
    "not_prod_host_and_serial_match",
    "owner_stage_approval",
    "disposable_isolated_host",
    "external_power_cutoff",
    "forced_air_cooling",
    "power_supply_eps_8pin",
    "off_host_kernel_logging",
    "r470_baseline_and_removal",
    "kernel_build_and_debug_config",
    "live_thermal_and_stop_watch",
}


def _scratch_parent() -> Path:
    base = Path.home() / ".cache" / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    return base


@contextmanager
def make_bundle(**kwargs):
    with tempfile.TemporaryDirectory(prefix="k80-preflight-test-", dir=_scratch_parent()) as td:
        root = fixture.build_clean_bundle(Path(td) / "capture", **kwargs)
        yield root


def _check(root: Path, *, now: datetime = EVAL_NOW, **kwargs) -> checker.PreflightReport:
    return checker.check_bundle(root, now_utc=now, **kwargs)


def _check_by_name(report: checker.PreflightReport, name: str) -> checker.CheckResult:
    for item in report.checks:
        if item.name == name:
            return item
    raise AssertionError(f"missing check {name!r} in {[c.name for c in report.checks]}")


class CleanFixtureAndInterfaceTests(unittest.TestCase):
    def test_missing_and_aliased_root_port_totals(self):
        with make_bundle(include_rootport_aer=False) as root:
            self.assertFalse(_check_by_name(_check(root), "aer_clean_both_paths").passed)
        with make_bundle() as root:
            port = root / RP_REL / "aer_rootport_total_err_cor"
            port.unlink()
            port.symlink_to("aer_rootport_total_err_fatal")
            self.assertFalse(_check_by_name(_check(root), "aer_clean_both_paths").passed)

    def test_conflicting_or_disabled_memory_bars(self):
        with make_bundle() as root:
            a, b = (root / rel / "resource" for rel in (D0_REL, D1_REL))
            original = a.read_text().splitlines(keepends=True)
            for index, value in ((0, b.read_text().splitlines(True)[0]),
                                 (3, "0x0000003c00000000 0x0000003c01ffffff 0x000000000014220c\n"),
                                 (1, original[1].replace("0014220c", "2014220c")),
                                 (1, original[1].replace("0014220c", "1014220c"))):
                lines = original.copy()
                lines[index] = value
                a.write_text("".join(lines))
                self.assertFalse(_check_by_name(_check(root), "pci_topology_and_gk210").passed, value)

    def test_rc7_aer_requires_the_whole_report_on_each_path(self):
        for name, total in checker.AER_FILES:
            with self.subTest(file=name), make_bundle() as root:
                path = root / D1_REL / name
                lines = path.read_text().splitlines(keepends=True)
                for damage in (total + " 0\n", "".join(lines[:-2] + lines[-1:]),
                               "".join(lines).rstrip(), "unknown 0\n" + "".join(lines)):
                    path.write_text(damage)
                    self.assertFalse(_check_by_name(_check(root), "aer_clean_both_paths").passed, damage)

    def test_committed_concrete_fixture_passes_and_never_authorizes(self):
        concrete = HERE / "fixtures" / "clean_spare"
        self.assertTrue(concrete.is_dir(), f"concrete fixture missing at {concrete}")
        rep = _check(concrete)
        self.assertTrue(rep.ok, rep.format_text())
        self.assertFalse(rep.machine_authorized)
        self.assertFalse(rep.serial_verified)
        self.assertEqual(rep.failures, ())
        self.assertEqual(rep.facts["gk210_bdfs"], ["0000:83:00.0", "0000:84:00.0"])
        self.assertEqual(rep.facts["lowest_shared_bridge"], "0000:81:00.0")
        self.assertEqual(rep.facts["shared_bridges"], ["0000:81:00.0", "0000:80:02.0"])
        self.assertEqual(len(rep.facts["aer_devices_checked"]), 6)
        self.assertEqual(rep.facts["aer_files_checked"], 18)
        self.assertEqual(rep.facts["aer_rootport_files_checked"], 3)
        self.assertTrue(rep.facts["dies_in_separate_iommu_groups"])
        self.assertTrue(rep.facts["packages_checked"])
        gate_ids = {g.id for g in rep.human_only_gates}
        self.assertEqual(gate_ids, EXPECTED_HUMAN_GATE_IDS)
        self.assertTrue(all(g.status == "human_required" for g in rep.human_only_gates))

        as_dict = rep.to_dict()
        self.assertIs(as_dict["ok"], True)
        self.assertIs(as_dict["machine_authorized"], False)
        self.assertIs(as_dict["serial_verified"], False)

    def test_amd_dma_fq_shared_group_and_optional_files_omitted(self):
        with make_bundle(
            iommu_vendor="amd",
            iommu_type="DMA-FQ",
            shared_iommu_group=True,
            include_packages=False,
            include_modprobe_d=False,
            include_reset_method=False,
        ) as root:
            # Also exercise comma-separated blacklist, quoted cmdline param, and amd_iommu=force_isolation.
            (root / "proc/cmdline").write_text(
                'root="UUID=1111-2222" amd_iommu=force_isolation modprobe.blacklist=nvidia,nouveau,pcspkr\n',
                encoding="utf-8",
            )
            rep = _check(root)
            self.assertTrue(rep.ok, rep.format_text())
            self.assertFalse(rep.facts["dies_in_separate_iommu_groups"])
            self.assertFalse(rep.facts["packages_checked"])
            self.assertEqual(rep.facts["aer_rootport_files_checked"], 3)
            self.assertTrue(any("DMA-FQ" in w for w in rep.warnings))
            self.assertTrue(any("packages.txt not present" in w for w in rep.warnings))
            self.assertTrue(any("share IOMMU group" in w for w in rep.warnings))
            r470_gate = next(g for g in rep.human_only_gates if g.id == "r470_baseline_and_removal")
            self.assertIn("NOT checked offline", r470_gate.reason)

    def test_cli_json_and_text_exit_codes(self):
        concrete = HERE / "fixtures" / "clean_spare"
        out = io.StringIO()
        err = io.StringIO()
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            sys.stdout, sys.stderr = out, err
            rc = checker.main([str(concrete), "--json", "--now", "2026-12-27T12:05:00Z"])
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err
        self.assertEqual(rc, 0, err.getvalue())
        payload = json.loads(out.getvalue())
        self.assertTrue(payload["ok"])
        self.assertIs(payload["machine_authorized"], False)
        self.assertIs(payload["serial_verified"], False)
        self.assertEqual({g["id"] for g in payload["human_only_gates"]}, EXPECTED_HUMAN_GATE_IDS)

        # Invalid CLI arguments -> exit 2.
        out, err = io.StringIO(), io.StringIO()
        try:
            sys.stdout, sys.stderr = out, err
            rc_bad_now = checker.main([str(concrete), "--now", "2026-12-27T12:05:00"])
            rc_bad_age = checker.main([str(concrete), "--max-age", "0"])
        finally:
            sys.stdout, sys.stderr = orig_out, orig_err
        self.assertEqual(rc_bad_now, 2)
        self.assertEqual(rc_bad_age, 2)

        # Failed bundle -> exit 1 and text output still lists human_only_gates.
        with make_bundle() as root:
            (root / "proc/cmdline").unlink()
            out, err = io.StringIO(), io.StringIO()
            try:
                sys.stdout, sys.stderr = out, err
                rc_fail = checker.main([str(root), "--now", "2026-12-27T12:05:00Z"])
            finally:
                sys.stdout, sys.stderr = orig_out, orig_err
        self.assertEqual(rc_fail, 1)
        self.assertIn("FAIL (fail-closed)", out.getvalue())
        self.assertIn("machine_authorized: false", out.getvalue())
        self.assertIn("not_prod_host_and_serial_match", out.getvalue())


class RootSafetyAndPathJailTests(unittest.TestCase):
    def test_refuses_live_system_roots(self):
        for live in ("/", "/sys", "/sys/bus/pci/devices", "/proc", "/dev"):
            with self.subTest(live=live):
                rep = _check(Path(live))
                self.assertFalse(rep.ok)
                self.assertFalse(_check_by_name(rep, "root_safety").passed)
                self.assertIn("live system path", _check_by_name(rep, "root_safety").detail)

    def test_refuses_symlink_as_bundle_root(self):
        with make_bundle() as root:
            link = root.parent / "link-to-capture"
            os.symlink(root, link)
            rep = _check(link)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "root_safety").passed)

    def test_rejects_absolute_symlink_escape_inside_bundle(self):
        with make_bundle() as root:
            (root / "proc/cmdline").unlink()
            os.symlink("/proc/cmdline", root / "proc/cmdline")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("absolute symlink forbidden", _check_by_name(rep, "cmdline_syntax").detail)

    def test_rejects_relative_dotdot_escape_inside_bundle(self):
        with make_bundle() as root:
            (root / "proc/cmdline").unlink()
            os.symlink("../../../../../../../../etc/hostname", root / "proc/cmdline")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("escapes capture root", _check_by_name(rep, "cmdline_syntax").detail)

    def test_rejects_symlink_loop_fifo_and_nul_bytes(self):
        with make_bundle() as root:
            (root / "proc/cmdline").unlink()
            os.symlink("loop_b", root / "proc/cmdline")
            os.symlink("cmdline", root / "proc/loop_b")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("symlink loop", _check_by_name(rep, "cmdline_syntax").detail)

        with make_bundle() as root:
            (root / "proc/cmdline").unlink()
            os.mkfifo(root / "proc/cmdline")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("regular file", _check_by_name(rep, "cmdline_syntax").detail)

        with make_bundle() as root:
            (root / "proc/cmdline").write_bytes(b"intel_iommu=on\x00modprobe.blacklist=nouveau\n")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("NUL byte", _check_by_name(rep, "cmdline_syntax").detail)

        with make_bundle() as root:
            (root / "proc/cmdline").write_bytes(b"intel_iommu=on \xff\xfe\n")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("UTF-8", _check_by_name(rep, "cmdline_syntax").detail)


class ManifestAndFreshnessAdverseTests(unittest.TestCase):
    def test_missing_and_stale_and_future_manifests(self):
        with make_bundle() as root:
            (root / "manifest.json").unlink()
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "manifest_and_freshness").passed)

        with make_bundle() as root:
            # 1 hour + 1 second old -> stale
            rep = _check(root, now=datetime(2026, 12, 27, 13, 0, 1, tzinfo=timezone.utc), max_age_seconds=3600)
            self.assertFalse(rep.ok)
            self.assertIn("stale", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle() as root:
            # Captured 120s in the future -> rejected
            rep = _check(root, now=datetime(2026, 12, 27, 11, 58, 0, tzinfo=timezone.utc), max_future_skew_seconds=60)
            self.assertFalse(rep.ok)
            self.assertIn("in the future", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle(captured_at_utc="2026-12-27T12:00:00") as root:
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("timezone", _check_by_name(rep, "manifest_and_freshness").detail)

    def test_rejects_authorization_or_serial_claims_and_duplicate_keys_and_mismatches(self):
        for bad_key, bad_val in (
            ("machine_authorized", True),
            ("serial_verified", True),
            ("card_serial", "0321215000001"),
            ("not_prod_host", True),
        ):
            with self.subTest(bad_key=bad_key), make_bundle() as root:
                m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                m[bad_key] = bad_val
                (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertIn("disallowed/unknown", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle() as root:
            raw = (root / "manifest.json").read_text(encoding="utf-8")
            dup = raw.replace('"stage": "pre-nouveau"', '"stage": "l2.2", "stage": "pre-nouveau"')
            self.assertNotEqual(dup, raw)
            (root / "manifest.json").write_text(dup, encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("duplicate JSON key", _check_by_name(rep, "manifest_and_freshness").detail)

        # Bool schema_version (True == 1 in Python) and JSON NaN constant must both be rejected.
        with make_bundle() as root:
            m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            m["schema_version"] = True
            (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("schema_version", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle() as root:
            raw = (root / "manifest.json").read_text(encoding="utf-8")
            nan_raw = raw.replace('"schema_version": 1', '"schema_version": NaN')
            self.assertNotEqual(nan_raw, raw)
            (root / "manifest.json").write_text(nan_raw, encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("JSON constant", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle() as root:
            (root / "proc/uptime").write_text("nan 10.0\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("proc/uptime", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle() as root:
            m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            m["stage"] = "l2.1"
            (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)

        with make_bundle() as root:
            (root / "proc/sys/kernel/random/boot_id").write_text(
                "00000000-1111-2222-3333-444444444444\n", encoding="utf-8"
            )
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("boot_id mismatch", _check_by_name(rep, "manifest_and_freshness").detail)

        with make_bundle() as root:
            (root / "proc/sys/kernel/osrelease").write_text("6.12.0-stock\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("kernel_release mismatch", _check_by_name(rep, "manifest_and_freshness").detail)

        for disallowed in ("prod-k80", "Prod-K80.lan", "prod-host", "build-host"):
            with self.subTest(host=disallowed), make_bundle(hostname=disallowed) as root:
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertIn("disallowed host", _check_by_name(rep, "manifest_and_freshness").detail)


class PciTopologyAdverseTests(unittest.TestCase):
    def test_wrong_gk210_count_and_extra_nvidia_device(self):
        # Only 1 GK210 (missing second die).
        with make_bundle() as root:
            shutil.rmtree(root / D1_REL)
            (root / "sys/bus/pci/devices/0000:84:00.0").unlink()
            (root / "sys/kernel/iommu_groups/42/devices/0000:84:00.0").unlink()
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("expected exactly 2 GK210", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # Extra non-K80 NVIDIA device (e.g. HDA audio 10de:0e0f).
        with make_bundle() as root:
            extra_rel = "sys/devices/pci0000:00/0000:00:1c.0/0000:05:00.1"
            fixture._add_pci_device(root, extra_rel, "0000:05:00.1", "0x10de", "0x0e0f", "0x040300")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("unexpected NVIDIA PCI device", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # Third GK210 function (count == 3).
        with make_bundle() as root:
            extra_rel = f"{DN1_REL}/0000:84:00.1"
            fixture._add_pci_device(
                root, extra_rel, "0000:84:00.1", "0x10de", "0x102d", "0x030200",
                aer=True, boot_vga="0", resource=fixture.GK210_RESOURCE_DIE1,
            )
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("found 3", _check_by_name(rep, "pci_topology_and_gk210").detail)

    def test_separate_bridges_without_shared_pcie_bridge(self):
        with make_bundle() as root:
            # Move die 1 under a separate root port 0000:80:03.0 with NO shared PCIe bridge.
            rp2_rel = "sys/devices/pci0000:80/0000:80:03.0"
            d1_new_rel = f"{rp2_rel}/0000:85:00.0"
            shutil.rmtree(root / D1_REL)
            (root / "sys/bus/pci/devices/0000:84:00.0").unlink()
            (root / "sys/kernel/iommu_groups/42/devices/0000:84:00.0").unlink()

            fixture._add_pci_device(root, rp2_rel, "0000:80:03.0", "0x8086", "0x2f08", "0x060400", aer=True, driver="pcieport")
            fixture._add_pci_device(
                root, d1_new_rel, "0000:85:00.0", "0x10de", "0x102d", "0x030200",
                aer=True, boot_vga="0", resource=fixture.GK210_RESOURCE_DIE1,
            )
            fixture._rel_symlink(root, "sys/kernel/iommu_groups/42/devices/0000:85:00.0", d1_new_rel)
            fixture._rel_symlink(root, f"{d1_new_rel}/iommu_group", "sys/kernel/iommu_groups/42")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("do not share a PCIe bridge", _check_by_name(rep, "pci_topology_and_gk210").detail)

    def test_duplicate_aliased_function_and_hidden_device_and_non_bridge_ancestor(self):
        # Two bus symlinks pointing to the same canonical GK210 directory.
        with make_bundle() as root:
            (root / "sys/bus/pci/devices/0000:84:00.0").unlink()
            fixture._rel_symlink(root, "sys/bus/pci/devices/0000:84:00.0", D0_REL)
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "pci_topology_and_gk210").passed)

        # Hidden device in sys/devices missing from sys/bus/pci/devices.
        with make_bundle() as root:
            hidden = root / "sys/devices/pci0000:00/0000:00:1c.0/0000:05:00.1"
            hidden.mkdir(parents=True)
            (hidden / "vendor").write_text("0x10de\n", encoding="utf-8")
            (hidden / "device").write_text("0x1b80\n", encoding="utf-8")
            (hidden / "class").write_text("0x030000\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("mismatch between sys/bus/pci/devices and sys/devices", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # Ancestor is not a PCI-to-PCI bridge (0x060000 host bridge instead of 0x060400).
        with make_bundle() as root:
            (root / f"{UP_REL}/class").write_text("0x060000\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("not a PCI-to-PCI bridge", _check_by_name(rep, "pci_topology_and_gk210").detail)

    def test_fallen_off_bus_wrong_class_boot_vga_uevent_and_unassigned_bar1(self):
        # Vendor 0xffff (fallen off bus).
        with make_bundle() as root:
            (root / f"{D0_REL}/vendor").write_text("0xffff\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("0xffff", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # Wrong class (VGA 0x030000 instead of 3D controller 0x030200).
        with make_bundle() as root:
            (root / f"{D0_REL}/class").write_text("0x030000\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("headless 3D controller", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # boot_vga == 1 on a GK210.
        with make_bundle() as root:
            (root / f"{D1_REL}/boot_vga").write_text("1\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("boot_vga", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # uevent PCI_SLOT_NAME mismatch.
        with make_bundle() as root:
            (root / f"{D0_REL}/uevent").write_text(
                "PCI_CLASS=30200\nPCI_ID=10DE:102D\nPCI_SLOT_NAME=0000:84:00.0\n", encoding="utf-8"
            )
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("PCI_SLOT_NAME", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # BAR 1 unassigned (Above 4G Decoding disabled in BIOS).
        with make_bundle() as root:
            (root / f"{D0_REL}/resource").write_text(
                "0x00000000fb000000 0x00000000fbffffff 0x0000000000040200\n"
                "0x0000000000000000 0x0000000000000000 0x0000000000000000\n",
                encoding="utf-8",
            )
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("BAR 1 is not assigned", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # GK210 sitting directly on root bus without any PCIe bridge.
        with make_bundle() as root:
            shutil.rmtree(root / D0_REL)
            (root / "sys/bus/pci/devices/0000:83:00.0").unlink()
            (root / "sys/kernel/iommu_groups/41/devices/0000:83:00.0").unlink()
            direct_rel = "sys/devices/pci0000:80/0000:80:09.0"
            fixture._add_pci_device(
                root, direct_rel, "0000:80:09.0", "0x10de", "0x102d", "0x030200",
                aer=True, boot_vga="0", resource=fixture.GK210_RESOURCE_DIE0,
            )
            fixture._rel_symlink(root, "sys/kernel/iommu_groups/41/devices/0000:80:09.0", direct_rel)
            fixture._rel_symlink(root, f"{direct_rel}/iommu_group", "sys/kernel/iommu_groups/41")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("no PCIe bridge ancestor", _check_by_name(rep, "pci_topology_and_gk210").detail)

        # Non-lowercase uppercase hex BDF directory under sys/devices.
        with make_bundle() as root:
            bad_bdf = root / "sys/devices/pci0000:00/0000:00:1c.0/0000:0A:00.0"
            bad_bdf.mkdir(parents=True)
            (bad_bdf / "vendor").write_text("0x8086\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("non-canonical", _check_by_name(rep, "pci_topology_and_gk210").detail)


class DriverAndModuleAndBlacklistAdverseTests(unittest.TestCase):
    def test_bound_driver_symlink_dangling_uevent_override_drivers_dir_and_drm(self):
        # Bound driver symlink on die 0.
        with make_bundle() as root:
            (root / "sys/bus/pci/drivers/vfio-pci").mkdir(parents=True)
            fixture._rel_symlink(root, f"{D0_REL}/driver", "sys/bus/pci/drivers/vfio-pci")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "driver_unbound").passed)

        # Dangling driver symlink on die 1.
        with make_bundle() as root:
            os.symlink("nonexistent_driver", root / f"{D1_REL}/driver")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "driver_unbound").passed)

        # Dropped driver symlink, but uevent still records DRIVER=nvidia.
        with make_bundle() as root:
            uev = (root / f"{D0_REL}/uevent").read_text(encoding="utf-8")
            (root / f"{D0_REL}/uevent").write_text("DRIVER=nvidia\n" + uev, encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("DRIVER='nvidia'", _check_by_name(rep, "driver_unbound").detail)

        # driver_override mutated before setup.
        with make_bundle() as root:
            (root / f"{D0_REL}/driver_override").write_text("vfio-pci\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("driver_override", _check_by_name(rep, "driver_unbound").detail)

        # Claimed under sys/bus/pci/drivers/vfio-pci/<bdf> without <dev>/driver symlink.
        with make_bundle() as root:
            (root / "sys/bus/pci/drivers/vfio-pci").mkdir(parents=True)
            fixture._rel_symlink(root, "sys/bus/pci/drivers/vfio-pci/0000:83:00.0", D0_REL)
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("sys/bus/pci/drivers/vfio-pci", _check_by_name(rep, "driver_unbound").detail)

        # DRM node attached to GK210.
        with make_bundle() as root:
            (root / "sys/class/drm/renderD128").mkdir(parents=True)
            fixture._rel_symlink(root, "sys/class/drm/renderD128/device", D0_REL)
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("renderD128", _check_by_name(rep, "driver_unbound").detail)

    def test_loaded_or_builtin_nvidia_nouveau_and_packages(self):
        for mod in ("nouveau", "nvidia", "nvidia_drm", "nvidia_modeset", "nvidia_uvm", "nvidiafb"):
            with self.subTest(proc_mod=mod), make_bundle() as root:
                (root / f"sys/module/{mod}").mkdir(parents=True)
                old = (root / "proc/modules").read_text(encoding="utf-8")
                (root / "proc/modules").write_text(f"{mod} 102400 0 - Live 0xffffffffc0900000\n" + old, encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertFalse(_check_by_name(rep, "no_nvidia_or_nouveau").passed)

        # Built-in nouveau (absent from proc/modules, present only in sys/module/nouveau).
        with make_bundle() as root:
            (root / "sys/module/nouveau").mkdir(parents=True)
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("sys/module", _check_by_name(rep, "no_nvidia_or_nouveau").detail)

        # Registered PCI driver nvidia without proc/modules line.
        with make_bundle() as root:
            (root / "sys/bus/pci/drivers/nvidia").mkdir(parents=True)
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("sys/bus/pci/drivers", _check_by_name(rep, "no_nvidia_or_nouveau").detail)

        # Transient Unloading module state.
        with make_bundle() as root:
            old = (root / "proc/modules").read_text(encoding="utf-8")
            (root / "proc/modules").write_text(old.replace("Live", "Unloading", 1), encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("transient state", _check_by_name(rep, "no_nvidia_or_nouveau").detail)

        # proc/modules inconsistent with sys/module.
        with make_bundle() as root:
            shutil.rmtree(root / "sys/module/e1000e")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("inconsistent capture", _check_by_name(rep, "no_nvidia_or_nouveau").detail)

        # NVIDIA package remaining in packages.txt, or empty packages.txt.
        for bad_pkg in (
            "nvidia-driver 470.256.02-1",
            "nvidia-tesla-470-driver 470.256.02-1",
            "libcuda1:amd64 470.256.02-1",
            "libnvidia-ml1 470.256.02",
            "firmware-nvidia-gsp 535.183",
        ):
            with self.subTest(bad_pkg=bad_pkg), make_bundle() as root:
                old = (root / "packages.txt").read_text(encoding="utf-8")
                (root / "packages.txt").write_text(old + bad_pkg + "\n", encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertIn("NVIDIA/CUDA package", _check_by_name(rep, "no_nvidia_or_nouveau").detail)

        with make_bundle() as root:
            (root / "packages.txt").write_text("# empty\n\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("no package entries", _check_by_name(rep, "no_nvidia_or_nouveau").detail)

    def test_blacklist_and_modprobe_conflicts(self):
        # Missing modprobe.blacklist=nouveau on cmdline (even with etc/modprobe.d present).
        with make_bundle() as root:
            (root / "proc/cmdline").write_text("root=/dev/sda2 ro intel_iommu=on\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "nouveau_blacklist").passed)

        # Substring trick modprobe.blacklist=nouveau_fake and wrong-case NOUVEAU.
        for bad_bl in ("modprobe.blacklist=nouveau_fake", "modprobe.blacklist=NOUVEAU"):
            with self.subTest(bad_bl=bad_bl), make_bundle() as root:
                (root / "proc/cmdline").write_text(f"root=/dev/sda2 ro intel_iommu=on {bad_bl}\n", encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertFalse(_check_by_name(rep, "nouveau_blacklist").passed)

        # module_blacklist=nouveau blocks manual L2.1 modprobe.
        with make_bundle() as root:
            (root / "proc/cmdline").write_text(
                "root=/dev/sda2 ro intel_iommu=on modprobe.blacklist=nouveau module_blacklist=nouveau\n",
                encoding="utf-8",
            )
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("module_blacklist=nouveau", _check_by_name(rep, "nouveau_blacklist").detail)

        # Disallowed nouveau.config=NvChipset=0xf1 on cmdline.
        with make_bundle() as root:
            (root / "proc/cmdline").write_text(
                "root=/dev/sda2 ro intel_iommu=on modprobe.blacklist=nouveau nouveau.config=NvChipset=0xf1\n",
                encoding="utf-8",
            )
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "nouveau_blacklist").passed)

        # Conflicting options, softdep, alias in etc/modprobe.d, and install warning.
        with make_bundle() as root:
            (root / "etc/modprobe.d/bad.conf").write_text("options nouveau config=NvGrTrapKill=0\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("sets module options", _check_by_name(rep, "nouveau_blacklist").detail)

        with make_bundle() as root:
            (root / "etc/modprobe.d/bad.conf").write_text("softdep drm pre: nouveau\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("softdep", _check_by_name(rep, "nouveau_blacklist").detail)

        with make_bundle() as root:
            (root / "etc/modprobe.d/bad.conf").write_text("alias pci:v000010DEd0000102D* nvidia\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("aliases", _check_by_name(rep, "nouveau_blacklist").detail)

        with make_bundle() as root:
            (root / "etc/modprobe.d/override.conf").write_text("install nouveau /bin/false\n", encoding="utf-8")
            rep = _check(root)
            self.assertTrue(rep.ok, rep.format_text())
            self.assertTrue(any("install override" in w for w in rep.warnings))

        # etc/modules-load.d and etc/modules explicitly loading nouveau/nvidia.
        with make_bundle() as root:
            (root / "etc/modules-load.d").mkdir(parents=True)
            (root / "etc/modules-load.d/gpu.conf").write_text("nouveau\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("auto-load", _check_by_name(rep, "nouveau_blacklist").detail)

        with make_bundle() as root:
            (root / "etc/modules").write_text("nvidia\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("auto-load", _check_by_name(rep, "nouveau_blacklist").detail)

        # Unclosed quote in proc/cmdline.
        with make_bundle() as root:
            (root / "proc/cmdline").write_text('root="unclosed intel_iommu=on modprobe.blacklist=nouveau\n', encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertFalse(_check_by_name(rep, "cmdline_syntax").passed)


class IommuAndAerAdverseTests(unittest.TestCase):
    def test_iommu_cmdline_and_group_type_and_isolation_failures(self):
        bad_cmdlines = [
            "root=/dev/sda2 ro modprobe.blacklist=nouveau",
            "root=/dev/sda2 ro intel_iommu=on iommu=pt modprobe.blacklist=nouveau",
            "root=/dev/sda2 ro intel_iommu=on iommu=force,pt modprobe.blacklist=nouveau",
            "root=/dev/sda2 ro intel_iommu=on iommu=soft modprobe.blacklist=nouveau",
            "root=/dev/sda2 ro intel_iommu=on iommu.passthrough=1 modprobe.blacklist=nouveau",
            "root=/dev/sda2 ro intel_iommu=on intel_iommu=off modprobe.blacklist=nouveau",
            "root=/dev/sda2 ro amd_iommu=off modprobe.blacklist=nouveau",
        ]
        for cmd in bad_cmdlines:
            with self.subTest(cmd=cmd), make_bundle() as root:
                (root / "proc/cmdline").write_text(cmd + "\n", encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertFalse(_check_by_name(rep, "iommu_translation").passed)

        # Kernel default passthrough -> sysfs group type is "identity" despite intel_iommu=on.
        for bad_type in ("identity", "blocked", "unmanaged", "unknown", ""):
            with self.subTest(group_type=bad_type), make_bundle() as root:
                (root / "sys/kernel/iommu_groups/42/type").write_text(bad_type + "\n", encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertFalse(_check_by_name(rep, "iommu_translation").passed)

        # Missing iommu_group symlink on die 0.
        with make_bundle() as root:
            (root / f"{D0_REL}/iommu_group").unlink()
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("missing iommu_group", _check_by_name(rep, "iommu_translation").detail)

        # Missing reverse device link inside iommu_groups/41/devices/.
        with make_bundle() as root:
            (root / "sys/kernel/iommu_groups/41/devices/0000:83:00.0").unlink()
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("missing reverse link", _check_by_name(rep, "iommu_translation").detail)

        # Stranger non-bridge device (BMC VGA 0000:05:00.0) sharing die 0's IOMMU group.
        with make_bundle() as root:
            bmc_rel = "sys/devices/pci0000:00/0000:00:1c.0/0000:05:00.0"
            (root / f"{bmc_rel}/iommu_group").unlink()
            (root / "sys/kernel/iommu_groups/10/devices/0000:05:00.0").unlink()
            fixture._rel_symlink(root, f"{bmc_rel}/iommu_group", "sys/kernel/iommu_groups/41")
            fixture._rel_symlink(root, "sys/kernel/iommu_groups/41/devices/0000:05:00.0", bmc_rel)
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("stranger device", _check_by_name(rep, "iommu_translation").detail)

        # Empty sys/class/iommu.
        with make_bundle() as root:
            shutil.rmtree(root / "sys/class/iommu/dmar0")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("sys/class/iommu is empty", _check_by_name(rep, "iommu_translation").detail)

    def test_aer_cmdline_missing_file_nonzero_counter_and_rootport_failures(self):
        # pci=noaer (standalone and comma-separated) and pcie_ports=compat.
        for bad_flag in ("pci=noaer", "pci=realloc,noaer,assign-busses", "pcie_ports=compat"):
            with self.subTest(flag=bad_flag), make_bundle() as root:
                old = (root / "proc/cmdline").read_text(encoding="utf-8").strip()
                (root / "proc/cmdline").write_text(f"{old} {bad_flag}\n", encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertFalse(_check_by_name(rep, "aer_clean_both_paths").passed)

        # Missing AER file on every single hop across both paths (dies, downstream ports, upstream switch, root port).
        for hop_rel in (D0_REL, D1_REL, DN0_REL, DN1_REL, UP_REL, RP_REL):
            with self.subTest(missing_on=hop_rel), make_bundle() as root:
                (root / f"{hop_rel}/aer_dev_fatal").unlink()
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertIn("missing AER counter file", _check_by_name(rep, "aer_clean_both_paths").detail)

        # Non-zero TOTAL_ERR on die 1 and on upstream bridge.
        for hop_rel, fname, line in (
            (D1_REL, "aer_dev_nonfatal", "TOTAL_ERR_NONFATAL 1\n"),
            (UP_REL, "aer_dev_correctable", "TOTAL_ERR_COR 2\n"),
            (RP_REL, "aer_dev_fatal", "TOTAL_ERR_FATAL 1\n"),
        ):
            with self.subTest(nonzero=(hop_rel, fname)), make_bundle() as root:
                p = root / f"{hop_rel}/{fname}"
                p.write_text(p.read_text(encoding="utf-8").replace(line.replace("1", "0").replace("2", "0"), line), encoding="utf-8")
                rep = _check(root)
                self.assertFalse(rep.ok)
                self.assertIn("non-zero AER counter", _check_by_name(rep, "aer_clean_both_paths").detail)

        # Contradictory AER file: individual counter RxErr == 1 even though TOTAL_ERR_COR == 0.
        with make_bundle() as root:
            p = root / f"{D0_REL}/aer_dev_correctable"
            p.write_text(p.read_text(encoding="utf-8").replace("RxErr 0", "RxErr 1"), encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("RxErr=1", _check_by_name(rep, "aer_clean_both_paths").detail)

        # Missing TOTAL_ERR_COR line.
        with make_bundle() as root:
            (root / f"{D0_REL}/aer_dev_correctable").write_text("RxErr 0\nBadTLP 0\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("missing TOTAL_ERR_COR", _check_by_name(rep, "aer_clean_both_paths").detail)

        # Non-zero rootport AER total.
        with make_bundle() as root:
            (root / f"{RP_REL}/aer_rootport_total_err_cor").write_text("1\n", encoding="utf-8")
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("non-zero rootport AER", _check_by_name(rep, "aer_clean_both_paths").detail)

        # Incomplete rootport AER files (1 of 3 removed).
        with make_bundle() as root:
            (root / f"{RP_REL}/aer_rootport_total_err_fatal").unlink()
            rep = _check(root)
            self.assertFalse(rep.ok)
            self.assertIn("incomplete rootport AER", _check_by_name(rep, "aer_clean_both_paths").detail)


if __name__ == "__main__":
    unittest.main()
