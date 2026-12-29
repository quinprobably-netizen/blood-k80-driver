"""Deterministic synthetic Linux sysfs/proc capture builder for offline preflight tests.

Constructs realistic offline capture directories representing an isolated spare
Tesla K80 (dual GK210) host BEFORE nouveau loads. Uses only relative symlinks
inside the target directory and never reads live /sys, /proc, or hardware.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_CAPTURED_AT = "2026-12-27T12:00:00Z"
DEFAULT_BOOT_ID = "7f8b1c2a-94d3-4b5e-8a61-0c2d3e4f5a6b"
DEFAULT_KERNEL_RELEASE = "7.4.0-rc7-gk210"
DEFAULT_HOSTNAME = "spare-k80-host"

AER_CORRECTABLE_ZERO = (
    "RxErr 0\n"
    "BadTLP 0\n"
    "BadDLLP 0\n"
    "Rollover 0\n"
    "Timeout 0\n"
    "NonFatalErr 0\n"
    "CorrIntErr 0\n"
    "HeaderOF 0\n"
    "TOTAL_ERR_COR 0\n"
)

AER_UNCORRECTABLE_ZERO = (
    "Undefined 0\n"
    "DLP 0\n"
    "SDES 0\n"
    "TLP 0\n"
    "FCP 0\n"
    "CmpltTO 0\n"
    "CmpltAbrt 0\n"
    "UnxCmplt 0\n"
    "RxOF 0\n"
    "MalfTLP 0\n"
    "ECRC 0\n"
    "UnsupReq 0\n"
    "ACSViol 0\n"
    "UncorrIntErr 0\n"
    "BlockedTLP 0\n"
    "AtomicOpBlocked 0\n"
    "TLPBlockedErr 0\n"
    "PoisonTLPBlocked 0\n"
    "DMWrReqBlocked 0\n"
    "IDECheck 0\n"
    "MisIDETLP 0\n"
    "PCRC_CHECK 0\n"
    "TLPXlatBlocked 0\n"
)
AER_NONFATAL_ZERO = AER_UNCORRECTABLE_ZERO + "TOTAL_ERR_NONFATAL 0\n"
AER_FATAL_ZERO = AER_UNCORRECTABLE_ZERO + "TOTAL_ERR_FATAL 0\n"

# Realistic GK210 resource layout: BAR0 = 16 MiB MMIO, BAR1 = 16 GiB 64-bit VRAM, BAR3 = 32 MiB 64-bit.
GK210_RESOURCE_DIE0 = (
    "0x00000000fb000000 0x00000000fbffffff 0x0000000000040200\n"
    "0x0000003800000000 0x0000003bffffffff 0x000000000014220c\n"
    "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
    "0x0000004002000000 0x0000004003ffffff 0x000000000014220c\n"
    "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
    "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
)

GK210_RESOURCE_DIE1 = (
    "0x00000000fc000000 0x00000000fcffffff 0x0000000000040200\n"
    "0x0000003c00000000 0x0000003fffffffff 0x000000000014220c\n"
    "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
    "0x0000004000000000 0x0000004001ffffff 0x000000000014220c\n"
    "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
    "0x0000000000000000 0x0000000000000000 0x0000000000000000\n"
)

DEFAULT_MODULES = (
    "ast 94208 1 - Live 0xffffffffc0200000\n"
    "drm_kms_helper 212992 1 ast, Live 0xffffffffc01c0000\n"
    "drm 671744 3 ast,drm_kms_helper, Live 0xffffffffc0100000\n"
    "e1000e 319488 0 - Live 0xffffffffc00a0000\n"
    "nvme 61440 2 - Live 0xffffffffc0080000\n"
    "nvme_core 196608 3 nvme, Live 0xffffffffc0040000\n"
    "ext4 995328 1 - Live 0xffffffffc0001000\n"
)

DEFAULT_PACKAGES = (
    "base-files 13\n"
    "bash 5.2\n"
    "libdrm2:amd64 2.4.123\n"
    "libdrm-nouveau2:amd64 2.4.123\n"
    "linux-image-7.4.0-rc7-gk210 1\n"
    "nvme-cli 2.11\n"
    "pciutils 3.13.0\n"
    "systemd 256\n"
)


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _rel_symlink(root: Path, link_rel: str, target_rel: str) -> None:
    link_path = root / link_rel
    link_path.parent.mkdir(parents=True, exist_ok=True)
    rel_target = os.path.relpath(root / target_rel, link_path.parent)
    os.symlink(rel_target, link_path)


def _add_pci_device(
    root: Path,
    rel_dir: str,
    bdf: str,
    vendor: str,
    device: str,
    pci_class: str,
    *,
    aer: bool = False,
    rootport_aer: bool = False,
    uevent_extra: str = "",
    driver: str | None = None,
    boot_vga: str | None = None,
    resource: str | None = None,
    reset_method: str | None = None,
    driver_override: str | None = "(null)\n",
) -> None:
    _write(root, f"{rel_dir}/vendor", f"{vendor}\n")
    _write(root, f"{rel_dir}/device", f"{device}\n")
    _write(root, f"{rel_dir}/class", f"{pci_class}\n")
    cls_int = int(pci_class, 16)
    v_hex = vendor[2:].upper()
    d_hex = device[2:].upper()
    uevent = ""
    if driver is not None:
        uevent += f"DRIVER={driver}\n"
    uevent += (
        f"PCI_CLASS={cls_int:X}\n"
        f"PCI_ID={v_hex}:{d_hex}\n"
        f"PCI_SUBSYS_ID={v_hex}:0000\n"
        f"PCI_SLOT_NAME={bdf}\n"
    )
    if uevent_extra:
        uevent += uevent_extra
    _write(root, f"{rel_dir}/uevent", uevent)
    if boot_vga is not None:
        _write(root, f"{rel_dir}/boot_vga", f"{boot_vga}\n")
    if resource is not None:
        _write(root, f"{rel_dir}/resource", resource)
    if reset_method is not None:
        _write(root, f"{rel_dir}/reset_method", f"{reset_method}\n")
    if driver_override is not None:
        _write(root, f"{rel_dir}/driver_override", driver_override)
    if aer:
        _write(root, f"{rel_dir}/aer_dev_correctable", AER_CORRECTABLE_ZERO)
        _write(root, f"{rel_dir}/aer_dev_nonfatal", AER_NONFATAL_ZERO)
        _write(root, f"{rel_dir}/aer_dev_fatal", AER_FATAL_ZERO)
    if rootport_aer:
        _write(root, f"{rel_dir}/aer_rootport_total_err_cor", "0\n")
        _write(root, f"{rel_dir}/aer_rootport_total_err_nonfatal", "0\n")
        _write(root, f"{rel_dir}/aer_rootport_total_err_fatal", "0\n")
    _rel_symlink(root, f"sys/bus/pci/devices/{bdf}", rel_dir)
    if driver is not None:
        drv_dir = f"sys/bus/pci/drivers/{driver}"
        (root / drv_dir).mkdir(parents=True, exist_ok=True)
        _rel_symlink(root, f"{rel_dir}/driver", drv_dir)
        _rel_symlink(root, f"{drv_dir}/{bdf}", rel_dir)


def _bind_iommu_group(root: Path, group_id: str, group_type: str, members: list[tuple[str, str]], iommu_unit: str) -> None:
    grp_rel = f"sys/kernel/iommu_groups/{group_id}"
    _write(root, f"{grp_rel}/type", f"{group_type}\n")
    for bdf, dev_rel in members:
        _rel_symlink(root, f"{grp_rel}/devices/{bdf}", dev_rel)
        _rel_symlink(root, f"{dev_rel}/iommu_group", grp_rel)
        _rel_symlink(root, f"{dev_rel}/iommu", f"sys/class/iommu/{iommu_unit}")


def build_clean_bundle(
    dest: str | os.PathLike[str],
    *,
    captured_at_utc: str = DEFAULT_CAPTURED_AT,
    boot_id: str = DEFAULT_BOOT_ID,
    kernel_release: str = DEFAULT_KERNEL_RELEASE,
    hostname: str = DEFAULT_HOSTNAME,
    iommu_vendor: str = "intel",
    iommu_type: str = "DMA",
    shared_iommu_group: bool = False,
    include_packages: bool = True,
    include_modprobe_d: bool = True,
    include_reset_method: bool = True,
    include_rootport_aer: bool = True,
) -> Path:
    """Create a complete, clean pre-nouveau spare-K80 host capture bundle at `dest`."""
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)

    # K80 topology on bus 0000:80..84 (deliberately distinct from a typical 0000:01..04 layout):
    #   root port 0000:80:02.0 -> PLX upstream 0000:81:00.0
    #     -> PLX downstream A 0000:82:08.0 -> GK210 die 0 0000:83:00.0
    #     -> PLX downstream B 0000:82:10.0 -> GK210 die 1 0000:84:00.0
    rp_rel = "sys/devices/pci0000:80/0000:80:02.0"
    up_rel = f"{rp_rel}/0000:81:00.0"
    dn0_rel = f"{up_rel}/0000:82:08.0"
    dn1_rel = f"{up_rel}/0000:82:10.0"
    d0_rel = f"{dn0_rel}/0000:83:00.0"
    d1_rel = f"{dn1_rel}/0000:84:00.0"

    # Separate non-NVIDIA BMC VGA console on bus 0000:00 (display hangs on another vendor).
    bmc_rp_rel = "sys/devices/pci0000:00/0000:00:1c.0"
    bmc_vga_rel = f"{bmc_rp_rel}/0000:05:00.0"

    _add_pci_device(
        root, rp_rel, "0000:80:02.0", "0x8086", "0x2f04", "0x060400",
        aer=True, rootport_aer=include_rootport_aer, driver="pcieport",
    )
    _add_pci_device(
        root, up_rel, "0000:81:00.0", "0x10b5", "0x8747", "0x060400",
        aer=True, driver="pcieport",
    )
    _add_pci_device(
        root, dn0_rel, "0000:82:08.0", "0x10b5", "0x8747", "0x060400",
        aer=True, driver="pcieport",
    )
    _add_pci_device(
        root, dn1_rel, "0000:82:10.0", "0x10b5", "0x8747", "0x060400",
        aer=True, driver="pcieport",
    )
    _add_pci_device(
        root, d0_rel, "0000:83:00.0", "0x10de", "0x102d", "0x030200",
        aer=True, driver=None, boot_vga="0",
        resource=GK210_RESOURCE_DIE0,
        reset_method="bus" if include_reset_method else None,
    )
    _add_pci_device(
        root, d1_rel, "0000:84:00.0", "0x10de", "0x102d", "0x030200",
        aer=True, driver=None, boot_vga="0",
        resource=GK210_RESOURCE_DIE1,
        reset_method="bus" if include_reset_method else None,
    )

    _add_pci_device(
        root, bmc_rp_rel, "0000:00:1c.0", "0x8086", "0x8d10", "0x060400",
        aer=False, driver="pcieport",
    )
    _add_pci_device(
        root, bmc_vga_rel, "0000:05:00.0", "0x1a03", "0x2000", "0x030000",
        aer=False, driver="ast", boot_vga="1",
    )
    # Non-NVIDIA display DRM node (acceptable).
    (root / "sys/class/drm/card0").mkdir(parents=True, exist_ok=True)
    _rel_symlink(root, "sys/class/drm/card0/device", bmc_vga_rel)

    # IOMMU hardware class and groups.
    iommu_unit = "dmar0" if iommu_vendor == "intel" else "ivhd0"
    (root / f"sys/class/iommu/{iommu_unit}").mkdir(parents=True, exist_ok=True)

    _bind_iommu_group(root, "10", iommu_type, [("0000:00:1c.0", bmc_rp_rel), ("0000:05:00.0", bmc_vga_rel)], iommu_unit)
    if shared_iommu_group:
        _bind_iommu_group(
            root,
            "40",
            iommu_type,
            [
                ("0000:80:02.0", rp_rel),
                ("0000:81:00.0", up_rel),
                ("0000:82:08.0", dn0_rel),
                ("0000:82:10.0", dn1_rel),
                ("0000:83:00.0", d0_rel),
                ("0000:84:00.0", d1_rel),
            ],
            iommu_unit,
        )
    else:
        _bind_iommu_group(root, "39", iommu_type, [("0000:80:02.0", rp_rel)], iommu_unit)
        _bind_iommu_group(root, "40", iommu_type, [("0000:81:00.0", up_rel)], iommu_unit)
        _bind_iommu_group(root, "41", iommu_type, [("0000:82:08.0", dn0_rel), ("0000:83:00.0", d0_rel)], iommu_unit)
        _bind_iommu_group(root, "42", iommu_type, [("0000:82:10.0", dn1_rel), ("0000:84:00.0", d1_rel)], iommu_unit)

    # /proc and /sys/module
    iommu_flag = "intel_iommu=on" if iommu_vendor == "intel" else "amd_iommu=on"
    cmdline = (
        f"BOOT_IMAGE=/vmlinuz-{kernel_release} root=/dev/sda2 ro "
        f"{iommu_flag} modprobe.blacklist=nouveau "
        "netconsole=6666@10.0.0.2/eth0,6666@10.0.0.1/00:11:22:33:44:55\n"
    )
    _write(root, "proc/cmdline", cmdline)
    _write(root, "proc/modules", DEFAULT_MODULES)
    _write(root, "proc/uptime", "142.50 510.20\n")
    _write(root, "proc/sys/kernel/random/boot_id", f"{boot_id}\n")
    _write(root, "proc/sys/kernel/osrelease", f"{kernel_release}\n")
    _write(root, "proc/sys/kernel/hostname", f"{hostname}\n")

    for mod in ("ast", "drm_kms_helper", "drm", "e1000e", "nvme", "nvme_core", "ext4", "pcieport", "kernel"):
        (root / f"sys/module/{mod}").mkdir(parents=True, exist_ok=True)

    if include_modprobe_d:
        _write(root, "etc/modprobe.d/blacklist-nouveau.conf", "# Keep nouveau unloaded until L2.1 manual probe\nblacklist nouveau\n")

    if include_packages:
        _write(root, "packages.txt", DEFAULT_PACKAGES)

    manifest = {
        "schema_version": 1,
        "stage": "pre-nouveau",
        "captured_at_utc": captured_at_utc,
        "boot_id": boot_id,
        "kernel_release": kernel_release,
        "hostname": hostname,
    }
    _write(root, "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return root
