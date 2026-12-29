# Layer 2 Pre-Nouveau Offline Host Evidence Checker

Offline validator for a captured Linux `sys/` + `proc/` + `etc/` evidence directory from a potential isolated spare Tesla K80 host **before** `nouveau` loads ([`PATCH_SPEC.md`](../nouveau-gk210/PATCH_SPEC.md) §§3–4).

## Scope & Hard Limits

- **Offline only.** Never reads live `/sys`, `/proc`, or `/dev`, never accesses GPUs, never loads drivers, never changes services, and never contacts any host or network. Refuses `/`, `/sys`, `/proc`, `/dev` and any symlink escaping the capture root.
- **No machine authorization or serial claims.** Even when every offline check passes, `machine_authorized` and `serial_verified` are unconditionally `false`, and all 10 explicit `human_only_gates` from `PATCH_SPEC.md` §§3–4 are always reported.
- **Fail closed.** Missing, stale, future-skewed, inconsistent, non-canonical, or ambiguous evidence fails closed.

## Interface

### CLI

```sh
python3 -IB layer2/preflight/checker.py <bundle_dir> [--json] [--now ISO8601_UTC] [--max-age SECONDS] [--max-future-skew SECONDS]
```

Exit codes:
- `0`: All offline evidence checks passed (human-only gates remain mandatory).
- `1`: One or more offline evidence checks failed.
- `2`: Invalid CLI arguments.

### Python API (`layer2/preflight/checker.py`)

```python
from datetime import datetime, timezone
from checker import check_bundle

report = check_bundle(
    "layer2/preflight/fixtures/clean_spare",
    now_utc=datetime(2026, 12, 27, 12, 5, 0, tzinfo=timezone.utc),
    max_age_seconds=3600,
    max_future_skew_seconds=60,
)
# report.ok: bool (offline checks only)
# report.machine_authorized: False (always)
# report.serial_verified: False (always)
# report.checks, report.failures, report.warnings, report.facts, report.human_only_gates
# report.to_dict() / report.format_text()
```

## Expected Capture Bundle Layout

Required:
- `manifest.json`: exact schema keys `schema_version` (`1`), `stage` (`"pre-nouveau"`), `captured_at_utc` (ISO-8601 with timezone), `boot_id` (lowercase UUID), `kernel_release`, `hostname`. Extra keys (including any authorization/serial claims) and duplicate JSON keys are rejected.
- `proc/cmdline`, `proc/modules`, `proc/sys/kernel/random/boot_id`, `proc/sys/kernel/osrelease`, `proc/sys/kernel/hostname`
- `sys/devices/pciDDDD:BB/...`, `sys/bus/pci/devices/<bdf>` (relative symlinks), `sys/bus/pci/drivers/`, `sys/module/`, `sys/kernel/iommu_groups/<N>/{type,devices/<bdf>}`
- Per-GK210 (`10de:102d`): `vendor`, `device`, `class` (`0x030200`), `uevent` (matching `PCI_ID`/`PCI_SLOT_NAME`, no `DRIVER=`), `resource` (assigned BAR 0 & 64-bit BAR 1 >= 12 GiB), `iommu_group` symlink, no `driver`/`drm`, `driver_override` absent or `(null)`, `boot_vga` absent or `0`
- All six BAR rows per die, with assigned memory ranges disjoint within and across dies. Disabled or unset memory ranges fail.
- Complete `aer_dev_{correctable,nonfatal,fatal}` reports with all 57 fields at zero on each hop of both PCIe paths. Field names, order and final newlines match Linux 7.4-rc7. A lone zero total fails.
- The root port must also have all three `aer_rootport_total_err_{cor,nonfatal,fatal}` files at zero. The kernel exposes these together for a root port with AER statistics. The [guest check](../nouveau-gk210/guest.log) reads all six reports from an empty virtual PCIe root port.

Optional (strictly validated when present; surfaced as warning/human gate if absent):
- `packages.txt` (checked for remaining NVIDIA/CUDA packages)
- `etc/modprobe.d/*.conf`, `etc/modules-load.d/*.conf`, `etc/modules`
- `sys/class/drm/`, `sys/class/iommu/`, `proc/uptime`
- Per-GK210 `reset_method` (recorded for `PATCH_SPEC.md` §8 VFIO evaluation)

## Machine Checks

1. `root_safety` — rejects live system paths, root symlinks, escaping/absolute symlinks, loops, special files, NUL bytes, bad UTF-8.
2. `manifest_and_freshness` — schema, `pre-nouveau` stage, age/future skew, `boot_id`/`osrelease`/`hostname` consistency, disallowed hostnames (`prod-k80`, `prod-host`, `build-host`, plus any operator-supplied `BLOOD_K80_DISALLOWED_HOSTS`).
3. `cmdline_syntax` — single-line `/proc/cmdline` with strict quote tokenization.
4. `pci_topology_and_gk210` — `sys/bus/pci/devices` ↔ `sys/devices/pci*` parity, no non-`102d` `10de` devices, exactly 2 unique `10de:102d` headless 3D functions behind a shared PCI-to-PCI bridge (`0x0604xx`), BAR 1 assigned.
5. `driver_unbound` — no `driver` entry, no `DRIVER=` in `uevent`, no `driver_override`, no binding under `sys/bus/pci/drivers/*`, no DRM node attached to any `10de` device.
6. `no_nvidia_or_nouveau` — absent from `proc/modules`, `sys/module`, `sys/bus/pci/drivers`, consistent `proc/modules` ⊆ `sys/module`, all modules `Live`, optional `packages.txt` clean.
7. `nouveau_blacklist` — `modprobe.blacklist=nouveau` on `proc/cmdline`, no `module_blacklist=nouveau` or `nouveau.*` cmdline params, no conflicting `etc/modprobe.d`/`modules-load.d` directives.
8. `iommu_translation` — `intel_iommu=on` or `amd_iommu=on|force_isolation`, no `iommu=pt|off|soft` or `iommu.passthrough=1`, both dies in translating groups (`DMA` or `DMA-FQ`) with symmetric links and no non-bridge stranger devices.
9. `aer_clean_both_paths` — no `pci=noaer` or `pcie_ports=compat`, complete zero AER counters on every hop of both GK210 paths through shared switch and root port.

## Running Tests

```sh
bash layer2/preflight/check.sh
# or directly (uses ~/.cache/tmp for scratch fixtures):
python3 -IB -m unittest discover -s layer2/preflight -p 'test_*.py' -v
```
