#!/usr/bin/env python3
"""Offline pre-nouveau host evidence checker for a spare Tesla K80 (dual GK210).

Validates a captured Linux sysfs/proc/etc evidence directory from an isolated
spare host BEFORE nouveau loads (PATCH_SPEC.md §§3-4). Never reads live /sys,
/proc, or /dev, never loads drivers, never changes services, never contacts any
host, never verifies card serials, and never authorizes machine use.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any

SCHEMA_VERSION = 1
EXPECTED_STAGE = "pre-nouveau"
DEFAULT_MAX_AGE_SECONDS = 3600
DEFAULT_MAX_FUTURE_SKEW_SECONDS = 60
MAX_FILE_BYTES = 1 * 1024 * 1024
MAX_SYMLINK_HOPS = 32

NVIDIA_VENDOR = 0x10DE
GK210_DEVICE = 0x102D
GK210_CLASS = 0x030200
PCI_BRIDGE_CLASS_MASK = 0xFFFF00
PCI_BRIDGE_CLASS_VALUE = 0x060400

IORESOURCE_MEM = 0x00000200
IORESOURCE_MEM_64 = 0x00100000
IORESOURCE_DISABLED = 0x10000000
IORESOURCE_UNSET = 0x20000000
MIN_BAR0_BYTES = 16 * 1024 * 1024
MIN_BAR1_BYTES = 12 * 1024 * 1024 * 1024  # GK210 has 12 GiB VRAM behind a 16 GiB BAR 1

DISALLOWED_HOSTNAMES = frozenset({"prod-k80", "prod-host", "build-host"})
ALLOWED_IOMMU_TYPES = frozenset({"DMA", "DMA-FQ"})
AER_FILES = (
    ("aer_dev_correctable", "TOTAL_ERR_COR"),
    ("aer_dev_nonfatal", "TOTAL_ERR_NONFATAL"),
    ("aer_dev_fatal", "TOTAL_ERR_FATAL"),
)
# Linux 7.4-rc7 drivers/pci/pcie/aer.c, aer_stats_dev_attr emits every
# named counter in bit order, including the zeroes, before the total.
AER_COR = "RxErr BadTLP BadDLLP Rollover Timeout NonFatalErr CorrIntErr HeaderOF".split()
AER_UNCOR = (
    "Undefined DLP SDES TLP FCP CmpltTO CmpltAbrt UnxCmplt RxOF MalfTLP ECRC UnsupReq "
    "ACSViol UncorrIntErr BlockedTLP AtomicOpBlocked TLPBlockedErr PoisonTLPBlocked "
    "DMWrReqBlocked IDECheck MisIDETLP PCRC_CHECK TLPXlatBlocked"
).split()
AER_ROOTPORT_FILES = (
    "aer_rootport_total_err_cor",
    "aer_rootport_total_err_nonfatal",
    "aer_rootport_total_err_fatal",
)

MANIFEST_REQUIRED_KEYS = frozenset({
    "schema_version",
    "stage",
    "captured_at_utc",
    "boot_id",
    "kernel_release",
    "hostname",
})

BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
HOST_BRIDGE_RE = re.compile(r"^pci([0-9a-f]{4}):([0-9a-f]{2})$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
HEX16_RE = re.compile(r"^0x([0-9a-f]{4})$")
HEX24_RE = re.compile(r"^0x([0-9a-f]{6})$")
UEVENT_CLASS_RE = re.compile(r"^[0-9A-Fa-f]{1,6}$")
HEX64_RE = re.compile(r"^0x([0-9a-f]{1,16})$")
HOSTNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
RELEASE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]{0,127}$")
IOMMU_GROUP_ID_RE = re.compile(r"^(0|[1-9][0-9]*)$")
AER_LINE_RE = re.compile(r"([A-Za-z0-9_]+) (0|[1-9][0-9]{0,19})")
PKG_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+_-]*$")
MODULE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")

FORBIDDEN_PACKAGE_PATTERNS = (
    re.compile(r"^nvidia([_-].*|\d.*)?$"),
    re.compile(r"^libnvidia([_-].*|\d.*)?$"),
    re.compile(r"^libcuda([_-].*|\d.*)?$"),
    re.compile(r"^cuda([_-].*|\d.*)?$"),
    re.compile(r"^xserver-xorg-video-nvidia.*$"),
    re.compile(r"^(libglx|libegl|libgles|libvulkan|libgl1)-nvidia.*$"),
    re.compile(r"^libnv(cuvid|encode|optix|fbc|rtc|blas|fft|rand|sparse|solver|jitlink).*$"),
    re.compile(r"^(dkms|kmod|opencl|firmware|glx-alternative|bumblebee|primus-vk)-nvidia.*$"),
)

LIVE_SYSTEM_PREFIXES = ("/sys", "/proc", "/dev")

# Explicit gates that offline capture evidence can NEVER prove or authorize.
HUMAN_ONLY_GATES: tuple[dict[str, str], ...] = (
    {
        "id": "not_prod_host_and_serial_match",
        "title": "Confirm host is not a production R470 host and compare card serial",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "Offline capture cannot verify physical host identity or compare the K80 serial number against a production R470 card.",
    },
    {
        "id": "owner_stage_approval",
        "title": "Explicit owner approval for this stage today",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "Offline evidence never grants stage or machine authorization; q must explicitly approve this stage today.",
    },
    {
        "id": "disposable_isolated_host",
        "title": "Isolated disposable host with no needed services or shares",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "Confirm no needed services, no important mounted shares, and a root filesystem that can be written off.",
    },
    {
        "id": "external_power_cutoff",
        "title": "External power cutoff in reach",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "A hung PCIe bus ignores reboot; confirm a switched socket or physical power button is ready.",
    },
    {
        "id": "forced_air_cooling",
        "title": "Forced air cooling through the passive K80 before power",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "The K80 has no fan and nouveau will not control airflow; verify cooling physically before power.",
    },
    {
        "id": "power_supply_eps_8pin",
        "title": "8-pin CPU (EPS) 300 W power lead, not PCIe lead",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "Physical power cabling cannot be verified from sysfs/proc.",
    },
    {
        "id": "off_host_kernel_logging",
        "title": "Off-host netconsole or serial log verified end-to-end",
        "spec_ref": "PATCH_SPEC.md §3",
        "reason": "Confirm `echo test > /dev/kmsg` arrives on the receiving machine before loading nouveau.",
    },
    {
        "id": "r470_baseline_and_removal",
        "title": "Prior R470 baseline/ECC notes (if run), package removal, and cold power-off",
        "spec_ref": "PATCH_SPEC.md §4.2",
        "reason": "Confirm R470 packages/DKMS/initramfs remnants are removed and the host cold-booted before L2.1.",
    },
    {
        "id": "kernel_build_and_debug_config",
        "title": "Patched Linux 7.4-rc7 kernel config (nouveau=m, PCIEAER, NETCONSOLE, lockdep, KASAN, hung task)",
        "spec_ref": "PATCH_SPEC.md §4.1",
        "reason": "Kernel Kconfig debug/safety flags and the gk210-bringup patch are not proved by this sysfs/proc capture.",
    },
    {
        "id": "live_thermal_and_stop_watch",
        "title": "Live stop-condition monitoring during L2.1 load",
        "spec_ref": "PATCH_SPEC.md §3, §4.3",
        "reason": "Human/off-host monitoring must enforce < 75 C, readable sensors, and immediate power-off on AER/IOMMU/WARN/BUG/0xffffffff.",
    },
)


class EvidenceError(Exception):
    """Fail-closed error for missing, malformed, ambiguous, or escaped evidence."""


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class HumanGate:
    id: str
    title: str
    spec_ref: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "spec_ref": self.spec_ref,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PreflightReport:
    ok: bool
    machine_authorized: bool
    serial_verified: bool
    evidence_root: str
    evaluated_at_utc: str
    checks: tuple[CheckResult, ...]
    failures: tuple[str, ...]
    warnings: tuple[str, ...]
    facts: dict[str, Any]
    human_only_gates: tuple[HumanGate, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "machine_authorized": False,
            "serial_verified": False,
            "evidence_root": self.evidence_root,
            "evaluated_at_utc": self.evaluated_at_utc,
            "checks": [c.to_dict() for c in self.checks],
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "facts": self.facts,
            "human_only_gates": [g.to_dict() for g in self.human_only_gates],
        }

    def format_text(self) -> str:
        status = "PASS (offline evidence only; NOT machine-authorized)" if self.ok else "FAIL (fail-closed)"
        lines = [
            f"status: {status}",
            f"machine_authorized: false",
            f"serial_verified: false",
            f"evidence_root: {self.evidence_root}",
            f"evaluated_at_utc: {self.evaluated_at_utc}",
            "",
            "checks:",
        ]
        for c in self.checks:
            tag = "PASS" if c.passed else "FAIL"
            lines.append(f"  [{tag}] {c.name}: {c.detail}")
        if self.warnings:
            lines.append("")
            lines.append("warnings:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        lines.append("")
        lines.append("human_only_gates (all required; never cleared offline):")
        for g in self.human_only_gates:
            lines.append(f"  [HUMAN] {g.id} ({g.spec_ref}): {g.title} — {g.reason}")
        return "\n".join(lines) + "\n"


def _is_forbidden_live_path(path_str: str) -> bool:
    norm = os.path.normpath(path_str)
    if norm == "/":
        return True
    for prefix in LIVE_SYSTEM_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "/"):
            return True
    return False


def _is_forbidden_module(name: str) -> bool:
    norm = name.strip().lower().replace("-", "_")
    return (
        norm == "nouveau"
        or norm.startswith("nouveau_")
        or norm == "nvidia"
        or norm.startswith("nvidia_")
        or norm in ("nvidiafb", "rivafb", "nvkm")
    )


def _is_forbidden_package(pkg: str) -> bool:
    base = pkg.strip().lower().split(":", 1)[0]
    return any(pat.match(base) for pat in FORBIDDEN_PACKAGE_PATTERNS)


def _load_strict_json(raw: str, label: str) -> Any:
    def no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise EvidenceError(f"{label} contains duplicate JSON key {k!r}")
            out[k] = v
        return out

    def no_const(tok: str) -> Any:
        raise EvidenceError(f"{label} contains non-standard JSON constant {tok!r}")

    try:
        return json.loads(raw, object_pairs_hook=no_dups, parse_constant=no_const)
    except json.JSONDecodeError as exc:
        raise EvidenceError(f"{label} is invalid JSON: {exc}") from exc


def _parse_iso_utc(raw: str, label: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise EvidenceError(f"{label} must be a non-empty ISO-8601 UTC string")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise EvidenceError(f"{label} is not valid ISO-8601: {raw!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise EvidenceError(f"{label} must include an explicit timezone offset: {raw!r}")
    return dt.astimezone(timezone.utc)


def _tokenize_cmdline(cmdline: str) -> list[str]:
    """Tokenize Linux /proc/cmdline respecting double quotes; fail on unclosed quotes."""
    tokens: list[str] = []
    buf: list[str] = []
    in_quote = False
    i = 0
    n = len(cmdline)
    while i < n:
        ch = cmdline[i]
        if in_quote:
            if ch == '"':
                in_quote = False
            else:
                buf.append(ch)
        else:
            if ch == '"':
                in_quote = True
            elif ch.isspace():
                if buf:
                    tokens.append("".join(buf))
                    buf.clear()
            else:
                buf.append(ch)
        i += 1
    if in_quote:
        raise EvidenceError("proc/cmdline has an unclosed double quote")
    if buf:
        tokens.append("".join(buf))
    return tokens


class EvidenceRoot:
    """Strict read-only jailed reader for an offline captured host evidence directory.

    Rejects live system paths (/sys, /proc, /dev, /), absolute symlinks, '..'
    escapes, symlink loops, special files (FIFOs/devices/sockets), oversized
    files, NUL bytes, and invalid UTF-8.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        raw_str = os.fspath(root)
        if not raw_str or "\x00" in raw_str:
            raise EvidenceError("evidence root path is empty or contains NUL")
        if _is_forbidden_live_path(os.path.abspath(raw_str)):
            raise EvidenceError(f"refused live system path as evidence root: {raw_str}")
        try:
            lst = os.lstat(raw_str)
        except OSError as exc:
            raise EvidenceError(f"cannot stat evidence root {raw_str}: {exc.strerror or exc}") from exc
        if stat.S_ISLNK(lst.st_mode):
            raise EvidenceError(f"evidence root must be a real directory, not a symlink: {raw_str}")
        if not stat.S_ISDIR(lst.st_mode):
            raise EvidenceError(f"evidence root is not a directory: {raw_str}")
        real = os.path.realpath(raw_str)
        if _is_forbidden_live_path(real):
            raise EvidenceError(f"evidence root resolves to live system path: {real}")
        self.root = real

    def _split_rel(self, rel_path: str) -> list[str]:
        if not isinstance(rel_path, str) or "\x00" in rel_path:
            raise EvidenceError("invalid relative path")
        if rel_path.startswith("/"):
            raise EvidenceError(f"absolute path forbidden inside capture: {rel_path}")
        return [part for part in rel_path.split("/") if part and part != "."]

    def _resolve_parts(self, parts: list[str], *, follow_final: bool) -> tuple[str, str]:
        """Resolve relative components strictly inside self.root without escaping."""
        cur_parts: list[str] = []
        queue = list(parts)
        hops = 0
        while queue:
            comp = queue.pop(0)
            if comp == "." or comp == "":
                continue
            if comp == "..":
                if not cur_parts:
                    raise EvidenceError(f"path escapes capture root via '..': {'/'.join(parts)}")
                cur_parts.pop()
                continue
            cur_parts.append(comp)
            abs_path = os.path.join(self.root, *cur_parts)
            try:
                st = os.lstat(abs_path)
            except FileNotFoundError as exc:
                raise FileNotFoundError(errno.ENOENT, "missing in capture", "/".join(cur_parts)) from exc
            except OSError as exc:
                raise EvidenceError(f"lstat failed on {'/'.join(cur_parts)}: {exc.strerror or exc}") from exc

            is_last = not queue
            if stat.S_ISLNK(st.st_mode) and (follow_final or not is_last):
                hops += 1
                if hops > MAX_SYMLINK_HOPS:
                    raise EvidenceError(f"symlink loop or excessive depth at {'/'.join(cur_parts)}")
                target = os.readlink(abs_path)
                if not target or "\x00" in target:
                    raise EvidenceError(f"invalid symlink target at {'/'.join(cur_parts)}")
                if target.startswith("/"):
                    raise EvidenceError(
                        f"absolute symlink forbidden inside capture at {'/'.join(cur_parts)} -> {target}"
                    )
                # Pop the symlink name itself and prepend its relative target components.
                cur_parts.pop()
                target_parts = [p for p in target.split("/") if p and p != "."]
                queue = target_parts + queue

        rel_norm = "/".join(cur_parts)
        abs_norm = os.path.join(self.root, *cur_parts) if cur_parts else self.root
        return rel_norm, abs_norm

    def resolve(self, rel_path: str, *, follow_final: bool = True) -> str:
        rel_norm, _ = self._resolve_parts(self._split_rel(rel_path), follow_final=follow_final)
        return rel_norm

    def lexists(self, rel_path: str) -> bool:
        try:
            self._resolve_parts(self._split_rel(rel_path), follow_final=False)
            return True
        except FileNotFoundError:
            return False

    def is_symlink(self, rel_path: str) -> bool:
        try:
            _, abs_path = self._resolve_parts(self._split_rel(rel_path), follow_final=False)
        except FileNotFoundError:
            return False
        return stat.S_ISLNK(os.lstat(abs_path).st_mode)

    def is_dir(self, rel_path: str, *, follow_final: bool = True) -> bool:
        try:
            _, abs_path = self._resolve_parts(self._split_rel(rel_path), follow_final=follow_final)
        except FileNotFoundError:
            return False
        return stat.S_ISDIR(os.lstat(abs_path).st_mode)

    def listdir(self, rel_path: str, *, follow_final: bool = True) -> list[str]:
        rel_norm, abs_path = self._resolve_parts(self._split_rel(rel_path), follow_final=follow_final)
        st = os.lstat(abs_path)
        if not stat.S_ISDIR(st.st_mode):
            raise EvidenceError(f"expected directory at {rel_norm}")
        return sorted(os.listdir(abs_path))

    def read_text(self, rel_path: str, *, max_bytes: int = MAX_FILE_BYTES) -> str:
        rel_norm, abs_path = self._resolve_parts(self._split_rel(rel_path), follow_final=True)
        st = os.lstat(abs_path)
        if not stat.S_ISREG(st.st_mode):
            raise EvidenceError(f"expected regular file at {rel_norm}")
        if st.st_size > max_bytes:
            raise EvidenceError(f"file exceeds size cap ({st.st_size} > {max_bytes}): {rel_norm}")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(abs_path, flags)
        except OSError as exc:
            raise EvidenceError(f"cannot open {rel_norm}: {exc.strerror or exc}") from exc
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode):
                raise EvidenceError(f"expected regular file at {rel_norm}")
            if fst.st_size > max_bytes:
                raise EvidenceError(f"file exceeds size cap ({fst.st_size} > {max_bytes}): {rel_norm}")
            chunks: list[bytes] = []
            total = 0
            while True:
                data = os.read(fd, 65536)
                if not data:
                    break
                total += len(data)
                if total > max_bytes:
                    raise EvidenceError(f"file exceeded size cap while reading: {rel_norm}")
                chunks.append(data)
        finally:
            os.close(fd)
        raw = b"".join(chunks)
        if b"\x00" in raw:
            raise EvidenceError(f"NUL byte in text evidence file: {rel_norm}")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise EvidenceError(f"invalid UTF-8 in {rel_norm}: {exc}") from exc


def _parse_hex16(text: str, label: str) -> int:
    m = HEX16_RE.match(text.strip())
    if not m:
        raise EvidenceError(f"invalid 16-bit hex value in {label}: {text.strip()!r}")
    val = int(m.group(1), 16)
    if val == 0xFFFF:
        raise EvidenceError(f"all-ones 0xffff read in {label} (device lost/unreadable)")
    return val


def _parse_hex24(text: str, label: str) -> int:
    m = HEX24_RE.match(text.strip())
    if not m:
        raise EvidenceError(f"invalid 24-bit hex class in {label}: {text.strip()!r}")
    val = int(m.group(1), 16)
    if val == 0xFFFFFF:
        raise EvidenceError(f"all-ones 0xffffff read in {label}")
    return val


def _parse_uevent(text: str, label: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if "=" not in line:
            raise EvidenceError(f"malformed uevent line in {label}: {line!r}")
        key, value = line.split("=", 1)
        if not key or key in result:
            raise EvidenceError(f"invalid or duplicate uevent key {key!r} in {label}")
        result[key] = value
    if not result:
        raise EvidenceError(f"empty uevent file: {label}")
    return result


def _parse_gk210_bars(text: str, label: str, ranges: list[tuple[int, int, str]]) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        raise EvidenceError(f"{label} has fewer than 2 BAR entries ({len(lines)})")
    parsed: list[tuple[int, int, int]] = []
    for idx, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 3:
            raise EvidenceError(f"{label} line {idx} malformed: {line!r}")
        vals: list[int] = []
        for tok in parts:
            m = HEX64_RE.match(tok.lower())
            if not m:
                raise EvidenceError(f"{label} line {idx} non-hex token: {tok!r}")
            vals.append(int(m.group(1), 16))
        parsed.append((vals[0], vals[1], vals[2]))

    b0_start, b0_end, b0_flags = parsed[0]
    if b0_start == 0 or b0_end <= b0_start or not (b0_flags & IORESOURCE_MEM):
        raise EvidenceError(f"{label} BAR 0 is not an assigned memory resource")
    b0_size = b0_end - b0_start + 1
    if b0_size < MIN_BAR0_BYTES:
        raise EvidenceError(f"{label} BAR 0 too small ({b0_size} bytes)")

    b1_start, b1_end, b1_flags = parsed[1]
    if b1_start == 0 or b1_end <= b1_start or not (b1_flags & IORESOURCE_MEM):
        raise EvidenceError(f"{label} BAR 1 is not assigned (Above 4G decoding missing?)")
    if not (b1_flags & IORESOURCE_MEM_64):
        raise EvidenceError(f"{label} BAR 1 is not marked 64-bit memory (flags=0x{b1_flags:x})")
    b1_size = b1_end - b1_start + 1
    if b1_size < MIN_BAR1_BYTES:
        raise EvidenceError(f"{label} BAR 1 size too small ({b1_size} bytes; expected >= 12 GiB)")
    if len(parsed) < 6:
        raise EvidenceError(f"{label} has an incomplete PCI BAR table")
    # The first six resource entries are PCI BARs. Compare all assigned
    # memory regions of both dies, excluding I/O ports and bridge windows.
    for i, (start, end, flags) in enumerate(parsed[:6]):
        if not (flags & IORESOURCE_MEM):
            continue
        name = f"{label} BAR {i}"
        if not start or end < start or flags & (IORESOURCE_DISABLED | IORESOURCE_UNSET):
            raise EvidenceError(f"{name} is disabled or unassigned")
        for low, high, prior in ranges:
            if start <= high and low <= end:
                raise EvidenceError(f"{name} overlaps {prior}")
        ranges.append((start, end, name))
    return {"bar0_bytes": b0_size, "bar1_bytes": b1_size, "bar1_start": f"0x{b1_start:x}"}


def _parse_aer_file(text: str, expected_total_key: str, label: str) -> int:
    seen = []
    if not text.endswith("\n"):
        raise EvidenceError(f"empty or truncated AER file: {label}")
    for line in text[:-1].split("\n"):
        m = AER_LINE_RE.fullmatch(line)
        if not m:
            raise EvidenceError(f"malformed AER line in {label}: {line!r}")
        key, val_str = m.group(1), m.group(2)
        if key in seen:
            raise EvidenceError(f"duplicate AER key {key!r} in {label}")
        val = int(val_str, 10)
        if val != 0:
            raise EvidenceError(f"non-zero AER counter in {label}: {key}={val}")
        seen.append(key)
    if expected_total_key not in seen:
        raise EvidenceError(f"missing {expected_total_key} in {label}")
    names = AER_COR if expected_total_key == "TOTAL_ERR_COR" else AER_UNCOR
    if seen != [*names, expected_total_key]:
        raise EvidenceError(f"incomplete or unexpected Linux 7.4-rc7 AER counters in {label}")
    return len(seen)


def _walk_sys_devices_pci(ev: EvidenceRoot) -> dict[str, str]:
    """Find every PCI device directory under sys/devices/pciDDDD:BB."""
    if not ev.is_dir("sys/devices", follow_final=False):
        raise EvidenceError("missing sys/devices directory")
    found: dict[str, str] = {}
    root_entries = ev.listdir("sys/devices", follow_final=False)
    pci_roots = [name for name in root_entries if name.startswith("pci")]
    if not pci_roots:
        raise EvidenceError("no sys/devices/pciDDDD:BB host bridge roots found")

    for root_name in pci_roots:
        if not HOST_BRIDGE_RE.match(root_name):
            raise EvidenceError(f"malformed PCI host bridge directory name: sys/devices/{root_name}")
        root_rel = f"sys/devices/{root_name}"
        if ev.is_symlink(root_rel) or not ev.is_dir(root_rel, follow_final=False):
            raise EvidenceError(f"PCI host bridge root is not a real directory: {root_rel}")

        # Iterative BFS over real subdirectories under pciDDDD:BB.
        stack = [root_rel]
        while stack:
            cur = stack.pop()
            for child in ev.listdir(cur, follow_final=False):
                child_rel = f"{cur}/{child}"
                if ev.is_symlink(child_rel) or not ev.is_dir(child_rel, follow_final=False):
                    continue
                is_bdf = bool(BDF_RE.match(child))
                has_vendor = ev.lexists(f"{child_rel}/vendor")
                if has_vendor and not is_bdf:
                    raise EvidenceError(f"non-canonical PCI device directory name with vendor file: {child_rel}")
                if is_bdf:
                    if not has_vendor:
                        raise EvidenceError(f"PCI device directory missing vendor file: {child_rel}")
                    if child in found:
                        raise EvidenceError(f"duplicate PCI BDF {child} under sys/devices ({found[child]} and {child_rel})")
                    found[child] = child_rel
                    stack.append(child_rel)
                elif re.match(r"^[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7]$", child):
                    raise EvidenceError(f"non-lowercase/non-canonical PCI BDF directory: {child_rel}")
    return found


def _build_human_gates(packages_checked: bool) -> tuple[HumanGate, ...]:
    gates: list[HumanGate] = []
    for item in HUMAN_ONLY_GATES:
        reason = item["reason"]
        if item["id"] == "r470_baseline_and_removal":
            if packages_checked:
                reason += " (Captured packages.txt was clean, but live host package/DKMS/initramfs state and cold power-off still require human confirmation.)"
            else:
                reason += " (No packages.txt was present in capture; installed userspace NVIDIA packages were NOT checked offline.)"
        gates.append(
            HumanGate(
                id=item["id"],
                title=item["title"],
                spec_ref=item["spec_ref"],
                status="human_required",
                reason=reason,
            )
        )
    return tuple(gates)


def check_bundle(
    root: str | os.PathLike[str],
    *,
    now_utc: datetime | None = None,
    max_age_seconds: int = DEFAULT_MAX_AGE_SECONDS,
    max_future_skew_seconds: int = DEFAULT_MAX_FUTURE_SKEW_SECONDS,
) -> PreflightReport:
    """Validate an offline pre-nouveau host evidence capture bundle."""
    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be a positive integer")
    if (
        isinstance(max_future_skew_seconds, bool)
        or not isinstance(max_future_skew_seconds, int)
        or max_future_skew_seconds < 0
    ):
        raise ValueError("max_future_skew_seconds must be a non-negative integer")
    if now_utc is None:
        eval_now = datetime.now(timezone.utc)
    else:
        if now_utc.tzinfo is None or now_utc.utcoffset() is None:
            raise ValueError("now_utc must be timezone-aware")
        eval_now = now_utc.astimezone(timezone.utc)

    eval_now_str = eval_now.isoformat().replace("+00:00", "Z")
    checks: list[CheckResult] = []
    warnings: list[str] = []
    facts: dict[str, Any] = {}
    packages_checked = False

    def record(name: str, passed: bool, detail: str, evidence: dict[str, Any] | None = None) -> bool:
        checks.append(CheckResult(name=name, passed=passed, detail=detail, evidence=evidence or {}))
        return passed

    # 1. Root safety & jailed reader initialization
    try:
        ev = EvidenceRoot(root)
        record("root_safety", True, "capture root is an offline non-system directory", {"root": ev.root})
    except EvidenceError as exc:
        record("root_safety", False, str(exc))
        gates = _build_human_gates(packages_checked=False)
        return PreflightReport(
            ok=False,
            machine_authorized=False,
            serial_verified=False,
            evidence_root=os.fspath(root),
            evaluated_at_utc=eval_now_str,
            checks=tuple(checks),
            failures=tuple(f"{c.name}: {c.detail}" for c in checks if not c.passed),
            warnings=tuple(warnings),
            facts=facts,
            human_only_gates=gates,
        )

    # 2. Manifest, freshness, boot/release/hostname provenance
    try:
        raw_manifest = ev.read_text("manifest.json")
        manifest = _load_strict_json(raw_manifest, "manifest.json")
        if not isinstance(manifest, dict):
            raise EvidenceError("manifest.json must be a JSON object")
        keys = set(manifest.keys())
        missing_keys = sorted(MANIFEST_REQUIRED_KEYS - keys)
        extra_keys = sorted(keys - MANIFEST_REQUIRED_KEYS)
        if missing_keys:
            raise EvidenceError(f"manifest.json missing required keys: {missing_keys}")
        if extra_keys:
            raise EvidenceError(f"manifest.json contains disallowed/unknown keys: {extra_keys}")

        sv = manifest["schema_version"]
        if isinstance(sv, bool) or sv != SCHEMA_VERSION:
            raise EvidenceError(f"manifest.json schema_version={sv!r}, expected {SCHEMA_VERSION}")

        stage = manifest["stage"]
        if stage != EXPECTED_STAGE:
            raise EvidenceError(f"manifest.json stage={stage!r}, expected {EXPECTED_STAGE!r}")

        captured_at = _parse_iso_utc(manifest["captured_at_utc"], "manifest.json captured_at_utc")
        age_seconds = (eval_now - captured_at).total_seconds()
        if age_seconds < -max_future_skew_seconds:
            raise EvidenceError(
                f"capture timestamp is {-age_seconds:.1f}s in the future (limit {max_future_skew_seconds}s)"
            )
        if age_seconds > max_age_seconds:
            raise EvidenceError(
                f"capture evidence is stale ({age_seconds:.1f}s old > max {max_age_seconds}s)"
            )

        manifest_boot_id = manifest["boot_id"]
        if not isinstance(manifest_boot_id, str) or not UUID_RE.match(manifest_boot_id):
            raise EvidenceError(f"manifest.json boot_id is not a lowercase UUID: {manifest_boot_id!r}")
        proc_boot_id = ev.read_text("proc/sys/kernel/random/boot_id").strip()
        if not UUID_RE.match(proc_boot_id):
            raise EvidenceError(f"proc/sys/kernel/random/boot_id is not a lowercase UUID: {proc_boot_id!r}")
        if proc_boot_id != manifest_boot_id:
            raise EvidenceError(
                f"boot_id mismatch between manifest.json ({manifest_boot_id}) and proc ({proc_boot_id})"
            )

        manifest_release = manifest["kernel_release"]
        if not isinstance(manifest_release, str) or not RELEASE_RE.match(manifest_release):
            raise EvidenceError(f"invalid manifest.json kernel_release: {manifest_release!r}")
        proc_release = ev.read_text("proc/sys/kernel/osrelease").strip()
        if proc_release != manifest_release:
            raise EvidenceError(
                f"kernel_release mismatch between manifest.json ({manifest_release!r}) and proc ({proc_release!r})"
            )

        manifest_host = manifest["hostname"]
        if not isinstance(manifest_host, str) or not HOSTNAME_RE.match(manifest_host):
            raise EvidenceError(f"invalid manifest.json hostname: {manifest_host!r}")
        proc_host = ev.read_text("proc/sys/kernel/hostname").strip()
        if proc_host != manifest_host:
            raise EvidenceError(
                f"hostname mismatch between manifest.json ({manifest_host!r}) and proc ({proc_host!r})"
            )
        first_label = proc_host.lower().split(".", 1)[0]
        extra_disallowed = {h.strip().lower().split(".")[0] for h in os.environ.get("BLOOD_K80_DISALLOWED_HOSTS", "").split(",") if h.strip()}
        if first_label in (DISALLOWED_HOSTNAMES | extra_disallowed):
            raise EvidenceError(
                f"hostname {proc_host!r} matches disallowed host ({first_label}); never run on a production or build host"
            )

        if ev.lexists("proc/uptime"):
            up_parts = ev.read_text("proc/uptime").strip().split()
            if len(up_parts) != 2:
                raise EvidenceError("proc/uptime must have two numeric fields")
            try:
                up_vals = [float(x) for x in up_parts]
            except ValueError as exc:
                raise EvidenceError("proc/uptime contains non-numeric values") from exc
            if any(not math.isfinite(v) or v < 0.0 for v in up_vals):
                raise EvidenceError("proc/uptime contains negative or non-finite values")
            facts["uptime_seconds"] = up_vals[0]

        facts.update({
            "captured_at_utc": captured_at.isoformat().replace("+00:00", "Z"),
            "age_seconds": round(age_seconds, 3),
            "boot_id": proc_boot_id,
            "kernel_release": proc_release,
            "hostname": proc_host,
        })
        record(
            "manifest_and_freshness",
            True,
            f"fresh pre-nouveau capture ({age_seconds:.1f}s old), boot_id/osrelease/hostname consistent",
            {"boot_id": proc_boot_id, "kernel_release": proc_release, "hostname": proc_host},
        )
    except (EvidenceError, FileNotFoundError) as exc:
        record("manifest_and_freshness", False, str(exc))

    # 3. Kernel cmdline parsing (blacklist, IOMMU flags, AER flags)
    cmdline_tokens: list[str] = []
    try:
        raw_cmdline = ev.read_text("proc/cmdline")
        lines = raw_cmdline.splitlines()
        if len(lines) != 1 or not lines[0].strip():
            raise EvidenceError("proc/cmdline must be a single non-empty line")
        cmdline_tokens = _tokenize_cmdline(lines[0])
        if not cmdline_tokens:
            raise EvidenceError("proc/cmdline contains no tokens")
        facts["cmdline_token_count"] = len(cmdline_tokens)
    except (EvidenceError, FileNotFoundError) as exc:
        record("cmdline_syntax", False, str(exc))
    else:
        record("cmdline_syntax", True, f"parsed {len(cmdline_tokens)} kernel cmdline tokens")

    # 4. PCI topology: exactly 2 GK210 (10de:102d), unique functions, shared PCIe bridge, BAR 1 assigned
    pci_devices: dict[str, dict[str, Any]] = {}
    gk210_bdfs: list[str] = []
    aer_paths: dict[str, list[str]] = {}
    pci_table_complete = False
    aer_paths_complete = False
    try:
        tree_devices = _walk_sys_devices_pci(ev)
        if not ev.is_dir("sys/bus/pci/devices", follow_final=False):
            raise EvidenceError("missing sys/bus/pci/devices directory")
        bus_entries = ev.listdir("sys/bus/pci/devices", follow_final=False)
        if not bus_entries:
            raise EvidenceError("sys/bus/pci/devices is empty")

        bus_map: dict[str, str] = {}
        seen_targets: dict[str, str] = {}
        for entry in bus_entries:
            if not BDF_RE.match(entry):
                raise EvidenceError(f"non-canonical BDF entry in sys/bus/pci/devices: {entry!r}")
            link_rel = f"sys/bus/pci/devices/{entry}"
            if not ev.is_symlink(link_rel):
                raise EvidenceError(f"sys/bus/pci/devices/{entry} must be a symlink into sys/devices")
            target_rel = ev.resolve(link_rel, follow_final=True)
            if not ev.is_dir(target_rel, follow_final=False):
                raise EvidenceError(f"sys/bus/pci/devices/{entry} does not resolve to a directory")
            if not target_rel.startswith("sys/devices/pci"):
                raise EvidenceError(f"sys/bus/pci/devices/{entry} resolves outside sys/devices/pci*: {target_rel}")
            if target_rel.rsplit("/", 1)[-1] != entry:
                raise EvidenceError(
                    f"BDF name mismatch: sys/bus/pci/devices/{entry} points to {target_rel}"
                )
            if target_rel in seen_targets:
                raise EvidenceError(
                    f"duplicate PCI device alias: {entry} and {seen_targets[target_rel]} both point to {target_rel}"
                )
            seen_targets[target_rel] = entry
            bus_map[entry] = target_rel

        if set(bus_map.keys()) != set(tree_devices.keys()):
            only_bus = sorted(set(bus_map) - set(tree_devices))
            only_tree = sorted(set(tree_devices) - set(bus_map))
            raise EvidenceError(
                f"mismatch between sys/bus/pci/devices and sys/devices/pci*: only_bus={only_bus}, only_tree={only_tree}"
            )
        for bdf, target_rel in bus_map.items():
            if tree_devices[bdf] != target_rel:
                raise EvidenceError(
                    f"sys/bus/pci/devices/{bdf} ({target_rel}) disagrees with sys/devices ({tree_devices[bdf]})"
                )

        nvidia_bdfs: list[str] = []
        for bdf in sorted(bus_map):
            dev_rel = bus_map[bdf]
            vendor = _parse_hex16(ev.read_text(f"{dev_rel}/vendor"), f"{dev_rel}/vendor")
            device = _parse_hex16(ev.read_text(f"{dev_rel}/device"), f"{dev_rel}/device")
            pci_class = _parse_hex24(ev.read_text(f"{dev_rel}/class"), f"{dev_rel}/class")
            pci_devices[bdf] = {
                "bdf": bdf,
                "rel": dev_rel,
                "vendor": vendor,
                "device": device,
                "class": pci_class,
                "is_bridge": (pci_class & PCI_BRIDGE_CLASS_MASK) == PCI_BRIDGE_CLASS_VALUE,
            }
            if vendor == NVIDIA_VENDOR:
                nvidia_bdfs.append(bdf)
                if device != GK210_DEVICE:
                    raise EvidenceError(
                        f"unexpected NVIDIA PCI device {bdf} ({vendor:04x}:{device:04x}); only 10de:102d allowed"
                    )
                gk210_bdfs.append(bdf)

        pci_table_complete = True
        if len(gk210_bdfs) != 2:
            raise EvidenceError(
                f"expected exactly 2 GK210 (10de:102d) functions, found {len(gk210_bdfs)}: {gk210_bdfs}"
            )
        if len(set(gk210_bdfs)) != 2:
            raise EvidenceError(f"GK210 functions are not unique: {gk210_bdfs}")

        # Verify unique canonical paths, headless 3D class, boot_vga, uevent, BAR 1, and ancestor bridge chains.
        ancestors_by_die: dict[str, list[str]] = {}
        host_roots_by_die: dict[str, str] = {}
        bars_by_die: dict[str, dict[str, Any]] = {}
        memory_bars: list[tuple[int, int, str]] = []
        reset_methods: dict[str, str | None] = {}

        for bdf in gk210_bdfs:
            info = pci_devices[bdf]
            dev_rel = info["rel"]
            if info["class"] != GK210_CLASS:
                raise EvidenceError(
                    f"GK210 {bdf} has class 0x{info['class']:06x}, expected headless 3D controller 0x{GK210_CLASS:06x}"
                )
            if ev.lexists(f"{dev_rel}/boot_vga"):
                bv = ev.read_text(f"{dev_rel}/boot_vga").strip()
                if bv != "0":
                    raise EvidenceError(f"GK210 {bdf} has boot_vga={bv!r}; display must hang on another vendor")

            uevent = _parse_uevent(ev.read_text(f"{dev_rel}/uevent"), f"{dev_rel}/uevent")
            if uevent.get("PCI_ID", "").lower() != "10de:102d":
                raise EvidenceError(f"GK210 {bdf} uevent PCI_ID={uevent.get('PCI_ID')!r}, expected 10DE:102D")
            if uevent.get("PCI_SLOT_NAME") != bdf:
                raise EvidenceError(
                    f"GK210 {bdf} uevent PCI_SLOT_NAME={uevent.get('PCI_SLOT_NAME')!r} disagrees with BDF"
                )
            if "PCI_CLASS" in uevent:
                if not UEVENT_CLASS_RE.match(uevent["PCI_CLASS"]):
                    raise EvidenceError(f"GK210 {bdf} invalid uevent PCI_CLASS: {uevent['PCI_CLASS']!r}")
                u_cls = int(uevent["PCI_CLASS"], 16)
                if u_cls != info["class"]:
                    raise EvidenceError(
                        f"GK210 {bdf} uevent PCI_CLASS=0x{u_cls:06x} disagrees with class=0x{info['class']:06x}"
                    )

            bars_by_die[bdf] = _parse_gk210_bars(ev.read_text(f"{dev_rel}/resource"), f"{dev_rel}/resource", memory_bars)

            if ev.lexists(f"{dev_rel}/reset_method"):
                rm = ev.read_text(f"{dev_rel}/reset_method").strip()
                if not rm:
                    raise EvidenceError(f"GK210 {bdf} reset_method file is empty")
                reset_methods[bdf] = rm
            else:
                reset_methods[bdf] = None

            # Walk every intermediate directory up to sys/devices/pciDDDD:BB.
            parts = dev_rel.split("/")
            # Expected: ["sys", "devices", "pciDDDD:BB", <bridge...>, bdf]
            if len(parts) < 5 or parts[0] != "sys" or parts[1] != "devices":
                raise EvidenceError(f"GK210 {bdf} has no PCIe bridge ancestor in path {dev_rel}")
            hb_match = HOST_BRIDGE_RE.match(parts[2])
            if not hb_match:
                raise EvidenceError(f"GK210 {bdf} invalid host bridge root {parts[2]!r}")
            hb_domain = hb_match.group(1)
            host_roots_by_die[bdf] = parts[2]

            ancestors: list[str] = []
            # Walk from immediate parent up to root port (parts[3]).
            for anc_bdf in reversed(parts[3:-1]):
                if anc_bdf not in pci_devices:
                    raise EvidenceError(f"GK210 {bdf} ancestor {anc_bdf!r} is missing from PCI device table")
                anc = pci_devices[anc_bdf]
                if not anc["is_bridge"]:
                    raise EvidenceError(
                        f"GK210 {bdf} ancestor {anc_bdf} is not a PCI-to-PCI bridge (class=0x{anc['class']:06x})"
                    )
                if anc_bdf == bdf:
                    raise EvidenceError(f"GK210 {bdf} appears as its own ancestor")
                ancestors.append(anc_bdf)

            for hop_bdf in (bdf, *ancestors):
                hop_domain = hop_bdf.split(":", 1)[0]
                if hop_domain != hb_domain:
                    raise EvidenceError(
                        f"GK210 {bdf} path device {hop_bdf} domain {hop_domain} disagrees with host bridge {parts[2]}"
                    )
            ancestors_by_die[bdf] = ancestors
            aer_paths[bdf] = [bdf, *ancestors]

        d0, d1 = gk210_bdfs
        if d0 in ancestors_by_die[d1] or d1 in ancestors_by_die[d0]:
            raise EvidenceError(f"GK210 devices {d0} and {d1} have an ancestor-descendant relationship")
        if host_roots_by_die[d0] != host_roots_by_die[d1]:
            raise EvidenceError(
                f"GK210 dies live under different host bridges: {host_roots_by_die[d0]} vs {host_roots_by_die[d1]}"
            )
        shared_bridges = [b for b in ancestors_by_die[d0] if b in set(ancestors_by_die[d1])]
        if not shared_bridges:
            raise EvidenceError(
                f"GK210 dies {d0} and {d1} do not share a PCIe bridge "
                f"(paths: {ancestors_by_die[d0]} vs {ancestors_by_die[d1]})"
            )
        aer_paths_complete = True

        if any(v is None for v in reset_methods.values()):
            warnings.append("reset_method absent on one or both GK210 dies (optional for L2.1; needed before §8 VFIO evaluation)")

        facts.update({
            "gk210_bdfs": gk210_bdfs,
            "shared_bridges": shared_bridges,
            "lowest_shared_bridge": shared_bridges[0],
            "aer_paths": aer_paths,
            "bars": bars_by_die,
            "reset_methods": reset_methods,
            "total_pci_devices": len(pci_devices),
        })
        record(
            "pci_topology_and_gk210",
            True,
            f"2 unique GK210 10de:102d functions ({d0}, {d1}) behind shared PCIe bridge {shared_bridges[0]} with BAR 1 assigned",
            {"gk210_bdfs": gk210_bdfs, "shared_bridges": shared_bridges},
        )
    except (EvidenceError, FileNotFoundError) as exc:
        record("pci_topology_and_gk210", False, str(exc))

    # 5. Driver unbound before setup (requires discovered GK210s)
    try:
        if not pci_table_complete or len(gk210_bdfs) != 2:
            raise EvidenceError("cannot verify unbound driver state without exactly 2 validated GK210 devices")
        if not ev.is_dir("sys/bus/pci/drivers", follow_final=False):
            raise EvidenceError("missing sys/bus/pci/drivers directory")

        for bdf in gk210_bdfs:
            dev_rel = pci_devices[bdf]["rel"]
            if ev.lexists(f"{dev_rel}/driver"):
                raise EvidenceError(f"GK210 {bdf} has a bound driver entry at {dev_rel}/driver")
            uevent = _parse_uevent(ev.read_text(f"{dev_rel}/uevent"), f"{dev_rel}/uevent")
            if "DRIVER" in uevent:
                raise EvidenceError(f"GK210 {bdf} uevent still claims DRIVER={uevent['DRIVER']!r}")
            if ev.lexists(f"{dev_rel}/driver_override"):
                override = ev.read_text(f"{dev_rel}/driver_override").strip()
                if override != "(null)":
                    raise EvidenceError(f"GK210 {bdf} has non-null driver_override={override!r}")
            if ev.lexists(f"{dev_rel}/drm"):
                raise EvidenceError(f"GK210 {bdf} already exposes a drm subdirectory ({dev_rel}/drm)")

        gk_set = set(gk210_bdfs)
        for drv in ev.listdir("sys/bus/pci/drivers", follow_final=False):
            drv_rel = f"sys/bus/pci/drivers/{drv}"
            if ev.is_symlink(drv_rel) or not ev.is_dir(drv_rel, follow_final=False):
                raise EvidenceError(f"unexpected non-directory entry in sys/bus/pci/drivers: {drv_rel}")
            for entry in ev.listdir(drv_rel, follow_final=False):
                if entry in gk_set:
                    raise EvidenceError(f"GK210 {entry} is bound under sys/bus/pci/drivers/{drv}")

        if ev.lexists("sys/class/drm"):
            if not ev.is_dir("sys/class/drm", follow_final=False):
                raise EvidenceError("sys/class/drm is not a directory")
            for node in ev.listdir("sys/class/drm", follow_final=False):
                if not (node.startswith("card") or node.startswith("renderD")):
                    continue
                dev_link = f"sys/class/drm/{node}/device"
                if ev.lexists(dev_link):
                    target = ev.resolve(dev_link, follow_final=True)
                    target_bdf = target.rsplit("/", 1)[-1]
                    if target_bdf in gk_set or (
                        target_bdf in pci_devices and pci_devices[target_bdf]["vendor"] == NVIDIA_VENDOR
                    ):
                        raise EvidenceError(f"DRM node sys/class/drm/{node} is attached to NVIDIA device {target_bdf}")

        record("driver_unbound", True, f"both GK210 functions ({', '.join(gk210_bdfs)}) are unbound with no DRM nodes")
    except (EvidenceError, FileNotFoundError) as exc:
        record("driver_unbound", False, str(exc))

    # 6. No NVIDIA / loaded nouveau (proc/modules, sys/module, sys/bus/pci/drivers, optional packages.txt)
    try:
        raw_modules = ev.read_text("proc/modules")
        loaded_modules: set[str] = set()
        for idx, raw_line in enumerate(raw_modules.splitlines(), 1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                raise EvidenceError(f"proc/modules line {idx} malformed: {raw_line!r}")
            mod_name, size_s, ref_s, _deps, state = parts[:5]
            if not MODULE_NAME_RE.match(mod_name):
                raise EvidenceError(f"proc/modules line {idx} invalid module name: {mod_name!r}")
            if not size_s.isdigit() or not (ref_s.isdigit() or ref_s == "-"):
                raise EvidenceError(f"proc/modules line {idx} invalid size/refcount: {raw_line!r}")
            if state != "Live":
                raise EvidenceError(f"proc/modules module {mod_name!r} is in transient state {state!r}")
            norm = mod_name.lower().replace("-", "_")
            if norm in loaded_modules:
                raise EvidenceError(f"duplicate module {mod_name!r} in proc/modules")
            if _is_forbidden_module(norm):
                raise EvidenceError(f"forbidden module loaded in proc/modules: {mod_name!r}")
            loaded_modules.add(norm)
        if not loaded_modules:
            raise EvidenceError("proc/modules contains no module entries (possibly truncated capture)")

        if not ev.is_dir("sys/module", follow_final=False):
            raise EvidenceError("missing sys/module directory")
        sys_mods_raw = ev.listdir("sys/module", follow_final=False)
        if not sys_mods_raw:
            raise EvidenceError("sys/module directory is empty")
        sys_mods: set[str] = set()
        for name in sys_mods_raw:
            norm = name.lower().replace("-", "_")
            if _is_forbidden_module(norm):
                raise EvidenceError(f"forbidden module present in sys/module: {name!r}")
            sys_mods.add(norm)

        missing_in_sys = sorted(loaded_modules - sys_mods)
        if missing_in_sys:
            raise EvidenceError(
                f"inconsistent capture: modules in proc/modules missing from sys/module: {missing_in_sys}"
            )

        if not ev.is_dir("sys/bus/pci/drivers", follow_final=False):
            raise EvidenceError("missing sys/bus/pci/drivers directory")
        for drv in ev.listdir("sys/bus/pci/drivers", follow_final=False):
            if _is_forbidden_module(drv):
                raise EvidenceError(f"forbidden PCI driver registered in sys/bus/pci/drivers: {drv!r}")

        pkg_count: int | None = None
        if ev.lexists("packages.txt"):
            raw_pkgs = ev.read_text("packages.txt")
            pkgs: list[str] = []
            for idx, raw_line in enumerate(raw_pkgs.splitlines(), 1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                pkg = line.split()[0]
                if not PKG_NAME_RE.match(pkg.split(":", 1)[0]):
                    raise EvidenceError(f"packages.txt line {idx} invalid package name: {pkg!r}")
                if _is_forbidden_package(pkg):
                    raise EvidenceError(f"NVIDIA/CUDA package still installed in packages.txt: {pkg!r}")
                pkgs.append(pkg)
            if not pkgs:
                raise EvidenceError("packages.txt is present but contains no package entries")
            pkg_count = len(pkgs)
            packages_checked = True
        else:
            warnings.append("packages.txt not present in capture; userspace R470/NVIDIA package removal not checked offline")

        facts["loaded_module_count"] = len(loaded_modules)
        facts["packages_checked"] = packages_checked
        if pkg_count is not None:
            facts["package_count"] = pkg_count

        pkg_note = f", {pkg_count} packages clean" if pkg_count is not None else " (packages.txt not captured)"
        record(
            "no_nvidia_or_nouveau",
            True,
            f"no NVIDIA or nouveau modules in proc/modules ({len(loaded_modules)}), sys/module, or PCI drivers{pkg_note}",
        )
    except (EvidenceError, FileNotFoundError) as exc:
        record("no_nvidia_or_nouveau", False, str(exc))

    # 7. Blacklist (proc/cmdline modprobe.blacklist=nouveau + optional modprobe.d / modules-load.d)
    try:
        if not cmdline_tokens:
            raise EvidenceError("cannot verify blacklist without parsed proc/cmdline")

        blacklisted_cmdline: set[str] = set()
        for tok in cmdline_tokens:
            if tok.startswith("modprobe.blacklist="):
                val = tok.split("=", 1)[1]
                for item in val.split(","):
                    if item:
                        blacklisted_cmdline.add(item.strip().replace("-", "_"))
            elif tok.startswith("module_blacklist="):
                val = tok.split("=", 1)[1]
                for item in val.split(","):
                    if item.strip().lower().replace("-", "_") == "nouveau":
                        raise EvidenceError(
                            "proc/cmdline uses module_blacklist=nouveau (blocks manual L2.1 modprobe); use modprobe.blacklist=nouveau"
                        )
            elif tok.startswith("nouveau."):
                raise EvidenceError(f"unexpected nouveau parameter on pre-load proc/cmdline: {tok!r}")

        if "nouveau" not in blacklisted_cmdline:
            raise EvidenceError("proc/cmdline missing required modprobe.blacklist=nouveau")

        modprobe_d_blacklists_nouveau = False
        if ev.lexists("etc/modprobe.d"):
            if not ev.is_dir("etc/modprobe.d", follow_final=False):
                raise EvidenceError("etc/modprobe.d is not a directory")
            for fname in ev.listdir("etc/modprobe.d", follow_final=False):
                if not fname.endswith(".conf"):
                    continue
                conf_rel = f"etc/modprobe.d/{fname}"
                for idx, raw_line in enumerate(ev.read_text(conf_rel).splitlines(), 1):
                    line = raw_line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    parts = line.split()
                    verb = parts[0].lower()
                    if verb == "blacklist" and len(parts) >= 2:
                        mod = parts[1].lower().replace("-", "_")
                        if mod == "nouveau":
                            modprobe_d_blacklists_nouveau = True
                    elif verb == "options" and len(parts) >= 2:
                        mod = parts[1].lower().replace("-", "_")
                        if _is_forbidden_module(mod):
                            raise EvidenceError(
                                f"{conf_rel}:{idx} sets module options for {parts[1]!r} before setup: {line!r}"
                            )
                    elif verb == "softdep" and len(parts) >= 2:
                        if any(_is_forbidden_module(p) for p in parts[1:]):
                            raise EvidenceError(f"{conf_rel}:{idx} references nouveau/nvidia in softdep: {line!r}")
                    elif verb == "alias" and len(parts) >= 3:
                        if _is_forbidden_module(parts[-1]):
                            raise EvidenceError(f"{conf_rel}:{idx} aliases to nouveau/nvidia: {line!r}")
                    elif verb == "install" and len(parts) >= 2:
                        if parts[1].lower().replace("-", "_") == "nouveau":
                            warnings.append(
                                f"{conf_rel}:{idx} defines an install override for nouveau ({line!r}); "
                                "manual L2.1 modprobe may require --ignore-install or removing it"
                            )

        for load_dir in ("etc/modules-load.d",):
            if ev.lexists(load_dir):
                if not ev.is_dir(load_dir, follow_final=False):
                    raise EvidenceError(f"{load_dir} is not a directory")
                for fname in ev.listdir(load_dir, follow_final=False):
                    if not fname.endswith(".conf"):
                        continue
                    conf_rel = f"{load_dir}/{fname}"
                    for raw_line in ev.read_text(conf_rel).splitlines():
                        mod = raw_line.split("#", 1)[0].strip()
                        if mod and _is_forbidden_module(mod):
                            raise EvidenceError(f"{conf_rel} requests auto-load of forbidden module {mod!r}")
        if ev.lexists("etc/modules"):
            for raw_line in ev.read_text("etc/modules").splitlines():
                mod = raw_line.split("#", 1)[0].strip()
                if mod and _is_forbidden_module(mod):
                    raise EvidenceError(f"etc/modules requests auto-load of forbidden module {mod!r}")

        facts["cmdline_blacklist"] = sorted(blacklisted_cmdline)
        facts["modprobe_d_blacklists_nouveau"] = modprobe_d_blacklists_nouveau
        record(
            "nouveau_blacklist",
            True,
            "proc/cmdline has modprobe.blacklist=nouveau with no conflicting modprobe/modules-load directives",
            {"modprobe_d_blacklists_nouveau": modprobe_d_blacklists_nouveau},
        )
    except (EvidenceError, FileNotFoundError) as exc:
        record("nouveau_blacklist", False, str(exc))

    # 8. IOMMU group translation evidence (cmdline + sysfs iommu_groups/*/type + membership)
    try:
        if not cmdline_tokens:
            raise EvidenceError("cannot verify IOMMU cmdline flags without parsed proc/cmdline")
        if not pci_table_complete or len(gk210_bdfs) != 2:
            raise EvidenceError("cannot verify IOMMU groups without exactly 2 validated GK210 devices")

        intel_on = False
        amd_on = False
        for tok in cmdline_tokens:
            if tok.startswith("intel_iommu="):
                opts = [o.strip().lower() for o in tok.split("=", 1)[1].split(",") if o.strip()]
                if not opts or "off" in opts or "pt" in opts:
                    raise EvidenceError(f"disallowed intel_iommu setting on proc/cmdline: {tok!r}")
                if "on" in opts:
                    intel_on = True
            elif tok.startswith("amd_iommu="):
                opts = [o.strip().lower() for o in tok.split("=", 1)[1].split(",") if o.strip()]
                if not opts or "off" in opts or "pt" in opts:
                    raise EvidenceError(f"disallowed amd_iommu setting on proc/cmdline: {tok!r}")
                if "on" in opts or "force_isolation" in opts:
                    amd_on = True
            elif tok.startswith("iommu="):
                opts = [o.strip().lower() for o in tok.split("=", 1)[1].split(",") if o.strip()]
                if not opts:
                    raise EvidenceError(f"empty iommu= option on proc/cmdline: {tok!r}")
                bad = [o for o in opts if o in ("pt", "off", "soft")]
                if bad:
                    raise EvidenceError(f"IOMMU passthrough/disabled on proc/cmdline: {tok!r}")
            elif tok.startswith("iommu.passthrough="):
                val = tok.split("=", 1)[1].strip().lower()
                if val in ("1", "y", "yes", "true", "on"):
                    raise EvidenceError(f"IOMMU passthrough enabled on proc/cmdline: {tok!r}")
                if val not in ("0", "n", "no", "false", "off"):
                    raise EvidenceError(f"ambiguous iommu.passthrough value on proc/cmdline: {tok!r}")
            elif tok.startswith("iommu.strict="):
                val = tok.split("=", 1)[1].strip().lower()
                if val not in ("0", "1", "y", "n", "yes", "no", "true", "false", "on", "off"):
                    raise EvidenceError(f"ambiguous iommu.strict value on proc/cmdline: {tok!r}")

        if not (intel_on or amd_on):
            raise EvidenceError(
                "proc/cmdline missing explicit IOMMU enable flag (intel_iommu=on or amd_iommu=on/force_isolation)"
            )

        if not ev.is_dir("sys/kernel/iommu_groups", follow_final=False):
            raise EvidenceError("missing sys/kernel/iommu_groups directory")
        if not ev.listdir("sys/kernel/iommu_groups", follow_final=False):
            raise EvidenceError("sys/kernel/iommu_groups is empty")

        if ev.lexists("sys/class/iommu"):
            if not ev.is_dir("sys/class/iommu", follow_final=False):
                raise EvidenceError("sys/class/iommu is not a directory")
            if not ev.listdir("sys/class/iommu", follow_final=False):
                raise EvidenceError("sys/class/iommu is empty (no IOMMU hardware units visible)")

        gk_set = set(gk210_bdfs)
        die_groups: dict[str, dict[str, Any]] = {}
        for bdf in gk210_bdfs:
            dev_rel = pci_devices[bdf]["rel"]
            grp_link = f"{dev_rel}/iommu_group"
            if not ev.is_symlink(grp_link):
                raise EvidenceError(f"GK210 {bdf} missing iommu_group symlink at {grp_link}")
            grp_rel = ev.resolve(grp_link, follow_final=True)
            grp_parts = grp_rel.split("/")
            if (
                len(grp_parts) != 4
                or grp_parts[:3] != ["sys", "kernel", "iommu_groups"]
                or not IOMMU_GROUP_ID_RE.match(grp_parts[3])
            ):
                raise EvidenceError(f"GK210 {bdf} iommu_group resolves outside sys/kernel/iommu_groups/<N>: {grp_rel}")
            if not ev.is_dir(grp_rel, follow_final=False):
                raise EvidenceError(f"IOMMU group directory missing: {grp_rel}")

            group_id = grp_parts[3]
            grp_type = ev.read_text(f"{grp_rel}/type").strip()
            if grp_type not in ALLOWED_IOMMU_TYPES:
                raise EvidenceError(
                    f"GK210 {bdf} IOMMU group {group_id} type is {grp_type!r}, expected DMA translation (DMA or DMA-FQ)"
                )
            if grp_type == "DMA-FQ":
                warnings.append(
                    f"GK210 {bdf} IOMMU group {group_id} uses lazy flush queue (DMA-FQ); iommu.strict=1 gives strict DMA"
                )

            grp_devs_dir = f"{grp_rel}/devices"
            if not ev.is_dir(grp_devs_dir, follow_final=False):
                raise EvidenceError(f"IOMMU group {group_id} missing devices/ directory")
            members = ev.listdir(grp_devs_dir, follow_final=False)
            if bdf not in members:
                raise EvidenceError(f"IOMMU group {group_id} devices/ missing reverse link for GK210 {bdf}")

            strangers: list[str] = []
            for member in members:
                if not BDF_RE.match(member):
                    raise EvidenceError(f"IOMMU group {group_id} contains non-canonical member {member!r}")
                m_link = f"{grp_devs_dir}/{member}"
                if not ev.is_symlink(m_link):
                    raise EvidenceError(f"IOMMU group {group_id} member {member} is not a symlink")
                m_target = ev.resolve(m_link, follow_final=True)
                if member not in pci_devices or pci_devices[member]["rel"] != m_target:
                    raise EvidenceError(
                        f"IOMMU group {group_id} member {member} ({m_target}) does not match PCI device table"
                    )
                # Reverse-check that member's own iommu_group points back to this group.
                m_back_link = f"{m_target}/iommu_group"
                if not ev.is_symlink(m_back_link) or ev.resolve(m_back_link, follow_final=True) != grp_rel:
                    raise EvidenceError(
                        f"IOMMU group {group_id} member {member} lacks consistent reverse iommu_group link"
                    )
                if member not in gk_set and not pci_devices[member]["is_bridge"]:
                    strangers.append(member)

            if strangers:
                raise EvidenceError(
                    f"GK210 {bdf} shares IOMMU group {group_id} with non-bridge stranger device(s): {strangers}"
                )

            if ev.lexists(f"{dev_rel}/iommu"):
                if not ev.is_symlink(f"{dev_rel}/iommu"):
                    raise EvidenceError(f"GK210 {bdf} iommu entry is not a symlink")
                ev.resolve(f"{dev_rel}/iommu", follow_final=True)

            die_groups[bdf] = {"group": group_id, "type": grp_type, "members": members}

        separate_groups = die_groups[gk210_bdfs[0]]["group"] != die_groups[gk210_bdfs[1]]["group"]
        if not separate_groups:
            warnings.append(
                f"both GK210 dies share IOMMU group {die_groups[gk210_bdfs[0]]['group']} "
                "(acceptable for nouveau L2.1, but VFIO under §8 would require binding both dies together)"
            )
        facts["iommu_groups"] = die_groups
        facts["dies_in_separate_iommu_groups"] = separate_groups
        record(
            "iommu_translation",
            True,
            "IOMMU translation active on cmdline and both GK210 IOMMU groups "
            + ", ".join(f"{b}=group {die_groups[b]['group']}({die_groups[b]['type']})" for b in gk210_bdfs),
            {"groups": die_groups, "dies_in_separate_groups": separate_groups},
        )
    except (EvidenceError, FileNotFoundError) as exc:
        record("iommu_translation", False, str(exc))

    # 9. Complete clean AER counters on both paths (from both dies up through switch & root port)
    try:
        if not cmdline_tokens:
            raise EvidenceError("cannot verify AER cmdline flags without parsed proc/cmdline")
        for tok in cmdline_tokens:
            if tok.startswith("pci="):
                opts = [o.strip().lower() for o in tok.split("=", 1)[1].split(",") if o.strip()]
                if "noaer" in opts:
                    raise EvidenceError(f"AER disabled on proc/cmdline: {tok!r}")
            elif tok.startswith("pcie_ports="):
                val = tok.split("=", 1)[1].strip().lower()
                if val == "compat":
                    raise EvidenceError(f"native PCIe port services (including AER) disabled: {tok!r}")

        if not aer_paths_complete or len(gk210_bdfs) != 2:
            raise EvidenceError("cannot verify AER counters without validated PCIe paths for both GK210 dies")

        path_devices: list[str] = []
        seen_path_devs: set[str] = set()
        for bdf in gk210_bdfs:
            for hop in aer_paths[bdf]:
                if hop not in seen_path_devs:
                    seen_path_devs.add(hop)
                    path_devices.append(hop)

        files_checked = 0
        counters_checked = 0
        rootport_files_checked = 0
        for hop in path_devices:
            hop_rel = pci_devices[hop]["rel"]
            for fname, expected_total in AER_FILES:
                fpath = f"{hop_rel}/{fname}"
                if not ev.lexists(fpath):
                    raise EvidenceError(f"missing AER counter file on path device {hop}: {fpath}")
                if ev.is_symlink(fpath):
                    raise EvidenceError(f"aliased AER counter file: {fpath}")
                counters_checked += _parse_aer_file(ev.read_text(fpath), expected_total, fpath)
                files_checked += 1

            rp_present = [f for f in AER_ROOTPORT_FILES if ev.lexists(f"{hop_rel}/{f}")]
            # Linux 7.4-rc7 aer_stats_attrs_are_visible exposes all three
            # root-port totals when the device AER reports exist on a root port.
            if hop == aer_paths[gk210_bdfs[0]][-1]:
                if len(rp_present) != len(AER_ROOTPORT_FILES):
                    missing_rp = sorted(set(AER_ROOTPORT_FILES) - set(rp_present))
                    raise EvidenceError(f"incomplete rootport AER counters on {hop}: missing {missing_rp}")
                for fname in AER_ROOTPORT_FILES:
                    fpath = f"{hop_rel}/{fname}"
                    if ev.is_symlink(fpath):
                        raise EvidenceError(f"aliased rootport AER counter: {fpath}")
                    raw_val = ev.read_text(fpath)
                    if not re.fullmatch(r"(0|[1-9][0-9]{0,19})\n", raw_val):
                        raise EvidenceError(f"malformed rootport AER counter in {fpath}: {raw_val!r}")
                    if int(raw_val, 10) != 0:
                        raise EvidenceError(f"non-zero rootport AER counter in {fpath}: {raw_val}")
                    rootport_files_checked += 1
            elif rp_present:
                raise EvidenceError(f"unexpected rootport AER counters on {hop}")

        facts["aer_devices_checked"] = path_devices
        facts["aer_files_checked"] = files_checked
        facts["aer_counters_checked"] = counters_checked
        facts["aer_rootport_files_checked"] = rootport_files_checked
        record(
            "aer_clean_both_paths",
            True,
            f"all {files_checked} AER files ({counters_checked} counters, {rootport_files_checked} rootport totals) "
            f"across {len(path_devices)} PCIe devices on both paths are zero",
            {"devices": path_devices, "files_checked": files_checked, "counters_checked": counters_checked},
        )
    except (EvidenceError, FileNotFoundError) as exc:
        record("aer_clean_both_paths", False, str(exc))

    failures = tuple(f"{c.name}: {c.detail}" for c in checks if not c.passed)
    gates = _build_human_gates(packages_checked=packages_checked)
    return PreflightReport(
        ok=(len(failures) == 0),
        machine_authorized=False,
        serial_verified=False,
        evidence_root=ev.root,
        evaluated_at_utc=eval_now_str,
        checks=tuple(checks),
        failures=failures,
        warnings=tuple(warnings),
        facts=facts,
        human_only_gates=gates,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="layer2-preflight",
        description=(
            "Offline pre-nouveau host evidence checker for a spare Tesla K80 (PATCH_SPEC.md §§3-4). "
            "Never reads live /sys or /proc, never verifies serials, never authorizes a machine."
        ),
    )
    parser.add_argument("bundle", help="Path to captured offline host evidence directory")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON report")
    parser.add_argument(
        "--now",
        default=None,
        help="Evaluation UTC timestamp (ISO-8601 with timezone, e.g. 2026-12-27T12:00:00Z)",
    )
    parser.add_argument(
        "--max-age",
        type=int,
        default=DEFAULT_MAX_AGE_SECONDS,
        help=f"Maximum allowed capture age in seconds (default: {DEFAULT_MAX_AGE_SECONDS})",
    )
    parser.add_argument(
        "--max-future-skew",
        type=int,
        default=DEFAULT_MAX_FUTURE_SKEW_SECONDS,
        help=f"Maximum allowed future timestamp skew in seconds (default: {DEFAULT_MAX_FUTURE_SKEW_SECONDS})",
    )
    args = parser.parse_args(argv)

    now_utc: datetime | None = None
    if args.now is not None:
        try:
            now_utc = _parse_iso_utc(args.now, "--now")
        except EvidenceError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    try:
        report = check_bundle(
            args.bundle,
            now_utc=now_utc,
            max_age_seconds=args.max_age,
            max_future_skew_seconds=args.max_future_skew,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        sys.stdout.write(report.format_text())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
