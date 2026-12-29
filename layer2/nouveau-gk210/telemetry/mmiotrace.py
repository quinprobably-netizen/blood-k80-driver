#!/usr/bin/env python3
"""Offline analyzer for the R470 mmiotrace capture described in telemetry/README.md.

Parses the Linux mmiotrace log (`r470.mmio`, version 20070824) and the matching
`nvidia-smi -i <die> -q -d TEMPERATURE|ECC` output (`r470.txt`), binds BAR0
mappings strictly to NVIDIA PCI device identity from `PCIDEV` records, normalizes
all accesses (including BAR0 subrange mappings and remaps) to `(bdf, bar0_offset)`,
segments accesses by `trace_marker` (`die <d> TEMPERATURE`, `die <d> ECC`, `end`),
diffs ECC vs TEMPERATURE BAR0 accesses per die, checks ECC#1 vs ECC#2 stability
(detecting read-to-clear registers), and correlates non-zero counter values with
`r470.txt`.

Never guesses undocumented GK210 registers and never approves a driver build:
it fails closed on lost events (including Linux's `MARK 0.000000 Lost N events.`),
missing `PCIDEV` metadata, ambiguous multi-GPU die attribution without `r470.txt`,
missing BAR0 mappings, uncaptured TEMPERATURE or ECC phases, or malformed inputs.

Usage:
  mmiotrace.py [--json] MMIO_LOG [NVIDIA_SMI_TXT]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Kepler (GK104/GK110/GK210) BAR0 aperture is 16 MiB.
KEPLER_BAR0_LEN = 0x1000000
NVIDIA_VENDOR = 0x10DE

# Well-known Kepler BAR0 subsystem windows (from Linux 7.4-rc7 nouveau).
SUBSYSTEM_WINDOWS = (
    ("PFB", 0x100000, 0x10A000),
    ("PMU", 0x10A000, 0x10B000),
    ("PLTC", 0x140000, 0x180000),
    ("PGRAPH", 0x400000, 0x600000),
)

MARKER_DIE_RE = re.compile(r"^die\s+(\d+)\s+(TEMPERATURE|ECC)\s*$")
LOST_RE = re.compile(r"\blost\b", re.IGNORECASE)
LOST_MARK_RE = re.compile(r"^Lost\s+\d+\s+events\.?$", re.IGNORECASE)
SMI_KV_RE = re.compile(r"^\s*([A-Za-z0-9 /()_-]+?)\s*:\s*(.+?)\s*$")
BDF_TAIL_RE = re.compile(r"([0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])$")


class TraceError(Exception):
    """Raised when an mmiotrace capture is incomplete, ambiguous, corrupted, or unusable."""


@dataclass(frozen=True)
class PciDev:
    bdf: str          # e.g. "03:00.0"
    vendor: int
    device: int
    bar0_base: int
    bar0_len: int


@dataclass(frozen=True)
class BarMap:
    map_id: int
    phys: int
    length: int
    is_bar0: bool
    bdf: str | None
    bar0_base: int | None


@dataclass(frozen=True)
class Access:
    op: str           # "R" or "W"
    width: int        # bytes: 1, 2, 4, 8
    ts: float
    map_id: int
    phys: int
    bar0_offset: int | None
    is_bar0: bool
    bdf: str | None
    value: int


@dataclass
class Phase:
    name: str
    die: int | None
    kind: str         # "INIT", "TEMPERATURE", "ECC"
    index: int        # 1-based for repeated ECC queries on the same die
    accesses: list[Access] = field(default_factory=list)


def parse_int(token: str) -> int:
    return int(token, 0)


def subsystem_of(offset: int) -> str | None:
    for name, lo, hi in SUBSYSTEM_WINDOWS:
        if lo <= offset < hi:
            return name
    return None


def parse_pcidev(parts: list[str], lineno: int) -> PciDev:
    # kernel/trace/trace_mmiotrace.c:mmio_print_pcidev:
    #   PCIDEV %02x%02x %04x%04x %x <7 resource starts> <7 resource lengths> [driver]
    if len(parts) < 18:
        raise TraceError(f"line {lineno}: malformed PCIDEV record")
    busdevfn = int(parts[1], 16)
    bus = (busdevfn >> 8) & 0xFF
    devfn = busdevfn & 0xFF
    slot = (devfn >> 3) & 0x1F
    func = devfn & 0x7
    bdf = f"{bus:02x}:{slot:02x}.{func}"
    venddev = int(parts[2], 16)
    vendor = (venddev >> 16) & 0xFFFF
    device = venddev & 0xFFFF
    # PCI_REGION_FLAG_MASK is the low 4 bits of resource[0].start.
    bar0_base = int(parts[4], 16) & ~0xF
    bar0_len = int(parts[11], 16)
    return PciDev(bdf=bdf, vendor=vendor, device=device, bar0_base=bar0_base, bar0_len=bar0_len)


def match_pcidev_bar0(phys: int, length: int, pcidevs: list[PciDev]) -> PciDev | None:
    if length <= 0:
        return None
    for dev in pcidevs:
        if dev.bar0_len > 0 and dev.bar0_base <= phys and phys + length <= dev.bar0_base + dev.bar0_len:
            return dev
    return None


def parse_mmio(text: str) -> tuple[list[Phase], list[PciDev], set[str], int]:
    """Parse an mmiotrace log into ordered phases, rejecting lost events, missing PCIDEV, or truncation."""
    pcidevs: list[PciDev] = []
    maps: dict[int, BarMap] = {}
    seen_bar0_bdfs: set[str] = set()
    phases: list[Phase] = [Phase(name="init", die=None, kind="INIT", index=0)]
    current = phases[0]
    ecc_counts: dict[int, int] = {}
    saw_end = False
    unknown_ops = 0

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        kw = parts[0]

        if kw in ("LSPCI", "VERSION"):
            continue
        if kw == "PCIDEV":
            pcidevs.append(parse_pcidev(parts, lineno))
            continue

        if kw == "MARK":
            if len(parts) < 3:
                raise TraceError(f"line {lineno}: malformed MARK record")
            after_kw = line.split(None, 2)
            marker = after_kw[2].strip() if len(after_kw) == 3 else ""
            # Linux 7.4-rc7 kernel/trace/trace_mmiotrace.c:142 emits:
            #   "MARK 0.000000 Lost %lu events."
            if LOST_MARK_RE.match(marker) or (marker != "end" and not MARKER_DIE_RE.match(marker) and LOST_RE.search(marker)):
                raise TraceError(f"line {lineno}: mmiotrace lost events ({line})")
            if marker == "end":
                saw_end = True
                current = Phase(name="after_end", die=None, kind="END", index=0)
                continue
            m = MARKER_DIE_RE.match(marker)
            if not m:
                continue
            if saw_end:
                raise TraceError(f"line {lineno}: marker '{marker}' after 'end'")
            die = int(m.group(1))
            kind = m.group(2)
            if kind == "ECC":
                ecc_counts[die] = ecc_counts.get(die, 0) + 1
                idx = ecc_counts[die]
                name = f"die{die}_ECC_{idx}"
            else:
                idx = 1
                name = f"die{die}_{kind}"
            current = Phase(name=name, die=die, kind=kind, index=idx)
            phases.append(current)
            continue

        if LOST_RE.search(line):
            raise TraceError(f"line {lineno}: mmiotrace lost events ({line})")
        if kw == "UNKNOWN":
            unknown_ops += 1
            continue

        if kw == "MAP":
            if len(parts) < 6:
                raise TraceError(f"line {lineno}: malformed MAP record")
            if not pcidevs:
                raise TraceError(
                    f"line {lineno}: MAP before any PCIDEV record; cannot attribute BAR0 to a PCI device"
                )
            map_id = parse_int(parts[2])
            phys = parse_int(parts[3])
            length = parse_int(parts[5])
            dev = match_pcidev_bar0(phys, length, pcidevs)
            is_bar0 = (
                dev is not None
                and dev.vendor == NVIDIA_VENDOR
                and dev.bar0_len == KEPLER_BAR0_LEN
            )
            bdf = dev.bdf if is_bar0 and dev is not None else None
            bar0_base = dev.bar0_base if is_bar0 and dev is not None else None
            maps[map_id] = BarMap(
                map_id=map_id,
                phys=phys,
                length=length,
                is_bar0=is_bar0,
                bdf=bdf,
                bar0_base=bar0_base,
            )
            if is_bar0 and bdf is not None:
                seen_bar0_bdfs.add(bdf)
            continue

        if kw == "UNMAP":
            if len(parts) < 3:
                raise TraceError(f"line {lineno}: malformed UNMAP record")
            maps.pop(parse_int(parts[2]), None)
            continue

        if kw in ("R", "W"):
            if len(parts) < 6:
                raise TraceError(f"line {lineno}: malformed {kw} record")
            width = parse_int(parts[1])
            if width not in (1, 2, 4, 8):
                raise TraceError(f"line {lineno}: unexpected {kw} width {width}")
            ts = float(parts[2])
            map_id = parse_int(parts[3])
            phys = parse_int(parts[4])
            val = parse_int(parts[5])
            bm = maps.get(map_id)
            bar0_offset: int | None = None
            is_bar0 = False
            bdf: str | None = None
            if bm is not None and bm.phys <= phys and phys + width <= bm.phys + bm.length:
                is_bar0 = bm.is_bar0
                bdf = bm.bdf
                if is_bar0 and bm.bar0_base is not None:
                    # Normalize to BAR0 aperture base, NOT subrange map start!
                    bar0_offset = phys - bm.bar0_base
            if current.kind != "END":
                current.accesses.append(Access(
                    op=kw,
                    width=width,
                    ts=ts,
                    map_id=map_id,
                    phys=phys,
                    bar0_offset=bar0_offset,
                    is_bar0=is_bar0,
                    bdf=bdf,
                    value=val,
                ))
            continue

        raise TraceError(f"line {lineno}: unrecognized mmiotrace keyword '{kw}'")

    if not saw_end:
        raise TraceError("missing 'end' marker; trace may be truncated")
    if not pcidevs:
        raise TraceError("missing PCIDEV records; cannot attribute BAR0 mappings to PCI devices")
    if len(phases) <= 1:
        raise TraceError("no 'die <N> TEMPERATURE/ECC' markers found")
    if not seen_bar0_bdfs:
        raise TraceError("no NVIDIA BAR0 mappings found in trace; ensure mmiotrace starts before modprobe nvidia")
    return phases, pcidevs, seen_bar0_bdfs, unknown_ops


def parse_nvidia_smi(text: str) -> dict[int, dict[str, Any]]:
    """Parse captured `nvidia-smi -i <die> -q -d TEMPERATURE|ECC` blocks."""
    if not text.strip():
        raise TraceError("nvidia-smi capture is empty")

    blocks: list[list[str]] = []
    cur: list[str] = []
    for line in text.splitlines():
        if re.match(r"^GPU\s+[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f]\b", line):
            if cur:
                blocks.append(cur)
            cur = [line]
        elif cur:
            cur.append(line)
    if cur:
        blocks.append(cur)
    if not blocks:
        raise TraceError("no 'GPU <PCI-ID>' sections found in nvidia-smi output")

    by_pci: dict[str, int] = {}
    per_die: dict[int, dict[str, Any]] = {}
    for blk in blocks:
        pci = blk[0].split()[1]
        if pci not in by_pci:
            by_pci[pci] = len(by_pci)
        die = by_pci[pci]
        m_bdf = BDF_TAIL_RE.search(pci)
        bdf = m_bdf.group(1).lower() if m_bdf else None
        info = per_die.setdefault(die, {
            "pci": pci,
            "bdf": bdf,
            "ecc_current": None,
            "ecc_pending": None,
            "counters": {},
            "nonzero_counters": {},
        })

        section_stack: list[tuple[int, str]] = []
        for raw in blk[1:]:
            if not raw.strip():
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            stripped = raw.strip()
            m = SMI_KV_RE.match(raw)
            if not m:
                while section_stack and section_stack[-1][0] >= indent:
                    section_stack.pop()
                section_stack.append((indent, stripped))
                continue
            key, val = m.group(1), m.group(2)
            while section_stack and section_stack[-1][0] >= indent:
                section_stack.pop()
            path = " / ".join([s for _, s in section_stack] + [key])
            if "ECC Mode" in path and key == "Current":
                info["ecc_current"] = val
            elif "ECC Mode" in path and key == "Pending":
                info["ecc_pending"] = val
            elif any(tag in path for tag in ("ECC Errors", "Retired Pages")):
                if re.fullmatch(r"\d+", val):
                    num = int(val)
                    info["counters"][path] = num
                    if num > 0:
                        info["nonzero_counters"][path] = num
    return per_die


def resolve_die_bdfs(dies: list[int], pcidevs: list[PciDev], smi: dict[int, dict[str, Any]]) -> dict[int, str]:
    """Map each logical die index strictly to its verified NVIDIA PCI BDF.

    Refuses ambiguous multi-GPU attribution when `nvidia-smi` BDF mapping is absent
    (never assumes sorted BDF order equals NVIDIA logical GPU index).
    """
    nv_devs = sorted(
        (d for d in pcidevs if d.vendor == NVIDIA_VENDOR and d.bar0_len == KEPLER_BAR0_LEN),
        key=lambda d: d.bdf,
    )
    if not nv_devs:
        raise TraceError("PCIDEV present, but no NVIDIA 16 MiB BAR0 PCI device found")
    nv_bdfs = {d.bdf for d in nv_devs}
    mapping: dict[int, str] = {}
    for die in dies:
        smi_bdf = smi.get(die, {}).get("bdf")
        if smi_bdf is not None:
            if smi_bdf not in nv_bdfs:
                raise TraceError(f"die {die}: nvidia-smi BDF {smi_bdf} not found among NVIDIA PCIDEV BAR0 devices")
            mapping[die] = smi_bdf
        elif len(nv_devs) == 1 and len(dies) == 1 and die == 0:
            mapping[die] = nv_devs[0].bdf
        else:
            raise TraceError(
                f"die {die}: ambiguous PCI attribution ({len(nv_devs)} NVIDIA devices); "
                "supply nvidia-smi capture (r470.txt) with GPU PCI-ID headers"
            )
    return mapping


def _reg_key(a: Access, expected_bdf: str) -> tuple[str, int] | None:
    if not a.is_bar0 or a.bar0_offset is None or a.bdf != expected_bdf:
        return None
    return (a.bdf, a.bar0_offset)


def analyze(mmio_text: str, smi_text: str | None = None) -> dict[str, Any]:
    phases, pcidevs, seen_bar0_bdfs, unknown_ops = parse_mmio(mmio_text)
    smi = parse_nvidia_smi(smi_text) if smi_text is not None else {}

    dies = sorted({p.die for p in phases[1:] if p.die is not None})
    if not dies:
        raise TraceError("no per-die query phases found")
    die_bdfs = resolve_die_bdfs(dies, pcidevs, smi)

    for die in dies:
        bdf = die_bdfs[die]
        if bdf not in seen_bar0_bdfs:
            raise TraceError(
                f"die {die} ({bdf}): no BAR0 MAP observed in trace; "
                "cannot distinguish missing coverage from interrupt-counted ECC"
            )

    init_phase = phases[0]
    init_writes_by_reg: dict[tuple[str, int], list[int]] = {}
    init_subsys_writes: dict[str, list[dict[str, Any]]] = {}
    for a in init_phase.accesses:
        if a.op == "W" and a.is_bar0 and a.bar0_offset is not None and a.bdf is not None:
            rk = (a.bdf, a.bar0_offset)
            init_writes_by_reg.setdefault(rk, []).append(a.value)
            sub = subsystem_of(a.bar0_offset)
            if sub is not None:
                init_subsys_writes.setdefault(sub, []).append({
                    "bdf": a.bdf,
                    "offset": f"0x{a.bar0_offset:06x}",
                    "width": a.width,
                    "value": f"0x{a.value:08x}",
                })

    die_reports: dict[str, Any] = {}
    for die in dies:
        expected_bdf = die_bdfs[die]
        temp_phases = [p for p in phases if p.die == die and p.kind == "TEMPERATURE"]
        ecc_phases = [p for p in phases if p.die == die and p.kind == "ECC"]
        if not temp_phases or not ecc_phases:
            raise TraceError(f"die {die}: requires both TEMPERATURE and ECC markers")

        temp_reads: set[tuple[str, int]] = set()
        for p in temp_phases:
            for a in p.accesses:
                rk = _reg_key(a, expected_bdf)
                if a.op == "R" and rk is not None:
                    temp_reads.add(rk)

        ecc_reads_per_query: list[dict[tuple[str, int], list[int]]] = []
        ecc_writes_all: dict[tuple[str, int], list[int]] = {}
        ecc_other_device_accesses = 0
        ecc_non_bar0_accesses = 0
        for p in ecc_phases:
            q_reads: dict[tuple[str, int], list[int]] = {}
            for a in p.accesses:
                if not a.is_bar0 or a.bar0_offset is None or a.bdf is None:
                    ecc_non_bar0_accesses += 1
                    continue
                if a.bdf != expected_bdf:
                    ecc_other_device_accesses += 1
                    continue
                rk = (a.bdf, a.bar0_offset)
                if a.op == "R":
                    q_reads.setdefault(rk, []).append(a.value)
                else:
                    ecc_writes_all.setdefault(rk, []).append(a.value)
            ecc_reads_per_query.append(q_reads)

        all_ecc_reads: set[tuple[str, int]] = set()
        for qr in ecc_reads_per_query:
            all_ecc_reads.update(qr.keys())

        if not temp_reads:
            raise TraceError(
                f"die {die} ({expected_bdf}): zero BAR0 reads captured during TEMPERATURE; "
                "trace coverage for this phase is missing"
            )
        for q_idx, qr in enumerate(ecc_reads_per_query, 1):
            if not qr:
                raise TraceError(
                    f"die {die} ({expected_bdf}): zero BAR0 reads captured during ECC query #{q_idx}; "
                    "cannot distinguish missing ECC coverage from interrupt-counted ECC"
                )

        exclusive_reads = sorted(all_ecc_reads - temp_reads)
        die_smi = smi.get(die, {})
        nonzero_smi: dict[str, int] = die_smi.get("nonzero_counters", {})

        candidates: list[dict[str, Any]] = []
        clears_on_read: list[dict[str, Any]] = []
        matched_any_nonzero = False

        for rk in exclusive_reads:
            bdf, off = rk
            q_vals = [qr.get(rk, []) for qr in ecc_reads_per_query]
            flat_vals = [v for vs in q_vals for v in vs]
            matches = sorted(
                name for name, count in nonzero_smi.items() if count in flat_vals
            )
            if matches:
                matched_any_nonzero = True
            candidates.append({
                "bdf": bdf,
                "offset": f"0x{off:06x}",
                "subsystem": subsystem_of(off) or "OTHER",
                "values_per_query": [[f"0x{v:x}" for v in vs] for vs in q_vals],
                "matches_smi": matches,
                "init_writes": [f"0x{v:x}" for v in init_writes_by_reg.get(rk, [])],
            })

            if len(q_vals) >= 2 and q_vals[0] and q_vals[1]:
                first_max = max(q_vals[0])
                second_max = max(q_vals[1])
                if first_max > 0 and second_max < first_max:
                    clears_on_read.append({
                        "bdf": bdf,
                        "offset": f"0x{off:06x}",
                        "ecc1_max": first_max,
                        "ecc2_max": second_max,
                    })

        if not exclusive_reads:
            classification = "interrupt_or_memory_counted"
        elif matched_any_nonzero:
            classification = "counter_candidates"
        else:
            classification = "addresses_only_unproven"

        die_reports[str(die)] = {
            "die": die,
            "bdf": expected_bdf,
            "pci_attributed": True,
            "classification": classification,
            "ecc_queries": len(ecc_phases),
            "temp_bar0_reads": len(temp_reads),
            "ecc_bar0_reads": len(all_ecc_reads),
            "ecc_exclusive_reads": len(exclusive_reads),
            "ecc_bar0_writes": [
                {
                    "bdf": bdf,
                    "offset": f"0x{off:06x}",
                    "subsystem": subsystem_of(off) or "OTHER",
                    "values": [f"0x{v:x}" for v in vals],
                }
                for (bdf, off), vals in sorted(ecc_writes_all.items())
            ],
            "ecc_other_device_accesses": ecc_other_device_accesses,
            "ecc_non_bar0_accesses": ecc_non_bar0_accesses,
            "candidates": candidates,
            "clears_on_read": clears_on_read,
            "smi": die_smi,
            "proven": False,
        }

    return {
        "schema": "nouveau-gk210-mmiotrace-1",
        "proven": False,
        "pci_devices": len(pcidevs),
        "unknown_opcodes": unknown_ops,
        "init_accesses": len(init_phase.accesses),
        "init_subsystem_writes": {
            sub: len(ws) for sub, ws in sorted(init_subsys_writes.items())
        },
        "init_writes_sample": {
            sub: ws[:16] for sub, ws in sorted(init_subsys_writes.items())
        },
        "dies": die_reports,
    }


def format_report(res: dict[str, Any]) -> str:
    lines = [
        "R470 mmiotrace ECC/InfoROM candidate extraction (unproven; hardware proof still required)",
        f"init accesses: {res['init_accesses']}, pcidevs: {res['pci_devices']}, unknown opcodes: {res['unknown_opcodes']}",
    ]
    if res["init_subsystem_writes"]:
        summary = ", ".join(f"{k}={v}" for k, v in res["init_subsystem_writes"].items())
        lines.append(f"init BAR0 subsystem writes: {summary}")
    for die_key, d in res["dies"].items():
        lines.append("")
        lines.append(
            f"die {die_key} [{d['bdf']}]: {d['classification']} "
            f"(ECC queries={d['ecc_queries']}, temp_reads={d['temp_bar0_reads']}, "
            f"ecc_exclusive_reads={d['ecc_exclusive_reads']}, ecc_writes={len(d['ecc_bar0_writes'])}, "
            f"other_dev_ignored={d['ecc_other_device_accesses']})"
        )
        if d["smi"]:
            lines.append(
                f"  nvidia-smi: pci={d['smi'].get('pci')} ecc={d['smi'].get('ecc_current')} "
                f"nonzero_counters={len(d['smi'].get('nonzero_counters', {}))}"
            )
        for c in d["candidates"]:
            matches = f" matches={c['matches_smi']}" if c["matches_smi"] else ""
            init_w = f" init_writes={c['init_writes']}" if c["init_writes"] else ""
            lines.append(
                f"  read {c['bdf']} {c['offset']} ({c['subsystem']}): "
                f"{c['values_per_query']}{matches}{init_w}"
            )
        for w in d["clears_on_read"]:
            lines.append(
                f"  WARNING clears_on_read: {w['bdf']} {w['offset']} "
                f"ecc1={w['ecc1_max']} -> ecc2={w['ecc2_max']}"
            )
        for wr in d["ecc_bar0_writes"]:
            lines.append(
                f"  write {wr['bdf']} {wr['offset']} ({wr['subsystem']}): {wr['values']}"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze R470 mmiotrace capture for GK210 ECC/InfoROM candidates")
    ap.add_argument("--json", action="store_true", help="emit structured JSON report")
    ap.add_argument("mmio", type=Path, help="path to r470.mmio")
    ap.add_argument("smi", type=Path, nargs="?", help="optional path to r470.txt (nvidia-smi output)")
    args = ap.parse_args(argv)
    try:
        mmio_text = args.mmio.read_text(encoding="utf-8", errors="strict")
        smi_text = args.smi.read_text(encoding="utf-8", errors="strict") if args.smi else None
        res = analyze(mmio_text, smi_text)
    except (OSError, UnicodeDecodeError, TraceError) as exc:
        print(f"mmiotrace.py: refused: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(format_report(res), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
