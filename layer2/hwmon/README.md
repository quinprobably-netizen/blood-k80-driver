# `layer2/hwmon`: K80 sensor reader and offline guard without NVML

`hwmon read` reads both dies once. `hwmon replay` runs a recording of such reads through a guard for heat, power and memory errors, and [remembers a trip](#the-latch). Both are offline tools: neither grants a lease or controls a card. The live watch is [layer2/supervisor](../supervisor/README.md), which uses this package's parsers and its guard.

## Reader

First NVML-independent Blood sensor reader for a dual-die Tesla K80 (GK210) under Linux `nouveau`. Reads captured Linux sysfs `hwmon` files strictly through `std.sys.Fs` for two distinct explicit PCI device directories—never scanning outside them, never defaulting to host `/sys`, never authorizing telemetry, and never writing a lease page.

### Linux 7.4-rc7 sysfs contract (verified against local reference tree)

Checked against `<linux-7.4-rc7>`:

| Attribute | Source | Format & unit |
|---|---|---|
| `<pci>/vendor` | `drivers/pci/pci-sysfs.c:52` | Exact `"0x%04x\n"`; must be `0x10de` (NVIDIA) |
| `<pci>/device` | `drivers/pci/pci-sysfs.c:53`, `nvkm/engine/device/pci.c:1390` | Exact `"0x%04x\n"`; must be `0x102d` (Tesla K80 / GK210) |
| `<pci>/hwmon/hwmon<N>` | `drivers/hwmon/hwmon.c:34,152,935` | Exactly one real directory per PCI dir, canonical `"hwmon%d"` (`0..=2147483647`), globally distinct across both dies |
| `<chip>/name` | `drivers/gpu/drm/nouveau/nouveau_hwmon.c:704`, `drivers/hwmon/hwmon.c:78` | Exact `"nouveau\n"` |
| `<chip>/temp1_input` | `nouveau_hwmon.c:213,366-370`, `hwmon.c:457`, `Documentation/ABI/testing/sysfs-class-hwmon` | Required canonical `"%lld\n"` in **millidegrees Celsius** (`1_000..=150_000`) |
| `<chip>/power1_input` | `nouveau_hwmon.c:222,240-254,503-509`, `nvkm/subdev/iccsense/base.c:59,70,92,110-128`, `sysfs-class-hwmon` | Optional canonical `"%lld\n"` in **microwatts** (`1_000_000..=300_000_000`). Created by `nouveau` only when `iccsense` finds valid rails; absent (`NotFound`) yields `None`/`null` (never faked as `0`) |
| `<chip>/power1_cap` | `sysfs-class-hwmon`, which allows it only for a cap that the hardware enforces | Optional, same format and range. `nouveau` has none |

### Fail-closed rules

- **Two distinct explicit PCI dirs**: duplicates, normalized path aliases, symlink aliases, and duplicate global `hwmon<N>` chip IDs fail closed.
- **Optional `--root` containment (`read_board_under`)**: lexically rejects paths outside `mock_root` before probing the filesystem, then rejects resolved symlink escapes outside `mock_root`.
- **No symlink attribute/dir traversal**: `hwmon/`, `hwmon<N>/`, `vendor`, `device`, `name`, `temp1_input`, `power1_input` and `power1_cap` must be real directories/regular files (`lstat` + `O_NOFOLLOW`), bounded to `4096` bytes (`PAGE_SIZE`), valid UTF-8, single trailing `\n`.
- **Strict Linux integers & ranges**: rejects empty files, missing `\n`, `\r\n`, whitespace, `+`, leading zeros, `-0`, floats, overflow, `0`, leaked negative `nouveau` errnos (e.g. `-19`, `-22` written via `*val = ret` in `nouveau_hwmon.c`), and unit mixups (raw °C `< 1000`, watts/milliwatts `< 1_000_000`, `0xff` = `255000` m°C).
- **Present-but-bad `power1_input` or `power1_cap` fails closed**: if the file exists (`lstat` != `NotFound`), any non-regular file, read error, bad syntax, `0`, negative, or out-of-range value fails the read instead of silently falling back to `None`.

### Explicit missing NVML safety capabilities

Every `BoardReport` sets `capabilities.telemetry_authorized = false` and explicitly lists missing NVML safety capabilities:

- `power_cap_enforcement`: missing unless both dies have `power1_cap`, which `nouveau` doesn't create.
- Never read by this package: `ecc_counters`, `retired_pages`, `clock_telemetry`, `throttle_reasons`, `compute_process_isolation`.
- `power_usage`: reported as `BothDies`, `SingleDieOnly` (adds `power_usage_incomplete_single_die`), or `Unsupported` (adds `power_usage`) based strictly on actual `power1_input` presence—never assumed unsupported and never faked as `0`.

### CLI

```sh
hwmon-reader read [--root MOCK_ROOT] [--pretty] DIE0_DIR DIE1_DIR
```

Exit codes: `0` valid JSON on stdout, `1` fail-closed error on stderr, `2` CLI usage error on stderr.

The optional sum adds two sensor readings. Whether the rails overlap, omit board components or use the correct calibration remains unmeasured. Do not use this number to enforce a cap. The sanity bounds are input checks and never grant permission to operate.

## Guard

```sh
hwmon-reader latch-init LATCH      # once for a card
hwmon-reader replay --root CAPTURE --config guard-no-ecc.json --latch LATCH \
    [--ecc ECC.jsonl] [--steps] [--pretty] 0000:03:00.0 0000:04:00.0
```

| Exit | Meaning |
|---|---|
| `0` | Nothing tripped. The report still says `"authorized": false` |
| `1` | A config, header or latch problem kept the replay from starting, or a clean result could not be saved or printed |
| `2` | Usage |
| `3` | Tripped now (`"verdict": "tripped"`) or earlier (`"latched"`). JSON on stdout, the cause on stderr |

### Input

**Sensor capture.** `CAPTURE/samples/000000/`, `000001/` and so on each hold both PCI device directories, read by the same code as `read`. The two die arguments are the paths inside every snapshot. They end in a PCI address, the lower one first, because each die has its own limits. `CAPTURE/trace.jsonl` has the times, one JSON object a line:

```json
{"schema":"k80-hwmon-trace/1","boot_id":"11111111-2222-4333-8444-555555555555","die0":"0000:03:00.0","die1":"0000:04:00.0"}
{"seq":0,"began_ns":5000000000,"ended_ns":5010000000}
{"seq":1,"began_ns":5100000000,"ended_ns":5110000000}
{"end_ns":5200000000,"records":2}
```

The times are `CLOCK_MONOTONIC` right before and right after both dies were read. The last line says when the capture ended. Without it, or with a wrong count, the capture was cut off and the guard trips.

The report describes the sensors by the first snapshot: `hwmon_missing` lists what that couldn't show, and `power_cap_enforced` says whether both dies had a `power1_cap` in it. Neither says anything about later snapshots. A cap that changes or goes away after that is a trip if the config relies on it.

**Memory-error capture.** nouveau has no ECC counters and no retired pages ([PATCH_SPEC](../nouveau-gk210/PATCH_SPEC.md) 2.4), so the guard never looks for them in sysfs. They come only from `--ecc`, a file that some other tool has to write:

```json
{"schema":"k80-ecc-capture/1","boot_id":"11111111-2222-4333-8444-555555555555","die0":"0000:03:00.0","die1":"0000:04:00.0","source":"what read the counters"}
{"at_ns":5000000000,"die0":{"volatile_corrected":0,"volatile_uncorrected":0,"lifetime_dram_corrected":0,"lifetime_dram_uncorrected":0,"retired_single_bit":0,"retired_double_bit":0,"retired_pending":0},"die1":{"volatile_corrected":0,"volatile_uncorrected":0,"lifetime_dram_corrected":1281,"lifetime_dram_uncorrected":161,"retired_single_bit":1,"retired_double_bit":7,"retired_pending":0}}
{"end_ns":5200000000,"records":1}
```

A counter the source doesn't have is `null` or left out. It is reported as missing, never as zero. Without `--ecc` the report says `"status": "missing"` and lists all 14. Nothing here writes this file yet, and `source` is repeated as `claimed_source` because nothing can check it.

### Limits

Every value is in the config. A value looser than the table is refused, so a config can only be stricter. `guard_check.py` compares both shipped configs with the Layer 1 sources they come from.

| A reading at or above | hold | trim | halve | stop | From |
|---|---|---|---|---|---|
| Hotter die, °C | 64 | 66 | 68 | 70 | [limits](../../sense/supervisor/limits.blood), [pace](../../sense/supervisor/pace.blood) |
| Die 0, W | 90 | 92 | 94.5 | 97 | the same, with the 92 W target |
| Die 1, W | 103 | 105 | 108.5 | 111 | the same, with the 105 W target |
| Both dies, W | 193 | 197 | 202 | 207 | the same |

| Key | Value | Bound |
|---|---|---|
| `stale_ms` | 450 | at most 450 |
| `step_ms`, `settle_ms` | 500, 2500 | at least that |
| `warm_samples` | 8 | at least 8 |
| `start_pace_percent`, `max_pace_percent` | 30, 44 | at most that |
| `corrected_rise_max` | 0 | at most 8, the most a boot was ever allowed on Layer 1 |
| `enforced_cap` | not set | at most the 103 W and 117 W that R470 enforced |

- [guard-camp2-card.json](guard-camp2-card.json) requires the ECC capture and has the [Camp 2](../../camp2/README.md) counts of that one card as its baseline. Another card needs its own.
- [guard-no-ecc.json](guard-no-ecc.json) has the same limits and doesn't require one.

These limits were measured on one card, under R470, with NVML's sensors. That they fit nouveau's sensors or another card is not shown.

### Pace

The answer to every sample is a percentage in Layer 1's unit. It starts at 0, and becomes 30 after eight samples in a row below every `hold` value.

- **trim** takes 2 points, **halve** takes half, both down to 5 at the lowest. A cut applies at once when a reading enters the zone from below, then once every `step_ms`.
- **hold** keeps the pace and restarts the settling time.
- It rises by 1 point every `step_ms`, only after `settle_ms` with every reading below `hold`. So a die that was halved at 68 °C has to stay below 64 °C for 2.5 s first.

This is a simpler controller than Layer 1's `pace()`. It has no smoothing and no power probe, which is why it stops at 44, the pace Layer 1 lets any work start with.

### What trips it

| Reason | When |
|---|---|
| `overheated`, `die_power`, `board_power` | A `stop` value is reached |
| `sample_stale`, `sample_gap` | Reading both dies took `stale_ms`, or that long passed from the start of one sample to the end of the next or of the trace |
| `clock_regressed` | A time is before the one it follows |
| `sensor_failed` | The reader refused the snapshot, or it is a link or another device |
| `identity_changed` | The hwmon number changed, so nouveau started again |
| `power_unsupported` | A die has no `power1_input`. Its budget can't be checked |
| `cap_unsupported` | `require_enforced_cap` is true and a die has no `power1_cap`. nouveau has none, so such a policy can't be met with it |
| `cap_changed` | `require_enforced_cap` is true and a cap differs from `enforced_cap`, in either direction |
| `trace_broken`, `ecc_broken` | A line is malformed, missing or out of order |
| `ecc_missing`, `ecc_stale`, `ecc_lost` | A required counter isn't there, the last record is `stale_ms` old, or a counter disappeared |
| `ecc_rose` | An uncorrected, retired or pending count is above its baseline, or a corrected one by more than allowed |
| `ecc_regressed` | A count is below its baseline or below the record before |
| `interrupted`, `latch_unreadable` | See below |

An interval of `stale_ms` or more between consecutive ECC records trips the guard even if it falls between sensor samples. The guard checks ECC freshness at the end of the trace using records through that instant. It also judges records after the trace for faults. A later record cannot repair a stale reading. An ECC file that is given has to start before the first sample ends and keep up, even if the config doesn't require it.

### The latch

The first fault is final. Every later sample gets 0 and isn't read. The latch file then makes every later replay on it answer `latched` with the first cause, whatever the new input is.

- A missing latch is an error, so a mistyped path isn't a fresh start. `latch-init` never overwrites a file.
- The file says `replaying` before the first sample is read. A replay that was killed or couldn't save its result leaves that behind, and it counts as a trip.
- An unreadable or malformed latch counts as tripped.
- Writes are flushed with their directory. `LATCH.lock` keeps two replays apart and stays there.

No command clears a trip. A person looks at the cause, moves the file away and runs `latch-init` again.

### Not covered

- **Live use.** `replay` refuses a root below `/sys`, `/proc` or `/dev`. The clock, the lease page and a process that survives a hanging driver are in [layer2/supervisor](../supervisor/README.md).
- **A frozen sensor.** A value that never changes looks like a steady one.
- **Which card it is.** hwmon shows no serial number. The wrong baseline is only noticed if the counts differ.
- **Power the sensors don't see.** The board limit is on the sum of both sensors, not on the board. See the note at the end of [Reader](#reader).

## Checks

```sh
bash check.sh --release
OUT=DIR bash check.sh --release   # keeps the binary, its SHA-256 and the configs
bash check.sh --mutants
```

The release check runs all tests, the reader's CLI fixtures, the guard's CLI with a kill in the middle, and 150 random traces against a second implementation of the policy in Python. It builds twice from different directories and compares the bytes. [release.log](release.log) and [mutants.log](mutants.log) have the last runs.
