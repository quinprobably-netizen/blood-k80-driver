# Can this nouveau feed the live supervisor?

No. The supervisor wants `power1_cap` and the nine values of `memory_health` from the kernel, for each die. In Linux 7.4-rc7 with [gk210-bringup.patch](../gk210-bringup.patch) none of the ten has a source. The registers behind them are not in any public description that was found, so a patch that shows these values would be made of guesses. There is none here.

- `gate.py` looks for each value in the source and refuses. It has no status for yes.
- `check.sh` checks that the refusal is justified: the quotes in this file, the gate, every place where nouveau makes a file, and nouveau's own code on an invented card. A pass does not mean that telemetry works.

**No module has been proven on a GK210**, and nothing here has run on a card. So there is no build ID for a live policy of the supervisor.

```sh
python3 -IB gate.py <linux-7.4-rc7> ../gk210-bringup.patch    # prints report.txt
KERNEL=<linux-7.4-rc7> ./check.sh   # 15 seconds
KERNEL=<linux-7.4-rc7> ./check.sh --mutants   # a minute. The last run is in telemetry.log
```

| Status of `gate.py` | |
|---|---|
| 3 | Refused. Each value without a source is `missing`. A candidate for one is `unproven`, however complete it looks |
| 1 | No answer. There is no source, a patch does not apply, or a search does not find what has to be there |
| 2 | Usage |

It reads source and does not know which module is loaded. For a source other than the pinned one it prints `NOT AUDITED`. The answer is still no, and the list is then only a hint.

## What is there

| File | Where it comes from | It exists if |
|---|---|---|
| `temp1_input` | Register 0x20400, at every read | fuse 0x1a8 is 1 |
| `power1_input` | Voltage and current of each rail over I2C, at every read | the VBIOS names power sensors, all of them are an INA209, INA219 or INA3221, and they answer at load |
| `power1_crit` | A number from the VBIOS | the VBIOS also has a power budget |

`power1_max`, `power1_cap_max` and `power1_cap` never exist. Whether the VBIOS of a K80 has the tables for the other two is not known.

A reader has to expect this:

- **A failed read is not an error.** It prints a negative number, `-22` if a sensor does not answer and `-19` if the card is gone. A rail's voltage times its current can also overflow and come out negative: at 12 V from 179 mV over the shunt (INA209, INA219), or when an idle rail reads just below zero. The supervisor's check of the range has to stay.
- **The power can be too low.** A rail that the VBIOS describes only in part, for example without its resistor, is left out, and nothing says so. Compare with a meter at the wall first (PATCH_SPEC.md, section 7, step 1).
- **The power can be older than the read.** The sensor averages, for as long as the VBIOS says. nouveau writes that setting to the sensor at load, and `iccsense=trace` logs it as `write config of extdev`. `update_interval` is always 1000 and says nothing about it.
- **`power1_crit` limits nothing.** Nothing compares it with the power. nouveau passes on the number from the VBIOS as it is. envytools prints the same table in milliwatts, so the file is probably 1000 times too small for hwmon's microwatts.
- **Heat.** At the shutdown threshold (`temp1_emergency`) nouveau powers off the whole computer. At the downclock threshold (`temp1_max`) it writes a line to the log and does nothing else.
- **The kernel needs `CONFIG_HWMON`.** nouveau also builds without it, and then has none of these files. Both [the build check](../link.sh) and [the spare kernel procedure](../PATCH_SPEC.md#41-the-kernel) require it.

## What is missing

**`power1_cap`** is a limit in microwatts that something enforces. nouveau would need a clock that it can lower, a comparison of the power with the limit, and only then the file. It has none of the three. The kernel allows the file only for a cap that the hardware enforces, so a limit that the supervisor keeps by pacing its work must not be shown there. A limiter in the card itself could replace the first two. envytools describes one for chips before GF100, partly by guess, and none for Kepler. nouveau uses none, and the gate does not look for one.

**`memory_health`** is one file per die, next to the PCI device's other files. Its form is the supervisor's (`layer2/supervisor/README.md`, Track 5a). It starts with `abi 1` and `sampled_ns`, which is `ktime_get_ns()` right before the first live value is read. The other nine lines are of three kinds:

| Kind | Lines | What they say |
|---|---|---|
| Live. The die is asked at every read | `ecc_enabled`, `volatile_corrected`, `volatile_uncorrected` | How the memory is now. Nothing else in the file does |
| Record. The InfoROM keeps it, whatever driver is loaded | `lifetime_dram_corrected`, `lifetime_dram_uncorrected`, `retired_single_bit`, `retired_double_bit` | What has happened before. NVIDIA's driver writes it. Under nouveau it stays the same whatever the memory does. A baseline to compare with, and no sign of health |
| Driver. nouveau's own state, looked up at every read | `retired_pending`, `retired_excluded` | Whether bad pages are out of use |

If one value cannot be had, reading the file is an error. No value is 0 because it is unknown.

What nouveau does today:

- **L2:** an ECC error is written to the log and cleared. Corrected or not, it is not counted. nouveau does not set whether the interrupt comes at all.
- **Shader units:** both ECC interrupts are left switched off.
- **Video memory:** an interrupt gives a debug line. It is not decoded, counted or cleared.
- **InfoROM:** nothing reads it. So nothing keeps a page that R470 retired from being handed out again.
- **Ioctls** are no way around this. nouveau does not read registers for user space on request.

Linux has a common interface for error counts, `drm-ras`, which nouveau does not use. It could carry the two counts. It has no place for the ECC mode, the pages or the time, and a driver may leave out a count without an error. So the file is the better fit for a supervisor that has to stop when anything is missing.

## What would prove a module

A proof is for one build of the module and for each die, and its log goes into this directory. The source of the value then comes as a patch of its own, and `gate.py`, `report.txt` and this file change in the same reviewed commit. The gate has no option that turns it off.

| Value | Proven when |
|---|---|
| All | Two reads have different `sampled_ns`, and both ask the card. If a register, the I2C bus or the InfoROM does not answer, the read is an error |
| `volatile_corrected`, `volatile_uncorrected` | 1. The source is known from R470: registers that hold the count `nvidia-smi` shows for that die, at two moments when it is not the same, or the interrupts that R470 counts. 2. nouveau uses the same source, after the setup for ECC that R470 does at load. 3. At least one error is counted while nouveau is loaded, and an interrupt in the log goes with it. 4. A read does not clear them |
| `ecc_enabled` | It says the same as R470 on that die, once with ECC on and once with it off. The card keeps the setting, so switching it requires explicit operator approval |
| `lifetime_dram_*`, `retired_single_bit`, `retired_double_bit` | On a die with a count above 0 and a retired page, nouveau reads the same counts, addresses and causes as `nvidia-smi`. A record that is missing or has a wrong checksum is an error |
| `retired_excluded` | It is counted in the allocator and not copied from the list. When all of the video memory is handed out, no block touches one of the listed pages of 64 KiB. The first 256 KiB and the last 1 MiB are kept for the VGA and the VBIOS, so a page in there is not out of use |
| `retired_pending` | nouveau gets the address from the interrupt and marks the page: at the first double-bit error, or at the second single-bit error in the same place. It stays pending until a load has excluded it, so the mark has to outlive the module. Comparing the record with the allocator is not enough, because nouveau adds nothing to the record. 0 is allowed if the list has been read, all of it is excluded and no page has been marked since |
| `power1_cap` | Under a steady load, a meter outside the card shows the power go below the cap when the cap is set below the load, and follow it when it is changed. The file reads back what is enforced, and it is gone when nothing enforces it |

**A counter that stays at 0 proves nothing.** A healthy card may never count an error, and then its counters stay unproven. In the same way a card without a retired page cannot prove the four values about pages.

## The next step on hardware

On the spare K80 and never on the production R470 host, with explicit operator approval to this step and the gates of PATCH_SPEC.md, section 3. It uses R470 and no nouveau, and it changes no setting of the card. Section 4.2, step 1, loads R470 once anyway.

**1. The record, for each die.** This is the baseline, and it shows whether this card can prove anything. Prefer a spare that has a retired page and counts above 0.

```sh
nvidia-smi -q > before.txt
nvidia-smi --query-retired-pages=gpu_uuid,retired_pages.address,retired_pages.cause --format=csv > pages.csv
```

**2. A trace of R470's register accesses,** from before it is loaded until both dies have been asked for their counts. The kernel has to be one that R470 builds on, with `CONFIG_MMIOTRACE=y`. The one in section 4.1 has no mmiotrace. As root:

```sh
cd /sys/kernel/tracing
echo 128000 > buffer_size_kb
echo mmiotrace > current_tracer          # leaves one CPU online
cat trace_pipe > ~/r470.mmio &
modprobe nvidia
nvidia-smi -pm 1                         # both dies start now and stay up, so that it is not part of a query
for die in 0 1; do
  for what in TEMPERATURE ECC ECC; do
    echo "die $die $what" > trace_marker
    nvidia-smi -i $die -q -d $what
  done
done > ~/r470.txt
echo end > trace_marker
echo nop > current_tracer
grep -i lost ~/r470.mmio                 # has to find nothing
```

| Compared with the temperature query, the ECC queries | Then |
|---|---|
| read more registers, and these hold what `nvidia-smi` shows | Candidates for the counters. The writes before the first marker show how they are switched on. On to the proof above |
| read more registers, and everything is 0 | Addresses, and no proof |
| read nothing more | R470 counts in memory, probably from interrupts. nouveau would have to do the same, and the writes before the first marker show which interrupts it needs |

R470 may read the InfoROM through one of the card's own processors. That is a guess. The trace would then not show its format, and the record stays missing.

**3. L2.1 as planned,** with `iccsense=trace` added to `debug=`. It shows whether this VBIOS has power sensors, how many rails, and how long they average.

There is no short step to `power1_cap`. Clocks, cutback and cap (section 7, steps 4 to 6) come first. The supervisor is step 3 there, but it wants the cap, so it cannot go live before step 6.

## What has not been checked

- Anything on a card.
- Where a GK210 keeps its counts, its ECC mode and its InfoROM. These public sources do not say, as of 28 December 2026:
  - envytools, all of it: the names of the two shader interrupts and nothing more about ECC on Kepler.
  - NVIDIA's open-gpu-doc: register manuals from Volta on.
  - NVIDIA's open kernel modules: of Kepler's registers only the timer, and of the ECC record in an InfoROM only the version for NVSwitch.
  - NVIDIA's headers for the GK20A (fb, gr, ltc, mc, pwr, therm): no ECC. The one for its fuses could not be fetched.
- The rule for retired pages, their 64 KiB and what the InfoROM keeps are from NVIDIA's "Dynamic Page Retirement for Turing and Earlier GPUs".
- Kernels other than 7.4-rc7.

## Lines

`check.sh` looks these up in the unpatched tree. `report.txt` has the numbers after the patch.

| Line | Says |
|---|---|
| `nouveau_hwmon.c:231` | `HWMON_P_CAP_MAX` |
| `nouveau_hwmon.c:258` | `case hwmon_power_max:` |
| `nouveau_hwmon.c:356` | `*val = 1000;` |
| `nouveau_hwmon.c:381` | `*val = ret < 0 ? ret : (ret * 1000);` |
| `nouveau_hwmon.c:508` | `*val = nvkm_iccsense_read_all(iccsense);` |
| `nouveau_hwmon.c:514` | `*val = iccsense->power_w_crit;` |
| `drivers/hwmon/hwmon.c:457` | `return sysfs_emit(buf, "%lld\n", val64);` |
| `nvkm/subdev/therm/g84.c:34` | `if (nvkm_fuse_read(device->fuse, 0x1a8) == 1)` |
| `nvkm/subdev/therm/g84.c:35` | `return nvkm_rd32(device, 0x20400);` |
| `nvkm/subdev/therm/gk104.c:100` | `.temp_get = g84_temp_get,` |
| `nvkm/subdev/therm/temp.c:76` | `orderly_poweroff(true);` |
| `nvkm/subdev/therm/temp.c:111` | `if (therm->emergency.downclock)` |
| `nvkm/subdev/iccsense/base.c:57` | `return -EINVAL;` |
| `nvkm/subdev/iccsense/base.c:62` | `return vbus * vshunt * lsb / shunt;` |
| `nvkm/subdev/iccsense/base.c:105` | `nv_wr16i2cr(sensor->i2c, sensor->addr, 0x00, sensor->config);` |
| `nvkm/subdev/iccsense/base.c:234` | `iccsense->power_w_crit = entry.max_w;` |
| `nvkm/subdev/iccsense/base.c:265` | `if (!res->mohm` |
| `nvkm/subdev/clk/base.c:554` | `nvkm_clk_tstate(struct nvkm_clk *clk, u8 temp)` |
| `nvkm/subdev/ltc/gf100.c:83` | `"ECC_SEC_ERROR"` |
| `nvkm/subdev/ltc/gf100.c:84` | `"ECC_DED_ERROR"` |
| `nvkm/subdev/ltc/gf100.c:104` | `nvkm_error(subdev, "LTC%d_LTS%d: %08x [%s]\n", c, s, stat, msg);` |
| `nvkm/subdev/ltc/gf100.c:107` | `nvkm_wr32(device, base + 0x020, intr);` |
| `nvkm/subdev/ltc/gk104.c:41` | `.init = gk104_ltc_init,` |
| `nvkm/engine/gr/gf100.c:1289` | `{ 0x20000000, "ECC_SEC_ERROR" },` |
| `nvkm/engine/gr/gf100.c:1290` | `{ 0x40000000, "ECC_DED_ERROR" },` |
| `nvkm/engine/gr/gf100.c:2220` | `0x64c), 0x0000000f);` |
| `nvkm/engine/gr/gk110b.c:120` | `.init_shader_exceptions = gf100_gr_init_shader_exceptions,` |
| `nvkm/subdev/fb/gf100.c:39` | `nvkm_debug(subdev, "PFFB intr\n");` |
| `nvkm/subdev/fb/gf100.c:41` | `nvkm_debug(subdev, "PBFB intr\n");` |
| `nvkm/subdev/fb/gk110.c:61` | `.intr = gf100_fb_intr,` |
| `nvkm/subdev/fb/ramgf100.c:497` | `( 256 * 1024); /* vga memory */` |
| `nvkm/subdev/fb/ramgf100.c:498` | `(1024 * 1024); /* vbios etc */` |
| `nvkm/subdev/fb/ramgf100.c:555` | `ret = nvkm_mm_init(&ram->vram, NVKM_RAM_MM_NORMAL,` |
| `nvkm/core/ioctl.c:194` | `return -ENOSYS;` |
| `include/drm/drm_ras.h:53` | `drm_ras should silently skip this entry` |
| `Documentation/ABI/testing/sysfs-class-hwmon:870` | `files only appear if the cap is known to be` |
| `Documentation/trace/mmiotrace.rst:29` | `takes all but one CPU off-line` |
| `Documentation/trace/mmiotrace.rst:67` | `Mmiotrace will only catch MMIO` |
