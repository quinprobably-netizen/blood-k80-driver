# nouveau on GK210: the patch, and how to try it on a spare K80

**Nothing here runs on the production R470 host.** Not the kernel, not the module, not a probe. Everything below is for one spare Tesla K80 in a test machine of its own, and starts only after explicit operator approval for that session. No K80 has seen any of it so far.

Base: Linux 7.4-rc7. Paths are below `drivers/gpu/drm/nouveau/`. [check.sh](check.sh) compares every line in the tables with a source tree, so a wrong number fails the check.

## 1. What has been checked

| Checked, offline | Not checked |
|---|---|
| The patch applies without fuzz and comes off again. A diskless QEMU guest booted and registered the PCI driver | Real GK210 probe, interrupts, DMA, cooling or recovery |
| `check.sh` compiles the affected files. [link.sh](link.sh) separately builds the kernel and modules from a pinned tarball with Clang, checks modpost and resolves every strong import against Module.symvers. [Compact](link.log) and [diagnostic](diagnostics.log) builds resolved 539 and 581 imports respectively | GCC, the actual spare machine configuration and firmware compatibility |
| The changed functions, cut out of the source and run against stand-ins, stock and patched ([behaviour.c](reference/behaviour.c), [retire.c](reference/retire.c)). `check.sh --mutants` plants 50 mistakes there, all are noticed | Locks, interrupts, threads and memory order of a real kernel. Whether the card behaves like the model in `retire.c` |
| `queue/` publishes no wrong output against a model of stock and of patched nouveau | That a GK210 takes GK110B's tables, microcode or power-up sequence |

The brief said that only kernel headers are on this machine. There is a full 7.4-rc7 tree, `<linux-7.4-rc7>`, whose nouveau is the same as in the release tarball beside it. The check reads it and changes nothing there. Without it the check says SKIPPED.

## 2. The patch

### 2.1 Know the chip

| Line | Says |
|---|---|
| `nvkm/engine/device/base.c:1770` | `nvf1_chipset = {` |
| `nvkm/engine/device/base.c:1806` | `nv106_chipset = {` |
| `nvkm/engine/device/base.c:3323` | `case 0x0f1: device->chip = &nvf1_chipset; break;` |
| `nvkm/engine/device/base.c:3366` | `"unknown chipset (%08x)\n"` |
| `nvkm/engine/device/base.c:3193` | `"NvChipset"` |
| `nvkm/engine/device/pci.c:1390` | `"Tesla K80"` |
| `nvkm/subdev/clk/base.c:614` | `freq unknown` |
| `nouveau_display.c:699` | `/* no display hw */` |
| `nvkm/engine/fifo/gk110.c:124` | `KEPLER_CHANNEL_GPFIFO_B` |
| `nvkm/engine/gr/gk110b.c:137` | `KEPLER_COMPUTE_B` |
| `nvkm/engine/gr/gk110b.c:126` | `gk110_gr_fecs_ucode` |
| `nvkm/engine/gr/gk110b.c:131` | `gk110b_grctx` |
| `nvkm/engine/gr/gk110b.c:34` | `gk110b_gr_init_l1c_0[]` |
| `nvkm/engine/gr/gf100.c:2097` | `nvkm_pmu_pgob` |
| `nvkm/subdev/pmu/gk110.c:32` | `gk110_pmu_pgob` |
| `nvkm/subdev/fb/gk110.c:63` | `.ram_new = gk104_ram_new,` |
| `nvkm/subdev/fb/ramgk104.c:1397` | `gk104_ram_init(struct nvkm_ram *ram)` |
| `nvkm/subdev/devinit/gf100.c:102` | `base->post = ((nvkm_rd32(device, 0x2240c) & BIT(1)) == 0);` |

`nvf2_chipset` goes before `nv106_chipset`, and `case 0x0f2` behind `case 0x0f1`. It is GK110B's table without `.clk`, `.disp`, `.mxm` and the three video engines.

- **`.clk` is left out on purpose.** Its `.init` reads every clock domain and refuses the device if one is unknown. And while it is absent, nothing in nouveau can change a clock, whatever is written to debugfs. The card stays at the clocks its VBIOS set. L2.3 puts it back.
- **`.disp`** absent is a case nouveau handles: it calls the device headless.
- **`.pmu` stays**, because GR's start calls `nvkm_pmu_pgob()`, which powers the units up. The register sequence is GK110's.

What may be wrong for GK210, most likely first. All of it is taken from GK110B without evidence:

1. The register lists and the context template for shader units and L1. GK210 has twice the register file and more shared memory in each unit, and these lists program both.
2. The context switch microcode (`gk110_gr_fecs_ucode`).
3. The power-up sequence in `gk110_pmu_pgob()`. Each of its 16 steps waits for up to 2 s, and a timeout is not reported.
4. Memory init and GDDR5 training (`gk104_ram_init`, wired via `gk110_fb_new` -> `gk104_ram_new`). Even with `.clk` omitted, `nvkm_fb_init` runs `gk104_ram_init()` unconditionally at module load, executing VBIOS `rammap` scripts and writing GDDR5 link-training registers (`0x10f900..0x10f968`). If GK210's VBIOS `rammap`/timing/PLL tables differ, `gk104_ram_new_` fails probe or leaves VRAM unstable. Also check ECC-adjusted memory size (see 4.3).
5. Headless VBIOS POST detection (`gf100_devinit_preinit`). With `.disp` absent, if the K80 VBIOS did not set `0x2240c & BIT(1)`, the VGA fallback check is skipped and `base->post` stays `true`, causing nouveau to re-run VBIOS POST scripts on an already-initialized card. Always inspect `devinit=debug` in the L2.1 log before trusting the load.

`nouveau.config=NvChipset=0xf1` applies to every NVIDIA card in the machine, invents a chip revision, and brings `.clk` back. The Blood queue refuses that override. It requires 10de:102d, chipset 0xf2 and 13 shader units before creating a channel.

### 2.2 End the channel on an error in PGRAPH

| Line | Says |
|---|---|
| `nvkm/engine/gr/gf100.c:1607` | `gf100_gr_intr(struct nvkm_inth *inth)` |
| `nvkm/engine/gr/gf100.c:1625` | `chan = nvkm_chan_get_inst(` |
| `nvkm/engine/gr/gf100.c:1647` | `ILLEGAL_MTHD ch` |
| `nvkm/engine/gr/gf100.c:1657` | `ILLEGAL_CLASS ch` |
| `nvkm/engine/gr/gf100.c:1667` | `DATA_ERROR %08x` |
| `nvkm/engine/gr/gf100.c:1676` | `TRAP ch` |
| `nvkm/engine/gr/gf100.c:1694` | `nvkm_wr32(device, 0x400500, 0x00010001);` |
| `nvkm/engine/gr/gf100.c:2639` | `gr->func = fwif->func;` |
| `nvkm/engine/gr/gf100.h:84` | `bool firmware;` |
| `nvkm/engine/fifo/gf100.c:343` | `nvkm_chan_error(chan, true);` |
| `nvkm/engine/fifo/gf100.c:602` | `nvkm_runl_rc_cgrp(chan->cgrp);` |
| `nvkm/engine/fifo/chan.c:227` | `nvkm_chan_error(struct nvkm_chan *chan, bool preempt)` |
| `nouveau_chan.c:46` | `atomic_set(&chan->killed, 1);` |
| `nouveau_chan.c:48` | `nouveau_fence_context_kill(chan->fence, -ENODEV);` |
| `nouveau_drm.c:1309` | `nouveau_abi16_fini(cli->abi16);` |
| `nouveau_exec.c:379` | `if (unlikely(atomic_read(&chan->killed)))` |
| `nvkm/engine/gr/gf100.c:2390` | `nvkm_wr32(device, 0x40013c, 0xffffffff);` |

A stock nouveau logs the four errors, acknowledges them and writes 0x400500, and PGRAPH goes on with the same channel. The fence behind the broken work arrives as if nothing had happened. Host errors (`fifo/gf100.c:343`) and page faults (`:602`) do end the channel already.

The patch notes that one of the four, or an interrupt bit nobody knows, was there, and calls `nvkm_chan_error(chan, true)` before that write. That call stops the channel, asks for a preemption, and sets `chan->killed` before it returns. From then on `EXEC` answers `ENODEV`, which is what `queue.Nouveau.health` asks for. The function already holds the lock of the channel's group there, just as `gf100_runq_intr()` does when it makes the same call.

| Case | Channel |
|---|---|
| Trap, refused class, data error, unknown bit | ends |
| Refused method that the kernel then plays itself (`gf100_gr_mthd_sw`) | goes on |
| Notifier (bit 0), context switch unit (bit 19) | goes on, the latter is in the log |
| Any error while no channel is known | nothing to end. Only the log has it, with `ch -1` |

`NvGrTrapKill` is on for 0xf2 and off for every other chip. `nouveau.config=NvGrTrapKill=0` gives the stock behaviour on the same kernel.

`EXEC` waits for PGRAPH before it answers. The number that says a launch is over may reach the CPU before the interrupt of a trap in that launch has been handled. So with `NvGrTrapKill`, `EXEC` first looks at 0x400100, under the lock that interrupt handlers run under. Zero there means that every interrupt raised so far has been handled, and that `killed` is set if it had to be. After 2 s without a zero the answer is `EBUSY`, which is not a clean bill either.

This does not cover a trap that PGRAPH raises only after the number has been written. Probe 7b in section 6 measures whether there are any.

#### When the fences of an ended channel signal

| Line | Says |
|---|---|
| `nouveau_fence.c:79` | `nouveau_fence_context_kill(struct nouveau_fence_chan *fctx, int error)` |
| `nouveau_fence.c:468` | `ret = (int)(fctx->read(chan) - fence->base.seqno) >= 0;` |
| `nouveau_exec.c:138` | `nv50cal_space` |
| `nouveau_exec.c:192` | `return DRM_GPU_SCHED_STAT_RESET;` |
| `nouveau_sched.c:378` | `drm_sched_stop(sched, sched_job);` |
| `nouveau_sched.c:385` | `drm_sched_start(sched, 0);` |
| `nouveau_chan.c:102` | `nouveau_fence(chan->cli->drm)->context_del(chan);` |
| `nouveau_chan.c:111` | `nvif_object_dtor(&chan->user);` |
| `nv84_fence.c:118` | `nouveau_bo_wr32(priv->bo, nv84_fence_chid(chan) * 16 / 4, fctx->base.sequence);` |
| `nvkm/engine/fifo/chan.c:136` | `nvkm_chan_preempt_locked(struct nvkm_chan *chan, bool wait)` |
| `nvkm/engine/fifo/chan.c:188` | `nvkm_chan_preempt_locked(chan, true);` |
| `nvkm/engine/fifo/runl.c:147` | `if (atomic_cmpxchg(&cgrp->rc, NVKM_CGRP_RC_NONE, NVKM_CGRP_RC_PENDING) != NVKM_CGRP_RC_NONE)` |
| `nvkm/engine/fifo/runl.c:249` | `nvkm_runl_preempt_wait(struct nvkm_runl *runl)` |
| `nvkm/engine/fifo/gf100.c:372` | `0x002634) & 0x00100000;` |
| `nvkm/engine/fifo/gk104.c:219` | `0x002640 + (engn->id * 0x08));` |
| `nvkm/engine/fifo/gk104.c:258` | `gk104_engn_cxid(struct nvkm_engn *engn, bool *cgid)` |
| `nvkm/engine/fifo/ga100.c:135` | `case 5 /*    SAVE */: return (stat & 0x00000fff);` |

`GEM_CPU_PREP`, TTM and the scheduler take a signaled fence as a promise that the card no longer touches the job's memory. Stock nouveau breaks it in three places:

- **At the error.** `nvkm_chan_error()` asks for a preemption in an interrupt and does not wait for it. The fences signal right there, while other warps of the launch still write.
- **At a job timeout.** Nobody stops the channel. `drm_sched_stop()` drops the fences of the card and `drm_sched_start()` then finishes every job.
- **When the channel is closed.** The last number is written and the fences signal before the channel is taken off, and `nvkm_chan_remove()` ignores a preemption that failed.

With part 4 the error only marks the channel. `EXEC` says `ENODEV` from that moment, as before. A work item then takes the channel off the card and signals the fences, with `ENODEV` and in order, once all of this holds:

1. The channel is stopped, and a recovery that was due has run. After a page fault that resets the engine.
2. The preemption has completed: 0x2634 bit 20 is clear.
3. Every engine on the runlist has let go. 0x2634 is one register for all channels, and interrupt handlers write it too, so point 2 may be about somebody else's preemption.

Point 3 is a look of its own at 0x2640 (`gk104_engn_left()`), because `gk104_engn_cxid()` is too generous for it:

| Status | Taken as |
|---|---|
| `ffffffff` or `bad.....` | No answer. `cxid` would read group 4095 out of the first |
| A switch under way (bit 15) | Not yet. It is asked again for up to 10 s. `cxid` names one of the two channels, and GK104's and GA100's code read the same bits the other way round |
| Busy, faulted or with a context, and the number is this channel or its group | Still there |
| The same with another number, or nothing of the kind | Gone |

If one of the three fails, the fences stay open, the memory stays where it is, and it is tried again a second later without end. The log then has `channel N may still be running (E), its memory stays busy`: -110 for a preemption that did not complete, -16 for a recovery that is still due or an engine that has the channel, -11 for a switch that does not end, -5 for a status that is none.

What else had to change for that to hold:

- The number that the card writes no longer counts once the channel is marked. It is read before the mark, and the mark is set before 0x400500 lets PGRAPH go on. A job that had finished well just before the trap may get `ENODEV` as well.
- A timeout of an `EXEC` job ends the channel and leaves its jobs with the scheduler, which asks again after 10 s.
- A job that cannot be sent ends the channel, and its fence waits in line. A buffer keeps only the last fence of a channel. Had that one failed at once, the buffer would look idle under an earlier job.
- Closing a channel waits for the same proof first. If it never comes, `close`, process exit and `rmmod` do not return, and only the power switch helps.

All of this holds with `NvGrTrapKill=0` too, and for every chip whose channels nvkm can preempt. The others are taken at their word, as before. `gk104_engn_left()` is there from GK104 to GP10x. The rest ask `.chsw` and `.cxid`, which is weaker: on Ampere, which has no `.chsw`, a status of ones just after a preemption would still pass.

**What is still open:**

- That GK210's 0x2634 and 0x2640 mean what they mean on GK110. If the status went on naming a channel after its preemption, every close would hang. The first clean `modprobe -r` in 4.3 answers that.
- That no write of the channel is under way when the preemption completes. Nothing here flushes L2 or posted writes on PCIe. nvkm trusts the same when it removes a channel. Row 10 of section 6 measures it, and until then `intel_iommu=on` and no other user of the card's memory stay a condition.
- The PBDMA has no look of its own. Point 2 has to cover it.
- A group gets one recovery (`runl.c:147`). If the engine then still does not let go, nothing resets it a second time, and the memory stays busy until the power is off.
- Between a page fault and its recovery `EXEC` can still say 0. The fences do not signal in that time.
- Work sent through the old pushbuf ioctl or by nouveau's own copies gets an error at once if its channel ends between sending and fencing, as before.
- Two of stock's waits give up when the kernel is out of memory: a freed buffer whose fences cannot be copied after 30 s (`ttm_bo_release()`), and an unmap outside of `VM_BIND` after 2 s (`nouveau_gem_object_unmap()`).
- An error while a channel is still being set up is not ordered against that, as before.
- The retries do not keep the card awake. If it is suspended meanwhile, its registers cannot be read and the memory stays busy. 4.3 loads with `runpm=0`.

### 2.3 Report a mapping that failed

| Line | Says |
|---|---|
| `nouveau_uvmm.c:845` | `op_map(struct nouveau_uvma *uvma)` |
| `nouveau_uvmm.c:852` | `nouveau_uvma_map(uvma, nouveau_mem(nvbo->bo.resource));` |
| `nouveau_uvmm.c:856` | `op_unmap(struct drm_gpuva_op_unmap *u)` |
| `nouveau_uvmm.c:867` | `op_unmap_range(struct drm_gpuva_op_unmap *u,` |
| `nouveau_uvmm.c:879` | `op_remap(struct drm_gpuva_op_remap *r,` |
| `nouveau_uvmm.c:897` | `nouveau_uvmm_sm(struct nouveau_uvmm *uvmm,` |
| `nouveau_uvmm.c:1554` | `bind job failed` |
| `nouveau_uvmm.c:1737` | `ret = nouveau_job_submit(&job->base);` |
| `nouveau_uvmm.c:980` | `nouveau_uvma_vmm_put(uvma);` |
| `nouveau_uvmm.c:1852` | `nouveau_uvma_map(uvma, mem);` |
| `nouveau_sched.c:335` | `dma_fence_wait(done_fence, false);` |
| `nouveau_exec.c:279` | `ret = nouveau_job_submit(&job->base);` |
| `nvkm/subdev/mmu/uvmm.c:390` | `nvkm_uvmm_mthd_raw_map(` |
| `nvkm/subdev/mmu/vmm.c:1515` | `overrun` |
| `nvkm/subdev/mmu/vmm.c:1483` | `alignment` |

`nvkm/subdev/mmu` already returns an error, for example for an overrun or a bad alignment on map or unmap. `op_map()`, `op_unmap()`, `op_unmap_range()`, and `op_remap()` drop it, and `VM_BIND` answers 0. The patch carries every map/unmap/remap error through `nouveau_uvmm_sm()` and `nouveau_uvmm_bind_job_run()` onto the job's fence (keeping the first error without aborting remaining ops), where the scheduler puts it anyway, and from there to a caller who waits (`nouveau_job_submit()` also zeroes `*result` up front for async jobs).

Three points that are easy to get wrong:

- **The job must not stop at the first error.** The stock `goto out` never ran for a mapping. With the error passed on it would, and it would skip a later unmap, whose memory `cleanup` then gives away with the translation still in place. So the job goes on and remembers the first error.
- **The caller must not take the job apart.** The error is known only after the job ran, and by then the scheduler has freed it. That is why it travels in a separate `result` and not as the return value of `nouveau_job_submit()`.
- **The range stays taken.** After such an error the VA space still lists the mapping. Unmap it, or close the file. `queue` marks a block as mapped before it asks, so it unmaps in either case.

Not covered: an asynchronous `VM_BIND` (the error is only on its fence), and `nouveau_uvmm.c:1852`, which restores mappings after a buffer moved and has nobody to tell.

### 2.4 What the patch leaves as it is

- **ECC.** nouveau has no ECC counters, no retired pages and no switch. `nvkm/engine/gr/gf100.c:2220` allows 4 of the shader units' global error bits. The two ECC bits (`:1289`) are not among them, so as far as the source tells, an ECC error in a register file is silent. L2 does log its own. L2.3 has to change that, and has to tell corrected errors from the others first, or every corrected bit ends a channel.
- **Power.** A die may expose `power1_crit` from the VBIOS. The driver does not enforce that threshold. The [source audit](telemetry/README.md) found no enforced `power1_cap` and no source for the nine health values needed by the live supervisor.
- **Heat.** `nvkm_clk_tstate()` has no caller, and it would only choose another voltage. A cutback has to lower the performance level.
- **Page faults** reset the whole engine (`nvkm/engine/fifo/runl.c:117`), with every context on that die.

| Line | Says |
|---|---|
| `nvkm/engine/gr/gf100.c:2220` | `0x64c), 0x0000000f);` |
| `nvkm/engine/gr/gf100.c:1289` | `ECC_SEC_ERROR` |
| `nvkm/subdev/ltc/gf100.c:84` | `ECC_DED_ERROR` |
| `nvkm/engine/fifo/runl.c:117` | `WARN_ON(nvkm_engine_reset(engn->engine));` |
| `nvkm/subdev/clk/base.c:554` | `nvkm_clk_tstate(struct nvkm_clk *clk, u8 temp)` |
| `nouveau_hwmon.c:511` | `*val = iccsense->power_w_max;` |

## 3. Gates

All of them hold before the card gets power, and again before every stage. One "no" ends the session.

| Gate | How it is checked |
|---|---|
| **This is not a production R470 host** | `hostname`, and the card's serial number against the production R470 card, which the operator verifies. Nothing here is copied to a production R470 host, not even the module |
| **q said yes to this stage, today** | A yes to L2.1 is none to L2.2 |
| **One NVIDIA board, nothing else on it** | `lspci -d 10de: -nn` lists two functions with `102d` and no more. The screen, if any, hangs on another vendor's card |
| **Nobody needs this machine** | No service, no mounted share that matters. The root file system can be written off |
| **It can be cut off from outside** | A switched socket or a power button in reach. A hung PCIe bus does not listen to `reboot` |
| **It blows** | The K80 has no fan. Forced air through the card before power, and nouveau will not control it |
| **The power supply fits** | An 8-pin CPU (EPS) lead, not a PCIe lead. 300 W for the board |
| **The log leaves the machine** | netconsole or a serial line, tried with `echo test > /dev/kmsg` and seen on the other end |
| **nouveau does not load by itself** | `modprobe.blacklist=nouveau` on the command line, `lsmod` without it after boot. No NVIDIA module either |
| **The IOMMU translates** | `intel_iommu=on` or AMD's equivalent, no `iommu=pt`. A write to memory nobody gave the card then ends in the log and not in the memory of another process |
| **AER is on and at zero** | No `pci=noaer`. Require complete zero counters along both PCIe paths |

Before loading nouveau, run [preflight](../preflight/README.md) on a fresh offline capture.
It reports the PCI addresses along both paths. For each subsequent `errors` check, inspect
the same dies, switch ports and root port. Require the complete `aer_dev_correctable`,
`aer_dev_nonfatal` and `aer_dev_fatal` reports at each hop, plus root port totals.
Stop on missing, unreadable or truncated reports, any nonzero count, or a change of path.
Checking totals alone can hide a truncated capture. The checker cannot grant permission or confirm a serial number.

**Stop at once**, save the log elsewhere and switch the power off (a warm reboot leaves the card as it is), on any of these:

- an AER line, or a counter that is not 0
- an IOMMU fault (`DMAR:` or `AMD-Vi:`)
- `drm_ffi` with exit status 3. Its call is still in the kernel. Do not start it again, and do not unload the module
- a `WARN`, `BUG`, lockdep report or hung task
- 75 °C, or a temperature that nobody can read. For comparison, the R470 reference policy halves its work at 68 °C and stops at 70 °C
- registers that read as `ffffffff` or `badf....`
- `channel N may still be running`. The card does not let go of a channel (2.2). `close` and `rmmod` may never return, so do not wait for them

## 4. L2.1: does it start?

No Blood yet, no compute, no clocks.

### 4.1 The kernel

7.4-rc7 with the patch and `CONFIG_DRM_NOUVEAU=m`, `CONFIG_HWMON=y`, `CONFIG_PCIEAER=y`, `CONFIG_NETCONSOLE=y`, and for these stages `CONFIG_PROVE_LOCKING=y`, `CONFIG_KASAN=y`, `CONFIG_DETECT_HUNG_TASK=y`. Without hwmon the sensor files in section 4.3 are absent. Include the spare's real boot, logging and storage drivers. The minimal QEMU image is disposable. Only the hardware run can exercise the locking in section 2.2 under actual PGRAPH interrupts. The candidate GK110 microcode is built in. GK210 compatibility is still open.

### 4.2 Before nouveau

1. If R470 is available on the spare, record `nvidia-smi -q`, the retired page list for each die and one run of a known kernel. This helps distinguish a broken card from a broken driver. Save ECC mode, counters, serial number and VBIOS with each die's PCI address. The [separate telemetry investigation](telemetry/README.md#the-next-step-on-hardware) would need approval before R470 loads and a compatible kernel with `CONFIG_MMIOTRACE=y`. Then remove R470 and switch the power off.
2. Boot with nouveau blocked. `errors` prints zeros. `lspci -vv` for both functions and every bridge above them, saved: link width and speed, BAR sizes. BAR 1 has to be assigned, which needs "Above 4G decoding" in the BIOS.
3. For later (section 8), and free: `ls -l /sys/bus/pci/devices/$d/iommu_group` and `cat /sys/bus/pci/devices/$d/reset_method` for both dies.

### 4.3 The probe

```sh
dmesg -wT > /somewhere/else/l21.log &
modprobe nouveau modeset=2 runpm=0 config=NvGrTrapKill=1 debug=info,devinit=debug,fb=debug,gr=debug,fifo=debug
```

| Look for, once for each die | Otherwise |
|---|---|
| `NVIDIA GK210 (0f2.....)` | `unknown chipset`: the patch is not in this module |
| `devinit:` does not re-run VBIOS POST on an already-booted card (`0x2240c & BIT(1)` set) | If `base->post` stayed `true` without `.disp`, stop and inspect `0x2240c` before trusting repeated loads |
| `fb: ... MiB GDDR5`, near 12288, and no `ram` / `rammap` / `train` error | No line, `gk104_ram_init` error, or another size: section 8. With ECC on, 12288 would mean that nouveau uses what the card needs for check bits. Then stop and ask q whether R470 may turn ECC off for this card, which lasts until someone turns it on again |
| `MM: using COPY for buffer copies` | The internal channel or its fence failed. Section 8 if it is GR, FECS or GPCCS |
| No `gr:`, `fifo:`, `ltc:` or `pmu:` error, no `timeout`, no `idle` complaint | Section 8 |
| `drm_ffi ask /dev/dri/by-path/pci-...-render`: vendor 0x10de, device 0x102d, chipset 0xf2, 13 units | The number of units comes from here. nouveau does not log it |
| `sensors`: a temperature for each die | Unreadable is a stop |
| `errors` still all zeros | Stop |

Then ten times `modprobe -r nouveau` and again, and three cold starts. Leave it idle for an hour with the temperature in the log.

**Done when** both dies pass every line, every time.

## 5. L2.2: one launch

Only after L2.1 and separate L2.2 approval, use the checked [release](../README.md) on one spare die in one process. Confirm the executable digest and the `ask` results in section 4.3 first. The flag acknowledges the intended target. It cannot identify a production R470 host or check approval.

```sh
drm_ffi verify "$D" dequant --on-the-spare-k80
```

Require status 0 and the matching `dequant 256` line in the [release log](../release.log).
`verify` compares every byte of 256 little-endian FP32 results after teardown and hashes the 1,024 raw bytes.
Repeat separately for `offset`, `unsigned_weight` and `unsigned_offset`, checking the log, temperatures and PCIe counters between launches.

| Status | Means |
|---|---|
| 0 | Published. If the digest differs, that is wrong output: stop, keep everything, find out why before anything else runs |
| 1 | Verification, device operation, close or output failed. Discard stdout and check stderr |
| 2 | Refused before the device was opened |
| 3 | A call did not come back within 30 s. Power off, see section 3 |

The separate size sweep uses `drm_ffi run "$D" dequant 1 --on-the-spare-k80` and the other three kernels at 1, 33, 257 and 1024 lanes. Save stdout to a fresh file. Check the process exit status directly **before** hashing that file. A pipeline can hide a timeout. Both modes now wait for a successful close before writing stdout. Match the hash of the hex line including its newline to `dequant-1.output` and so on in [expected.sha256](../submission/reference/expected.sha256).

One launch, then the log, then `errors`, then the next. When all sixteen are right, each a thousand times in fresh processes, and after that the other die.

**Done when** all digests are right, the log is empty, and the table below has a measured answer in every row.

## 6. The fifteen assumptions

These assumptions come from the offline submission specification. The [worker and separate lab interface](../probes/README.md) describe the tools below. A simulator result is only a test of the diagnostic. No physical K80 has passed this table. If a check fails, stop and investigate before any more launches.

| | Assumption | Probe | Tool | If not |
|---|---|---|---|---|
| 1 | The fence is visible after everything the kernel wrote | 1,024 lanes, read the output right after the fence, 100,000 times. `UNWRITTEN` words after a fence are a no. Also on a machine under memory load, and with fence and output on different pages | `probe`, 1024 lanes, 100000 rounds, independent digest checker | Release from the descriptor instead (`SEMAPHORE_RELEASE_ENABLE0`), or a `MEM_BARRIER` (0x21c) before the fence |
| 2 | The release writes host memory and waits for compute | A kernel that runs for a second: the fence must not come earlier | One second of simulated busy polling. A measured long GPU workload remains open | As 1 |
| 3 | The caches named by the descriptor are dropped | Two launches in one session with other inputs at the same addresses. `queue` never does that, it uses every address once | `drm_reuse_lab rewrite`, separate build | Keep that rule for good, or flush by hand |
| 4 | Class 0xa1c0 and this setup, sent again each time | Two launches in one session, no `ILLEGAL_` or `DATA_ERROR` in the log | `probe`, two rounds or more | Send the setup once per channel |
| 5 | Code, bank and inputs may lie in host memory | The first `run`. A page fault in the log names the address | `run` | Copy code and bank to the card first |
| 6 | The number is the first word of the fence's 16 bytes | Print all 16 | `probe`, last release on each open file | Look for it where it is |
| 7 | A fault can be told after the fence | See 7a and 7b | Two health calls and post-release readback. See 7a and 7b | No results from this path |
| 7a | | A trap (an illegal instruction), a refused method, a wrong class, a page fault, each on purpose. `EXEC` says `ENODEV` after each, and `channel N killed!` is in the log. With `NvGrTrapKill=0` the first three must not end the channel, or the probe proves nothing | Extracted interrupt handlers and fake killed channels. Intentional hardware fault cases remain open | Section 8 |
| 7b | | The trap a thousand times. Count fences that came with an `EXEC` that still said 0. The answer has to be none | The worker asks twice. With trap killing enabled, patched `EXEC` waits for pending PGRAPH interrupts. A trap arriving after that check can still escape. A thousand physical trials remain open | Stop on the first miss and follow section 8 |
| 8 | A doorbell that was not rung is reported as such | `errno` at every call, against the fake: done. On the card: only the log can contradict it | `run` | - |
| 9 | 13 units | `ask`, both dies | `ask` | Nothing, `queue` uses the number it gets |
| 10 | Memory is not reused while the card may still write | Kill the process during a long kernel, 1,000 times. No IOMMU fault, and a second process that fills and checks fresh memory finds nothing foreign | Process interrupted before the fake fence and peer tested. Physical long-kernel trials remain open | Keep the buffers in a process that outlives the worker |
| 11 | A new session is a new address space | Two sessions with other contents at the same addresses, one after the other and side by side | `contexts` opens two files simultaneously and interleaves work, plus separate processes in the simulator | One session per boot |
| 12 | A trap stays in its channel | 7a while another process computes on the same die. Page faults are expected to fail this: they reset the engine | Extracted channel and recovery tests. Concurrent physical fault isolation remains open | One process per die, and its result is void when the log has a reset |
| 13 | Old translations are gone when an address is used again | As 3, with other memory at the same address | `drm_reuse_lab rebind`, separate build | The rule in `queue`: every address once |
| 14 | Pages of 4 KiB are enough | `run` with sizes that are not a multiple of 64 KiB. nouveau's rounding is in the answer of `GEM_NEW`, and `queue` uses that | `run` | Steps of 128 KiB, which is what `queue` leaves between blocks already |
| 15 | What the CPU wrote is there when the card reads it | As 1, but inputs: other inputs each time, 100,000 launches | `probe` with changing vectors or `batch` for supplied inputs | A read back of the last word before the doorbell. `submission` does that already |

Also on this list, taken over with the frozen parts: SASS version 0x30, banks in steps of 512 bytes, unit mask 0xff. Each fails loudly at the first launch if it is wrong, or is wrong in a way that a right digest rules out.

A right digest is evidence for one launch. For rows 1, 7b, 10 and 15 it takes the counts.

### 6.1 Video memory transfers

For a packed weight, the host writes a chunk, checks it, then gives the address to a projection. A readback can agree with the host while a later launch still sees old data. Test both observations on each die before relying on video weights or KV. The default worker keeps both in system memory.

**Mapped buffers.** By default the [bank](../engine/resident/bank.blood) uses a CPU mapping for visible video memory. A small successful mapping says little about a 288 MiB output-head slab or a 350 MiB KV buffer. The kernel requests a BAR1 range covering the whole allocation. Nouveau itself maps a small video buffer for fences. That is a reason to test this path, but leaves large transfers and data freshness open.

**Staged copies.** The optional `--copy-engine` path uses separate upload and readback regions in system memory and [class `0xa0b5`](../submission/copy.blood) for both transfers. Nouveau tries a separate copy channel first and has a second route on its graphics channel. The set of engines on a runlist comes from the chip. Registering the three copy engines in the patch cannot guarantee that the worker's graphics channel exposes this class. Check object allocation on that channel before submitting any copy. If unavailable, stop the requested mode.

For an approved spare-board test, compare the following against the system-memory path. Start with a small allocation. Use different patterns on each die, change them at the same address, include a partial last chunk and check the padding. For staged copies use a separate readback buffer filled with a different pattern. Check completion and channel health before reading or reusing it. Compare every returned byte and both vectors of the next projection with the CPU. A timeout, missing completion or mismatch ends the test. Keep the affected mappings until the channel is known to be quiescent.

| Line | Says |
|---|---|
| `nvkm/subdev/mmu/memgf100.c:55` | `nvkm_memory_size(memory), pvma);` |
| `nv84_fence.c:224` | `nouveau_bo_new_map(&drm->client, domain, 16 * drm->chan_total, &priv->bo);` |
| `nvc0_fence.c:92` | `nv84_fence_create(drm);` |
| `nvkm/engine/ce/gk104.c:91` | `KEPLER_DMA_COPY_A` |
| `nvkm/engine/fifo/gk110.c:111` | `gk104_fifo_runl_ctor,` |
| `nvkm/engine/fifo/gk104.c:777` | `nvkm_list_foreach(tdev, &device->top->device, head, tdev->runlist >= 0)` |
| `nvkm/engine/fifo/gk104.c:808` | `nvkm_runl_add(runl, tdev->engine, func, tdev->type, tdev->inst);` |
| `nvkm/engine/fifo/uchan.c:211` | `nvkm_runl_foreach_engn(engn, chan->cgrp->runl)` |
| `nouveau_bo.c:1021` | `"COPY", 4, 0xa0b5, nve0_bo_move_copy, nve0_bo_move_init` |
| `nouveau_bo.c:1022` | `"GRCE", 0, 0xa0b5, nve0_bo_move_copy, nvc0_bo_move_init` |
| `nouveau_boa0b5.c:65` | `NVDEF(NVA0B5, LAUNCH_DMA, FLUSH_ENABLE, TRUE)` |

## 7. L2.3: clocks, heat, power, ECC

The bring-up patch does not supply these controls. Verify each separately. A live lease remains blocked until both dies meet the [telemetry requirements](telemetry/README.md).

1. **Readings.** Cross-check `temp1_input` and `power1_input` for both dies against an IR thermometer and an external power meter. A read can succeed with a negative value. A missing rail can also make a plausible total too low. Stop on missing, invalid or incomplete readings.
2. **ECC and retirement.** Compare changing counters with R470 on the same card. Confirm that corrected errors are counted and uncorrected errors end the channel and are reported. Verify that the allocator excludes every retired page. Newly discovered bad pages must stay pending across module reloads until excluded. The original InfoROM list alone cannot reveal new damage under nouveau.
3. **Clocks.** `.clk = { 0x00000001, gk104_clk_new }` in `nvf2_chipset`. First load: read `/sys/kernel/debug/dri/N/pstate`, change nothing. Then `NvBoost=0`, which is the default and stays at or below the base clock, and by hand the level with 562 and 2505 MHz. Changing the memory clock is the step most likely to hang the card.
4. **Cutback.** Something has to call it, and it has to be `nvkm_clk_astate()` or the user's level. `nvkm_clk_tstate()` does not lower a clock.
5. **Enforced cap.** Verify under load with an external meter that the card obeys changes to the cap and that `power1_cap` reports the enforced value. Pacing the worker cannot establish this.
6. **Supervisor.** Require verified cap and memory health data on both dies before a live lease. Check that stale or missing readings revoke the lease and stop the worker. A successful synthetic test cannot authorize a live run.

**Done when** the card computes for an hour below 70 °C and below the chosen power, all digests right, no AER, no ECC error that is not explained. FITQ2 waits for that.

## 8. When to leave nouveau for VFIO

ARCHITECTURE.md starts with nouveau and names what would turn that around. As observations:

| Seen | Then |
|---|---|
| FECS or GPCCS do not start, or `init` in `nvkm/engine/gr` times out, and a trace of R470's register writes on this card shows other values than GK110B's lists | Two days for putting those values in. If the microcode itself is what differs, **flip** |
| Memory size or type is wrong, or GDDR5 is unstable at VBIOS clocks | **Flip**, or stop altogether. VFIO has the same memory to start |
| 7a or 7b cannot be made to hold with a patch the size of this one | **Flip**. Faults have to be read directly |
| Page faults take the other context on the die with them, and two contexts per die are needed | **Flip** |
| ECC and clocks need more new code in `nvkm` than the whole of this patch, several times over | **Flip** |
| Assumption 1, 2, 3, 4, 5 or 15 is wrong | **Stay.** That is the card, and it is the same card under VFIO. Change the commands |
| AER errors, or a card that also fails with R470 | Neither. The board, the slot or the power supply |

Before flipping, look at what 4.2 noted. VFIO needs each die in an IOMMU group without strangers (the switch on the board has to separate them), and a reset that works. If both dies share a group, they go to one process together.

`submission/` and the rules in `queue/session.blood` do not know nouveau. `queue.Kernel` and `queue/nouveau.blood` are what a VFIO backend would replace.
