# Blood Driver for the Tesla K80 (Dual GK210, `sm_37`)

**Offline integration** on Debian 11 exercises two ways to drive a single shared lease page. With the GC guard, Blood telemetry feeds the existing Python controller and the driver reads the phase limits. With Blood alone, the supervisor publishes the lease. Both tests use fake NVIDIA libraries, synthetic inputs and an isolated HostPolicy socket.

The coordinator verified the [Camp 2 release on the reference R470 K80 host](camp2/README.md#live-results) on 2026-12-27. Blood supervised a short S30 generation and ran seven CUDA probes on R470, including dual-die projections, pitched transfers and all four Blood-generated sm37 kernels. This qualifies the tested Layer 1 paths. The independent Layer 2 driver still needs hardware testing.

The [S30 candidate](s30/README.md) adds direct Blood projections on the packed row layout. It passed offline. The original live projection test covered v4c and checked that its loader refused S30. The live S30 generation used a separate worker.

On 2026-12-28 the coordinator ran the [Qepler vector probe](qepler/README.md) on R470. Both dies ran the compiler's own input and projection kernels. All 2,432 words matched the CPU oracle in 36 launches. The [model worker](qepler/model/README.md) uses the same entry point, `K80.open_qepler`. It verifies the cubin digest before CUDA initialization and binds v4c storage to a single warp per block with zero dynamic shared memory. Keep this launch policy separate from the NVIDIA implementation even where the entry names agree.

For GC, run the telemetry child in `sense` mode. Keep `v4.Paced` as the only lease writer. The standalone `supervise` command has no GC request or phase information.

- **Layer 1** uses R470. One Blood owner manages transfers, scalar projections and exchanges on both dies. The supervisor samples both GPUs, checks the host and HostPolicy, and publishes a lease only in standalone mode.
- **Layer 2** runs repeated launches and dual-die transfers through an offline-tested DRM worker. There is a candidate nouveau patch, a separate FITQ compiler and a sensor replay guard. Hardware qualification still requires the spare. Keep any production R470 host on its current driver.

---

## Layer 1: Real Blood FFI on R470 `libcuda.so.1`

### 1.1 Why the previous split broke down

Two separate artifacts existed prior to this workspace:
1. `driver/cuda` (read-only reference): real Blood FFI verified against CUDA 11.4.3 `cuda.h` and a sandboxed fake `libcuda.so.1`, but limited to **14** single-die synchronous pointwise symbols.
2. pure Blood exchange/adapter/launch modules: pure trait/service state machines (`Transport` and `Device`) with **zero FFI**, **split ownership** across two incompatible services (cannot share one context, stream, bank, pinned slab, or quarantine state), and a hard **16 MiB `IMAGE` cap** caused by 1:1 mirrored pinned staging, which explicitly rejected `lm_head` (`131,072 × 3,072` `fq6` = 301,989,888 bytes of streams + 541,056 bytes of scales/signs + 549,376 bytes of x/y/scratch = **303,080,336 bytes ≈ 289.04 MiB / 303.1 MB** per die half).

### 1.2 Module Boundaries & State Ownership

```text
┌──────────────────────────────────────────────────────────────────────────┐
│  k80 (Unified Dual-Die Owner: k80/layout.blood, k80/device.blood)        │
│  Single authoritative owner of BOTH GK210 dies:                          │
│  • Contexts (cuCtxSetCurrent cached), modules, function handles & limits │
│  • Explicit non-blocking streams (stream[0] main, optional stream[1])    │
│  • Host-polled events (done, sent, 3 exchange slots/die, forked/caught)  │
│  • Per-die VRAM bank (cuMemAlloc_v2, 16B bump layout, NO 16 MiB cap)     │
│  • Per-die fixed pinned slab (STAGE + OUT/IN[2] + BOUT/BIN[2])           │
│  • Chunked upload/download (<= STAGE per call, lease check every chunk)  │
│  • Single-token FITQ2 projections + scalar and 2D exchanges up to 64 rows│
│  • Fail-closed quarantine latch + clean reverse-order release when idle  │
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │ Blood calls (zero raw pointers escape)
┌────────────────────────────────▼─────────────────────────────────────────┐
│  cuda (Real FFI Binding: cuda/cuda.blood, cuda/cu_abi.h, cuda/launch.c)  │
│  • 31 libcuda.so.1 symbols verified via LLVM IR against CUDA 11.4 cuda.h │
│  • Bounds-checked `Pinned` host slab (cuMemAllocHost_v2 / cuMemFreeHost) │
│  • `ControlPage` atomic reader for the 4 KiB NANO_GUARD_FD memfd     │
│  • `is_whole_elf` CUDA ELF guard before cuModuleLoadData                 │
│  • Process-wide atomic quarantine latch (k80_quarantine/k80_quarantined) │
│  • Linked via synthetic libk80_cuda_link.so (SONAME libcuda.so.1, -z now)│
└────────────────────────────────┬─────────────────────────────────────────┘
                                 │ ELF DT_NEEDED libcuda.so.1 (BIND_NOW)
                                 ▼
              fake/libcuda.so.1 (offline)  |  R470 libcuda.so.1 (live)
```

### 1.3 Driver API Symbol Inventory (31 symbols, all verified in `abi.txt`)

| Group | Symbols | Notes |
|---|---|---|
| Core & device (4) | `cuInit`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetAttribute` | Verifies 2 dies, `CC == 3.7`, optional PCI bus `03`/`04` (`attr 33`), block/thread limits. |
| Contexts (4) | `cuCtxCreate_v2`, `cuCtxDestroy_v2`, `cuCtxSetCurrent`, `cuCtxSynchronize` | `CU_CTX_SCHED_SPIN` (1) for dual-die worker; cached `current_die` avoids redundant switches; `cuCtxSynchronize` kept for pointwise compatibility. |
| Modules & functions (5) | `cuModuleLoad`, `cuModuleLoadData`, `cuModuleUnload`, `cuModuleGetFunction`, `cuFuncGetAttribute` | Both `cuModuleLoad` (via `k80_validate_cubin_file`) and `cuModuleLoadData` (via `is_whole_elf`) validate a whole regular `EM_CUDA` ELF before calling the driver; `cuFuncGetAttribute(0)` reads `MAX_THREADS_PER_BLOCK` (`>= 32`). |
| Device & pinned memory (6) | `cuMemGetInfo_v2`, `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemAllocHost_v2`, `cuMemFreeHost`, `cuMemcpyHtoD_v2` | `cuMemGetInfo_v2` checks `need + 64 MiB <= free` before one-bank `cuMemAlloc_v2`. All `_v2` suffixes enforced; unsuffixed 32-bit legacy symbols omitted from link stub. |
| Async & 2D copies (4) | `cuMemcpyDtoH_v2`, `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`, `cuMemcpy2DAsync_v2` | `CUDA_MEMCPY2D_v2` (128 B) assembled in `launch.c` with `_Static_assert` on all 16 field offsets against `cuda.h`. |
| Streams & events (7) | `cuStreamCreate`, `cuStreamDestroy_v2`, `cuStreamWaitEvent`, `cuEventCreate`, `cuEventDestroy_v2`, `cuEventRecord`, `cuEventQuery` | `CU_STREAM_NON_BLOCKING` (1), `CU_EVENT_DISABLE_TIMING` (2), `CUDA_ERROR_NOT_READY` (600) mapped to `PollStatus.Pending`. |
| Launch (1) | `cuLaunchKernel` | `k80_launch_u64` (up to 32 little-endian 64-bit arg slots on explicit stream + dynamic shared bytes, matching `grouped/device.hpp::kernel()`) + `k80_launch_pointwise`. |

### 1.4 Removing the 16 MiB Cap (`lm_head` Chunked Transfer)

- **Constraint:** v4c `lm_head` on one K80 die half is `131,072 × 3,072` `fq6` (`48 words/tile`):
  - `streams = (131072/16) × (3072/16) × 48 × 4 = 301,989,888 bytes` (~288.0 MiB)
  - `scales = 524,288 bytes`, `output_signs = 16,384 bytes`, `input_signs = 384 bytes`, `x = 12,288 bytes`, `y = 524,288 bytes`, `scratch = 12,800 bytes`
  - Total per die = **303,080,336 bytes (289.04 MiB / 303.1 MB)** (full model ≈ 11,293 MiB/die + 64 MiB headroom).
- **Solution:** Decouple device bank size from pinned host size (matching `grouped/device.hpp`).
  - Device bank allocates the full planned VRAM via `cuMemAlloc_v2` after `cuMemGetInfo_v2` confirms `bank_bytes + headroom <= free`.
  - Pinned host memory per die has fixed geometry: `STAGE` (8 MiB default, configurable for offline tests) + scalar exchange `OUT` (32 KiB) + `IN[2]` (64 KiB) + batch exchange `BOUT` (2 MiB) + `BIN[2]` (4 MiB) = **14.09 MiB/die**.
  - `upload_chunked` slices any tensor (including 303 MB `lm_head` streams) into `<= STAGE` chunks, issuing `cuMemcpyHtoDAsync_v2` on `stream_main` + polled `wait_die` per chunk (avoiding legacy-stream races against `CU_STREAM_NON_BLOCKING` and keeping lease/timeout polling active on every chunk). `download_chunked` pulls arbitrarily large outputs through `STAGE` via `cuMemcpyDtoHAsync_v2` + polled `wait_die`.

#### Memory ownership and teardown

Each die owns one linear `cuda.Pinned` slab. Copies borrow the slab. Teardown consumes it. The caller owns the linear `cuda.ControlPage` mapping and passes a view to the device through `Config.lease` or `set_lease`. The compiler rejects copying or cloning either resource or the device, and rejects moving the page into `unmap` while the device still borrows it.

After `K80.open` succeeds, immediately register `defer k80.K80.release(move dev)`. Call `dev.close()` on success so the caller sees teardown errors. An early return still closes a drained device. If live work cannot be drained safely, the process stays quarantined and leaves CUDA allocations untouched until exit. Release the owner before `cuda.ControlPage.unmap(move page)`.

#### Exchange completion and waits

An upload ticket can return `Complete` once. When the next exchange has already proved completion through a later event on the same stream, the owner remembers that result per die. Collecting it requires a valid lease and no CUDA call. It expires when the next exchange after that starts. Uncollected results never block close. A replay or a different ticket is an ordering fault.

An exchange event covers the work submitted to its own stream through the event record. Once recorded, the exchange ticket accounts for that prefix. A later scatter, launch or fork join sets `main_pending` again. Polling the upload tickets can retire the exchange, but cannot clear that later work. Call `wait_die` or `sync_both` before closing if the tail is still outstanding. The offline test interleaves a scatter both before and after the first upload completes. Early close must refuse before the first CUDA teardown call, and the synchronized case must release both dies cleanly.

After a context switch the owner checks the lease again before allowing another submission. Single-die waits, dual-die synchronization and blocking exchanges check the monotonic clock after every event query, including a successful final reply. A failed read or a timestamp below the previous wait sample fails the operation and quarantines live work. Equal timestamps are normal at millisecond resolution. A query at the deadline is on time. A later reply cannot authorize more work. These checks cannot interrupt a CUDA call that never returns.

#### A single projection from stored words to a result

1. Reserve a packed part on each die. The owner checks the plan format against the loaded module and reconstructs the layout with `plan_rows`, including the optional mask, scratch space and end offset. This rejects in-bounds aliases, such as `y` pointing to `x`. Callers must use the planner's layout.
2. Give `K80.upload_stored_streams` a contiguous, input-major matrix half in stored order. It preserves the source and reorders complete eight-tile groups in a temporary buffer no larger than the staging window. The three unchanged formats (`fq2`, `fq4`, `fq6`) go straight through the word uploader. Raw upload routines expect device order. A second reorder would silently change the weights.
3. Upload metadata. `run_dual_projection` stages both inputs and poisons the output and scratch buffers before starting the timed interval. It samples the lease pace, launches the two pairs of kernels, waits for both dies, and charges each die for its own weights over the same elapsed time.
4. Read and validate both results. The standalone call counts download time against outstanding rest, pays the balance in slices of at most 10 ms and rechecks the lease after each slice. Failure or expiry with live work latches quarantine and suppresses the result. The owner keeps residual credit and sub-0.1 ms debt across rounds.

The low-level launch routine and exchange functions do not schedule rest. The batch energy functions are available to a future scheduler, including the calibrated per-token cost and `mark_accounted` for work that was charged elsewhere in the batch. No full GC batch projection or model loader runs here yet. The stored-word uploader takes a contiguous matrix half. A model loader must gather the right rows of each 16-input group for each die.

#### What the offline checks prove

| Command | Evidence |
|---|---|
| `bash abi.sh` | Imported CUDA and NVML signatures against CUDA 11.4.3 headers, including copy descriptor layout. |
| `bash k80/verify_parity.sh` | Both directions of nine host permutations, calibrated batch estimates for lengths 0 through 65 on both dies, and 54 steps of debt and credit against `grouped-cal` C++ in development and release builds. |
| `bash check.sh --v4c` | Checks the local cubin, CPU fallback, headers and reviewed vector digests. Resolves v4c ELF entries and compares each die with the reference. The default `bash check.sh` uses a synthetic ELF. Both test the full-size `lm_head` transfer with generated chunks and six sampled outputs. |
| `bash check.sh --release --s30` | Includes `--v4c`, uses both pinned cubins for all 96 lookups and checks multi-transfer S30 packing against `scale30.h`. |
| `bash check.sh --mutants` | The driver tests must detect each injected mistake, including a lost completion, a skipped close and a clock rollback. |
| `bash sense/check.sh` | NVML and host monitoring, controller parity, HostPolicy retries under the original deadline, clock faults, admission and vacancy. |
| `bash bullseye/check.sh` | Both lease configurations and four process admission cases with the Debian 11 binaries. The GC test uses the original Python guard. |
| `bash bullseye/check.sh --camp2` | Release supervisor and lease-only probe, pinned real cubins, both-die v4c and S30 CPU comparisons, PTX simulation, pitched exchange and scatter, pointwise checks and the one-shot guard integration. |

#### v4c and S30 module names

Choose the format when opening the owner. `ModuleSource.S30` checks the exact image digest before CUDA initialization. It selects `fitq_s30_input` and `fitq_s30_project_*` on both dies. The original file and byte variants still select v4c. Generic v4c callers must pin their own images. The guarded probe pins all inputs. Trying a second set of names after failed lookup would allow an image with aliases to silently select the wrong row layout.

The two paths share the same leases, contexts, pinned memory, queues and teardown. For each 128 local rows, S30 combines scales, output signs and keep bits in 480 bytes. The two separate launch arguments for output signs and mask are null. All three part operations check the format before transfers. The [packing code](k80/s30.blood) rejects an out-of-range scale even if the entire block is masked.

The offline `smoke lookup` test resolves one entry per fresh context without device allocations or launches. The base suite uses synthetic modules. With `--s30`, the two real images each expose the expected 24 entry names and reject all 24 names from the other set. A partial rename still resolves direct projection calls, which explains why testing the input name alone is insufficient.

#### Single-token v4c vectors

In the ordinary driver suite the fake uses a small formula for fault injection. With `--v4c`, a second fake library runs the pinned `fitq_cpu_input` and `fitq_cpu_project` functions on the pointers passed to `cuLaunchKernel`. The driver still performs the uploads, stream ordering, kernel argument packing, downloads and cleanup. The test binary receives only input tensors. The comparison process keeps the expected uploads and outputs outside its sandbox.

The nine reviewed vectors cover 18 die halves, 37,120 packed words and 2,432 output rows. The masked `fq1p75` case splits 384 rows into 128 and 256, with 256 inputs. The second die needs four uploads through a 4 KiB stage. Check every bank word, launch geometry, finite results, 215 exact masked zeros and per-die relative L2 error at most 0.0001. The negative control deliberately skips the reorder and must match `y_not_reordered` while failing the normal tolerance on all 12 sensitive halves.

Both the fixture and the test library use the C++ CPU fallback. Agreement verifies host data flow. It cannot establish GPU arithmetic, GPU scheduling, column splits, multi-token kernels or model inference.

The [paired comparison](s30/README.md#hardware-comparison) uses the existing fixtures. A full inference worker still needs a model reader and separate validation with real weights. The supervisor coordinator owns the guard and the live window. Obtain explicit operator approval for the specific run.

### 1.5 Independent NVML / Telemetry Replacement Inventory & Design

On the production R470 host today, safety supervision is split across Python `ctypes` (`the legacy Python sensor loop`), `nvidia-smi` subprocesses (`the legacy Python admission script`, `the legacy guard script`), and a 4 KiB `memfd` control page (`NANO_GUARD_FD`).

#### Complete NVML Symbol Inventory (24 symbols, verified in `nvml_abi.txt` against CUDA 11.4.3 `nvml.h`)

| Loop | Symbols (24 total) | Purpose & Reference R470 Thresholds |
|---|---|---|
| Fast 10 Hz supervisor (`sensors.py`, 10 symbols) | `nvmlInit_v2`, `nvmlShutdown`, `nvmlDeviceGetHandleByIndex_v2`, `nvmlDeviceGetHandleByPciBusId_v2`, `nvmlDeviceGetTemperature`, `nvmlDeviceGetPowerUsage`, `nvmlDeviceGetEnforcedPowerLimit`, `nvmlDeviceGetClockInfo`, `nvmlDeviceGetTotalEccErrors`, `nvmlDeviceGetRetiredPagesPendingStatus` | PCI identity (`03:00.0`, `04:00.0`), temp `< 70 °C` (halve `>= 68 °C`), power `< 97/111 W` (`< 207 W` combined), enforced caps `[103, 117] W`, clocks `<= 562 / 2505 MHz`, historical replay volatile ECC `[0,0]` / `[1,0]`, Camp 2 volatile ECC `[0,0]` / `[0,0]` with zero change, pending retired pages `0`. |
| Admission / Vacancy / Recovery (`switch.py` + `the legacy guard script`, 14 symbols — eliminates `nvidia-smi` forks) | `nvmlDeviceGetMemoryInfo`, `nvmlDeviceGetComputeRunningProcesses_v2`, `nvmlDeviceGetUtilizationRates`, `nvmlDeviceGetPerformanceState`, `nvmlDeviceGetCurrentClocksThrottleReasons`, `nvmlDeviceGetEccMode`, `nvmlDeviceGetMemoryErrorCounter`, `nvmlDeviceGetRetiredPages`, `nvmlDeviceGetApplicationsClock`, `nvmlDeviceGetCurrPcieLinkGeneration`, `nvmlDeviceGetCurrPcieLinkWidth`, `nvmlDeviceGetUUID`, `nvmlDeviceGetName`, `nvmlSystemGetDriverVersion` | Replaces every `nvidia-smi --query-gpu` (including DRAM-scoped `ecc.errors.*.aggregate.dram` via `nvmlDeviceGetMemoryErrorCounter(NVML_MEMORY_LOCATION_DEVICE_MEMORY)`) and `--query-compute-apps` fork with direct `libnvidia-ml.so.1` calls inside an isolated watchdogged process. |

#### Non-NVML OS Inputs (must stay in the supervisor)
1. `/var/log/kmsg.log` incremental scan + inode/size rotation check for `NVRM: Xid` and `AER:` errors.
2. 15 PCIe AER sysfs files under `/sys/bus/pci/devices/0000:{01:00.0,02:08.0,02:10.0,03:00.0,04:00.0}/aer_dev_*` (`TOTAL_ERR == 0`).
3. `/proc/meminfo` `MemAvailable > 1,500,000 KiB`.
4. `sense` and `supervise` send the same read-only `{"cmd":"status"}` line as `hostpolicyctl status --json` to `/run/hostpolicy/ctl.sock`. Require a successful response with fan speed at least 600 RPM, monitoring and policy enabled, verified and accepted caps of [103, 117] W, no guard stop or thermal reduction, and a 562 MHz application clock.

The first status must arrive before NVML initialization. A scoped Blood task then refreshes HostPolicy every two seconds, even while NVML stalls during worker exit. The task owns the socket and publishes the last successful timestamp or a latched failure. The sampler checks both before and after reading the dies. It alone calls NVML, writes watchdog phases and revokes any owned lease before joining the task. Each request retains its one-second deadline and 256 KiB response limit. A four-second-old policy is stale. The local HostPolicy source matches the newline framing and `ok`/`data` envelope. The coordinator reports HostPolicy 0.1.0 with a 0660 Unix domain socket. Camp 2A confirmed that Blood could read and validate the live status through ten seconds of sampling.

An interrupted connect or full Unix socket backlog can retry within the original deadline. Short writes resume at the first unsent byte. An interrupted read keeps the partial reply. The task never retries a rejected policy or an invalid response. The sampler checks monotonic timestamps before computing age or time left until the next sample. On a clock fault, standalone supervision revokes its lease and telemetry-only mode leaves the external guard's lease alone.

Admission verifies both process lists and the executable for each PID. If an executable disappears, the supervisor reads both lists again. It returns `NotYet` (exit 4) only if every missing PID left both dies and every remaining executable matches. A missing executable still listed on either die, an unreadable link or an unexpected program blocks admission (exit 3). An NVML refusal ends the check at that call (exit 5). A later admission attempt must pass the full check.

#### Process Isolation & Shared-Memory Contract (`NANO_GUARD_FD`, 4096 B `memfd`)

Keep the telemetry process separate from the GPU worker and the outer watchdog. When a worker freed 10 GiB per die during large multi-GiB unload tests, NVML stalled for up to five seconds. A hung ioctl may never return. The watchdog needs independent access to the last operation and the ability to revoke the lease.

| Offset | Format | Owner and meaning |
|---|---|---|
| 0 | little-endian u32 | Pace as a percentage of 63/66 W above idle. Zero revokes. The driver refuses values above 100. |
| 4 | little-endian u32 | Monotonic milliseconds modulo 2³². Unsigned age must be under 480 ms. |
| 64 | f64 + 56 bytes | Telemetry writes the monotonic time in seconds and NUL-padded operation tag for the watchdog. |

Blood reads the first eight bytes in one aligned atomic load. In standalone mode Blood also publishes them together. The existing Python guard writes timestamp and pace separately on x86-64, so the reader can briefly see the previous pace with a new timestamp. The GC guard lowers pace before dispatch and preserves the timestamp at phase boundaries.

- **Process ownership.** In `sense` mode the external guard owns the lease. In `supervise` mode the telemetry process owns it and revokes before NVML shutdown. The worker rejects an expired page even when the telemetry process hangs. The outer watchdog still owns process supervision and recovery.
- **Deployment boundary.** The `admission` and `vacancy` commands check GPU state and host evidence. The caller must still check the service, router, boot identity and transitions in `switch.py`. No command here stops or restarts a service.
- **Layer 2 migration.** Keep the 4 KiB contract when replacing NVML with an independently validated source of thermal, power and fault readings.

#### GC integration

The offline harness instantiates `v4.Paced` from a copy of `prefill-pace/v4.py` and starts `supervisor sense SECONDS` with the same descriptor inherited. Keep the separate 0.3 s Python preflight because the Blood command takes whole seconds. Keep Python's row checks, pacing, watchdog, request handling and leave sequence. This workspace does not change the running script.

The controller targets 90/103 W for GC. It caps batch leases at 47% and transition leases at 44% or lower. The hardware caps stay at 103/117 W. A reading at or above 97/111 W per die, 207 W combined, or 70 °C on either die aborts independently. The standalone controller defaults to 92/105 W and must never share lease ownership with GC.

The Debian 11 test passes real telemetry lines from the Blood binary with fake NVML into `v4.Paced`. It seeds a high decode pace of 52%, checks the driver's view at `FIRST`, the next batch decision, `PUSH` and `STEP`, and runs a synthetic scalar projection at `STEP`. After `leave()`, a 2.6 s temperature read spans a HostPolicy refresh. The worker must refuse the lease through the stall and after `back()`. The separate supervisor tests withhold the same refresh and require rejection before publishing a stale sample. Standalone `supervise` keeps its 450 ms telemetry limit.

The same gate replays the reviewed `blood-lease-fixtures` with a fixed monotonic clock for the worker's 44 read decisions, both stages of the Python guard's split store and two watchdog phase writes. Separate `sense` runs replay the physical readings on the real sampling clock. They check the JSON fields, monotonic timestamps, seven injected sensor failures and preservation of the guard's lease. The guard owns delayed arrivals and the Python timestamp rounding quirk. This test does not reproduce the live run's timing.

### 1.6 Compatibility Target for R470 Hosts

`bullseye/check.sh` cross-links against Debian 11, rejects imports newer than glibc 2.31 and disallows `DT_RELR`. It runs both programs with Debian's own loader and libraries. The default gate exercises all 31 CUDA imports in a temporary copy of `smoke.main` inside the sandbox. It exports only the historical supervisor. The original test programs retain their fake-library locks.

With `--camp2`, the gate instead builds `probe.main` and selects `camp2/profile.blood` in a private build tree. This keeps the original replay reproducible and prevents a runtime flag from widening the qualification limits. The supervisor verifies identity, settings and ECC history before sampling. It checks each row against the captured per-boot counts before writing to stdout or renewing a lease. The probe reads a live control page, hashes each input before CUDA initialization and emits a single result after teardown and unmapping. It uses the frozen sm37 compiler for four fixed pointwise programs. The gate exports both binaries and the three input files only after the tests pass.

---

## Layer 2: True R470 Escape (Off NVIDIA's EOL Kernel Module)

The offline DRM worker checks its deadline clock before submitting a job. A failed read or rollback between submissions quarantines the process before another device call. On ordinary close, the worker tries each mapping once, closes the file descriptor once and reports the first error. The file identifier becomes unusable in both C and Blood even if a call failed. A failed `munmap` can leave a mapping until the process exits. The one-shot command must report failure and exit. A hung call still stops all further device access, including cleanup.

### 2.1 Current Ground Truth (Linux 7.4-rc7 `nouveau` Audit)

From `queue-v1/README.md` and `review-queue-v1/review.md` (read-only references, Linux 7.4-rc7 `drivers/gpu/drm/nouveau`):
1. **Chip `0xf2` rejected (`ENODEV`):** `nvkm/engine/device/base.c:3318-3325,3366` only recognizes `0xf0` (GK110) and `0xf1` (GK110B); PCI ID `0x102d` ("Tesla K80") is only a display string (`pci.c:1390`). Global override `nouveau.config=NvChipset=0xf1` affects every nouveau card and forges `chiprev = 0xa1`.
2. **GK110B tables/ucode unproven on GK210:** `nouveau` embeds GK110 FECS/GPCCS ucode (`hubgk110.fuc3.h`, `gpcgk110.fuc3.h`) and GK110B init/ctxsw tables. GK210 doubles register file (128K/SMX) and shared memory (112 KiB/SMX) per SMX vs GK110B and has dual dies behind a PLX PEX8747 PCIe switch; mismatched init tables risk PCIe hang.
3. **Clocks, thermal, power & ECC missing:** Card boots at VBIOS clocks (no auto pstate selection, boost off); `nouveau_hwmon.c:511-514` only displays power limits; `nvkm_clk_tstate` is never called and only adjusts voltage (not clock frequency — a real thermal cutback must lower the performance level via `nvkm_clk_astate()` or explicit pstate); **no ECC error/retired-page handling exists** (critical for K80 reliability).
4. **Silent PGRAPH/shader faults & unmap/map error drops:** `gf100_gr_intr` (`gf100.c:1296,1642-1680`) logs, clears, and unstalls MP traps, `ILLEGAL_MTHD`, `ILLEGAL_CLASS`, `DATA_ERROR`, `DISPATCH`, `MACRO`, and `SKED` without killing the channel; `op_map()`/`op_unmap()`/`op_unmap_range()`/`op_remap()` (`nouveau_uvmm.c:845-920`) discard PTE update errors; `GEM_CPU_PREP` returns `0` (idle) for killed channels and unmapped BOs.
5. **Prior `queue-v1/package/` defects (now fixed in `layer2/`):** Two proven wrong-output bugs (untracked kernel BO rounding overwriting adjacent VA under real nouveau's overlapping `VM_BIND`; stale GPU PTE after hollow unmap+map at reused VA), dual-die `Buffer.name` collision, and test/mask gaps have all been repaired and verified offline in `layer2/`. (`submission/`'s 6-word Kepler `NV906F_SEMAPHORED` fence remains hardware-unproven until L2.2.)

### 2.2 Comparing the Two Credible Engineering Paths

| Dimension | Path A: Patched Linux `nouveau` (`0xf2`) + Repaired Blood DRM Userspace | Path B: Blood VFIO-PCI Userspace Driver (`vfio-pci` + `IOMMUFD`) |
|---|---|---|
| **Hardware init (VBIOS/DEVINIT, GDDR5, FECS/GPCCS, GMMU, PFIFO)** | Reuses Kepler initialization and memory management. Compatibility of the GK110B tables and firmware on GK210 remains unproven. | Must reimplement GDDR5/context-switch ucode loading, 40-bit GMMU page tables, PFIFO runlists, and BAR0/BAR1 management from scratch (or depend on cold-boot VBIOS state). |
| **Fault visibility & isolation** | Requires small kernel patch to `gf100_gr_intr` (taint/kill channel on trap/method/data error) + `op_map` error propagation. Engine reset still hits whole die (`runl.c`). | Direct BAR0 access to `PGRAPH` and `PFIFO` interrupts. An IOMMU limits DMA exposure. A driver fault can still hang the card or PCIe bus. |
| **Clocks, power caps & ECC** | Extends existing `gk104_clk_new` / `nvkm_clk_astate` / `hwmon` INA3221 sensor plumbing; ECC counters/interrupts must be added. | Must drive I2C/PMU power sensors, clock PLLs, and ECC scrub/interrupts directly over BAR0. |
| **Risk of bricking/hanging host** | Unmeasured. A faulty initialization or recovery path can hang the host. | Unmeasured. Device initialization and recovery both need new code. |
| **Time to first off-R470 `sm_37` kernel** | **Shortest** (focused kernel patchset + repaired `queue-v1` Blood userspace). | **Long** (full driver bringup before any compute dispatch). |

### 2.3 Recommended Decision & Flip Condition

- **Recommendation: Start with Path A (minimal GK210 `nouveau` patchset + repaired Blood DRM ioctl userspace)**, while keeping Blood's command/QMD encoder (`submission/`) cleanly decoupled from the kernel transport so a future VFIO backend can slot underneath without rewriting compute submission.
- **What observation reverses this to Path B (VFIO):** If Stage 0 on the spare K80 shows GK210 rejects GK110B's FECS/GPCCS ctxsw microcode or memory-controller init tables (requiring reverse-engineering blobs that `nouveau` cannot ship), OR if `nouveau`'s die-wide engine reset (`runl.c`) and missing power/ECC subdevices force rewriting half of `nvkm` anyway.

### 2.4 Staged Layer 2 Engineering Roadmap (Hardware-Gated)

> **Hard Safety Gate:** Zero Layer 2 steps run on the production R470 host. All hardware steps wait for **an isolated spare Tesla K80 + dedicated PSU** on an isolated test machine (no other NVIDIA GPUs, serial/netconsole logging, no production services).

| Stage | Where | Concrete Deliverable & Exit Gate |
|---|---|---|
| **L2.0 (offline)** | Desktop | The [DRM worker](layer2/README.md) passed 133 Blood tests and hang injection at 119 call sites. [Extracted driver tests](layer2/nouveau-gk210/retirement.log) exercise channel retirement, including failed preemption. [Diskless QEMU](layer2/nouveau-gk210/guest.log) checks kernel linkage, module registration and refusal of an unrelated DRM device. |
| **L2.1 (Spare K80 boot probe)** | Spare K80 test box | Validate [captured evidence](layer2/preflight/README.md), confirm the physical gates in [the runbook](layer2/nouveau-gk210/PATCH_SPEC.md), then boot patched `nouveau` **alone** (`devinit=debug,fb=debug,gr=debug,fifo=debug`; no Blood compute yet). Verify both dies (`0xf2`) probe cleanly, `devinit` does not unexpectedly re-run VBIOS POST on an already-booted card (`0x2240c & BIT(1)`), `gk104_ram_init` succeeds with ~12 GiB/die, `nouveau`'s internal copy channel completes, `drm_ffi ask` reports `0x10de`/`0x102d`/`0xf2`/`13` shader units (nouveau does not log SMX count in `dmesg`), and PCIe AER counters stay 0. **Do not touch clocks yet.** |
| **L2.2 (First compute dispatch)** | Spare K80 test box | After the four 256-lane `verify` cases, exercise the [native probes](layer2/probes/README.md). Record PCI identity, status and logs separately from the result. Require the hardware evidence in [section 6](layer2/nouveau-gk210/PATCH_SPEC.md#6-the-fifteen-assumptions), especially release ordering, interrupt delivery, actual engine quiescence and isolation. Keep strict IOMMU translation, no memory pressure or competing clients, and a physical power-off path. |
| **L2.3 (Thermal, power and ECC)** | Spare K80 test box | The [offline guard](layer2/hwmon/README.md) checks both power caps and replays temperatures, power, sample age and ECC. The [source audit](layer2/nouveau-gk210/telemetry/README.md) found no enforced cap or memory-health provider. Verify coverage of every rail, clock cutback and page exclusion before a live lease. Require a one-hour soak under cap with no unexplained ECC or AER events. |
| **L2.4 (Dual-die FITQ2)** | Spare K80, then a production R470 host only with explicit operator approval | The [worker](layer2/engine/README.md#model-options) can request packed weights in video memory, a copy of KV on die 0 and paired prompt projections. These are opt-in. Confirm [transfer integrity](layer2/nouveau-gk210/PATCH_SPEC.md#61-video-memory-transfers) and fresh data at reused addresses. Keep CPU history and check both answers. Full-model residency and parity with R470 still need hardware tests. The [service](layer2/serve/README.md) requires a supervisor lease. |

### When a launch stops halfway

The release semaphore supplies a sequence number. The worker also checks for unwritten lanes, compares the immediate and settled snapshots, waits for kernel idle, checks channel health, and holds results until teardown. Two user-space health checks cannot establish that a GPU has stopped writing. The kernel must keep the job's memory busy until hardware quiescence. The patch marks the failing channel immediately and defers signaling its pending fences until recovery, preemption and engine status checks agree. A failed check retains the memory and retries. A permanently wedged card can block close, process exit and module removal indefinitely. That tradeoff confines this patch to a disposable test host.

The pointwise worker never reuses a virtual address within a session. The FITQ worker keeps its allocations and rewrites launch data after idle. It independently checks each answer on the CPU. A [separate lab build](layer2/probes/README.md#deliberate-address-reuse) deliberately rewrites or rebinds the same addresses twice. This lets the spare measure cache behavior without giving normal launches a second allocation path.
