# Layer 2 — Blood over Linux DRM on GK210

The patched kernel boots in a diskless guest. The release worker uses Linux system calls and links to libc alone. **No K80 has run the native queue yet.** The prior Camp 2 hardware results used R470. Those runs establish a reference for four programs. They tell us nothing about whether nouveau can initialize either die or complete a launch.

## One model token

[fitq-run](engine/README.md) uses the same render-node calls for real FITQ descriptors, code, input and output. The [offline check](engine/check.sh) substitutes a memfd device at the system-call boundary. A CPU interpreter executes the instruction words reached through the submitted commands. [fitq-decode](engine/decode/main.blood) provides the independent scalar path. Both use the same host-side decoder.

The worker always uses the native kernels' arithmetic. On the 40-layer synthetic model, `fitq-decode trace` follows that arithmetic and [matches both ordered top-20 lists](engine/check-decode/published.log) from the original C++ CPU engine. The relative L2 error still exceeds 0.0001 for 29 of 90 arrays. On the same inputs, `fitq-decode compat` follows the original CPU engine's operation order and rounding and [matches every byte](engine/check-decode/compat.log). The [small-model check](engine/check-decode/check_compat.py) also checks that the native traces retain their original hashes.

## Can the supervisor grant a live lease?

No. The [Blood supervisor](supervisor/README.md) requires readings from both dies. If the kernel lacks the required interfaces, the supervisor exits with status 4 before it can issue a lease. Synthetic boards exercise renewal, throttling and revocation, including a driver read that never returns.

The [source audit](nouveau-gk210/telemetry/README.md) found no enforced power cap or complete ECC and retired-page record for either GK210 die in the patched Linux 7.4-rc7 driver. The VBIOS power limit alone cannot show that the hardware enforces it. The [report](nouveau-gk210/telemetry/report.txt) lists all ten missing values. The command below should exit 3 on the pinned tree. It can report missing or unproven support and cannot authorize a run.

    python3 -IB nouveau-gk210/telemetry/gate.py "$KERNEL" nouveau-gk210/gk210-bringup.patch

## One pointwise probe

1. [`submission.pointwise`](submission/pointwise.blood) takes a name, scale, quantized bytes and FP32 inputs for 1–1024 lanes. The Camp 2 comparison uses a fixed 256-lane input through the same builder.
2. The [worker](drm_ffi/drm_worker.c) checks the DRM driver name. A [session](queue/session.blood) requires vendor 10de, device 102d, chipset 0xf2 and 13 shader units before it creates a channel. It allocates buffers, binds fresh addresses, writes the launch and submits it.
3. [`verify`](drm_ffi/main.blood) waits for completion and teardown, compares all 1,024 output bytes and emits one line with the kernel name, lane count and SHA-256 of the little-endian FP32 bytes. Require exit status 0. Use `run` for the original variable-length diagnostics. Both commands withhold output if cleanup or close fails.

## What the tests establish

| Evidence | Result |
|---|---|
| [Release suite](check.sh) | 133 Blood tests, 79 ABI comparisons and 80 reference hashes. The [earlier log](release.log) predates the three new memory queries. The simulated device exercised every one of 119 hang sites separately in both commands. `verify` produced no output on those hangs, 12 bit flips, four late close failures or four wrong identities. |
| [Video memory](queue/nouveau.blood) | The [ABI check](queue/reference/layout.c) compares the identifiers for framebuffer size, VRAM in use and BAR1 size with the Linux header. The [bank](engine/resident/bank.blood) accounts for video and system allocations separately and checks whether the largest CPU-visible buffer fits through BAR1. The [copy engine](submission/copy.blood) can move data between staging buffers and VRAM without a worker mapping of VRAM. Hardware support on this channel is unverified. |
| [Verification error sweep](release.log) | 476 injected errors. Eight temporary busy responses recovered with the correct digest and clean teardown. The other 468 failed without stdout. |
| [Native sessions and probes](probes/README.md) | Caller input, changing vectors, simultaneous file namespaces, two distinct render devices, all six exchange layouts, both attention owners, and 1/2/64-row cases. Fake device injections exercise failure after a successful peer result. Deliberate address reuse is confined to a second executable. |
| [FITQ compiler](fitq37/README.md) | Two disassemblers agree with 16 kernels. The input transform and all nine projections pass 18 v4c die slices through the [planner](fitq37/launch/README.md). |
| [FITQ worker](engine/README.md) | Pooled weights, cached code, overlapping submissions, and five [decoder kernels](engine/check-math/README.md). The model test uses small synthetic weights and compares scores, history and generated token IDs. |
| [Prompt pairs](engine/check-schedule/README.md) | All 200 input and output vectors in the two-token simulation matched by die and digest. Twelve injected failures suppressed the trace. |
| [Attention history](engine/check-kv/README.md) | The simulated worker matched the scalar decoder in 140 runs. A separate one-layer probe used the final row at both 17,919 and 17,920 positions. |
| [Serving](serve/README.md) | A supervised worker, tokenizer and chat API. The guard and worker read the same lease. Tests exercise a hung sensor reader and a worker that outlives its guard. |
| [Fault ordering](nouveau-gk210/retirement.log) | Extracted kernel functions reproduce premature releases in the stock driver. The patched functions keep fences pending under the same simulated conditions. Real preemption and interrupt timing remain unmeasured. |
| [Camp 2 comparison](codecheck/release.log) | A separate ELF reader found the exact 192 instruction bytes for each of the four programs in the planned native code buffers. The checker caught 61 planted faults. The arithmetic and execution checks here use CPU references and simulation. |
| [Kernel boot](nouveau-gk210/guest.log) | Linux 7.4-rc7, KASAN, lockdep and hung-task detection. The guest loads the real module and checks PCI registration and the trap setting. Its empty virtual root port supplies actual Linux AER text. The worker rejects a missing node, `/dev/null` and a real render node provided by Linux's software-only `vgem` driver. There is no GPU passthrough or network. |
| [Spare-host checks](preflight/README.md) | Captured PCIe paths, BARs, module state, IOMMU groups and AER reports. A passing capture cannot authorize hardware work. |
| [Sensor reader](hwmon/README.md) | Two explicit captured PCI directories. Temperature is required on each die. The sum of reported power is absent unless both readings exist. The [offline guard](hwmon/release.log) replays power, temperature and separately recorded ECC, and persists the first trip. It cannot authorize a lease or enforce a hardware cap. |

The next hardware question is whether both GK210s start, even at boot clocks. See [the spare-only procedure](nouveau-gk210/PATCH_SPEC.md). The diagnostic builds omit real host boot and storage requirements. Nothing here installs a module or modifies a production R470 host.

For the current patch use [guest.log](nouveau-gk210/guest.log) and [retirement.log](nouveau-gk210/retirement.log). Both record the patch digest. The separate compact and diagnostic link logs predate the retirement fix. If preemption never succeeds, the driver retains the buffers and close, process exit or module removal may block until power-off.

## Source map

| Folder | Holds |
|---|---|
| `dispatch/`, `sm37/` | The frozen r19 inputs, copied byte for byte ([frozen.sha256](frozen.sha256)) |
| `submission/` | The 102 command words, the rules for publishing, the simulated card. New: methods have 12 bits, a word with bit 12 set is refused, and a card can go on after a fault as under stock nouveau |
| `queue/` | Native submission and CPU-staged exchange through nouveau ioctls, with a mock kernel for tests |
| `drm_ffi/` | The same `queue.Kernel` over real system calls. [drm_worker.c](drm_ffi/drm_worker.c) makes them on a thread of its own. The tests link [fake_drm.c](drm_ffi/fake_drm.c) instead of the system |
| `nouveau-gk210/` | [The patch](nouveau-gk210/gk210-bringup.patch) and [how to try it on a spare K80](nouveau-gk210/PATCH_SPEC.md) |
| `codecheck/`, `preflight/`, `hwmon/` | Independent code comparison, offline evidence checker and Blood sensor reader |

Comments in `submission/` and `dispatch/` that name a `README.md` mean the ones of the research tree, of the separate offline research tree: `queue-v1/submission/README.md` and `cloud-inputs-r19/dispatch/README.md`. The first has the sources of every command word and the fifteen assumptions.

## The six findings of the review

| | Now | Test in `queue/`, unless it says otherwise |
|---|---|---|
| 1 | Host, planner and next address use the size that `GEM_NEW` answered. It is known before `VM_BIND` | `any buffer larger than asked for`, `review 2`, `review 4` |
| 2 | A session never uses an address twice, and leaves 128 KiB between blocks | `review 1` |
| 3 | A buffer's name is the session's generation and a counter, different across dies and sessions of one host | `review 3` |
| 4 | `written` looks at every word. Vendor and device are checked before anything is started | `every word has to be written`, `chip number after the patch` |
| 5 | Too large is refused before the block counts as mapped | `review 4` |
| 6 | Bit 12 of a method is refused. `health` is an `EXEC` without words, which says `ENODEV` on a dead channel. `GEM_CPU_PREP` is asked only whether work is left | `health is still under way`, `review 5`, `a method has twelve bits` in `submission/` |

## What is different from the first version

- `queue.Kernel` is a `service`, not a trait. Methods of a trait cannot have effects in Blood 0.0.19, and real system calls are effects. So there is no `Nouveau<K>`, and `driver.blood` with its trait is gone.
- The session chooses addresses. Those in a request only give the offset within a page.
- Memory goes back only after the kernel has answered that it has no work for it, and that is asked after the last `EXEC`.
- The review says that nouveau refuses a second object with the same handle. For Kepler the 7.4-rc7 source does not show that, so the mock accepts it, and nothing here depends on it.

## When a call hangs

`drm_worker.c` waits 30 s for a call. The kernel itself waits 10 s for a job and 15 s for a fence, so whatever takes longer is stuck. The call then counts as `Silent`, every later one too without reaching the device, for the whole process and for good. The thread stays where it is, because a thread in the kernel cannot be stopped. The program ends with status 3, and the process may not go away until the machine is switched off.

## Checks

Run from `layer2/`. The guest consumes the checked release worker from `dist/`. The builds use private scratch directories below `~/.cache/tmp` and [box.sh](../box.sh) masks host graphics devices and NVIDIA libraries.

    LAB=1 OUT="$PWD/dist" bash check.sh --release
    OUT="$PWD/dist" bash fitq37/check-disassembly.sh
    OUT="$PWD/dist" bash engine/check.sh
    bash codecheck/check.sh --release
    bash preflight/check.sh
    OUT="$PWD/dist" bash hwmon/check.sh --release
    bash nouveau-gk210/link.sh --guest
    (cd dist && sha256sum -c --strict drm_ffi.sha256 drm_reuse_lab.sha256 fitq37.sha256 fitq-run.sha256 hwmon-reader.sha256)

`check.sh --mutants` deliberately changes the queue and checks that the tests notice. Run [link.sh](nouveau-gk210/link.sh) without arguments for just the compact link, or with `--diagnostics` for the instrumented link. These builds require the pinned `linux-7.4-rc7.tar.gz` at `KERNEL_TAR`. The guest additionally needs x86-64 QEMU, a static libc toolchain and the local x86-64 loader.

In the pointwise workspace, `blood lint` has one advice, about the size of `sm37.Inst`, in a frozen file.
