# Camp 2 · original K80 on R470

The coordinator ran both release programs on the reference R470 Tesla K80 host on 2026-12-27. The local live receipt (kept private) matches the manifest and all five files below. The run used serial `0000000000000`, boot `11111111-2222-4333-8444-555555555555` and R470.256.02. The coordinator retains the live window and exclusive lock on `<local-model-dir>`.

## Live results

- **2A** passed vacancy before and after 100 samples in 10 seconds with real NVML and HostPolicy. Qwen was stopped, so this run did not exercise loaded admission.
- **2B** ran S30 under `./supervisor sense 601` with zero SBE allowance. The 17-token run answered `42` after a 16.18 s load. The longest active telemetry gap was 100.3 ms. The 1.4924 s gap occurred during teardown. This was an answer check. The receipt does not establish bitwise top-20 logit parity with a baseline.
- **2C** passed all seven probes without quarantine. S30 returned CUDA 500 at `fitq_input`. Across 18 halves, 2,432 rows and 215 masked zeros, the worst relative L2 was 6.22834 × 10⁻⁷ (`fq2p5`, die 0) against the 10⁻⁴ limit. Three-row exchange and scatter passed, and all four sm37 programs matched bitwise on both dies.

Postflight showed 0 MiB used per die and the ECC and retired-page counters below unchanged. The coordinator reported no Xid or AER. Receipt SHA-256 is `e2f41ec8eb88d1059ab979b7dae3d6cecbbcd2c8a7845ed2d92e1e7c96c6c197`.

## Bundle

Stage only the five files listed in `dist/SHA256SUMS` (generated locally by `stage.sh`, omitted from Git) and that manifest together. Keep the filenames and executable permissions. The local source directory is

```text
<local-staging-dir>
```

Verify in the staged working directory before launching either program.

```sh
printf '%s\n' 'b09f324704c7023396a965af4560a9cd921b18af1f654bb4481ac7bcf72f46d1  SHA256SUMS' | sha256sum --strict -c - &&
sha256sum --strict -c SHA256SUMS
```

| File | SHA-256 |
|---|---|
| `supervisor` | `9be1255ce39b35888813c90d1378d0a64d14a1b81547d23c1f21bd00320c1515` |
| `k80` | `e55a9716d885572f12ae4b8394b953285b626e207b05d69bf4ed1c59ce1bff45` |
| `v4c.cubin` | `a77f868dc6b5727e68828c4fffc01f98f9842cddd477c8fd82a0c3f7d9ae1ef3` |
| `s30.cubin` | `d4690718bad0eaffbf43a4f5aea160a7eae5d9f7aef2eb3338570a6f6d8d3076` |
| `vectors.bin` | `15afe63a669387f7e5f67179b7507d39dfe4b71fbbd9712e0b72abea3e50865b` |

[ELF evidence](readelf.txt) covers both x86-64 PIEs. The interpreter is `/lib64/ld-linux-x86-64.so.2`. Both have GNU RELRO, non-executable stack, `BIND_NOW`, `NOW PIE`, highest GLIBC requirement 2.17, no RELR, no embedded search path, and no fake symbols. Each also needs `libpthread.so.0` and `libc.so.6`. The supervisor imports 24 NVML names from `libnvidia-ml.so.1`. The probe imports 27 Driver API names from `libcuda.so.1`. The test used link-only symbol stubs, then Debian 11's actual glibc 2.31 loader with separate fake driver libraries. The bundle contains no driver libraries. The target R470 loader must resolve the real R470 libraries.

## 2A · vacant card

Verify serial `0000000000000`, the intended boot (reported `11111111-2222-4333-8444-555555555555`), host fan controller running, no other owners and exactly **0 MiB** on both dies before and after. Serial, boot and service state belong to the coordinator. Blood checks both UUIDs, PCI buses 03/04, x16 width, Tesla K80, driver 470.256.02, application clocks 562/2505 MHz, enforced caps 103/117 W and ECC enabled now and at reboot.

| Die | UUID | Volatile SBE/DBE | Aggregate DRAM SBE/DBE | Retired SBE/DBE | Pending |
|---|---|---|---|---|---|
| 0 | GPU-00000000-0000-0000-0000-000000000000 | 0/0 | 0/0 | 0/0 | No |
| 1 | GPU-00000000-0000-0000-0000-000000000001 | 0/0 | 1281/161 | 1/7 | No |

```sh
./supervisor vacancy --corrected 0,0,0,1281
./supervisor sense 10
```

Proceed only after each command exits 0. Vacancy requires no compute owners, idle, at most 60 °C, below 70/85 W and at most 200 MiB per die. The external 0 MiB check is stricter. The four corrected counts are volatile then aggregate for die 0, then die 1. Repeat vacancy after cooldown. Compare telemetry with the independent readings and verify no new Xid, AER, retired pages or ECC changes.

`sense SECONDS` accepts a positive whole number. It verifies the profile before sampling, then enforces zero change to the boot's volatile SBE counts and zero DBE and pending flags on every row. It withholds failed readings. Every 100 ms it checks both dies against 70 °C, 97/111 W and 207 W combined, all exclusive, with clocks at most 562/2505 MHz. The host checks cover all 15 PCIe counters, available RAM and the current `/var/log/kmsg.log` from its beginning. A historical Xid or AER error there blocks the run. Preserve the log and stop on a breach.

HostPolicy must answer the newline-framed status request at `/run/hostpolicy/ctl.sock`. Blood requires a successful envelope, integer fan RPM at least 600, monitored and healthy policy, verified and accepted caps, no thermal reduction, and a present JSON null for `gpu.guard_stop`. Refresh runs every two seconds. A four-second-old policy expires.

### Loaded Qwen only

```sh
engine=$(readlink -f <local-llama-server-bin> &&
./supervisor admission --engine "$engine"
```

Admission requires the same two distinct verified PIDs on both dies for two idle snapshots one second apart. It returns 4 on an empty board. Skip it on a vacant R470 host. For a loaded-to-vacant transition, pass both values from the successful admission line as `./supervisor vacancy --corrected "$corrected" --log "$log"`. Supervisor exit 2 means usage, 3 means breach, 4 means conditions not yet satisfied, 5 means driver refusal. Stop on a refusal.

## 2B · S30 with Blood telemetry

Keep the existing S30 worker and use these fields in the coordinator's guard configuration for the default 3600-second ceiling.

```json
{"sensor_cmd":["./supervisor","sense","3601"],"sbe_delta_max":0}
```

For a different ceiling, set the final string to decimal `max_run + 1`. Only the Python guard writes the lease. `supervise` would introduce a second writer. Preserve the independent row checks, watchdog, output comparison and exit checks in the coordinator.

## 2C · one-shot CUDA children

Each line is a separate child argv **under the guard**, in the bundle directory. Stop at the first failure. The four pointwise names select fixed programs generated by the frozen Blood sm37 emitter. No extra files are needed.

```sh
./k80 reject-s30
./k80 vectors
./k80 exchange
./k80 dequant
./k80 offset
./k80 unsigned_weight
./k80 unsigned_offset
```

Use the coordinator's one-shot launcher. The existing `frank_guard.serve()` expects the persistent nano protocol, including READY and STEP. The probe reads no stdin and returns one JSON line on success.

1. Use the current guard helpers in a bounded window with a fresh 4096-byte zeroed shared memfd. Pass the same inherited descriptor (at least 3) to `supervisor sense` and the probe via `NANO_GUARD_FD`. Guard `spawn` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_AUTO_BOOST=0`. Keep its parent-death and alarm protections.
2. Construct `Guard(page, (90,103), max_run=limit, sbe_delta_max=0)`. Pump `sense` via `buf = pump_fd(sense.stdout.fileno(), guard, buf)`, starting with `buf = b""`. Call `guard.timely()` throughout. Wait for at least eight clean samples, `base_sbe == [0,0]`, a fresh stamp and pace 30 before starting CUDA. Set `guard.online = True` for the probes.
3. Keep pumping through context creation, work, close and process exit. Each operation requires a positive pace up to 100 and age **under 480 ms**. Even an RM stall during context setup or teardown can invalidate the result. Do not extend or synthesize the lease. Require exit 0, exactly one JSON line under 4096 bytes with `camp=2`, matching `probe`, `ok=true` and `quarantined=false`. Save stdout and stderr.
4. On failure or timeout revoke immediately, reap children, preserve the watchdog phase at bytes 64–127 and stop. After the last success call `guard.leave()`, reap, and independently verify vacancy, health, counters and logs. A revoked page cannot start the next probe.

| Mode | Required result |
|---|---|
| reject-s30 | `lookup=fitq_input`, `cuda=500`, no quarantine. With no other lookups the rejection precedes all streams, allocations and launches. The offline call trace verifies zero allocation calls and successful module unload and context destruction. |
| vectors | `halves=18`, `rows=2432`, `masked=215`. Nine pairs of `relative_l2_squared` in code order, die 0 then 1. Each must be finite and at most 1e-8, equivalent to relative L2 at most 1e-4. All reordered streams are read back exactly. Masked outputs must be zero. |
| exchange | `dies=2`, `rows=3`, `scatter=true`. Both directions of the pitched Mixer exchange and both DtoD scatters are read back, including padding. |
| Each pointwise operation | `dies=2`, `words_per_die=256`. Bitwise FP32 match on both dies. |

The probe checks the SHA-256 of the same bytes it consumes. It accepts no arbitrary kernel, input path or simulated lease. Exit 1 means result write failure, 2 means arguments or environment, 3 means a mapping, driver, lease, digest, comparison or teardown fault. Any other exit also fails qualification.

## Rebuild current sources offline

The receipt and bundle above describe the original release. Current sources include the [direct S30 probe](../s30/README.md) and produce a different `k80` binary. Preserve `camp2/dist` and its manifest. Use a fresh output directory with the local pinned Debian packages and audit fixtures available.

```sh
OUT="$HOME/.cache/tmp/camp2-rebuild" bash bullseye/check.sh --camp2
```

[Qualification log](qualification.log) and [guard replay](guard-replay.log) exercise real Blood binaries on simulated hardware, with the pinned CPU kernels supplying results. The guard replay uses only the offline controller functions. The ordinary gate retains the earlier replay profile for comparison. See the live receipt above for the separate hardware run.
