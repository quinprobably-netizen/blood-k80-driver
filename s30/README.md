# Direct S30 projections in Blood

The offline candidate (`dist/SHA256SUMS`, generated locally and omitted from Git) passed offline on 2026-12-27. The original [Camp 2 receipt](../camp2/README.md#live-results) covers a v4c probe and a separate S30 worker supervised by Blood. This candidate adds the first direct S30 projection path to the Blood owner. It has no silicon result yet.

Only `k80` changed among the five bundle files. The original supervisor, both cubins and the reviewed input file are byte-identical. The [Debian 11 gate](qualification.log) exercised the glibc 2.31 loader. Both [ELF import lists](readelf.txt) match the original release, with 27 Driver API imports in the probe, 24 NVML imports in the supervisor and GLIBC_2.17 as the highest required version. The test libraries stay outside the bundle.

## One masked group

For 128 rows the original upload takes 512 scale bytes, 16 sign bytes and 128 keep bytes. S30 takes 480 bytes total. Without a mask the saving is 48 bytes per group. Weight streams and input signs have the same layout in both formats.

1. `K80.open` verifies the S30 cubin before calling CUDA. Selecting S30 explicitly ties kernel names and the row layout to the same bytes. `reject-s30` still exercises the v4c loader and requires CUDA 500 at `fitq_input` before allocation.
2. `reserve_part` plans each half. The plan's `mask_bytes` counts host keep bytes. Device mask and output sign offsets are zero in S30. The launch passes null in both slots, including the input rotation.
3. [Blood](../k80/s30.blood) checks every scale in the half before metadata transfer. Only FP32 bit patterns from `0x30000000` to `0x3fffffff` fit. Each group stores the low 16 bits, the next byte, paired high nibbles and 32 flag bytes. The low four flag bits select output signs and the high four select rows to keep.
4. The existing pinned stage transfers whole groups and drains before reuse. The [stress test](pressure.py) reads back every byte from a 17-group upload. At 4 KiB it expects 3,840 + 3,840 + 480 bytes, then the 16 input-sign bytes. A bad last scale, nonbinary mask, short mask or incompatible plan must fail before copying or launching.

## Evidence

- [Driver release](driver.log) passed 534 checks and 24 VM tests. This includes 96 direct lookups against the pinned images, the original large v4c transfer and the new masked and unmasked S30 uploads.
- [Guarded probes](qualification.log) ran the Blood binaries with isolated fake libraries. The fake unpacks using the pinned C++ reference and calls the CPU projection through the supplied launch pointers. Both modes match the reviewed 2,432 output words exactly. The S30 probe also reads back 19 groups (9,120 bytes). Its metadata digest matches the independent packer. Injecting a bad finite result or negative zero on a masked row suppresses success.
- [PTX simulation](ptx.py) compared all output and scratch bytes between v4c and S30 on 18 reviewed halves, then on 18 more with varied scales. All pairs matched. Worst per-half relative L2 against the reviewed CPU result was 6.03211 × 10⁻⁷. The original scales leave their bottom eight bits unused, so the second pass exercises all 28 payload bits. The varied pass checks equality between the two programs only.
- These tests cover single-token projections, simulated execution and host data flow. Live scheduling, S30 energy calibration, full-model inference and batch kernels remain separate work. The owner retains the existing rest policy.

## Hardware comparison

The coordinator's original runner pins the old manifest and seven probes. Leave that runner and the Camp 2 bundle intact. A future approved window would need the coordinator to pin this candidate and collect both `vectors` and `vectors-s30` from the same build under its existing guard, lease, preflight and postflight checks. Keep the `reject-s30` control.

Verify the candidate offline from `s30/dist` with

```sh
printf '%s\n' '1864da55bfbd22b9eeaa3127f6f12a8ca5eedb59eb80d35ea1d30fc8649e4e41  SHA256SUMS' | sha256sum --strict -c - &&
sha256sum --strict -c SHA256SUMS
```

After both probes exit successfully, compare their original single-line stdout files with `python3 -IB s30/pair.py vectors.json vectors-s30.json` from the workspace root. The checker requires all 18 halves within relative L2 10⁻⁴, 215 masked rows, the reviewed S30 metadata digest and identical output digests across the pair. Each probe hashes little-endian FP32 words in code order, die 0 then die 1. The GPU digest may differ from the CPU digest. The checker cannot verify provenance or postflight telemetry from two JSON lines.

## Reproduce offline

Use the local audit fixtures, pinned compiler and Debian packages. Run the two builds through the desktop queue, from the workspace root. Keep the output separate from both saved bundles.

```sh
bash check.sh --release --s30
OUT="$HOME/.cache/tmp/k80-s30-rebuild" bash bullseye/check.sh --camp2
python3 -B s30/test_pair.py
```

The pair tests replay the saved offline log and reject a one-bit digest change, bad norms, ambiguous replies and legacy output without a digest.
