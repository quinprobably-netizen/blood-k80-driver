# Native GK210 diagnostics

Everything tested here used the boxed fake DRM device or a guest with no GPU. The render-node modes require a separately approved spare-host window and the [bring-up checks](../nouveau-gk210/PATCH_SPEC.md). A flag does not check the host, the power supply, the sensors or the kernel. No command here authorizes using a production R470 host.

## One process, one owner

[Board](../drm_ffi/persistent.blood) owns a submission host and one or two sessions. Each session has its own DRM file, channel and virtual addresses. A second die must have a different render device number even if the path differs. Both devices must report nouveau, vendor 10de, device 102d, chipset f2 and 13 SMX units. Device numbers establish distinct nodes. Use the preflight PCI topology to confirm both are on the same board.

The host numbers launches across both sessions. It forgets released plans and keeps the generation and sequence counters. Each launch uses fresh buffers and addresses. The worker checks the output immediately after observing the release and again after the kernel reports idle, asks about channel health twice, then waits for idle again. Uncertain work keeps its buffers. A failure stops the entire board. A timeout prevents further system calls to the driver. Nothing is published until the final close succeeds. Discard stdout on any nonzero exit, including a failed write to the consumer.

## Interface

The following are argument forms for `drm_ffi`. Append `--on-the-spare-k80` to every form below. The existing read-only identity query is `ask DEVICE` without a flag. The four choices for K are `dequant`, `offset`, `unsigned_weight` and `unsigned_offset`. L is 1 through 1024. Numeric arguments are canonical decimal.

| Form | Operation |
|---|---|
| `probe DEVICE K L N` | N launches with generated changing inputs |
| `contexts DEVICE K L N` | Two open files on the same die with matching addresses and different data, N launches each |
| `dual LEFT RIGHT K L N` | Two dies, N alternating launches per die. Each consumes the other's last verified result. Every fourth round starts with fresh vectors. At 640 lanes the Router exchange carries the results |
| `batch DEVICE K L N` | N binary input frames, one result per frame |
| `pair LEFT RIGHT K N` | N pairs of 640-lane frames, left then right. Launch both, exchange the two verified outputs using Router, compare both assembled rows. Return each 1280-word row once |
| `exchange LEFT RIGHT EDGE ROWS` | Two complete binary matrices, returned with each peer's part in place. This uses CPU staging through mapped buffers and submits no compute commands |

**Sweeps.** N is 1 through 100000 for probe, contexts and dual. The single ASCII result line records K, L, N, the last four 32-bit fence words on each side and the SHA-256 of every output in launch order. Only the first word of each release is the sequence number. The other words are metadata. The unused session has four zeroes.

After checking the worker exit status, compare a saved result with `python3 -IB check_sweep.py MODE K L N < result`. This independent FP32 reference uses the period of the inputs to check even 100000 rounds in bounded space. It checks the intended shape and sequence. The line alone cannot identify a physical card, distinguish two contexts from two dies, or certify timing. Keep the command, PCI identities, logs and status with the result.

**Input frames.** N is 1 through 1024 for batch and pair. A frame contains a little-endian FP32 scale, L little-endian FP32 inputs and L bytes of weights in that order. Unsigned programs use the bytes directly. The other two use signed two's complement. Each result is L little-endian FP32 values. Truncated, extra and nonfinite inputs are refused before opening a render node. All inputs and outputs for one request fit in bounded host buffers.

**Exchange.** ROWS is 1 through 64. Supply the left matrix then the right matrix, each ROWS × pitch little-endian FP32 words. Offsets below count words within a row, with an exclusive upper bound. Words outside the incoming range retain their original bits, including padding. Only outgoing slices must be finite. See [the independent matrix check](exchanges.py).

| EDGE | Left sends | Right sends | Pitch for 1 / 2–64 rows |
|---|---|---|---|
| router | 0–640 | 640–1280 | 1280 / 1280 |
| mixer | 0–3072 | 4608–7680 | 7680 / 9216 |
| experts | 0–3840 | 3840–7680 | 7680 / 9216 |
| attention0 | 0–3840 | 3840–4608 | 7680 / 9216 |
| attention1 | 3072–3840 | 3840–7680 | 7680 / 9216 |
| dense | 0–3072 | 6144–9216 | 9216 / 9216 |
| shared | 0–4608 | 4608–9216 | 9216 / 9216 |

## Deliberate address reuse

The normal binary refuses both modes below. Only the lab build links [the two-launch experiment](reuse.inc). Set `LAB=1` with `OUT` on the release check to keep that separate executable. The lab takes `rewrite DEVICE` or `rebind DEVICE` and the spare acknowledgement. Both do two 257-lane offset launches at the same addresses, require different inputs, verify both results and return the second result as raw FP32. Rewrite keeps the buffers mapped. Rebind unmaps and releases the first set, allocates a second set, and checks changed allocation identities at equal GPU addresses. The physical page allocator may still reuse a page.

## What still needs hardware

The fake injects an early release, a foreign sequence, a delayed store, an immediate or late channel error, a second-die fault, a one-second busy interval, and process death before the release. [The kernel tests](../nouveau-gk210/reference/retire.c) cover additional interrupt, preemption and timeout orderings. The fake's two processes do not share a physical engine. These checks cannot prove the chip's release ordering, actual preemption, isolation across an engine reset or IOMMU behavior. Deliberately faulting a real engine and killing a client during a measured long-running kernel remain separate spare-host experiments. No fault-generating commands are in the normal binary.
