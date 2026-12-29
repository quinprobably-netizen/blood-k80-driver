# Blood-Qepler on the R470 driver

This tree tests Blood-generated code with the existing CUDA Driver API. The GPU program comes from the [FITQ compiler](../layer2/fitq37/projection/README.md). No CUDA compiler, PTX assembler, native DRM queue or operating system change is needed to produce it.

The standalone `blood-qepler` release is published as a separate repository whose launchers require the simulated driver. Hardware identifiers, SSH pilot runners, and raw trial records remain outside this public export.

On 28 December 2026 the guarded vector trial (live pilot harness omitted from this export) passed on both K80 dies under R470. All 2,432 output words matched the CPU prediction across nine formats. The [real-weight check](inference/README.md) reached its time limit without returning a token. Real-weight inference remains unverified.

## What to run

| Question | Evidence |
| --- | --- |
| Does the standalone compiler package work? | Standalone `blood-qepler` default suite, 42 groups. The optional CUDA and campaign groups were excluded. |
| What bytes does the compiler emit? | [Build and CPU answers](compiler.sh) and [independent image inspection](image/README.md). |
| Does the host launch the right program on each die? | [R470 launch checks](../k80/check-qepler/) and the [CPU interpreter](emulate/README.md), which executes the instruction words from the loaded module. |
| Does the decoder produce the same scores, caches and sampled tokens? | [qmodel](model/README.md) and [tests](model/check.log) with generated weights. |
| Can Blood match the original engine? | [Exact-order trace](model/README.md#exact-order-trace): all 33,812,480 bytes on a synthetic 40-layer model with both dies emulated. |
| What could explain the timeout? | [CPU replay and bank analysis](pressure/README.md). The trial had no per-phase record. |
| How is the board protected? | Single-use pilot harness and failure drills (omitted from this public export). A rehearsal does not use the card. |

The model command accepts token numbers. It compiles the same ten kernels at startup, places weights on demand, and checks each output row against the CPU by default. The host still runs attention, recurrence, routing and sampling. These checks establish no throughput target.

## Follow one projection

For a masked matrix, the host splits rows between the dies and uploads each half in v4c order. Six of the nine formats need a word permutation. The device receives separate scale, sign and mask arrays. Selecting S30 metadata here would address different bytes.

Each die first runs `fitq_input` for the shared input and then `fitq_project_<format>` for its own rows. Both use one warp per block and zero dynamic shared memory. The grid is the number of input columns or output rows divided by 128. These entry names also exist in v4c, whose normal launch can use several warps and dynamic shared memory. Passing that geometry to the generated projection would make it exit without writing an answer. The host must bind the image and launch policy together.

For example, every routed expert's second projection in the [published layout](../layer2/engine/published/layout.txt) has 768 rows and 4,096 inputs. The [model worker](model/card.blood) splits the rows evenly. On each die the input transform gets 32 blocks, then the projection gets just three blocks of 32 threads. At most three of the die's 13 SMX units can work on that projection. The [launcher](../k80/device.blood) waits for both dies after each matrix, and the checked path repeats the arithmetic on the CPU.

The [decoder](../layer2/engine/decode/forward.blood) supplies all ten selected experts together. The experimental [`--group-experts` mode](model/README.md#grouping-expert-outputs) queues their independent second projections on separate streams, exposing 30 projection blocks per die for a token. These counts describe available parallel work. The trial used the serial path and did not record sustained utilization or establish which phase cost the most time.

The [probe](probe/main.blood) accepts only the nine synthetic cases in the [Camp 2 fixture](../camp2/pack.py). It verifies the uploaded stream bytes, checks each pair of results before continuing, and withholds stdout until both contexts have closed and the lease has been rechecked. The coordinator still owns the final decision after checking telemetry and postflight state.

Two numerical tests answer different questions.

- The one-warp arithmetic must match [Blood's CPU implementation](../layer2/fitq37/projection/compiler/oracle.blood) bit for bit. [oracle.py](oracle.py) uses the fixture's expected upload order, computes nine per-format digests and checks the aggregate before the build. A one-bit difference stops the probe.
- Each die must also meet the original relative L2 limit of 0.0001 against the independently generated reference. That reference can round differently. Every masked row must be positive zero.

## Offline checks

From the repository root, with Blood 0.0.19 and the pinned [Debian 11 packages](../bullseye/bullseye.txt) on the development machine, run

    bash qepler/check.sh

Pass `--exact` to `qepler/check.sh` to build and qualify the exact-order FP64 probe (`vectors-qepler-exact`, `qepler-compat.cubin` `7f9d5f9f939a4f18bcac106b414783755603322f46f648df198abdbbdd946206`, aggregate oracle digest `ebeb0a424e98c4913c4deaab33e4b661766e9ff3ec4954d8f95643038a36d3ba`) without altering the default `qepler-vectors-002` artifacts.

Set `PACKAGES` to the directory containing the five `.deb` files. To keep the tested pilot files, set `OUT` to a new directory. The build refuses an existing output directory. Keep the manifest and its three files together. No check in this command contacts a GPU.

The harness binds the simulated driver inside a private device and network namespace. It checks the actual launch sequence, outputs and cleanup. The negative cases exercise stale leases, changed inputs, failed launches and teardown, and corrupted results.

## Scope

The short vector trial establishes loader acceptance and correct results for those inputs. It does not measure sustained power, throughput or full-model accuracy. Each card trial needs a fresh reservation and explicit approval. The original Camp 2 measurements cover other images. Keep the [native driver hardware requirements](../ARCHITECTURE.md) separate.
