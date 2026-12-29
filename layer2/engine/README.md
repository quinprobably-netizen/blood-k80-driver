# One token on the native K80 path

For token 7 in the small test model, the first layer reads its embedding and projects it into queries, keys, values and gates. Each packed projection goes through the Blood compiler, the launch planner and the nouveau queue. The decoder uses those results for its recurrent and attention updates. The final projection produces 256 scores, from which the decoder samples a token and feeds it back through the same weights.

**The evidence is offline.** The test device runs the submitted instructions on the CPU. The native worker has yet to run on a K80 or with published weights. These tests do not measure hardware throughput or establish a safe service configuration. The production R470 setup stays separate.

**Numerical agreement depends on the arithmetic.** The [40-layer comparison](check-decode/README.md#checks) uses synthetic weights at the published shapes. With the original CPU operation order and rounding, `decode compat` [matches all 33,812,480 bytes](check-decode/compat.log) from the unchanged C++ engine. This covers both score vectors and 88 cache arrays. By default the worker uses the original SM37 kernels' arithmetic, which `decode trace` reproduces. In [that comparison](check-decode/published.log), both ordered top-20 lists agree, but both score vectors and 27 cache arrays exceed the 0.0001 relative L2 limit. With [split inputs](check-decode/README.md#parity), `decode parity` stays below the limit on all 90 arrays (maximum 1.83e-5). The four-layer native worker checks use a different fixture. The full-sized [Qepler exact trace](../../qepler/model/README.md#exact-order-trace) is not a native DRM run.

## Who owns what

1. [The decoder](decode/forward.blood) maps the model read-only and batches independent projections into stages. The [session](decode/session.blood) commits a [draft](decode/cache.blood) only after a feed succeeds. That includes the new keys, values, index and recurrent state. A failed sample leaves the random generator unchanged.
2. [The board](worker/device.blood) checks for two distinct render devices, each reporting vendor 10de, device 102d, chipset f2 and 13 units. Each die owns a [bank](check-resident/README.md), one stack and two launch workspaces. The 11 GiB per bank is a software budget including page rounding.
3. [The loader](worker/native.blood) counts potential weights by role and rounded size from the index. It uploads a matrix the first time a stage needs it. With 384 rows, die 0 takes 128 and die 1 takes 256. A 128-row matrix goes to die 0 alone. The split happens inside each group of 16 inputs, before the [v4 reorder](../../k80/reorder.blood). Each upload uses chunks of at most 1 MiB. The bank checks each subrange and its padding before publishing its address. Only the parent allocation is bound and freed.
4. [The scheduler](worker/scheduler.blood) submits on both dies before waiting for either to finish. While one workspace runs it prepares the next. Each channel permits one outstanding submission, including health checks. A die may finish first or run out of work. The scheduler joins rows by their original call and row offset. The diagnostic packet modes keep a serial order.
5. [The executor](check-execute/README.md) shares [compiled code](../fitq37/launch/planner/codes.blood) across projections and dies. Both program caches check the slot, kernel identity and contents before writing to the driver. Each launch gets commands, a descriptor and a sequence number for the current buffers. The input transform must finish and pass its checks before the projection uses its results. A completion requires the right fence, kernel idle, intact guards, finite words and a healthy channel.
6. [The decoder kernels](check-math/README.md) run between stages on die 0. They calculate attention and index dot products, weighted values, RMS sums and scaling, expert ranks and sparse KV gathers. [The launcher](arithmetic/math.blood) caches the five programs. By default [the worker](worker/math.blood) splits a large table by rows for Dot and Gather, and by columns for Mix so each sum preserves its original order. With [resident KV](check-kv/README.md), one launch can read the full table. The host compares rows against its saved copy and uploads from the first change.
7. A fence cannot prove a reused address held fresh data. The worker compares every result bit for bit with a scalar replay. A mismatch or failed launch stops both banks, retains uncertain mappings and suppresses the answer. A one-shot command closes the banks and channels before writing its result. A persistent session can publish only a complete successful reply. A later fault ends that process.

## What stays on the host

The decoder keeps the authoritative KV history, builds each causal prefix, applies softmax, sigmoid and square roots, updates recurrent state and samples tokens. FP16 projections stay on the CPU. [Unsupported math shapes](decode/offload.blood) may execute on the host before any device work for that operation. A failed submission never falls back to the CPU. The CPU replay remains mandatory on the device path.

By default, weights and launch data use coherent system memory, only the stack uses video memory, and each launch takes one vector. The worker does no peer DMA or weight eviction.

## Model options

For a two-token prompt such as `7,15`, both calls to a layer's key projection need the same matrix. With `--fuse-pairs` each die reads its part of that matrix once for both inputs. The [scheduler](check-schedule/README.md) tracks each input and returns each row to the original call. The CPU checks both answers before the caller receives either.

Put these options before `trace`, `generate` or `serve`. Each option may appear once, in any order. The copy engine needs a video destination. The [service adapter](../serve/README.md) fixes them for the worker's lifetime.

| Option | What changes |
|---|---|
| `--parity` | Use original host rounding and split inputs with the default projection kernels. Check both parts. |
| `--exact` | Use original host rounding, matching SM37 transforms and projections, and matching CPU replay. No input split. Mutually exclusive with `--parity`. |
| `--video-weights` | Request video memory for the packed streams on each die. Scales, signs and masks stay in system memory. |
| `--video-kv` | Keep a [copy of attention rows](worker/kv.blood) on die 0. The CPU owns the history. Selected rows for sparse attention use system memory. |
| `--fuse-pairs` | Use [two-vector programs](check-fused/README.md) for calls sharing a matrix within a stage. An unpaired call uses the single-vector program of the same rounding order. One-token decoding still has one vector per launch. |
| `--copy-engine` | Transfer packed streams or KV through the [A0B5 copy engine](../submission/copy.blood). Requires `--video-weights`, `--video-kv` or both. |

Without `--copy-engine`, the video options use CPU mappings through BAR1 for upload and readback. With it, each die that needs transfers must accept the copy class on its graphics channel. The [bank](resident/bank.blood) waits for the kernel and the copy engine's completion number, then checks the returned bytes. A rejected class stops this mode. The worker never switches to a mapped transfer on its own. The [simulated memory checks](check-video/check.py) cover placement, insufficient space and fault handling. Whether mapped transfers work reliably on a GK210 is still open. Fewer simulated launches give no hardware timing result.

## What fits

The [index check](footprint.log) resolves 29,664 tensors across 40 layers, including 28,985 packed matrices. It uses configuration and index metadata only. With the default options, 4 KiB pages and every expert loaded, each die has 122,695 weight views in 722 weight allocations. Pooling saves object and mapping overhead. All subranges still occupy whole pages.

| Per die | Die 0 | Die 1 |
|---|---:|---:|
| Weight bytes | 11,796,705,280 | 11,796,705,280 |
| Workspace bytes including stack | 6,836,224 | 4,603,904 |
| Total GEM objects | 752 | 749 |
| Bytes left in the 11 GiB budget | 7,618,560 | 9,850,880 |

Die 0 also holds the decoder inputs and output. Kernel allocation rounding can consume the remaining margin. The driver decides what fits. The host KV cache, file mappings and driver overhead are separate costs. Reproduce the estimate with `fitq-decode check CONFIG INDEX` and `python3 footprint.py INDEX` from this directory.

### Planning video memory

Run `python3 -IB footprint.py --video published/config.json published/layout.txt` to estimate separate budgets for packed streams in video memory and the smaller tables in system memory. The calculation includes paired prefill workspaces, 128 KiB rounding of video allocations and 4 KiB rounding of system allocations. A video block can hold up to 32 MiB of same-size views. A larger single view, including each 288 MiB output-head slab, gets a block of its own.

The published model needs 349 video blocks per die for packed streams. On die 0 the keys, values and index for 17,920 tokens need another 350 MiB. Including the stack, that leaves 90,177,536 bytes under an 11 GiB video limit. The host-side tables, launch buffers and selected rows on that die need 454,393,856 bytes of a separate 512 MiB system budget. These numbers describe allocation requests. The estimate cannot detect competing users, driver reservations, fragmentation or eviction by nouveau.

BAR1 also limits the size of each video buffer the CPU can access. In Linux 7.4-rc7, nouveau's `gf100_mem_map` reserves a range for the entire buffer even when the worker writes just 1 MiB at a time. The single cache buffer needs a 350 MiB range on die 0. Each output-head slab needs 288 MiB on its die. Allowing the driver 16 MiB raises the minimum BAR1 sizes to **366 MiB on die 0 and 304 MiB on die 1**. A large enough BAR1 can still lack a contiguous free range when the CPU first touches a mapping.

The estimate also gives the cost of using the A0B5 copy engine. With `--video-kv` alone only die 0 stages transfers. With `--video-weights` both dies do. Each participating die reuses a 4 KiB command page, a 1 MiB upload area and a separate 1 MiB readback area. With both video options this raises system allocations to 456,495,104 bytes on die 0 and 450,060,288 bytes on die 1. The video requirement is unchanged. The worker avoids BAR1 mappings for those buffers. Nouveau still uses BAR1 internally, and the board must expose the copy class on the graphics channel.

The estimate also leaves 64 MiB of free video memory per die for the driver. This reserve applies to the reported free memory before taking the smaller of the remainder and 11 GiB. It does not consume an extra 64 MiB of the 11 GiB budget when the card has more free.

## Offline reproduction

From the project root, with the local Blood toolchain and build queue installed, run

    OUT="$PWD/layer2/dist" bash layer2/engine/check.sh
    (cd layer2/dist && sha256sum --strict -c fitq-run.sha256)

To test the [chat server](../serve/README.md) with the same temporary workers, append `--with-serve` to the engine check command. This requires the local tokenizer package and vocabulary described in the server instructions. To select individual tests, use for example `--with-serve test_chat test_engine.Simulated.test_chat`. The test HTTP listener is inside the sandbox. An unsuccessful check leaves the binaries in `OUT` alone.

To include the [Blood supervisor](../supervisor/README.md) on synthetic sensor files, build it in a private directory and pass that directory to the same check. The engine check also exercises lease expiry, pacing and a hung DRM call.

    bash -ec '
        work=$(mktemp -d "$HOME/.cache/tmp/k80-handoff.XXXXXXXX")
        trap "rm -rf -- \"$work\"" EXIT
        bash layer2/supervisor/build.sh "$work"
        bash layer2/engine/check.sh --with-serve --supervisor "$work"
    '

To repeat the 40-layer CPU comparison, allow 3 GB of scratch space. The test checks the three math functions against the host's math library, builds the decoder and runs both feeds in one session. The acceptance limit is 0.0001 with the same winning token. Look for `identical bytes: yes` to confirm exact agreement too.

    cd layer2/engine; bash check-decode/compat.sh published/config.json published/layout.txt 5,262143 1000

To check the published layout against the Blood allocator, use the included index. The test exercises eight placement orders on each die, then writes and reads back a generated pattern across every weight. For the video layout it budgets 350 MiB on die 0 for attention and allows 8 MiB per die for later system allocations. A one-page shortfall in system memory or VRAM must stop loading before the first upload. The mapped path also checks for a shortfall in BAR1.

    bash layer2/engine/check-resident/check.sh --index layer2/engine/published/layout.txt

To compare the two upload paths, [check-video](check-video/check.sh) builds private workers with fixed placement settings. It gives one mapped worker a buffer the size of the staging area so subsequent GPU addresses match. On each simulated die, the graphics commands from both workers must have the same digest. Each two-token trace must match the scalar decoder. The cache-only fixture reserves room for KV. The [supervised service test](../serve/tests/test_engine.py) exercises KV transfers with the worker's BAR1 access disabled.

    bash layer2/engine/check-video/check.sh

[check.sh](check.sh) builds the real worker first in [box.sh](../../box.sh), where graphics nodes, the network and NVIDIA libraries are absent. It checks that binary on a nonexistent render node. It then rebuilds a separate test binary with the [memfd device](simulator/README.md). The simulator follows GPU addresses from the submitted command stream to the descriptor, arguments and raw program. Its interpreter has no access to the expected answer. Only the production worker and scalar decoder are retained.

[The integration test](verify.py) and its [release results](release.log) cover preordered and stored streams against all 18 pinned die slices, including an unequal split and signs starting two bytes off word alignment. It reuses buffers with changing input and requires an empty stdout on faults, including the final close. The four-layer synthetic model exercises recurrent and indexed attention layers, a dense block and routed experts. The test compares both the scores and cache to the scalar decoder and to an independent [dense Python calculation](check-decode/oracle.py). It also compares two seeded sampling steps and checks for an injected finite bit flip.

The [test-only tile probe](arithmetic/probe.blood) checks the published attention dimensions of 2,048 by 256 against an integer oracle. The model test also lowers the sparse selection threshold to one, so a two-token batch crosses it. [The service checks](verify_service.py) exercise session reuse, close, revocation during a submission and an interrupted sample. The [earlier component checks](review.log) include a separate eight-token trace in groups of 3, 4 and 1 against the size-adjusted K80 C++ code and the dense implementation.

The [independent checks](integration.log) cover test cases from all five changes, the per-die memory calculation and a complete HTTP request through the simulator. A cache hit still asks the guard to check the lease. If the supervisor has tripped while the server holds the session lock, the old scores must be discarded.

The [scheduler tests](check-schedule/release.log) also vary the relative speed of the dies. A failure with work in flight stops further submissions on both dies. Final teardown begins only after all buffers are idle. If releasing one fails, [the bank](resident/bank.blood) can release other idle buffers on that die without retrying the failed handle. A hung call stops even those releases. A failed close suppresses the one-shot answer.

To exercise just the scalar decoder without a device, run the following from the project root. The generated files contain synthetic data. The first argument of the fixture command is an existing empty directory.

    scratch=$(mktemp -d "$HOME/.cache/tmp/fitq-sample.XXXXXXXX")
    layer2/dist/fitq-decode fixture "$scratch" 174 12 14 16 20 32 36 40 44 48
    printf 'PROMPT 7\nGENERATE 2 0.85 0.92 13\nQUIT\n' |
        layer2/dist/fitq-decode serve "$scratch/config.json" "$scratch/index" "$scratch"

## Formats

| Format | Words per 16 × 16 tile | Bytes | v4 permutation |
|---|---:|---:|---|
| fq1p5 | 12 | 48 | eight tiles |
| fq1p75 | 14 | 56 | eight tiles |
| fq2 | 16 | 64 | none |
| fq2p5 | 20 | 80 | one tile |
| fq4 | 32 | 128 | none |
| fq4p5 | 36 | 144 | one tile |
| fq5 | 40 | 160 | one tile |
| fq5p5 | 44 | 176 | eight tiles |
| fq6 | 48 | 192 | none |

## Worker contract for the isolated spare

The command names below describe the interface. Every call also needs a final literal `--on-the-spare-k80`. The flag cannot detect a safe host. Before testing the worker on a physical board, follow the [spare-only gates](../nouveau-gk210/PATCH_SPEC.md), including fault retirement, power and ECC coverage and the [address reuse experiment](../probes/README.md#deliberate-address-reuse). The [service adapter](../serve/README.md) needs an independent supervisor. The simulated lease used by the tests is never evidence of live power, thermal or ECC coverage.

| Arguments after fitq-run | Input and output |
|---|---|
| `project DEVICE FORMAT` | One preordered die, using the packet below |
| `pair LEFT RIGHT FORMAT` | Two preordered slices, same input, answers in left then right order per frame |
| `matrix LEFT RIGHT INDEX ROOT NAME` | A named packed matrix from a nano1 index and its mapped files. One FP32 input vector on stdin, one FP32 result on stdout |
| `trace LEFT RIGHT CONFIG INDEX ROOT RUN...` | Each run is a comma-separated list of token IDs. Returns FP32 scores after each run followed by each layer's state, filter, keys, values and index in that order |
| `generate LEFT RIGHT CONFIG INDEX ROOT PROMPT COUNT SEED TEMPERATURE TOP_P` | Comma-separated token IDs as prompt. Returns COUNT little-endian u32 token IDs. No tokenizer is involved |
| `serve LEFT RIGHT CONFIG INDEX ROOT` | Reusable worker for the supervised adapter. Requires a fresh lease and both watched PCI addresses before opening either device. |

For `serve`, the adapter passes a lease descriptor in `NANO_GUARD_FD`. The real worker also requires `NANO_GUARD_BOARD` with two distinct PCI addresses in device order, for example `0000:03:00.0,0000:04:00.0`. The [guard](lease/README.md) checks the PCI address of each opened file through sysfs before starting either channel. The simulated worker requires the board variable to be absent. The other commands do not start this guard.

The service replies `READY native N` after opening both devices and checking the lease, with N the tensor count. It uses [the scalar line protocol](decode/main.blood). Each complete response is one line. A failed command terminates the worker without returning any prefix of that command’s answer. The caller must discard truncated lines and require exit 0 on shutdown. Keep the lease fresh through close. [The guard](lease/guard.c) also checks it inside the DRM thread, so an operation that runs for many launches cannot keep submitting after revocation.

The binary packet starts with five little-endian u32 values giving left rows, right rows (zero only for project), inputs, mask flag (0 or 1) and frame count (1 to 1024). Dimensions are positive multiples of 128 per active die. The packet carries one bit per input for signs. Each active die then gets its v4 stream, a little-endian FP32 scale per row, one output-sign bit per row and, when flagged, one mask byte per row. All frames follow as contiguous FP32 input vectors. No trailing bytes are allowed. The diagnostic reads at most 1 GiB and holds at most 64 MiB of output. The mapped-file modes use a separate streaming loader.

Exit 1 means a failed run or I/O error, 2 a refusal, 3 an unresponsive kernel call. A timed-out call can remain in the kernel even after the worker stops issuing calls. Treat the device as unavailable until the operator has established its state.
