# A card that runs the FITQ code

A test-only card for the two FITQ launches. The [fake DRM device](../../drm_ffi/fake_drm.c) plays the kernel: buffers in a memfd, mappings, command words, fences. When it meets a launch descriptor with entry 0, it sends the memfd and every mapping of that address space to a second process. [device.py](device.py) there reads descriptor, bank, SM37 code and arguments through those mappings, runs the code on the [CPU interpreter](../../fitq37/projection/verify/machine.py), and puts the words that the code stored back into the memfd. Then the fake writes the fence.

For packed projections the card learns neither the format nor the expected answer. A launch counts as `input` or `project` by where it stored.

For [decoder operations](../check-math/README.md), the bank word at `0x190` selects a memory layout. Zero is the original FITQ layout. Values 1 through 5 denote Dot, Mix, Scale, Rank and Gather. The simulator uses this tag, the dimensions and the gather count to bound both input regions and the output. It still fetches and interprets the instructions at the submitted address. It never calculates an answer from the tag. The three argument slots retain the names `streams`, `row_scales` and `y` in fault scripts.

A is at most 262,144 words, and so is what Gather picks. For the tables of the KV cache there is more room: up to 17,920 rows of at most 256 for Dot, Mix and Gather, and up to 2,048 picked rows of at most 256. One row more ends the channel. A counts as exactly 4 × rows × width bytes.

**No K80 took part in this.** It says whether bytes, addresses and order of work are right. It says nothing about timing, instruction waits or caches.

## Two vectors

One pair of launches can do two tokens. With `0x190` at 0, the word at `0x18c` says so: 0 is one vector, 2 is two, and nothing else is let through. Both launches need the 2. Rows, inputs and grid stay those of one vector. Weights, scales, signs and mask are there once. The other three arguments have the second vector right behind the first:

| Argument | Vector t starts at byte | Bytes of one |
|---|---|---|
| `x` | t × 4 × inputs | 4 × inputs |
| `y` | t × 4 × rows | 4 × rows |
| `scratch` | t × 4 × (inputs + 128) | 4 × (inputs + 128) |

Of each scratch vector the code writes the first inputs + inputs/128 words. Room behind the second y, as the executor keeps for a block too many, is not part of y.

The word sets bounds and nothing else. What runs is the submitted code. Code for one vector gets its fence under a 2 and leaves the second vector as it was. `tokens` in the record shows that, and so do the marked words that the program left in y or scratch.

## Use

Build the fake with `c_sources: ["drm_worker.c", "fake_drm.c"]` and `c_flags: ["-DFITQ_TEST_DEVICE"]` in `drm_ffi/package.blood`. The build folder needs `drm_ffi/`, `simulator/` (a copy of this folder) and `projection/verify/` side by side. Without the flag the fake is what it was. A real worker has no `FITQ_TEST_FD` in it.

    import device
    p = device.run([worker, ...], stdin_bytes, env={"FAKE_DRM_REPORT": "1"}, timeout=30)

`p` is a `subprocess.CompletedProcess` with bytes, and two more attributes:

- `launches`, a dict for each FITQ launch in order: `die`, `kind`, `code`, `qmd`, `bank`, `arguments` (the eight pointers), `blocks`, `rows`, `inputs`, `registers` and `used` (given by the descriptor and named in the code), `steps`, `loaded` (first and last byte read of each argument), `out`, `words`, `sha256` of the words that landed, `faults`, `error`, `seconds`. With two vectors these cover both, but `rows` and `inputs` are those of one.
- `launches[i]["tokens"]`, a dict for each vector of a projection, so one or two. `loaded` has what was read of its x or scratch, counted from its own start, and `stored` how many words the code stored. `words`, `out` and `sha256` are those that landed. Decoder operations have none.
- `launches[i]["video"]`, the arguments whose address leads to video memory.
- `unfired`, the faults that were asked for and never happened. Check it, or a test can pass for nothing.

A launch that ends the channel keeps `loaded` and `tokens` as they were by then, with 0 for `words`. For two vectors `error` says where: `load of 16 bytes at 0xe00001000 is outside every argument: byte 0 of x[1], where its buffer is not mapped`.

`device.Broken` means that the test or the card is wrong, never the program.

Each launch records `mappings` and `peer_busy`. The latter counts other dies with a compute submission pending when this launch executes. Empty health submissions do not count. The interpreter itself processes the launches one by one. These counters show submission order and cannot measure concurrent K80 performance.

[The service checks](../verify_service.py) supply an optional `lease_fd` to `device.run`. Only the worker inherits that descriptor. The synthetic lease page is sealed against changes of size and has no authority over a real board.

A launch computes inside the program's `GEM_CPU_PREP` call, so the worker's call limit has to be longer than the launch. On a busy desktop an FQ6 launch took 0.1 s for 128 by 128, 1 to 1.7 s for 512 by 1024 and 4 to 6 s for 1024 by 2048 (rows by inputs). The time grows with their product, so by that rate 4096 by 4096 would be past the 30 s limit as it ships. A projection of two vectors took up to twice as long as one, 4 to 8 s for 1024 by 2048, so a pair comes near the limit at 4096 by 2048. Over a table of 17,920 by 256, Dot took 4 to 5 s, Mix 5 to 6 s and Gather of 2,048 rows 1 to 3 s. A limit of 300 ms makes good launches look like hangs.

The Dell, the second build machine, is slower. With another job beside it, that pair took 12 s there, and Dot, Mix and Gather over the large table took 16, 23 and 7 s. A test that may run there should have more than 30 s for such a table and for a pair above 2048 by 2048.

## Faults

Those of the fake work on FITQ launches too: `FAKE_DRM_FAULT`, and `FAKE_DRM_STAGE` with `FAKE_DRM_AT`, where input and projection each count as one launch. `FAKE_DRM_FLIP=N` flips bit 0 of `y[N]` in every projection. The second of two vectors starts at N = rows.

`FITQ_TEST_FAULTS` is a list with commas. The number in front counts FITQ launches from 0.

| Entry | What happens |
|---|---|
| `1:before:ROLE:BYTE:BIT` | Flips a bit in the card's memory just before the launch, and it stays flipped |
| `1:after:ROLE:BYTE:BIT` | The same after the results are in |
| `1:partial:WORDS` | Only the first WORDS results land. The fence comes as if all had. With two vectors the second one's come last |
| `1:partial:WORDS:1` | Only the first WORDS results of vector 1 land, and all of vector 0. With `:0` the other way round |
| `1:fault` | The channel dies without a fence |
| `1:hang` | No answer, ever |

ROLE is `streams`, `row_scales`, `input_signs`, `output_signs`, `mask`, `x`, `y`, `scratch`, `qmd`, `bank` or `code`. BYTE counts from the pointer, so byte 4 × rows of `y` is the first of vector 1.

`0:partial:N` is the one to think about. A kernel can die and its fence still come, and the kernel's log may be the only place that says so. If `fitq_input` dies like that, the projection reads old scratch and `y` is complete and wrong. Only marked words in scratch show it. `fitq_input` writes the first inputs + inputs/128 words and leaves the rest of the inputs + 128 alone.

## What ends the channel

Unmapped memory. An access outside the extents that the bank's rows and inputs give, even on a mapped page. A second store to a word. Stores to two arguments, or loads from the one that is stored to. Output that shares memory with anything else of the launch. A descriptor that differs from the frozen encoder in more than grid, bank address and registers. More registers in the code than the descriptor gives. A word that `decode.py` cannot read, on any path that control can take. A stack smaller than 13 units need. A loop without an end. Results are stored only when the whole launch is over, so a launch that ends like this stores nothing.

For two vectors also: a mark other than 0 and 2. Rows or inputs that are 0, no multiple of 128, or above 1,048,576 and 16,384. Two arguments whose addresses overlap at the doubled sizes. Those end the channel before the first instruction. An access that lies in no vector or across two. An x, y or scratch that runs on into another buffer than the one it starts in. Two vectors of the output in the same memory.

What a card would do without a complaint, this one does too. A grid that is too small, a bank without the block width or stale scratch give a fence and incomplete or wrong results. So does an x of the second vector that leads to the memory of the first.

## Limits

- `y` is only as right as the interpreter. [Its own checks](../../fitq37/projection/README.md) compare it with NVIDIA's code. Instruction waits are for `waits.py`. A control word is looked at for its form alone.
- Caches are not modelled. New bytes at an address that was used before are always seen, also without the flush that a card needs.
- One launch at a time, all blocks in order, each store once. No race between blocks can show.
- The streams' end is not known from a launch. A read too far shows only at the next argument, at a hole, or in `loaded`.
- The rules for descriptor, stack and the 256 bytes behind the code are those of `dispatch/` and Mesa. No card has confirmed them.
- No launch across dies, and no VRAM of its own: all memory is in the memfd.

## Check

    bash layer2/engine/simulator/check.sh
    bash layer2/engine/simulator/check.sh --blood
    bash layer2/engine/simulator/check.sh --mutants

[check.py](check.py) drives the card with [a small program](client.py) that shares only the planner's bytes with the Blood packages. Answers are compared with the scalar reference in `fitq37` bit by bit and with the v4c vectors to 1e-4.

The check builds its tools from this checkout. An older `dist/` can have valid checksums and still lack paired kernels. To test a specific compiler and planner, set `TOOLS=DIR`. If the directory contains `fitq37.sha256`, both executables must match it. [check.log](check.log) records three runs on the Dell with the earlier fake DRM implementation, before the video memory budget queries were added.

- **Two vectors.** The compiler's own programs for two, in every format, each vector against the scalar reference for that vector alone. The planner's tool plans for one, so the client puts the mark and the registers of the other program into its records. A `fitq37` without those programs ends the check. The executor's own launches for two are not part of it.
- **What must be refused.** Wrong marks and sizes, holes, foreign buffers and doubled pages run in a memory made by the test. Afterwards every byte of it is compared with what was there before.
- **Tables.** The largest Dot, Mix and Gather run with the code from [check-math](../check-math/README.md), against the functions that the host uses.
