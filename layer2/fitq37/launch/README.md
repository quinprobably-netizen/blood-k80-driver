# One native FITQ projection

For one 256-row FQ4 projection with 384 inputs, the input transform has three blocks and the projection has two. Each block is a single 32-thread warp. The [Blood planner](planner/main.blood) builds a separate descriptor and constant bank for each kernel. It writes 32 and 1 at bank offsets 0x28 and 0x2c. The projection programs check these values before touching memory. Both stages name the same scratch allocation.

[The release check](../check-disassembly.sh) assembles this workspace with the existing projection compiler, frozen SM37 files and frozen [dispatch](../../dispatch/descriptor.blood) encoder. It builds `fitq37-plan`, which only reads a request and writes bytes. It never opens a device.

## Byte format

Run `fitq37-plan FORMAT` with exactly 232 bytes on standard input. All numbers are little endian. Start with row and input counts as two u32 values. Both must be positive multiples of 128. Rows are limited to 1,048,576 and inputs to 16,384. Write 14 pairs of u64 values giving the base address and size of each mapping in bytes, in the order below. Let R be the rows on this die, I the inputs and T the tile size in bytes (see the [format table](../../engine/README.md#formats)).

| Index | Role | Minimum bytes | Alignment |
|---|---|---|---|
| 0 | Packed streams | (R/16) × (I/16) × T | 16 |
| 1 | Row scales | 4R | 16 |
| 2 | Input signs | I/8 | 4 |
| 3 | Output signs | R/8 | 4 |
| 4 | Mask | R, or the pair (0, 0) for no mask | 4 |
| 5 | Input x | 4I | 16 |
| 6 | Output y | 4R | 16 |
| 7 | Scratch and block sums | 4(I + 128) | 16 |
| 8, 11 | Input code, projection code | Length of each raw program plus 256 | 131072 |
| 9, 12 | Constant banks | 512 each | 256 |
| 10, 13 | Launch descriptors | 256 each | 256 |

The table describes the single-vector CLI. The worker also calls `pair_cached` with `vectors = 2` for [paired projections](../../engine/check-fused/README.md#launch). That path keeps the 232-byte request and grid sizes, doubles the buffer minima at indices 5–7 and writes 2 at offset 0x18c in both banks. Code sizes and register counts come from the selected programs. The cache distinguishes both the format and the vector count.

Mappings must start at or above 4 GiB, end within 40 bits and occupy disjoint 4 KiB pages. Null is reserved for the absent mask. The planner checks virtual spans only. The [bank](../../engine/resident/bank.blood) owns the allocations. The [executor](../../engine/execute/run.blood) also checks their handles, names, windows and placement.

Use the output only on exit 0. There are two 792-byte records in execution order. Each is a 256-byte QMD, a 512-byte bank and six u32 compute method words. The entry offset is zero relative to that stage's code base. The [native worker](../../engine/README.md) builds these records internally, binds each raw program and its stack, checks completion and keeps scratch alive through the second stage. Its command line accepts no launch records or arbitrary code.

[The verifier](../verify_launch.py) reads the emitted words, compares register counts with ELF metadata, checks the grid, bank pointers, dimensions and method addresses, and runs the NVIDIA disassembly against the bank bytes on the CPU. Its memory model gives the first stage read access only to x and the input signs, with scratch as its only writable buffer. The second stage can read scratch and write only y. No hardware instruction scheduling or DMA is simulated.

[The large case](../check_head.py) takes the byte counts from the [Layer 1 layout test](../../../k80/k80_tests.blood). One FQ6 half has 131,072 rows and 3,072 inputs. The planner accepts a 301,989,888-byte stream whose address crosses a 4 GiB boundary and rejects a stream one byte shorter. The interpreter only supplies packed data, signs and scales for the last 128 rows. An access to any earlier row fails.
