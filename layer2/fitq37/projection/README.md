# FITQ 2.0 projection kernels for GK210, compiled in Blood

The compiler emits `fitq_input` and `fitq_project_` for each of the nine codes in version 4 of `fitq_projection.h` (fq1p5, fq1p75, fq2, fq2p5, fq4, fq4p5, fq5, fq5p5 and fq6). Every projection computes a whole row from the packed streams to `y`. A [second family](../../engine/check-fused/README.md) processes two vectors per launch and shares the weights.

**Nothing here has run on a card.** All evidence is offline, see below. Not timed either.

## Use

`check.sh` builds the tool in a private folder and leaves nothing behind. To keep a build, copy `../../sm37`, `compiler`, `verify` and
`workspace.blood` to a private folder under `~/.cache/tmp`, and run `blood build compiler -o fitq37` there in `../../../box.sh`.

| Command | Standard output |
|---|---|
| `fitq37 kernels` | The ten names, `fitq_input` and then the codes 0 to 8 |
| `fitq37 pairs` | The ten paired names, `fitq_input2` and `fitq_project2_` for the same codes |
| `fitq37 code KERNEL` | The bare code section, little-endian words |
| `fitq37 cubin KERNEL...` or `cubin all` | An ELF image with the named programs. `all` selects just the ten single-vector programs |
| `fitq37 listing KERNEL` | Address, word, cycles to the next instruction |
| `fitq37 oracle KERNEL` | FP32 results of the CPU reference, for the inputs on standard input |

Exit 0 is done, 1 a failed read or write, 2 a refusal with nothing on standard output. The input of `oracle` is three `u32` (rows, inputs,
1 if there is a mask), then the arrays without gaps. For `fitq_input` with 0 rows: input signs, x. For the others: streams, row scales, output signs,
mask (one byte a row), scratch.

In Blood, use `build(kernel)` for one vector, `build_pair(kernel)` for two, or `program(name)` for either. Use the returned `Built.registers` and `Built.vectors` when planning the launch. The `oracle` command accepts single-vector names only. `tile_bytes(code)` gives the bytes of the streams for 16 rows by 16 inputs.

## Order of the streams

fq2, fq4 and fq6 are read as stored. The other six are read **in the order of version 4**, after `fitq_reorder()` of `fitq_projection.h` or
`reorder_streams` of `../../../k80/reorder.blood`. That goes for the kernels, for `oracle` and for `project(Job)`. Nothing here converts streams.

**The wrong order goes unnoticed.** Size, arguments and alignment are the same, every load stays inside, and `y` comes out finite and wrong.

| Code | Bytes a tile | Where a lane finds its part of the ring, and its extra bits |
|---|---:|---|
| fq2, fq4, fq6 | 64, 128, 192 | Four words, then the extra bits |
| fq2p5, fq4p5 | 80, 144 | Four words. The fifth is behind the extra bits of the tile |
| fq5 | 160 | Four words. Four words of extra bits, and two more behind those of the tile |
| fq1p5, fq5p5 | 48, 176 | Three words for lanes 0 to 23. Lanes 24 to 31 get theirs from the fourth words of the others, with two exchanges. The extra bits of fq5p5 are behind all of that |
| fq1p75 | 56 | Three words and a half. The three are in place for lanes 0 to 27, and lanes 28 to 31 get them with two exchanges. The half word takes one more in every lane |

The words of the last three lie among each other across the 128 rows of a block, those of the others within a tile.

## Launch

The following layout and checks describe the single-vector programs. They use the ten arguments, streams and scaled scratch of version 4. The [paired layout](../../engine/check-fused/README.md#launch) adds a vector count and doubles the space for input, output and scratch.

- Block 32 by 1 by 1, one warp. No shared memory, no barrier, no stack.
- Grid `n_out / 128` for the projections and `n_in / 128` for `fitq_input`, by 1 by 1. One token.
- `n_out` a multiple of 128 up to 1,048,576, `n_in` a multiple of 128 up to 16,384. Pointers aligned to 16 bytes, input signs, output signs and
  mask to 4.

The code reads the block shape from `c[0x0][0x28]` and `c[0x0][0x2c]`, and never uses the stack pointer it loads from `c[0x0][0x44]`. NVIDIA's driver
fills those words. The [offline launch planner](../launch/README.md) writes 32 and 1 there and verifies the grid. The pointwise worker leaves those words at zero, which would make these kernels exit without a result.

With another block width or height, a nonzero block index in y, sizes outside these limits or a block beyond the last, the code ends without loading or storing data. A single-vector kernel ignores the vector count at 0x18c. Giving it a paired buffer computes only the first result. The host must select the right program and validate the shape, depths and pointers.

## What the check shows

`bash check.sh` takes about a minute. `--release` is the same with an optimized compiler and `--mutants` tests the checks.

- **Words.** One observed word of NVIDIA's for each form, and refusal of operands that do not fit. `decode.py` reads the code without knowing the compiler,
  and NVIDIA's `nvdisasm` 11.4 read all words the same (`nvdisasm.txt`, checked for being current).
- **Results.** The code runs on a CPU interpreter from its decoded text. It gives the bits of the Blood reference, and those that NVIDIA's own v4c kernels
  give on the same interpreter with one warp a block (45 jobs, five a code, digests in `nvidia.tsv`). It stays within 5e-6 of the reviewed vectors that both
  dies of a K80 passed with v4c, and within 2e-6 of exact fractions. The largest errors seen are 1.2e-6 and 9.7e-7, both in fq2p5.
- **Order of the streams.** The Blood reference and `exact.py` undo it in two ways of their own, neither with the exchanges of the kernels. The vectors have
  the streams in both orders, and `exact.py` makes one from the other. Given the stored order, the six kernels give the wrong `y` that the vectors foretell.
- **Memory.** Every buffer has its exact size and lies across a multiple of 4 GiB. An access outside, a second store to a place or a store to an input stops the run. The last
  block of 1,048,576 rows by 16,384 inputs is one of the cases. The scratch holds leftovers where `fitq_input` writes nothing.
- **Waits.** This card does not check whether an arithmetic result is ready. `waits.py` walks the code, its loop twice, and wants at least the shortest distance
  of each kind in NVIDIA's code of the v4c image (`floors.tsv`, with the place of each). The plain projections of that image ran on a K80, and
  they alone give the 9 cycles for arithmetic, 13 for most predicates and 24 for an exchange. Three numbers come from its other kernels, for which there is no
  record of a run here: 41 cycles after a load, 13 after `ISETP.NE`, and 24 before the source of an exchange is written again. So do all numbers for
  the 64-bit load, which only fq5 has.
- **Image.** For the kernel of `../../sm37` the writer gives the same file as the frozen one, byte for byte.
- **Planted mistakes.** `--mutants` takes out one instruction at a time (or loads 1.0 where it clears a register), cuts one wait of three cycles or
  more to one cycle, and plants one of 33 mistakes in the compiler. Each has to be noticed, and nothing may be found wrong before the change. Not
  tried are eleven instructions that do nothing here: the stack pointer that each kernel sets, and one `MOV RZ, RZ` in `fitq_input`. The wait in
  front of the loop of a projection may go unnoticed. NVIDIA leaves one, but no dependency asks for it.

## Limits

- The interpreter knows results, not time. The waits are inferred from NVIDIA's code, not from a specification, so a hazard that never
  shows there would be missed. No wait can cover a load from memory, so the card has to track loads itself, as it must for NVIDIA's code.
- NVIDIA's loader has not seen an image of this compiler with several kernels, or any of these.
- The interpreter learned four things for the six codes that came later: funnel shifts that wrap, `IMNMX`, `LOP32I.OR`, and that an addition with `.CC` sets
  the zero flag. Only the shift to the right is in our code. The others are there to run NVIDIA's. Without the last one NVIDIA's fq5p5 missed the vectors.
- One warp per block. The R470 worker launches v4c with 4 to 32 warps and shared memory. The native [planner](../launch/README.md) builds a separate launch for these programs.
- The original programs issue one instruction at a time, with no prefetch. Registers of one bank meet in 70 to 90 instructions.
  On paper a turn of the loop, 16 inputs, takes these issue slots:

  | | fq1p5 | fq1p75 | fq2 | fq2p5 | fq4 | fq4p5 | fq5 | fq5p5 | fq6 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | Ours | 233 | 245 | 281 | 287 | 326 | 332 | 387 | 389 | 413 |
  | NVIDIA's | 179 | 182.5 | 211 | 218.5 | 254 | 251 | 289 | 313 | 256 |
- Finite inputs only. Which NaN comes out of an overflow is not settled.

Format by Morrowmake, CC BY 4.0. The vectors are synthetic. `check.sh` pins their digests.
