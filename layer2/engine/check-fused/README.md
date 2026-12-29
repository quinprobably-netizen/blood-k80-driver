# Fused projection kernels for GK210: two vectors, one set of weights

`build_pair` in [kernel.blood](../../fitq37/projection/compiler/kernel.blood) emits ten more programs, `fitq_input2` and `fitq_project2_` with each of the nine codes. One launch projects two vectors. Its loop loads and unpacks every weight once and multiplies it with the input of either vector, and each vector has four sums of its own in every lane. These are not two kernels in one grid.

**Nothing here has run on a card, and nothing is timed.** All evidence is offline.

## From Blood

    let two = fitq37.build_pair(kernel)?            // words, registers, vectors: 2
    let same = fitq37.program("fitq_project2_fq4")?   // the same one by its name, which two.name() gives

`fitq37 pairs` lists the names, and `code`, `listing` and `cubin` take them. `kernels` and `cubin all` still mean the ten for one vector, and those have not changed by a bit. `oracle` answers for one vector at a time.

## Launch

Block, grid and arguments are those of the [kernel for one vector](../../fitq37/projection/README.md#launch): 32 by 1 by 1, one warp, rows / 128 blocks along x, or inputs / 128 for `fitq_input2`. One word comes on top, and every buffer that belongs to a vector is there twice, the second one right behind the first:

| | First vector | Second vector | Bytes |
|---|---|---|---|
| x | word 0 | word inputs | 8 × inputs |
| y | word 0 | word rows | 8 × rows |
| scratch | word 0, its sums at word inputs | word inputs + 128, its sums at word 2 × inputs + 128 | 8 × (inputs + 128) |
| `c[0x0][0x18c]` | 2, the number of vectors | | 4 |

Streams, row scales, input signs, output signs and mask are there once, for both. `c[0x0][0x188]` is not read.

**With anything but 2 in that word a fused kernel ends without a load or a store**, and so it does with each launch that the kernel for one vector refuses. The other way round there is no such guard: a kernel for one vector does not look at the word, and with the buffers of two it does the first vector and leaves the place of the second one as it was.

A vector gets the bits that the kernel for one vector gives it alone, whichever of the two places it has and whatever is in the other one.

## Check

          bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-fused/check.sh --release'

[check.sh](check.sh) works in a private copy inside [box.sh](../../../box.sh), without a network or a graphics card, for a minute or two. It uses the [interpreter](../../fitq37/projection/verify/machine.py), the decoder and the records of the kernels for one vector. [release.log](release.log) has the last results, with those of other checks that use this compiler.

- **Results.** Both kernels run from their decoded words. Each vector has to get the bits of the kernel for one vector, run with it alone, and those of the compiler's CPU reference. In the 45 recorded jobs, five for each code, they are also the bits of NVIDIA's own v4c kernels, with the recorded vector in either place. They stay within 5e-6 of the 18 reviewed slices that both dies of a K80 got right, and within 2e-6 of exact fractions. Zeros of both signs, subnormals, the ends of the range, and streams of nothing but zeros or ones are among the inputs.
- **Two vectors apart.** Infinities, NaNs and the largest numbers in one vector, or in its part of the scratch, change nothing in the other.
- **One set of weights.** A turn of the loop has 64 more products than for one vector, four more loads of inputs and one more pointer to them. Every other kind of instruction is there as often. A launch loads streams, scales, signs and mask as often as for one vector.
- **Registers.** No instruction in a loop reads two registers of one bank.
- **Memory.** Buffers have their exact size. The upper word of the address changes in five places: inside either vector, between them, and in the sums of either. An access outside, a second store to a word or a read of an unset bank word stops the run. The last block of 1,048,576 rows by 16,384 inputs is among the cases.
- **Wrong launches.** 22 wrong shapes, sizes and tokens, and eleven other numbers of vectors. With the buffers to read from missing, nothing is loaded and nothing written. A kernel for one vector does the first of two and leaves the rest.
- **Words.** NVIDIA's `nvdisasm` and `cuobjdump` 11.4 read every word, control words and arguments as our decoder does. [pairs.tsv](pairs.tsv) has the digests of the code and of that reading, and the check wants both to be current. `--renew` makes the file again.
- **Waits.** None is shorter than the shortest of its kind in NVIDIA's code.
- **One vector.** [single.sha256](single.sha256) has the ten programs and their image from before there were any fused ones.
- **Planted mistakes.** `--mutants` plants 27 mistakes in the compiler, in what the second vector needs, then cuts one wait at a time and takes out one instruction at a time, for twenty minutes or more. The [last run](mutants.log) noticed all 27 and each of the 6,582 instructions. The wait in front of a loop may go unnoticed, as for one vector.

## Limits

- The interpreter knows results and not time. The waits are inferred from NVIDIA's code. A hazard that never shows there would be missed.
- A turn starts nine to eleven loads before it needs the first, for up to 44 registers, instead of five to seven. NVIDIA's compiler does more of that for this card, up to 41 loads for 57 registers in the listings on the desktop.
- Two vectors, not more. The number is fixed when the code is made.
- Nothing is issued in pairs. The two products of a weight would be natural partners, but this compiler has never made a pair and no card has seen one from it.
- Finite inputs only. Which NaN comes out of an overflow is not settled.

## On paper

By `qlinic read --block 32`, for one turn of the loop, 16 inputs of each vector. **These numbers say what to time. They are no speedup**, and memory is not in them.

| | fq1p5 | fq1p75 | fq2 | fq2p5 | fq4 | fq4p5 | fq5 | fq5p5 | fq6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Issue slots, one vector | 233 | 245 | 281 | 287 | 326 | 332 | 387 | 389 | 413 |
| Issue slots, two vectors | 303 | 315 | 351 | 357 | 396 | 402 | 457 | 459 | 483 |
| Known waits of one warp in cycles, one vector | 517 | 596 | 554 | 555 | 630 | 647 | 845 | 885 | 897 |
| Known waits of one warp in cycles, two vectors | 438 | 479 | 438 | 455 | 481 | 509 | 547 | 582 | 572 |
| Reads of a bank already in use, one vector | 53 | 64 | 51 | 51 | 53 | 64 | 45 | 54 | 59 |
| Reads of a bank already in use, two vectors | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Least cycles of a multiprocessor for a warp, one vector | 73.5 | 79.2 | 85.7 | 87.3 | 98.0 | 102.1 | 112.2 | 114.8 | 122.3 |
| Least cycles of a multiprocessor for a warp, two vectors | 79.7 | 82.9 | 92.4 | 93.9 | 104.2 | 105.8 | 120.3 | 120.8 | 127.1 |
| Registers, one vector | 54 | 51 | 49 | 52 | 54 | 57 | 57 | 57 | 58 |
| Registers, two vectors | 92 | 88 | 92 | 92 | 100 | 100 | 100 | 100 | 100 |

For two vectors, [the scheduler](../../fitq37/projection/compiler/order.blood) considers 192 instructions at a time instead of 48. The allocator also tries to place the registers read by each instruction in different banks. At most 100 registers per thread were used here. With 32 threads per block, 16 blocks would use 51,200 registers before allocation rounding. The single-vector programs keep their original instruction order and allocation so their bytes remain reproducible. The estimates above include both scheduling changes and weight sharing. Only a comparison on the card can establish a speedup.
