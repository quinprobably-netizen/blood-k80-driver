# Decoder kernels for GK210

Attention over 64 cached rows of 128 values takes three of these. Gather copies the 64 chosen rows out of the KV cache. Dot multiplies each with the query and gives 64 scores. The host divides them, takes the softmax and hands the shares to Mix, which adds the rows up. A norm is Dot of a vector with itself, a square root on the host, then Scale. Rank orders the experts.

[decoder.blood](../../fitq37/projection/compiler/decoder.blood) emits the machine code for all five, with the instruction forms, register placement and waits of the [FITQ kernels](../../fitq37/projection/README.md). The results have the bits of [math.blood](../decode/math.blood).

**Nothing here has run on a card, and nothing is timed.** All evidence is offline.

## From Blood

    let code = fitq37.math_code(.Dot)?                 // words: Vec<u64>, registers: u64
    let grid = fitq37.math_blocks(.Dot, 64, 128, 0)?   // 4

`math_blocks(op, rows, width, count)` is the x of the grid. It refuses the sizes with which the code would end without a store. `count` is 0 for all but Gather.

| Op | A | B | y | Blocks |
|---|---|---|---|---|
| Dot | rows × width | width | rows: A[r] · B | ⌈rows / 16⌉ |
| Mix | rows × width | rows | width: the sum of B[r] · A[r], from row 0 on | ⌈width / 128⌉ |
| Scale | width | width | width: A[i] · (B[i] · k) | ⌈width / 128⌉ |
| Rank | rows | rows | rows, u32: how many places come before this one | ⌈rows / 32⌉ |
| Gather | rows × width | count, u32 | count × width: A[B[s]] | count |

- **Dot** keeps eight running sums of fused steps and adds them as ((0+4)+(1+5))+((2+6)+(3+7)).
- **Mix** starts from 0 and takes one fused step a row, like `add_scaled`.
- **Rank** sorts A + B from the largest down. The best gets 0. It is not the sorted list. Of equal sums the lower place comes first, and −0 equals 0.
- **Gather** leaves the row of y untouched if B[s] is outside the table. The [worker](../worker/math.blood) checks every index before launching the first tile. The [launcher](../arithmetic/math.blood) checks the remapped indices against each tile and rejects unwritten output.

## Launch

Block 32 by 1 by 1, one warp, grid as above by 1 by 1. No shared memory, barrier or stack. The bank has 512 bytes:

| Offset | Content |
|---|---|
| 0x28, 0x2c | 32 and 1, the shape of the block |
| 0x44 | Stack pointer. Read and never used |
| 0x140, 0x148, 0x170 | Addresses of A, B and y, 64 bits |
| 0x180, 0x184 | rows, width |
| 0x188 | k of Scale, FP32 |
| 0x18c | count of Gather |

No other word is read. **Without 32 and 1 the code ends without a store.** So it does with a second row of blocks, sizes outside the limits or a block behind the last one.

- Rows range from 1 to 1,048,576, with exactly 1 for Scale. Width is a multiple of 32 up to 16,384, except for Rank, where it is 1. Count ranges from 1 to 1,048,576 for Gather and must be 0 for all other operations.
- A and y start at a multiple of 16 bytes, and so does B of Dot and Scale. B of Mix and Gather and all three of Rank need 4. **The code does not check this.**
- A and B may be the same buffer. y has to be apart from both.
- Finite numbers only. Which NaN comes out of an overflow is not settled, and Rank puts a NaN somewhere.

## Check

    bash layer2/engine/check-math/check.sh --release
    bash layer2/engine/check-math/check.sh --mutants

[check.sh](check.sh) works in a private copy inside [box.sh](../../../box.sh), without a network or a graphics card. `OUT=DIR` keeps the [small program](tool/main.blood) that writes code, registers and grids. `--text OP` prints a listing in the format of cuobjdump, which `qlinic read` takes.

- **Results.** The emitted words run on the [CPU interpreter](../../fitq37/projection/verify/machine.py) from their decoded text. Three answers have to agree bit for bit: the interpreter, `dot`, `add_scaled` and `ranked` of math.blood, and fractions rounded once a step in [check.py](check.py). The numbers are ordinary, far apart in size, subnormal, zeros of both signs, or full of ties.
- **Memory.** Every buffer has its exact size and a multiple of 4 GiB in its middle. A load or store outside stops the run, and so does a second store to a word or a read of a bank word that the op has no use for. The last block of the largest Dot and Gather launches is among the cases, with A more than 60 GiB long.
- **Wrong launches.** With A and B missing, nothing is loaded and y stays as it was. `math_blocks` refuses the same sizes, and a grid one block smaller leaves a hole in y.
- **Waits.** [waits.py](../../fitq37/projection/verify/waits.py) finds none shorter than the shortest of its kind in NVIDIA's code.
- **Planted mistakes.** The [mutation run](mutants.log) detected 601 changes to individual instructions and 26 changes to the compiler. The [worker integration run](../release.log) separately checks that bad projection, Dot, Rank and partial Gather results suppress the reply.

The [independent review](review.log) reproduced all 177 optimized checks and recorded the machine code hashes. The additional command-line probes cover invalid shapes, ties in Rank, and repeated, unsorted and out-of-range Gather indices.

## Limits

- The interpreter knows results and not time. Hazards that never show in NVIDIA's code would be missed, as for the FITQ kernels. That lanes leave one by one before a loop, as in Dot, is ordinary in Kepler code but has not been seen from this compiler on a card.
- The compiler has no form that multiplies two registers as whole numbers, so Dot and Gather get row × width from FP32, in two parts that need no rounding. The check goes through every width at the rows where a part begins or ends.
- Softmax, square roots, sigmoids, the state updates of the recurrent mixer and the centred norm are not here. Each norm and each attention head needs the host between two launches.
- Nothing is issued in pairs. On paper, by `qlinic read`:

  | | Dot | Mix | Scale | Rank | Gather |
  |---|---:|---:|---:|---:|---:|
  | Instructions | 106 | 142 | 48 | 208 | 103 |
  | Registers | 48 | 44 | 16 | 45 | 13 |
  | Slots a turn of the loop | 31 | 37 | – | 134 | 9 |
  | A turn covers | 16 rows × 32 columns | 4 rows × 128 columns | – | 32 × 32 places | 128 columns |
  | Cycles of known waits a turn, one warp | 112 | 142 | – | 508 | 127 |

  Two sources share a register bank in 8 of the 31 slots of Dot and in 12 of the 37 of Mix. Fewer would need a change in `order.blood`, which the FITQ kernels use too.
- A Mix of 128 columns or a small Rank is one or two blocks, so a launch leaves most of the card idle. Whether that beats the host is for a measurement to say.
