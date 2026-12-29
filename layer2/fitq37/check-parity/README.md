# Projection kernels that round like the original engine

The [projection kernels](../projection/README.md) add up a row in another order than the CPU side of the original K80 engine. Over the 40 layers of the model that alone reaches 2e-4, and the [comparison](../../engine/check-decode/README.md) with that engine allows 1e-4. The experiment in this folder closes the gap on the card: 20 more programs that compute what that CPU code computes, in its order, partly in FP64. They give its bits.

**The exact programs have not run on a card.** The [original experiment](compiler.patch) is now part of the [compiler](../projection). The 20 default programs keep every word. The worker uses the other order only on request.

## Result

The reference is the unchanged C++ of [check-decode/reference](../../engine/check-decode/reference). The kernels run on the [CPU interpreter](../../../fake/sm37_cpu.c). [release.log](release.log) has the runs.

| Random weights | Kernels of today | These kernels |
|---|---:|---:|
| 40 layers in the published shapes, feeds `5,262143` and `1000`: largest distance of an array | 1.99e-4 | 0 |
| The same: arrays outside the limit, of 90 | 22 | 0 |
| Four layers with all nine codes, up to 80 tokens: words that differ, of 281,504 | 269,270 (96 %) | 0 |
| One projection for each of the 43 shapes of the published model, at most 2,048 rows of it: relative L2 of y | 8.0e-7 to 1.0e-5 | 0 |

In the first two lines the original decoder computes everything but the projections, and hands each of those to the kernels with all of its rows, at most 16,384 in a launch. Its 33,812,480 bytes have the SHA-256 `4fe73126…` whether it projects itself or with these kernels, for one vector or for two. With the kernels of today they have `f963249b…`, as in [order.log](../../engine/check-decode/order.log).

In the last line 2,048 rows stand for more, because a block of 128 rows does not depend on the others. Shapes that differ only beyond them are the same job, so the 43 make 35 different ones. By code, the largest value of all its shapes:

| | fq1p5 | fq1p75 | fq2 | fq2p5 | fq4 | fq4p5 | fq5 | fq5p5 | fq6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Shapes | 2 | 2 | 2 | 2 | 8 | 10 | 6 | 6 | 5 |
| Kernels of today | 1.4e-6 | 2.2e-6 | 2.5e-6 | 2.9e-6 | 6.4e-6 | 1.0e-5 | 3.1e-6 | 5.0e-6 | 7.0e-6 |
| `chain` | 2.8e-7 | 2.7e-7 | 3.0e-7 | 3.4e-7 | 3.4e-7 | 3.7e-7 | 3.6e-7 | 3.7e-7 | 4.0e-7 |
| `fp64` | 2.0e-7 | 2.0e-7 | 2.1e-7 | 2.4e-7 | 2.4e-7 | 2.5e-7 | 2.6e-7 | 2.5e-7 | 2.8e-7 |
| These kernels | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

`chain` and `fp64` are two other orders in [cpu.cc](cpu.cc), without a kernel: one FP32 sum for each 16 products and FP64 behind it, and FP64 for every product.

## The order

| Step | Kernels of today | These kernels and the C++ code |
|---|---|---|
| 16 products of a row | Multiply-adds onto the one FP32 sum of the row | Eight FP32 sums of two products, then those one after the other |
| All inputs of a row | The same FP32 sum | FP64 |
| Sum of 128 turned inputs | FP32, as a tree over the lanes | FP64, one after the other, rounded to FP32 |
| All of those sums | FP32, as a tree over the lanes | FP64, one after the other |
| Centre off, both scales on | FP32, partly inside the transform | FP64, rounded to FP32 once |
| Transform | FP32, two steps with multiply-adds | FP32, additions and one factor at the end |

The eight sums are how GCC 16.2.1 vectorizes the loop of `fitq_cpu.cpp` with the flags of [reference.py](../../engine/check-decode/reference.py).

## Use

    let one = fitq37.build_compat(kernel, 1)?                  // or 2, for two vectors with one set of weights
    let same = fitq37.program("fitq_compat_project_fq4")?      // which is what one.name() says
    let scratch = fitq37.rotate_compat(signs, x)?              // the same bits on the CPU
    let y = fitq37.project_compat(job)?

`fitq37 compat` lists the 20 names: `fitq_compat_input`, `fitq_compat_project_` with each code, and both with a `2` behind the first word. `code`, `listing` and `cubin` take them, and `oracle` those for one vector.

Launch, arguments, streams and buffers are those of the kernels of today for as many vectors, see [one](../projection/README.md#launch) and [two](../../engine/check-fused/README.md#launch). Three things are not:

- **An input kernel and its projections belong together.** The sums behind the inputs in the scratch differ in their last bits. A mixed pair runs and gives numbers in neither order.
- **The CPU has to compare in the same order**, with `rotate_compat` and `project_compat` in place of `rotate` and `project`. With the old ones a right answer is refused.
- **The code is longer.** The fq6 kernel for two vectors and `fitq_compat_input2` take three pages instead of two and one. The code buffers of the worker have 32.

### In the native engine

`fitq-run --exact` calls `Model.enter_compat` for the host, keeps inputs whole and uses compat kernels and CPU replay. The [program cache](../launch/planner/codes.blood) includes the order in both the slot and the seal. `check.sh --engine` runs the executor, scheduler and integrated worker checks on simulated devices. The historical [engine.patch](engine.patch) predates this switch and must not be applied to the integrated tree.

### On R470

[Qepler's exact run](../../../qepler/model/README.md#exact-order-trace) uses ten single-vector programs. The following paths are exercised offline:

| | |
|---|---|
| [qepler/model/main.blood](../../../qepler/model/main.blood) | `image()` builds the programs |
| [k80/device.blood](../../../k80/device.blood), [k80/format.blood](../../../k80/format.blood) | They look the kernels up by name. The names differ on purpose, so that no image of one order passes for one of the other |
| [k80/qepler.blood](../../../k80/qepler.blood), [qepler/emulate/fitq37-compat.sha256](../../../qepler/emulate/fitq37-compat.sha256) | They pin the image. The check prints the SHA-256 of the new one, `7f9d5f9f…` |
| [qepler/model/replay.blood](../../../qepler/model/replay.blood) | In exact mode it compares every answer with `rotate_compat` and `project_compat` |
| [fake/fake_cuda.c](../../../fake/fake_cuda.c), [fake/sm37_cpu.c](../../../fake/sm37_cpu.c) | The offline driver knows the ten names, and needs the six new forms of [interpreter.patch](interpreter.patch) |

With that patch in the tree, `decode.py` and `machine.py` in `../projection/verify` need the forms of [fp64.py](fp64.py) as well, because [emulate/check.py](../../../qepler/emulate/check.py) wants the same list in both.

## Other ways to close the gap

| | Largest distance after 40 layers | New programs | Cost |
|---|---:|---|---|
| These kernels | 0 | 20, with FP64 | 36 more issue slots in a turn of the loop |
| Each projection as two launches of a kernel of today, the answers added on the host in FP64 | 1.83e-5 | None | Twice as many projections |
| `chain`, as above. No kernel of it exists | 2.57e-5 | 20, with FP64 | About 8 more issue slots, an estimate |

The second is commit 91f3b05 on branch `t3q/numerical-parity-close-the-40-layer`, and that work measured the last two distances. All three pass the limit of 1e-4. For the limit alone the second is the safest, because it needs no instruction that the kernels of today don't have. These kernels are for when the bytes have to be equal, so that any other mistake shows at once, or when twice the projections cost too much. Then the first run on a card should be single launches compared with `project_compat`, before any model.

## Check

    bash layer2/fitq37/check-parity/check.sh --release

[check.sh](check.sh) works in a private copy inside [box.sh](../../../box.sh), without a network or a graphics card. It needs GCC, so it runs on the desktop.

| | | |
|---|---|---|
| `--release` | Types, unit tests, every kernel, the 43 shapes | 3 minutes |
| `--decoder` | The original decoder over the kernels, small models | 1 minute |
| `--published` | The same with 40 layers in the published shapes, 3 GB of disk | 3 minutes |
| `--engine` | Executor, scheduler, and integrated worker including exact paired dispatch and guarded sessions | Allow 15 minutes |
| `--mutants` | Tests the tests | 9 minutes |

- **Results.** Every word of scratch and y is that of the C++ code, also the words that nobody writes. The jobs have a mask and none, 1 to 128 sums of inputs, zeros of both signs, subnormals, the ends of the range, streams of nothing but zeros or ones, and the last block of 1,048,576 rows by 16,384 inputs. Two interpreters without common code run them, `fake/sm37_cpu.c` and [machine.py](../projection/verify/machine.py).
- **Order.** Another order of the FP32 additions changes most numbers of y, so any job shows it. One of the FP64 sums over the inputs or of the FP64 factors hardly ever does, so two jobs are made to show it.
- **CPU reference.** `rotate_compat` and `project_compat` give the bits of the kernels, also for inputs below the 2^-41 of the [limits](#limits).
- **Two vectors.** Infinities, NaNs and the largest numbers in one vector change nothing in the other.
- **Work.** A turn of the loop loads and unpacks what a turn of today's kernel does. Only the additions differ.
- **Words.** NVIDIA's `nvdisasm` and `cuobjdump` 11.4 read all 20 programs as our decoder does. [programs.tsv](programs.tsv) has the digests of the code and of that reading. The programs of today have the digests that were there before.
- **Waits.** [fp64.tsv](fp64.tsv) has the shortest distances around the FP64 forms in what `nvcc` 11.4 makes of [fp64.cu](fp64.cu) for `sm_37`, once as usual and once with `-fmad=false`. No wait is shorter. That code never has two conversions closer than four cycles, so these programs don't either. It does have FP64 additions in neighbouring cycles.
- **Planted mistakes.** `--mutants` plants 28 mistakes in the compiler and its CPU reference, and breaks 13,809 of the 13,829 instructions, one at a time. The other 20 set the stack pointer, which nothing here uses. All of that is noticed but for 27 instructions that clear the lower half of an FP64 zero, where any number is less than 2^-1042. It also cuts each wait of three cycles or more to one. That is noticed but for 62 waits of the projections, which are longer than NVIDIA's shortest distance: 18 in front of a loop, 43 behind loads and one behind an exchange. [mutants.log](mutants.log) has their addresses.

## On paper

By `qlinic read --block 32`, for one turn of the loop, 16 inputs of each vector. **These numbers say what to time and are no slowdown or speedup.**

| | fq1p5 | fq1p75 | fq2 | fq2p5 | fq4 | fq4p5 | fq5 | fq5p5 | fq6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Issue slots, one vector, today | 233 | 245 | 281 | 287 | 326 | 332 | 387 | 389 | 413 |
| Issue slots, one vector, these | 269 | 281 | 317 | 323 | 362 | 368 | 423 | 425 | 449 |
| Issue slots, two vectors, today | 303 | 315 | 351 | 357 | 396 | 402 | 457 | 459 | 483 |
| Issue slots, two vectors, these | 375 | 387 | 423 | 429 | 468 | 474 | 529 | 531 | 555 |
| Registers, one vector, today | 54 | 51 | 49 | 52 | 54 | 57 | 57 | 57 | 58 |
| Registers, one vector, these | 78 | 81 | 76 | 82 | 89 | 85 | 97 | 85 | 99 |
| Registers, two vectors, today | 92 | 88 | 92 | 92 | 100 | 100 | 100 | 100 | 100 |
| Registers, two vectors, these | 118 | 117 | 137 | 132 | 139 | 142 | 146 | 136 | 143 |

- `qlinic` does not know the FP64 units. By [NVIDIA's table](https://docs.nvidia.com/cuda/archive/11.4.3/cuda-c-programming-guide/index.html#arithmetic-instructions) a multiprocessor of this card does 64 FP64 additions or products and 32 conversions from or to FP64 a cycle. A turn has four of each for a vector, which is 2 and 4 cycles of a warp. Issuing it takes 71 cycles or more for one vector and 99 or more for two, so they are not what limits it.
- The input kernel grows from 147 to 520 instructions, and from 236 to 984 for two vectors. Its 128 FP64 additions wait for each other, 11 cycles each. It runs once for 128 inputs of a vector.

## Limits

- No card has run any of this, and no program of this compiler with FP64 in it. How fast FP64 is under nouveau is not known.
- The waits are inferred from NVIDIA's code and not from a specification. A hazard that never shows there would be missed.
- The bits are those of the C++ code while every turned input is 0 or from 2^-41 up to 2^64 in size. The scratch and the weights carry a scale, and below that a product is a subnormal and loses what is less than 2^-64. That hardly ever shows unless all numbers around it are as small. In the runs above the sizes went from 2^-22 to below 2^4. With real weights nobody has looked.
- Another compiler or other flags may add up in another order. The check builds the C++ code each time, so it would notice.
- Three tokens at the published size, with random weights.
