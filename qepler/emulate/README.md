# The Blood FITQ image without a card

`build.sh` makes a `libcuda.so.1` that runs the ten kernels of the Blood FITQ image on the CPU. It takes their machine code from the image that the
program loads, not a formula. A program linked to `libcuda.so.1` gets both dies of a K80 and doesn't have to be changed. It is
[fake/fake_cuda.c](../../fake/fake_cuda.c) with one more source file, [fake/sm37_cpu.c](../../fake/sm37_cpu.c).

**This is no card.** It shows what the code computes, not that a GK210 schedules it right, and not how fast it is.

## Use

    qepler/emulate/build.sh OUT     # about ten seconds: OUT/libcuda.so.1, OUT/fitq37.cubin, OUT/fitq37

Run the program in [box.sh](../../box.sh) with `LD_LIBRARY_PATH=OUT` and load `OUT/fitq37.cubin`. Never install the library, and never put it on a
machine with a card. It exports `k80_fake_driver`, which no real driver has. A test program that links to that name can't start on one.

The image has to be the one in [fitq37.sha256](fitq37.sha256). `build.sh` stops at any other. After a change to the compiler, check the new image with
`layer2/fitq37/projection/check.sh` before its digest goes into that file.

A launch of a Blood kernel takes a block of 32,1,1, no shared memory and a grid of inputs / 128 (`fitq_input`) or rows / 128 (`fitq_project_*`). The ten
arguments are those of version 4. The launch of NVIDIA's own v4c kernels, 32,warps,1 with 512 bytes of shared memory a warp, is refused.
Streams are in the order of version 4. **Streams in another order go unnoticed here too**, with finite and wrong sums.

Times on the local desktop, busy: 0.1 ms for `fitq_input`, 0.2 ms for 256 rows by 128 inputs, about 7 ms for fq6 with 128 by 12288 and 10 ms with 1024 by 2048.

## Variables

Those of `fake_cuda.c` stay as they were. These concern launches of the Blood image:

| Variable | What it does |
|---|---|
| `FAKE_CUDA_LOG=FILE` | Appends every call, the record of each launch and the reason of each refusal |
| `FAKE_CUDA_FLIP="N WORD BIT"` | Flips one bit in the output of launch N, counted from 1 over both dies and all kernels. The code has run by then |
| `FAKE_CUDA_FLIP_BIT=1` | Flips bit 0 of `y[0]` in the first launch of `fitq_project_fq1p5` |
| `FAKE_CUDA_BAD_RESULT=1` | Puts 1e20 into `y[0]` of every projection |
| `FAKE_CUDA_SKIP_ROW=N` | Leaves row N of every projection as it was |
| `FAKE_CUDA_FAULT="K MODE CODE"` | As before: call K fails, counted over all calls |

A flip that isn't well formed ends the program with status 98. One that never came is in the last lines of the log.

    blood image=SHA256 bytes=57896 kernels=10
    blood launch=2 die=0 func=fitq_project_fq2 grid=2 code=SHA256 instructions=N stored=256 output=SHA256

`code` is the digest of the instructions that ran, as in `fitq37 code KERNEL | sha256sum`. `output` is the digest of the words the launch left in memory,
after a flip. `stored` is rows for a projection, and inputs + inputs / 128 for `fitq_input`.

## What is refused

Nothing is stored by a refused launch. The log has the reason after `refused:`.

| Code | When |
|---|---|
| 200 on loading | An image with `fitq_input` or `fitq_project_*` that isn't the pinned one: changed, only some of the kernels, in another order, or with the paired kernels |
| 200 on launching | A FITQ kernel of an image that this library can't vouch for, such as `fitq_s30_*` without its CPU reference |
| 500 | A name that isn't in the image, such as `fitq_project2_*` |
| 1 | Another block, grid or shared memory. Rows or inputs that are no multiple of 128, 0, or over 1048576 and 16384. A missing argument. A buffer that isn't aligned to 16 bytes (signs and mask: 4), or that lies in the output |
| 400 | A function of the other die or of an unloaded module, or an unknown stream |
| 700 | A buffer that isn't wholly in one live allocation of this die |
| 719 | The code did something a card couldn't be trusted with: a load or store outside its buffers, a register read before it was written, two stores to one word, a missing word, lanes that part, or no end |

## Limits

- No clock, no wait counts, no dual issue. `waits.py` in `layer2/fitq37/projection/verify` checks the control words, and this library skips them.
- A launch runs inside `cuLaunchKernel`, and its output is there at once. `FAKE_CUDA_PENDING` delays the event, not the words.
- One bank holds many buffers, and then only an overlap with the output shows. An input pointer to a wrong place in the same bank gives wrong sums.
- 42 instruction forms, those that the ten kernels have. Any other word is refused when the image loads.
- Every NaN is `7fffffff`, as in `machine.py`, and an output sign makes it `ffffffff`. Which NaN a K80 gives after an overflow isn't settled.
- The paired kernels are missing. `dequant`, the pointwise kernels and the rest of `fake_cuda.c` still work by formula.
- Built with clang for x86-64. Fast on a CPU with AVX2 and FMA, and it needs both.

## The test

    bash qepler/emulate/check.sh            # a minute
    bash qepler/emulate/check.sh --mutants

`--v4c` also builds the library with the CPU reference for NVIDIA's images, from the pinned files in the research folder, and runs both images side by side.

| Compared with | What |
|---|---|
| `machine.py`, which shares no code with this | All registers, predicates and carries after every instruction, for all ten kernels with 256 rows by 128 inputs and 128 by 256. 300 changed bits in the code: both give the same words, or both stop. This side also stops where it is stricter |
| NVIDIA's v4c kernels on `machine.py` | All 45 digests of `nvidia.tsv`, scratch and `y`, on both dies |
| `fitq37 oracle` | Bit for bit on both dies, up to 128 rows by 16384 inputs and 16384 rows by 128. Among them fq5 with a mask at 256 by 768, and fq6 with a mask at 128 by 12288. Also denormals, zeros, and sums that overflow |
| The reviewed v4c vectors | 2432 rows on their two dies, within a relative 5e-6, and 215 masked rows exactly zero |

These three go through the Blood owner in `k80/`, with [drive](drive/main.blood). The refusals, the images and the flips go to the library directly, from
[card.py](card.py). `--mutants` plants 27 mistakes in the interpreter and 15 in the library, and each has to be noticed.
