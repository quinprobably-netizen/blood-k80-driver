# Will R470 load this image, and do its kernels agree with their metadata

Offline checks of the finished file that `fitq37 cubin all` writes: ten single-vector kernels in one K80 cubin. They read the file and not the
compiler. No card, driver or network is involved in these checks. Hardware trial records are kept outside this offline export.

## Use

    bash qepler/image/check.sh --release --faults

Builds the compiler in a private folder, checks its image in `../../box.sh`, prints one line per check and `PASSED`. About two minutes, or one without `--faults`.

| Option | |
|---|---|
| `--compat` | Checks the exact-order FP64 image (`fitq37 cubin compat`, `fitq_compat_*`, 65,832 bytes, `7f9d5f9f939a4f18bcac106b414783755603322f46f648df198abdbbdd946206`) against `compat/` evidence and 30 planted faults (adding unaligned FP64 pair and FP64 conversion wait faults) |
| `--image FILE` | Checks this file, such as the one about to go to the card. The compiler only answers for the right numbers |
| `--faults` | Plants 28 faults in the default image (30 with `--compat`), one at a time. The check named for each has to notice it |
| `--table` | Prints the shortest waits beside NVIDIA's |
| `--driver LIBRARY` | Also hands the image to the linker in `libnvidia-ptxjitcompiler.so.470.256.02` (NVIDIA's 470.256.02 package, not kept here, pinned by digest) |

## Result for 5625f7a

Everything passes. The image has 57,896 bytes and SHA-256 `d69e05f92a48e4ade1376504d29bcb96ed1c308b577a4b018214fb02b7b8f2d5`, the one pinned in
`../../layer2/engine/check-fused/single.sha256`. The run is in `release.log`. No change to the compiler is needed.

**Host requirement, fixed on this branch in c1e922d.** At the base commit, `K80.run_dual_projection` (`../../k80/device.blood`) launches projections as 32 by `warps` by 1 with `warps * 512` bytes of
shared memory, and `choose_warps` can pick several warps. These kernels take **32 by 1 by 1 and no shared memory**. In any other shape they leave `y` as it was, so
the host finds its fill pattern `0x7fc0dead` and quarantines the card. `fitq_input` is launched right already. The grid (`rows / 128`, `cols / 128`) and
the ten arguments are right for all. The integrated `K80.open_qepler` path pins this image and uses one warp. See [the launch tests](../../k80/check-qepler/).

## What each check shows

- **container** (`cubin.py`). A strict reader that accounts for every byte: header, sections, filling, symbols, and what the loader is told about each kernel.
- **abi** (`nvidia/abi.tsv`). Header, place, size and order of all ten arguments and size of the constant bank are, for each of the ten names, those of
  the v4c image that ran on this card under R470.256.02. Registers, EXITs and the like differ with the code.
- **assembler**. NVIDIA's `ptxas` 11.4 made two images from `ptx.py` with the same names and arguments. With our code put into either, and only what
  follows from code changed, the result is our file byte for byte. So the container is NVIDIA's, for ten kernels in one file too. The same rules turn each of the two images
  into the other, whose kernels have one to six EXITs and one or two reads of the block number.
- **code** (`launch.py`, `words.py`). A decoder of its own, held against NVIDIA's text on the 202,136 words it knows in the listings below. Each instruction form
  occurs in NVIDIA's code. Register counts and the lists of EXITs and block numbers are those of the code. Constants come from the arguments or from
  the three words that the driver sets (`0x28` width, `0x2c` height, `0x44` stack), where NVIDIA's code reads them too. No shared or local memory, barrier or join.
  Wide registers are aligned, and branches name the control word where the target starts a group, as NVIDIA's do.
- **waits** (`hazards.py`, `nvidia/pairs.tsv`). Shortest distance between dependent instructions over all paths, loops included, against the shortest that NVIDIA's compiler
  leaves in 25 images with 280 kernels.
- **host**. `k80_validate_cubin_file` of `../../cuda/launch.c` takes the file.
- **driver**, optional. The linker of the R470 driver takes the image and hands back the same code and constant banks.
- **run**. The code from the image on the interpreter of `../../layer2/fitq37/projection/verify`, with arguments packed through the image's own metadata as the driver does. Bits of the
  Blood reference without a mask, with ones, and with 0 and 1, where masked rows get +0.0. Heights 2, 4, 8, 16 and 32 and widths 16 and 64 write nothing and load nothing.
- **pins**. The digests of the ten programs and the image are those recorded before.

The closest waits, in cycles:

| Dependency | Here | NVIDIA's shortest |
|---|---:|---:|
| Arithmetic result to its reader | 10 | 9 |
| Predicate to EXIT | 14 | 12 |
| Carry | 14 | 13 |
| Exchange to arithmetic | 26 | 16 |
| Exchange to exchange | 26 | 24 |
| Load to arithmetic | 42 | 25 |
| Load to exchange | 72 | 49 |
| Address of a load to a new value in it | 25 | 15 |
| Exchanged register to a new value in it | 25 | 15 |
| After EXIT | 16 | 15 |

## What stays open

- The live vector trial used `cuModuleLoadData` with the original bytes. The offline linker check wants relocatable input, so one byte of the header is changed
  for it. It turns down all finished images without that, NVIDIA's own too. It notices 5 of the 28 faults, and none in register counts or arguments, so its yes is weak evidence for those.
- Waits are inferred from what NVIDIA's compiler does, not from a specification. A hazard that never shows there would be missed. Load times vary, and
  the card has to track them itself, as it must for NVIDIA's code. Exchange to exchange and load to exchange rest on seven and nine examples.
- Of the 25 images two are the expert ones for this card, v4c and s30. For most of the others there is no record of a run.
- An exchange that overwrites the address of a load, or a block number, has few or no examples. It counts as safe where arithmetic is, since an exchange writes later.
- The numbers assume that the card rounds as the interpreter does. The pilot requires both exact bits and the Camp 2 relative L2 limit. A one-bit mismatch stops the trial for investigation. On its own, it cannot distinguish rounding from a wait or encoding defect.
- Digests of v4c launched with several warps are no measure for these kernels, which add in another order.
- Null output signs are not handled, and the host never passes them for these codes. Streams have to be in the order of version 4, which no argument shows.
- Nothing is timed.

## References

`nvidia/` holds what NVIDIA's tools made from our own PTX, and tables. The listings stay private. Files in `pairs.tsv` are named by a digest of their code.

    ptx.py uniform|varied|feeds > x.ptx
    ptxas -m64 -arch=sm_37 x.ptx -o x.cubin          # CUDA 11.4
    ptx.py hex x.cubin > nvidia/x.hex                # uniform and varied, as this repository takes in no *.cubin
    cuobjdump -sass x.cubin > x.sass
    evidence.py *.sass                               # nvidia/pairs.tsv and forms.tsv
    evidence.py --abi v4c.cubin                      # nvidia/abi.tsv
    (cd nvidia && sha256sum *.hex *.ptx *.tsv > SHA256SUMS)
