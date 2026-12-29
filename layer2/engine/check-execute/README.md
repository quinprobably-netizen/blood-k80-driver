# execute, one FITQ projection on an open channel

[run.blood](../execute/run.blood) takes an open `queue.Nouveau`, 19 mappings and two sequence numbers, and returns the bytes of y, for one token or for two at once. It submits the input transform, waits for it, checks the scratch, then does the same with the projection. The comments of `run`, `stage_pair`, `Flight` and `Error` are the reference for callers.

**No K80 has run any of this.** The tests use a simulated card in the same process.

## Ways to run it

| Call | For |
|---|---|
| `run(d, format, ...)` | One projection. Compiles both of its kernels first |
| `run_cached(mut cache, d, format, ...)` | The same calls to the kernel driver, with the programs that `cache` has already. `Cache.new()` starts empty |
| `stage(mut cache, d, format, ...)`, then `begin`, `poll` and `finish` of the `Flight` | The same run in pieces, for whoever has another die or the next launch to look after |
| `stage_pair(mut cache, d, format, ...)`, then the same | Two tokens in one input transform and one projection |
| `stage_turned(mut cache, d, format, rows, inputs, vectors, ...)`, then the same | The projection alone, for one token or two, on inputs that the caller has turned |

All of them go through a `Flight`, so there is one order of calls and one set of checks.

- `stage` does all the checks, writes and readbacks, and makes no call but stores and loads. `begin` submits the first EXEC. `poll` looks once and never sleeps. It gives `Waiting`, `Moved` once an EXEC is over and the next one submitted, or `Done`. Then `finish` gives y.
- Sleep between two rounds in which every flight said `Waiting`. `patience` counts those looks, afresh for each wait.
- A flight keeps its channel and mappings. It can't be polled with the other die's.
- After a trouble, every later call on that flight gives the same error, and the driver hears nothing. The flight knows nothing of other flights, so the caller has to stop those.

## Two tokens

`stage_pair` takes what `stage` takes. `rows` and `inputs` are those of one token, and so are the grids. Three slots hold a vector for each token, the second right behind the first:

| Slot | | Second vector from word | Least bytes |
|---:|---|---:|---:|
| 5 | x | `inputs` | `8 * inputs` |
| 6 | y | `rows` | `8 * rows`, or `8 * rows + 512` to have all of the pattern behind it checked |
| 7 | scratch | `inputs + 128` | `8 * (inputs + 128)` |

- The programs are those of `fitq37.build_pair`. Both banks have a 2 at 0x18c, and without it these programs end before their first load or store. For one token the word is 0. Nothing else in the two launches differs from those for one token but the register counts.
- `finish` gives the y of the first token and then that of the second, `8 * rows` bytes. If one of them is not whole there is neither.
- Each vector of the scratch is checked by itself: `inputs` words and a sum for each 128 of them have to be finite numbers, and what is left of the 128 words behind the inputs has to be as it was. Word numbers in errors count on through both vectors.
- Runs for one token and for two can take turns with one cache, and on the same mappings if these are large enough for two.

## Without the input transform

`stage_turned` is for a caller who does the input transform itself, as the [parity mode](../check-decode/README.md#parity) of the decoder has to. Slot 7 then holds what the input kernel would have left for each vector: `inputs` words, and behind them a sum for each 128. The caller writes and reads back slot 7 as `stage` wants it for slots 0 to 5.

- Three EXECs instead of five, and 6 writes instead of 12. The card hears nothing of the input stage's code, bank, descriptor, commands and fence, and the scratch stays as it is. Their slots still have to be there, and they are checked like any others.
- The planner still plans both launches, and all 792 bytes of either are compared as before. Only the second is written.
- Of the two sequence numbers the first goes unused, so a caller counts the same way for every kind of run.
- **Nothing here looks at the scratch.** A number in it that isn't finite shows only if it makes y so.

## The cache

One projection used to compile its two kernels twice, once in the planner and once here. Now [planner/codes.blood](../../fitq37/launch/planner/codes.blood) compiles a kernel when it is first asked for and keeps the program, at most one for each of the ten and either number of tokens. Addresses, shapes and dies are not part of a program, so one cache serves both dies. It is an ordinary value that its owner passes as `mut`. There is no global state.

The cache locates a program by the requested kernel's slot in `fitq37.ALL`, once for one token and once for two. It then checks the stored kernel, the stored number of tokens and a SHA-256 of both, the register count and the code. Previously, changing the stored kernel could make a later request miss and compile a second copy. A damaged slot, name or program now gives `Damaged` before any driver call, including on retry. The [five decoder operations](../arithmetic/math.blood) have their own slots with the same checks.

The cache saves compiling only. Code, bank, descriptor, commands, fences and the pattern in y and scratch are still written and read back in every run. Before the first of these writes, all 792 bytes of either planned launch are compared with what its program, the sizes, the slots and the commands ask for.

The following desktop timings cover everything `stage` does before its first call for one projection. They are medians of 301 measurements from the December 28 release build **before the separate slot check** and before whole launches were compared. The queue ran that build alone. Nothing has been timed for two tokens.

| | 256 rows by 384 inputs | 4,096 by 3,072 | Allocations |
|---|---:|---:|---:|
| Before the cache | 723 to 987 µs | 723 to 987 µs | 12,619 to 16,121 |
| First run of a format | 369 to 502 µs | 369 to 504 µs | not counted |
| Every later run | 10.2 to 11.6 µs | 13.2 to 14.7 µs | 191 |

The ranges go from fq1p5 to fq6. Checking one kept projection program takes 1.7 to 2.3 µs of that, and a run checks each of its two programs twice.

## What a caller has to know

- Check vendor, device, chipset and 13 shader units before you start a channel. `run` relies on 13 for the stack and does not ask.
- Slots 6 to 13 and 15 to 18 have to be `System`. Slots 0 to 5 may be anywhere. An absent mask is a mapping of zeros.
- Slot 6 gets up to 128 words of a pattern behind y, as far as the buffer goes. Give it `4 * (rows + 128)` bytes to have all of them checked, and `4 * (2 * rows + 128)` for two tokens.
- After any error no mapping may be unmapped, closed or used again. After `At(_, Silent)` the kernel may not be called at all, on either die.
- After success the kernel has no work left for the mappings.
- **One begun flight for each channel.** Another one may be staged meanwhile, in slots of its own but for the stack and the inputs 0 to 4. Nothing here can see it if two flights share more than that, or if both have begun.
- **Second run at the same addresses.** Whether the card then reads the new inputs rests on bit 253 of the descriptor alone. That is assumption 3 of the submission notes, and only `drm_reuse_lab rewrite` on the spare can answer it. If it does not hold, y is computed from older inputs, and every check here passes. Compare y with the CPU, as the worker does, or use new addresses each time. With two tokens either half can be old by itself, so compare both.
- A y or scratch with an infinity or NaN is an error, because the kernels are settled for finite numbers only.

## Checks

From the project root:

    bash layer2/engine/check-execute/check.sh
    bash layer2/engine/check-execute/check.sh --release
    bash layer2/engine/check-execute/check.sh --mutants

[card_tests.blood](../execute/card_tests.blood) follows the 102 command words to the descriptor, the bank and the code, and computes with the CPU reference of `fitq37` what that code does to the buffers that the bank names. A wrong address, number or code gives a wrong y or stops the test. The tests of [run](../execute/run_tests.blood), of [cache and flights](../execute/flight_tests.blood), of [two tokens](../execute/pair_tests.blood), of [turned inputs](../execute/turned_tests.blood) and of the [planner](../../fitq37/launch/planner/codes_tests.blood) cover the following, for one token and for two. Only the checks of one slot or two against each other, and a flight's patience and order of calls, are tried with one alone, because nothing in them depends on it.

| | |
|---|---|
| Results | Every format of the compiler with and without mask, four shapes, bit for bit the CPU reference. The same mappings three times with other inputs and numbers |
| Refusals before any call | Sizes that would fit 32 bits only when cut, formats, numbers 0 and 2^32 - 1, every slot missing, misaligned, out of range, too small or in the wrong place, and all 171 pairs of slots sharing a page, handle, name or window |
| Trouble | Each call of a run fails in four ways. It is the last call, there is no y, and nothing is given back. Only "busy" from `GEM_CPU_PREP` is an answer. Each of the 12 writes gets lost once |
| Launches | A trap, a hole, a NaN, a word too many, no fence, an early or foreign one, no end, and a channel that dies at each of four moments, in either stage. A launch that ends between any two calls |
| Largest shape | 1,048,576 rows by 16,384 inputs, on paper |
| Launch records | Each of the 6,336 bits of either stage's record is turned once, and wrong registers, blocks, bank and number of tokens are tried. For two tokens the planner's bytes are those for one but for the registers and the word at 0x18c |
| Two vectors | Holes, infinities, NaNs and strays around every border between scratch, padding, y and what lies behind it. After a whole run on the same mappings, a stage that leaves out either vector is an error, and so it is after a run for one token. A second x from the run before passes every check, as said above, and only the second half of y is wrong. Room for one token is refused in each of x, y and scratch |
| Reuse | Every format cold and warm for one token and for two, in two orders, from one cache of 20 programs. A run with a cache says the same to the driver as one without, byte for byte and sleep for sleep, and the planner gives the same 1,584 bytes. A number planted in a kept program shows up in the next descriptor, so nothing was compiled again |
| Mismatch | Each of five programs, for one token and for two, is replaced by each of the others in four ways, changed in nine, and lost or misplaced in three. Each fails twice, and launches without that program are as before. The executor checks that damaged code or a damaged name results in zero driver calls, and that the same kernel for the other number of tokens still runs |
| Turned inputs | Every format for one token and for two, bit for bit the y of a whole run, in turns with whole runs on the same mappings. Which slots change and which don't. Each call fails in four ways and each of the 6 writes gets lost once. The same launch troubles, and the first number in the second fence |
| Pieces | Two dies at once, also with two tokens on one of them: both are busy at the same moment, it takes less than two thirds of the sleeps of one after the other, and each die gets the writes and EXECs it gets alone. Staging the next run while the card works. Pieces out of order, and calls after a trouble |

`--mutants` plants one mistake at a time in `run.blood` and the planner and requires a test to fail. The tests caught all 91 on 29 December 2026, nine of them in the way of turned inputs. The [cache review](review.log) records the checks after separating the lookup slot from the stored kernel. The [integrated worker check](../check.sh) also tests the decoder arithmetic cache. The [earlier measurements](check.log) cover the first version of the cache.

## Limits

- The simulated card computes with the CPU reference, not with the instructions. `fitq37/verify_launch.py` and the worker's simulator run those. For two tokens it computes the reference twice, so it shows that `stage_pair` hands over and checks the right memory, and nothing about the programs of `build_pair`.
- The two vectors of y lie side by side. What a program for two writes too far in the first lands in the second, where no check can tell it from an answer. The scratch has padding between its vectors, and that is checked.
- Overlap is shown on two simulated cards that share one clock. It says that the calls allow it, not how much time two GK210 dies save.
- The first projection of each format still compiles, and so does every `run`, `planner.pair` and `fitq37-plan`.
- The command words come from `submission.plan`, which plans pointwise launches. Its three data blocks are stand-ins here. A function for the words alone would be the better home.
