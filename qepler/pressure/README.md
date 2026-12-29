# What a timed Qepler run has to do

[pressure.py](pressure.py) follows the decoder's order of work through the published config and layout. It counts the projections, checked rows and loads of a run, gives the least time for the parts that have one, and reads the records of `qmodel --progress`. It needs no weights, no card and no network, and it adds nothing to the program.

    P=qepler/pressure/pressure.py
    python3 -IB $P work 6              # all of the trial: six tokens, fed together
    python3 -IB $P places 6            # the same after each layer
    python3 -IB $P banks 6 1x23        # loads by bank size, for a prompt of 6 and 23 generated tokens
    python3 -IB $P read RECORD 6       # where a run was and what the rest of it takes

## The trial of 28 December 2026

**CPU replay could explain the [trial's timeout](../inference/README.md), but no phase record survived.** The original single-thread check used 27 to 35 integer divisions per weight, or 1,060,047,421,440 for the six tokens. Assuming one division per 14 cycles at 4.0 GHz gives 3,710 s, already beyond the 3,580 s limit. Neither throughput nor the last completed layer was measured on the production R470 host. A stall is also possible.

`work` and `places` model that historical replay. The current worker shares state across weights; do not use those time bounds for it. Use actual `--progress` phase times. The division-equivalent rate from `read` is a historical comparison, not a hardware counter.

A measurement says the same without the 14 cycles. At 4.0 GHz the limit leaves 458 cycles for all that the replay does with a weight. A Ryzen 5 8500G with nothing else to do needs 547 on average, or 545 to 552 for any choice of experts. That is a Zen 4, and the reference R470 host's Zen+ is three generations older.

| Work of the trial | Takes at least | Would fill 3,580 s alone |
|---|---|---|
| Replay of 15,149,056 rows with 31,268,536,320 weights | 3,710 s | it does |
| Kernels: 5,233 projections in 20,932 launches | 0.9 s | if they took 1,605 times as long, at pace 41 |
| Rest at pace 41 | 1.3 s | it is 1.44 times the time of the launches, whatever that is |
| Loads: 873 to 3,673 matrices, 2.81 to 5.61 GB to both dies | not known | below 0.8 to 1.6 MB/s |

The floor of the kernels comes from their instructions and leaves out driver calls and copies. For those there is one real number: the separate guarded vector trial did nine small projections in 0.377 s, with startup and teardown. At 42 ms each, all 5,233 take 219 s.

So the timeout is no sign of a slow card, slow loads or too much rest. It is no sign that they are fast either.

## What would let it end

| Change | Replay of the six tokens | What stands in the way |
|---|---|---|
| None | at least 3,710 s | |
| A cheaper reference, [reference.patch](reference.patch) | 323 instructions a weight instead of 1,745. At one a cycle that is 2,525 s | Shared-state replay landed in `1b87604`; the patch is historical |
| The replay on all four cores | at least 928 s | It shares them with the guard, which has to renew the lease every 480 ms |
| `--unchecked`, and the trace compared with a scalar run elsewhere | none | `answer.py` asks for all rows. A difference would not name the projection |
| One token instead of six | at least 701 s | It needs its own reference answer |
| A longer limit | at least 3,710 s | The reviewed guard ends at [3,600 s](../../camp2/README.md) |

A larger bank, faster loads, a higher pace or `--group-experts` would not have been enough, as none of them touches the replay. The patch and more cores work together.

**The patch** keeps the definition of the format, bit by bit. It works out the state of a step once for all weights of the step, and closes the ring with a comparison instead of a remainder. That leaves at most two divisions a weight. On the Ryzen 5 8500G a weight takes 93 cycles with it instead of 547, and the replay of the trial 634 s instead of 3,712 s. On an Intel i5-10400H beside other jobs it is 271 cycles instead of 810, and 2,571 s instead of 7,694 s. the reference host can spend 458, so the replay probably fits there with the patch. Nobody has measured it. Taking the state out of two words at once would save about a third more. But the kernels do it that way, and the reference should not share their shifts.

**Rest.** `run_dual_projection` pays all rest before it returns, and the replay comes after that. The card is idle during the replay anyway, so with the replay on this rest is lost time. Paid just before the next launch it would cost nothing. This matters only once `project` is a large part of a run.

## The bank

**In the trial the size of the bank makes no difference.** Up to 64 tokens go through a layer together, and a matrix belongs to one stage of one layer. Any bank that holds the largest half keeps all that a stage can ask for, whatever the experts are. So each matrix is loaded once, with 320 MiB a die as with 10.5 GiB.

With 320 MiB every matrix but the output head is displaced by the end, and with 3 GiB none is. That costs nothing, as the program only forgets its place and nothing asks for it again. So a `displaced` close to `loaded` is no sign of lost time.

The bank matters from one feed to the next, so for `generate`. This is what each token after the prompt loads, for both dies together:

| MiB a die | If every token takes the same experts | If it takes them by chance |
|---|---|---|
| 320 to 1,344 | 873 matrices, 2.87 GB | 873 matrices, 2.87 GB |
| 1,536 | none | 709, 1.64 GB |
| 2,048 | none | 583, 0.86 GB |
| 4,096 | none | 440, 0.41 GB |
| 10,752 | none | 401, 0.29 GB |

The oldest matrix goes first, so a bank that is a little too small keeps nothing at all. What every token uses takes 1,189 MiB a die, and the experts come on top. Real routing is probably somewhere between the two columns, but nobody has recorded it. No bank loads more than 873 matrices for a token.

## Read a timed run

The [model README](../model/README.md) describes the `--progress` fields. `read` takes what its `progress.py` prints, or a receipt of the pilot that has it under `result.model_progress`. The feeds have to be those of the run.

This is one of the [stored records](records.jsonl), from a synthetic run of 2 and 1 tokens with the emulated card. It was taken after 320 s, and the run ended after 1,590 s.

    sed -n 2p qepler/pressure/records.jsonl > record
    python3 -IB $P read record 2 1

    547 of 2,618 projections had ended after 320.1 s. Next is layer 13, stage 3, call 2 of 22
    In flight for 0.2 s: replay, 640 of 768 rows
              so far, s       the rest, s
    replay        276.0    1,045 to 1,117  275.7 s busy, 2.44 ns a division or 9.8 cycles at 4 GHz
    project        42.8        159 to 173  34.1 s busy, up to 347 times the least of the kernels. 8.8 s asleep, and pace 80 asks for up to 8.5 s
    load            0.9            1 to 6  420 matrices, 998 MB/s, 0 waits for the disk
    host            0.0                 0
    Seconds a token in the layers that had ended, by their kind in the config
    M-   2 layers    replay   12.42 to 12.43    project            1.730
    M    3 layers    replay     5.55 to 5.95    project   0.776 to 0.840
    *E   3 layers    replay     8.71 to 9.88    project   1.504 to 1.666
    ME   5 layers    replay   12.02 to 12.48    project   1.922 to 1.982
    At these rates the whole run takes 1,525 to 1,616 s, and 204 to 223 s without the replay. The limit is 3,580 s
    ! A division took less than 14 cycles. This is another processor, clock or reference than assumed

- **The rest** is a range. It holds if every kind of work keeps the speed that it had so far, also when several threads share the replay. The end can still be a percent outside, because a record does not tell the formats of the experts. The range has no upper end before layer 4, because only then has every kind of work been seen. In this run it reached up to 2.6 times the real time in layer 4 and 1.25 times in layer 8. From layer 10 on it stayed between 16 % below and 8 % above.
- **Layers of one kind** do the same work for each token. The kinds are those of the config: `M` has a state and `*` attention, then `-` is a dense block and `E` experts. If the times of their replay differ by more than a quarter, something else changed the speed, and the range is rough. In `project` their formats alone can make a fifth, if the kernels take most of the time.
- **`project`** has the copies of both vectors, the launches, the wait and the rest. The thread spins while it waits and sleeps only to rest. So the kernels cannot have taken longer than its busy seconds, and the seconds asleep are about the rest.
- **Cycles a division** are the whole replay by the divisions of the reference as it is now. With the patch it hardly divides any more, so `read` warns that a division took too few cycles. The range still holds.
- **In flight** is what had not ended. For a projection and its replay `read` warns if that takes more than twice as long as it should.
- **`--group-experts`**, in commit `f958f0a`, sends the second matrices of a token's ten experts to the card together. The record names the last of them meanwhile, and `read` says how many there are. In the forecast they have a price of their own.

| If most of the time is in | It is | Then |
|---|---|---|
| `replay` | the CPU, as expected here | One of the changes above. Nothing on the card helps |
| `project`, busy | copies, launches and kernels | Compare it with 42 ms a projection. Far more than that would be news about the card. `qmodel matrix` runs one shape alone |
| `project`, asleep | rest | Pay it during the replay |
| `load`, with many waits for the disk | weights that were not in memory | Read the shards right before the run. The runner's hash check does so, if memory has room for them |
| `load`, without them | the new order of the weights on the CPU, or the bus | Compare `order` with `upload` in the record. A larger bank helps only from the second feed on |
| `host` | attention, recurrence and routing on the CPU | Not a matter of the card |

It takes no timeout to learn this. After layer 10, about a quarter of the trial, `read` can tell whether all of it fits.

## How it was checked

    bash qepler/pressure/check.sh
    bash qepler/pressure/check.sh --cost
    bash qepler/pressure/check.sh --routes

[check.sh](check.sh) builds the real package in the sandbox, with synthetic weights and the emulated driver. [check.log](check.log) records the original comparison. Today `--cost` applies [legacy.patch](legacy.patch) only to a sandbox copy to restore the per-weight loop alongside the current worker. `--routes` uses the current scalar decoder directly.

- **Counts.** The projections and rows of the trial, those of the 40-layer synthetic run and the bytes of the whole model are the ones on record here.
- **Order.** The scalar decoder asks for the same 346 stages and 2,618 projections of the 40-layer synthetic model, in the same order. So it does with a small model that has all nine formats.
- **Bank.** The sizes of the halves of all 28,985 matrices are those of `card.blood`. The ring gives the same places for 12,016 sizes. The real program loads and displaces as many matrices at seven sizes of the bank, and 2,234 and 2,233 in the [40-layer run](../model/full-trace.log).
- **Bounds of the loads.** Four ways to choose experts stay inside, and the smallest and largest experts reach the ends.
- **Divisions.** The AMD counter test checks the historical per-weight loop, not the current worker, within 1 % per format.
- **Kernels.** Their waits belong to the image `d69e05f9`, and the check fails for any other.
- **Records.** `read` was tried on made-up runs with known speeds, and on 318 records of a whole synthetic run. That was `865958e` with the patch on an Intel i5-10400H, beside other jobs. Its end lies in the range of every record, and the loads in each are those of the simulated bank. The tests keep five of them. `read` also finds its place in all 16,027 records of six small runs of `f958f0a` with `--group-experts`.
- **The patch.** The [check of the reference](../../layer2/fitq37/projection/check.sh) and the [check of the decoder](../../layer2/engine/check-decode/check.sh) pass with it. The whole synthetic run above accepted all 7,967,744 rows with it and gave the trace on record. So does the scalar decoder.

## Limits

- The kernel bounds describe the default image, not `--exact`. The division counts describe the original per-weight reference only.
- The floor of the kernels is for one launch after the other. With `--group-experts` they overlap.
- No real weights and no card were used. How often the program divides does not depend on the numbers in the weights.
- The 3,710 s need two facts from elsewhere. A 32-bit division takes 14 to 30 cycles on Zen 1 in Agner Fog's tables, and uops.info measured 14 on Zen+. That the reference R470 host uses a Ryzen 3 3200G, a Zen+ with at most 4.0 GHz, comes from the notes of this project. `lscpu` there would settle it. Above 4.145 GHz the divisions alone would fit. `--clock` and `--division` take other values. Zen 3 and later need 6 cycles. The comparison with the Zen 4 needs only the second fact, and that a Zen+ does not do more in a cycle.
- Nobody has measured a launch, a load or a kernel of these sizes on the production R470 host. The first table says how slow they would have to be, not how slow they are.
- The bounds of the loads hold for any experts. The bank's table does not: experts by chance only stand in for the real routing.
- What the replay takes was measured on other processors, for one shape of each format, and scaled to the weights of the trial. For the reference R470 host there are only the counts.
