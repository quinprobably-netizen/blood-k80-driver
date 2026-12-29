# qmodel: token inference on the K80 through R470 and our own kernels

`qmodel` runs the decoder of `layer2/engine/decode` with its packed projections on both dies of a Tesla K80. It uses NVIDIA's
R470 driver (`k80.K80.open_qepler`) and the image of `fitq37 cubin all`, which it compiles itself at each start. No NVIDIA
assembler or kernel is involved. Everything between the projections runs on the host.

**The [real-weight trial](../inference/README.md) timed out without returning a token.** The offline results below come
from the emulator of `../emulate`, which interprets the machine code that the binary loads.

## Use

```
qmodel [OPTIONS] trace CONFIG INDEX ROOT RUN...
qmodel [OPTIONS] generate CONFIG INDEX ROOT PROMPT COUNT SEED TEMPERATURE TOP_P
qmodel [OPTIONS] serve CONFIG INDEX ROOT
qmodel [OPTIONS] matrix INDEX ROOT TENSOR < x.f32
qmodel [--bank BYTES] check CONFIG INDEX
qmodel [--exact] cubin
```

- `trace` feeds runs of token numbers such as `5,9,2`. It writes the scores after each run, then what each layer remembers,
  as little-endian FP32.
- `generate` feeds a prompt and writes the chosen tokens as 32-bit words. Temperature 0 takes the best one.
- `serve` keeps the card and weight bank resident across line-protocol operations (`READY qepler <tensors>`, `PROMPT`, `FIRST`, `PUSH`, `MORE`, `STEP`, `MARK`, `EDIT`, `EDITPUSH`, `CLEAR`, `QUIT`) from `layer2/serve/wire.py`. It requires checked replay (`--unchecked` is refused with exit 2). The guard page, card contexts, meter and stdio stay on the main thread; the session and its weight mapping stay on the decoder thread. Lease expiry, driver errors, quarantine, decoder errors, overlong/invalid UTF-8 lines, or incomplete trailing EOF emit no reply for that operation, close both dies, and exit non-zero.
- `matrix` does one projection. It needs no config, so it is the smallest thing to run first.
- `check` tells whether a model can run and whether it stays on the card. It reads the config and the index only.
- `cubin` writes the image.

`OPTIONS` may include `--bank BYTES`, `--progress PATH`, `--exact`, `--parallel-replay`, `--shared-workspace`, `--fuse-pairs` and (except for `matrix`) `--group-experts`. `--unchecked` cannot be combined with `serve` or any of the last five. The default checks every row serially.

- `--shared-workspace` stores weights-only halves (`k80.WeightPlan`) in the ring and reserves shared activation workspaces (`k80.WorkspaceSlot`) at the front of each die's bank. On the published 40-layer index this lowers weight storage from `12,243,672,384` to `11,521,393,472` bytes/die (plus `623,104` B workspace, fitting all 28,985 matrices inside 11,441 MiB/die offline).
- `--fuse-pairs` implies `--shared-workspace` and loads the pinned 20-kernel paired image (`fitq37-paired.cubin` or with `--exact`, `fitq37-compat-paired.cubin`), pairing repeated matrices across a token-major stage into 2-vector launches while checking both outputs against CPU replay. Refused on `matrix`.

The first three need what the guard sets: `NANO_GUARD_FD`, `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_AUTO_BOOST=0`. The page
behind the descriptor has to be renewed at least every 480 ms.

| Exit | Meaning |
|---|---|
| 0 | done, and all of the output is written |
| 1 | stopped, and everything was given back. Also if the lease did not hold until the end, or if writing failed |
| 2 | refused before the first driver call |
| 3 | quarantined: a driver call or the lease failed after work had begun, or teardown failed |

Nothing is written to standard output before both dies are given back, the lease has held once more after that, and its page is
unmapped. So a lease that ends during the last comparison, the decoder's work on the last scores or the teardown withholds the result as
well. One that ends while the output is being written can't. Only a write that fails halfway leaves a part of the output.

Standard error has the cause and a line with the projections, the rows compared, and the matrices loaded and displaced.

## Exact-order trace

`--exact` selects the original host arithmetic, the `fitq_compat_*` input and projection programs, and matching CPU replay. It does not split inputs. The [offline run at 39bdc45](exact-full-trace.log) used synthetic weights, two emulated dies and feeds `5,262143` then `1000`. All 33,812,480 bytes (scores and cache state) matched the [pinned C++ reference](../../layer2/engine/check-decode/compat.log), across 10,472 launches and 7,967,744 checked rows. This is not a silicon result or a guarantee for arbitrary inputs; see the [numerical limits](../../layer2/fitq37/check-parity/README.md#limits).

```
bash qepler/model/check.sh --no-shapes --exact-full-trace
```

Keep this separate from `--full-trace`, which compares the default arithmetic against scalar Blood and is required by the current pilot. The exact run does not qualify a new image for hardware.

## See where a run is and where its time went

```
qmodel --progress ../progress trace CONFIG INDEX ROOT RUN...
python3 -IB qepler/model/progress.py ../progress          after the run, or after something killed it
python3 -IB qepler/model/progress.py ../progress --now    while it goes on
```

The worker keeps the work in flight and the time of each phase in PATH. The file is readable at any moment and stays so when
the worker is killed or a driver call never returns. PATH has to be missing or an empty regular file, and not the one that
takes the output. Anything else is refused with exit 2 before the first driver call, so a file with content never changes.
`/proc/PID/fd/N` of a memory file works too. Without the option the worker makes no file and takes no times. With it,
standard output, standard error, the exit status and the driver calls stay the same.

`progress.py` prints JSON. A program calls `progress.read(data, now)` with the 8192 bytes of the file. `now` is
`time.monotonic()` on the same machine when the run was last seen going on, for example when a guard gave up. `ValueError`
means that there is no whole record. The module needs Python 3.9 and nothing else, and `exec` of its text is enough.

| Field | Meaning |
|---|---|
| `schema`, `records` | `qmodel-progress-1`, and the number of this record |
| `elapsed_s` | seconds from the start until `now`, or until the last record without `now` or after the end |
| `exit` | the exit status. Null while the run goes on, and after it was killed or trapped |
| `in_flight` | the work that had begun and not ended. Null after the end |
| `stopped_in` | the work that failed first, which stays while the dies are given back. Null if nothing failed |
| `progress` | `stages` answered. `projections`, `rows_compared`, `loaded` and `displaced` as in the line on standard error. `planned`: projections of the whole request if `generate` makes all its tokens, 0 for `matrix`. `loaded_bytes`: weights, scales, signs and masks sent to both dies until the end of the last stage. `pace`: what k80 last read from the guard's page |
| `phases` | for each phase the visits that ended (`n`), their seconds (`s`), the CPU seconds of the whole process (`cpu_s`), and how often it waited for a page of a file (`major_faults`) |
| `layers` | for each layer, then for the output head: `projections`, and the seconds `host_s`, `load_s` (place to upload), `project_s` and `replay_s`. The time before the first stage belongs to none. Layers from 63 on share a row |

The seconds of all phases and `in_flight.for_s` add up to `elapsed_s`. These describe a piece of work:

| Field | Meaning |
|---|---|
| `phase` | see below |
| `for_s` | only in `in_flight`: seconds since the phase began, until `now`. Null without `now` |
| `layer`, `stage` | as the decoder counts them. The output head is stage 0 of the layer behind the last one. In `host` it is the stage whose answer the decoder works on. Null before the first stage, and for `matrix` |
| `call`, `calls` | which projection of the stage, from 1, and how many it has |
| `matrix`, `rows`, `inputs`, `format` | the tensor's number in the index, its size and its format. A routed expert has no number and no format here, as they depend on the tokens |
| `die` | 0 or 1 while a half is loaded |
| `done`, `of` | in `read`, `order` and `upload` the inputs whose weights have been read. In `replay` the rows that were equal |

| Phase | What happens |
|---|---|
| `load` | the config, the index and the files are opened, and the request is checked |
| `compile` | the kernels are compiled |
| `open` | the driver starts, and both dies get their contexts, kernels and banks |
| `host` | the decoder's own math, on its thread |
| `check` | a stage arrives and is checked |
| `place` | a matrix gets its place, and older ones make room. Next to nothing if it is on the card already |
| `read` | its weights are read from the mapped file |
| `order` | they are put into the order of version 4 |
| `upload` | they go to a die |
| `project` | Both dies receive the input, run the kernels and return the results. This includes the wait required by the guard's pace, once per projection or expert group. |
| `replay` | the CPU repeats the projection and compares the rows |
| `close` | both dies are given back |
| `write` | the last look at the lease, and the output |

**Waits.** The driver poll loop uses CPU time. Guard pacing, scheduler delays and blocking driver calls can all increase
wall time without increasing CPU time. Compare the gap in `project` with `upload`, which has no pacing delay.
Neither measure tells how many CUDA cores were busy.

**Disk.** Major page faults during `read` or `replay` can indicate that mapped weights had to be read from disk.

Limits:

- `done` moves within a phase, but at most every 10 ms and after whole pieces: 128 rows in `replay`, up to 4 MiB in a load.
- The cost of writing a record counts toward the phase that begins. A serial projection normally writes three records, or 13 with a load.
- Keep PATH on a local disk or in memory. A disk that hangs would stop the worker at its next record.
- If a write fails later, the last whole record stays, and the run goes on without more of them.
- `cpu_s` has all threads in it, those of the driver too, so it can be more than `s`.
- The file has no token, score or weight. It does tell the length of the prompt (`planned`, `calls`).

## How it works

- `card.blood` divides the rows of a matrix: whole groups of 128, `rows / 256 * 128` on die 0 and the rest on die 1. A matrix
  of 128 rows goes to both dies whole, and their answers have to be equal.
- The file stores `[inputs / 16][rows / 16][words]`. A half is cut out of each group of 16 inputs and put into the order of
  version 4 in pieces of at most 4 MiB. Row scales, signs and masks stay separate, as with v4c.
- `ring.blood` places the halves. Each die has one bank, by default at most 10.5 GiB. That leaves about 690 MiB for the driver,
  a guess, as nobody has measured what it takes with this image. When the bank is full, the oldest halves make
  room. A matrix is loaded when a stage first needs it, so an expert that is never chosen is never loaded.
- `replay.blood` repeats every projection with the CPU reference and compares all rows bit for bit. `--unchecked` turns this
  off. Leave it on until the kernels are proven on the card: a wait that is too short gives finite numbers that are wrong,
  and nothing else here would notice. While it is on, the CPU does all of the work a second time.
- `beside.blood` gives the decoder a thread of its own. The owner of the card holds the guard's page and has to stay on the
  thread that opened it. Both threads map the weights, as a mapping cannot be shared. The config and the index are read once
  for both. The files in ROOT are opened twice right after each other, and nothing notices if one is replaced or changed
  in between or later.

## Grouping expert outputs

`--group-experts` is an opt-in experiment for `trace` and `generate`. The default still submits one matrix at a time.

With `--progress`, each submitted group counts as one visit to `project`. During that visit `call` identifies
the last matrix in the group. The worker selects each answer again in `place` before checking it, so a
failed comparison identifies the individual call. Projection and row totals still count every matrix and row.

The [worker](card.blood) collects up to ten adjacent routed `w2` calls. It stops at the next mixer or a repeated
matrix, since each matrix owns one input, scratch area and output. It checks residency again after all placements.
If a half was evicted, the worker runs the first call alone and reconsiders the rest. Once a launch starts, a
failure stops the run. There is no retry.

The [driver](../../k80/device.blood) checks that the reservations are disjoint on each die, stages all inputs, then
queues the transforms and projections on a separate nonblocking stream for each expert on each die. This lets
different formats use the same pinned kernels as the serial path. It polls one event per stream under a common
deadline, charges the guard for the whole interval, downloads in request order and requires the CPU comparison
for every row. Staging and downloads still use the main stream. The option cannot be combined with `--unchecked`.

Run `bash qepler/model/check.sh --no-shapes --expert-shapes` from the repository root in the build queue.
The [test](grouped.py) uses a four-layer synthetic model with two routed layers, ten selected experts and
768 × 4,096 output matrices. Each group queues 40 launches across both dies before the first completion poll,
including three projection blocks per expert per die. The serial path polls after four launches. The total
launch count is unchanged. The interpreter runs synchronously, so only a hardware trial can establish overlap
or throughput. The guarded pilot still submits one matrix at a time.

## Check

```
PACKAGES=<debian-11-debs> bash qepler/model/check.sh --head --release
```

It needs `open_qepler` in `k80/` and the emulator in `qepler/emulate`. Until both are merged, name the commits that have them
with `K80_REV` and `EMULATE_REV`. `OUT=DIR` keeps the binaries. `--release` links for Debian 11 with the gate of `bullseye/` and
runs that file on Debian's own loader. The last complete run is in `check.log`.

The checks compare whole outputs with the scalar decoder, byte for byte, and with the dense Python decoder of
`check-decode/oracle.py`, which shares no code with either. They cover nine formats, three feeds, sparse attention, sampling,
banks down to the size of the largest half, one processor, wrong bits, driver faults up to the last call of the teardown, and
leases that are missing, refused, slow or run out. A library in front of the driver ends the lease before the teardown and after each
of its calls, and makes unmapping its page fail. The index is also given with tabs, CRLF and zeros of several digits, and is
replaced while it is read. Every one that fails has to have an empty standard output.

`verify_progress.py` checks `--progress`. A library in front of libc keeps every record and notes it in the emulator's log, so
it is known which driver call belongs to which record. Launches have to fall in `project`, copies of weights in `upload`, and
no other phase of a stage may call the driver. Each projection has to have the layer, stage, call and size that follow from
the names in the index. Runs are killed in the middle of a record, at a driver call that hangs and at random times. Writes
fail, files are refused, and changed records must not be read. `nanosleep` is timed for the rest.

The separate pilot progress check (omitted from this offline export) reads the worker's actual records after a clean run and after
interrupting a grouped launch and a completion poll. It checks the layer and call number without exposing
which experts were selected. The timeout must stay a failure with no answer.

## Which models

`check` and the loader accept what `decode.Plan` accepts: the hybrid network of the published config with all tensors in the
index, any of the nine formats, rows and inputs in multiples of 128, up to 262,144 rows and 16,384 inputs. No half may be larger than the
bank.

What was tested against what the published model needs:

| | Tested with tokens | Tested one matrix at a time | Published model |
|---|---|---|---|
| Layers | 4, one of each kind | | 40 |
| Hidden size, vocabulary | 128, 256 | | 3072, 262144 |
| Experts, chosen for a token | 8, 3 | | 512, 10 |
| Packed matrices | 62 | all 51 kinds, one of each | 28,985 of 51 kinds |
| Rows x inputs | 128 to 384 x 128 to 256 | 256 x 3072 to 262144 x 3072 | the same 15 shapes |
| Positions | 22, and 33 with generated ones | | 17,920 in this decoder |
| Weights | random | random | not here |

A kind is a combination of rows, inputs, format and mask. The tests above exercise shapes individually and generation on a small network.

### Replay all 40 layers

Use an empty private output directory and keep the combined output for the model pilot.

```
OUT=$(mktemp -d "$HOME/.cache/tmp/qmodel.XXXXXXXX")
export OUT
PACKAGES=<debian-11-debs> bash qepler/model/check.sh --no-shapes --release --full-trace > "$OUT.log" 2>&1
```

[The replay](full_trace.py) uses the published layout with pooled random weights, a 320 MiB bank on each simulated die
and two feeds in one session (`5,262143` then `1000`). It checks every projection row against the CPU, the kernel and
die order for each launch, and the bytes of both score vectors and all caches against the
[saved scalar Blood run](../../layer2/engine/check-decode/published.log). It runs with `--progress` and checks the last record
against the network, the counts and the driver's log. The full replay uses the development build.
The Debian 11 binary gets separate small-model runs under Debian's loader in the same check, with and without `--progress`.

The [combined release log](checked-release.log) records 10,472 launches for 2,618 projections, 7,967,744 checked rows and a bitwise
33,812,480-byte trace match. The bank displaced 2,233 of 2,234 loaded matrices. The shared-state CPU replay took 287.9 s on this desktop. The [earlier run](full-trace.log) used the old reference under a different load; these were not paired timings.

The original C++ engine sums in a different order. On this fixture the scalar Blood run agrees on both ordered top 20 lists,
but 29 of 90 arrays exceed the original relative L2 limit of 0.0001. The separate
[compatibility decoder](../../layer2/engine/check-decode/README.md) reproduces the original arithmetic.
The default GPU program uses the scalar Blood order; [exact mode](#exact-order-trace) uses the original order. These synthetic checks do not establish real-weight accuracy or speed.

**Signs that don't start at a word.** In the published index 14 matrices have input signs and 14 others have output signs that
start 2 bytes into a word. None of these 28 has a mask. In the token tests all 62 matrices have both that way, 20 of them with a mask, and
so have the single matrices. The loader reads words from any byte.

**Memory.** The published weights take 12,243,672,384 bytes on each die in the layout of `k80.plan_part`. A die shows 11,441 MiB,
which is 11,996,758,016 bytes, so the model does not fit as a whole and matrices will be displaced. Of this, 722,278,912 bytes are x, y and scratch,
which every matrix has for itself. One set for all would leave 11,521,393,472, which is less than the card has, but then
`plan_part` and `run_dual_projection` need offsets of their own for them.

## An experiment: compare on all processors

`--parallel-replay` uses the same `compare_round` helper as `compare_wide` in the benchmark. The owner checks the lease before each round of at most four groups per worker thread. Each group computes 128 rows, and the answers are compared in row order. So it accepts and
refuses the same answers, names the same first wrong row, and `done` tells as many rows. The tests hold both against each
other.

```
bash qepler/model/bench_replay.sh
```

This makes one matrix of each of the 51 kinds with random weights and runs both on the same bytes in one process. The times
add up to those of a token of the published model. The historical `replay.log` used the older CPU reference, before the shared-state optimization, on a Ryzen 5 8500G with 6 cores and 12 threads:

| | `compare` | `compare_wide` |
|---|---|---|
| a token, 872 projections, with 12 threads | 281.5 s | 59.5 s |
| the output head | 40.5 s | 8.5 s |
| a token on four of its cores (`taskset -c 1,2,3,5`), with 4 threads | 337.5 s | 94.3 s |
| the output head there | 57.7 s | 14.8 s |

The K80 host has four cores as well, but older ones. Nobody has measured it there.

Before considering parallel replay on a card:

- All processors are busy while the guard has to renew its page at least every 480 ms. `BLOOD_THREADS` can leave some free.
- The card has less time to cool. It rests as the pace asks before the comparison begins, so that limit stays. But today it
  also has nothing to do while the CPU compares, and that time gets shorter.
- An expert's second matrix has 6 groups, so more than 6 threads don't help there.
- `cpu_s` of `replay` then has the time of all threads.

## Limits

- One vector per launch. Expert groups can queue several launches per die, but there are no fused pairs or overlapping loads and computation.
- Attention, state, routing and sampling math is on the host.
- Prompts are token numbers (no tokenizer). `serve` keeps weights resident within one guarded process across turns, but has only been tested offline under `qepler/emulate`; no silicon serving or hardware timing has been run.
- A failure ends the run. There is no fallback to the CPU and no retry.
- `k80` rests after each projection for as long as the lease asks, by the time taken. The energy of these kernels has not
  been measured.
- A trap in the decoder ends the process with 101 and without a teardown. The driver then cleans up after the process.
