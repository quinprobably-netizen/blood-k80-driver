# decode, a NanoChonk decoder with its cache

For a worked example of editing the last message, see the [NeuralSplice checkpoint test](NEURALSPLICE.md). The [server](../../serve/README.md#editing-the-last-message) uses the new worker commands only when prefix reuse is enabled.

[decode](../decode) turns tokens into scores and samples the next token. It owns the residual streams, Gated DeltaProduct, indexed attention, experts and session cache. The [scalar decoder](../decode/projector.blood) and [native worker](../worker/native.blood) run the same stages. The worker submits packed projections to both dies and [selected arithmetic](../worker/math.blood) to die 0.

**No K80 has run any of this, and no published weights have been read.** The numbers below come from random weights.

## Program

    decode check CONFIG INDEX                does the index describe the network of the config?
    decode serve CONFIG INDEX ROOT           the line protocol of the K80 engine, and GENERATE
    decode trace CONFIG INDEX ROOT RUN...    scores after each run, then everything that the layers remember, FP32
    decode parity CONFIG INDEX ROOT RUN...   the same near the original engine, each projection in two launches
    decode compat CONFIG INDEX ROOT RUN...   the same in the arithmetic of the original engine, only to compare with it
    decode fixture DIR SEED WORDS...         a small random model: config.json, index and three files

CONFIG is the config.json of the model, INDEX the `nano1` text file of the K80 engine, ROOT the folder with the files `model-0000N-of-00010.safetensors`. Exit 0 is done, 1 a failed read or write, 2 refused. With exit 2 `check`, `trace`, `parity` and `compat` have written nothing.

## The boundary for a device

    pub struct Call { pub matrix: u64, pub input: u64 }
    pub struct Stage { pub inputs: Vec<Vec<f32>>, pub calls: Vec<Call> }
    pub struct Turned { pub inputs: Vec<Vec<u32>>, pub calls: Vec<Call> }
    pub service Projector {
        fn run(stage: Stage) -> Vec<Vec<f32>> fails { Fault };
        fn turned(stage: Turned) -> Vec<Vec<f32>> fails { Fault };
        fn math(op: fitq37.MathOp, rows: u64, width: u64, a: [u32], b: [u32], k: u32) -> Vec<u32> fails { Fault };
    }

- `matrix` is a place in `w.index.tensors`. `w.data`, `w.row_scales`, `w.input_signs`, `w.output_signs` and `w.mask` give its bytes as the file has them. Streams are input-major and in stored order. Kernels that want the order of version 4 need `k80.reorder_streams` first. Signs may start at any even byte.
- The calls of a stage don't depend on each other, so a device may run them in any order or all at once. A layer has at most five stages, for up to 64 tokens together. Calls that read the same vector share one input.
- `turned` is asked for in [parity](#parity) and never otherwise. Its inputs are the words that the input kernel would leave in the scratch, so only the projection kernel runs. A projector without it refuses, and then the step fails.
- A projection stage returns all its vectors or a `Fault`. Either failure drops the step. For [math](../decode/offload.blood), a refusal before submission allows host execution. A lost device ends the step.
- A wrong length, count or nonfinite result fails validation. The native worker also replays each result on the CPU to detect incorrect finite answers.
- A new worker can retry a failed stage from the old session state. The native worker retires both dies on a device failure.

### Decoder arithmetic

Each call passes a row-major matrix `a` and a vector `b`. The [reference](../decode/offload.blood) and [five programs](../check-math/README.md) exchange FP32 bits except for the indices and ranks. These are the calls made by [the forward pass](../decode/forward.blood).

| Operation | Work | Decoder use |
|---|---|---|
| Dot | One dot product per row with eight running sums | Attention scores, index scores and the sum of squares for RMS normalization |
| Mix | Accumulate rows weighted by `b`, in order | Weighted values after softmax |
| Scale | Multiply a single row by `b` scaled by a scalar | Finish RMS normalization |
| Rank | Rank each element of the sum of two vectors, breaking ties by index | Pick experts using bias and share |
| Gather | Read the rows indexed by `b`, including repeats | Selected keys and values in the causal prefix |

The host owns the KV history, softmax, activation, residual mixing, expert sum and recurrent update. The decoder checks result shape and rank consistency. The worker also compares all output bits with the reference after reassembling tiles. The 64-wide norms generate many small launches. Measure those on hardware before choosing where they should run.

## The arithmetic of the original engine

`compat` takes the weights, tokens and forward pass of `trace` and rounds like the CPU side of the original K80 engine. The kernels add up in another order, and over 40 layers that alone is more than the comparison with that engine allows. `compat` leaves the difference in rounding out, so the comparison says whether everything else is right.

| Step | `trace`, `serve` and the worker without `--parity` | `compat` |
|---|---|---|
| Projections, [compat.blood](../decode/compat.blood) | One FP32 sum for each row, the centre off in FP32 | Eight FP32 sums over 16 inputs, added up one after the other in FP32. The result joins an FP64 sum for each row, the centre off in FP64 |
| Products in sums, [arithmetic.blood](../decode/arithmetic.blood) | Two roundings | One in the residual streams, the filter, the layer norm and the index scores, where GCC fuses them |
| `exp` and `log1p`, [libm.blood](../decode/libm.blood) | Blood's | Those of glibc 2.44 |

- All of it is Blood. No C++ runs in `compat`, and it reads nothing but the model.
- It has to be asked for by name and says on standard error whose bits it wrote. Nothing falls back to it. `Model.load` always gives the native arithmetic. `Model.enter_parity` takes over the last two rows of the table and leaves the projections to the kernels. The projections of the first row are private to `decode`, so no worker can ask for them.
- `Projector.Scalar` remains the reference of the kernels. The bytes of `trace` are fixed in [check_compat.py](check_compat.py) and in the Blood tests.
- A pass says nothing about the arithmetic of the kernels. At this size one launch for each projection is outside the original limit, see below, and two are inside it.

The last bits of the original engine depend on its compiler and its math library. `compat` was written for GCC 16.2.1 and glibc 2.44 with FMA. With others [libm.py](libm.py) names a function that differs, and check_compat.py fails at the first byte.

## Parity

In parity the decoder passes the comparison with the original engine at the published size, on the kernels as they are. A long text can still leave the limit, as said below. Parity is off unless somebody asks for it:

    decode parity CONFIG INDEX ROOT RUN...     the scalar decoder
    fitq-run --parity trace ...                the worker, also before generate and serve and with any other model option

A kernel adds up a row in one FP32 number, up to 16,384 products one after the other. The original engine adds up 16 products in FP32 and these sums in FP64. So with 2,048 inputs one projection is 1.5e-6 to 3.9e-6 away from the right numbers, by format, and in the original 1.7e-7 to 3.3e-7. Over 40 layers that grows to 0.0002.

[parity.blood](../decode/parity.blood) gives the kernel numbers that it can add up, and runs it twice for each projection:

1. The host applies the input signs and the Hadamard transform, with the bits of the input kernel. That kernel is left out.
2. It cuts the result into two FP32 vectors that add up to it exactly. `high` has so few bits that the kernel adds up a row of it without rounding, whatever the weights are. `low` is the rest, some hundredths of the input at most, and what the kernel rounds there is that much smaller.
3. The unchanged projection kernel runs on each. With `--fuse-pairs` both go into one launch.
4. The host adds both answers in FP64 and rounds once. That is 0.8e-7 to 1.1e-7 away from the right numbers.

The host's own part is that of `compat`, the last two rows of the table above. The five operations on die 0 have the same bits in either arithmetic and run as before.

- Both parts come from the kernels. The worker compares each with the CPU reference bit for bit like any other launch, and a wrong word in either ends the step. The host never does a projection in place of a launch that failed.
- A model that is in parity stays there, so all numbers of a session are of one kind.
- Without `--parity` every bit is as before.

At the published size, for the feeds `5,262143` and `1000` against the unchanged C++ engine:

| | Score error after feed 1 | Score error after feed 2 | Largest state error | Arrays outside limit |
|---|---:|---:|---:|---:|
| `trace` | 0.000199637 | 0.000206094 | 0.000247935 | 29 of 90 |
| `parity` | 0.000014689 | 0.000015523 | 0.000018283 | 0 of 90 |
| The engine itself, after a change in the last bit of one number | 0.000014060 | 0.000014678 | 0.000017925 | 0 of 90 |

The winners are 224719 and 38729 again and the best 20 have the same order. [parity.log](parity.log) has the run. It computes parity three times and gets the same bytes: once with the scalar decoder, and twice in the C++ engine with each packed projection from the instructions that go to the card, in 5,236 launches for one vector and in 2,618 for two. [launch.hpp](launch.hpp) runs these on [an interpreter](../../../fake/sm37_cpu.c) that knows nothing of FITQ.

**The distance is not zero.** Only sums in the order of the original give its bits, and these kernels have another one. The last row of the table shows how far apart two runs end up here as soon as one bit is different. Even projections that are rounded only once, at the very end, come out 0.0000172 away.

The same comparison with other random weights and with a longer text, where the instructions of the kernels ran in the C++ engine:

| Weights | Tokens | Largest distance in parity | Outside limit | Largest with one launch each | Outside limit |
|---|---:|---:|---:|---:|---:|
| Seed 5, as above | 24 in 11 feeds | 0.0000183 | 0 of 99 | 0.000215 | 33 of 99 |
| Seed 6 | 3 in 2 | 0.0000137 | 0 of 90 | 0.000178 | 17 of 90 |
| Seed 7 | 3 in 2 | 0.0000203 | 0 of 90 | 0.000208 | 22 of 90 |
| Seed 8 | 3 in 2 | 0.0000163 | 0 of 90 | 0.000201 | 20 of 90 |

**A long text can still leave the limit, and then by far.** An expert layer takes the ten best of 512. When the tenth and the eleventh are nearer to each other than rounding moves them, parity can take another one than the original. The original engine itself, with one of its 84 choices made the other way, ends 0.26 away from its own scores and picks another token. None of the 924 choices behind the table came out differently. With their gaps, and with how far parity moved these, one other expert in about 700 tokens is to be expected, and one in 65 with single launches. This is calculated for random weights, and none of these runs had one. [experts.py](experts.py) does the counting. The 2,048 positions that attention picks from a longer text can differ in the same way. Only the same bits rule it out.

**Cost.** No card has timed it. On paper, for one projection on one die:

| | Launches | EXECs |
|---|---|---:|
| Whole | Input transform and projection | 5 |
| Parity | Two projections | 6 |
| Parity with `--fuse-pairs` | One projection of two vectors | 3 |

- A program for two vectors issues 17 to 30 % more than the one for one, [on paper](../check-fused/README.md#on-paper). With `--fuse-pairs` that is what the projections of a single token cost more, and the input transform is saved. Without it there are twice as many projections.
- In a prompt the two parts of a token fill a pair, so two tokens no longer share one. That is twice as many projections as `--fuse-pairs` alone takes.
- The host turns and cuts the input of each matrix by itself, as each has signs of its own, and sends two vectors instead of one. The CPU compares both, which doubles the largest part of its work. The scalar decoder took 2,233 seconds for the three tokens above, and the first run of `trace` took 1,341.

## What a session promises

`forward` only reads the cache and writes a draft. `Cache.commit` takes a finished draft and cannot fail. So `feed`, `start` and `next` either happen as a whole or leave cache, scores and random numbers as they were, and the same call can be tried again, also with another projector. A run of 200 tokens is one step: if its last group fails, none of them is in the cache.

The host cache holds a state and three filter inputs for each recurrent layer, plus keys, values and a sparse index for each token in an attention layer. [MARK](../decode/mark.blood) saves one copy of the recurrent arrays and random state at the current position. `EDIT` or `EDITPUSH` can reuse that prefix repeatedly. A successful edit increments `cache.clears` even if the length stays the same. A failed edit leaves the old suffix and the mark intact. A clear or successful restart discards the mark.

## Checks

    ./check.sh                  2 to 7 minutes. OUT=DIR keeps the program as DIR/fitq-decode
    ./check.sh --mutants        plants one mistake at a time in parity.blood and sees that a test notices, 2 to 8 minutes
    ./compat.sh CONFIG INDEX    `compat` at the published size, about 5 minutes and 3 GB of disk
    ./parity.sh CONFIG INDEX    `parity` at the published size, about 45 minutes and 3 GB of disk

check.sh copies the sources to a private folder and runs types, lint, the Blood tests, a release build, [check.py](check.py), libm.py, check_compat.py and [check_parity.py](check_parity.py) in the box, without network. check.py compares three programs on the same files:

1. `decode`.
2. The CPU side of the K80 engine. [reference](reference) has its six files as they are. [reference.py](reference.py) lists every size that it changes for the small model, and nothing else is changed.
3. [oracle.py](oracle.py), in double precision and without a common line. It expands each matrix to plain numbers by the definition of FITQ 2.0 and never rotates an input. Two references, because the first one shares the order of its operations with `decode`, which was written after it.

check_compat.py compares `compat` with the second program and accepts only the same bytes, for up to 80 tokens and all nine formats. Each of ten single roundings changed on purpose makes it fail. One of them, the order of the FP64 factors of a projection, shows only for rare numbers. A search over 6.4 billion products found one, and the last model of the check is made around it.

check_parity.py takes the models of check_compat.py. `parity` has to give the bytes that the instructions of the kernels give, for one vector a launch and for two. It has to be nearer to the second program than `trace` is.

[published.py](published.py) makes one comparison at the size of the published model, with its config and index and random weights that share a pool. The K80 engine is unchanged there. It needs 2.5 GB of disk and is not part of check.sh. [compat.py](compat.py) and [parity.py](parity.py) make the same comparison for `compat` and `parity`, with the model, the comparison and the limit of published.py.

[The earlier eight-token check](../review.log) measured a maximum relative L2 error under 0.000007 against both references. The [integrated worker check](../release.log) compares the four-layer fixture with the scalar decoder and the dense oracle.

**In the arithmetic of the original engine the 40-layer synthetic comparison passes the original limit.** For the feeds `5,262143` and `1000`, `compat` and the unchanged C++ engine wrote the same 33,812,480 bytes, so both score vectors and all 88 cache arrays are at distance 0. The model, the C++ trace and published.py with its limit have the digests of the failed comparison below. [compat.log](compat.log) has the run. The weights are random and the kernels do not compute this way, so this is a result about the rest of the decoder.

**With each projection in two launches it passes the original limit as well**, see [parity](#parity). That is a result about the kernels' own instructions, on a CPU that interprets them and with random weights.

**With one launch for each projection the 40-layer synthetic comparison fails the original limit.** The two feeds were `5,262143` and `1000`. `trace` and the C++ engine ranked the same 20 tokens in the same order after both feeds. The winners were 224719 and 38729. The score vectors and 27 of the 88 cache arrays missed the relative L2 limit of 0.0001. The first cache failure was the recurrent state at layer 23, counting from zero.

The [measured traces](published.log) compare Blood against four C++ builds. Each row after the first adds one change to the previous row.

| C++ arithmetic | Score error after feed 1 | Score error after feed 2 | Largest state error | Arrays outside limit |
|---|---:|---:|---:|---:|
| Original engine, acceptance reference | 0.000199637 | 0.000206094 | 0.000247935 | 29 of 90 |
| Use the kernels' projection order | 0.000226491 | 0.000206423 | 0.000254858 | 30 of 90 |
| Match explicit host multiply-adds and disable implicit fusion | 0.000224410 | 0.000229494 | 0.000279807 | 33 of 90 |
| Use Blood's FP32 `exp`, `log1p` and `tanh` | 0 | 0 | 0 | 0 of 90 |

The last build reproduces all 33,812,480 bytes. It computes the projections, routes, state and scores in C++ and shares three scalar functions with Blood. This explains the discrepancy on this fixture. It cannot establish independent agreement with the original engine, and it has no role in acceptance.

A separate layer 0 check starts with the third row's arithmetic. All 50,688 filter words already agree. Of 196,608 recurrent state words, 78,992 differ. Using Blood's `exp` for sigmoid alone leaves 44,043 differences, and using it for decay alone leaves 58,630. Changing both removes every difference there. This isolates the first layer only.

A separate run with just `5,262143` measured 0.00024, also with the same ordered top 20. The fixture draws embedding rows in sorted token order. Omitting token 1000 changes the row drawn for 262143, so the first group alone is a different test.

[published.py](published.py) saves the traces and checks every layer before reporting a failure. The `--order` option adds the [projection control](order.py). The `--host` option includes that control and both [host controls](host.py). It needs the Blood compiler. In a private copy with an empty output directory, run

    python3 -IB check-decode/published.py --host ./fitq-decode config.json layout.txt out 5,262143 1000

The command exits unsuccessfully when the original engine misses the limit, even if the last control matches exactly. No diagnostic library is linked into the worker.

The [control experiment](order.log) runs the same C++ decoder twice using the same synthetic files. Changing projection arithmetic alone produces score errors of 0.000172 and 0.00016. The first cached array to exceed 0.0001 is the state of layer 25. Each of the nine projection formats matched the simulated instructions byte for byte when run with the adjusted arithmetic. This explains why the original comparison can fail even if every projection follows the submitted program. It does not establish full-model numerical parity.

## Limits

- **Real weights are untested.** The published index fits the plan, and that is all that is known about the published files.
- The first three-token run at the published shapes took 1,341 seconds for the Blood scalar path and 55 seconds for the C++ CPU reference. Neither time measures GPU throughput.
- Attention that picks among more than `dsa_topk` positions was compared with 6 of up to 80, not with 2048.
- The window is 17,920 tokens, like that of the K80 engine. A larger `max_position_embeddings` does not extend it.
- The CLI accepts token IDs for one session at a time. The [HTTP adapter](../../serve/README.md) handles tokenization. LoRA and speculative decoding are outside this implementation.
- FP32 differences grow over the layers. Closely spaced scores can change the selected token, expert or position even when aggregate error is small.
- A config with another activation, router bias, filter length, shared expert count or a lower bound of the decay is refused.
