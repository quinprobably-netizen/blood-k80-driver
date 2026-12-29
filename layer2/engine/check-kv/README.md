# Attention rows that stay on the card

Token 2,000 of a text adds one row of keys and one of values to each attention layer, 2,048 bytes. Without tables the worker sends all 2,000 rows again for each of the 16 heads. Over the 8 attention layers of the published model that is 524,288,000 bytes, and all of them are read back. [kv.blood](../worker/kv.blood) keeps the rows in a buffer of die 0, so for this token the host sends 16,384 bytes. The launches read the other rows where they already are.

**This is off by default, and no card has run it.** The byte counts are calculated from the sizes in the published configuration. Nothing here was timed.

## Use

Pass `--video-kv` to the [worker](../README.md#model-options) to keep the full context on die 0. The corresponding calls for a chosen number of rows are

    let n = Native.open(w, dual, Video { weights, kv: kept_bytes(c, rows) })?
    keep_rows(mut n, c, rows, .Visible)?

`rows` is how many positions the tables have room for. `.Visible` is memory of the card that the CPU can reach. With `.System` the tables are in the computer's memory and `Native.new(w, dual)` is enough. Call `keep_rows` once, before the first stage. If it fails, the board is lost, so ask `kept_bytes` first. `kept_rows(c, bytes)` is the way back: how many positions fit into so many bytes. Neither needs a device.

| Positions | Tables on die 0 | Rows sent for one token without tables | With tables |
|---:|---:|---:|---:|
| 2,048 | 33,554,432 | 536,870,912 | 16,384 |
| 8,192 | 167,772,160 | 805,306,368 | 20,480 |
| 17,920 | 367,001,600 | 1,124,073,472 | 20,480 |

All tables are in one buffer, each on 128 KiB. Two more buffers of 2,101,248 bytes, always in system memory, take the rows that sparse attention picks. Die 1 gets nothing. The host keeps a copy of what the card has, so it needs as many bytes again as there are rows in use.

## The rules

1. **The decoder keeps the history.** With every question it hands over all rows that count and the name of their table ([`Projector.recall`](../decode/projector.blood)). A provider without tables answers it like any other math.
2. **Rows that are equal stay, the others are sent.** The worker compares the rows with its copy, word by word. From the first difference on it writes them, reads them back and compares.
3. **One launch goes over the whole table**, however long. Without tables Dot, Mix and Gather are cut into pieces of 262,144 words.
4. **A Gather leaves the picked rows where the heads read them.** They aren't sent again. All layers share these two buffers.
5. **No answer counts unless the CPU gets the same words** from the decoder's rows. That is the check of all other math as well. A row that is old, damaged or in the wrong place shows there, and the step ends without output.
6. **The first trouble ends everything**, as for every other launch: both banks are poisoned, and nothing is asked of the card any more.
7. **A text longer than the tables is sent as before**, for as long as it is.

## Why nobody tells the worker that the text has changed

The cache counts how often it was cleared, and a counter is cheaper than comparing rows. It would also be wrong in cases that happen here. `Session.start` computes the new text on an empty cache of its own while the old one is still there. If that fails, the old text goes on, with the new rows on the card. Copies of a session have the same counts and different rows. A step that is given up leaves rows on the card that no session has.

Each of these would need a signal at the right moment, and a forgotten one gives an old row. Comparing needs none. It reads the rows once on the CPU, and the check of every answer already does more than that. Reconsider if that check is ever dropped.

## Check

From the project root:

    bash layer2/engine/check-kv/check.sh
            bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-kv/check.sh --card'

[check.sh](check.sh) works in a private copy inside [box.sh](../../../box.sh), without a network or a device. `--visible` in front puts the tables of any of these runs in memory of the card. That needs an [executor](../execute/run.blood) that takes A of a decoder launch from there.

- **Tests.** [kv_tests.blood](../worker/kv_tests.blood) runs the worker on [a card in the same process](../worker/kv_card_tests.blood) that computes from the bytes in its buffers and writes down every store and launch. The tests cover which rows are sent for 400 random changes of two texts, picked rows, layers that share the picked tables, more rows than there is room for, the published sizes, and a failure at every single call of a token. [recall_tests.blood](../decode/recall_tests.blood) covers what the decoder asks for and that a wrong answer changes nothing in a session.
- **Edit.** `--edit` runs the [checkpoint test](../check-decode/NEURALSPLICE.md#checking-both-dies) with weights on both simulated dies, KV on die 0 and the copy engine. It sends `MARK`, `EDIT` and `EDITPUSH` through the same operation handler as the server. Both replacement prompts have the same length as the original. The host reference starts over on each edit. It needs no `--visible` switch.
- **Card.** `--card` builds the real worker with `drm_worker.c` and lets the [simulated card](../simulator/README.md) run the kernels' machine code. [probe.blood](probe.blood) is a command that exists only in that build. It goes through scripts such as `feed:1,2 clear start:3 swap drop:5:8`, and all output is compared with the scalar decoder. It also turns bits in old rows after a launch. With tables the next token fails on them, and without tables they are written over, which shows that the launches read rows that nobody has sent again.
- **Planted mistakes.** `--mutants` puts one mistake at a time into the code and expects a test to fail.

[release.log](release.log) records both standalone and integrated runs. Its 17 source hashes apply to the standalone tree at `40d4826`. The integrated `--visible --card` check uses the simulator's own table limits. The independent rerun with the worker options enabled in the build matched all 140 scripts and withheld output on 53 injected faults and 189 refused calls. The `--visible --mutants` check caught all 21 planted mistakes.

## Limits

- **Whether the CPU can reach the memory of a K80 through nouveau is open.** The simulator lets it. The [copy engine option](../README.md#model-options) avoids mapping the tables for CPU access. Availability of the copy class on a real channel is also open.
- **Whether a card reads new bytes at an address that it has read before is open**, as for all reused buffers of the worker. The simulator has no caches. Rule 5 is there for this.
- **The picked rows are in system memory**, because the CPU reads all of them for rule 5, and reading memory of the card is slow. So in sparse attention each head reads its 2,097,152 bytes over the bus, for the Dot and again for the Mix.
- **The CPU still computes every answer itself.** While that is on, it probably decides the speed.
- At 17,919 and 17,920 rows the probe checks one layer. Each size runs two Dot launches, two Gathers and one Mix. Only this simulated probe gets a 300-second deadline per call. The worker keeps its 30-second limit.
- Tables are only on die 0, where all math between the projections runs.
- Nothing is given back before the board closes. Another size needs a new process.
