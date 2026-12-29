# resident, the memory of one die

[bank.blood](../resident/bank.blood) owns GEM buffers and GPU addresses on one open `queue.Nouveau`. Weights are uploaded once, in parts of at most 1 MiB, read back, and stay mapped from launch to launch. Weights of the same role and size share blocks of up to 16 MiB in system memory or 32 MiB on the card. Larger weights get a block of their own. The comments in bank.blood are the reference for each function. This file says who does what, and in which order.

**No K80 has run any of this.** The checks use simulated kernels, in the same process and behind the real worker thread.

## Order of use

One `Bank` for each die, on a file and channel that the caller opened, checked and started.

    let bank = resident.Bank.new(d, budget, generation)

    let x = bank.allocate(4 * inputs, .System)?       // written by the caller before every launch, with d.write
    let y = bank.allocate(4 * rows + 512, .System)?   // written by the card

    let scales = bank.allocate(data.len(), .System)?  // small weights, all at once
    bank.upload(scales, data)?

    let load = bank.begin(total, .System)?            // large weights, in parts of any length
    for part in parts { bank.append(load, part)? }
    let streams = bank.commit(load)?                  // the first time that the caller sees an address

    for w in model { bank.expect_weight(w.role, w.bytes)? }   // weights that share blocks: first say what may come
    let load = bank.begin_weight(0, total)?                   // then load them in any order, or never
    for part in parts { bank.append(load, part)? }
    let streams = bank.commit(load)?

    for each launch {
        bank.ready([streams, scales])?
        d.write(x.buffer, 0, input)
        // submit, wait for the fence, check health, read y
    }

    bank.close()?
    d.close()?

## Memory of the card

Nothing goes there unless the caller asks. This puts the streams on the card, leaves their tables in system memory, and makes sure that a cache still fits:

    let bank = resident.Bank.with_limits(d, resident.Limits { system, video }, generation)
    bank.start_copies()?                                           // only if the card is to copy, see below
    bank.place_role(0, .Visible)?
    for w in model { bank.expect_weight(w.role, w.bytes)? }
    bank.admit(resident.Limits { system: later, video: cache })?   // all of it fits, or nothing is taken
    let load = bank.begin_weight(0, total)?                        // from here on as above

    let table = bank.allocate(cache, .Visible)?                    // for launches and for the caller
    bank.write(table, from, rows)?                                 // and reads them back
    let seen = bank.read(table, from, bytes)?

`Visible` is memory of the card that the bank can fill. `Video` is for what only the card uses, such as a stack, and the bank refuses to fill it. The worker does all this in `Native.open` ([native.blood](../worker/native.blood)) for its [options](../README.md#model-options), and `start_copies` for `--copy-engine`. `Native.new` asks for none of it and works as before.

There are two ways into that memory. The caller picks one, and the bank never changes to the other by itself.

| | The CPU, by default | The copy engine, after `start_copies` |
|---|---|---|
| How | It maps each buffer through BAR1, stores and loads | Each transfer is a job on the channel of the launches, through one buffer of 2,101,248 bytes in system memory |
| Needs | A BAR1 that holds the largest buffer and 16 MiB more | A channel that accepts class 0xa0b5 |
| Without that | `Aperture`, and nothing is taken | `Kernel(Class, ..)`, before any copy is sent. The bank has ended |
| Our use of BAR1 | Every buffer in `Visible` | None, and the bank does not ask for its size. nouveau still keeps a small fence buffer there (`nv84_fence.c`) |
| After an error | The memory can go back | It stays once a copy was sent |

### One copy job

It takes at most 1 MiB there, back, or both.

1. Wait until the kernel has no work left for the buffer of the copies. nouveau adds every launch and every job on the channel to it, so nothing that was sent before is still running.
2. Store the commands, the data, and in the place of the answer bytes that differ from it, all in one call. Read the commands back. If they are not the ones that were stored, nothing is sent.
3. Push, and wait until the kernel calls the channel idle.
4. Wait for the number that the copy engine writes behind the last copy.
5. Load the answer. If any 16 bytes are still those of step 2, that part never arrived.

**It takes the number and the bytes.** The kernel's own fence comes from the channel, and nothing in nouveau says that the channel waits for the copy engine (`nvc0_fence.c`). The number comes from the engine itself. It also comes behind a copy that the engine refused, because nouveau only logs that (`gk104_ce_intr_launcherr`). Only the bytes show that something was copied.

**Nobody knows yet whether the graphics channel of a K80 reaches a copy engine.** nouveau accepts the class only if an engine on the channel's runlist knows it (`nvkm_uchan_sclass`), and it learns from the card which engines those are (`gk104_fifo_runl_ctor`). [Our kernel patch](../../nouveau-gk210/gk210-bringup.patch) registers three copy engines. That proves nothing about this channel.

The command words are those of NVIDIA's last driver for this card, 470.256.02. [copy.sh](../../submission/reference/copy.sh) runs its source against ours, and none of that source is kept here. The flags are those of its `test_non_pipelined`: no wait and no flush behind a copy, then one flush together with the number. Its normal path puts a wait for idle and a barrier of the channel behind each copy. Ours has neither.

## Rules for the caller

1. **All memory in the file comes from the bank**, also x, y, code, stacks and the KV cache. The bank starts at 4 GiB and does not know what somebody else maps in the same address space. A second allocator, `queue.Session` included, could overlap it.
2. **Call `ready` before each launch, with every weight that it reads.** It fails if one is not sealed, belongs to another bank, or the bank has ended. It makes no kernel call.
3. **Buffers from `allocate` are the caller's to write**, but only while no launch uses them. The bank does not look at them. `upload` is for weights: it seals the buffer, and a second one is refused. Never use it for x.
4. **Call `poison` on any doubt about a launch**: a fault, a late fence, a failed call to `d`, a `health` that is not good. The kernel also calls a channel idle that it has killed, so idle proves nothing after that. A poisoned bank keeps all its memory.
5. **Call `close` after the last launch and the last good `health`**, then close the channel. If `close` fails, leave channel and file open and end the process. Linux gives the memory back then.
6. **After an error with `Silent`, make no kernel call at all**, for the other die neither. The bank makes none itself.
7. `budget` counts the sizes that the kernel answered, for both memories together. `with_limits` has a limit for each. `generation` has at most 32 bits and has to differ between all banks and sessions on one `submission.Host`.
8. **Announce every weight that may be loaded** with `expect_weight`, before the first `begin_weight` and with the same role and length. Roles 0 to 4 are streams, row scales, input signs, output signs and mask. Without that, blocks grow with what is there, and the whole model does not fit.
9. **Never give a pooled mapping to the driver.** `at` and `buffer.bytes` are the weight's own, but handle, window and name are those of the block. `d.read`, `d.write`, `d.map`, `d.unmap` and `d.discard` count from the start of the block and would hit another weight. `d.idle` is fine, and answers for the whole block. To look at a weight again, use `verify`.
10. **First `place_role`, then `expect_weight`, then `admit`, then `begin_weight`.** `TooLate` is the answer to `place_role` after a weight of that role, and to `admit` after the first load or a second time. A weight that is announced after `admit` gets only what is left. `admit` takes the blocks on the card at once, the largest first, because each has to be one piece there. Without it, blocks come with their weights and nobody keeps room for the rest. `later` is checked and not set aside: allocate that much afterwards and no more.
11. **Call `start_copies` before the first buffer** and before `admit`, or it says `TooLate`. Nothing may have been pushed on the channel by then either, and the bank cannot see that. A die that has nothing in `Visible` needs no copies. In the worker that is die 1 with `--video-kv` alone.
12. **The caller has to know how much of the card is free.** Ask `d.video()` before the bank has any of it, and stay below: page tables and channels are in none of its numbers. The worker leaves 64 MiB alone.
13. **`write` and `read` are for buffers from `allocate`**, in `System` and `Visible`. They wait until the kernel has no work for the buffer. `write` reads back what it wrote and compares. `read` has nothing to compare with.

Weights live as long as the process has the file open. A new process loads them again.

## What the errors mean

| Error | The bank afterwards |
|---|---|
| `Size`, `Budget`, `NoAddresses`, `NoNames`, `Role`, `NoWindow`, `Aperture`, `TooLate`, `Foreign`, `WrongState`, `TooLong`, `Unfinished`, `Commands` | As before the call. A load can go on after `TooLong` or `Unfinished` |
| `Mismatch` or a kernel error before submitting a copy, except `Silent` | `Failed`. Only `close` still works, and it gives the memory back |
| A failed copy submission or completion, including `NotDone`, `NotCopied` or a mismatch in the returned data | `Kept`. The device may still be writing. Retire the worker |
| `Busy`, `Kernel(_, Silent)`, any failure while giving back | `Kept`. Nothing works any more |
| `Ended(why)` | It had already ended |

The first row has one exception. If the kernel makes a block on the card larger than it should, `admit` can end in `Budget` or `Aperture` halfway. What it has taken by then stays until `close`.

An interrupted load needs no cleaning up. It has no address that the caller knows, `ready` cannot be asked about it, and `close` gives its memory back.

## Choices

- **One read of the whole buffer after the last write**, not one after each part. A part that lands on an earlier one shows only then. It costs one more pass over the weights when they are loaded, and none between launches. `verify` repeats it on demand.
- **SHA-256 of what was sent against what came back**, so the host needs neither the image nor a second copy. In a release build on the desktop it takes 144 ms for 302 MB. BLAKE3 takes 71 ms and XXH64 15 ms, if loading ever gets too slow.
- **Addresses are never used twice**, and at least 128 KiB behind each buffer stay unmapped. The space up to `queue.KERNEL_AT` is 956 GiB, so this costs nothing in one process.
- **1 MiB at a time.** A kernel call may take 30 seconds. 1 MiB still arrives at 35 KB/s, should the read window of the card be that slow.
- Zeros fill a sealed buffer to its real end, because the card may read ahead. A pooled weight is filled to the end of its last page.
- **One block holds one role and one size.** `execute.run` refuses two slots with the same buffer, so the weights of one launch must never share one. That holds here without a look at the launch, and `execute` keeps its rule. With one size in a block no hole can arise, and the address alone says which weight it is, so `ready` searches nothing.
- **A block is never larger than what is still announced.** So all blocks together never take more than each weight in a buffer of its own would, in any order of loading. The alternative needs no announcement: blocks that double up to a limit, which is what `begin_weight` does without one. By calculation for the real index, that wastes 7.0 MB on each die with a limit of 2 MiB and 122.5 MB with 16 MiB. Die 0 has [7.6 MB to spare](../footprint.log). For weights whose index is not known beforehand, a limit of 2 MiB would be the better choice.
- **16 MiB for a block** gives 722 buffers for the weights of the whole index, 32 MiB would give 368. With the streams on the card it is 385. Whether that is worth it depends on the time that a submission takes for each buffer, and nobody has measured that. If only part of a model is loaded, each size may hold up to 16 MiB that nothing uses yet.
- **The bank counts the card's memory, because nouveau does not refuse.** If somebody asks for more than there is, it moves other buffers to system memory and says nothing. So the limit has to be ours. It is no promise either: `Visible` says where a buffer was asked for, not where it is now.
- **`Visible` is a place of its own**, asked for with MAPPABLE. On a Kepler, nouveau passes over that flag and would map `Video` for the CPU as well. The simulated kernels do not, so a CPU that touches a stack shows here.
- **The CPU reaches a whole buffer on the card or none of it.** At the first touch nouveau maps all of it into BAR1, however little is copied (`gf100_mem_map`). So the bank asks for the size of BAR1 before it takes the first such buffer, and refuses what is larger than that less 16 MiB. The driver itself keeps 2 MiB there for channels and 64 KiB for fences, and the rest is margin. All buffers together may be larger than BAR1, because nouveau takes others out of it to make room.
- **Blocks on the card have up to 32 MiB and end on whole 128 KiB pages**, because nouveau rounds whatever has 128 KiB or more up to them. By calculation for the published index, a buffer for each stream would lose 1,506,377,728 bytes on each die, and blocks that end anywhere 13,467,648. These lose 229,376, in 349 buffers. With 16 MiB it would be 1,015,808 in 693.
- **Streams on the card, their tables beside it.** That is the worker's choice. All weights of a die and a cache of 367,001,600 bytes do not fit into 11 GiB, and the tables are 4% of the weights. They have a limit of 512 MiB, of which 8 MiB stay free for math buffers, the second vector of fused launches and rows picked from a cache.
- **Copies share the channel of the launches**, one job at a time. nouveau itself prefers a channel of its own for them. That would need a second channel on each die, and an order between the two.
- **After a copy that went wrong, the memory stays.** An engine that did not do what it was told may have written somewhere else, or may still do so.

## Checks

From the project root:

    bash layer2/engine/check-resident/check.sh --release
    bash layer2/engine/check-resident/check.sh --mutants

The [published index and video checks](../README.md#offline-reproduction) use the same sandbox.

| | |
|---|---|
| [Unit tests](../resident/bank_tests.blood), against `queue.Mock` | Sizes, addresses and gaps. Budget, overflow and the last address, before the kernel hears of it. An answer of 2^64 - 4096 bytes, which must not be added to anything. Uploads in one piece and in parts. Interrupted and altered loads. A fault in each of 24 calls, eight kinds each. Work still under way. Three simulated launches of `offset` over the same sealed weights, with a new x each time, in each memory and with copies |
| [Tests of the blocks](../resident/pool_tests.blood), against `queue.Mock` | Addresses, contents and the rules of `execute.run` for the slots of a launch. Six orders of loading with not one page to spare. Mappings that are not exactly one weight: the block, two weights, half of one, a place that nobody has. Loads side by side in one block, one of them given up. Budgets smaller than a block, blocks that the kernel makes larger. Changed bytes in a weight and in its neighbours. A fault in each of 21 calls, eight kinds each. A block that a job still uses. The three simulated launches again, with weights from the middle of a block |
| [Tests of the card's memory](../resident/video_tests.blood), against `queue.Mock` | Both limits to the byte. What the CPU may fill and what not. A table that is written again and again, one between simulated launches, one that lost a write. Weights on the card with not one page to spare, and admission with one byte too few. Every step in the wrong order. No aperture, one a byte too small, one too small only for the size that the kernel answered. For 599 sizes, what blocks lose. A fault in each of 39 calls, eight kinds each |
| [Tests of the copies](../resident/copy_tests.blood), against `queue.Mock` with a card that shows the CPU nothing | Each way to load a weight. A table that is written and read at odd places and across the edge of a chunk. Copies and launches that wait for each other. Each copy refused once. An old answer in place of a new one. A number that is missing, old or nobody's. Commands that were not stored. The class refused, and granted by a channel that then does nothing. Room for the staging buffer to the byte. A fault in each call, eight kinds each. Two dies, one of which ends |
| [Stream](stream), 36 cases of up to 301,989,889 bytes | A kernel that stores nothing and derives each byte from its place, so it notices a wrong one. Both memories, the card's with mappings and with copies, across a multiple of 4 GiB. Flipped bytes at the first, last and padding place, a lost write, one that wraps onto an earlier part, a hang, a buffer larger than asked for, a page too little budget, an aperture that is just large enough and one a page smaller, a byte too few or too many, a load given up, a copy that brings nothing back, one that never reports. The process may have 256 MiB of address space, less than the stream. Its [copy engine](copier/copier.blood) reads the commands by NVIDIA's header and shares no code with the one in `submission` |
| [Worker](worker), two banks at once | The real `LinuxKernel` and `drm_worker.c` with `fake_drm.c` for the system calls, once with mappings and once with copies on cards that show the CPU nothing. Weights in both memories and a table on the card that grows. 1 MiB and 7 bytes written at offset 4,095 of another, with a look at the bytes on either side. Each call fails with EINTR, EIO, ENOMEM and EBUSY, and each hangs once. Each copy is refused once. Memory may stay only where opening, giving back or a copy failed, and the other die has to finish |
| [Index](index), a whole model | The real bank against a kernel that keeps 16 bytes for each page. It notices a page that is stored twice, in the wrong place or not at all. A small model in each check, the real index with `--index`. All in system memory, or the streams on the card with mappings or copies. With one page less of any of it, nothing may be taken |
| `--mutants` | One mistake at a time planted in `bank.blood`. The unit tests have to notice |
| [check-video](../check-video/check.py) | The whole worker over `fake_drm.c` and the simulated card, with its streams or only room for a cache on the card, with mappings and with copies. The bytes of the scalar decoder. With copies, the graphics engines hear the same commands, descriptors and banks as without. How much of the card and of the aperture is enough, to the byte. Each call of a matrix refused once, and each hangs once. The class refused on either die, each copy of a matrix refused once. `--mutants` plants mistakes in the worker's part |

Last full run, 28 December 2026, Blood 0.0.19:

- 50 of 50 unit tests.
- 36 of 36 stream cases. The most memory that any of them ever had was 10,532 KiB, against 1,932 KiB for a stream of one byte.
- Worker with mappings: 430 calls without a fault and nothing left. Of 1,720 errors, 40 were a "busy" that it asked about again, 1,406 ended with all memory given back, and 274 kept something, because opening or giving back was what failed. After each of 430 hangs it made no other call.
- Worker with copies: 1,050 calls without a fault and nothing left. Of 4,200 errors, 290 were such a "busy", 1,992 ended with all memory given back, and 280 kept something, because opening or giving back was what failed. The other 1,638 kept all of one die, because a copy was under way. After each of 1,050 hangs it made no other call. Each of 68 copies was refused once: 26 showed by other bytes, 42 by an answer that never came.
- The [published index](../published) has 122,695 weight views per die. They fit in 722 system buffers in all eight loading orders. With streams on the card they use 349 video buffers totaling 11,352,276,992 bytes and 36 system buffers totaling 444,657,664 bytes. The test stored and read back all 11,796,705,280 bytes per die in each of the three layouts. A 367,001,600-byte cache on die 0 leaves 90,177,536 bytes under its video budget.
- The index test reports system memory **before** later allocations. Each die has 89,313,280 bytes left with mappings or 87,212,032 with staging. The [full worker estimate](../README.md#planning-video-memory) additionally counts 401,408 bytes per die for paired launches and 2,232,320 bytes for math plus 4,202,496 for gathered rows on die 0. With staging that leaves 80,375,808 bytes on die 0 and 86,810,624 on die 1.
- 112 of 112 planted mistakes noticed. Each test process may have 2 GiB of data, because a mistake can make the mock ask for any amount. None had more than 512 MiB.
- check-video: six builds of the worker gave the 133,888 bytes of the scalar decoder. 691 of 691 calls with mappings and 885 of 885 with copies were refused once and hung once, each without output. 12 of 12 planted mistakes noticed.

## Limits

- **Both ways into the card's memory still need testing on a spare board.** What they rest on comes from the source of Linux 7.4-rc7. For BAR1 there is a reason for doubt: Mesa's NVK maps no memory of a Kepler card for the CPU (read from its 26.2.5 binary). If BAR1 loses or changes bytes, reading back should show it. Reading through BAR1 is not cached and may well be the slowest part of loading.
- **Nothing here shows that a weight is on the card.** nouveau can move a buffer out and back between two launches. Then the launch is right and slow.
- **Each buffer on the card needs one contiguous piece of its memory** in nouveau. Expect ENOMEM although enough is free in total. For the published index the largest pieces are the cache, 367,001,600 bytes, and `lm_head`, 301,989,888.
- **nouveau answers VM_BIND with success before it has carried it out.** The bank cannot see a mapping that failed later. The card would fault at that address, so check `health` after the first launch that reads new weights.
- Neither readback path proves that a later kernel sees the new data through the card's caches. Each launch tells the card to drop its shader data cache first.
- `ready` relies on the caller to name all weights. A launch that reads something else is not noticed.
- Nobody protects sealed weights from a launch that writes into them. `verify` finds it afterwards.
- **`commit` answers for its own weight only.** A store that landed in a neighbour of the same block shows when that one is verified, not before.
- **Behind a pooled weight lies the next one, and no gap.** A launch that reads or writes too far there causes no fault, as it would at the end of a buffer of its own. The kernels' bounds and the comparison with the CPU have to catch it.
- **Blocks save buffers, not bytes.** Each weight still takes whole pages, because `execute.run` asks for them. On the real index that is 275,311,808 bytes of padding on each die.
- A bank is for one thread. It has no lock.

## Linking the worker

Blood 0.0.19 links C sources only from the folder of the program's own package. A program that provides `drm_ffi.DrmWorker` has to be in `drm_ffi`, or carry copies of `drm_worker.c` and `linux_ops.c`. [check.sh](check.sh) copies them in for the test.
