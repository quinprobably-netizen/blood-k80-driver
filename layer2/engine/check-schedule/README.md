# Two dies at once

[scheduler.blood](../worker/scheduler.blood) runs the projections of one stage on both dies of the K80 at the same time. While a launch runs, the next one for that die is already written into a second workspace. [native.blood](../worker/native.blood) places the weights and compares every row with the CPU.

**Everything here was tested offline.** No card has run this, and no speed is claimed.

## One matrix with 384 rows

Die 0 holds rows 0 to 127 and die 1 the other 256. The host writes x for die 0, submits, and does the same for die 1. Then it looks at both in turn. If die 1 finishes first, its 256 rows go to places 128 to 383 of the answer at once. The host compares them in pieces of 128 rows while die 0 still computes. The caller gets nothing before all 384 are compared.

If a call on die 1 fails in the meantime, that is the last call to either die. Die 0 finishes its launch in memory that is never freed, and nobody reads the result.

## The rules

1. **One EXEC per die**, the empty ones that ask for the channel's health included. `execute` submits only after the kernel has said idle.
2. **Two workspaces per die.** x, y, scratch, code, bank, descriptor, commands and fences exist twice. The stack and the weights are shared. The host never writes into a workspace whose launch runs.
3. **All weights of a stage are loaded before its first EXEC**, so no `VM_BIND` runs beside work.
4. **Each die goes through its slabs in the order of the calls, at its own pace.** An answer carries its call and first row, so the order of arrival doesn't matter.
5. **An x that lies in a workspace already is not sent again** within a stage. A new stage starts without that knowledge.
6. **The first trouble ends everything**: a refused call, a fault, a wrong fence, a wrong row. `Native.stage` poisons both banks and keeps the reason. Every later stage fails with `Lost` before it makes a call.
7. **Two calls for one matrix share a launch** once somebody has asked for it, see below.
8. **A stage of turned inputs goes to the projection kernel alone.** The CPU compares it with the same words that were sent.

`diagnose` still runs one launch after the other with one workspace. `Die.project` is the same launch from start to end, and the die is idle when it returns.

## Two tokens in one launch

Two tokens of a prompt both need the matrix k_proj in the same stage, each with its own x. Without pairs that takes two launch pairs on each die. After `Native.fuse_pairs` it takes one: x holds both inputs, one behind the other, and y comes back with both answers. The first goes to the first call and the second to the second, and the CPU compares every row of each.

This is off until somebody asks for it, after any constructor of `Native` or between two stages:

    let n = Native.new(w, true)?
    n.fuse_pairs(w)?

- **Partners.** A call goes with the next one for the same matrix, wherever that is in the stage. The last of an odd number goes alone, in a launch for one. So `n` calls for a matrix take `n / 2` launch pairs, rounded up, on each die that has a part of it. A board that nobody asked makes the calls that it always made.
- **Only a prompt gains.** Tokens share a launch if they go through a layer together, which is up to 64 of a prompt. A single token never needs a matrix twice in a stage. Generating one token after the other takes as many launches as before.
- **Room.** [pairs.blood](../worker/pairs.blood) gives both workspaces of each die a larger x, y or scratch where two vectors don't fit. For the published shapes on two dies x grows from 49,152 to 98,304 bytes and the scratch from 53,248 to 102,400. y is large enough as it is, because no die has more than 131,072 rows of a matrix. That makes 401,408 bytes more for each die. The smaller buffers stay until the end, as the bank gives nothing back before. All of this is calculated and not measured.
- **Trouble** ends a pair like any other launch. If one of the two vectors is wrong, neither answer comes out, and nor does any other of the stage.

## Inputs that the host has turned

`--parity` runs each projection on two parts of its input, high and low, and the host adds the answers up. Cutting needs the turned input, so the host turns it and the input kernel has nothing to do. [parity.blood](../decode/parity.blood) makes such a stage and calls `Projector.turned`. Here it takes the way of any other: placed on both dies, written ahead, compared row by row, and lost as a whole at the first trouble.

- What was x lies in the scratch instead, 128 words more for each vector. `Native.turned` refuses a stage with a wrong length or a number that isn't finite before its first call.
- **Both parts are two calls for one matrix**, so `--fuse-pairs` puts them into one launch, for a single token too. Then a projection takes one launch on each die, and without pairs two. A whole stage takes an input launch and a projection.
- The CPU compares both parts, which is twice the work of the comparison for a stage without parity.

## Why not a thread for each die

All device calls go through one C thread in [drm_worker.c](../../drm_ffi/drm_worker.c), behind the lock `callers`. That is what makes a hung call survivable. Two Blood threads would wait in line there, and each would need its own answer to what happens when the other one fails.

EXEC only queues work and returns. The time goes by on the card, so one thread that submits twice and then polls has the same overlap, and "no call after the first failure" follows from its order.

What threads would add is CPU time: a second one could compare rows while the first submits. Reconsider if measurements on the spare show a die idle while the host compares. Then move only `check_group` to another thread and leave all device calls where they are.

## Check

From the project root:

    bash layer2/engine/check-schedule/check.sh
            bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-schedule/check.sh --clock'
            bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-schedule/check.sh --mutants'

[check.sh](check.sh) works in a private copy inside [box.sh](../../../box.sh), without a network or a device.

- **Tests.** [scheduler_tests.blood](../worker/scheduler_tests.blood) runs the real scheduler, executor, bank and planner against [two dies with one clock](../worker/scheduler_card_tests.blood) in the same process. That card refuses a second EXEC on a busy die, a store into a buffer of a running launch, a `VM_BIND` or close beside work, and a fence number used twice. The tests cover the order of answers with either die faster, overlap against a serial run, and a failure at every single call of a stage in three ways: refused, no answer, and accepted without effect.
- **Clock.** `--clock` builds the worker with `drm_worker.c` and [fake_drm.c](../../drm_ffi/fake_drm.c), wrapped by [clock_card.c](clock_card.c). The overlap test gives each launch 20 ms and records when it began and ended. The control holds the same scheduler to one die at a time. The test also refuses each call of one matrix from the first EXEC on, one per run, lets a few hang, and counts the calls that follow.
- **Paired prompts.** Both workers use `--video-weights` with no artificial delay. Adding `--fuse-pairs` changed simulated launch counts from 282 to 192 for two tokens, 420 to 330 for three and 696 to 504 for five. A single token still took 144 launches. Each pair saved exactly one launch. The check compares every input and projection vector on its assigned die, preserving duplicate results, and compares the full trace against the scalar decoder. For two tokens that covers 200 vectors and a 133,888-byte trace. Across 12 failures on the two dies, a missing or corrupted second vector or a lost channel must leave the trace empty.
- **Pairs.** [pairs_tests.blood](../worker/pairs_tests.blood) runs the programs for two on the same two dies, where each program is known by its code and computes both vectors with the CPU reference. The tests count launches and writes, spoil the second vector alone (missing, not finite, finite and wrong, too long), fail every single call of a stage with a pair in it, and put a prompt through all layers. The dies have different numbers for their channels and buffers there, so a mix-up stops the test.
- **Turned inputs.** [turned_tests.blood](../worker/turned_tests.blood) compares turned stages in every format with whole ones, alone and in pairs, whichever die is faster. It fails every single call of a turned stage, spoils either vector of a pair, and puts a model in parity through both dies: the trace has the bytes of the scalar decoder, and with pairs no part is left alone.
- **Planted mistakes.** `--mutants` puts one mistake at a time into the worker and expects a test to fail. The tests caught all 36 on 29 December 2026, seven of them in the way of turned inputs.

[release.log](release.log) records the earlier standalone run.

## Limits

- **The durations are made up.** The clock shows that launches overlap and what the host does meanwhile. It can't show how much faster a token gets.
- **Comparing every row costs the CPU as much arithmetic as computing the projections itself.** While that check is on, the host probably decides the speed and not the card. The check stays until the spare has shown that reused addresses are read fresh.
- **No card has run a program for two.** The tests count launches. A launch for two computes twice as much, and here it takes as long as one for one, so they can't say how much faster a prompt gets. The CPU still compares each vector by itself.
- **A matrix of 128 rows runs on die 0 alone.** Most matrices of the test model are that small, so its overlap says nothing about the full model. Calls are not moved between dies, because the weights would have to move with them.
- **The first use of a matrix doesn't overlap.** Its weights load while both dies are idle.
- **After a failure the other die's launch is not waited for.** The process has to end. nouveau then takes the channel down.
- **If a buffer can't be given back when everything is over**, `Bank.close` still tries the others of that die, and the other die is left as it is. No launch is under way then.
- **With a lease below 100 percent the host waits inside EXEC** while a die rests, because the [guard](../lease/README.md) runs on the one C thread. It keeps watching the other die, but that die's next EXEC and the comparing wait too. Comparing between two looks can also make a launch seem longer, and with it the rest that follows. The guard was not part of `--clock`.
- The second workspace takes about 1.4 MB per die for the sizes in the full index. That is calculated and not measured.
