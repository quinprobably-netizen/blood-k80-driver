# The supervisor's lease inside the native worker

`fitq-run serve` gets a page from its supervisor that says how hard the card may work and that somebody is still watching. The thread that makes the device calls reads it before each one. Without a fresh lease nothing more reaches the card, and between two launches a die rests for its share of the time. Beside the page it gets the addresses of the two dies that are watched, and it works on no others.

**Everything here was tested offline.** No K80 has run under this guard. The pace is a share of time and not a measurement of power or heat. The supervisor's own readings and the board's limits stay necessary.

## One launch at pace 40

A projection keeps die 0 busy for 10 ms. The next launch on die 0 may start 15 ms after the end, because 10 / (10 + 15) is 40 percent. If the decoder computes on the host for 20 ms in between, the rest is already over and nothing waits. If it comes back after 2 ms, the EXEC waits 13 ms more inside the worker. During that time the worker reads the lease at least every 5 ms and keeps asking whether die 1 has finished.

## The lease

`NANO_GUARD_FD` names a memfd of 4096 bytes, sealed with `F_SEAL_SHRINK` and `F_SEAL_GROW`. A read-only descriptor is enough. The first eight bytes are one little-endian word: the pace in percent in the low half, `CLOCK_MONOTONIC` milliseconds modulo 2^32 in the high half. It is good if the pace is 1 to 100 and the age is below 480 ms, as in [cuda/launch.c](../../../cuda/launch.c). The seals are new. Without them the page could be cut off between a check and a read, which is SIGBUS. Pages from `guard.py` of the R470 setup have no seals and are refused.

| When | What is checked |
|---|---|
| `k80_drm_guard_start`, once, before the first open | The descriptor, the seals, the size, [the board](#the-board) and the lease. After a refusal every device call of this process is refused |
| Before every device call: open, ioctl, mmap, each copy of a store or load, munmap, close | The lease |
| At each open, after `fstat` and `DRM_IOCTL_VERSION` | That the file is open on the die whose turn it is. The lease before and after that question |
| After every job of the worker thread | The lease again. If it has ended, the result is not handed out |
| `k80_drm_guard_check`, before READY and each reply | The lease, and that no kernel call was given up |
| During a rest | The lease, at least every 5 ms |

The first bad reading is final, also if the page is good again a moment later. There is no cleanup after it: a launch may still be running, so buffers, channels and files stay as they are until the process has ended. **The supervisor has to keep the lease fresh until the worker has exited, also after QUIT.**

Both functions return 0 or an errno. In Blood a refused call is `Trouble.Refused` with the same number.

| | errno | Meaning |
|---:|---|---|
| 126 | ENOKEY | No usable `NANO_GUARD_FD`, or `check` without `start` |
| 127 | EKEYEXPIRED | 480 ms or older, or from the future |
| 128 | EKEYREVOKED | Pace 0 |
| 129 | EKEYREJECTED | Pace above 100, or not a sealed page of 4096 bytes |
| 89 | EDESTADDRREQ | No usable `NANO_GUARD_BOARD`. In a build for the simulated card: there is one |
| 18 | EXDEV | The file is open on another die than the next one of the board |
| 2 | ENOENT | The open file's card is gone, so the kernel no longer knows its number. Any other errno of `readlink` is passed on too. A name that doesn't exist also gives 2, as without a lease |
| 62 | ETIME | A rest that would take more than half of the call's time limit |
| 6 | ENXIO | No buffer that could show the end of a launch |
| 17, 24 | EEXIST, EMFILE | A die opened a second time, or a third die |
| 1 | EPERM | `GEM_PUSHBUF`, whose end nothing here could see |
| 16, 114 | EBUSY, EALREADY | `start` after a device call, or twice |
| 108 | ESHUTDOWN | A kernel call did not come back, as without a lease |

`k80_drm_quarantined` stays 0 after a bad lease. So the worker exits 1 for a lost lease and 3 only for a kernel call that did not come back.

## The board

The [service guard](../../serve/guard.py) locks each die's PCI directory before starting the native worker. It passes both open directory descriptors to the worker along with the lease page. Leave both descriptors open until the worker exits. A blanket `close_range` at startup would release the locks if the guard later died, allowing a second guard to take the same card while the first worker still had a submission pending.

The supervisor watches two dies by their PCI addresses, and the worker is given the names of two nodes. A name can lead somewhere else: `renderD129` may belong to another card after a driver was loaded again, and a symbolic link may point to the wrong die. One die would then work while another one is watched. So the worker also gets the addresses, in the order in which it opens the dies:

    NANO_GUARD_BOARD=0000:03:00.0,0000:04:00.0

Use lowercase hexadecimal, a slot from `00` through `1f` and a function from `0` through `7`. Separate the two distinct addresses with a single comma. The guard rejects a missing, empty or malformed value before opening either node.

At each open the guard takes the device number that `fstat` gave for the open file and reads the link `/sys/dev/char/MAJOR:MINOR/device`. It has to be `../../../` and the address whose turn it is, so the first file is on the first die and the second file on the second. If not, that is as final as a bad lease: the file does not count, and the process makes no other device call, not even a close.

The file itself can't say where it belongs. In the 7.4-rc7 source nouveau has no `fdinfo`, `GET_UNIQUE` is not allowed on a render node, and `GETPARAM` knows the vendor and the device but no address. The device number is as good, because the kernel gives it to no other card while the file is open.

That and the form of the link were also seen on a real 7.4-rc7 kernel, in a virtual machine with a stand-in for nouveau on its PCI devices. `fitq-run serve` ran there with the real calls. It opened the first die, asked it four questions with `GETPARAM`, did the same with the second one, and only then tried to start a die. Given a node of a third card, it was refused right after that open. With the guard from before it went on and tried to start that card. On the K80's host, `readlink /sys/dev/char/226:128/device` shows what the guard will read for `renderD128`.

What this does not cover:

- The wrong die gets an open and `DRM_IOCTL_VERSION` before it is refused. Nothing is allocated on it.
- A PCI address is a place and not a serial number.
- `/sys` is believed. Nobody checks that it is the kernel's.
- A file is checked when it is opened, so a program that opens one die is checked for one. `serve` always opens both, before it starts either.

## The pace

For each die by itself: after a launch that kept it busy for B, the next EXEC waits until the die has been idle for at least B × (100 − pace) / pace.

- B runs from just before the EXEC until a buffer that was mapped before that EXEC is first seen idle. If the caller looks late, B is too long and never too short.
- The lowest pace counts that was read since the launch was submitted. A higher one helps only from the next launch on.
- Nothing is saved up. A long idle time does not shorten a later rest.
- Every EXEC counts, also the empty ones that ask for the channel's health.
- Copies through the CPU's mappings need the lease and are not paced.

With both dies at the same pace, each one stays below its share of its own reference (63 and 66 W above idle in [k80/rest.blood](../../../k80/rest.blood)), whether their launches overlap or not. That holds as long as no kernel draws more than the reference. The reference comes from the R470 setup, where it was the fq6 output head. **Nobody has measured the kernels of our compiler yet.** Until then set the pace lower than in the R470 setup.

### Why the resting thread also polls

All device calls go through one thread, and it is also the one that waits. If it only slept, it could not see the other die finish. The end of that launch would be found after the rest, and the rest would count as work. With 10 ms launches on both dies at 30 percent the rests would be 23, 78, 181 ms and so on. So a resting die's thread asks for the other die's buffer every 0.1 ms, with `GEM_CPU_PREP` and `NOWAIT`. The question changes nothing in the kernel, and the caller gets the same answer afterwards.

That one buffer can speak for the whole die comes from the 7.4-rc7 source: `nouveau_exec.c` puts the fence of each EXEC, with write usage, on every buffer that is mapped at that moment, `nouveau_gem_ioctl_cpu_prep` looks at exactly those fences, and `VM_BIND` leaves another kind that it passes over. No hardware run has confirmed it.

The alternative was to refuse the EXEC and let Blood come back later. That would let the host work on during a rest, but every caller of `queue.Kernel` would have to know about pacing, and a caller that forgot would get past it. Reconsider if measurements show that the host waits in EXEC while it has rows to check.

### Limits

- A single rest may take half of the call's limit, 15 s of 30. At pace 47 that is 13 s of work in one launch, at pace 1 it is 151 ms. A longer one is refused at once, so the caller never waits past its deadline.
- The lease is read when a call is made. If the supervisor stops during long work on the host and comes back before the next call, the worker does not notice. No launch happens in between.
- A launch that is already running is not stopped. nouveau gives a job ten seconds. If it kills the channel, a stock driver calls the buffer idle at once, perhaps before the engine has stopped. The worker then ends anyway, because the channel takes no more work.
- A call that hangs ends in `Silent` at its own deadline, even if the lease ended earlier.
- A new process knows nothing of the last one's rest.
- The pace says nothing about `VM_BIND`, which the driver carries out by itself.

## Build

Copy `guard.c` and `guard.h` next to `drm_worker.c`, add `guard.c` to `c_sources` and `-DK80_SERVE_LEASE` to `c_flags`. Commands that don't call `k80_drm_guard_start` make the same device calls as before and need no board. Without the flag `drm_worker.c` compiles to the same code as before.

    extern service Guard {
        fn start() -> i32 = "k80_drm_guard_start"
        fn check() -> i32 = "k80_drm_guard_check"
    }

The simulated card is on no bus. Only a build with `-DFITQ_TEST_DEVICE` does without the board, and it refuses to start if `NANO_GUARD_BOARD` is there at all, even empty. It needs `fake_drm_count` from `fake_drm.c`, so it can't be linked with `linux_ops.c`. Nothing at run time turns the check off.

A guarded session asks one more `GEM_CPU_PREP` for each launch and more during rests, so call numbers for `FAKE_DRM_FAULT` differ from those of an unguarded one. On the simulated card the interpreter's run time counts as work, so tests at a low pace take long.

## Checks

From the project root:

    bash layer2/engine/lease/check/check.sh
    bash layer2/engine/lease/check/check.sh --mutants

[check.sh](check/check.sh) links the worker with [a card whose launches take real time](check/card.c) and compares the pace with the card's own record of each launch. [guard_check.c](check/guard_check.c) lists the cases. All but `calls` and `simulated` run under Clang's thread, address and undefined behaviour sanitizers. The linker hands the guard's `readlink` to the test card, so `guard.c` itself is the one of the program. The real calls are linked too, once with the check and once without it, which has to fail. `--mutants` plants one mistake at a time and expects a test to fail. `reads.txt` has the 44 read decisions and the two halves of the split write from the reviewed `blood-lease-fixtures` (`vectors.json`, SHA-256 `45b86476…`), as nanoseconds, pace, stamp and verdict.

[engine/check.sh](../check.sh) runs [verify_service.py](../verify_service.py) on every build. It tries both programs with a fresh lease. Only the real worker with two valid PCI addresses may reach the lookup of the missing render node. The simulated worker must reject even an empty board variable.

The lock check uses two temporary directories in the sandbox. The parent drops its copies of both descriptors after starting the compiled worker. While the first simulated submission is pending, a second open must fail to acquire either lock. After revocation and worker exit, both locks must be available again.

Run `engine/check.sh --with-serve` without individual test names to include [service.py](check/service.py). It measures pacing on the simulated card and deliberately waits for one hung call to time out.

[release.log](release.log) records the earlier run before the slot range check and the move of the board tests to the standard suite.
