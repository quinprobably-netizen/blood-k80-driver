# K80 driver and supervisor review, 27 December 2026

Gemini 4 Neon reviewed the offline prototypes. The checks below independently exercised its findings in isolated copies with fake CUDA, fake NVML and a local HostPolicy fixture. No GPU, live service or remote host participated. Keep the existing controller and worker in charge.

## Fixed and covered by regressions

1. **HostPolicy refresh during NVML stalls.** The original sampler made one HostPolicy request and then stopped after 16 samples with `breach: stale HostPolicy policy` when a temperature call took 2.6 seconds. A scoped Blood task now refreshes the policy independently. The same delay passes with healthy replies. With the second reply withheld, the last successful policy ages past four seconds and sampling stops before the delayed row can be published. Standalone supervision still revokes on a 600 ms sample. The Debian 11 test observed a 2.600 s gap under the original Python guard during `leave()` and a revoked lease through `back()`. See `sense/check.py::check_hostpolicy_stall` and `bullseye/gate.py::check_gc`.
2. **Close after a pipelined exchange.** A die 1 scatter issued after its upload record was lost from the pending-work flags when both uploads completed. The old owner entered teardown and the fake rejected stream destruction with code 1. The exchange now accounts for the stream prefix when its event is recorded. Polling cannot erase later work. `check.py::check_exchange_close` checks both sides of the first upload completion, an outstanding exchange, and clean close after explicit synchronization.

3. **Copied handles.** Before the change, copying and cloning a pinned buffer, mapped lease or device owner all compiled. A stale handle still reported valid after release. Linear resources now give a single caller release authority. Eight compile checks reject the six duplicates and two attempts to unmap a page while borrowed. A normal early return releases both dies. Separate refusal and late-error probes on each die returned CUDA error 719 without retrying either pointer. A refused free leaves one pinned slab for process exit.
4. **Retired upload ticket.** A later download on the same stream used to invalidate an outstanding upload ticket. The owner now delivers the proved completion once through the following round. Collecting it adds no CUDA calls. Ignoring it still allows clean close. Replay, expiry and a wrong generation all fault without teardown.
5. **Clock failure and rollback.** Failed first and subsequent reads and a jump from 10 ms to 5 ms all used to pass on each of the three GPU wait paths. All nine cases now fault before teardown. The same tests accept 25 ms at a 25 ms timeout and reject 26 ms. The supervisor checks timestamps before subtraction. The 18 injected supervisor faults cover both lease owners. The DRM worker also used to submit a close with a failed deadline read. A failed or regressing clock now quarantines it before submission. The lease reader retains its separate wrap-aware age check.
6. **Missing process identity.** Removing the fixture's `/proc/4242/exe` still blocks admission. Only a fresh enumeration proving that every missing PID left both dies and that every remaining executable matches permits exit 4 for a later attempt. A PID still on one die or an unverifiable new owner gives exit 3. A second enumeration that fails in NVML gives exit 5. The Debian 11 gate runs the same binary against verified owners, a missing link, a partial exit and a complete exit.
7. **HostPolicy socket failures.** Connect retries, partial writes and interrupted reads share one deadline. Separate local tests filled the Unix socket backlog during the second request. Draining the backlog about 490 ms into that refresh gave 40 samples with a maximum gap of 101.3 ms. A delayed guard stop still halted sampling. A continuously full backlog exhausted the one-second deadline. All three standalone runs ended with a revoked lease. The installed HostPolicy version and socket permissions remain unverified.
8. **DRM close error.** With three mappings on one file and one on another, a failed middle unmap previously left both descriptors usable. Injecting I/O errors at each unmap now returns the error and makes the closed file unusable while preserving the sibling file. A mapping the kernel refused to unmap can persist until process exit. A close error is terminal for that file and never retried. A hang still quarantines the process.

## Offline verification

| Check | Result |
|---|---|
| `bash abi.sh` | 31 CUDA and 24 NVML signatures and the 2D copy layout matched the CUDA 11.4.3 headers. |
| `bash check.sh --release --v4c` | 526 checks and 21 Blood VM tests passed. |
| `bash check.sh --mutants` | Caught all 18 deliberate faults, including four targeting the ownership and exchange changes and wait clocks. |
| `bash sense/check.sh` and `bash sense/check.sh --release` | The development and release builds each passed 4,719 checks and 23 Blood VM tests. Of those checks, 4,100 compare sensor thresholds. |
| `bash sense/check.sh --mutants` with filters `clock`, `HostPolicy` and `"missing exe"` | Neon caught all five selected faults without a test crash. The full set of 23 supervisor mutations was outside this run. |
| `bash bullseye/check.sh` | Debian 11 with glibc 2.31 passed both lease configurations, four admission cases and 44 lease read decisions. |
| `bash layer2/check.sh --release` | 112 Blood tests passed. The worker stopped after every injected hang across 112 calls. The 30 s deadline and Clang sanitizer checks passed. All 46 checked nouveau files compiled without warnings. No kernel was linked or loaded. |
| `layer2/check.py --mutants` inside the offline sandbox | Neon caught all 30 planted faults, including stopping at the first failed unmap and keeping a file descriptor usable after a close error. The combined close and clock changes also passed all 15 DRM tests and five sanitizer scenarios. |

The first supervisor release run failed three tests at the first timestamp after sleep. The fault injector could miss the active lease or subtract 50 ms from a clock that had advanced by roughly 100 ms. Tracking the phase before sleep and taking the rollback from the previous reading fixed the test. All 18 clock injections passed in isolation and in the repeated release run.

## Evidence limits

The counts include repeated cases and do not measure hardware coverage. Measurements from the outgoing board do not validate its replacement. All card work remains on hold.

The normal S30 name fixture is synthetic. A separate read-only run substituted the supplied S30 cubin after checking its digest. Its 24 public symbols matched the 24 visible PTX entries. The real v4c and S30 images passed all 96 direct lookups under fake CUDA. The v4c owner rejected S30 at `fitq_input` with code 500 and clean teardown. No S30 kernel executed. The v4c numerical checks share the CPU fallback with their reference generator. GPU arithmetic, live stream scheduling, full-model inference and conversation reuse remain unproven.
