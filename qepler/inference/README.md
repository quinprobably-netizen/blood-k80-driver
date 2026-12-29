# One real-weight next-token check

The only prompt is “The capital of France is” with its leading token. The reference is the reference CPU run saved in `fitq-generate-v1/run/cpu-golden.json`. It chose token 13125 (Paris) with logit 18.2118282. [answer.py](answer.py) uses that run's first-token test. The selected token must match and its logit must differ by less than 0.35.

The same guard as the guarded vector trial must admit the job under a new, explicit one-run approval. Never run the model command over SSH by hand. Never retry after a fault. Keep the host clear of model requests until the result has been reviewed. The other users of the desktop and host locks include CPU training.

## Trial result on 28 December 2026

At `3600e0b`, run `qepler-inference-001` verified all seven text shards and passed preflight on both dies.
The guard launched the checked trace and stopped it at 3,580 seconds with `probe: RuntimeError: the probe ran out of time`.
The output was empty. There is no measured token, score or completed row count. The counts below are acceptance requirements.

The guard recorded 35,778 samples. Temperatures peaked at 51 and 43 °C and the longest active gap was 0.1006 s.
The guard reported no ECC, Xid or PCIe error. The failed run skipped driver postflight and recorded `health_unconfirmed=true`.
Retain the original local trial receipt. Do not retry.

The phase `timer` in `last_driver_call` belongs to the [telemetry supervisor](../../sense/supervisor/supervisor.blood).
It cannot show where the decoder stopped. The elapsed time covers the host decoder, loading, pacing, device work and
bitwise CPU replay. It gives no throughput measurement or evidence that any particular stage caused the timeout.

The [offline workload analysis](../pressure/README.md) makes the old CPU replay a plausible explanation, not a diagnosis. The current worker reuses decoder state across weights and still checks every row. A bigger bank cannot cut the number of loads for this single six-token feed: each used matrix is needed in just one stage. This does not hold for repeated decode steps.

Future receipts keep `probe_seconds` even when the guard aborts the probe. Without `probe_exit`, that duration
ends at lease revocation. The child may still be running. A partial trace is discarded and cannot establish a token or score.

## Reading a timed run

The model pilot gives the worker `--progress ../progress` in its new trial directory. The runner notes the
monotonic time when it revokes the lease and collects the last complete record after child cleanup. Look at
`result.model_progress` for decoder phases and checked rows. `last_driver_call` still belongs to telemetry.
Elapsed phase times include waits. Subtracting CPU time also includes time lost to scheduling or I/O, so the
difference alone cannot establish how much time was spent pacing.

The two 4 KiB slots stay on the model host. Only the bounded summary from the [reader](../model/progress.py)
enters the receipt. Missing or malformed data gives `model_progress_error`. Diagnostics cannot approve a
trace, turn a timeout into a pass or replace postflight. The previous trial produced no such records.

## Before requesting approval

1. Check that the real vector trial passed with clean postflight. Keep its desktop receipt. The model trial requires the same boot, two dies and driver.
2. Run the 40-layer proof with the Debian release gate. Set `OUT` to a new private folder and retain its combined log. The test uses synthetic weights and both emulated dies. The full-sized trace runs on the development host. It must also report 2,618 projections and 7,967,744 checked rows through the progress reader. Debian's loader separately checks the released command on a small model.
3. Copy the reviewed plan to a new file. Set a fresh `qepler-inference-` run name, `vectors` to the successful vector run name, `bundle` to the folder holding `qmodel-bullseye`, and `offline_run` to that combined log. Update all five review entries for this particular run. Keep approvals and plans outside version control.
4. Use the separate pilot coordinator (omitted from this public export) to verify the plan digest and obtain explicit operator approval before contacting hardware.

## What crosses the wire

The coordinator transfers the Debian host binary, config, layout, seven shard hashes, answer checker, guard, pace policy, supervisor, runner and job description. It never transfers a checkpoint shard. Under the lock on the production R470 host, it hashes the seven local text shards before the fresh health checks. The trace uses a 320 MiB weight bank per die to match the synthetic proof and avoid a multi-gigabyte allocation while telemetry is active. Each die evicts and reloads matrices as needed.

All 5,233 projections, including the output layer, must finish with CPU replay enabled. That is 15,149,056 checked rows. After a clean exit, the host reads the one score vector and verifies the trace length. Only a compact answer, counts, digest and guard evidence are returned. A correct first token does not establish quality on other prompts, equality of every cached value with the previous C++ engine, or server speed.

## Offline failure checks

From the repository root run `python3 -IB qepler/inference/test_answer.py` (the separate pilot transport rehearsal script is omitted from this public export). It cannot validate the numerical answer of the real model.
