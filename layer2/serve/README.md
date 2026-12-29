# A chat server on the native worker

`server.py` puts an OpenAI-style chat API in front of [`fitq-run serve`](../engine/README.md). A second program, `guard.py`, owns the worker. It starts it only after a supervisor has granted a lease, and kills it when that lease ends.

**Everything here was tested offline: with a scripted worker, with the scalar decoder and with `fitq-run`, on the simulated card and without one.** No K80 has served a request through it. All telemetry in the tests is synthetic, and every answer says so in `x_k80`. The `native` mode is written and its checks are tested, but **on an ordinary kernel it ends before a worker starts**: it needs a live supervisor that watches ECC, retired pages and an enforced power cap, and [no nouveau gives any of them yet](../supervisor/README.md#what-the-kernel-has-to-provide).

## One request

A client sends "hi". The server turns it into five tokens with the checkpoint's own tokenizer and hands `PROMPT 1 3 …` to the guard. The guard looks at the lease, passes the line to the worker and goes on looking at the lease 50 times a second. The worker answers with its 20 best tokens and their scores. The guard looks once more. Only then does the answer go to the server, which picks a token, sends its text and asks for the next one.

If die 1 gets too hot in the middle of a token, the supervisor sets the pace to 0. The guard sees it at its next look, kills the worker, writes `tripped` into the latch file and tells the server. The client gets an error and no part of that token. Every later request gets 503, and a new server doesn't start, until a person has looked. In the tests the worker was gone within 0.3 s of a revoked lease, and within 0.75 s of a supervisor that froze.

## Who does what

    client ── HTTP ── server.py ── lines ── guard.py ──┬── supervisor   writes the lease page
                      tokenizer, choice of tokens      └── worker       reads it before each device call

The guard is a process of its own with one thread and no HTTP or tokenizer in it, so nothing a client does can hold up the watch. Its log can't either. The guard drops what a pipe, a terminal or a journal doesn't take at once, and writes nothing at all if its standard error is a file, because a disk that hangs can't be asked beforehand. The server gives it a pipe and copies that into its own log, in a separate thread. If the guard itself was held up for 480 ms, stopped for example, or if the machine slept, it can't say whether the lease was good meanwhile. That counts as a fault.

The alternative was a watchdog thread inside the server, with one program less to start. But then a long tokenization or a leak in the HTTP part could delay the kill. The kernel also kills worker and supervisor if the guard dies. Reconsider if the lease ever has to be looked at more often than every 20 ms, which is a lot for Python.

The worker checks the same page by itself before each device call and [pays the rest for the pace](../engine/lease/README.md). The guard and the server add none.

| File | |
|---|---|
| `server.py` | HTTP on 127.0.0.1, the loop over tokens |
| `session.py` | Starts and ends the guard. One conversation, one request at a time |
| `chat.py` | Chat template, requests, choice of a token, stop texts |
| `guard.py` | Order of starting, limits, kill, teardown |
| `lease.py`, `latch.py`, `wire.py`, `settings.py` | The page, the file that remembers a fault, the worker's lines, the configuration |

Python's standard library and `tokenizers` 1.0, which the K80 kit uses already. The guard doesn't need `tokenizers`. Tested with Python 3.12, 3.13 and 3.14.

## Configuration

One JSON file. Unknown keys are refused, so a misspelled limit isn't ignored.

    {"schema": "k80-serve/1", "mode": "native",
     "devices": ["/dev/dri/renderD129", "/dev/dri/renderD130"],
     "worker": {"path": "/…/fitq-run", "sha256": "…", "video_weights": false, "video_kv": false, "fuse_pairs": false, "copy_engine": false},
     "model": {"name": "…", "config": "/…/config.json", "index": "/…/index", "root": "/…"},
     "tokenizer": {"path": "/…/tokenizer.json", "sha256": "…"},
     "supervisor": {"command": ["/…/k80-supervisor", "live", "--policy", "/…/policy.json", "--policy-sha256", "…",
                                "0000:03:00.0", "0000:04:00.0"], "sha256": "…"},
     "latch": "/…/latch", "port": 8093,
     "limits": {"step": 120}}

| Mode | Worker | Devices | Telemetry |
|---|---|---|---|
| `native` | `fitq-run` | Two render nodes that are K80 dies (10de:102d) under nouveau. Needs `--on-the-spare-k80` | `live` only |
| `simulated` | `fitq-run` linked with the test device | Two names below `/fake/` that don't exist | `synthetic` only |
| `scalar` | `fitq-decode` | None | `synthetic` only |

The server takes its settings from this file when it starts. The guard reads the file again for each worker, and starts nothing if something isn't what the server has read: this file, the model's config, the index, or a weight file. Otherwise the next worker could have another model or policy than the one that clients are told, and the same mode, board and number of tensors. The worker reads the model after that, so the server compares once more when it is ready, and closes it before any request reaches it if something changed meanwhile. After a change, start the server again.

Nothing falls back from one mode to another. Worker and supervisor have to match their SHA-256 before the supervisor starts. A program that names `libcuda.so` or `libnvidia` is refused, whatever its digest is.

The worker keys `video_weights`, `video_kv`, `fuse_pairs`, `copy_engine`, `parity` and `exact` become `--video-weights`, `--video-kv`, `--fuse-pairs`, `--copy-engine`, `--parity` and `--exact` before `serve`, in that order. Choose at most one arithmetic mode: `parity` splits each input; `exact` uses the original rounding order in both the host and device programs. The selection stays fixed across edits and resets. Enabling `copy_engine` requires at least one of the two video options. See the [model options](../engine/README.md#model-options) for transfer requirements. They may be left out, which means false, and take only true or false. The scalar worker has none of them, so there even `false` is refused.

The limits are in `settings.py`, in seconds. `first` (3600) covers the operation that uploads the weights. Nobody has measured it on a card, and the same goes for the others.

### Editing the last message

Set `"prefix_reuse": true` at the top level to keep one checkpoint in the current worker. It defaults to false.
Use the matching worker build and its digest. An older worker rejects the new commands and trips the guard.
Clients still send the complete conversation. No client chooses the checkpoint or its position.

For example, change “Check the blue cable.” to “Check the red cable.” in the
[tokenizer test](tests/test_chat.py). With the same history, 38 of 44 tokens come from the checkpoint.
The worker reads six tokens again, starting just after the last encoded `[INST]` marker.
Omitting the previous assistant's reasoning changes the prefix and the worker must begin again.
`usage.prompt_tokens_details.cached_tokens` counts the tokens actually reused.

The checkpoint costs about [30.2 MiB of additional host memory](../engine/check-decode/NEURALSPLICE.md)
for the recurrent arrays at the published size. Splitting the first prompt can cost an extra operation.
If the prompt matches or extends the worker's current tokens, the worker reuses all of them.
If you ask the same question again after the worker has generated an answer, it instead returns to the
checkpoint and rereads the question. A prompt that ends at the checkpoint or differs before it starts from scratch.
The checkpoint expires with the worker.

### What the native mode asks for

- The supervisor's command is exactly the one above: `live`, a policy with its SHA-256, and the two PCI addresses in the order of `devices`, the lower one first. The supervisor compares the policy with the digest. `synthetic`, `--root` and everything else is refused before anything starts.
- Its first line says `live`, names the same two dies in the same order and this boot, and covers `power_cap` besides the six signals.
- The nodes are looked up in `/sys` when the configuration is read, again right before the worker starts and once more when it is ready. A name such as `renderD129` can go to another card when a driver is loaded again.
- The worker finds the two addresses as `NANO_GUARD_BOARD=0000:03:00.0,0000:04:00.0` in its environment and can compare them with the nodes it has opened. No other worker and no supervisor gets this variable.
- The guard locks the folder of each die in `/sys/bus/pci/devices`, and the worker inherits both locks as open folders. It has nothing to do with them and must not close them. They keep the card taken until the worker has really ended, even if it hangs in the kernel and the guard is gone.

## Start and stop

    PYTHONPATH=FOLDER_WITH_tokenizers python3 -B server.py CONFIG [--on-the-spare-k80]

Before the first start, once for a card: `python3 -IB guard.py latch-init CONFIG [--on-the-spare-k80]`. **The flag says that an operator has chosen this. It can't tell whether the host is the right one.** The gates of the [patch spec](../nouveau-gk210/PATCH_SPEC.md) come first.

The server takes its port first and opens it once the worker is ready. SIGTERM, SIGINT and SIGHUP end the answer after its present operation, then the worker, then the supervisor. While the model is loading they count only once the worker is ready, because it can't close cleanly before. To stop it at once, end the supervisor: that kills the worker and trips the latch. After `limits.idle` seconds without a request the worker and the supervisor end too, and the next request starts them again.

As a systemd service it needs `KillMode=mixed`, so that only the server gets the SIGTERM, and a `TimeoutStopSec` longer than the longest operation. By default systemd sends the signal to every process at once. Worker and supervisor die of it, and each stop trips the latch. The SIGKILL after the time limit leaves a latch that says `running`, which counts as a fault too.

| Program | Exit | Meaning |
|---|---:|---|
| `server.py` | 0 | Everything closed cleanly |
| | 1 | No worker could be started, somebody else opened the port meanwhile, or there was a fault |
| | 2 | The configuration, the tokenizer or the port can't be used. Nothing was started |
| `guard.py` | 0 `DONE` | Worker closed, lease revoked, latch armed |
| | 2 `REFUSED` | No worker opened a device |
| | 3 `ABORT` | A worker had started and something went wrong. The latch is tripped |

### After a trip

The latch file holds the reason, the worker's exit status and last words, and what the supervisor said. If the supervisor is still there and hasn't revoked the lease, the guard does it, and the file says so. The supervisor may find that and report that somebody else wrote the lease. No command clears the file. If it says that the worker is still in the kernel or that a call never came back, switch the machine off first. Otherwise look at the kernel log and the board, keep the file as a record under another name, and run `latch-init` again, which is refused while a guard still runs. A latch that says `running` with no guard alive counts as a fault as well: nobody saw how that worker ended.

## The supervisor

In the native mode it is [k80-supervisor](../supervisor/README.md), and in the others any program that does this:

1. Finds `NANO_GUARD_FD` in its environment, a page of 4096 bytes. The layout is in [the lease notes](../engine/lease/README.md#the-lease). Bytes 64 to 127 can hold the time and the name of what it is reading, which the guard adds to the message about a stale lease.
2. Writes one line within `limits.hello`, and never another:

       WATCHING {"schema": "k80-native-supervisor/1", "source": "live", "boot_id": "…", "board": ["0000:03:00.0", "0000:04:00.0"],
                 "covers": ["temperature", "power", "ecc", "retired_pages", "pcie_errors", "kernel_log"], "stale_ms": 450}

   (on one line). It is refused if a signal is missing. The native mode also needs `power_cap`, and the board behind the configured nodes. Its output stays open and silent from then on. Closing it is a fault.
3. Renews the lease more often than every 480 ms, and only while everything it covers is good.
4. At the end of its standard input revokes the lease and exits 0. Exit 3 says that a person has to look, and trips the latch also if no worker has started. So does a supervisor that survives SIGKILL, because it hangs in a read of the card. Any other status before the lease only means that nothing starts.

**The guard can't prove that the readings are real.** It believes the program whose digest the operator has written down. `tests/double.py` and `k80-supervisor synthetic` read no sensor, say `synthetic`, and are refused in the native mode.

The supervisor keeps the lease fresh until the worker exits, including after `QUIT`. The guard checks once more after observing the exit, then ends the supervisor. If the guard went 480 ms or more without checking, it trips the latch even when the worker exited successfully.

## The guard's lines

With prefix reuse enabled, `MARK ID POS` saves the nonempty prefix ending at the current position.
IDs increase within the worker and only the newest mark can be used. `EDIT ID POS TOKEN…` restores
that prefix and reads the first replacement chunk in one operation. `EDITPUSH` does the same when
more chunks follow. The final position is POS plus the number of replacement tokens. Only `EDIT`
returns candidates. A mark consumes zero tokens and neither its ID nor its position counts as input.

The server writes `PROMPT`, `FIRST`, `PUSH`, `MORE` and `STEP` as in the engine, and `QUIT`. `CHECK` is answered by the guard alone, with `CURRENT`, after one more look at everything. The server asks it before it uses scores that it still has from an identical prompt, because no worker call would notice a fault then. A guard that doesn't answer within `limits.check` hangs. The server kills it, and the kernel kills the worker with it.

The server starts it with a digest of the files it has read, `guard.py run CONFIG SEEN`. The guard writes `ADMITTED {…}`, the worker's `READY`, and each answer with ` @ PACE PACE SECONDS`, the pace before and after. If mode, telemetry or board in `ADMITTED` aren't what the server has read from the same file, the server ends the session, which is a fault.

## The API

`POST /v1/chat/completions`, whole or with `"stream": true`. `GET /v1/models` and `GET /health`.

- `temperature` (0.6), `top_p` (0.95), `seed`, `stop`, `max_tokens`, `max_completion_tokens`, `reasoning_effort`. Thoughts come as `reasoning_content`.
- `reasoning_effort` is `low`, `high` (the default) or `max`, the levels in the checkpoint's `tekken.json`, or `none`, which leaves the setting out of the prompt. `medium` isn't among them and gets 400.
- Use `null` or omit `stop`, `stream_options` and an assistant's `reasoning_content` to leave them unset. Otherwise `stop` takes a nonempty string or a list of up to 16 nonempty strings, `stream_options` takes an object and `reasoning_content` takes a string. A wrong type gets 400 before the worker sees the prompt.
- Several system messages are put together without anything between them, at the beginning. The checkpoint's own template would keep only the last one if they are plain strings.
- Tools, pictures, `n` above 1, penalties, `logprobs` and JSON mode get 400. So does every unknown key, because ignoring it would change the answer without a word. And so does a text that was cut in the middle of an emoji, because half a character can't become a token.
- A second request while one is running gets 429 at once. So does one that finds the worker being closed after `limits.idle`, but only after a second. A fault gets 503, and so does a request while the server ends. In a stream that has begun, it is an `error` event without a `finish_reason` and without `[DONE]`. If the server itself dies, the stream breaks off without its last chunk, and a client library reports a broken connection. HTTP/1.0 has no chunks, so there only the missing `finish_reason` shows it.
- Text that looks like a marker, such as `[/INST]`, stays text. Markers that make no sense at a point are never chosen.
- The next turn continues from the worker's current tokens if they match the start of the new prompt. Otherwise the server can reuse a saved prefix if enabled and every token through the mark matches. Without a usable prefix it starts over.
- The server requires a local `Host` header and a JSON content type on chat requests. There is no password. Other programs on this machine can send requests too.

## Offline forced continuation

[forced.run](forced.py) takes a scalar or simulated configuration path, a prompt of token IDs and a fixed nonempty continuation. It opens one guarded session and starts the wall clock after admission, before the first prompt chunk. `read_s` ends at the scored prompt reply. `write_s` covers one `STEP` per forced token, including the final reply. Both include communication with the worker. The result includes the effective chunk size and every top-20 list. No prefix is reused across jobs, no token is sampled and no timings are returned after a fault or failed shutdown.

This exercises a resident worker without adding another protocol. It does not accept a live configuration, use the R470 worker or establish hardware throughput. The scalar and simulated checks use a small synthetic model.

## Checks

    bash layer2/engine/check.sh --with-serve [TEST...]

This builds both workers from the present sources. Without individual test names it runs the [worker lease checks](../engine/lease/README.md) and the complete service suite. To use an existing build folder, run

    bash layer2/serve/check.sh --engine DIR [--supervisor DIR] [--mutants | --soak SECONDS [SEED] | TEST...]
    bash layer2/serve/check.sh test_input test_guard test_native test_session

`--supervisor` takes the folder that `../supervisor/build.sh` has written, and tests the handoff with that program on a synthetic board. Without it `double.py` is the only supervisor. It can stand behind `--with-serve` too. `TOKENIZERS` is the folder with the package and `TOKENIZER_JSON` the checkpoint's file, if they aren't where `check.sh` looks. Everything runs in `box.sh`. The HTTP tests listen in the sandbox's own network and stop if they see another interface than `lo`.

| | |
|---|---|
| `test_chat` | Token lists from the K80 kit's encoder and from the checkpoint's template, the levels of `reasoning_effort`, each character to tokens and back, typed markers, refused requests and odd values in every place of one, MT19937, stop texts in every cut |
| `test_input` | Each value of the configuration with what doesn't belong there, 3000 configurations damaged at random, the limits of a lease, and each field of the worker's and the server's lines. Also that `ENGINE_CONTEXT`, the 480 ms and the size of the lease page are the numbers in `../engine/decode/config.blood` and `../engine/lease/guard.c` |
| `test_guard` | A supervisor and a worker that fail in every way we know, before, during and after an operation. Teardown, latch, a killed guard, a guard that was held up |
| `test_native` | The unchanged guard in its native mode, on a `/sys` written in the sandbox. Synthetic telemetry, a missing signal, another board, a wrong command, a policy that the server hasn't read and nodes that move are refused. The nodes are the null and zero devices and both programs are scripts |
| `test_session`, `test_server` | Continuing, idle, busy, faults in whole and streamed answers, a client that leaves, requests that are odd or cut off, signals to the server or to every process, a port that is taken, a guard that hangs, a server that dies in a stream, files that change between two workers or while one loads, what is left of a session |
| `test_handoff.Double` | Each way in which the supervisor can fail, while the worker loads, between two requests, for an answer from memory, in a whole and in a streamed answer, and while the worker closes. With `double.py` |
| `test_handoff.Real` | The same moments with `k80-supervisor`: stopped, killed, a read that hangs, a driver that is gone, another die, too hot. Each of the seven signals for an answer from memory. Another policy than the pinned one and swapped dies. `live` with a healthy board of plain files below `/sys`, which gets no lease. Needs `--supervisor` |
| `test_engine.Scalar` | The whole server on the real decoder. Scores after each token and the choice of tokens equal the engine driven by hand and its own `GENERATE` |
| `test_engine.Simulated` | The same with `fitq-run` and every launch computed from machine code, an identical request that needs no launch, launches that fail, a frozen lease. About 10 s a token |
| `test_engine.Native` | `fitq-run` itself, started by the guard in its native mode on the `/sys` of `test_native`. It takes the lease and the names of the dies, reads the model, opens the first node and refuses it, because the null device belongs to no graphics driver. No sandbox can make one that does. Needs `real` in the folder of `--engine` |
| `test_engine.Supervised` | All programs together, with `k80-supervisor` at its pace of 30 to 44 percent. Two tokens with the scores of the scalar decoder, the same from memory, and three ways to lose the lease during a launch. Needs `--engine` and `--supervisor` |
| `--mutants` | Takes one rule out at a time. A test has to notice |
| `--soak` | Runs one server at a time with one to four clients and up to one injected fault. Checks streams, fault response times, latch state, exit status and worker cleanup. A client exception or a server with no requests fails the run. Supply a positive duration in seconds. The last server finishes even if the duration expires. A seed repeats the choices but thread timing can vary. |

The [service log](release.log) includes the tests with deliberately introduced mistakes. The [integration log](../engine/integration.log) records the checks with the combined worker and supervisor.

## Limits

- The guard looks every 20 ms and a dead lease is up to 480 ms old before it counts. A launch that is already on the card isn't stopped by a kill. nouveau gives it ten seconds.
- A worker that hangs in the kernel can't be killed. The guard then says so, trips the latch and gives up after `limits.reap`.
- The digests of the programs are checked before the start, not while it happens. Whoever can write to these files can also change what runs.
- Weight files are too large to be read for each worker. They are compared by name, inode, size and time of the last change. A file that is overwritten in place while a worker runs can change its answers, and only the next start refuses it.
- A second guard for the same card is refused while the first or its worker lives, also with another configuration and another latch file. Both have to see the same `/sys` for that. The kernel has one for each network namespace, so a guard in a container with its own doesn't notice the first. Other programs can still open the nodes.
- A trip is remembered in the latch file of its configuration and nowhere else. Give all configurations of one card the same file, or another one starts where this one tripped.
- Loading time, time for a token, and all limits are unknown for a real card. So is the pace: the kernels of our compiler have never been measured for power.
- The answers' quality was not tested. The tests use a random model with 256 tokens. The prompts of 6000 random conversations were compared with those of the checkpoint's own template, with the real tokenizer.
- A client has a limit of its own. OpenAI's library gives up when nothing has come for ten minutes, and asks twice more. The first operation on a card may take longer than that.
- A client that leaves is noticed between two operations. With `chunk` 16 that is up to 16 tokens of the prompt. One that closes only its own side of the connection, as `socat` does at the end of its input, counts as gone too, and gets 503.

## Before a card

1. A nouveau that gives ECC counts, retired pages and the enforced power cap. The supervisor refuses one that doesn't.
2. The gates in the patch spec, on the spare board, with a person there.
3. A measured time for loading and for the first operation, then limits that fit.
4. A low pace until our kernels have been measured.
