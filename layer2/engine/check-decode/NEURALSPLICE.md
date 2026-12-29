# NeuralSplice feasibility for NemoChonk

## What an edit costs

Start with token IDs 50 through 65 and append 120 and 121. Now change the 16th token to 114. With default settings the [service](../../serve/session.py) reprocesses all 18. It already handles exact appends and replay, as [the service test](../../serve/tests/test_engine.py) checks.

The [Blood experiment](../decode/branch_tests.blood) saves a boundary after token 15, runs the original suffix, then decodes only the three replacement tokens. It uses the small, synthetic model and the scalar projector. The test compares its full FP32 score vector, every cache array, position and random state with a fresh 18-token decode. Restoring only attention rows, or also restoring just one of the two recurrent arrays, changes scores. Restoring both matches bit for bit.

Run the experiment with the other decoder tests from the repository root.

    bash layer2/engine/check-decode/check.sh

The test knows where the edit will be. A real worker can only reuse a boundary it saved earlier. In the [service test](../../serve/tests/test_engine.py), the first request ends at token 16, then two tokens are added. Both prompt ends are too late for this edit. Saving after the third four-token chunk would let the worker reuse 12 tokens and recompute six. Reusing 15 requires an earlier decision to save at 15.

## Checking both dies

The [worker probe](../check-kv/check.py) saves token 15 through the serving protocol, then replaces the three-token suffix twice. It feeds the first replacement with `EDIT`, the second with `EDITPUSH` and `STEP`, then takes a greedy step. Both simulated dies read packed weights from video memory. Die 0 also keeps attention rows there. The copy engine moves the data with worker BAR1 access disabled. The probe compares every emitted score and final history array with a host decoder that starts each replacement from scratch.

            bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-kv/check.sh --edit'

The successful run matched all 157,568 bytes across 3,594 simulated launches. With a fault injected at the last sparse gather, the worker emitted nothing and made no later launch. This checks replacement at reused addresses in the simulator. A real GK210 still needs a cache-coherency test.

## Where to save

With `prefix_reuse` enabled the server keeps one reusable mark **immediately after the last `[INST]` control token**, before reading the user's text. The [tokenizer test](../../serve/tests/test_chat.py) changes “Check the blue cable.” to “Check the red cable.” after the same conversation. Both requests have 44 tokens with the default reasoning setting. They share 40 tokens and the mark is at 38. That leaves six tokens to process. Omitting the previous assistant's reasoning shortens the shared prefix to 30. That request cannot use the mark. With reasoning disabled the corresponding positions are 32, 28, 26 and 18.

    bash layer2/serve/check.sh test_chat.Requests.test_last_instruction_boundary

Find the boundary in [encoded token IDs](../../serve/chat.py). A literal marker in user text is ordinary text. Compare the entire prefix and split the prefill there. Extra chunks can cost a launch or break a pair. Keep exact replay and append on their current paths. A second mark at the prompt end could help retries after generation. Four marks would take about 121 MiB of recurrent arrays, and no request trace here establishes how often the extra marks would help.

## What to keep

The [worker](../decode/mark.blood) saves the recurrent state, filter and random state once. An edit temporarily swaps in the saved arrays and limits attention to the marked prefix. The previous suffix stays intact until the draft succeeds. On success, [the cache](../decode/cache.blood) truncates keys, values **and the sparse index** before appending the replacement. The [row comparisons](../worker/kv.blood) refresh the device copy even when the new suffix has the same length as the old one.

For the [published model](../published/config.json), the extra host arrays take `32 × (24 × 128 × 64 + 3 × 16,896) × 4 = 31,653,888` bytes (30.19 MiB). The eight existing attention histories cost 20,480 bytes per token, or 350 MiB at 17,920. The estimate excludes bookkeeping, token IDs, sampler state and any saved scores. A complete 262,144-way FP32 score vector adds 1 MiB.

## Guarded serving

The [server option](../../serve/README.md#editing-the-last-message) is off by default. An exact append or replay takes priority. For edits, [the session](../../serve/session.py) compares every encoded token through the mark. A change earlier in the conversation causes a fresh start. The [wire parser](../../serve/wire.py) and [guard](../../serve/guard.py) track the mark separately from the number of tokens read. Restoring the prefix and feeding the first replacement chunk is one worker operation. This keeps a client disconnect from leaving the worker rewound without a replacement.

[End-to-end tests](../../serve/tests/test_engine.py) compare edited responses with fresh scalar decodes. They exercise cancellation between chunks, repeated edits, a change before the mark and the cached token count over HTTP. The supervised test also checks repeated edits of equal length with simulated device memory. Run them with matching worker binaries built from this tree using the [combined check](../README.md#offline-reproduction). The interpreter can check which rows are reused. K80 timing, device coherency and the effect of crossing 2,048 real cached rows in serving remain open.

## Port boundaries

Upstream revision `fe529ea8f842bcf39724c8ef4c0149c8a5405797`.

- The [reported 83.3×](https://raw.githubusercontent.com/joshuaswarren/neuralsplice/fe529ea8f842bcf39724c8ef4c0149c8a5405797/docs/BENCHMARKS.md) compares a cached request with a forced fresh one on the same RTX 3090 worker. It measures neither editing nor transfer between engines.
- The [OECP discovery adapter](https://raw.githubusercontent.com/joshuaswarren/neuralsplice/fe529ea8f842bcf39724c8ef4c0149c8a5405797/oecp/README.md) could front the chat API given a verified tokenizer fingerprint. It only provides level 0. [Level 1](https://raw.githubusercontent.com/joshuaswarren/neuralsplice/fe529ea8f842bcf39724c8ef4c0149c8a5405797/docs/standard/SPEC.md) needs transactional token execution and rollback. The existing [forward pass](../decode/forward.blood) produces scores only at the end of a batch. A speculative verifier would need a verdict at each draft position and exact accepted-prefix state. Paired prefill alone cannot provide that. Try a two-token greedy draft from repeated prompt text before investing in an adaptive controller. Measure accepted tokens per second against ordinary decode, including rejected work. The [configuration](../published/config.json) mentions MTP but the [index](../published/layout.txt) lists no tensors named for it.
- For level 2, the upstream [Qwen adapter](https://raw.githubusercontent.com/joshuaswarren/neuralsplice/fe529ea8f842bcf39724c8ef4c0149c8a5405797/xkv-bridge/xkv/engines/ggml_state.py) gives 7,680 convolution channels using our head sizes. [NemoChonk](../decode/config.blood) has 16,896 because each token makes three updates. It also stores a sparse attention index. A peer needs a matching state layout, tokenizer, weights and arithmetic, then byte and token parity tests. The [TensorFold partial backend](https://raw.githubusercontent.com/joshuaswarren/neuralsplice/fe529ea8f842bcf39724c8ef4c0149c8a5405797/layer-splice/native/backends/ls_tensorfold.zig) targets Qwen3.5 on Metal. It cannot load this worker directly.
