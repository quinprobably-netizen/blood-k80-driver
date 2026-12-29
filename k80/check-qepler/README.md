# Our own FITQ kernels on R470

`K80.open_qepler` opens both dies with the ten single-vector kernels of [layer2/fitq37/projection](../../layer2/fitq37/projection/README.md) instead of NVIDIA's v4c. It is opt-in. `K80.open` behaves as before.

**Nothing here has run on a card.** NVIDIA's loader has not seen this image, and nothing is timed.

## Use

1. Make the image with `fitq37 cubin all`: 57,896 bytes, SHA-256 `d69e05f92a48e4ade1376504d29bcb96ed1c308b577a4b018214fb02b7b8f2d5`. It is built from the compiler at 5625f7a and is not kept in Git.
2. Pass it as `Config.fitq_module: .Bytes(image)`. A path, an S30 source or any other bytes fail with `BadDevice` before `cuInit`.
3. Continue as with v4c: `reserve_part` or `plan_part`, `upload_stored_streams`, `upload_part_metadata`, `run_dual_projection`, `close`. Streams, scales, signs and mask have the layout of v4c.

| | v4c in `K80.open` | Ours in `K80.open_qepler` |
|---|---|---|
| Projection block | 32 by up to 32 warps, by default 4 to 32 | 32 by 1 warp |
| Shared memory | 512 bytes a warp | None |
| `split` | 0 to 32 | 0 or 1. More fails with `Bounds` |
| Rest after a projection | Energy table measured with v4c | Time taken, at the pace of the lease |
| Lease | Before each submission | Also after each context switch |

The grid (rows / 128, or inputs / 128 for `fitq_input`), the ten arguments and all error paths are the same.

## Check

```sh
bash k80/check-qepler/check.sh --release
bash k80/check-qepler/check.sh --mutants
```

The check builds the image from this checkout and compares it with the pinned digest. A real owner then opens it on the fake libcuda, which hands every launch to the CPU interpreter of `projection/verify`. The interpreter runs the code of the loaded image with the grid, block, parameter bytes and bank of that launch. What the owner returns is what that code stored.

- All nine codes give the bits of the compiler's CPU reference, and stay within 5e-6 relative L2 of the reviewed vectors. Unequal halves and shapes that v4c runs with 4, 8 and 16 warps are among them.
- Nine codes run under one owner, each in the space of the one before.
- Every call of the setup is refused once, on both dies. Each time everything is given back and no work was sent. A refused launch or event query ends in quarantine, without a result.
- The lease ends inside each context switch in turn. Nothing is submitted after it.
- The same image through `K80.open` gets v4c's block, stores nothing, and fails with `OutputInvalid`.
- `--mutants` plants 13 mistakes in the owner, including two experts sharing a reservation. Each has to be noticed.

## Limits

- One warp for 128 rows. A multiprocessor holds at most 16 blocks, so at most 16 of its 64 warps are in use. Expect this to be slower than v4c until a card says otherwise.
- The last bits of `y` differ from v4c with several warps, as they do between two splits of v4c. Compare with a tolerance.
- The image has no `project8`, `fitq_many` or paired kernels.
- The interpreter knows results, not time or hazards. See the limits of the compiler.
