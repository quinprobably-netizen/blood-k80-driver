# Blood code generation for FITQ 2.0 on GK210

The [projection compiler](projection/README.md) emits SM37 instructions, control words and ELF cubins for the input transform and all nine v4c projection formats. Each has a single-vector program and a [paired program](../engine/check-fused/README.md). One 32-thread warp covers 128 inputs or 128 outputs. Six formats need a word permutation before upload. The [mapped-file worker](../engine/worker/native.blood) uses the same [reorder](../../k80/reorder.blood) as Layer 1.

For example, two FQ2 inputs that use the same matrix can share a weight load. The worker selects `fitq_input2` and `fitq_project2_fq2` for that pair with `--fuse-pairs`. An unpaired input still uses the original programs. The [paired checks](../engine/check-fused/release.log) cover all ten additional programs. The comparisons below cover the original ten.

The [launch planner](launch/README.md) builds two descriptors, constant banks and compute method sequences. [fitq-run](../engine/README.md) binds the two raw programs, a common scratch area, two fences and a stack through the nouveau queue. The previous four pointwise probes use their original binary.

## Reproduce the comparison

From this folder on the development host, run the following through the build queue.

    OUT="$PWD/../dist" bash check-disassembly.sh

The [check](check-disassembly.sh) compiles both Blood workspaces in isolation. It runs the CUDA 11.4.3 reference tools in a local, offline Podman image with a read-only mount of generated files. Neither compiler calls those tools. The script optionally retains `fitq37`, `fitq37-packed`, `fitq37-plan` and a SHA-256 manifest. All three are offline tools.

    ../dist/fitq37 kernels
    ../dist/fitq37 pairs
    ../dist/fitq37 code fitq_project_fq2 > fq2.bin
    ../dist/fitq37 cubin all > projection.cubin
    ../dist/fitq37-packed list

[The release log](disassembly.log) records the build and comparisons. [The earlier review](review.log) covers the original three projection formats. The input transform, FQ2, FQ4 and FQ6 code sections remained byte-identical when the other six formats were added.

- [Instruction verification](verify_disassembly.py) compares raw streams through `nvdisasm` and ELF code through `cuobjdump`. It checks every instruction address, encoding, operand and corresponding issue-control field. The ten projection programs contain 4,942 instructions including tails.
- [The vector check](verify_vectors.py) runs the cuobjdump output on a CPU warp interpreter. Each half gets its own stream, scales, output signs and optional mask. The 18 halves total 2,432 outputs. The largest relative L2 error against the synthetic C++ vectors was 1.20e-6, within the 1e-4 limit. Rotating the outputs by one row failed every comparison. The metric applies per die, not per value.
- [Launch checks](verify_launch.py) use the emitted banks to run those 18 cases and nine unequal input and output grids. The results match direct interpreter launches bit for bit. The planner also rejects 81 malformed requests without output.
- [The output layer check](check_head.py) uses the real dimensions of one die's FQ6 `lm_head` slice. The CPU interpreter computed all 24 input blocks and the final 128 rows with a synthetic sparse stream. [The result](head.log) matched the Blood scalar reference bit for bit. This tests addressing and sizing without transferring a model or computing the other 1,023 output blocks.
- [Packed primitives](packed/lower.blood) are a separate set of six smaller experiments. They include packed byte affine and four-element dot operations, plus partial and affine FQ2 and FQ4 kernels. Six unit tests cover the format, validation and FP32 rounding. [The packed execution check](verify_packed.py) interprets the six disassembled programs (1,505 instructions) and compares 2,944 FP32 results bitwise with the Blood scalar implementation on reproducible fixtures, including empty tile loops. They have different arguments from v4c. The vector result above applies only to the projection family.

These checks do not establish that the driver can load the cubins, that the real chip accepts the instruction timing, or that hardware results and performance match the R470 worker.
