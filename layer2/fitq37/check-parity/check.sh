#!/usr/bin/env bash
# The offline check of the projection that rounds like the original engine, in ../../../box.sh: no network, no graphics card.
# It changes a private copy of the compiler and leaves the one in ../projection alone. It needs GCC on the host, so it runs on the desktop:
#   bash layer2/fitq37/check-parity/check.sh --release
#   ./check.sh                  the same on an unoptimized compiler and without the shapes of the published model
#   ./check.sh --mutants        take out one instruction at a time, shorten one wait at a time, break the compiler
#   ./check.sh --decoder        the original engine with every projection done by these kernels, on small models with random weights
#   ./check.sh --published      the same with 40 layers in the shapes of the published model. Allow 3 GB of disk
#   ./check.sh --engine         planner, executor and scheduler of the engine with these programs, on their fake cards
#   ./check.sh --text PROGRAM   the code as a cuobjdump listing, for qlinic
#   CUDA_BIN=DIR ./check.sh --renew   programs.tsv anew after a change to the code, with nvdisasm and cuobjdump (CUDA 11.4) from DIR
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
layer2=$(cd "$here/../.." && pwd)
root=$(cd "$layer2/.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-parity-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer2" && grep '  sm37/' frozen.sha256 | sha256sum --strict --quiet -c -)
if [[ ${1:-} == --engine ]]; then
    # The worker now supports both orders. Each suite stages its own private copy.
    cd "$root"
    # Optimized, because each attempt of the executor's tests compiles its programs anew, and Blood stops a test after 30 seconds.
    bash layer2/engine/check-execute/check.sh --release
    bash layer2/engine/check-schedule/check.sh
    bash layer2/engine/check.sh
    exit
fi
mkdir -p "$work/run/fake"
cp -r "$layer2/sm37" "$layer2"/fitq37/projection/{workspace.blood,compiler,verify} "$layer2"/engine/check-fused/{fused.py,pairs.tsv,single.sha256} \
    "$layer2"/engine/check-decode/{reference,reference.py} "$layer2/engine/published/layout.txt" "$root/qepler/emulate/card.py" \
    "$here"/{parity.py,fp64.py,fp64.tsv,cpu.cc,programs.tsv} "$work/run/"
cp "$root"/fake/sm37_cpu.{c,h} "$work/run/fake/"
(cd "$work/run/verify/vectors" && sha256sum --strict --quiet -c SHA256SUMS)
(cd "$work/run/reference" && sha256sum --strict --quiet -c SHA256SUMS)
# Without a line of tolerance, so that a change to the compiler cannot go unnoticed here. A tree that has the patches keeps them.
grep -q 'fn build_compat' "$work/run/compiler/kernel.blood" || patch --quiet --fuzz=0 -d "$work/run" -p4 < "$here/compiler.patch"
grep -q F2F_WIDEN "$work/run/fake/sm37_cpu.c" || patch --quiet --fuzz=0 -d "$work/run" -p1 < "$here/interpreter.patch"
if [[ ${1:-} == --renew ]]; then
    mkdir "$work/cuda"
    install -m 700 "${CUDA_BIN:?the folder of nvdisasm and cuobjdump}"/{nvdisasm,cuobjdump} "$work/cuda/"
    bash "$root/box.sh" "$work" /usr/bin/python3 -IB "$work/run/parity.py" --renew "$work/cuda" "$work/programs.tsv"
    install -m 644 "$work/programs.tsv" "$here/programs.tsv"
    exit
fi
if [[ ${1:-} == --decoder || ${1:-} == --published ]]; then
    mkdir "$work"/run/{k80,empty}
    cp -r "$layer2"/engine/{decode,check-decode} "$work/run/"
    cp "$root"/k80/{format,reorder}.blood "$layer2/engine/format/package.blood" "$work/run/k80/"
    cp "$here"/decoder.{py,cc} "$work/run/check-decode/"
    echo 'Workspace { members: ["sm37", "compiler", "k80", "decode"] }' > "$work/run/workspace.blood"
    bash "$root/box.sh" "$work" bash -euc '
        cd run
        blood load .
        blood build --dev compiler -o fitq37
        ./fitq37 cubin $(./fitq37 compat) $(./fitq37 kernels) > kernels.cubin
        if [[ $1 == --decoder ]]; then blood build --dev decode.main -o decode-run; model=(decode-run); else model=(--published layout.txt); fi
        exec /usr/bin/python3 -uIB check-decode/decoder.py kernels.cubin fake empty "${model[@]}"' - "$1"
else
    bash "$root/box.sh" "$work" /usr/bin/python3 -IB "$work/run/parity.py" "$@"
fi
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
if [[ ${1:-} != --text ]]; then echo PASSED; fi
