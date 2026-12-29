#!/usr/bin/env bash
# The offline check of the fused kernels, in ../../../box.sh: no network, no graphics card, a private copy.
#   #     bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-fused/check.sh --release'
#   ./check.sh                  the same on an unoptimized compiler
#   ./check.sh --mutants        take out one instruction at a time, shorten one wait at a time, break the compiler
#   ./check.sh --text PROGRAM   the code as a cuobjdump listing, for qlinic
#   CUDA_BIN=DIR ./check.sh --renew   pairs.tsv anew after a change to the code, with nvdisasm and cuobjdump (CUDA 11.4) from DIR
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
layer2=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-fused.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer2" && grep '  sm37/' frozen.sha256 | sha256sum --strict --quiet -c -)
mkdir "$work/run"
cp -r "$layer2/sm37" "$layer2"/fitq37/projection/{workspace.blood,compiler,verify} "$here"/{fused.py,pairs.tsv,single.sha256} "$work/run/"
(cd "$work/run/verify/vectors" && sha256sum --strict --quiet -c SHA256SUMS)
if [[ ${1:-} == --renew ]]; then
    mkdir "$work/cuda"
    install -m 700 "${CUDA_BIN:?the folder of nvdisasm and cuobjdump}"/{nvdisasm,cuobjdump} "$work/cuda/"
    bash "$layer2/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/fused.py" --renew "$work/cuda" "$work/pairs.tsv"
    install -m 644 "$work/pairs.tsv" "$here/pairs.tsv"
    exit
fi
bash "$layer2/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/fused.py" "$@"
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
if [[ ${1:-} != --text ]]; then echo PASSED; fi
