#!/usr/bin/env bash
# The offline check of the decoder kernels, in ../../../box.sh: no network, no graphics card, a private copy.
#   bash layer2/engine/check-math/check.sh --release
#   ./check.sh             the same on an unoptimized compiler
#   ./check.sh --mutants   take out one instruction at a time, shorten one wait at a time, break the compiler. About ten minutes
#   ./check.sh --text OP   the code as a cuobjdump listing, for qlinic. OP is dot, mix, scale, rank or gather
#   OUT=DIR ./check.sh     also keeps the program there, as decoder-math
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
layer2=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-math.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/run/decode
cp -r "$layer2/sm37" "$layer2"/fitq37/projection/{compiler,verify} "$here"/{tool,check.py} "$work/run/"
# The one file of the host's decoder that the kernels have to match, as a package of its own.
cp "$here/../decode/math.blood" "$work/run/decode/"
echo 'Package { name: "decode" }' > "$work/run/decode/package.blood"
echo 'Workspace { members: ["sm37", "compiler", "decode", "tool"] }' > "$work/run/workspace.blood"
bash "$layer2/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/check.py" "$@"
if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$work/run/decoder-math" "$OUT/decoder-math"
fi
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
if [[ ${1:-} != --text ]]; then echo PASSED; fi
