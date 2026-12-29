#!/usr/bin/env bash
# Everything about ../decode, offline and in a private copy: types, lint, tests, a release build, and check.py with it.
# Then `decode compat` against the original engine and the math library, and `decode parity` against the instructions of the
# kernels, at a small size. compat.sh and parity.sh have the full one.
#   ./check.sh             all of that. The copy goes away at the end. OUT=DIR keeps the program there
#   ./check.sh --mutants   instead plants one mistake at a time in parity.blood and sees that a test notices
set -euo pipefail
umask 077
[[ $# == 0 || $* == --mutants ]] || { echo "usage: check.sh [--mutants]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer=$(dirname "$engine")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-decode.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work"/{k80,run,libm,compat-run,parity-run}
cp -r "$layer"/{sm37,fitq37/projection/compiler} "$engine"/{decode,check-decode} "$work/"
cp "$root"/k80/{format,reorder}.blood "$engine/format/package.blood" "$work/k80/"
cp "$root"/fake/sm37_cpu.{c,h} "$work/check-decode/"
echo 'Workspace { members: ["sm37", "compiler", "k80", "decode"] }' > "$work/workspace.blood"
if [[ $* == --mutants ]]; then
    bash "$root/box.sh" "$work" python3 -uIB check-decode/mutants.py
    exit
fi
bash "$root/box.sh" "$work" bash -eu <<'BOX'
(cd check-decode/reference && sha256sum --strict --quiet -c SHA256SUMS)
blood check
blood lint decode
# One of them takes 84 seconds on the Dell.
blood test decode --timeout 180
blood build --release decode.main -o ./decode-run
python3 -IB check-decode/check.py ./decode-run run
python3 -IB check-decode/libm.py decode libm
python3 -IB check-decode/check_compat.py ./decode-run compat-run
blood build --release fitq37.main -o ./fitq37
python3 -IB check-decode/check_parity.py ./decode-run ./fitq37 parity-run
BOX
if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$work/decode-run" "$OUT/fitq-decode"
fi
# A store in the sources would be another agent's problem.
left=$(find "$engine/decode" "$here" -name .blood -o -name __pycache__)
[[ -z $left ]] || { echo "left behind: $left" >&2; exit 1; }
