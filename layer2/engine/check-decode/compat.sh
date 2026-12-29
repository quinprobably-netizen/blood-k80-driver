#!/usr/bin/env bash
# The acceptance of `decode compat` at the published size, offline and in a private copy: its scalar functions over all
# FP32 numbers, a release build, and compat.py against the original engine. Allow ten minutes and 3 GB of disk.
# usage: compat.sh CONFIG INDEX [RUN...]     OUT=DIR keeps the program and both traces there
set -euo pipefail
umask 077
(( $# >= 2 )) || { echo "usage: compat.sh CONFIG INDEX [RUN...]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer=$(dirname "$engine")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-compat.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work"/{k80,libm,run}
cp -r "$layer"/{sm37,fitq37/projection/compiler} "$engine"/{decode,check-decode} "$work/"
cp "$root"/k80/{format,reorder}.blood "$engine/format/package.blood" "$work/k80/"
echo 'Workspace { members: ["sm37", "compiler", "k80", "decode"] }' > "$work/workspace.blood"
cp -- "$1" "$work/config.json"
cp -- "$2" "$work/layout.txt"
shift 2
# From a file, as standard input would also be that of the programs in it.
cat > "$work/accept.sh" <<'BOX'
python3 -IB check-decode/libm.py --all decode libm
blood build --release decode.main -o ./decode-run
python3 -uIB check-decode/compat.py ./decode-run config.json layout.txt run "$@"
BOX
bash "$root/box.sh" "$work" bash -eu accept.sh "$@"
if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$work/decode-run" "$OUT/fitq-decode"
    install -m 600 "$work"/run/{original,compat}.bin "$OUT/"
fi
