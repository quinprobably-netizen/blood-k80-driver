#!/usr/bin/env bash
# The acceptance of parity at the published size, offline and in a private copy: release builds of `decode` and of the
# kernel compiler, and parity.py against the original engine. Allow an hour and 3 GB of disk, nearly all of it for the
# scalar decoder in Blood.
# usage: parity.sh CONFIG INDEX [RUN...]     OUT=DIR keeps the programs and all traces there
set -euo pipefail
umask 077
(( $# >= 2 )) || { echo "usage: parity.sh CONFIG INDEX [RUN...]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer=$(dirname "$engine")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-parity.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work"/{k80,run}
cp -r "$layer"/{sm37,fitq37/projection/compiler} "$engine"/{decode,check-decode} "$work/"
cp "$root"/fake/sm37_cpu.{c,h} "$work/check-decode/"
cp "$root"/k80/{format,reorder}.blood "$engine/format/package.blood" "$work/k80/"
echo 'Workspace { members: ["sm37", "compiler", "k80", "decode"] }' > "$work/workspace.blood"
cp -- "$1" "$work/config.json"
cp -- "$2" "$work/layout.txt"
shift 2
# From a file, as standard input would also be that of the programs in it.
cat > "$work/accept.sh" <<'BOX'
blood build --release decode.main -o ./decode-run
blood build --release fitq37.main -o ./fitq37
python3 -uIB check-decode/parity.py ./decode-run ./fitq37 config.json layout.txt run "$@"
BOX
bash "$root/box.sh" "$work" bash -eu accept.sh "$@"
if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$work/decode-run" "$OUT/fitq-decode"
    install -m 700 "$work/fitq37" "$OUT/"
    install -m 600 "$work"/run/*.bin "$OUT/"
fi
