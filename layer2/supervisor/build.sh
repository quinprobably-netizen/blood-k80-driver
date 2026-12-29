#!/usr/bin/env bash
# build.sh OUTDIR: k80-supervisor and its SHA-256, built in ../../box.sh from a private copy. A few seconds.
set -euo pipefail
umask 077
out=${1:?usage: build.sh OUTDIR}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-supervisor-build.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
bash "$here/lay.sh" "$work"
bash "$here/../../box.sh" "$work" blood build --release supervisor.main -o ./k80-supervisor
mkdir -p "$out"
install -m 700 "$work/k80-supervisor" "$out/k80-supervisor"
(cd "$out" && sha256sum k80-supervisor > k80-supervisor.sha256 && sha256sum --strict -c k80-supervisor.sha256)
