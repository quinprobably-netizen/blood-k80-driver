#!/usr/bin/env bash
# The offline check of ../worker/kv.blood, in ../../../box.sh on a private copy: no network, no device, no store in the checkout.
#   ./check.sh             types, and the tests of the tables on a card in the same process
#   ./check.sh --card      the real worker, drm_worker.c and the kernels' machine code on the simulated card
#   ./check.sh --edit      replace a suffix with both dies, the copy engine and no worker BAR1 access
#   ./check.sh --mutants   plants one mistake at a time and sees that a test notices
# With --visible in front, any except --edit has the tables in memory of the card instead of the computer's.
# Half a minute, eight minutes and 80 seconds on the desktop. The second belongs in a queue:
#   #       bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-kv/check.sh --card'
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer=$(dirname "$engine")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-kv.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer" && sha256sum --strict --quiet -c frozen.sha256)
mkdir -p "$work"/{drm_ffi,k80,projection}
cp -r "$layer"/{dispatch,sm37,submission,queue} "$layer"/fitq37/{projection/compiler,launch/planner} \
    "$engine"/{workspace.blood,buffers,execute,resident,decode,simulator} "$here"/{check.py,probe.blood} "$work/"
cp "$root"/k80/{format,reorder}.blood "$engine/format/package.blood" "$work/k80/"
cp "$layer"/drm_ffi/{drm_worker.c,drm_worker.h,linux_ops.c,linux_kernel.blood,fake_drm.c} "$engine"/worker/*.blood \
    "$engine"/lease/guard.{c,h} "$work/drm_ffi/"
cp "$engine/arithmetic/math.blood" "$work/execute/"
cp -r "$layer"/fitq37/projection/verify "$work/projection/"
bash "$root/box.sh" "$work" /usr/bin/python3 -uIB "$work/check.py" "$@"
if [ -n "$(find "$engine" -name .blood -print -quit)" ]; then echo "a .blood store was left in $engine" >&2; exit 1; fi
echo PASSED
