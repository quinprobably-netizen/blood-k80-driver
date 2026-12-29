#!/usr/bin/env bash
# The worker with its streams in memory of the cards, offline: the real program and drm_worker.c over fake_drm.c and the simulated card,
# in ../../../box.sh on a private copy. No network, no device, no store in the checkout. The copy differs from the worker in one
# line, which asks for the weights and some room for a cache on die 0, or for that room alone, filled by the CPU or by the cards. One
# more copy has a buffer of its own where the cards' copies go through, so that the addresses are the same in both.
#   ./check.sh             answers, limits, and a fault in every call
#   ./check.sh --mutants   plant one mistake at a time and see that one of these notices
# Queue it:
#   bash layer2/engine/check-video/check.sh
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer=$(dirname "$engine")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-video.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer" && sha256sum --strict --quiet -c frozen.sha256)
mkdir -p "$work"/{drm_ffi,k80,projection}
cp -r "$layer"/{dispatch,sm37,submission,queue} "$layer"/fitq37/{projection/compiler,launch/planner} \
    "$engine"/{workspace.blood,buffers,execute,resident,decode,simulator,footprint.py} "$here/check.py" "$work/"
cp "$root"/k80/{format,reorder}.blood "$engine/format/package.blood" "$work/k80/"
cp "$layer"/drm_ffi/{drm_worker.c,drm_worker.h,linux_ops.c,linux_kernel.blood,fake_drm.c} "$engine"/worker/*.blood "$engine"/lease/guard.{c,h} "$work/drm_ffi/"
cp "$engine/arithmetic/math.blood" "$work/execute/"
cp -r "$layer"/fitq37/projection/verify "$work/projection/"
bash "$root/box.sh" "$work" /usr/bin/python3 -uIB "$work/check.py" "$@"
if [ -n "$(find "$engine" -name .blood -print -quit)" ]; then echo "a .blood store was left in $engine" >&2; exit 1; fi
echo PASSED
