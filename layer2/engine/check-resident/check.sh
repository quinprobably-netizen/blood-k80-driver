#!/usr/bin/env bash
# The offline check of ../resident, in ../../../box.sh: no network, no graphics card, a scratch copy. About six minutes, so queue it:
#   bash layer2/engine/check-resident/check.sh --release
#   ./check.sh             the same, tests not optimized
#   ./check.sh --mutants   plant one mistake at a time and see that a test notices
#   ./check.sh --index FILE   only ../footprint.py, with this index and the real bank
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
layer2=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-resident.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/run"
if [[ ${1:-} == --index ]]; then cp -- "${2:?the index is missing}" "$work/run/model.nano1"; fi
cp -r "$layer2"/{dispatch,sm37,submission,queue,drm_ffi} "$here"/../{buffers,resident} "$here"/{copier,stream,worker,index,workspace.blood,check.py} "$here/../footprint.py" "$work/run/"
cp "$layer2"/drm_ffi/{drm_worker.c,drm_worker.h,fake_drm.c} "$work/run/worker/"
bash "$layer2/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/check.py" "$@"
if [ -n "$(find "$here" "$here/../resident" -name .blood -print -quit)" ]; then echo "a .blood store was left in $here" >&2; exit 1; fi
echo PASSED
