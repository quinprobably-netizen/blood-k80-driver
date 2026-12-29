#!/usr/bin/env bash
# The offline check of ../worker/scheduler.blood, in ../../../box.sh on a private copy: no network, no device, no store in the checkout.
#   ./check.sh             the tests of the scheduler on two simulated dies with one clock
#   ./check.sh --clock     the worker over fake_drm.c with a clock, including paired prompts and video weights
#   ./check.sh --mutants   plants one mistake at a time and sees that a test notices
# Queue the clock and mutation runs from the root of the repository.
#   #     bash -ec 'mkdir -p "$HOME/.cache/tmp"; bash layer2/engine/check-schedule/check.sh --clock'
# KEEP=DIR leaves the logs of --clock there.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer=$(dirname "$engine")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-schedule.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer" && sha256sum --strict --quiet -c frozen.sha256)
mkdir -p "$work"/{drm_ffi,k80,projection,logs}
cp -r "$layer"/{dispatch,sm37,submission,queue} "$layer"/fitq37/{projection/compiler,launch/planner} \
    "$engine"/{workspace.blood,buffers,execute,resident,decode,simulator} "$here/check.py" "$work/"
cp "$root"/k80/{format,reorder}.blood "$engine/format/package.blood" "$work/k80/"
cp "$layer"/drm_ffi/{drm_worker.c,drm_worker.h,linux_ops.c,linux_kernel.blood,fake_drm.c} "$engine"/worker/*.blood \
    "$engine"/lease/guard.{c,h} "$here/clock_card.c" "$work/drm_ffi/"
cp "$engine/arithmetic/math.blood" "$work/execute/"
cp -r "$layer"/fitq37/projection/verify "$work/projection/"
result=0
bash "$root/box.sh" "$work" /usr/bin/python3 -uIB "$work/check.py" "$@" || result=$?
if [[ -n ${KEEP:-} ]]; then mkdir -p "$KEEP" && cp -r "$work/logs/." "$KEEP/"; fi
if ((result)); then exit "$result"; fi
if [ -n "$(find "$engine" -name .blood -print -quit)" ]; then echo "a .blood store was left in $engine" >&2; exit 1; fi
echo PASSED
