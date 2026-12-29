#!/usr/bin/env bash
# The whole offline check of layer2/, in ../box.sh: no network, no /dev/dri, no /dev/nvidia*. About two minutes, so queue it:
#   ./check.sh
#   ./check.sh --release     the same, optimized
#   OUT=DIR ./check.sh --release  keep the verified userspace worker (no kernel or module)
#   ./check.sh --mutants     plant one mistake at a time and see that a test notices
# KERNEL=DIR is a Linux 7.4-rc7 tree for the nouveau patch. Without one that part is skipped, and it says so.
set -euo pipefail
if [[ -n ${OUT:-} && ( $# != 1 || ${1:-} != --release ) ]]; then
  echo 'OUT requires --release alone' >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-layer2.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/run"
cp -r "$here"/{workspace.blood,frozen.sha256,check.py,dispatch,sm37,submission,queue,drm_ffi,probes} "$work/run/"
bash "$here/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/check.py" "$@"
if [ "${1:-}" = --mutants ]; then bash "$here/nouveau-gk210/check.sh" --mutants; else bash "$here/nouveau-gk210/check.sh"; fi
if [ -n "$(find "$here" -name .blood -print -quit)" ]; then echo "a .blood store was left in $here" >&2; exit 1; fi
if [[ -n ${OUT:-} ]]; then
  mkdir -p "$OUT"
  install -m 700 "$work/run/real" "$OUT/drm_ffi"
  (cd "$OUT"; sha256sum drm_ffi > drm_ffi.sha256; sha256sum --strict -c drm_ffi.sha256)
  if [[ ${LAB:-0} == 1 ]]; then
    install -m 700 "$work/address-lab/real" "$OUT/drm_reuse_lab"
    (cd "$OUT"; sha256sum drm_reuse_lab > drm_reuse_lab.sha256; sha256sum --strict -c drm_reuse_lab.sha256)
  fi
fi
echo PASSED
