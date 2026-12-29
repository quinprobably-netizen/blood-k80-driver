#!/usr/bin/env bash
# The test of the test card, in ../../../box.sh: no network, no graphics card. About three minutes, so queue it:
#   bash layer2/engine/simulator/check.sh
#   ./check.sh --blood     builds the Blood worker with the card, without it and as it ships, and compares them
#   ./check.sh --mutants   plants mistakes in device.py
# Build all three tools from this checkout. TOOLS=DIR explicitly selects existing fitq37 and fitq37-plan binaries.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
layer2=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-sim.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/run/projection" "$work/build/decode"
cp -r "$here" "$work/run/simulator"
cp -r "$layer2/fitq37/projection/verify" "$work/run/projection/"
cp -r "$layer2"/{workspace.blood,dispatch,sm37,submission,queue,drm_ffi} "$work/run/"
cp -r "$layer2"/{dispatch,sm37,fitq37/projection/compiler,fitq37/launch/planner,engine/check-math/tool} "$work/build/"
cp "$layer2/engine/decode/math.blood" "$work/build/decode/"
echo 'Package { name: "decode" }' > "$work/build/decode/package.blood"
echo 'Workspace { members: ["dispatch", "sm37", "compiler", "planner", "decode", "tool"] }' > "$work/build/workspace.blood"
programs=(decoder_math.main=decoder-math)
if [[ -n ${TOOLS:-} ]]; then
  cp "$TOOLS"/{fitq37,fitq37-plan} "$work/run/"
  if [[ -f $TOOLS/fitq37.sha256 ]]; then
    for tool in fitq37 fitq37-plan; do
      grep -E "^[0-9a-f]{64}  $tool$" "$TOOLS/fitq37.sha256" | (cd "$work/run" && sha256sum --strict --quiet -c -)
    done
  fi
else
  programs+=(fitq37.main=fitq37 planner.main=fitq37-plan)
fi
bash "$layer2/../box.sh" "$work" bash -ec 'cd build; for p in "$@"; do blood build --release "${p%=*}" -o "../run/${p#*=}"; done' build "${programs[@]}"
(cd "$work/run"; sha256sum fitq37 fitq37-plan decoder-math)
bash "$layer2/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/simulator/check.py" "$@"
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
echo PASSED
