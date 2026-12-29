#!/usr/bin/env bash
# The offline check of ../execute and the launch planner alone, in ../../../box.sh on a private copy: no network, no device, no store in the checkout.
#   ./check.sh             check, lint and tests
#   ./check.sh --release   the tests optimized
#   ./check.sh --mutants   plant one mistake at a time in run.blood and the planner, and see that a test notices. About 25
#                          seconds per mistake on the Dell, so queue it:
#                          bash layer2/engine/check-execute/check.sh --mutants
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
engine=$(dirname "$here")
layer2=$(dirname "$engine")
work=$(mktemp -d "$HOME/.cache/tmp/k80-execute.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/run"
cp -r "$layer2"/{dispatch,sm37,submission,queue,frozen.sha256} "$layer2/fitq37/projection/compiler" \
  "$layer2/fitq37/launch/planner" "$engine"/{buffers,execute} "$here/check.py" "$work/run/"
echo 'Workspace { members: ["dispatch", "sm37", "submission", "queue", "compiler", "planner", "buffers", "execute"] }' > "$work/run/workspace.blood"
(cd "$work/run" && sha256sum --strict --quiet -c frozen.sha256)
bash "$layer2/../box.sh" "$work" /usr/bin/python3 -IB "$work/run/check.py" "$@"
if [ -n "$(find "$engine" -name .blood -print -quit)" ]; then echo "a .blood store was left in $engine" >&2; exit 1; fi
echo PASSED
