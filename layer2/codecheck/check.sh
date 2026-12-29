#!/usr/bin/env bash
# Standalone offline verifier proving byte-for-byte identity between:
#   - the .text.<kernel> sections extracted independently from the 4 complete SM_37 ELF cubins
#     produced by the frozen sm37.compile on the R470 Camp 2 probe path, and
#   - the 4 native Layer 2 submission code bodies (at QMD program_offset) for 256-lane Camp 2 launches.
# Invocable from any cwd. Runs fully sandboxed via ../../box.sh with scratch under $HOME/.cache/tmp.
#   ./check.sh            run with --dev builds (fast)
#   ./check.sh --release  run with --release builds
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "$0")" && pwd)
layer2=$(cd -- "$here/.." && pwd)
repo=$(cd -- "$layer2/.." && pwd)

mkdir -p "$HOME/.cache/tmp"
work=$(mktemp -d "$HOME/.cache/tmp/k80-codecheck.XXXXXXXX")
chmod 700 "$work"
trap 'rm -rf -- "$work"' EXIT

run_dir="$work/run"
mkdir -p "$run_dir/cubin_ws" "$run_dir/native_ws"

cp "$layer2/frozen.sha256" "$run_dir/frozen.sha256"
cp "$repo/camp2/probe/pointwise.blood" "$run_dir/camp2_pointwise.blood"
cp "$here/verify.py" "$run_dir/verify.py"

# Separate scratch workspace 1: R470 cubin emitter (sm37 ONLY, isolated from dispatch/submission)
cp -r "$layer2/sm37" "$run_dir/cubin_ws/sm37"
cp -r "$here/cubin_emit" "$run_dir/cubin_ws/cubin_emit"
printf 'Workspace { members: ["sm37", "cubin_emit"] }\n' > "$run_dir/cubin_ws/workspace.blood"

# Separate scratch workspace 2: Native Layer 2 submission + dispatch + Camp 2 256-lane launcher
cp -r "$layer2/sm37" "$run_dir/native_ws/sm37"
cp -r "$layer2/dispatch" "$run_dir/native_ws/dispatch"
cp -r "$layer2/submission" "$run_dir/native_ws/submission"
cp -r "$here/camp2_launch" "$run_dir/native_ws/camp2_launch"
printf 'Workspace { members: ["dispatch", "sm37", "submission", "camp2_launch"] }\n' > "$run_dir/native_ws/workspace.blood"

bash "$repo/box.sh" "$work" /usr/bin/python3 -IB "$run_dir/verify.py" "$@"

if [ -n "$(find "$here" -name .blood -print -quit)" ]; then
  echo "a .blood store was left in $here" >&2
  exit 1
fi
echo "PASSED"
