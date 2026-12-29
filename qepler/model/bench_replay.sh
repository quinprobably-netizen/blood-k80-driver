#!/usr/bin/env bash
# Times both comparisons of replay.blood on matrices of the published sizes, in ../../box.sh. No driver, no card, no worker.
#   bash qepler/model/bench_replay.sh
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/replay-bench.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

mkdir -p "$work"/{tree/qmodel,none}
cp -r "$root"/{cuda,k80} "$root/layer2/engine/decode" "$root/layer2/sm37" "$root/layer2/fitq37/projection/compiler" "$work/tree/"
cp "$here"/{package,ring,card,replay,progress}.blood "$here/progress.c" "$work/tree/qmodel/"
cp "$here/replay_bench.blood" "$work/tree/qmodel/main.blood"
cp "$here/workspace.blood" "$work/tree/"
cp -r "$root/layer2/engine/published" "$root/layer2/engine/check-decode/oracle.py" "$here"/{verify,bench_replay}.py "$work/"
# It needs a library of this name to link and to start. It never calls it.
mkdir -p "$work/tree/cuda/link"
grep -o '^cu[A-Za-z0-9_]*' "$root/abi.txt" | sed 's/.*/int &(void) { return 34; }/' > "$work/stub.c"

bash "$root/box.sh" "$work" bash -euo pipefail -c '
  clang -shared -fPIC -nostdlib -Wl,-soname,libcuda.so.1 -o none/libcuda.so.1 stub.c
  cp none/libcuda.so.1 tree/cuda/link/libk80_cuda_link.so
  (cd tree && blood check && blood build --release qmodel.main -o ../replay-bench)
  grep -m1 "model name" /proc/cpuinfo
  LD_LIBRARY_PATH=$PWD/none python3 -uIB bench_replay.py
'
