#!/usr/bin/env bash
# Compares pressure.py with the real package in ../../box.sh: no network, no device nodes, NVIDIA's libraries masked. The
# driver is the emulator of ../emulate and all weights are synthetic.
#   bash qepler/pressure/check.sh [OPTION]...
#   --cost      also counts and times the replay of the real program, as shipped and with legacy.patch. It needs a machine
#               without other work, so queue it with --bench
#   --routes    also runs the current scalar decoder over the 40-layer synthetic model. Its trace has to be the one
#               on record, and its stages those of routes.txt. 7 to 25 minutes on one processor, and 2.5 GB of disk
set -euo pipefail
umask 077
for arg in "$@"; do
    case $arg in
        --cost | --routes) ;;
        *) echo "usage: check.sh [--cost] [--routes]" >&2; exit 2 ;;
    esac
done
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/qepler-pressure.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

mkdir -p "$work"/{emulate,none,program/cuda/link,program/qmodel}
bash "$root/qepler/emulate/build.sh" "$work/emulate"
cp -r "$root"/{cuda,k80} "$root/layer2/engine/decode" "$root/layer2/sm37" "$root/layer2/fitq37/projection/compiler" "$work/program/"
cp "$root"/qepler/model/{package,ring,card,beside,replay,progress,main}.blood "$root/qepler/model/progress.c" "$work/program/qmodel/"
cp "$root/qepler/model/workspace.blood" "$work/program/"
# A driver that refuses every call. The programs are linked against it, and the probe runs with it.
grep -o '^cu[A-Za-z0-9_]*' "$root/abi.txt" | sed 's/.*/int &(void) { return 34; }/' > "$work/stub.c"
# The probe is the same package with another main.
cp -r "$work/program" "$work/probing"
sed -i '/^pub fn main() -> u8 {$/,$d' "$work/probing/qmodel/main.blood"
cp "$here/probe.blood" "$work/probing/qmodel/"
# The division model describes the original replay, not today's shared-state code.
mkdir "$work/legacy"
ln -s ../emulate "$work/legacy/emulate"
cp -r "$work/program" "$work/legacy/"
patch --batch --forward --fuzz=0 -s "$work/legacy/program/compiler/oracle.blood" "$here/legacy.patch"
cp -r "$root/layer2/engine/published" "$root/qepler/model/verify.py" "$here"/{pressure,test_pressure,measure,count}.py "$here"/{routes.txt,records.jsonl} "$work/"
cp "$root/layer2/engine/check-decode"/{oracle,published,reference}.py "$work/"

bash "$root/box.sh" "$work" bash -euo pipefail -c '
  (cd published && sha256sum --strict --quiet -c SHA256SUMS)
  clang -shared -fPIC -nostdlib -Wl,-soname,libcuda.so.1 -o none/libcuda.so.1 stub.c
  for link in $(find . -path "*/cuda/link"); do cp none/libcuda.so.1 $link/libk80_cuda_link.so; done
  (cd program && blood build --release qmodel.main -o ../qmodel-run && blood build --release decode.main -o ../scalar)
  (cd probing && blood check && blood lint qmodel/probe.blood && blood build --release qmodel.main -o ../probe)
  (cd legacy/program && blood check && blood test compiler/oracle_tests.blood && blood build --release qmodel.main -o ../qmodel-run)
  python3 -IB test_pressure.py -v
  for arg in "$@"; do python3 -uIB measure.py "$arg"; done
' check "$@"
