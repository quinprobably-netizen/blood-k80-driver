#!/usr/bin/env bash
# Stage only the Blood compiler and synthetic inputs in a private, offline build.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
exact=0
if [[ ${1:-} == "--exact" ]]; then exact=1; shift; fi
work=$(realpath -e "$1")
src=$root/layer2/fitq37/projection
(cd "$root/layer2" && grep '  sm37/' frozen.sha256 | sha256sum --strict --quiet -c -)
mkdir "$work/source" "$work/out"
cp -r "$root/layer2/sm37" "$src"/{workspace.blood,compiler} "$work/source/"
cp -r "$src/verify" "$work/"
cp "$root"/{camp2/pack.py,v4c/compare.py,qepler/oracle.py} "$work/"
if ((exact)); then
    cp "$root/qepler/emulate/fitq37.sha256" "$root/qepler/emulate/fitq37-compat.sha256" "$work/"
    bash "$root/box.sh" "$work" bash -ec '
        (cd verify/vectors && sha256sum --strict --quiet -c SHA256SUMS)
        (cd source && blood build --release compiler -o ../fitq37)
        (cd source && blood check compiler)
        mapfile -t names < <(./fitq37 compat | head -n 10)
        ./fitq37 cubin "${names[@]}" >out/qepler-compat.cubin
        sha256sum out/qepler-compat.cubin
        python3 -IB oracle.py --exact >expected.sha256
        cat expected.sha256
    '
else
    bash "$root/box.sh" "$work" bash -ec '
        (cd verify/vectors && sha256sum --strict --quiet -c SHA256SUMS)
        (cd source && blood build --release compiler -o ../fitq37)
        (cd source && blood check compiler)
        ./fitq37 cubin all >out/qepler.cubin
        sha256sum out/qepler.cubin
        python3 -IB oracle.py >expected.sha256
        cat expected.sha256
    '
fi
