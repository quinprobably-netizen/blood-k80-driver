#!/usr/bin/env bash
# Build inside box.sh. Only export the fixed pilot after offline qualification.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
exact=0
while (($#)); do
    case $1 in
        --exact) exact=1 ;;
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
packages=${PACKAGES:?set PACKAGES to Debian 11 glibc-2.31 sysroot packages dir}
work=$(mktemp -d "$HOME/.cache/tmp/qepler-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
if ((exact)); then
    bash qepler/compiler.sh --exact "$work"
else
    bash qepler/compiler.sh "$work"
fi
mkdir -p "$work"/{tmp,debs,driver/probe}
while read -r _ file; do cp -- "$packages/$file" "$work/debs/"; done < bullseye/bullseye.txt
cp bullseye/{bullseye.txt,sysroot.sh,cc.sh,runtime_symbols.c,gate.py} abi.txt qepler/{qualify,test_probe}.py "$work/"
cp --parents cuda/*.{blood,c,h} k80/*.blood "$work/driver/"
echo 'Workspace { members: ["cuda", "k80", "probe"] }' > "$work/driver/workspace.blood"
cp --parents fake/*.[ch] "$work/driver/"
if ((exact)); then
    cp "$work/expected.blood" qepler/probe/package.blood qepler/probe/exact/main.blood camp2/probe/vectors.blood "$work/driver/probe/"
    bash box.sh "$work" python3 -IB qualify.py --exact
    cubin=qepler-compat.cubin
else
    cp "$work/expected.blood" qepler/probe/*.blood camp2/probe/vectors.blood "$work/driver/probe/"
    bash box.sh "$work" python3 -IB qualify.py
    cubin=qepler.cubin
fi
(cd "$work/out" && sha256sum k80 "$cubin" vectors.bin > SHA256SUMS && sha256sum SHA256SUMS)
if [[ -n ${OUT:-} ]]; then
    mkdir -m 700 -- "$OUT"
    cp "$work"/out/{k80,"$cubin",vectors.bin,SHA256SUMS} "$OUT/"
    (cd "$OUT" && sha256sum --strict -c SHA256SUMS)
fi
