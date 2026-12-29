#!/usr/bin/env bash
# The offline check of K80.open_qepler, in ../../box.sh: no network, no graphics card, a private copy.
#   bash k80/check-qepler/check.sh --release
#   ./check.sh             the same with an unoptimized compiler and driver
#   ./check.sh --mutants   plant one mistake at a time in the owner. Each has to be noticed
# It builds the image from layer2/fitq37/projection, so a change to that compiler shows here as another digest.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-qepler.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{tmp,run,driver}
(cd "$root/layer2" && grep '  sm37/' frozen.sha256 | sha256sum --strict --quiet -c -)
cp -r "$root/layer2/sm37" "$root"/layer2/fitq37/projection/{workspace.blood,compiler,verify} "$work/run/"
(cd "$work/run/verify/vectors" && sha256sum --strict --quiet -c SHA256SUMS)
(cd "$root" && cp --parents abi.txt check.py signatures.py cuda/*.{blood,c,h} k80/*.blood v4c/{package.blood,compare.py} \
    fake/fake_cuda.c k80/check-qepler/{check.py,driver.blood.in,fake.c} "$work/driver/")
bash "$root/box.sh" "$work" /usr/bin/python3 -B "$work/driver/k80/check-qepler/check.py" "$@"
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
echo PASSED
