#!/usr/bin/env bash
# Checks an image of the ten single-vector kernels before it goes to a card, in ../../box.sh: no network, no graphics card.
# Under a minute and a half with a release build, so queue it:
#   bash qepler/image/check.sh --release --faults
#   ./check.sh                  builds the compiler and checks what `fitq37 cubin all` writes
#   --compat                    checks the ten single-vector exact-order compat kernels (`fitq_compat_*`)
#   --release                   an optimized compiler
#   --image FILE                checks this file instead. The compiler still answers for the right numbers
#   --faults                    also plants 28 faults in the image, one at a time, and wants each noticed
#   --driver LIBRARY            also hands it to the linker in libnvidia-ptxjitcompiler.so.470.256.02, whose digest is known here
#   --table                     prints the shortest waits beside NVIDIA's
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
projection=$root/layer2/fitq37/projection
release=() image='' driver='' compat=0 more=()
while (($#)); do
  case $1 in
    --release) release=(--release) ;;
    --compat) compat=1; more+=(--compat) ;;
    --image) image=${2:?--image needs a file}; shift ;;
    --driver) driver=${2:?--driver needs a file}; shift ;;
    --faults | --table) more+=("$1") ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
work=$(mktemp -d "$HOME/.cache/tmp/qepler-image.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$here/nvidia" && sha256sum --strict --quiet -c SHA256SUMS)
if ((compat)); then
  (cd "$here/compat" && sha256sum --strict --quiet -c SHA256SUMS)
fi
mkdir -p "$work"/{build,host,qepler,layer2/fitq37/projection}
cp -r "$root/layer2/sm37" "$projection"/{workspace.blood,compiler} "$work/build/"
cp -r "$projection/verify" "$work/layer2/fitq37/projection/"
cp -r "$here" "$work/qepler/"
cp "$root"/cuda/{launch.c,cu_abi.h} "$work/host/"
if ((compat)); then
  cp "$here/compat/pins.sha256" "$work/pins"
else
  cp "$root/layer2/engine/check-fused/single.sha256" "$work/pins"
fi
if [[ -n $driver ]]; then
  cp "$driver" "$work/driver.so"
  echo "d78b5af512c2d488c1633660f22715f0022518592479fa74e8e6c30142e20463  $work/driver.so" | sha256sum --strict --quiet -c -
  more+=(--driver "$work/driver.so")
fi
if [[ -n $image ]]; then cp "$image" "$work/image.in"; fi
bash "$root/box.sh" "$work" /usr/bin/bash -euo pipefail -c '
  work=$1 release=$2 compat=$3; shift 3
  (cd "$work/build" && blood build compiler -o ../fitq37 $release >&2)
  clang -shared -fPIC -O1 -Wall -o "$work/host/launch.so" "$work/host/launch.c"
  if [[ ! -e $work/image.in ]]; then
    if ((compat)); then
      names=$("$work/fitq37" compat | head -n 10)
      "$work/fitq37" cubin $names > "$work/image.in"
    else
      "$work/fitq37" cubin all > "$work/image.in"
    fi
  fi
  exec /usr/bin/python3 -B "$work/qepler/image/check.py" "$work/image.in" --tool "$work/fitq37" --host "$work/host/launch.so" \
    --pins "$work/pins" --scratch "$work" "$@"
' check "$work" "${release[*]}" "$compat" "${more[@]}"
if [ -n "$(find "$here" -name __pycache__ -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
echo PASSED
