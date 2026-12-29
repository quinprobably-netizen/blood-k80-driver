#!/usr/bin/env bash
# Builds the offline libcuda.so.1 that runs the Blood FITQ image on the CPU, from this checkout, in ../../box.sh.
# No network, no graphics card. About ten seconds.
#   qepler/emulate/build.sh OUT     writes OUT/libcuda.so.1, OUT/fitq37.cubin and the compiler OUT/fitq37
# The image has to be the pinned one. After a change to the compiler, put the digest that this prints into fitq37.sha256.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:?usage: build.sh OUT}
work=$(mktemp -d "$HOME/.cache/tmp/qepler-emulate.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work"/{blood,out}
(cd "$root/layer2" && grep '  sm37/' frozen.sha256 | sha256sum --strict --quiet -c -)
cp -r "$root/layer2/sm37" "$root/layer2/fitq37/projection/compiler" "$work/blood/"
echo 'Workspace { members: ["sm37", "compiler"] }' > "$work/blood/workspace.blood"
(cd "$root" && cp --parents abi.txt cuda/cu_abi.h fake/{fake_cuda.c,sm37_cpu.c,sm37_cpu.h} \
  qepler/emulate/{fitq37,fitq37-paired,fitq37-compat,fitq37-compat-paired}.sha256 "$work/")
bash "$root/box.sh" "$work" bash -euo pipefail -c '
  (cd blood && blood build --release fitq37.main -o ../out/fitq37)
  out/fitq37 cubin all > out/fitq37.cubin
  read -r pin _ < qepler/emulate/fitq37.sha256
  read -r got _ < <(sha256sum out/fitq37.cubin)
  if [[ $got != "$pin" ]]; then echo "this compiler gives the image $got, and fitq37.sha256 has $pin" >&2; exit 1; fi
  mapfile -t single_names < <(out/fitq37 kernels)
  mapfile -t pair_names < <(out/fitq37 pairs)
  if [[ ${#single_names[@]} -ne 10 || ${#pair_names[@]} -ne 10 ]]; then echo "expected 10 single and 10 paired default names" >&2; exit 1; fi
  out/fitq37 cubin "${single_names[@]}" "${pair_names[@]}" > out/fitq37-paired.cubin
  read -r paired_pin _ < qepler/emulate/fitq37-paired.sha256
  read -r paired_got _ < <(sha256sum out/fitq37-paired.cubin)
  if [[ $paired_got != "$paired_pin" ]]; then echo "this compiler gives the paired image $paired_got, and fitq37-paired.sha256 has $paired_pin" >&2; exit 1; fi
  mapfile -t compat_all < <(out/fitq37 compat)
  if [[ ${#compat_all[@]} -ne 20 ]]; then echo "expected 20 compat names" >&2; exit 1; fi
  out/fitq37 cubin "${compat_all[@]:0:10}" > out/fitq37-compat.cubin
  read -r compat_pin _ < qepler/emulate/fitq37-compat.sha256
  read -r compat_got _ < <(sha256sum out/fitq37-compat.cubin)
  if [[ $compat_got != "$compat_pin" ]]; then echo "this compiler gives the compat image $compat_got, and fitq37-compat.sha256 has $compat_pin" >&2; exit 1; fi
  out/fitq37 cubin "${compat_all[@]}" > out/fitq37-compat-paired.cubin
  read -r compat_paired_pin _ < qepler/emulate/fitq37-compat-paired.sha256
  read -r compat_paired_got _ < <(sha256sum out/fitq37-compat-paired.cubin)
  if [[ $compat_paired_got != "$compat_paired_pin" ]]; then echo "this compiler gives the compat paired image $compat_paired_got, and fitq37-compat-paired.sha256 has $compat_paired_pin" >&2; exit 1; fi
  { echo "{ global:"; grep -o "^cu[A-Za-z0-9_]*" abi.txt | sed "s/$/;/"; echo "k80_fake_driver; local: *; };"; } > exports
  clang -shared -fPIC -O2 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-value \
    "-DK80_BLOOD_CUBIN=$pin" "-DK80_BLOOD_PAIRED_CUBIN=$paired_pin" \
    "-DK80_BLOOD_COMPAT_CUBIN=$compat_pin" "-DK80_BLOOD_COMPAT_PAIRED_CUBIN=$compat_paired_pin" \
    fake/fake_cuda.c fake/sm37_cpu.c \
    -Wl,--version-script=exports -Wl,-soname,libcuda.so.1 -Wl,-z,now -Wl,-z,defs -lm -o out/libcuda.so.1
'
mkdir -p "$out"
install -m 755 "$work"/out/{fitq37,libcuda.so.1} "$out/"
install -m 644 "$work"/out/{fitq37.cubin,fitq37-paired.cubin,fitq37-compat.cubin,fitq37-compat-paired.cubin} "$out/"
(cd "$out" && sha256sum fitq37.cubin fitq37-paired.cubin fitq37-compat.cubin fitq37-compat-paired.cubin libcuda.so.1)
