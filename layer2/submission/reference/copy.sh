#!/usr/bin/env bash
# The words of ../copy.blood from NVIDIA's own driver, the last that knows the K80. Runs its functions for the copy engine in
# ../../../box.sh and compares what they send with ../copy_tests.blood. KERNEL is the folder of that name in the unpacked package
# NVIDIA-Linux-x86_64-470.256.02. Nothing of it stays here.
#   ./copy.sh KERNEL
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
kernel=$(cd "${1:?the kernel folder of NVIDIA-Linux-x86_64-470.256.02 is missing}" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-copy.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp "$kernel"/nvidia-uvm/{uvm_kepler_ce.c,uvm_push_macros.h,cla0b5.h,cla06f.h,cla06fsubch.h} "$kernel"/common/inc/{nvtypes.h,nvmisc.h,cpuopsys.h,xapi-sdk.h} "$here"/copy.{c,h} "$work/"
(cd "$work" && sha256sum --quiet -c "$here/copy.sha256")
# The rest of the driver, as far as these files want it, is in copy.h.
for name in uvm_hal uvm_push uvm_extern_decl uvm_forward_decl uvm_channel; do : > "$work/$name.h"; done
bash "$here/../../../box.sh" "$work" bash -c 'cc -std=gnu11 -Wall -Werror -Wno-unused-function -include copy.h copy.c -o copy && ./copy' > "$work/words"
[ -s "$work/words" ]
while IFS= read -r line; do
  echo "$line"
  grep -qF -- "$line" "$here/../copy_tests.blood" || { echo "FAILED: copy_tests.blood has other words" >&2; exit 1; }
done < "$work/words"
echo PASSED
