#!/usr/bin/env bash
# Links both K80 programs for the reference R470 host's Debian 11 (glibc 2.31) and refuses anything that wouldn't start there.
# Run it as: bullseye/check.sh
#   PACKAGES   folder with the five Debian packages pinned in bullseye.txt. Only read.
#   OUT        copy the accepted shipping binary (supervisor) into this folder
#   --camp2    build and test both qualification binaries and export the pinned fixtures too
# Everything happens in a temporary folder inside ../box.sh: no network, no devices, no NVIDIA library.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
packages=${PACKAGES:?set PACKAGES to Debian 11 glibc-2.31 sysroot packages dir}
audit=${AUDIT:?set AUDIT to local reference artifact directory}
work=$(mktemp -d "$HOME/.cache/tmp/k80-bullseye.XXXXXXXX")
if [ -n "${KEEP:-}" ]; then echo "kept: $work"; else trap 'rm -rf -- "$work"' EXIT; fi
mkdir -p "$work"/{tmp,debs,driver,sense,out,gc}
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --camp2 ) ]]; then echo 'usage: check.sh [--camp2]' >&2; exit 2; fi
if [[ $# -eq 0 ]]; then
    # Only the offline controller and its imports. Do not stage switch, off or a live plan.
    cp "$audit"/fitq-everest/kit/prefill-pace/v4.py "$work/gc/"
    cp "$audit"/fitq-generate-v1/guard.py "$work/gc/base_guard.py"
    cp "$audit"/fitq-generate-v1/sensors.py "$work/gc/"
    cp "$audit"/the legacy Python sensor loop "$work/gc/pace2.py"
    cp "$audit"/fitq-everest/kit/blood-lease-fixtures/vectors.json "$work/gc/"
    (cd "$work/gc" && echo '45b8647646c8074e5047e03a455096ee4bd244e43f38c67899192a2708089f57  vectors.json' | sha256sum -c -)
fi
while read -r _ file; do cp -- "$packages/$file" "$work/debs/"; done < "$here/bullseye.txt"
cp "$here"/{bullseye.txt,sysroot.sh,cc.sh,runtime_symbols.c,gate.py,lease.py} "$root"/{abi.txt,nvml_abi.txt,fake/clock.c} "$work/"
(cd "$root"; cp --parents workspace.blood cuda/*.{blood,c,h} k80/*.blood smoke/*.blood fake/{fake_cuda.c,cubin.py} "$work/driver/")
(cd "$root/sense"; cp --parents workspace.blood nvml/*.{blood,c,h} supervisor/*.{blood,c} smoke/*.blood fake/{fake_nvml.c,hostpolicy.py} "$work/sense/")
if [[ $# -eq 1 ]]; then
    bash "$root/camp2/stage.sh" "$root" "$audit" "$work"
fi
bash "$root/box.sh" "$work" /usr/bin/python3 -IB "$work/gate.py" "$@"
if [ -n "${OUT:-}" ]; then
    mkdir -p "$OUT"
    if [[ $# -eq 1 ]]; then
        (cd "$work/out" && sha256sum supervisor k80 v4c.cubin s30.cubin vectors.bin > SHA256SUMS)
        cp "$work"/out/{supervisor,k80,v4c.cubin,s30.cubin,vectors.bin,SHA256SUMS} "$OUT/"
        (cd "$OUT" && sha256sum -c SHA256SUMS)
    else
        cp "$work/out/supervisor" "$OUT/"
    fi
fi
