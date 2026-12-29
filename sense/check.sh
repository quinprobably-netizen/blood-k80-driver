#!/usr/bin/env bash
# Offline test suite of the NVML binding and the supervisor. Nothing here can reach a driver: ../box.sh
# masks every host NVIDIA library and gives no network and no devices, and the test binary needs a
# symbol that only the fake library has.
#   ./check.sh             development build
#   ./check.sh --release   the build that would ship (run it as: ./check.sh --release)
#   ./check.sh --mutants   breaks the sources in several ways and sees that each is noticed
#   ./check.sh --mutants lease   only the ones with this in their name
# Needs the local CUDA 11.4.3 image for NVIDIA's own nvml.h, and REFERENCE, the folder with the Python
# sensors.py that `check` and `pace` were ported from.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)
reference=${REFERENCE:?set REFERENCE to local reference telemetry directory}
work=$(mktemp -d "$HOME/.cache/tmp/k80-sense.XXXXXXXX")
if [ -n "${KEEP:-}" ]; then echo "kept: $work"; else trap 'rm -rf -- "$work"' EXIT; fi
mkdir -p "$work"/{tmp,tree,reference,reader}
(cd "$here"; cp --parents workspace.blood nvml/*.{blood,c,h} supervisor/*.{blood,c} smoke/*.blood fake/{fake_nvml.c,hostpolicy.py} "$work/tree/")
cp "$here/check.py" "$root/nvml_abi.txt" "$root/signatures.py" "$work/"
cp "$root"/cuda/{launch.c,cu_abi.h} "$work/reader/"
cp "$reference/sensors.py" "$work/reference/"
podman run --pull=never --rm --network=none --cap-drop=all --security-opt=no-new-privileges \
  --entrypoint /bin/cat docker.io/nvidia/cuda:11.4.3-devel-ubuntu20.04 \
  /usr/local/cuda-11.4/targets/x86_64-linux/include/nvml.h > "$work/reference/nvml.h"
bash "$root/box.sh" "$work" /usr/bin/python3 -IB "$work/check.py" "$@"
