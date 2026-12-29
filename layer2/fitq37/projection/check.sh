#!/usr/bin/env bash
# The offline check of the FITQ 2.0 kernels, in ../../../box.sh: no network, no graphics card. About a minute, so queue it:
#   bash layer2/fitq37/projection/check.sh --release
#   ./check.sh             the same on an unoptimized compiler
#   ./check.sh --mutants   take out one instruction at a time, shorten one wait at a time, break the compiler
#   NVDISASM=FILE ./check.sh --renew   what NVIDIA's disassembler (CUDA 11.4) reads in the code, after a change to it
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
layer2=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/fitq37.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer2" && grep '  sm37/' frozen.sha256 | sha256sum --strict --quiet -c -)
mkdir "$work/run"
cp -r "$layer2/sm37" "$here"/{workspace.blood,compiler,verify} "$work/run/"
(cd "$work/run/verify/vectors" && sha256sum --strict --quiet -c SHA256SUMS)
if [[ ${1:-} == --renew ]]; then
  install -m 700 "${NVDISASM:?the path of nvdisasm}" "$work/nvdisasm"
  bash "$layer2/../box.sh" "$work" /usr/bin/python3 -B "$work/run/verify/check.py" --nvdisasm "$work/nvdisasm" "$work/nvdisasm.txt"
  cp "$work/nvdisasm.txt" "$here/verify/nvdisasm.txt"
  exit
fi
bash "$layer2/../box.sh" "$work" /usr/bin/python3 -B "$work/run/verify/check.py" "$@"
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
echo PASSED
