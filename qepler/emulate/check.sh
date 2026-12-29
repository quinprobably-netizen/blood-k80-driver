#!/usr/bin/env bash
# The test of the offline CUDA library that runs the Blood FITQ image, in ../../box.sh: no network, no graphics card.
#   bash qepler/emulate/check.sh
#   ./check.sh --v4c       also builds the library with the CPU reference for NVIDIA's images, from the pinned local files
#   ./check.sh --mutants   plants mistakes in the interpreter and in the library
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/qepler-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{tmp,tree/cuda/link}
bash "$here/build.sh" "$work/out"
cp -r "$here" "$work/emulate"
cp -r "$root/layer2/fitq37/projection/verify" "$work/verify"
cp -r "$root"/{fake,cuda} "$work/"
cp "$root"/{abi.txt,v4c/compare.py,fake/cubin.py} "$work/"
cp -r "$root"/{cuda,k80} "$here/drive" "$work/tree/"
echo 'Workspace { members: ["cuda", "k80", "drive"] }' > "$work/tree/workspace.blood"
(cd "$work/verify/vectors" && sha256sum --strict --quiet -c SHA256SUMS)
if [[ " $* " == *" --v4c "* ]]; then
  audit=${AUDIT:?set AUDIT to local reference artifact directory}
  kit="$audit/fitq-everest/kit"
  mkdir "$work/reference"
  cp "$audit/fitq-projection-v4c-run/final/fitq_projection.cubin" "$work/v4c.cubin"
  cp "$kit/s30/kernel/fitq_projection.cubin" "$work/s30.cubin"
  cp "$kit"/grouped-cal/{fitq_projection.h,fitq_cpu.cpp,fitq_core.h} "$kit/scale-space/scale30.h" "$root/fake/s30_cpu.cpp" "$work/reference/"
  (cd "$work"; sha256sum --strict --quiet -c - <<'HASHES'
a77f868dc6b5727e68828c4fffc01f98f9842cddd477c8fd82a0c3f7d9ae1ef3  v4c.cubin
d4690718bad0eaffbf43a4f5aea160a7eae5d9f7aef2eb3338570a6f6d8d3076  s30.cubin
d96d5e18b412e34ff613f97100e1cbd71d38686e1914ad5444865c16238bbcdc  reference/fitq_projection.h
64be040350cb5cd296a633e3ffd87d4feec3b014566ca43c1b1115a9ddd23691  reference/fitq_core.h
82e1debc4876b7976d44d69827a14181be94775b4cd433997a8b64eebf71ad84  reference/fitq_cpu.cpp
bef0250dc106202d4fcbd37e42b248be089ea09aa48fa20f7e41a595641aaf1f  reference/scale30.h
HASHES
  )
fi
bash "$root/box.sh" "$work" bash -euo pipefail -c '
  flags=(-shared -fPIC -O2 -ffp-contract=off -Wall -Wextra -Werror)
  clang "${flags[@]}" fake/sm37_cpu.c -lm -o out/sm37.so
  { grep -o "^cu[A-Za-z0-9_]*" abi.txt; echo k80_fake_driver; } | sed "s/.*/int &(void) { return 34; }/" > tmp/stub.c
  clang -shared -fPIC -nostdlib -Wl,-soname,libcuda.so.1 tmp/stub.c -o tree/cuda/link/libk80_cuda_link.so
  (cd tree && blood check && blood lint && blood build --release drive.main -o ../out/drive)
  if [[ -d reference ]]; then
    mkdir out/both
    for f in fitq_cpu s30_cpu; do
      clang++ -c -fPIC -O2 -ffp-contract=off -std=c++17 -fno-exceptions -fno-rtti -Wno-unknown-pragmas "reference/$f.cpp" -o "tmp/$f.o"
    done
    clang "${flags[@]}" -Wno-unused-value -DK80_V4C_CPU -DK80_S30_CPU "-DK80_BLOOD_CUBIN=$(sha256sum < out/fitq37.cubin | cut -d" " -f1)" \
      fake/fake_cuda.c fake/sm37_cpu.c tmp/{fitq_cpu,s30_cpu}.o -lm -o out/both/libcuda.so.1
  fi
  exec /usr/bin/python3 -IB emulate/check.py "$@"
' check "$@"
if [ -n "$(find "$here" \( -name .blood -o -name __pycache__ -o -name link \) -print -quit)" ]; then echo "build output was left in $here" >&2; exit 1; fi
