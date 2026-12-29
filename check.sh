#!/usr/bin/env bash
# Offline sandboxed verification suite for the 31-symbol Blood K80 driver and unified dual-die owner.
#   ./check.sh             full dev build suite
#   ./check.sh --release   full release build suite (run via: ./check.sh --release)
#   ./check.sh --mutants   deliberate-fault mutation suite
#   ./check.sh --v4c       also compare the reviewed GC vectors via the v4 CPU fallback
#   ./check.sh --s30       include --v4c and multi-transfer S30 metadata tests
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-blood-driver.XXXXXXXX")
if [ -n "${KEEP:-}" ]; then echo "kept: $work"; else trap 'rm -rf -- "$work"' EXIT; fi
mkdir -p "$work"/{tmp,driver}
if [[ " $* " == *" --s30 "* && " $* " != *" --v4c "* ]]; then set -- "$@" --v4c; fi
for arg in "$@"; do
  if [[ $arg == --v4c ]]; then
    audit=${AUDIT:?set AUDIT to local reference artifact directory}
    cp "$audit/fitq-projection-v4c-run/final/fitq_projection.cubin" "$work/v4c.cubin"
    kit="$audit/fitq-everest/kit"
    cp "$kit"/grouped-cal/{fitq_projection.h,fitq_cpu.cpp,fitq_core.h} "$work/"
    mkdir "$work/vectors"
    cp "$kit/blood-v4c-vectors/SHA256SUMS" "$work/"
    cp "$kit"/blood-v4c-vectors/vectors/*.txt "$work/vectors/"
    # v3 and v4 share entry names and sizes but use different stream layouts.
    (cd "$work"; sha256sum -c - <<'HASHES'
a77f868dc6b5727e68828c4fffc01f98f9842cddd477c8fd82a0c3f7d9ae1ef3  v4c.cubin
d96d5e18b412e34ff613f97100e1cbd71d38686e1914ad5444865c16238bbcdc  fitq_projection.h
64be040350cb5cd296a633e3ffd87d4feec3b014566ca43c1b1115a9ddd23691  fitq_core.h
82e1debc4876b7976d44d69827a14181be94775b4cd433997a8b64eebf71ad84  fitq_cpu.cpp
50ebb7e9954aafa03fcb9a5912f87fa79b788877e423e83dd9ffc2736284c930  SHA256SUMS
HASHES
      grep '  vectors/' SHA256SUMS | sha256sum -c -
    )
    mkdir "$work/driver/v4c"
    cp "$here"/v4c/*.{blood,py} "$work/driver/v4c/"
    if [[ " $* " == *" --s30 "* ]]; then
        cp "$kit/s30/kernel/fitq_projection.cubin" "$work/s30.cubin"
        cp "$kit/scale-space/scale30.h" "$kit/s30-parity/pack.cpp" "$here/s30/pressure.py" "$work/"
        (cd "$work"; sha256sum -c - <<'HASHES'
d4690718bad0eaffbf43a4f5aea160a7eae5d9f7aef2eb3338570a6f6d8d3076  s30.cubin
cdc10af5119beb1f0456fe4c6b7e8f0ff57db31d42b330c373af96a45a395944  pack.cpp
bef0250dc106202d4fcbd37e42b248be089ea09aa48fa20f7e41a595641aaf1f  scale30.h
HASHES
        )
    fi
  fi
done
(
  cd "$here"
  cp --parents abi.txt nvml_abi.txt check.py signatures.py workspace.blood \
     cuda/*.{blood,c,h} k80/*.blood smoke/*.blood fake/{fake_cuda.c,clock.c,cubin.py} "$work/driver/"
)
if [[ -d $work/driver/v4c ]]; then
    printf '%s\n' 'Workspace { members: ["cuda", "k80", "smoke", "v4c"] }' > "$work/driver/workspace.blood"
fi
bash "$here/box.sh" "$work" /usr/bin/python3 -IB "$work/driver/check.py" "$@"
