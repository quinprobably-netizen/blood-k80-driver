#!/usr/bin/env bash
# Run from the private build directory, before box.sh masks the host.
set -euo pipefail
root=$1 audit=$2
kit=$audit/fitq-everest/kit
cp "$root"/s30/{ptx,pressure}.py "$kit/s30-parity/pack.cpp" "$kit/scale-space/scale30.h" "$audit/fitq-projection-v4/ptxsim.cpp" .
cp "$audit/fitq-projection-v4c-run/final/fitq_projection.ptx" v4c.ptx
cp "$kit/s30/kernel/fitq_projection.ptx" s30.ptx
sha256sum -c - <<'SOURCES'
58fdc2b350ab7b95c5067b0981f61e4d33c497d932aece084f28cec1fd6ef97b  ptxsim.cpp
4a73fd78d3cbb7b84d61c8db2d7348805323df844c1ca5004c6d7cc08ec963d9  v4c.ptx
1dc1cfa38399e0aec15c6dc666748a3fb38354ce42db986415086bb0aebdb737  s30.ptx
cdc10af5119beb1f0456fe4c6b7e8f0ff57db31d42b330c373af96a45a395944  pack.cpp
bef0250dc106202d4fcbd37e42b248be089ea09aa48fa20f7e41a595641aaf1f  scale30.h
SOURCES
