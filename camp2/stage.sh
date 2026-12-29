#!/usr/bin/env bash
# Called by bullseye/check.sh --camp2 before entering the isolated build.
set -euo pipefail
root=$1 audit=$2 work=$3
kit=$audit/fitq-everest/kit
cd "$work"
bash "$root/s30/stage.sh" "$root" "$audit"
cp "$root/fake/s30_cpu.cpp" .
cp "$root/camp2"/{pack,qualify}.py "$root/v4c/compare.py" .
cp "$root/camp2/profile.blood" sense/supervisor/
mkdir driver/probe driver/sm37 vectors
cp "$root/camp2/workspace.blood" driver/
cp "$root"/camp2/probe/*.blood driver/probe/
cp "$root"/layer2/sm37/*.blood driver/sm37/
(cd driver; grep '  sm37/' "$root/layer2/frozen.sha256" | sha256sum -c -)
cp "$kit/lean-run/frank_guard.py" .
cp "$audit/fitq-pace-v2/sensors.py" pace2.py
cp "$audit/fitq-projection-v4c-run/final/fitq_projection.cubin" out/v4c.cubin
cp "$kit/s30/kernel/fitq_projection.cubin" out/s30.cubin
cp "$kit"/grouped-cal/{fitq_projection.h,fitq_cpu.cpp,fitq_core.h} .
cp "$kit/blood-v4c-vectors/SHA256SUMS" .
cp "$kit"/blood-v4c-vectors/vectors/*.txt vectors/
sha256sum -c - <<'HASHES'
e8d8cbdc284b3b714dc680a4fb41f33bdac4d4412321a9dac8e95a541c1d8578  frank_guard.py
9a6d692d0c12e811aa35142e75bde7f6ea708c7ce6caeabae38fb23c360bf888  pace2.py
a77f868dc6b5727e68828c4fffc01f98f9842cddd477c8fd82a0c3f7d9ae1ef3  out/v4c.cubin
d4690718bad0eaffbf43a4f5aea160a7eae5d9f7aef2eb3338570a6f6d8d3076  out/s30.cubin
d96d5e18b412e34ff613f97100e1cbd71d38686e1914ad5444865c16238bbcdc  fitq_projection.h
64be040350cb5cd296a633e3ffd87d4feec3b014566ca43c1b1115a9ddd23691  fitq_core.h
82e1debc4876b7976d44d69827a14181be94775b4cd433997a8b64eebf71ad84  fitq_cpu.cpp
50ebb7e9954aafa03fcb9a5912f87fa79b788877e423e83dd9ffc2736284c930  SHA256SUMS
HASHES
grep '  vectors/' SHA256SUMS | sha256sum -c -
