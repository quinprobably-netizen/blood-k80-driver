#!/usr/bin/env bash
# Only the local reference disassemblers use CUDA. They receive the emitted
# code and containers read-only. All compiler and verifier work is boxed.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-isa.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{packed,projection,out}
cp "$here"/packed/*.blood "$work/packed/"
(cd "$here/.."; sha256sum --strict --quiet -c frozen.sha256)
cp -r "$here"/projection/{compiler,verify} "$here"/launch/{workspace.blood,planner} "$here"/../{sm37,dispatch} "$work/projection/"
cp "$here"/{verify_disassembly.py,verify_vectors.py,verify_packed.py,verify_launch.py,check_head.py} "$work/"
vectors=${V4C_VECTORS:-$here/projection/verify/vectors}
mkdir "$work/vectors"
cp "$vectors"/{fq1p5,fq1p75,fq2,fq2p5,fq4,fq4p5,fq5,fq5p5,fq6}.txt "$work/vectors/"
box="$here/../../box.sh"
bash "$box" "$work" bash -eu <<'BUILD'
cd packed
blood check
blood lint
blood test --engine native --release
blood build --release fitq37.main -o ./emit
for n in packed2_affine packed2_dot4 fq2_partial fq2_affine fq4_partial fq4_affine; do
    ./emit code "$n" > "../out/$n.bin"
    ./emit listing "$n" > "../out/$n.lst"
    ./emit cubin "$n" > "../out/$n.cubin"
done
cd ../projection
blood check
blood build --release fitq37.main -o ./emit
blood build --release planner.main -o ./plan
for n in fitq_input fitq_project_{fq1p5,fq1p75,fq2,fq2p5,fq4,fq4p5,fq5,fq5p5,fq6}; do
    ./emit code "$n" > "../out/$n.bin"
done
./emit cubin all > ../out/projection.cubin
BUILD
cuda() {
    podman run --pull=never --rm --network=none --cap-drop=all --security-opt=no-new-privileges \
        --read-only --entrypoint /bin/bash -v "$work/out:/input:ro" \
        docker.io/nvidia/cuda:11.4.3-devel-ubuntu20.04 -euc "$1"
}
cuda 'cd /input; for n in *.bin; do echo "Function : ${n%.bin}"; /usr/local/cuda-11.4/bin/nvdisasm -b SM37 -hex -ndf "$n"; done' > "$work/out/nvdisasm"
cuda 'cd /input; for n in *.cubin; do /usr/local/cuda-11.4/bin/cuobjdump -sass "$n"; done' > "$work/out/cuobjdump"
bash "$box" "$work" python3 -IB verify_disassembly.py
bash "$box" "$work" python3 -IB verify_vectors.py
bash "$box" "$work" python3 -IB verify_packed.py
bash "$box" "$work" python3 -IB check_head.py
if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$work/projection/emit" "$OUT/fitq37"
    install -m 700 "$work/projection/plan" "$OUT/fitq37-plan"
    install -m 700 "$work/packed/emit" "$OUT/fitq37-packed"
    (cd "$OUT"; sha256sum fitq37 fitq37-packed fitq37-plan > fitq37.sha256; sha256sum --strict -c fitq37.sha256)
fi
