#!/usr/bin/env bash
# Only the private copy links the memfd test device. The production smoke test
# receives a nonexistent path, with all device nodes hidden by box.sh.
set -euo pipefail
umask 077
if (( $# )) && { [[ $1 != --with-serve ]] || [[ ${2:-} == --supervisor && -z ${3:-} ]]; }; then
    echo "usage: check.sh [--with-serve [--supervisor DIR] [TEST...]]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
layer=$(dirname "$here")
root=$(dirname "$layer")
work=$(mktemp -d "$HOME/.cache/tmp/k80-engine.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
(cd "$layer" && sha256sum --strict --quiet -c frozen.sha256)
mkdir -p "$work"/{drm_ffi,k80,projection}
cp -r "$layer"/{dispatch,sm37,submission,queue} "$layer"/fitq37/{projection/compiler,launch/planner,verify_vectors.py,verify_launch.py} \
    "$here"/{workspace.blood,buffers,execute,resident,decode,simulator,published,verify.py,verify_service.py} "$work/"
cp "$here"/{check-decode/oracle,footprint,test_footprint}.py "$work/"
cp "$root"/k80/{format,reorder}.blood "$here/format/package.blood" "$work/k80/"
cp "$layer"/drm_ffi/{drm_worker.c,drm_worker.h,linux_ops.c,linux_kernel.blood} "$here"/worker/*.blood "$work/drm_ffi/"
cp "$here"/lease/guard.{c,h} "$work/drm_ffi/"
cp "$here/arithmetic/math.blood" "$work/execute/"
cp -r "$layer"/fitq37/projection/verify "$work/projection/"
ln -s projection/verify/vectors "$work/vectors"
bash "$root/box.sh" "$work" bash -eu <<'BUILD'
(cd published && sha256sum --strict -c SHA256SUMS)
python3 -IB test_footprint.py
blood check
# The pointwise probes and in-memory test fixture loaders have separate entry points.
blood lint > lint.txt 2>&1 || {
    # Only accept a nonzero exit with known findings. Keep new diagnostics visible.
    grep -q 'warning lint' lint.txt || { cat lint.txt; exit 1; }
}
if grep -Ev '^(queue\.(Edge\.layout|Nouveau\.open|exchange)|submission\.Host\.prune|decode\.(Fixture\.load|Weights\.hold)): warning lint\[unwired_export\]|^(compiler/|sm37\.|decode[./]).*advice lint|^ok: 0 lint findings' lint.txt; then
    exit 1
fi
# The arithmetic cache is present only in this integrated workspace.
blood test drm_ffi/options.blood
blood test execute/math.blood --release
blood build --release drm_ffi.main -o ./real
blood build --release decode.main -o ./scalar
./scalar check published/config.json published/layout.txt
BUILD
cp "$layer/drm_ffi/fake_drm.c" "$work/drm_ffi/"
cp "$here/arithmetic/probe.blood" "$work/drm_ffi/"
sed -i '/^priv fn start(args: /a\    if args.len() == 1 \&\& args[0] == "tile-probe" { return provide { LinuxKernel("/fake/nouveau", CALL_LIMIT_MS, .None) } { tile_probe() } }' "$work/drm_ffi/main.blood"
sed -i 's/"linux_ops.c"/"fake_drm.c"/; s/"-DK80_SERVE_LEASE"/"-DK80_SERVE_LEASE", "-DFITQ_TEST_DEVICE"/' "$work/drm_ffi/package.blood"
bash "$root/box.sh" "$work" bash -eu <<'TEST'
blood build --release drm_ffi.main -o ./fake
python3 -uIB verify.py
python3 -uIB verify_service.py
TEST
if (( $# )); then
    shift
    # Supplying a supervisor adds handoff tests to the full suite. Only a
    # selection of individual tests should skip the worker's pacing checks.
    if (( $# == 0 )) || [[ $1 == --supervisor && $# == 2 ]]; then
        # Exercise pacing, lease expiry and a hung DRM call on this build.
        cp "$here/lease/check/service.py" "$work/verify_lease.py"
        bash "$root/box.sh" "$work" python3 -uIB verify_lease.py
    fi
    # Keep the instrumented worker private. The HTTP suite copies it and
    # the matching scalar decoder into its own isolated network namespace.
    bash "$layer/serve/check.sh" --engine "$work" "$@"
fi
if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$work/real" "$OUT/fitq-run"
    install -m 700 "$work/scalar" "$OUT/fitq-decode"
    (cd "$OUT" && sha256sum fitq-run fitq-decode > fitq-run.sha256 && sha256sum --strict -c fitq-run.sha256)
fi
