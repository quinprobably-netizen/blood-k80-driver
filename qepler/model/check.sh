#!/usr/bin/env bash
# Builds qmodel from this checkout and runs all of its offline checks in ../../box.sh: no network, no device nodes, NVIDIA's
# libraries masked. The driver is the emulator of ../emulate, which runs the kernels from their bytes.
#   bash qepler/model/check.sh [OPTION]...
#   --no-shapes   without the matrices of published size
#   --head        with the output head too, 262144 x 3072
#   --full-trace  replay the 40-layer synthetic trace at published dimensions
#   --exact-full-trace  replay the 40-layer synthetic trace in exact compat mode (matches C++ reference SHA-256 4fe73126...)
#   --expert-shapes  also try ten selected experts at the published projection dimensions
#   --release     also link for the K80 host, Debian 11, and run that file. PACKAGES is the folder that ../../bullseye wants
#   OUT=DIR       keep the binary and the scalar decoder there, and with --release the released file
# Until they are merged, k80/ and the emulator can come from other commits of this repository:
#   K80_REV=COMMIT EMULATE_REV=COMMIT
set -euo pipefail
umask 077
release= full= exact_full= experts= options=()
for arg in "$@"; do
    case $arg in
        --release) release=1 ;;
        --full-trace) full=1 ;;
        --exact-full-trace) exact_full=1 ;;
        --expert-shapes) experts=1 ;;
        --no-shapes | --head) options+=("$arg") ;;
        *) echo "usage: check.sh [--no-shapes | --head] [--release] [--full-trace] [--exact-full-trace] [--expert-shapes]" >&2; exit 2 ;;
    esac
done
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
packages=${PACKAGES:?set PACKAGES to Debian 11 glibc-2.31 sysroot packages dir}
work=$(mktemp -d "$HOME/.cache/tmp/qepler-model.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

# Complete trees, so that build.sh finds everything where it expects it.
tree() { # tree REV NAME: where that revision lies
    if [[ -z $1 ]]; then echo "$root"; return; fi
    mkdir "$work/$2"
    git -C "$root" archive "$1" | tar -x -C "$work/$2"
    echo "$work/$2"
}
k80=$(tree "${K80_REV:-}" k80-tree)
emulate=$(tree "${EMULATE_REV:-}" emulate-tree)
grep -q 'pub fn K80.open_qepler' "$k80/k80/device.blood" || { echo "k80/ has no open_qepler. Set K80_REV to a commit that has it" >&2; exit 2; }
[[ -f $emulate/qepler/emulate/build.sh ]] || { echo "no qepler/emulate. Set EMULATE_REV to a commit that has it" >&2; exit 2; }

box="$work/box"
mkdir -p "$box"/{tree/qmodel,emulate}
bash "$emulate/qepler/emulate/build.sh" "$box/emulate"
cp -r "$k80/cuda" "$k80/k80" "$root/layer2/engine/decode" "$root/layer2/sm37" "$root/layer2/fitq37/projection/compiler" "$box/tree/"
cp "$here"/{package,ring,ring_tests,card,card_tests,fixture_tests,beside,replay,progress,progress_tests,main}.blood "$here/progress.c" "$box/tree/qmodel/"
cp "$here/workspace.blood" "$box/tree/"
cp -r "$root/layer2/engine/published" "$here"/{verify,verify_progress,verify_serve,verify_pairs,progress,release,grouped}.py "$root/layer2/serve/wire.py" "$root/layer2/engine/check-decode/oracle.py" "$box/"
if [[ $full || $exact_full ]]; then
    cp "$root/layer2/engine/check-decode"/{published,reference}.py "$here/full_trace.py" "$box/"
fi
if [[ $full ]]; then touch "$box/.run-full"; fi
if [[ $exact_full ]]; then touch "$box/.run-exact-full"; fi
if [[ $release ]]; then
    cp -r "$box/tree" "$box/release-tree"
    mkdir "$box"/{debs,fake-source}
    while read -r _ file; do cp -- "$packages/$file" "$box/debs/"; done < "$root/bullseye/bullseye.txt"
    cp "$root"/bullseye/{bullseye.txt,sysroot.sh,cc.sh,runtime_symbols.c,gate.py} "$root/abi.txt" "$emulate/qepler/emulate/fitq37.sha256" "$emulate/qepler/emulate/fitq37-compat.sha256" "$box/"
    (cd "$emulate" && cp --parents cuda/cu_abi.h fake/{fake_cuda.c,sm37_cpu.c,sm37_cpu.h} "$box/fake-source/")
fi
# Nothing links without a library of this name. The binary asks for libcuda.so.1 and gets the emulator here.
mkdir -p "$box"/tree/cuda/link
grep -o '^cu[A-Za-z0-9_]*' "$root/abi.txt" | sed 's/.*/int &(void) { return 34; }/' > "$box/stub.c"

bash "$root/box.sh" "$box" bash -euo pipefail -c '
  (cd published && sha256sum --strict --quiet -c SHA256SUMS)
  clang -shared -fPIC -nostdlib -Wl,-soname,libcuda.so.1 -o tree/cuda/link/libk80_cuda_link.so stub.c
  if [[ -d release-tree ]]; then
    mkdir release-tree/cuda/link
    cp tree/cuda/link/libk80_cuda_link.so release-tree/cuda/link/
  fi
  cd tree
  blood check
  blood lint qmodel
  blood test qmodel/ring_tests.blood qmodel/card_tests.blood --engine vm
  LD_LIBRARY_PATH=$PWD/../emulate blood test qmodel/fixture_tests.blood qmodel/progress_tests.blood --engine native
  blood build --release qmodel.main -o ../qmodel-run
  blood build --release decode.main -o ../scalar
  cd ..
  python3 -uIB -c "import sys; sys.path.insert(0, \".\"); import verify; verify.main()" "$@"
  python3 -uIB -c "import sys; sys.path.insert(0, \".\"); import verify_progress; verify_progress.main()"
  python3 -uIB -c "import sys; sys.path.insert(0, \".\"); import verify_serve; verify_serve.main()"
  python3 -uIB -c "import sys; sys.path.insert(0, \".\"); import verify_pairs; verify_pairs.main()"
  if [[ -d release-tree ]]; then python3 -uIB -c "import sys; sys.path.insert(0, \".\"); import release; sys.exit(release.main())"; fi
  if [[ -f .run-full ]]; then python3 -uIB full_trace.py; fi
  if [[ -f .run-exact-full ]]; then python3 -uIB full_trace.py --exact; fi
' check "${options[@]}"

if [[ $experts ]]; then
    # Change only the private fixture generator after building and testing the unmodified binaries.
    # This keeps the same four small layers, with two ten-expert stages and real expert dimensions.
    sed -i 's/"moe_num_experts": 8/"moe_num_experts": 10/;s/"moe_num_experts_per_tok": 3/"moe_num_experts_per_tok": 10/;
            s/"moe_expert_latent_dim": 128/"moe_expert_latent_dim": 768/;s/"moe_expert_hidden_dim": 128/"moe_expert_hidden_dim": 4096/' \
        "$box/tree/decode/fixture.blood"
    bash "$root/box.sh" "$box" bash -ec '
        (cd tree && blood build --release decode.main -o ../wide)
        python3 -uIB -c "import sys; sys.path.insert(0, \".\"); import grouped; grouped.published()"
    '
fi

if [[ -n ${OUT:-} ]]; then
    mkdir -p "$OUT"
    install -m 700 "$box/qmodel-run" "$OUT/qmodel"
    install -m 700 "$box/scalar" "$OUT/decode"
    if [[ $release ]]; then install -m 700 "$box/release/qmodel" "$OUT/qmodel-bullseye"; fi
    (cd "$OUT" && sha256sum -- *)
fi
