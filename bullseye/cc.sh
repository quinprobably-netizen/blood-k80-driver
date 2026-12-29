#!/usr/bin/env bash
# The C compiler that Blood 0.0.19 gets as BLOOD_CC. Compiles against the Debian 11 headers, and
# repeats Blood's release link against the Debian 11 libraries.
#   BULLSEYE_ROOT   sysroot made by sysroot.sh
#   BULLSEYE_HOOKS  compiled runtime_symbols.c
set -euo pipefail
root=${BULLSEYE_ROOT:?} hooks=${BULLSEYE_HOOKS:?}
cc=(/usr/bin/clang --target=x86_64-linux-gnu --sysroot="$root"
    --gcc-install-dir="$root/usr/lib/gcc/x86_64-linux-gnu/10")
bad() { echo "bullseye/cc.sh: not a Blood 0.0.19 release recipe: $*" >&2; exit 65; }

case ${1-} in
    --version) exec "${cc[@]}" --version ;;
    -E) exec "${cc[@]}" -fPIC "$@" ;;
    -c) exec "${cc[@]}" -fPIC -fstack-protector-strong "$@" ;;
    @*) ;;
    *) bad "$@" ;;
esac

# @OBJECTS -o OUT, then Blood's fixed tail, then the -L and -l of the package's link stub.
[[ $# -ge 3 && $2 == -o ]] || bad "$@"
objects=${1#@} out=$3
shift 3
tail=(-Wl,--gc-sections -Wl,--build-id=none -Wl,-z,relro,-z,now -Wl,--push-state -Wl,--as-needed -lm
      -Wl,--pop-state -Wl,-z,pack-relative-relocs -Wl,-s)
for flag in "${tail[@]}"; do
    [[ ${1-} == "$flag" ]] || bad "${1-nothing} instead of $flag"
    shift
done
[[ $# == 2 && $1 == -L/*/link && $2 =~ ^-lk80_(cuda|nvml)_link$ ]] || bad "$@"
tmpdir=${TMPDIR:-/tmp}
tmpdir=${tmpdir%/}
while IFS= read -r object || [[ -n $object ]]; do
    [[ $object =~ ^\.blood/store-main/k2-objects/[oc][0-9a-f]{64}\.o$ ||
       $object =~ ^/tmp/\.blood-std-archive\.[^/]+/libblood_std-[0-9a-f]{64}\.a$ ||
       ( $object == "$tmpdir"/.blood-std-archive.*/libblood_std-*.a &&
         ${object#"$tmpdir"/.blood-std-archive.} =~ ^[^/]+/libblood_std-[0-9a-f]{64}\.a$ ) ]] || bad "linker input $object"
done < "$objects"

# Differences from Blood's own link: no DT_RELR, which needs glibc 2.36, the dlsym hooks, libpthread
# (part of libc only since 2.34), and the symbol table stays in for the gate to read.
exec "${cc[@]}" -fuse-ld=bfd -fPIE -pie "@$objects" "$hooks" -o "$out" \
    -Wl,--gc-sections -Wl,--build-id=none -Wl,-z,relro,-z,now,-z,nopack-relative-relocs \
    -Wl,--wrap=dlsym -Wl,--no-undefined -Wl,--as-needed "$@" -lm -lpthread
