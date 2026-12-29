#!/usr/bin/env bash
# Unpacks five pinned Debian 11 packages into a new folder that clang can link against. No package
# script ever runs. From driver/adapter/sysroot.sh in the 24 December research folder.
#   sysroot.sh PACKAGES NEW_ROOT
set -euo pipefail
umask 077
pins="$(cd -- "$(dirname -- "$0")" && pwd -P)/bullseye.txt"
packages=$(cd -- "${1:?usage: sysroot.sh PACKAGES NEW_ROOT}" && pwd -P)
mkdir -- "${2:?usage: sysroot.sh PACKAGES NEW_ROOT}"
root=$(cd -- "$2" && pwd -P)
cd "$packages"
sha256sum --strict --quiet -c "$pins"
while read -r _ file; do
    [[ $file =~ ^[a-z0-9][a-zA-Z0-9_+.-]+_amd64\.deb$ && -f $file && ! -L $file ]]
    parts=()
    if [[ $file == libgcc-10-dev_* ]]; then
        # The sanitizers in this package point at packages that aren't here. clang recognizes a GCC
        # folder by crtbegin.o, also for a PIE link.
        parts=(./usr/lib/gcc/x86_64-linux-gnu/10/{crtbegin.o,crtbeginS.o,crtendS.o,libgcc.a,libgcc_eh.a,libgcc_s.so})
    fi
    bsdtar -xOf "$file" data.tar.xz | bsdtar -xJf - -C "$root" --no-same-owner --no-same-permissions "${parts[@]}"
done < "$pins"
# Debian's absolute links expect / to be the target machine. Here they would reach into the build host.
cd "$root"
while IFS= read -r -d '' link; do
    target=$(readlink "$link")
    if [[ $target == /* ]]; then
        [[ $target == /lib/x86_64-linux-gnu/* ]]
        ln -sfn -- "$(realpath -ms --relative-to="$(dirname "$link")" ".$target")" "$link"
    fi
    [[ $(realpath -e "$link") == "$root"/* ]] || { echo "link leaves the sysroot: $link" >&2; exit 1; }
done < <(find ./lib ./lib64 ./usr/lib -type l -print0)
test -f lib64/ld-linux-x86-64.so.2
test -f usr/lib/x86_64-linux-gnu/Scrt1.o
test -f usr/lib/gcc/x86_64-linux-gnu/10/crtbeginS.o
