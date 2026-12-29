#!/usr/bin/env bash
# Link the patched driver with Kconfig-selected dependencies and real kernel exports.
# Only --guest boots or loads a module, in diskless QEMU inside box.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${KERNEL_TAR:?set KERNEL_TAR to a linux-7.4-rc7.tar.gz tarball}
case ${1:-} in
  "") profile=compact ;;
  --diagnostics) profile=diagnostics ;;
  --guest) profile=guest ;;
  *) echo "usage: bash link.sh [--diagnostics|--guest]" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
work=$(mktemp -d "$HOME/.cache/tmp/gk210-link.XXXXXXXX")
if [[ ${KEEP:-} == 1 ]]; then echo "kept $work"; else trap 'rm -rf -- "$work"' EXIT; fi
if [[ $profile == guest ]]; then
  cp "$here"/guest/{boot.sh,init.c} "$here"/../dist/{drm_ffi,drm_ffi.sha256} "$here/../preflight/checker.py" "$work/"
  (cd "$work"; sha256sum -c --strict drm_ffi.sha256 && sha256sum drm_ffi)
fi
cp --reflink=auto "$src" "$work/linux.tar.gz"
cp "$here/gk210-bringup.patch" "$work/"
bash "$here/../../box.sh" "$work" /usr/bin/bash -seu -o pipefail -- "$profile" <<'BUILD'
echo "GK210 link profile: $1"
echo 'cd2dcf0b09e287d82d400897db820882f87e7a3b4824d8ea58513e0d41a0f0e4  linux.tar.gz' | sha256sum -c -
sha256sum gk210-bringup.patch
tar -xzf linux.tar.gz --no-same-owner
cd linux-7.4-rc7
patch -s -p1 --fuzz=0 --no-backup-if-mismatch < ../gk210-bringup.patch
export KBUILD_BUILD_USER=blood KBUILD_BUILD_HOST=offline KBUILD_BUILD_TIMESTAMP='2026-12-27 00:00:00 UTC'
kbuild() { make -s -j8 ARCH=x86_64 LLVM=1 "$@"; }
kbuild tinyconfig
scripts/config -e 64BIT -e MODULES -e PRINTK -e MULTIUSER -e SYSFS -e PROC_FS -e KALLSYMS \
  -e PCI -e PCI_MSI -e PCIEPORTBUS -e PCIEAER -e ACPI -e IOMMU_SUPPORT -e INTEL_IOMMU -e AMD_IOMMU \
  -e IOMMU_DEFAULT_DMA_STRICT -d IOMMU_DEFAULT_DMA_LAZY -d IOMMU_DEFAULT_PASSTHROUGH \
  -e DRM -m DRM_NOUVEAU -e HWMON -d MODULE_SIG -d MODULE_COMPRESS -d DEBUG_INFO
if [ "$1" != compact ]; then
    scripts/config -d SLUB_TINY -e SLUB_DEBUG -e DEBUG_KERNEL -e PROVE_LOCKING -e DETECT_HUNG_TASK \
      -e KASAN -e KASAN_GENERIC -e KASAN_OUTLINE -d KASAN_INLINE \
      -e NET -e INET -e NETDEVICES -e NETCONSOLE -d ETHERNET -d WLAN -d WIRELESS
fi
if [ "$1" = guest ]; then
    scripts/config -e TTY -e SERIAL_8250 -e SERIAL_8250_CONSOLE -e BLK_DEV_INITRD -e BINFMT_ELF \
      -e POSIX_TIMERS -e FUTEX -e SHMEM -e MEMFD_CREATE -e TMPFS -e EPOLL -e UNIX -e CPU_FREQ -m DRM_VGEM
fi
kbuild olddefconfig
if [ "$1" != compact ]; then
    for feature in DETECT_HUNG_TASK PROVE_LOCKING LOCKDEP KASAN KASAN_GENERIC NETCONSOLE; do
        grep -x "CONFIG_$feature=y" .config || { echo "missing: $feature" >&2; exit 1; }
    done
fi
if [ "$1" = guest ]; then
    grep -x CONFIG_DRM_VGEM=m .config
    for feature in SERIAL_8250_CONSOLE BLK_DEV_INITRD BINFMT_ELF FUTEX MEMFD_CREATE CPU_FREQ; do
        grep -qx "CONFIG_$feature=y" .config || { echo "missing: $feature" >&2; exit 1; }
    done
fi
for feature in X86_64 PCI PCIEAER INTEL_IOMMU AMD_IOMMU IOMMU_DEFAULT_DMA_STRICT HWMON DRM; do
    grep -qx "CONFIG_$feature=y" .config || { echo "missing: $feature" >&2; exit 1; }
done
grep -x CONFIG_DRM_NOUVEAU=m .config
for feature in DRM_TTM DRM_EXEC DRM_GPUVM DRM_SCHED; do grep -Ex "CONFIG_$feature=[ym]" .config; done
sha256sum .config
echo "Linking the test kernel and modules with strict modpost"
kbuild vmlinux modules 2>&1 | tee ../build.log
if grep -iE '(warning|error):|undefined!|undefined symbol' ../build.log; then exit 1; fi
module=drivers/gpu/drm/nouveau/nouveau.ko
test -s vmlinux && test -s "$module" && test -s Module.symvers
test "$(modinfo -F name "$module")" = nouveau
llvm-nm "$module" > ../linked
grep -E ' [rdR] nvf2_chipset$' ../linked
grep -aFq 'NvGrTrapKill' "$module"
# Reject unexported strong imports even if a host has overridden modpost's policy.
awk '$1=="U" {print $2}' ../linked | sort -u > ../needs
cut -f2 Module.symvers | sort -u > ../exports
comm -23 ../needs ../exports > ../unresolved
if [ -s ../unresolved ]; then cat ../unresolved; exit 1; fi
test -s ../needs
printf 'resolved imports: %s\n' "$(wc -l < ../needs)"
modinfo -F vermagic "$module"
modinfo -F depends "$module"
sha256sum "$module" vmlinux
echo "PASS linked GK210 nouveau against the test kernel, host unchanged"
if [ "$1" = guest ]; then
    kbuild bzImage
    cd ..
    bash boot.sh
fi
BUILD
