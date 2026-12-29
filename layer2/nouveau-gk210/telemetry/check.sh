#!/usr/bin/env bash
# Is README.md right about the pinned source, does gate.py refuse it for the reasons it gives, and would a change be noticed?
# Offline: no card, no module is loaded, and the Linux tree is only read.
#   ./check.sh             15 seconds. KERNEL=DIR is a Linux 7.4-rc7 tree that has been built once
#   ./check.sh --mutants   a minute. Plants false sources and other changes. The gate has to refuse them all, the tests have to notice
# A pass says that the refusal is justified. It never says that telemetry works.
set -euo pipefail
shopt -s inherit_errexit
here=$(cd "$(dirname "$0")" && pwd)
kernel=${KERNEL:?set KERNEL to a linux-7.4-rc7 source tree}
patch=$here/../gk210-bringup.patch
sub=drivers/gpu/drm/nouveau
case "${1:-}" in ''|--mutants) ;; *) sed -n '4,5s/^# *//p' "$0" >&2; exit 2 ;; esac
[ -f "$kernel/$sub/nouveau_hwmon.c" ] || { echo "there is no Linux source in $kernel (set KERNEL=DIR)" >&2; exit 1; }
work=$(mktemp -d "$HOME/.cache/tmp/k80-telemetry.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

gate() { python3 -IB "$here/gate.py" "$@"; }
# The command ends with this status and says this text.
expect() { # STATUS TEXT COMMAND...
  local want=$1 text=$2 status=0
  shift 2
  "$@" > "$work/out" 2>&1 || status=$?
  if [ "$status" != "$want" ] || ! grep -qF -- "$text" "$work/out"; then
    cat "$work/out" >&2
    echo "status $status, and $want was expected, with the text: $text" >&2
    exit 1
  fi
}
copy() { mkdir -p "$1/drivers/gpu/drm" "$1/drivers/hwmon" "$1/include/linux"; cp -r "$kernel/$sub" "$1/drivers/gpu/drm/"
  cp "$kernel/drivers/hwmon/hwmon.c" "$1/drivers/hwmon/"; cp "$kernel"/include/linux/hwmon{,-sysfs}.h "$1/include/linux/"; }

# ---- what README.md quotes

anchors=0
while IFS=$'\t' read -r file line text; do
  case $file in drivers/*|include/*|Documentation/*) path=$kernel/$file ;; *) path=$kernel/$sub/$file ;; esac
  sed -n "${line}p" "$path" | grep -qF -- "$text" || { echo "README.md: $file:$line does not say: $text" >&2; exit 1; }
  anchors=$((anchors + 1))
done < <(sed -n 's/^| `\([^`:]*\):\([0-9]*\)` | `\(.*\)` |.*/\1\t\2\t\3/p' "$here/README.md")
[ "$anchors" -ge 20 ] || { echo "README.md: only $anchors quotes found" >&2; exit 1; }
echo "README.md: $anchors lines of Linux 7.4-rc7 are where it says"

# ---- what the gate says

expect 3 'REFUSED' gate "$kernel" "$patch"
diff "$here/report.txt" "$work/out" || { echo "gate.py no longer says what is in report.txt" >&2; exit 1; }
echo "gate.py: refuses the pinned source with the patch, for the reasons in report.txt"

expect 2 'usage' gate
expect 3 'chipset 0xf2 is unknown to this source' gate "$kernel"
mkdir "$work/empty"
expect 1 'NO ANSWER' gate "$work/empty" "$patch"
expect 1 'NO ANSWER' gate "$work/nowhere" "$patch"
expect 1 'NO ANSWER' gate "$kernel" "$work/no.patch"
expect 1 'NO ANSWER' gate "$kernel" "$patch" "$patch"
: > "$work/nothing.patch"
expect 1 'NO ANSWER' gate "$kernel" "$patch" "$work/nothing.patch"
echo "gate.py: no answer without a tree, without a patch, or with one that does not apply"

copy "$work/tree"
patch -s -d "$work/tree" -p1 --fuzz=0 --no-backup-if-mismatch < "$patch"

# ---- every place where nouveau makes something for user space to read, whatever the options of the kernel are

ways() { # DIRECTORY
  local n='[a-z0-9_]*' calls
  calls="${n}hwmon_device_register$n|debugfs_create_$n|drm_debugfs_(create|add)$n|(devm_)?device_(create|add_group)$n|sysfs_(create|add|merge)_$n"
  calls+="|driver_create_file|kobject_$n|proc_create$n|misc_register|cdev_$n|${n}register_chrdev$n|genl_$n|netlink_$n|drm_ras$n|perf_pmu_register"
  calls+="|edac_$n|dev_coredump$n|relay_open|drm_dev_wedged_event|show_fdinfo|${n}(backlight|led|thermal|power_supply)${n}_register$n"
  calls+="|i2c_(bit_)?add_$n|i2c_new_$n|iio_$n|nvmem_$n|[A-Z_]*(DEVICE|BIN|DRIVER)_ATTR[A-Z_]*|__ATTR[A-Z_]*|ATTRIBUTE_GROUPS|(TRACE|DEFINE)_EVENT"
  (cd "$1/$sub"; grep -rowE "$calls" --include='*.[ch]' . | LC_ALL=C sort -u)
}
cat > "$work/known" <<'E'
./dispnv04/i2c/ch7006_drv.c:i2c_add_driver
./dispnv04/i2c/sil164_drv.c:i2c_add_driver
./dispnv04/i2c/sil164_drv.c:i2c_new_client_device
./dispnv04/nouveau_i2c_encoder.c:i2c_new_client_device
./dispnv50/crc.c:debugfs_create_dir
./dispnv50/crc.c:debugfs_create_file
./nouveau_backlight.c:backlight_device_register
./nouveau_debugfs.c:debugfs_create_dir
./nouveau_debugfs.c:debugfs_create_file
./nouveau_debugfs.c:drm_debugfs_create_files
./nouveau_hwmon.c:SENSOR_DEVICE_ATTR
./nouveau_hwmon.c:hwmon_device_register_with_info
./nouveau_led.c:led_classdev_register
./nvkm/subdev/gsp/rm/r535/gsp.c:debugfs_create_blob
./nvkm/subdev/gsp/rm/r535/gsp.c:debugfs_create_dir
./nvkm/subdev/i2c/auxch.c:i2c_add_adapter
./nvkm/subdev/i2c/bus.c:i2c_add_adapter
./nvkm/subdev/i2c/bus.c:i2c_bit_add_bus
./nvkm/subdev/therm/ic.c:i2c_new_client_device
E
ways "$work/tree" | diff "$work/known" - || { echo "nouveau shows something in a place that is not on the list" >&2; exit 1; }
echo "nouveau makes files and devices in $(cut -d: -f1 "$work/known" | sort -u | wc -l) source files, all of them known"

if [ "${1:-}" = --mutants ]; then
  # A second patch on top of gk210-bringup.patch. FILE SED, as often as needed.
  plant() {
    local name=$1 file; shift
    rm -rf "$work/a" "$work/b"; mkdir -p "$work/a/$sub" "$work/b/$sub"
    while [ $# -gt 0 ]; do
      file=$sub/$1
      if [ ! -e "$work/b/$file" ]; then mkdir -p "$work/a/${file%/*}" "$work/b/${file%/*}"; cp "$work/tree/$file" "$work/a/$file"; cp "$work/tree/$file" "$work/b/$file"; fi
      cp "$work/b/$file" "$work/before"; sed -i "$2" "$work/b/$file"
      if cmp -s "$work/before" "$work/b/$file"; then echo "$name: the change was not planted" >&2; exit 1; fi
      shift 2
    done
    (cd "$work"; diff -ru a b > planted.patch || [ $? = 1 ])
  }
  refused() { # NAME TEXT FILE SED...
    local name=$1 text=$2; shift 2
    plant "$name" "$@"
    expect 3 "$text" gate "$kernel" "$patch" "$work/planted.patch"
    grep -q '^REFUSED' "$work/out" && grep -q 'NOT AUDITED' "$work/out" || { cat "$work/out" >&2; echo "$name: not refused as unread" >&2; exit 1; }
    echo "refused: $name"
  }
  no_answer() { # NAME FILE SED...
    local name=$1; shift
    plant "$name" "$@"
    expect 1 'NO ANSWER' gate "$kernel" "$patch" "$work/planted.patch"
    if grep -q 'REFUSED' "$work/out"; then cat "$work/out" >&2; echo "$name: refused and no answer at once" >&2; exit 1; fi
    echo "no answer: $name"
  }
  hwmon=nouveau_hwmon.c l2=nvkm/subdev/ltc/gf100.c gr=nvkm/engine/gr/gf100.c ram=nvkm/subdev/fb/ramgf100.c power=nvkm/subdev/iccsense/base.c
  chips=nvkm/engine/device/base.c heat=nvkm/subdev/therm/temp.c
  zeros='s/^nouveau_hwmon_init(struct drm_device \*dev)$/memory_health_show(struct device *d, struct device_attribute *a, char *b)\n{\n\treturn sysfs_emit(b, "abi 1\\necc_enabled 1\\nvolatile_corrected 0\\n");\n}\nstatic DEVICE_ATTR_RO(memory_health);\nint\n&/'
  cap='s/HWMON_P_CAP_MAX/HWMON_P_CAP/;s/case hwmon_power_max:/case hwmon_power_cap:/'
  counter='s/^\tif (stat) {$/\tif (stat \& 0x100) ltc->ecc_corrected++;\n&/'
  inforom='s/^nvkm_iccsense_init(struct nvkm_subdev \*subdev)$/nvkm_inforom_read(struct nvkm_device *device, u32 *corrected)\n{\n\t*corrected = 0;\n\treturn 0;\n}\nstatic int\n&/'
  option='s/^gf100_ram_ctor(const struct nvkm_ram_func \*func, struct nvkm_fb \*fb,$/gf100_ram_skip(struct nvkm_device *device)\n{\n\treturn nvkm_longopt(device->cfgopt, "NvRetiredPages", 0);\n}\nint\n&/'
  limiter='s/^nvkm_therm_sensor_event(struct nvkm_therm \*therm, enum nvkm_therm_thrs thrs,$/nvkm_therm_power(struct nvkm_therm *therm)\n{\n\treturn nvkm_iccsense_read_all(therm->subdev.device->iccsense) > 100000000;\n}\nvoid\n&/'
  clock='/^nvf2_chipset = {$/,/^};$/s/^\t\.ce .*/\t.clk      = { 0x00000001, gk104_clk_new },\n&/'

  refused "a memory_health file full of zeros" 'unproven  the file' $hwmon "$zeros"
  refused "the VBIOS limit sold as a cap" 'unproven  a file' $hwmon "$cap"
  refused "a count of the ECC errors in L2 alone" 'ltc->ecc_corrected++' $l2 "$counter"
  refused "a module parameter that says ECC is on" 'module_param_named(ecc' nouveau_drm.c 's/^module_param_named(noaccel,.*/&\nstatic int nouveau_ecc = 1;\nmodule_param_named(ecc, nouveau_ecc, int, 0400);/'
  refused "an InfoROM reader that finds nothing" 'nvkm_inforom_read(' $power "$inforom"
  refused "retired pages from an option" 'NvRetiredPages' $ram "$option"
  refused "power is compared, and nothing can slow down" 'missing   a clock' $heat "$limiter"
  refused "a clock, and nobody compares the power" 'missing   a comparison' $chips "$clock"
  refused "a note about memory_health in a comment" 'missing   the file' $hwmon 's/^#define N_ATTR_GROUPS   3$/&\n\/* memory_health, power1_cap and the InfoROM would go here *\/ \/\/ memory_health/'
  refused "a change where no search looks" 'missing   the file' nouveau_drm.c 's/^module_param_named(noaccel,/ &/'
  refused "the temperature sensor is gone from 0xf2" 'missing   temp1_input' $chips '/^nvf2_chipset = {$/,/^};$/{/\.therm /d}'
  refused "all of that together" '0 of 10 values are without a source' $hwmon "$zeros;$cap" $l2 "$counter" $power "$inforom" $ram "$option" $heat "$limiter" $chips "$clock"

  no_answer "hwmon is not asked for power any more" $hwmon 's/HWMON_P_INPUT/HWMON_P_AVERAGE/'
  no_answer "nouveau's own hwmon files have moved" $hwmon 's/SENSOR_DEVICE_ATTR(/SENSOR_DEVICE_ATTRIBUTE(/'
  no_answer "the L2 error bits have other names" $l2 's/ECC_SEC_ERROR/SEC_ERROR/'
  no_answer "the shader error bits have other names" $gr 's/ECC_DED_ERROR/DED_ERROR/'
  no_answer "the power sensors are read under another name" $power 's/^nvkm_iccsense_read_all(/nvkm_iccsense_sum(/' $hwmon 's/nvkm_iccsense_read_all(/nvkm_iccsense_sum(/'
  no_answer "the allocator is set up elsewhere" $ram 's/nvkm_mm_init(&ram->vram/nvkm_vram_init(\&ram->vram/'
  no_answer "the VBIOS is read elsewhere" nvkm/subdev/bios/power_budget.c 's/nvbios_power_budget_header(/nvbios_budget_header(/'
  no_answer "0xf2 has a GSP, whose code is not searched" $chips '/^nvf2_chipset = {$/,/^};$/s/^\t\.ce .*/\t.gsp      = { 0x00000001, tu102_gsp_new },\n&/'

  plant "a file under another name" nouveau_drm.c 's/^module_param_named(noaccel,/static DEVICE_ATTR_RO(gpu_state);\n&/'
  ways "$work/b" > "$work/out"; grep -q 'nouveau_drm.c:DEVICE_ATTR_RO' "$work/out" || { echo "a new file under another name was not noticed" >&2; exit 1; }
  echo "noticed: a file under another name"
fi

# ---- what nouveau does

mkdir "$work/run" "$work/run/linux"
cp -r "$work/tree" "$work/run/tree"
cp "$kernel/drivers/hwmon/hwmon.c" "$kernel"/include/linux/hwmon{,-sysfs}.h "$work/run/linux/"
cp -r "$here/reference" "$work/run/"
mutants=(); if [ "${1:-}" = --mutants ]; then mutants=(--mutants); fi
chmod 700 "$work/run"
bash "$here/../../../box.sh" "$work/run" /usr/bin/bash reference/harness.sh "${mutants[@]}"

# ---- the files behind all this are compiled for the pinned kernel

compiled=(nouveau_hwmon nvkm/subdev/iccsense/{base,gf100} nvkm/subdev/therm/{base,temp,g84,gk104} nvkm/subdev/ltc/{gf100,gk104}
  nvkm/subdev/fb/{gf100,gk110,ram,ramgf100,ramgk104} nvkm/engine/gr/{gf100,gk110b} nvkm/subdev/{clk/base,pmu/gk110,bios/power_budget}
  nvkm/core/{mm,enum} nvkm/engine/device/base)
# That kernel has nouveau switched off, so its options are given by hand. The tree is there to be read, except for its keys.
bwrap --unshare-all --die-with-parent --new-session --clearenv --setenv PATH /usr/bin --setenv HOME /tmp --setenv LC_ALL C \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 --dev /dev --proc /proc --tmpfs /tmp \
  --ro-bind "$kernel" "$kernel" --tmpfs "$kernel/certs" --bind "$work" "$work" --chdir "$work" \
  nice make -j8 -C "$kernel" LLVM=1 "M=$work/tree/$sub" CONFIG_DRM_NOUVEAU=m \
  "KCFLAGS=-Werror -DCONFIG_DRM_NOUVEAU_MODULE=1 -DCONFIG_NOUVEAU_DEBUG=5 -DCONFIG_NOUVEAU_DEBUG_DEFAULT=3" \
  "${compiled[@]/%/.o}" > "$work/out" 2>&1 || { cat "$work/out" >&2; exit 1; }
llvm-nm "$work/tree/$sub/nouveau_hwmon.o" > "$work/out"
grep -q ' U hwmon_device_register_with_info$' "$work/out" || { echo "nouveau_hwmon.o makes no hwmon device" >&2; exit 1; }
echo "${#compiled[@]} files of nouveau compile without a warning, and the hwmon device is in there"
