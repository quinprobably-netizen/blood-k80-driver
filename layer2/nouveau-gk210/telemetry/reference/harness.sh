#!/usr/bin/env bash
# Takes nouveau's code out of ./tree and runs telemetry.c on it. check.sh starts this in box.sh, in a private directory with
#   tree/     drivers/gpu/drm/nouveau with gk210-bringup.patch    linux/    hwmon.c, hwmon.h and hwmon-sysfs.h
#   reference/
#   harness.sh [--mutants]
set -euo pipefail
sub=tree/drivers/gpu/drm/nouveau

# One function. The name is at the start of a line, below its type, or on one line with it.
cut_out() {
  awk -v f="$2" '{
    if (on) { print; if ($0 == "}") exit; next }
    if (index($0, f "(") == 1) { print prev; print; on = 1 }
    else if ($0 ~ "^[a-z].*[ *]" f "[(]" && $0 !~ /;$/) { print; on = 1 }
    prev = $0
  }' "$1"
}
cuts() { local from=$1 f; shift; for f; do cut_out "$from" "$f"; done; }
block() { sed -n "/^$2/,/^};/p" "$1"; }	# a table or a type, from its first line on

# Headers that nouveau's files name and that telemetry.c stands in for.
stub() { mkdir -p "stub/${1%/*}"; : > "stub/$1"; }
rm -rf stub; mkdir stub
for f in linux/{power_supply,bitops,cleanup,device,kstrtox}.h core/{subdev,os}.h {,nvkm/}subdev/bios.h subdev/i2c.h nvkm/subdev/volt.h; do stub "$f"; done
cp linux/hwmon.h linux/hwmon-sysfs.h stub/linux/

prepare() {
  rm -rf inc; mkdir -p inc
  cp -r "$sub/nvkm" "$sub/include" inc/
  cp "$sub"/nouveau_hwmon.[ch] inc/; : > inc/nouveau_drv.h
  cuts "$sub/include/nvkm/subdev/i2c.h" nv_rd16i2cr nv_wr16i2cr > inc/i2c.inc
  block "$sub/include/nvkm/subdev/therm.h" 'enum nvkm_therm_attr_type {' > inc/attr.inc
  { cuts "$sub/nvkm/subdev/therm/g84.c" g84_temp_get; cuts "$sub/nvkm/subdev/therm/base.c" nvkm_therm_temp_get; } > inc/therm.inc
  {
    sed -n '/^struct hwmon_device {/,/^#define to_dev_attr/p' linux/hwmon.c
    cuts linux/hwmon.c hwmon_free_attrs hwmon_is_visible hwmon_attr_base hwmon_attr_show hwmon_attr_show_string hwmon_attr_store is_string_attr hwmon_genattr
    sed -n '/^static const char \* const hwmon_chip_attrs/,/^int hwmon_notify_event/{/^int hwmon_notify_event/d;p}' linux/hwmon.c
    cuts linux/hwmon.c hwmon_num_channel_attrs hwmon_genattrs __hwmon_create_attrs
  } > inc/core.inc
  {
    echo 'const struct nvkm_bitfield'; block "$sub/nvkm/subdev/ltc/gf100.c" 'gf100_ltc_lts_intr_name\[\] = {'
    cuts "$sub/nvkm/subdev/ltc/gf100.c" gf100_ltc_lts_intr gf100_ltc_intr
  } > inc/ltc.inc
  cuts "$sub/nvkm/subdev/fb/gf100.c" gf100_fb_intr > inc/fb.inc
  {
    grep '^#define TPC_UNIT' "$sub/nvkm/engine/gr/gf100.h"
    block "$sub/nvkm/engine/gr/gf100.c" '.*gf100_mp_warp_error\[\] = {'
    block "$sub/nvkm/engine/gr/gf100.c" '.*gf100_mp_global_error\[\] = {'
    cuts "$sub/nvkm/engine/gr/gf100.c" gf100_gr_trap_mp gf100_gr_init_shader_exceptions
  } > inc/gr.inc
  {
    block "$sub/include/nvkm/subdev/fb.h" 'enum nvkm_ram_type {'
    grep '^#define NVKM_RAM_MM_' "$sub/include/nvkm/subdev/fb.h"
    echo 'struct nvkm_ram;'; block "$sub/include/nvkm/subdev/fb.h" 'struct nvkm_ram_func {'
  } > inc/ram_type.inc
  {
    cuts "$sub/nvkm/subdev/fb/ram.c" nvkm_ram_ctor
    cuts "$sub/nvkm/subdev/fb/ramgf108.c" gf108_ram_probe_fbp_amount
    cuts "$sub/nvkm/subdev/fb/ramgf100.c" gf100_ram_probe_fbpa_amount gf100_ram_probe_fbp gf100_ram_ctor
  } > inc/ram.inc
}
# The kernel lets a signed number wrap (-fno-strict-overflow), so this does too.
run() {
  clang -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers -Werror -g -fwrapv -fsanitize=address,undefined \
    -fno-sanitize=signed-integer-overflow -fno-sanitize-recover=all -DCONFIG_HWMON=1 -I inc -I stub -I inc/include -I inc/include/nvkm \
    -o telemetry reference/telemetry.c && ./telemetry
}
prepare
if [ "${1:-}" != --mutants ]; then run; exit; fi

mutant() { # NAME FILE SED
  prepare
  cp "inc/$2" before; sed -i "$3" "inc/$2"
  if cmp -s before "inc/$2"; then echo "$1: the change was not planted" >&2; exit 1; fi
  if run > log 2>&1; then echo "ESCAPED: $1" >&2; exit 1; fi
  if ! grep -q '^telemetry\.c:[0-9]*: ' log; then cat log >&2; echo "$1: failed for another reason" >&2; exit 1; fi
  echo "noticed: $1"
}
power=nvkm/subdev/iccsense/base.c
mutant "the power is remembered" $power 's/^\tint result = 0;$/\tstatic int result;\n\tif (result) return result;/'
mutant "one rail is left out" $power 's/^\t\tresult += res;$/\t\tresult = res;/'
mutant "the temperature is remembered" therm.inc 's/return nvkm_rd32(device, 0x20400);/{ static int t; return t ? t : (t = nvkm_rd32(device, 0x20400)); }/'
mutant "a read that failed is an error" nouveau_hwmon.c 's/\*val = nvkm_iccsense_read_all(iccsense);/{ int p = nvkm_iccsense_read_all(iccsense); if (p < 0) return p; *val = p; }/'
mutant "a rail without a resistor hides the file" $power 's/^\t\t\tif (!res->mohm || !res->enabled)$/\t\t\tif (!res->mohm) iccsense->data_valid = false;\n&/'
mutant "a power file without a sensor" nouveau_hwmon.c 's/!iccsense->data_valid || list_empty(&iccsense->rails)/(0 \&\& list_empty(\&iccsense->rails))/'
mutant "the VBIOS limit is sold as a cap" nouveau_hwmon.c 's/HWMON_P_CAP_MAX/HWMON_P_CAP/;s/case hwmon_power_max:/case hwmon_power_cap:/'
mutant "the VBIOS limit is shown as power1_max" nouveau_hwmon.c 's/HWMON_P_CAP_MAX/HWMON_P_MAX/'
mutant "power above the limit has a consequence" $power 's/^\treturn result;$/\tif (result > iccsense->power_w_crit) nvkm_wr32(iccsense->subdev.device, 0x20000, 1);\n&/'
mutant "L2 errors are counted" ltc.inc 's/^\tif (stat) {$/&\n\t\tltc->num_tags++;/'
mutant "L2 errors are not logged" ltc.inc 's/^\tif (stat) {$/\tif (0) {/'
mutant "L2 errors are not cleared" ltc.inc '/nvkm_wr32(device, base + 0x020, intr);/d'
mutant "the ECC bits of the shader units are on" gr.inc 's/0x0000000f/0x6000000f/'
mutant "a video memory error is cleared" fb.inc 's/^\t\tnvkm_debug(subdev, "PBFB intr\\n");$/{ & nvkm_wr32(device, 0x100, intr); }/'
mutant "a page is set aside" ram.inc '/a lot nicer/,$s/(total - rsvd_head - rsvd_tail) >>/(16 << 20) >>/;/a lot nicer/,$s/^\t\t\t\t   NVKM_RAM_MM_SHIFT, 1);$/&\n\t\tif (!ret) ret = nvkm_mm_init(\&ram->vram, NVKM_RAM_MM_NORMAL, (rsvd_head + (16 << 20) + 65536) >> NVKM_RAM_MM_SHIFT, (total - rsvd_head - rsvd_tail - (16 << 20) - 65536) >> NVKM_RAM_MM_SHIFT, 1);/'
