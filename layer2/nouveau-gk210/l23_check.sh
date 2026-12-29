#!/usr/bin/env bash
# Offline checks for the opt-in L2.3 GK210 clock + power1_cap candidate patch (l23-powercap.patch).
# Does NOT modify gk210-bringup.patch or bypass telemetry/gate.py (which must stay REFUSED status 3).
#   KERNEL=DIR ./l23_check.sh             apply/reverse, gate.py check, ASan+UBSan tests, Clang -Werror compile, mmiotrace tests
#   KERNEL=DIR ./l23_check.sh --mutants   also plant 31 bugs in extracted clk/gk104/hwmon code and verify tests catch every one
set -euo pipefail
shopt -s inherit_errexit
here=$(cd "$(dirname "$0")" && pwd)
kernel=${KERNEL:?set KERNEL to a linux-7.4-rc7 source tree}
sub=drivers/gpu/drm/nouveau
case "${1:-}" in ''|--mutants) ;; *) sed -n '4,5s/^# *//p' "$0" >&2; exit 2 ;; esac
if [ ! -f "$kernel/$sub/nouveau_hwmon.c" ]; then
  if [ -n "${KERNEL:-}" ]; then
    echo "ERROR: KERNEL=$kernel does not contain $sub/nouveau_hwmon.c" >&2
    exit 1
  fi
  echo "SKIPPED: no Linux 7.4-rc7 source in $kernel (set KERNEL=DIR)"
  exit 0
fi
version=$(sed -n 's/^\(VERSION\|PATCHLEVEL\|SUBLEVEL\|EXTRAVERSION\) = //p' "$kernel/Makefile" | paste -sd.)
[ "$version" = 7.4.0.-rc7 ] || { echo "$kernel is $version, expected 7.4.0.-rc7" >&2; exit 1; }

work=$(mktemp -d "$HOME/.cache/tmp/k80-l23.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

# 1. Both patches stack cleanly with --fuzz=0 and reverse cleanly to stock.
for v in stock patched; do
  mkdir -p "$work/$v/drivers/gpu/drm"
  cp -r "$kernel/$sub" "$work/$v/drivers/gpu/drm/"
done
patch -s -d "$work/patched" -p1 --fuzz=0 --no-backup-if-mismatch < "$here/gk210-bringup.patch"
patch -s -d "$work/patched" -p1 --fuzz=0 --no-backup-if-mismatch < "$here/l23-powercap.patch"
cp -r "$work/patched" "$work/back"
patch -s -R -d "$work/back" -p1 --fuzz=0 --no-backup-if-mismatch < "$here/l23-powercap.patch"
patch -s -R -d "$work/back" -p1 --fuzz=0 --no-backup-if-mismatch < "$here/gk210-bringup.patch"
diff -r "$work/stock" "$work/back"
rm -r "$work/back"
echo "l23-powercap.patch: stacks on gk210-bringup.patch without fuzz and reverses cleanly"

# 2. telemetry/gate.py MUST still exit 3 (REFUSED), mark all 3 power1_cap parts unproven (0 missing),
#    and keep all 9 memory_health values missing (zero guessed ECC registers).
gate_rc=0
python3 -IB "$here/telemetry/gate.py" "$kernel" "$here/gk210-bringup.patch" "$here/l23-powercap.patch" > "$work/gate.out" 2>&1 || gate_rc=$?
if [ "$gate_rc" -ne 3 ]; then
  cat "$work/gate.out" >&2
  echo "ERROR: gate.py exited $gate_rc, expected 3 (REFUSED)" >&2
  exit 1
fi
grep -q '^REFUSED' "$work/gate.out"
grep -q 'NOT AUDITED' "$work/gate.out"
grep -q 'unproven  a clock' "$work/gate.out"
grep -q 'unproven  a comparison' "$work/gate.out"
grep -q 'unproven  a file' "$work/gate.out"
grep -q '^9 of 10 values are without a source\.' "$work/gate.out"
echo "gate.py: REFUSED (status 3), 3/3 power1_cap items unproven, 9/9 memory_health items still missing"

# 3. Extracted-function ASan + UBSan behavioral tests (and --mutants).
cp -r "$here/reference" "$work/"
cat > "$work/run_pcap.sh" <<'E2'
set -euo pipefail
cut_out() {
  awk -v f="$2" '{
    if (on) { print; if ($0 == "}") exit; next }
    if (index($0, f "(") == 1) { print prev; print; on = 1 }
    else if ($0 ~ "^[a-z].*[ *]" f "[(]" && $0 !~ /;$/) { print; on = 1 }
    prev = $0
  }' "$1"
}
cuts() { local from=$1 f; shift; for f; do cut_out "$from" "$f"; done; }
sub=drivers/gpu/drm/nouveau
prepare() {
  rm -rf inc && mkdir inc
  cuts "patched/$sub/nvkm/subdev/clk/base.c" \
    nvkm_pstate_prog nvkm_pstate_work nvkm_pstate_calc \
    nvkm_clk_ustate_update nvkm_clk_ustate nvkm_clk_pwrsrc \
    nvkm_clk_power_cap_ready nvkm_clk_cstate_within_boot nvkm_clk_pstate_within_boot \
    nvkm_clk_pcap_boot_ceiling nvkm_clk_pcap_ceiling_for nvkm_clk_pcap_sync_ceiling_locked \
    nvkm_clk_power_cap_supported nvkm_clk_pcap_step nvkm_clk_pcap_work \
    nvkm_clk_power_cap_get nvkm_clk_power_cap_set \
    nvkm_clk_fini nvkm_clk_init > inc/clk_pcap.inc
  cuts "patched/$sub/nvkm/subdev/clk/gk104.c" \
    gk104_clk_shared_pll \
    gk104_clk_prog_0 gk104_clk_prog_1_0 gk104_clk_prog_1_1 gk104_clk_prog_2 \
    gk104_clk_prog_3 gk104_clk_prog_4_0 gk104_clk_prog_4_1 gk104_clk_prog \
    gk104_clk_tidy gk104_clk_within_boot > inc/gk104_pcap.inc
  cuts "patched/$sub/nouveau_hwmon.c" \
    nouveau_power_is_visible nouveau_power_read nouveau_power_write > inc/hwmon_pcap.inc
}
try() {
  clang -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Werror -g \
    -fsanitize=address,undefined -fno-sanitize-recover=all -I inc -o t-pcap reference/powercap.c && ./t-pcap && \
  clang -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Werror -g \
    -fsanitize=address,undefined -fno-sanitize-recover=all -I inc -o t-gk104 reference/gk104_pcap.c && ./t-gk104
}
prepare
if [ "${1:-}" != --mutants ]; then
  try
  exit 0
fi
try
mutant() { # NAME FILE SED
  prepare
  cp "inc/$2" before
  sed -i "$3" "inc/$2"
  if cmp -s before "inc/$2"; then echo "$1: mutant did not apply" >&2; exit 1; fi
  if try > log 2>&1; then echo "ESCAPED: $1" >&2; exit 1; fi
  if grep -q ' error: ' log || ! grep -q '^\(powercap\|gk104_pcap\)\.c:[0-9]*: \|ERROR: AddressSanitizer\|ERROR: UndefinedBehaviorSanitizer' log; then
    cat log >&2
    echo "$1: failed for unexpected reason" >&2
    exit 1
  fi
  echo "noticed: $1"
}
mutant "negative sensor reading treated as under-cap" clk_pcap.inc 's/if (power_uw < 0)/if (0 \&\& power_uw < 0)/'
mutant "over-cap does not step pstate down" clk_pcap.inc 's/clk->pcap_state--;/clk->pcap_state += 0;/'
mutant "ustate bypasses pcap_state ceiling" clk_pcap.inc 's/pstate = min(pstate, max(pcap_state, 0));/(void)pcap_state;/'
mutant "boot default ustate=-1 ignores throttle" clk_pcap.inc 's/(pcap_state < pcap_max || clk->pstate >= 0 || pcap_err)/(0)/'
mutant "boot default ceiling raised to max state" clk_pcap.inc '/^nvkm_clk_pcap_boot_ceiling(/,/^}/s/return best >= 1 ? best : -1;/return (void)best, clk->state_nr - 1;/'
mutant "boot ceiling ignores C-state boost frequencies" clk_pcap.inc '/^nvkm_clk_pstate_within_boot(/,/^}/s/if (!nvkm_clk_cstate_within_boot(clk, cs))/if (0 \&\& !nvkm_clk_cstate_within_boot(clk, cs))/'
mutant "boot ceiling ignores memory clock" clk_pcap.inc '/^nvkm_clk_cstate_within_boot(/,/^}/s/if (mem && (!boot_mem || mem > boot_mem))/if ((void)mem, (void)boot_mem, 0)/; /^nvkm_clk_cstate_within_boot(/,/^}/s/if (freq && (!boot || freq > boot))/if (domain->name != nv_clk_src_mem \&\& freq \&\& (!boot || freq > boot))/'
mutant "boot ceiling skips intermediate failing pstate" clk_pcap.inc '/^nvkm_clk_pcap_boot_ceiling(/,/^}/s/break;/;/'
mutant "boot ceiling skips func->within_boot calculated-clock check" clk_pcap.inc '/^nvkm_clk_cstate_within_boot(/,/^}/s/if (!clk->func || !clk->func->within_boot || !clk->func->within_boot(clk, cs))/if (0)/'
mutant "gk104_clk_within_boot ignores rounded-up calculated frequency" gk104_pcap.inc '/^gk104_clk_within_boot(/,/^}/s/actual > boot/0/'
mutant "gk104_clk_within_boot ignores shared PLL 0x1370e0 on dependent domains" gk104_pcap.inc '/^gk104_clk_within_boot(/,/^}/s/if (idx > 7)/if (0 \&\& idx > 7)/'
mutant "gk104_clk_within_boot allows killing live shared PLL 0x1370e0 under dependent" gk104_pcap.inc '/^gk104_clk_within_boot(/,/^}/s/(!new_pll || new_pll > cur_pll)/(new_pll > cur_pll)/'
mutant "nvkm_pstate_prog discards RAM programming error" clk_pcap.inc '/^nvkm_pstate_prog(/,/^}/s/if (ret < 0)/if (0 \&\& ret < 0)/'
mutant "gk104_clk_prog ignores stage timeout error" gk104_pcap.inc '/^gk104_clk_prog(/,/^}/s/if (ret)/if (0 \&\& ret)/'
mutant "runtime ustate/pwrsrc change leaves stale ceiling" clk_pcap.inc '/^nvkm_clk_pcap_sync_ceiling_locked(/,/^}/s/clk->pcap_max_state = ceil;/(void)ceil; return false;/'
mutant "poll-only pwrsrc clamp fails to schedule hardware reprogram" clk_pcap.inc '/^nvkm_clk_pcap_work(/,/^}/s/if (clamped)/if (0 \&\& clamped)/'
mutant "poll-only pwrsrc clamp short-circuits sensor fail-safe step" clk_pcap.inc '/^nvkm_clk_pcap_work(/,/^}/s/recalc = nvkm_clk_pcap_step(clk, power_uw);/recalc = clamped || nvkm_clk_pcap_step(clk, power_uw);/'
mutant "failed pstate_prog does not restore clk->pstate" clk_pcap.inc 's/clk->pstate = prev_pstate;/(void)prev_pstate;/'
mutant "failed pstate_prog still advertises cap on read" clk_pcap.inc '/^nvkm_clk_power_cap_get(/,/^}/s/if (err)/if (0 \&\& err)/'
mutant "failed pstate_prog not retried when pcap_state unchanged" clk_pcap.inc '/^nvkm_clk_pcap_step(/,/^}/s/return prev != 0 || clk->pcap_prog_err != 0;/return prev != 0;/'
mutant "failed boot-default downclock climbs back up while error latched" clk_pcap.inc '/^nvkm_clk_pcap_step(/,/^}/s/if (!clk->pcap_prog_err && clk->pcap_state < top)/if (clk->pcap_state < top)/'
mutant "no hysteresis hold before stepping up" clk_pcap.inc 's/++clk->pcap_below >= NVKM_CLK_PCAP_HOLD/1/'
mutant "deadband climbs up instead of holding" clk_pcap.inc 's/else if (cur <= low)/else if ((void)low, cur <= cap)/'
mutant "power1_cap exposed when cap is 0" clk_pcap.inc '/^nvkm_clk_init(/,/^}/s/clk->pcap_uw && //g; /^nvkm_clk_power_cap_supported(/,/^}/s/clk->pcap_uw != 0/true/'
mutant "power1_cap exposed with <2 pstates" clk_pcap.inc 's/clk->state_nr < 2/clk->state_nr < 1/g; s/top >= 1 ? top : -1/top/g; s/ceil >= 1/ceil >= 0/g; s/pcap_max_state >= 1/pcap_max_state >= 0/g; s/nvkm_clk_pcap_ceiling_for(clk, ustate) >= 1/nvkm_clk_pcap_ceiling_for(clk, ustate) >= 0/g'
mutant "power1_cap exposed without iccsense rails" clk_pcap.inc 's/list_empty(&iccsense->rails)/false/'
mutant "fini lifts ceiling before flush_work drains" clk_pcap.inc '/^nvkm_clk_fini(/,/^}/s/clk->pcap_accept = false;/clk->pcap_accept = false; clk->pcap_enforcing = false;/'
mutant "fini flushes pstate work before cancelling pcap_work" clk_pcap.inc '/cancel_delayed_work_sync/{N;s/\(.*\)\n\(.*\)/\2\n\1/;}'
mutant "post-fini write still reschedules pcap_work" clk_pcap.inc '/^nvkm_clk_power_cap_set(/,/^}/s/if (!clk->pcap_accept || !clk->pcap_enforcing)/if (0)/'
mutant "64-bit write truncation accepted by hwmon" hwmon_pcap.inc 's/val > (long)NVKM_CLK_PCAP_MAX_UW/0/'
mutant "out-of-range cap accepted by clk_set" clk_pcap.inc 's/uw < NVKM_CLK_PCAP_MIN_UW || uw > NVKM_CLK_PCAP_MAX_UW/0/'
E2
bash "$here/../../box.sh" "$work" /usr/bin/bash run_pcap.sh "${1:-}"

# 4. Offline R470 mmiotrace analyzer unit tests.
python3 -IB "$here/telemetry/test_mmiotrace.py"

# 5. Clang LLVM=1 -Werror compile against the pinned Linux 7.4-rc7 tree.
targets=(
  nvkm/engine/device/base.o
  nvkm/subdev/clk/base.o
  nvkm/subdev/clk/gk104.o
  nvkm/subdev/iccsense/base.o
  nouveau_hwmon.o
)
bwrap --unshare-all --die-with-parent --new-session --clearenv --setenv PATH /usr/bin --setenv HOME /tmp --setenv LC_ALL C \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 --dev /dev --proc /proc --tmpfs /tmp \
  --ro-bind "$kernel" "$kernel" --tmpfs "$kernel/certs" --bind "$work" "$work" --chdir "$work" \
  nice make -k -j8 -C "$kernel" LLVM=1 "M=$work/patched/$sub" CONFIG_DRM_NOUVEAU=m KBUILD_MODPOST_WARN=1 \
  "KCFLAGS=-Werror -DCONFIG_DRM_NOUVEAU_MODULE=1 -DCONFIG_NOUVEAU_DEBUG=5 -DCONFIG_NOUVEAU_DEBUG_DEFAULT=3" \
  "${targets[@]}" > "$work/make.log" 2>&1 || { tail -40 "$work/make.log" >&2; exit 1; }
if grep -i 'warning' "$work/make.log" | grep -v 'modpost: '; then exit 1; fi
llvm-nm "$work/patched/$sub/nouveau_hwmon.o" > "$work/nm.out"
grep -q ' U nvkm_clk_power_cap_supported$' "$work/nm.out"
grep -q ' U nvkm_clk_power_cap_get$' "$work/nm.out"
grep -q ' U nvkm_clk_power_cap_set$' "$work/nm.out"
echo "l23-powercap.patch: ${#targets[@]} files compile cleanly under Clang LLVM=1 -Werror (not loaded on hardware)"
