#!/usr/bin/env bash
# What can be checked about gk210-bringup.patch without a K80 and without booting it. ../check.sh calls this. Half a minute.
#   KERNEL=DIR ./check.sh     DIR is a built Linux 7.4-rc7 tree. It is only read.
#   ./check.sh --full         compile all of nouveau, one minute more
#   ./check.sh --mutants      plant mistakes in the patched functions and see that behaviour.c and retire.c notice
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
kernel=${KERNEL:?set KERNEL to a linux-7.4-rc7 source tree}
if [ ! -f "$kernel/drivers/gpu/drm/nouveau/nouveau_uvmm.c" ]; then
  if [ -n "${KERNEL:-}" ]; then
    echo "ERROR: KERNEL=$kernel does not contain drivers/gpu/drm/nouveau/nouveau_uvmm.c" >&2
    exit 1
  fi
  echo "SKIPPED: the nouveau patch was not checked, there is no Linux source in $kernel (set KERNEL=DIR)"
  exit 0
fi
version=$(sed -n 's/^\(VERSION\|PATCHLEVEL\|SUBLEVEL\|EXTRAVERSION\) = //p' "$kernel/Makefile" | paste -sd.)
[ "$version" = 7.4.0.-rc7 ] || { echo "$kernel is $version, the patch is for 7.4.0.-rc7" >&2; exit 1; }
work=$(mktemp -d "$HOME/.cache/tmp/k80-nouveau.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
sub=drivers/gpu/drm/nouveau
for v in stock patched; do mkdir -p "$work/$v/drivers/gpu/drm"; cp -r "$kernel/$sub" "$work/$v/drivers/gpu/drm/"; done
cp -r "$here/reference" "$work/"
cp "$kernel/drivers/gpu/drm/scheduler/sched_main.c" "$kernel/include/linux/dma-fence.h" "$work/"

# Every line that PATCH_SPEC.md names is that line of the stock tree.
anchors=0
while IFS=$'\t' read -r file line text; do
  sed -n "${line}p" "$kernel/$sub/$file" | grep -qF -- "$text" || { echo "PATCH_SPEC.md: $file:$line does not say: $text" >&2; exit 1; }
  anchors=$((anchors + 1))
done < <(sed -n 's/^| `\([^`:]*\):\([0-9]*\)` | `\(.*\)` |.*/\1\t\2\t\3/p' "$here/PATCH_SPEC.md")
[ "$anchors" -ge 30 ] || { echo "PATCH_SPEC.md: only $anchors anchors found" >&2; exit 1; }
echo "PATCH_SPEC.md: $anchors lines of Linux 7.4-rc7 are where it says"

patch -s -d "$work/patched" -p1 --fuzz=0 --no-backup-if-mismatch < "$here/gk210-bringup.patch"
cp -r "$work/patched" "$work/back"
patch -s -R -d "$work/back" -p1 --fuzz=0 --no-backup-if-mismatch < "$here/gk210-bringup.patch"
diff -r "$work/stock" "$work/back"
rm -r "$work/back"
echo "gk210-bringup.patch: applies without fuzz and comes off again"

cat > "$work/behaviour.sh" <<'E2'
set -euo pipefail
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
sub=drivers/gpu/drm/nouveau
prepare() {
  rm -rf "inc-$1"; mkdir "inc-$1"
  cut_out "$1/$sub/nvkm/engine/gr/gf100.c" gf100_gr_intr > "inc-$1/gr_intr.inc"
  cut_out "$1/$sub/nouveau_sched.c" nouveau_job_submit > "inc-$1/job_submit.inc"
  for f in op_map op_unmap op_unmap_range op_remap nouveau_uvmm_sm nouveau_uvmm_sm_map nouveau_uvmm_sm_unmap nouveau_uvmm_bind_job_run nouveau_uvmm_vm_bind; do
    cut_out "$1/$sub/nouveau_uvmm.c" "$f"
  done > "inc-$1/uvmm.inc"

  # For retire.c. What only the patched tree has is left out of the stock one by itself.
  local n=$1/$sub fifo=$1/$sub/nvkm/engine/fifo i=inc-$1
  sed -n '/^#define nvkm_list_find_next/,/^#endif/{/^#endif/d;p}' "$n/include/nvkm/core/os.h" > "$i/list.inc"
  {
    sed -n '/^struct gk104_engn_status {/,/^};/p' "$fifo/gk104.c"
    cuts "$fifo/gk104.c" gk104_chan_stop gk104_chan_start gk104_engn_status gk104_engn_cxid gk104_engn_chsw gk104_engn_left
    cuts "$fifo/gf100.c" gf100_chan_preempt gf100_runl_preempt_pending
    cuts "$fifo/gk110.c" gk110_chan_preempt gk110_cgrp_preempt
  } > "$i/engine.inc"
  {
    cuts "$fifo/chan.c" nvkm_chan_block_locked nvkm_chan_error nvkm_chan_preempt_locked nvkm_chan_remove_locked
    cuts "$fifo/runl.c" nvkm_runl_allow nvkm_runl_block nvkm_engn_cgrp_get nvkm_runl_rc nvkm_runl_rc_runl nvkm_runl_rc_cgrp nvkm_runl_work \
      nvkm_runl_preempt_wait nvkm_engn_left nvkm_runl_evict_chan
    cuts "$fifo/chan.c" nvkm_chan_quiesce
    cuts "$fifo/uchan.c" nvkm_uchan_mthd
  } > "$i/nvkm.inc"
  cuts "$n/nvkm/engine/gr/gf100.c" gf100_gr_intr gf100_gr_settle > "$i/gr.inc"
  cuts dma-fence.h dma_fence_is_signaled_locked dma_fence_is_signaled > "$i/is_signaled.inc"
  cuts "$n/nouveau_fence.c" nouveau_fctx nouveau_fence_signal nouveau_local_fence nouveau_fence_context_kill nouveau_fence_context_del \
    nouveau_fence_context_put nouveau_fence_killed nouveau_fence_update nouveau_fence_uevent_work nouveau_fence_emit_ nouveau_fence_emit \
    nouveau_fence_emit_job nouveau_fence_done nouveau_fence_create nouveau_fence_unref nouveau_fence_is_signaled nouveau_fence_no_signaling \
    nouveau_fence_enable_signaling nouveau_fence_release > "$i/fence.inc"
  cuts "$n/nouveau_fence.c" nouveau_fence_sync > "$i/sync.inc"
  cuts "$n/nouveau_chan.c" nouveau_channel_retire nouveau_channel_retire_work nouveau_channel_kill nouveau_channel_killed nouveau_channel_del > "$i/chan.inc"
  cuts sched_main.c drm_sched_is_stopped drm_sched_run_job_queue drm_sched_run_free_queue drm_sched_job_done drm_sched_job_done_cb \
    drm_sched_start_timeout drm_sched_start_timeout_unlocked drm_sched_job_begin drm_sched_wqueue_stop drm_sched_wqueue_start drm_sched_stop \
    drm_sched_start drm_sched_job_reinsert_on_false_timeout drm_sched_job_timedout drm_sched_get_finished_job drm_sched_free_job_work \
    drm_sched_run_job_work > "$i/sched_main.inc"
  {
    cuts "$n/nouveau_exec.c" nouveau_exec_job_run nouveau_exec_job_timeout
    cuts "$n/nouveau_sched.c" nouveau_job_run nouveau_sched_run_job nouveau_sched_timedout_job
  } > "$i/jobs.inc"
  cuts "$n/nouveau_exec.c" nouveau_exec_ioctl_exec > "$i/ioctl.inc"
}
test=behaviour.c
try() {
  clang -std=gnu11 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Werror -g -fsanitize=address,undefined -fno-sanitize-recover=all "${@:2}" -I "inc-$1" -o "t-$1" "reference/$test" && "./t-$1"
}
prepare stock; prepare patched
if [ "${1:-}" != --mutants ]; then
  for test in behaviour.c retire.c; do
    echo "stock nouveau, $test:"; try stock
    echo "patched, $test:"; try patched -DPATCHED
  done
  exit
fi
mutant() { # NAME FILE SED
  prepare patched
  cp "inc-patched/$2" before; sed -i "$3" "inc-patched/$2"
  if cmp -s before "inc-patched/$2"; then echo "$1: the mistake was not planted" >&2; exit 1; fi
  if try patched -DPATCHED > log 2>&1; then echo "ESCAPED: $1" >&2; exit 1; fi
  if grep -q ' error: ' log || ! grep -q "^$test:[0-9]*: \|ERROR: AddressSanitizer\|ERROR: LeakSanitizer" log; then cat log >&2; echo "$1: failed for another reason" >&2; exit 1; fi
  echo "noticed: $1"
}
mutant "PGRAPH goes on before the channel ends" gr_intr.inc '/if (fatal/i\	nvkm_wr32(device, 0x400500, 0x00010001);'
mutant "a trap does not count" gr_intr.inc '/0x00200000;$/{n;/fatal = true;/d}'
mutant "a method that the kernel plays counts" gr_intr.inc 's/bool fatal = false;/bool fatal = stat \& 0x10;/'
mutant "the option is not asked" gr_intr.inc 's/ && gr->trap_kill//'
mutant "the first error ends the job" uvmm.inc 's/ret = ret ?: err;/ret = ret ?: err; if (ret) break;/'
mutant "the last error wins" uvmm.inc 's/ret = ret ?: err;/ret = err ?: ret;/'
mutant "a mapping's error is dropped" uvmm.inc 's/^\t\t\terr = op_map(new->map);/\t\t\top_map(new->map);/'
mutant "an unmap's error is dropped" uvmm.inc 's/^\t\t\terr = op_unmap(\&op->unmap);/\t\t\top_unmap(\&op->unmap);/'
mutant "a remap's error is dropped" uvmm.inc 's/^\t\t\terr = op_remap(\&op->remap, new);/\t\t\top_remap(\&op->remap, new);/'
mutant "the caller frees a job that ran" uvmm.inc 's/^\treturn result;/\tif (result) nouveau_job_fini(\&job->base);\n\treturn result;/'
mutant "the job is asked after it is gone" job_submit.inc 's/dma_fence_get_status(done_fence)/dma_fence_get_status(job->done_fence)/'
mutant "async submit leaves result uninitialized" job_submit.inc '/if (result)/{N;s/if (result)\n\t\t\*result = 0;//;}'

test=retire.c
in_() { echo "/^\\([a-z].*[ *]\\)\\?$1(/,/^}/$2"; }	# only in this function
mutant "fences signal at the kill" chan.inc 's/^\tif (!atomic_xchg(&chan->killed, 1))$/\tif (chan->fence) nouveau_fence_context_kill(chan->fence, -ENODEV);\n&/'
mutant "nobody looks whether the card let go" chan.inc "$(in_ nouveau_channel_retire 's/if (ret) {/if (0) {/')"
mutant "it is tried only once" chan.inc 's/^\tif (nouveau_channel_retire(chan))$/\tif (nouveau_channel_retire(chan) \&\& 0)/'
mutant "the fences lose their error" chan.inc "$(in_ nouveau_channel_retire 's/, -ENODEV/, 0/')"
mutant "a channel is closed without asking" chan.inc 's/while (nvif_object_constructed(&chan->user) &&/while (0 \&\&/'
mutant "a channel is closed after asking once" chan.inc 's/msleep(1000);/break;/'
mutant "the work outlives the channel" chan.inc '/disable_delayed_work_sync/d'
mutant "nobody stops the channel" nvkm.inc "$(in_ nvkm_chan_quiesce 's/^\t\tnvkm_chan_block_locked(chan);/\t\t(void)0;/')"
mutant "a preempt that failed counts" nvkm.inc "$(in_ nvkm_runl_evict_chan 's/if (ret)/if (0)/')"
mutant "a due recovery is not carried out" nvkm.inc "$(in_ nvkm_runl_evict_chan '{/nvkm_runl_rc(runl);/d}')"
mutant "a due recovery is overlooked" nvkm.inc "$(in_ nvkm_runl_evict_chan 's/if (atomic_read(&chan->cgrp->rc) == NVKM_CGRP_RC_PENDING)/if (0)/')"
mutant "nobody asks the engines" nvkm.inc "$(in_ nvkm_runl_evict_chan 's/ret = nvkm_engn_left(engn, chan);/nvkm_engn_left(engn, chan); ret = 0;/')"
mutant "a switch under way passes in the end" nvkm.inc "$(in_ nvkm_runl_evict_chan 's/if (ret != -EAGAIN)/if (ret == -EAGAIN) ret = 0; else/')"
mutant "nobody waits for the switch of others" nvkm.inc "$(in_ nvkm_runl_evict_chan 's/if (ret != -EAGAIN)/if (1)/')"
mutant "a group is overlooked, chips without .left" nvkm.inc "$(in_ nvkm_engn_left 's/(cgid ? chan->cgrp->id : chan->id)/chan->id/')"
mutant "ones are a status, chips without .left" nvkm.inc "$(in_ nvkm_engn_left 's/if (engn->func->chsw \&\& /if (0 \&\& /')"
mutant "ones are a status" engine.inc "$(in_ gk104_engn_left 's/stat == 0xffffffff ||/(stat == 0xffffffff \&\& (stat = 0)) ||/')"
mutant "a read that failed is a status" engine.inc "$(in_ gk104_engn_left 's/ || (stat & 0xfff00000) == 0xbad00000//')"
mutant "a switch is asked for one side" engine.inc "$(in_ gk104_engn_left 's/if (stat & 0x00008000)/if (0)/')"
mutant "a leftover number counts" engine.inc "$(in_ gk104_engn_left 's/if (!(stat & 0xc0006000))/if (0)/')"
mutant "an engine at work without a context has none" engine.inc "$(in_ gk104_engn_left 's/0xc0006000/0x00006000/')"
mutant "a group is overlooked" engine.inc "$(in_ gk104_engn_left 's/(stat & 0x00001000 ? chan->cgrp->id : chan->id)/chan->id/')"
mutant "an update asks for the kill before the number" fence.inc "$(in_ nouveau_fence_update '{s/seq = fctx->read(chan)/seq = nouveau_fence_killed(chan) ? 0 : fctx->read(chan)/;s/if (nouveau_fence_killed(chan))/if (0)/}')"
mutant "a waiter asks for the kill before the number" fence.inc "$(in_ nouveau_fence_is_signaled '{s/ret = (int)/ret = !nouveau_fence_killed(chan) \&\& (int)/;s/ >= 0 &&$/ >= 0;/;/^\t\t *!nouveau_fence_killed(chan);$/d}')"
mutant "the number of a killed channel counts" fence.inc "$(in_ nouveau_fence_is_signaled 's/!nouveau_fence_killed(chan);/true;/')"
mutant "a fence comes too late for the last look" fence.inc "$(in_ nouveau_fence_emit_ 's/fctx->killed ||/0 ||/')"
mutant "others wait for a killed channel, too" fence.inc "$(in_ nouveau_fence_emit_ 's/(!job && atomic_read(&chan->killed))/0/')"
mutant "a job that was not sent leaves the channel alive" fence.inc "$(in_ nouveau_fence_emit_ '{/nouveau_channel_kill(chan);/d}')"
mutant "a job that was not sent fails at once" jobs.inc 's/^\t\tgoto emit;/\t\tif (ret) return ERR_PTR(ret);\n&/'
mutant "a killed channel gets more work" jobs.inc 's/atomic_read(&chan->killed) ? -ENODEV :/0 ? -ENODEV :/'
mutant "a timeout forgets its job" jobs.inc 's/return DRM_GPU_SCHED_STAT_NO_HANG;/return DRM_GPU_SCHED_STAT_RESET;/'
mutant "a timeout starts the scheduler anew" jobs.inc 's/^\t\treturn job->ops->timeout(job);/\t{ drm_sched_stop(sched, sched_job); job->ops->timeout(job); drm_sched_start(sched, 0); return DRM_GPU_SCHED_STAT_RESET; }/'
mutant "the card waits for a killed channel" sync.inc 's/!atomic_read(&prev->killed)/true/'
mutant "EXEC does not wait for the trap" ioctl.inc 's/ret = nvkm_gr_settle(nvxx_gr(cli->drm));/ret = 0;/'
mutant "EXEC looks first and waits then" ioctl.inc 's/ret = nvkm_gr_settle(/int early = atomic_read(\&chan->killed);\n&/;s/if (unlikely(atomic_read(&chan->killed)))/if (unlikely(early))/'
mutant "EXEC asks beside the handler" gr.inc "$(in_ gf100_gr_settle '{/spin_.*lock_irq/d}')"
mutant "EXEC waits without the option" gr.inc "$(in_ gf100_gr_settle 's/if (!gr->trap_kill)/if (0)/')"
mutant "PGRAPH that does not come to rest is fine" gr.inc "$(in_ gf100_gr_settle 's/return -EBUSY;/return 0;/')"
E2
bash "$here/../../box.sh" "$work" /usr/bin/bash behaviour.sh "${1:-}"
if [ "${1:-}" = --mutants ]; then exit; fi

# In this tree nouveau is switched off, so its options are given by hand. The tree is mounted read-only, its keys not at all.
tree() {
  bwrap --unshare-all --die-with-parent --new-session --clearenv --setenv PATH /usr/bin --setenv HOME /tmp --setenv LC_ALL C \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 --dev /dev --proc /proc --tmpfs /tmp \
    --ro-bind "$kernel" "$kernel" --tmpfs "$kernel/certs" --bind "$work" "$work" --chdir "$work" \
    nice make -k -j8 -C "$kernel" LLVM=1 "M=$work/patched/$sub" CONFIG_DRM_NOUVEAU=m KBUILD_MODPOST_WARN=1 \
    "KCFLAGS=-Werror -DCONFIG_DRM_NOUVEAU_MODULE=1 -DCONFIG_NOUVEAU_DEBUG=5 -DCONFIG_NOUVEAU_DEBUG_DEFAULT=3" "$@"
}
if [ "${1:-}" = --full ]; then
  targets=(modules)
else
  # The changed files, and those that include a changed header.
  targets=(nvkm/engine/device/base.o)
  for f in "$kernel/$sub"/{nouveau_{abi16,bo,chan,display,dma,drm,exec,gem,sched,uvmm},*_fence,nvif/chan*,nvkm/engine/{fifo,gr}/*}.c; do
    f=${f#"$kernel/$sub/"}; targets+=("${f%.c}.o")
  done
fi
if ! tree "${targets[@]}" > "$work/make.log" 2>&1; then tail -40 "$work/make.log" >&2; exit 1; fi
if grep -i 'warning' "$work/make.log" | grep -v 'modpost: '; then exit 1; fi
echo "patched nouveau: $(grep -c '^  CC' "$work/make.log") files compile without a warning, Clang, x86-64. Not linked into a kernel, not loaded"
