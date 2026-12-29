/* Print sizes, offsets, request numbers and constants from the kernel's own header, in the form of `queue layout`.
 * Compiled against include/uapi of a kernel tree. It opens nothing and issues no ioctl.
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <drm/nouveau_drm.h>

#include "grobj.inc" /* struct drm_nouveau_grobj_alloc and its request, cut out of the driver's nouveau_abi16.h */

#define SIZE(s) printf(#s " %zu\n", sizeof(struct s))
#define CALL(s, request) printf(#s " %zu 0x%08x\n", sizeof(struct s), (unsigned)(request))
#define FIELD(s, m) printf(#s "." #m " %zu %zu\n", offsetof(struct s, m), sizeof(((struct s *)0)->m))
#define NUMBER(n) printf(#n " %llu\n", (unsigned long long)(n))

int main(void) {
    CALL(drm_nouveau_getparam, DRM_IOCTL_NOUVEAU_GETPARAM);
    FIELD(drm_nouveau_getparam, param); FIELD(drm_nouveau_getparam, value);
    CALL(drm_nouveau_channel_alloc, DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC);
    FIELD(drm_nouveau_channel_alloc, fb_ctxdma_handle); FIELD(drm_nouveau_channel_alloc, tt_ctxdma_handle);
    FIELD(drm_nouveau_channel_alloc, channel); FIELD(drm_nouveau_channel_alloc, pushbuf_domains);
    FIELD(drm_nouveau_channel_alloc, notifier_handle); FIELD(drm_nouveau_channel_alloc, subchan);
    FIELD(drm_nouveau_channel_alloc, nr_subchan);
    CALL(drm_nouveau_channel_free, DRM_IOCTL_NOUVEAU_CHANNEL_FREE);
    FIELD(drm_nouveau_channel_free, channel);
    CALL(drm_nouveau_grobj_alloc, DRM_IOCTL_NOUVEAU_GROBJ_ALLOC);
    FIELD(drm_nouveau_grobj_alloc, channel); FIELD(drm_nouveau_grobj_alloc, handle); FIELD(drm_nouveau_grobj_alloc, class);
    CALL(drm_nouveau_gem_new, DRM_IOCTL_NOUVEAU_GEM_NEW);
    FIELD(drm_nouveau_gem_new, info.handle); FIELD(drm_nouveau_gem_new, info.domain); FIELD(drm_nouveau_gem_new, info.size);
    FIELD(drm_nouveau_gem_new, info.offset); FIELD(drm_nouveau_gem_new, info.map_handle);
    FIELD(drm_nouveau_gem_new, info.tile_mode); FIELD(drm_nouveau_gem_new, info.tile_flags);
    FIELD(drm_nouveau_gem_new, channel_hint); FIELD(drm_nouveau_gem_new, align);
    CALL(drm_gem_close, DRM_IOCTL_GEM_CLOSE);
    FIELD(drm_gem_close, handle); FIELD(drm_gem_close, pad);
    CALL(drm_nouveau_gem_cpu_prep, DRM_IOCTL_NOUVEAU_GEM_CPU_PREP);
    FIELD(drm_nouveau_gem_cpu_prep, handle); FIELD(drm_nouveau_gem_cpu_prep, flags);
    CALL(drm_nouveau_vm_init, DRM_IOCTL_NOUVEAU_VM_INIT);
    FIELD(drm_nouveau_vm_init, kernel_managed_addr); FIELD(drm_nouveau_vm_init, kernel_managed_size);
    CALL(drm_nouveau_vm_bind, DRM_IOCTL_NOUVEAU_VM_BIND);
    FIELD(drm_nouveau_vm_bind, op_count); FIELD(drm_nouveau_vm_bind, flags); FIELD(drm_nouveau_vm_bind, wait_count);
    FIELD(drm_nouveau_vm_bind, sig_count); FIELD(drm_nouveau_vm_bind, wait_ptr); FIELD(drm_nouveau_vm_bind, sig_ptr);
    FIELD(drm_nouveau_vm_bind, op_ptr);
    CALL(drm_nouveau_exec, DRM_IOCTL_NOUVEAU_EXEC);
    FIELD(drm_nouveau_exec, channel); FIELD(drm_nouveau_exec, push_count); FIELD(drm_nouveau_exec, wait_count);
    FIELD(drm_nouveau_exec, sig_count); FIELD(drm_nouveau_exec, wait_ptr); FIELD(drm_nouveau_exec, sig_ptr);
    FIELD(drm_nouveau_exec, push_ptr);
    SIZE(drm_nouveau_vm_bind_op);
    FIELD(drm_nouveau_vm_bind_op, op); FIELD(drm_nouveau_vm_bind_op, flags); FIELD(drm_nouveau_vm_bind_op, handle);
    FIELD(drm_nouveau_vm_bind_op, pad); FIELD(drm_nouveau_vm_bind_op, addr); FIELD(drm_nouveau_vm_bind_op, bo_offset);
    FIELD(drm_nouveau_vm_bind_op, range);
    SIZE(drm_nouveau_exec_push);
    FIELD(drm_nouveau_exec_push, va); FIELD(drm_nouveau_exec_push, va_len); FIELD(drm_nouveau_exec_push, flags);
    NUMBER(NOUVEAU_GETPARAM_PCI_VENDOR); NUMBER(NOUVEAU_GETPARAM_PCI_DEVICE); NUMBER(NOUVEAU_GETPARAM_CHIPSET_ID);
    NUMBER(NOUVEAU_GETPARAM_GRAPH_UNITS); NUMBER(NOUVEAU_GETPARAM_FB_SIZE); NUMBER(NOUVEAU_GETPARAM_VRAM_BAR_SIZE);
    NUMBER(NOUVEAU_GETPARAM_VRAM_USED);
    NUMBER(NOUVEAU_FIFO_ENGINE_GR); NUMBER(NOUVEAU_GEM_DOMAIN_VRAM);
    NUMBER(NOUVEAU_GEM_DOMAIN_GART); NUMBER(NOUVEAU_GEM_DOMAIN_MAPPABLE); NUMBER(NOUVEAU_GEM_DOMAIN_COHERENT);
    NUMBER(NOUVEAU_GEM_CPU_PREP_NOWAIT); NUMBER(DRM_NOUVEAU_VM_BIND_OP_MAP); NUMBER(DRM_NOUVEAU_VM_BIND_OP_UNMAP);
    return 0;
}
