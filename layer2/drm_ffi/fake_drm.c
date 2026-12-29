/* A kernel and a card for drm_worker.c to talk to. Linked only by check.sh. It opens no device: a "device file" is a memfd,
 * so a mapped buffer is real shared memory behind a real mmap.
 *
 * Written from the kernel's own header and nouveau's source, and from nothing in the Blood packages. It takes the ioctls apart
 * by <drm/nouveau_drm.h>, reads commands, descriptor and arguments through its own page list, and computes the four pointwise
 * kernels in C. If queue/ or submission/ had a field or a method wrong, they would hardly be wrong in the same way here.
 *
 *   FAKE_DRM_FAULT=N:errno:E   call number N, from 0, fails with E and does nothing
 *   FAKE_DRM_FAULT=N:hang      it never comes back
 *   FAKE_DRM_REPORT=1          counts on standard error at the end
 *   FAKE_DRM_FLIP=N            flip one result bit in lane N
 *   FAKE_DRM_VRAM=N            bytes of memory on each card, 12 GiB without it. To ask for more than is left counts as nonsense:
 *                              nouveau would move other buffers out and not say so
 *   FAKE_DRM_BAR=N             bytes of that memory which the CPU can reach at one time, 16 GiB without it. It reaches whole buffers
 *                              only. To map a larger one counts as nonsense, and a copy into it or out of it fails with EFAULT.
 *                              With "none" it reaches nothing, and to ask how much it reaches counts as nonsense too
 *   FAKE_DRM_SKIP=N            copy number N of the copy engines, from 0, does not happen, and whatever comes behind it does. That is
 *                              how it looks from here when the engine refuses one: nouveau writes a line into its log
 *   FAKE_DRM_HEARD=1           with the report, one number for each die for all that its graphics engine was told: every command and
 *                              where it lay, every descriptor and its bank. What the copy engine is told does not count
 */
#define _GNU_SOURCE
#include "drm_worker.h"

#include <drm/drm.h>
#include <drm/nouveau_drm.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#pragma STDC FP_CONTRACT OFF

/* Not in the UAPI header (drivers/gpu/drm/nouveau/nouveau_abi16.h). */
struct drm_nouveau_grobj_alloc { int channel; uint32_t handle; int class; };
#define DRM_IOCTL_NOUVEAU_GROBJ_ALLOC DRM_IOW(DRM_COMMAND_BASE + DRM_NOUVEAU_GROBJ_ALLOC, struct drm_nouveau_grobj_alloc)

#define PATH "/fake/nouveau"
#ifdef FITQ_TEST_DEVICE
/* The packed full index can use over 750 mappings per die. */
#define MOST 1024
#else
#define MOST 512
#endif
#define PAGE UINT64_C(4096)

struct buffer { uint64_t bytes, window; int handle_open, video, visible; };
struct mapped { uint64_t at, bytes, from; int buffer; };
struct job { int live, looks; uint64_t at; uint32_t words; unsigned char on[MOST]; struct timespec release; };
struct device {
    int fd, open, vm, channel, class, copier, killed, die;
    uint64_t kernel_from, kernel_to, next_window;
    struct buffer buffers[MOST];
    struct mapped maps[MOST];
    int buffer_count, map_count;
    struct job job;
    uint32_t registers[0x800], copier_registers[0x800];
    uint64_t heard, pending_at;
    uint32_t pending_word;
    int late_fault;
};

static struct device devices[8];
static int device_count;

/* What went wrong or is left over. Read by the tests. */
static _Atomic uint64_t calls, after_hang, nonsense, cpu_maps, hung, came_back, launches, copies;
static _Atomic int hanging;

static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t opened = PTHREAD_COND_INITIALIZER;
static pthread_cond_t idle_cv = PTHREAD_COND_INITIALIZER;
static int released;
static int in_fake;
/* Threads that hung and are over now, and what tells us: a value that only such a thread has, and a call when it ends. */
static uint64_t ended;
static pthread_key_t hung_here;
static pthread_once_t hung_once = PTHREAD_ONCE_INIT;

static int64_t fault_at = -1;
static int fault_how; /* errno, or HANG, or DO_AND_HANG */
enum { HANG = -1, DO_AND_HANG = -2 };
static const char *driver_name = "nouveau";
static int driver_major = 226;

static void thread_over(void *unused) {
    (void)unused;
    pthread_mutex_lock(&gate);
    ended++;
    pthread_cond_broadcast(&idle_cv);
    pthread_mutex_unlock(&gate);
}

static void make_key(void) { if (pthread_key_create(&hung_here, thread_over) != 0) abort(); }

static void hang(void) {
    pthread_once(&hung_once, make_key);
    if (pthread_setspecific(hung_here, &gate) != 0) abort();
    hung++;
    hanging = 1;
    pthread_mutex_lock(&gate);
    while (!released) pthread_cond_wait(&opened, &gate);
    came_back++;
    pthread_mutex_unlock(&gate);
}

/* Counts the call and tracks active fake_* execution under `gate` so fake_drm_release() synchronizes cleanly. */
static int enter(int *late) {
    pthread_mutex_lock(&gate);
    in_fake++;
    pthread_mutex_unlock(&gate);
    int64_t i = (int64_t)calls++;
    *late = 0;
    if (hanging) after_hang++;
    if (i != fault_at) return 0;
    if (fault_how == HANG) hang();
    else if (fault_how == DO_AND_HANG) *late = 1;
    else {
        pthread_mutex_lock(&gate);
        if (--in_fake == 0) pthread_cond_broadcast(&idle_cv);
        pthread_mutex_unlock(&gate);
        errno = fault_how;
        return 1;
    }
    return 0;
}

static int leave(int late, int result) {
    int why = errno;
    if (late) hang();
    pthread_mutex_lock(&gate);
    if (--in_fake == 0) pthread_cond_broadcast(&idle_cv);
    pthread_mutex_unlock(&gate);
    errno = why;
    return result;
}

static int wrong(int number) {
    errno = number;
    return -1;
}

/* Fault timing in the fake only. Select by global zero-based launch
 * index, so a failure on the peer can follow a clean result on die 0. */
static int inject(const char *stage) {
    const char *what = getenv("FAKE_DRM_STAGE"), *at = getenv("FAKE_DRM_AT");
    return what && !strcmp(what, stage) && launches == (at ? strtoul(at, NULL, 10) : 0);
}

/* A request that nouveau would refuse or pass over, and that no correct client sends. */
static int bad(const char *what) {
    fprintf(stderr, "fake: nonsense: %s\n", what);
    nonsense++;
    return wrong(EINVAL);
}

static struct device *of(int fd) {
    for (int i = 0; i < device_count; i++) if (devices[i].open && devices[i].fd == fd) return &devices[i];
    return NULL;
}

/* ---- The card ---- */

static int reach(struct device *d, uint64_t at, void *bytes, size_t n, int write) {
    for (size_t done = 0; done < n;) {
        struct mapped *m = NULL;
        for (int i = 0; i < d->map_count; i++) if (at + done >= d->maps[i].at && at + done < d->maps[i].at + d->maps[i].bytes) m = &d->maps[i];
        if (m == NULL) return -1;
        uint64_t inside = at + done - m->at;
        size_t piece = n - done;
        if (piece > m->bytes - inside) piece = m->bytes - inside;
        off_t where = (off_t)(d->buffers[m->buffer].window + m->from + inside);
        ssize_t got = write ? pwrite(d->fd, (char *)bytes + done, piece, where) : pread(d->fd, (char *)bytes + done, piece, where);
        if (got != (ssize_t)piece) return -1;
        done += piece;
    }
    return 0;
}

/* FNV-1a, 64 bits. */
static void hear(struct device *d, const void *bytes, size_t n) {
    for (size_t i = 0; i < n; i++) d->heard = (d->heard ^ ((const unsigned char *)bytes)[i]) * UINT64_C(0x100000001b3);
}

static uint64_t on_card(const struct device *d) {
    uint64_t n = 0;
    for (int i = 0; i < d->buffer_count; i++) if (d->buffers[i].video && d->buffers[i].handle_open) n += d->buffers[i].bytes;
    return n;
}

static uint64_t setting(const char *name, uint64_t otherwise) {
    const char *s = getenv(name);
    return s ? strtoull(s, NULL, 10) : otherwise;
}

static uint64_t card_bytes(void) { return setting("FAKE_DRM_VRAM", UINT64_C(12) << 30); }
static uint64_t bar_bytes(void) { return setting("FAKE_DRM_BAR", UINT64_C(16) << 30); }

static int no_bar(void) {
    const char *s = getenv("FAKE_DRM_BAR");
    return s != NULL && strcmp(s, "none") == 0;
}

static uint64_t wide(const uint32_t *r, unsigned method) { return (uint64_t)r[method / 4] << 32 | r[method / 4 + 1]; }

#ifdef FITQ_TEST_DEVICE
#include "../simulator/fitq_device.h"
#endif

static int launch(struct device *d) {
    const uint32_t *r = d->registers;
    uint32_t q[64], code[48];
    unsigned char bank[512];
    if (r[0] != 0xa1c0 || r[0x77c / 4] != 0xff000000 || r[0x214 / 4] != 0xfe000000) return -1;
    if (reach(d, (uint64_t)r[0x2b4 / 4] << 8, q, sizeof q, 0) != 0) return -1;
    uint64_t bank_at = (uint64_t)(q[30] & 0xff) << 32 | q[29], stack = wide(r, 0x790), share = wide(r, 0x2e4);
    uint32_t lanes = q[18] >> 16, entry = q[8], slot = (entry - 0x80) / 0x100;
    hear(d, q, sizeof q);
    if (reach(d, bank_at, bank, sizeof bank, 0) == 0) hear(d, bank, sizeof bank);
#ifdef FITQ_TEST_DEVICE
    uint64_t stored = 0;
    if (entry == 0) {
        if (fitq_launch(d, (uint64_t)r[0x2b4 / 4] << 8, &stored, &lanes) != 0) return -1;
        goto over;
    }
#endif
    if (q[12] != 1 || q[13] != 0x10001 || q[19] != 0x10001 || lanes == 0 || lanes > 1024 || slot > 3 || entry != 0x80 + 0x100 * slot) return -1;
    if (reach(d, bank_at, bank, sizeof bank, 0) != 0 || reach(d, wide(r, 0x1608) + entry, code, sizeof code, 0) != 0) return -1;
    if (code[0] == 0 && code[1] == 0) return -1;
    unsigned char byte;
    /* Thirteen units, and the last byte of the last one's share has to be there. Reading is as good as writing for that. */
    if (reach(d, stack + 13 * share - 1, &byte, 1, 0) != 0) return -1;
    uint64_t in, x, out;
    float scale;
    memcpy(&in, bank + 0x140, 8);
    memcpy(&scale, bank + 0x148, 4);
    memcpy(&x, bank + 0x150, 8);
    memcpy(&out, bank + 0x158, 8);
    const char *flip = getenv("FAKE_DRM_FLIP");
    unsigned long lane = flip ? strtoul(flip, NULL, 10) : lanes;
    for (uint32_t i = 0; i < lanes; i++) {
        unsigned char value;
        float factor;
        if (reach(d, in + i, &value, 1, 0) != 0 || reach(d, x + 4 * i, &factor, 4, 0) != 0) return -1;
        float scaled = (slot < 2 ? (float)(signed char)value : (float)value) * scale;
        float result = slot % 2 ? scaled + factor : scaled * factor;
        if (i == lane) ((unsigned char *)&result)[0] ^= 1;
        if (reach(d, out + 4 * i, &result, 4, 1) != 0) return -1;
    }
#ifdef FITQ_TEST_DEVICE
over:
    if (entry == 0) out = stored;
#endif
    if (inject("pause")) {
        fputs("fake: work before fence\n", stderr);
        fflush(stderr);
        raise(SIGSTOP);
    }
    if (inject("early")) {
        d->pending_at = out;
        if (reach(d, out, &d->pending_word, 4, 0)) return -1;
        uint32_t poison = 0xffa5a5a5;
        if (reach(d, out, &poison, 4, 1)) return -1;
    }
    if (inject("late")) d->late_fault = 1;
    if (inject("trap")) d->killed = 1;
    // The semaphore itself is emitted by run() after the launch.
    if (inject("tail")) d->late_fault = 2;
    if (inject("foreign")) d->late_fault = 3;
    if (getenv("FAKE_DRM_TRACE"))
        fprintf(stderr, "launch die=%d code=%llu out=%llu lanes=%u\n", d->die,
                (unsigned long long)wide(r, 0x1608), (unsigned long long)out, lanes);
    launches++;
    return 0;
}

/* One command for the copy engine, by cla0b5.h: a line of bytes from one address to another, or a number when all of that is done. */
static int tell_copier(struct device *d, uint32_t method, uint32_t data) {
    uint32_t *r = d->copier_registers;
    if (method != 0 && method != 0x240 && method != 0x244 && method != 0x248 && method != 0x300 && (method < 0x400 || method > 0x40c) && method != 0x418) return -1;
    r[method / 4] = data;
    if (method != 0x300) return 0;
    if (!d->copier || r[0] != 0xa0b5) return -1;
    if (data == 0xc) return reach(d, wide(r, 0x240), &r[0x248 / 4], 4, 1);
    uint32_t bytes = r[0x418 / 4];
    if (data != 0x182 || bytes == 0) return -1;
    if (copies++ == setting("FAKE_DRM_SKIP", UINT64_MAX)) return 0;
    char part[1 << 14];
    for (uint32_t done = 0; done < bytes;) {
        uint32_t piece = bytes - done < sizeof part ? bytes - done : (uint32_t)sizeof part;
        if (reach(d, wide(r, 0x400) + done, part, piece, 0) != 0 || reach(d, wide(r, 0x408) + done, part, piece, 1) != 0) return -1;
        done += piece;
    }
    return 0;
}

/* Commands of cl906f.h: form 31:29, count or data 28:16, subchannel 15:13, method 11:0. Anything odd ends the channel. */
static int run(struct device *d, uint64_t at, uint32_t words) {
    for (uint32_t i = 0; i < words;) {
        uint32_t header, data;
        if (reach(d, at + 4 * i++, &header, 4, 0) != 0) return -1;
        uint32_t form = header >> 29, count = header >> 16 & 0x1fff, subchannel = header >> 13 & 7, method = (header & 0xfff) * 4;
        if ((header & (1u << 12)) != 0) return -1;
        if (form != 1 && form != 3 && form != 4) return -1;
        for (uint32_t k = 0; k < (form == 4 ? 1 : count); k++) {
            if (form == 4) data = count;
            else if (i >= words || reach(d, at + 4 * i++, &data, 4, 0) != 0) return -1;
            uint32_t m = form == 1 ? method + 4 * k : method;
            if (m >= 0x2000) return -1;
            if (subchannel == 4) {
                if (form != 1 || tell_copier(d, m, data) != 0) return -1;
                continue;
            }
            hear(d, (uint64_t[]){at + 4 * (i - 1), (uint64_t)m << 32 | data}, 16);
            if (m == 0x1c && subchannel == 0) {
                uint32_t number = d->registers[0x18 / 4];
                if (d->late_fault == 3) number += 1;
                if (data != 2 || reach(d, wide(d->registers, 0x10), &number, 4, 1) != 0) return -1;
                if (d->late_fault == 2 && reach(d, wide(d->registers, 0x10) + 12, &number, 4, 1)) return -1;
            } else if (m >= 0x100 || m == 0) {
                if (subchannel != 1 || !d->class) return -1;
            } else if (subchannel != 0) return -1;
            d->registers[m / 4] = data;
            if (m == 0x2bc && (data != 3 || launch(d) != 0)) return -1;
        }
    }
    return 0;
}

/* ---- The kernel ---- */

/* As drm_gpuvm: whatever lies there is taken away, and what sticks out stays. */
static int cut(struct device *d, uint64_t at, uint64_t bytes) {
    for (int i = 0; i < d->map_count;) {
        struct mapped m = d->maps[i];
        if (m.at + m.bytes <= at || at + bytes <= m.at) { i++; continue; }
        d->maps[i] = d->maps[--d->map_count];
        if (m.at < at) {
            if (d->map_count == MOST) return -1;
            d->maps[d->map_count++] = (struct mapped){m.at, at - m.at, m.from, m.buffer};
        }
        if (m.at + m.bytes > at + bytes) {
            if (d->map_count == MOST) return -1;
            uint64_t gone = at + bytes - m.at;
            d->maps[d->map_count++] = (struct mapped){at + bytes, m.bytes - gone, m.from + gone, m.buffer};
        }
    }
    return 0;
}

static int bind(struct device *d, const struct drm_nouveau_vm_bind *a) {
    if (!d->vm) return wrong(ENOSYS);
    if (a->flags || a->wait_count || a->sig_count || a->wait_ptr || a->sig_ptr || a->op_count != 1 || a->op_ptr == 0) return bad("VM_BIND");
    const struct drm_nouveau_vm_bind_op *o = (const void *)(uintptr_t)a->op_ptr;
    if (o->flags || o->pad || o->addr % PAGE || o->range % PAGE || o->range == 0 || o->addr >= UINT64_C(1) << 40) return bad("VM_BIND operation");
    if (o->addr < d->kernel_to && d->kernel_from < o->addr + o->range) return bad("VM_BIND in the kernel's range");
    if (o->op == DRM_NOUVEAU_VM_BIND_OP_UNMAP) {
        if (o->handle || o->bo_offset) return bad("VM_BIND unmap with a buffer");
        if (d->job.live) bad("unmap under a job");
        return cut(d, o->addr, o->range);
    }
    if (o->op != DRM_NOUVEAU_VM_BIND_OP_MAP) return bad("VM_BIND operation number");
    if (o->handle == 0 || (int)o->handle > d->buffer_count || !d->buffers[o->handle - 1].handle_open) return wrong(ENOENT);
    if (o->bo_offset + o->range > d->buffers[o->handle - 1].bytes) return wrong(EINVAL);
    if (d->map_count == MOST || cut(d, o->addr, o->range) != 0) return wrong(ENOMEM);
    d->maps[d->map_count++] = (struct mapped){o->addr, o->range, o->bo_offset, (int)o->handle - 1};
    return 0;
}

static int fresh(struct device *d, struct drm_nouveau_gem_new *a) {
    uint32_t domain = a->info.domain;
    /* nouveau lets the CPU reach every buffer on a Kepler. Here only one that was asked for as such. */
    int visible = domain == (NOUVEAU_GEM_DOMAIN_VRAM | NOUVEAU_GEM_DOMAIN_MAPPABLE), video = visible || domain == NOUVEAU_GEM_DOMAIN_VRAM;
    if (!video && domain != (NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE | NOUVEAU_GEM_DOMAIN_COHERENT)) return bad("GEM_NEW domain");
    if (a->info.size == 0 || a->info.tile_mode || a->info.tile_flags || a->channel_hint || a->align) return bad("GEM_NEW");
    if (d->buffer_count == MOST) return wrong(ENOMEM);
    /* Large pages on the card, unless it is less than one. */
    uint64_t step = video && a->info.size >= 0x20000 ? 0x20000 : PAGE, bytes = (a->info.size + step - 1) / step * step;
    if (video && on_card(d) + bytes > card_bytes()) return bad("more memory than the card has left");
    struct buffer *b = &d->buffers[d->buffer_count++];
    *b = (struct buffer){.bytes = bytes, .window = d->next_window, .handle_open = 1, .video = video, .visible = visible};
    /* A page between two, so that a copy past an end shows. */
    d->next_window += bytes + PAGE;
    if (ftruncate(d->fd, (off_t)d->next_window) != 0) return -1;
    unsigned char *old = malloc(bytes);
    if (old == NULL) return wrong(ENOMEM);
    memset(old, 0xa5, bytes);
    ssize_t n = video && !visible ? 0 : pwrite(d->fd, old, bytes, (off_t)b->window);
    free(old);
    if (n < 0) return -1;
    a->info.handle = (uint32_t)d->buffer_count;
    a->info.domain = video ? NOUVEAU_GEM_DOMAIN_VRAM : NOUVEAU_GEM_DOMAIN_GART;
    a->info.size = bytes;
    a->info.map_handle = b->window;
    return 0;
}

static int queue(struct device *d, const struct drm_nouveau_exec *a) {
    if (!d->vm) return wrong(ENOSYS);
    if (!d->channel || (int)a->channel != d->channel) return wrong(ENOENT);
    if (d->killed) return wrong(ENODEV);
    if (a->wait_count || a->sig_count || a->wait_ptr || a->sig_ptr || a->push_count > 1 || d->job.live) return bad("EXEC");
    struct job *j = &d->job;
    *j = (struct job){.live = 1, .looks = 2};
    for (int i = 0; i < d->map_count; i++) j->on[d->maps[i].buffer] = 1;
    if (a->push_count == 0) return 0;
    const struct drm_nouveau_exec_push *p = (const void *)(uintptr_t)a->push_ptr;
    if (p == NULL || p->flags || p->va_len == 0 || p->va_len % 4 || p->va_len >= 1 << 23) return bad("EXEC push");
    j->at = p->va;
    j->words = p->va_len / 4;
    j->looks = 3;
    if (inject("delay")) {
        /* A busy job, not a blocking syscall. The caller must keep
         * polling while the GPU semaphore is still zero. */
        if (clock_gettime(CLOCK_MONOTONIC, &j->release)) return bad("clock");
        j->release.tv_sec++;
        fputs("fake: work before fence\n", stderr);
    }
    return 0;
}

/* Time passes when somebody looks. */
static int look(struct device *d, const struct drm_nouveau_gem_cpu_prep *a) {
    if (a->handle == 0 || (int)a->handle > d->buffer_count || !d->buffers[a->handle - 1].handle_open) return wrong(ENOENT);
    if (a->flags != NOUVEAU_GEM_CPU_PREP_NOWAIT) return bad("GEM_CPU_PREP");
    struct job *j = &d->job;
    if (!j->live || !j->on[a->handle - 1]) return 0;
    if (d->pending_at) {
        if (reach(d, d->pending_at, &d->pending_word, 4, 1)) return bad("delayed store");
        d->pending_at = 0;
        j->live = 0;
        return 0;
    }
    if (j->release.tv_sec) {
        struct timespec now;
        if (clock_gettime(CLOCK_MONOTONIC, &now)) return bad("clock");
        if (now.tv_sec < j->release.tv_sec ||
            (now.tv_sec == j->release.tv_sec && now.tv_nsec < j->release.tv_nsec))
            return wrong(EBUSY);
    }
    if (--j->looks > 0) return wrong(EBUSY);
    if (j->words > 0 && run(d, j->at, j->words) != 0) d->killed = 1;
    if (d->pending_at) return wrong(EBUSY);
    if (!j->words && d->late_fault == 1) d->killed = 1;
    j->live = 0;
    return 0;
}

static int answer(struct device *d, unsigned long request, void *arg) {
    switch (request) {
    case DRM_IOCTL_VERSION: {
        struct drm_version *v = arg;
        size_t n = strlen(driver_name);
        if (v->name != NULL) memcpy(v->name, driver_name, n < v->name_len ? n : v->name_len);
        v->name_len = n;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_GETPARAM: {
        struct drm_nouveau_getparam *p = arg;
        switch (p->param) {
        case NOUVEAU_GETPARAM_PCI_VENDOR: p->value = 0x10de; return 0;
        case NOUVEAU_GETPARAM_PCI_DEVICE: p->value = 0x102d; return 0;
        case NOUVEAU_GETPARAM_CHIPSET_ID: p->value = getenv("FAKE_DRM_GK110B") ? 0xf1 : 0xf2; return 0;
        case NOUVEAU_GETPARAM_GRAPH_UNITS:
            p->value = UINT64_C(6) << 32 | (getenv("FAKE_DRM_WRONG_UNITS") ? 12 : 13) << 8 | 5;
            return 0;
        case NOUVEAU_GETPARAM_FB_SIZE: p->value = card_bytes(); return 0;
        case NOUVEAU_GETPARAM_VRAM_BAR_SIZE:
            if (no_bar()) return bad("GETPARAM");
            p->value = bar_bytes();
            return 0;
        case NOUVEAU_GETPARAM_VRAM_USED: p->value = on_card(d); return 0;
        default: return bad("GETPARAM");
        }
    }
    case DRM_IOCTL_NOUVEAU_VM_INIT: {
        const struct drm_nouveau_vm_init *p = arg;
        if (d->vm || d->channel || d->buffer_count) return wrong(ENOSYS);
        if (p->kernel_managed_size == 0 || p->kernel_managed_addr + p->kernel_managed_size > UINT64_C(1) << 47) return bad("VM_INIT");
        d->vm = 1;
        d->kernel_from = p->kernel_managed_addr;
        d->kernel_to = p->kernel_managed_addr + p->kernel_managed_size;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_CHANNEL_ALLOC: {
        struct drm_nouveau_channel_alloc *p = arg;
        if (p->fb_ctxdma_handle != ~0u || p->tt_ctxdma_handle != NOUVEAU_FIFO_ENGINE_GR || p->nr_subchan || d->channel) return bad("CHANNEL_ALLOC");
        p->channel = d->channel = 5;
        p->pushbuf_domains = NOUVEAU_GEM_DOMAIN_VRAM | NOUVEAU_GEM_DOMAIN_GART;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_GROBJ_ALLOC: {
        const struct drm_nouveau_grobj_alloc *p = arg;
        if (p->channel != d->channel) return wrong(ENOENT);
        if ((p->class != 0xa1c0 && p->class != 0xa0b5) || p->handle == ~0u) return bad("GROBJ_ALLOC");
        if (p->class == 0xa1c0) d->class = 1;
        else d->copier = 1;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_CHANNEL_FREE: {
        const struct drm_nouveau_channel_free *p = arg;
        if (d->channel == 0 || p->channel != d->channel) return wrong(ENOENT);
        d->channel = d->class = d->copier = d->job.live = 0;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_GEM_NEW: return fresh(d, arg);
    case DRM_IOCTL_GEM_CLOSE: {
        const struct drm_gem_close *p = arg;
        if (p->pad || p->handle == 0 || (int)p->handle > d->buffer_count || !d->buffers[p->handle - 1].handle_open) return bad("GEM_CLOSE");
        d->buffers[p->handle - 1].handle_open = 0;
        /* Start a fresh handle table only once absolutely nothing can
         * still refer to it. This lets long sessions reuse GEM handles. */
        if (!d->map_count && !d->job.live) {
            for (int i = 0; i < d->buffer_count; i++) if (d->buffers[i].handle_open) return 0;
            if (ftruncate(d->fd, 0)) return -1;
            d->buffer_count = 0;
            d->next_window = 0x100000;
        }
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_GEM_CPU_PREP: return look(d, arg);
    case DRM_IOCTL_NOUVEAU_VM_BIND: return bind(d, arg);
    case DRM_IOCTL_NOUVEAU_EXEC: return queue(d, arg);
    default: return bad("request number");
    }
}

/* ---- What drm_worker.c calls ---- */

static int fake_open(const char *path) {
    int late;
    if (enter(&late)) return -1;
    int peer = !strcmp(path, "/fake/peer");
    if (strcmp(path, PATH) && !peer && strcmp(path, "/fake/alias")) return leave(late, wrong(ENOENT));
    if (device_count == 8) return leave(late, wrong(EMFILE));
    int fd = memfd_create("fake-nouveau", MFD_CLOEXEC);
    if (fd >= 0) {
        struct device *d = &devices[device_count++];
        d->fd = fd;
        d->die = peer;
        d->open = 1;
        d->next_window = 0x100000;
        d->heard = UINT64_C(0xcbf29ce484222325);
    }
    return leave(late, fd);
}

static int fake_fstat(int fd, struct stat *st) {
    int late;
    if (enter(&late)) return -1;
    int result = fstat(fd, st);
    st->st_mode = S_IFCHR | 0600;
    struct device *d = of(fd);
    st->st_rdev = makedev((unsigned)driver_major, 128 + (d ? d->die : 0));
    return leave(late, result);
}

static int fake_ioctl(int fd, unsigned long request, void *arg) {
    int late;
    if (enter(&late)) return -1;
    struct device *d = of(fd);
    return leave(late, d == NULL ? wrong(EBADF) : answer(d, request, arg));
}

static void *fake_mmap(int fd, size_t bytes, uint64_t window) {
    int late;
    if (enter(&late)) return MAP_FAILED;
    struct device *d = of(fd);
    void *at = MAP_FAILED;
    errno = EINVAL;
    for (int i = 0; d != NULL && i < d->buffer_count; i++) {
        const struct buffer *b = &d->buffers[i];
        if (b->window != window || b->bytes != bytes || !b->handle_open || (b->video && !b->visible)) continue;
        /* The kernel lets this one through as well. Only the first touch of it fails. */
        int out_of_reach = b->video && bytes > bar_bytes();
        if (out_of_reach) (void)bad("mmap of more than the BAR");
        at = mmap(NULL, bytes, out_of_reach ? PROT_NONE : PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)window);
    }
    if (at == MAP_FAILED) bad("mmap");
    else cpu_maps++;
    (void)leave(late, 0);
    return at;
}

static int fake_munmap(void *at, size_t bytes) {
    int late;
    if (enter(&late)) return -1;
    int result = munmap(at, bytes);
    if (result == 0) cpu_maps--;
    return leave(late, result);
}

static int fake_close(int fd) {
    int late;
    int fail = enter(&late);
    int why = errno;
    struct device *d = of(fd);
    if (d == NULL) {
        int r = bad("close");
        return fail ? r : leave(late, r);
    }
    /* On Linux, close(2) releases the fd even when it returns an error such as EINTR or EIO. */
    d->open = 0;
    int result = close(fd);
    if (fail) {
        errno = why;
        return -1;
    }
    return leave(late, result);
}

static ssize_t fake_pread(int fd, void *to, size_t bytes, off_t from) {
    int late;
    if (enter(&late)) return -1;
    ssize_t n = pread(fd, to, bytes, from);
    (void)leave(late, 0);
    return n;
}

static ssize_t fake_pwrite(int fd, const void *from, size_t bytes, off_t to) {
    int late;
    if (enter(&late)) return -1;
    ssize_t n = pwrite(fd, from, bytes, to);
    (void)leave(late, 0);
    return n;
}

const struct k80_drm_ops k80_linux_calls = {
    .open = fake_open, .fstat = fake_fstat, .ioctl = fake_ioctl, .mmap = fake_mmap,
    .munmap = fake_munmap, .close = fake_close, .pread = fake_pread, .pwrite = fake_pwrite,
};

/* ---- For the tests ---- */

/* `at` counts from the calls made so far. `how` is an errno, HANG or DO_AND_HANG. */
void fake_drm_fault(uint64_t at, int32_t how) {
    fault_how = how;
    fault_at = (int64_t)(calls + at);
}

/* Lets every hung call come back and waits until its thread is over, so that whoever looks at the counts then sees every call that
 * thread still made. If the worker outlives this deadline the counts cannot be trusted. */
void fake_drm_release(void) {
    struct timespec until;
    if (clock_gettime(CLOCK_MONOTONIC, &until) != 0) abort();
    until.tv_sec += 5;
    pthread_mutex_lock(&gate);
    released = 1;
    pthread_cond_broadcast(&opened);
    while (came_back < hung || in_fake > 0 || ended < hung) {
        int err = pthread_cond_clockwait(&idle_cv, &gate, CLOCK_MONOTONIC, &until);
        if (err != 0) {
            fprintf(stderr, "fake: worker did not retire before inspection (%s)\n", strerror(err));
            abort();
        }
    }
    pthread_mutex_unlock(&gate);
}

/* The device file answers as another driver's, or as no DRM device. */
void fake_drm_disguise(int32_t what) {
    driver_name = what == 1 ? "nvidia-drm" : "nouveau";
    driver_major = what == 2 ? 195 : 226;
}

/* Takes the memory from under every mapping, as when a card falls off the bus. Touching one is SIGBUS now. */
void fake_drm_pull(void) {
    for (int i = 0; i < device_count; i++) if (devices[i].open && ftruncate(devices[i].fd, 0) != 0) abort();
}

uint64_t fake_drm_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000 + (uint64_t)t.tv_nsec / 1000000;
}

enum count { CALLS, AFTER_HANG, NONSENSE, CPU_MAPS, HANDLES, GPU_MAPS, CHANNELS, FILES, KILLED, LAUNCHES };

uint64_t fake_drm_count(int32_t what) {
    uint64_t n = 0;
    switch (what) {
    case CALLS: return calls;
    case AFTER_HANG: return after_hang;
    case NONSENSE: return nonsense;
    case CPU_MAPS: return cpu_maps;
    case LAUNCHES: return launches;
    default: break;
    }
    for (int i = 0; i < device_count; i++) {
        const struct device *d = &devices[i];
        if (what == KILLED) n += (uint64_t)d->killed;
        if (!d->open) continue;
        if (what == FILES) n++;
        if (what == CHANNELS) n += d->channel != 0;
        if (what == GPU_MAPS) n += (uint64_t)d->map_count;
        for (int b = 0; what == HANDLES && b < d->buffer_count; b++) n += (uint64_t)d->buffers[b].handle_open;
    }
    return n;
}

__attribute__((constructor)) static void read_fault(void) {
    const char *s = getenv("FAKE_DRM_FAULT");
    long long at;
    int number;
    if (s == NULL) return;
    if (sscanf(s, "%lld:errno:%d", &at, &number) == 2 && number > 0) fault_how = number;
    else if (sscanf(s, "%lld:", &at) == 1 && strstr(s, ":hang") != NULL) fault_how = HANG;
    else abort();
    fault_at = at;
}

__attribute__((destructor)) static void report(void) {
    if (getenv("FAKE_DRM_REPORT") == NULL) return;
    fprintf(stderr, "fake: calls %llu, after hang %llu, nonsense %llu, launches %llu, left: files %llu, channels %llu, handles %llu, card maps %llu, cpu maps %llu\n",
            (unsigned long long)calls, (unsigned long long)after_hang, (unsigned long long)nonsense, (unsigned long long)launches,
            (unsigned long long)fake_drm_count(FILES), (unsigned long long)fake_drm_count(CHANNELS), (unsigned long long)fake_drm_count(HANDLES),
            (unsigned long long)fake_drm_count(GPU_MAPS), (unsigned long long)cpu_maps);
    if (copies) fprintf(stderr, "fake: copies %llu\n", (unsigned long long)copies);
    if (getenv("FAKE_DRM_HEARD"))
        for (int i = 0; i < device_count; i++) fprintf(stderr, "fake: die %d heard %016llx\n", devices[i].die, (unsigned long long)devices[i].heard);
}
