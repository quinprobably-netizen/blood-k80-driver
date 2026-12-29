/* The operating system and the card of drm_worker.h, for the tests of the lease. Linked in place of linux_ops.c.
 *
 * It computes nothing. A launch takes as long as the test says, by the clock, and then writes its number into the buffer that the
 * die got first. So the log below has the true start and end of each launch, whatever the guard believes about them.
 * GEM_CPU_PREP answers as nouveau does: a launch is on the buffers that were mapped when it was queued, and every other buffer is idle.
 * guard.c asks sysfs which die a node is. The linker gives that call to the function below, so guard.c is the one of the program.
 */
#define _GNU_SOURCE
#include "card.h"
#include "drm_worker.h"

#include <drm/drm.h>
#include <drm/nouveau_drm.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#define BUFFERS 32

struct buffer { uint64_t window, bytes, at; int open, mapped, on; };
struct card { int fd, die, running, killed, kills; uint64_t to; uint32_t number; struct buffer buffers[BUFFERS]; int count; };

uint64_t card_work_ns[2];
int card_kills[2];
void (*card_inside)(uint64_t);
int64_t card_hangs_at = -1;
uint32_t card_hangs_request;
const char *card_belongs[3] = {"../../../0000:03:00.0", "../../../0000:04:00.0", "../../../0000:05:00.0"};
char card_asked[8];

static struct card cards[4];
static int card_count;
static struct card_launch launches[8192];
static int launch_count;
static _Atomic uint64_t calls, overlaps, hung;
static pthread_mutex_t gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t opened = PTHREAD_COND_INITIALIZER, back = PTHREAD_COND_INITIALIZER;
static int released, waiting;

uint64_t card_now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) abort();
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
uint64_t card_calls(void) { return calls; }
uint64_t card_overlaps(void) { return overlaps; }
uint64_t card_hung(void) { return hung; }
int card_launches(const struct card_launch **log) { *log = launches; return launch_count; }

void card_release(void) {
    pthread_mutex_lock(&gate);
    released = 1;
    pthread_cond_broadcast(&opened);
    while (waiting > 0) pthread_cond_wait(&back, &gate);
    pthread_mutex_unlock(&gate);
}

static int wrong(int why) { errno = why; return -1; }

/* What has happened on the cards since the last call. */
static void settle(void) {
    uint64_t now = card_now();
    for (int i = 0; i < card_count; i++) {
        struct card *c = &cards[i];
        if (!c->running || now < c->to) continue;
        c->running = 0;
        if (c->kills) c->killed = 1;
        else if (c->number != 0 && pwrite(c->fd, &c->number, 4, (off_t)c->buffers[0].window) != 4) abort();
        for (int b = 0; b < c->count; b++) c->buffers[b].on = 0;
    }
}

static void enter(uint32_t request) {
    static int64_t matching;
    uint64_t call = calls++;
    if (card_inside != NULL) card_inside(call);
    int64_t at = card_hangs_request == 0 ? (int64_t)call : _IOC_NR(request) == card_hangs_request ? matching++ : -2;
    if (card_hangs_at >= 0 && at == card_hangs_at) {
        pthread_mutex_lock(&gate);
        waiting++;
        hung++;
        while (!released) pthread_cond_wait(&opened, &gate);
        if (--waiting == 0) pthread_cond_broadcast(&back);
        pthread_mutex_unlock(&gate);
    }
    settle();
}

static struct card *of(int fd) {
    for (int i = 0; i < card_count; i++) if (cards[i].fd == fd) return &cards[i];
    abort();
}

static int card_open(const char *path) {
    enter(0);
    if (strncmp(path, "/die/", 5) != 0 || path[5] < '0' || path[5] > '2') return wrong(ENOENT);
    int fd = memfd_create("card", MFD_CLOEXEC);
    if (fd < 0 || card_count == 4) abort();
    cards[card_count++] = (struct card){.fd = fd, .die = path[5] - '0'};
    return fd;
}

static int card_fstat(int fd, struct stat *st) {
    enter(0);
    memset(st, 0, sizeof *st);
    st->st_mode = S_IFCHR | 0600;
    st->st_rdev = makedev(226, 128 + of(fd)->die);
    return 0;
}

/* A call like any other, so whatever goes wrong inside a device call in these tests goes wrong in here too. */
ssize_t __wrap_readlink(const char *path, char *to, size_t bytes) {
    enter(0);
    for (int die = 0; die < 3; die++) {
        char node[64];
        snprintf(node, sizeof node, "/sys/dev/char/226:%d/device", 128 + die);
        if (strcmp(path, node) != 0) continue;
        size_t asked = strlen(card_asked);
        if (asked == sizeof card_asked - 1) abort();
        card_asked[asked] = (char)('0' + die);
        if (card_belongs[die] == NULL) return wrong(ENOENT);
        /* What doesn't fit is cut off without a word, and there is no zero at the end. */
        size_t n = strlen(card_belongs[die]);
        if (n > bytes) n = bytes;
        memcpy(to, card_belongs[die], n);
        return (ssize_t)n;
    }
    fprintf(stderr, "card.c: nobody should ask for %s\n", path);
    abort();
}

static struct buffer *by_handle(struct card *c, uint32_t handle) {
    return handle == 0 || (int)handle > c->count || !c->buffers[handle - 1].open ? NULL : &c->buffers[handle - 1];
}

static int bind(struct card *c, const struct drm_nouveau_vm_bind *a) {
    const struct drm_nouveau_vm_bind_op *o = (const void *)(uintptr_t)a->op_ptr;
    if (a->op_count != 1 || o == NULL) return wrong(EINVAL);
    /* Whatever is there goes away, also under a new mapping. */
    for (int i = 0; i < c->count; i++) {
        struct buffer *b = &c->buffers[i];
        if (b->mapped && o->addr < b->at + b->bytes && b->at < o->addr + o->range) b->mapped = 0;
    }
    if (o->op == DRM_NOUVEAU_VM_BIND_OP_UNMAP) return 0;
    struct buffer *b = by_handle(c, o->handle);
    if (b == NULL) return wrong(ENOENT);
    b->mapped = 1;
    b->at = o->addr;
    return 0;
}

static int queue(struct card *c, const struct drm_nouveau_exec *a) {
    if (c->killed) return wrong(ENODEV);
    if (c->running) { overlaps++; return wrong(EBUSY); }
    if (launch_count == (int)(sizeof launches / sizeof *launches)) abort();
    uint64_t now = card_now();
    c->running = 1;
    c->kills = card_kills[c->die];
    c->to = now + card_work_ns[c->die];
    c->number = a->push_count != 0 ? (uint32_t)launch_count + 1 : 0;
    for (int i = 0; i < c->count; i++) c->buffers[i].on = c->buffers[i].mapped;
    launches[launch_count++] = (struct card_launch){.die = c->die, .from = now, .to = c->to};
    return 0;
}

static int card_ioctl(int fd, unsigned long request, void *arg) {
    enter((uint32_t)request);
    struct card *c = of(fd);
    switch (request) {
    case DRM_IOCTL_VERSION: {
        struct drm_version *v = arg;
        memcpy(v->name, "nouveau", 7);
        v->name_len = 7;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_GEM_NEW: {
        struct drm_nouveau_gem_new *a = arg;
        if (c->count == BUFFERS) return wrong(ENOMEM);
        struct buffer *b = &c->buffers[c->count++];
        *b = (struct buffer){.window = (uint64_t)c->count << 24, .bytes = a->info.size, .open = 1};
        if (ftruncate(fd, (off_t)(b->window + b->bytes)) != 0) abort();
        a->info.handle = (uint32_t)c->count;
        a->info.map_handle = b->window;
        return 0;
    }
    case DRM_IOCTL_GEM_CLOSE: {
        struct buffer *b = by_handle(c, ((const struct drm_gem_close *)arg)->handle);
        if (b == NULL) return wrong(EINVAL);
        b->open = 0;
        return 0;
    }
    case DRM_IOCTL_NOUVEAU_VM_BIND: return bind(c, arg);
    case DRM_IOCTL_NOUVEAU_EXEC: return queue(c, arg);
    case DRM_IOCTL_NOUVEAU_GEM_CPU_PREP: {
        const struct drm_nouveau_gem_cpu_prep *a = arg;
        const struct buffer *b = by_handle(c, a->handle);
        if (b == NULL) return wrong(ENOENT);
        return b->on ? wrong(EBUSY) : 0;
    }
    default: return 0;
    }
}

static void *card_mmap(int fd, size_t bytes, uint64_t window) {
    enter(0);
    return mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)window);
}
static int card_munmap(void *at, size_t bytes) { enter(0); return munmap(at, bytes); }
static int card_close(int fd) { enter(0); of(fd)->fd = -1; return close(fd); }
static ssize_t card_pread(int fd, void *to, size_t bytes, off_t from) { enter(0); return pread(fd, to, bytes, from); }
static ssize_t card_pwrite(int fd, const void *from, size_t bytes, off_t to) { enter(0); return pwrite(fd, from, bytes, to); }

const struct k80_drm_ops k80_linux_calls = {
    .open = card_open, .fstat = card_fstat, .ioctl = card_ioctl, .mmap = card_mmap,
    .munmap = card_munmap, .close = card_close, .pread = card_pread, .pwrite = card_pwrite,
};
