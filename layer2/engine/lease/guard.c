/* No device call without a fresh lease, and no launch before its die has rested.
 *
 * The lease is the page of cuda/launch.c: 4096 bytes behind NANO_GUARD_FD, the first eight of them one word, with the pace in
 * percent below and the supervisor's monotonic milliseconds above. Here it has to be a memfd sealed against a change of size,
 * because reading a page that somebody cut off is SIGBUS. The first bad reading is the last. Whatever goes wrong here stays wrong,
 * because a caller that got one refusal must not find the next call working.
 *
 * The lease speaks for two dies, but the worker is only given two names. So NANO_GUARD_BOARD has the PCI addresses of those dies in
 * order, and a file counts only if it is open on the die whose turn it is. nouveau can't be asked for the address through a render
 * node: it has no fdinfo, and GET_UNIQUE is refused there. So sysfs is asked, by the device number of the open file. No other device
 * gets that number while the file is open, because the kernel frees it with the last reference to the card (drm_drv.c, 7.4-rc7).
 *
 * The pace is a share of time for each die. After a launch that kept a die busy for B, the next one on that die waits until the
 * die has been idle for B * (100 - pace) / pace. The lowest pace counts that was read since the launch.
 *   - B begins before the EXEC and ends when a buffer that was mapped before that EXEC is first seen idle, so it is never too short.
 *   - Nothing is saved up. A long idle time does not shorten a later rest.
 *   - An EXEC without commands is a launch too. It is short, and so is its rest.
 *
 * One thread makes all calls, and it is the one that waits here. While it rests one die it has to go on looking at the other.
 * Otherwise it would find the end of that launch only after the rest, take the rest for work, and below 50 percent each rest would be
 * longer than the one before.
 *
 * The dies are only touched by the thread in drm_worker.c. `lost` and the page are read by the caller's thread as well.
 */
#define _GNU_SOURCE
#include "guard.h"
#include "drm_worker.h"

#include <drm/drm.h>
#include <drm/nouveau_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#define LEASE_BYTES 4096
#define LEASE_ENDS_MS 480
#define DIES 2
/* Between two looks at the lease while nothing else is going on, and at a launch that is under way. */
#define SLICE_NS UINT64_C(5000000)
#define WATCH_NS UINT64_C(100000)

_Static_assert(sizeof(_Atomic uint64_t) == 8 && _Alignof(_Atomic uint64_t) == 8, "the word is read at once");

struct die {
    int fd; /* -1 once closed */
    dev_t device;
    /* A buffer that was mapped before the last EXEC and still is, 0 for none. Every fence of the die is on it. */
    uint32_t witness;
    uint64_t at, bytes;
    int busy;               /* a launch may be under way */
    uint64_t began, ended;  /* of the last launch */
    uint32_t lowest;        /* pace since it began */
};

static _Atomic int on;
static _Atomic int lost; /* errno of the first refusal */
static const _Atomic uint64_t *page;

static struct die dies[DIES];
static int die_count;
static uint32_t pace_now;

static int lose(int why) {
    int none = 0;
    return atomic_compare_exchange_strong(&lost, &none, why) ? why : none;
}

/* The same for the thread that makes device calls. */
static int refuse(int why) {
    errno = lose(why);
    return -1;
}

/* 0 if there is no clock. */
static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0 || t.tv_sec < 0) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

/* 0 and the pace, or why not. */
static int read_lease(uint32_t *pace) {
    int why = atomic_load(&lost);
    if (why != 0) return why;
    uint64_t word = atomic_load_explicit(page, memory_order_acquire);
    /* The clock after the page. A word written in between would have an age below zero, which is very old. */
    uint64_t now = now_ns();
    if (now == 0) return lose(EIO);
    uint32_t percent = (uint32_t)word, age = (uint32_t)(now / 1000000) - (uint32_t)(word >> 32);
    if (percent == 0) return lose(EKEYREVOKED);
    if (percent > 100) return lose(EKEYREJECTED);
    if (age >= LEASE_ENDS_MS) return lose(EKEYEXPIRED);
    *pace = percent;
    return 0;
}

static int page_of_environment(void) {
    const char *s = getenv("NANO_GUARD_FD");
    if (s == NULL || strlen(s) > 9 || s[0] < '1' || s[0] > '9' || s[strspn(s, "0123456789")] != 0) return ENOKEY;
    int fd = atoi(s);
    struct stat st;
    if (fd < 3 || fcntl(fd, F_GETFD) < 0) return ENOKEY;
    /* The seals first. Without them the size is only what it was a moment ago. A file that is no memfd has none. */
    const int fixed = F_SEAL_SHRINK | F_SEAL_GROW;
    int seals = fcntl(fd, F_GET_SEALS);
    if (seals < 0 || (seals & fixed) != fixed || fstat(fd, &st) != 0 || st.st_size != LEASE_BYTES) return EKEYREJECTED;
    void *at = mmap(NULL, LEASE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    if (at == MAP_FAILED) return EKEYREJECTED;
    page = at;
    return 0;
}

static int board_of_environment(void);

int k80_guard_begin(int late) {
    if (atomic_load(&on)) return atomic_load(&lost) != 0 ? atomic_load(&lost) : EALREADY;
    int why = late ? EBUSY : page_of_environment();
    if (why == 0) why = board_of_environment();
    if (why != 0) lose(why);
    else why = read_lease(&pace_now);
    /* Also after a refusal, which is what makes it one. */
    atomic_store(&on, 1);
    return why;
}

int32_t k80_drm_guard_check(void) {
    if (!atomic_load(&on)) return ENOKEY;
    if (k80_drm_quarantined()) return ESHUTDOWN;
    uint32_t pace;
    return read_lease(&pace);
}

int k80_guard_stops(void) {
    if (!atomic_load(&on)) return 0;
    int why = read_lease(&pace_now);
    if (why != 0) {
        errno = why;
        return -1;
    }
    for (int i = 0; i < die_count; i++) if (pace_now < dies[i].lowest) dies[i].lowest = pace_now;
    return 0;
}

static int stopped(void) {
    if (k80_drm_quarantined()) {
        errno = ESHUTDOWN;
        return -1;
    }
    return k80_guard_stops();
}

/* ---- Which die a file is open on ---- */

#ifdef FITQ_TEST_DEVICE
/* The simulated card is on no bus, so nobody names a board. If somebody does, a live supervisor was given the wrong worker.
 * Only fake_drm.c has this function, so a guard that was built without the check can't be linked with linux_ops.c. */
uint64_t fake_drm_count(int32_t what);

static int board_of_environment(void) { return getenv("NANO_GUARD_BOARD") == NULL ? 0 : EDESTADDRREQ; }

static int check_die(dev_t device) {
    (void)device;
    return fake_drm_count(0) != 0 ? 0 : refuse(ENODEV);
}
#else
static char board[DIES][13]; /* as the kernel writes a PCI address */

static int board_of_environment(void) {
    static const char like[] = "hhhh:hh:hh.7,hhhh:hh:hh.7";
    const char *s = getenv("NANO_GUARD_BOARD");
    if (s == NULL || strlen(s) != sizeof like - 1) return EDESTADDRREQ;
    for (size_t i = 0; i < sizeof like - 1; i++) {
        if (like[i] == 'h' ? strchr("0123456789abcdef", s[i]) == NULL : like[i] == '7' ? s[i] < '0' || s[i] > '7' : s[i] != like[i])
            return EDESTADDRREQ;
    }
    for (int i = 0; i < DIES; i++) {
        const char *address = s + 13 * i;
        if (address[8] > '1') return EDESTADDRREQ; /* PCI_SLOT is five bits. */
        memcpy(board[i], address, 12);
    }
    return strcmp(board[0], board[1]) != 0 ? 0 : EDESTADDRREQ;
}

/* 0 if the kernel says that `device` is the die whose turn it is. */
static int check_die(dev_t device) {
    char node[48], want[32], got[32];
    snprintf(node, sizeof node, "/sys/dev/char/%u:%u/device", major(device), minor(device));
    /* The node's directory lies in `drm` in that of its card. An answer that doesn't fit is cut off, and still longer than this. */
    int bytes = snprintf(want, sizeof want, "../../../%s", board[die_count]);
    if (stopped() != 0) return -1;
    ssize_t n = readlink(node, got, sizeof got);
    int why = n < 0 ? errno : n != bytes || memcmp(got, want, (size_t)n) != 0 ? EXDEV : 0;
    /* That may have taken long. An answer counts only under a lease that is still good, and for a caller that still waits. */
    if (stopped() != 0) return -1;
    return why == 0 ? 0 : refuse(why);
}
#endif

int k80_guard_opened(int fd, dev_t device) {
    if (!atomic_load(&on)) return 0;
    /* A second file on a die, even after the first was closed, would start without the rest that the die still owes. */
    for (int i = 0; i < die_count; i++) if (dies[i].device == device) return refuse(EEXIST);
    if (die_count == DIES) return refuse(EMFILE);
    if (check_die(device) != 0) return -1;
    dies[die_count++] = (struct die){.fd = fd, .device = device, .lowest = 100};
    return 0;
}

void k80_guard_closing(uint64_t file) {
    if (file != 0 && file <= (uint64_t)die_count) dies[file - 1].fd = -1;
}

/* ---- When a launch is over ---- */

/* The buffer to ask about is gone, or what lies at its addresses is about to change. While a launch is under way no other can take
 * its place, because that one may have come after the EXEC. The die then never counts as idle again. */
static void forget(struct die *d, const struct drm_nouveau_vm_bind *b) {
    const struct drm_nouveau_vm_bind_op *o = (const void *)(uintptr_t)b->op_ptr;
    for (uint32_t i = 0; i < b->op_count && o != NULL; i++) {
        if (o[i].addr < d->at + d->bytes && d->at < o[i].addr + o[i].range) d->witness = 0;
    }
}

static void remember(struct die *d, const struct drm_nouveau_vm_bind *b) {
    const struct drm_nouveau_vm_bind_op *o = (const void *)(uintptr_t)b->op_ptr;
    /* An asynchronous one has not happened yet. */
    if (d->witness != 0 || d->busy || b->flags != 0 || b->op_count != 1 || o == NULL) return;
    if (o->op != DRM_NOUVEAU_VM_BIND_OP_MAP || o->flags != 0) return;
    d->witness = o->handle;
    d->at = o->addr;
    d->bytes = o->range;
}

static int over(struct die *d) {
    uint64_t now = now_ns();
    if (now == 0 || now < d->began) return refuse(EIO);
    d->busy = 0;
    d->ended = now;
    return 0;
}

/* Asks whether the launch is over, if one is under way and can be asked about. The question changes nothing in the kernel, so
 * whoever asks after us gets the same answer. */
static int look(struct die *d) {
    if (!d->busy || d->fd < 0 || d->witness == 0) return 0;
    if (stopped() != 0) return -1;
    struct drm_nouveau_gem_cpu_prep ask = {.handle = d->witness, .flags = NOUVEAU_GEM_CPU_PREP_NOWAIT};
    if (k80_linux_calls.ioctl(d->fd, DRM_IOCTL_NOUVEAU_GEM_CPU_PREP, &ask) == 0) return over(d);
    return errno == EBUSY ? 0 : refuse(errno > 0 ? errno : EIO);
}

/* ---- Before a launch ---- */

/* 0 once the die has rested, with a lease that was good a moment ago. */
static int rest(struct die *d, uint64_t until) {
    for (;;) {
        if (look(d) != 0) return -1;
        /* Its last launch cannot be seen to end, or this one could not. */
        if (d->witness == 0) return refuse(ENXIO);
        /* The lease last, so that nothing lies between it and the launch. */
        if (stopped() != 0) return -1;
        uint64_t now = now_ns(), wait = WATCH_NS;
        if (now == 0 || now < d->ended) return refuse(EIO);
        if (!d->busy) {
            uint64_t owed = ((d->ended - d->began) * (100 - d->lowest) + d->lowest - 1) / d->lowest;
            if (now - d->ended >= owed) {
                d->began = now;
                return 0;
            }
            wait = owed - (now - d->ended);
        }
        /* At once, and not when the caller has stopped waiting. That would count as a call that never came back. */
        if (now >= until || wait > until - now) return refuse(ETIME);
        uint64_t most = d->busy ? WATCH_NS : SLICE_NS;
        struct die *other = &dies[d == &dies[0]];
        if (look(other) != 0) return -1;
        if (other->busy) most = WATCH_NS;
        struct timespec t = {.tv_nsec = (long)(wait < most ? wait : most)};
        (void)clock_nanosleep(CLOCK_MONOTONIC, 0, &t, NULL);
    }
}

int k80_guard_ioctl(uint64_t file, int fd, uint32_t request, void *record, uint64_t rest_until) {
    if (stopped() != 0) return -1;
    if (!atomic_load(&on)) return k80_linux_calls.ioctl(fd, request, record);
    struct die *d = &dies[file - 1];
    switch (request) {
    case (uint32_t)DRM_IOCTL_NOUVEAU_EXEC:
        if (rest(d, rest_until) != 0) return -1;
        /* Even if the kernel says no. Then the next look finds the die idle. */
        d->busy = 1;
        d->lowest = pace_now;
        break;
    /* The other way to start work, from before EXEC. Nothing here could tell when it is over. */
    case (uint32_t)DRM_IOCTL_NOUVEAU_GEM_PUSHBUF: return refuse(EPERM);
    case (uint32_t)DRM_IOCTL_NOUVEAU_VM_BIND: forget(d, record); break;
    case (uint32_t)DRM_IOCTL_GEM_CLOSE:
        if (((const struct drm_gem_close *)record)->handle == d->witness) d->witness = 0;
        break;
    default: break;
    }
    if (k80_linux_calls.ioctl(fd, request, record) != 0) return -1;
    if (request == (uint32_t)DRM_IOCTL_NOUVEAU_VM_BIND) remember(d, record);
    /* The caller's buffer may be one that the launch does not know. */
    if (request == (uint32_t)DRM_IOCTL_NOUVEAU_GEM_CPU_PREP && look(d) != 0) return -1;
    return 0;
}
