/* One thread that makes every call into the kernel's DRM driver, and callers that wait for it with a deadline.
 *
 * A call that hangs in the kernel cannot be taken back, and the thread that made it may never return. So it is never the
 * caller's thread. When the deadline passes, the caller gets K80_DRM_SILENT, the whole process is under quarantine for good,
 * and no later call reaches the device. The thread stays where it is. If it comes back after all, it ends without touching
 * the device again: no close, no munmap, no retry.
 *
 * Whatever the kernel may still write to belongs to the job and not to the caller, and the job is never freed after a timeout.
 *
 * Bytes go to and from mapped buffers by pread and pwrite on a memfd, so a mapping without a page is EFAULT and no SIGBUS.
 *
 * Results: 0 or more is success, -errno a refusal, K80_DRM_SILENT neither. Nothing here retries.
 */
#define _GNU_SOURCE
#include "drm_worker.h"

#include <drm/drm.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#ifdef K80_SERVE_LEASE
#include "guard.h" /* ../engine/lease. Only `fitq-run serve` starts it, and without that it lets everything pass. */
#endif

#define K80_DRM_SILENT INT64_C(-1000000)
#define DRM_MAJOR_NUMBER 226
#define PAGE_BYTES UINT64_C(4096)
/* No structure or array of ours comes near. */
#define MOST_ARGUMENT 65536
/* One buffer. The largest the K80 has is 12 GiB, ours are far below. */
#define MOST_COPY (UINT64_C(1) << 32)

enum operation { OPEN, IOCTL, STORE, LOAD, UNMAP, CLOSE };

struct job {
    enum operation operation;
    uint64_t file, window, size, from;
    uint32_t request;
    char *path;
    unsigned char *record;
    size_t record_bytes;
    uint32_t *pointers; /* pairs: offset of a pointer in the record, offset in `arrays` that it has to point to */
    size_t pointer_count;
    unsigned char *arrays;
    size_t arrays_bytes;
    unsigned char *data;
    size_t data_bytes;
    int64_t result;
#ifdef K80_SERVE_LEASE
    uint64_t rest_until; /* a launch whose die needs longer than this to rest is refused */
#endif
    int finished;
    int abandoned; /* the caller gave up, and the worker may still be at it */
};

/* ---- The worker's own. No other thread reads or writes these. ---- */

struct file { int fd; dev_t device; };
struct mapping { uint64_t file, window, bytes; unsigned char *at; };

static const struct k80_drm_ops *const sys = &k80_linux_calls;
static struct file *files; /* id minus one, so an id never comes back. fd is -1 once closed. */
static size_t file_count;
static struct mapping *mappings;
static size_t mapping_count;
static int bounce = -1;

static _Atomic int quarantined;
static int is_quarantined(void) { return atomic_load_explicit(&quarantined, memory_order_acquire); }

/* Every call may be the last: after a timeout the worker makes no other, even in the middle of a job. */
#ifdef K80_SERVE_LEASE
#define DEVICE(call) (is_quarantined() ? (errno = ESHUTDOWN, -1) : k80_guard_stops() ? -1 : (call))
#else
#define DEVICE(call) (is_quarantined() ? (errno = ESHUTDOWN, -1) : (call))
#endif

/* What the last call said. Never 0, which would be a success. */
static int64_t refusal(void) { return errno > 0 ? -errno : -EIO; }

static int64_t fd_of(uint64_t file) {
    if (file == 0 || file > file_count || files[file - 1].fd < 0) return -EBADF;
    return files[file - 1].fd;
}

/* Private ioctls of one driver mean something else to another, so nothing but nouveau gets one from us. */
static int64_t check_driver(int fd, dev_t *device) {
    struct stat st;
    if (DEVICE(sys->fstat(fd, &st)) != 0) return refusal();
    if (!S_ISCHR(st.st_mode) || major(st.st_rdev) != DRM_MAJOR_NUMBER || minor(st.st_rdev) < 128)
        return -ENODEV;
    *device = st.st_rdev;
    char name[32] = {0};
    struct drm_version version = {.name = name, .name_len = sizeof name - 1};
    if (DEVICE(sys->ioctl(fd, DRM_IOCTL_VERSION, &version)) != 0) return refusal();
    return strcmp(name, "nouveau") == 0 ? 0 : -ENODEV;
}

static int64_t do_open(const struct job *j) {
    struct file *more = realloc(files, (file_count + 1) * sizeof *files);
    if (more == NULL) return -ENOMEM;
    files = more;
    int fd = DEVICE(sys->open(j->path));
    if (fd < 0) return refusal();
    dev_t device = 0;
    int64_t wrong = check_driver(fd, &device);
    /* Compare the opened nodes, never path strings. A symlink to the first
     * render node must not become the other half of a dual-die job. */
    if (!wrong && j->file) {
        int first = 0;
        for (size_t i = 0; i < file_count; i++) {
            if (files[i].fd < 0) continue;
            first = 1;
            if (files[i].device == device) wrong = -EEXIST;
        }
        if (!first) wrong = -ENODEV;
    }
#ifdef K80_SERVE_LEASE
    if (wrong == 0 && k80_guard_opened(fd, device) != 0) wrong = refusal();
#endif
    if (wrong != 0) {
        (void)DEVICE(sys->close(fd));
        return wrong;
    }
    files[file_count++] = (struct file){.fd = fd, .device = device};
    return (int64_t)file_count;
}

static int64_t do_ioctl(struct job *j) {
    int64_t fd = fd_of(j->file);
    if (fd < 0) return fd;
    for (size_t i = 0; i < j->pointer_count; i++) {
        uint64_t address = (uint64_t)(uintptr_t)(j->arrays + j->pointers[2 * i + 1]);
        memcpy(j->record + j->pointers[2 * i], &address, sizeof address);
    }
#ifdef K80_SERVE_LEASE
    int64_t result = k80_guard_ioctl(j->file, (int)fd, j->request, j->record, j->rest_until) == 0 ? 0 : refusal();
#else
    int64_t result = DEVICE(sys->ioctl((int)fd, j->request, j->record)) == 0 ? 0 : refusal();
#endif
    /* The caller has no use for our addresses. */
    for (size_t i = 0; i < j->pointer_count; i++) memset(j->record + j->pointers[2 * i], 0, sizeof(uint64_t));
    return result;
}

/* The mapping of all of a buffer, made when it is first needed. */
static int64_t map(uint64_t file, uint64_t window, uint64_t size, unsigned char **at) {
    int64_t fd = fd_of(file);
    if (fd < 0) return fd;
    for (size_t i = 0; i < mapping_count; i++) {
        if (mappings[i].file != file || mappings[i].window != window) continue;
        if (mappings[i].bytes != size) return -EINVAL;
        *at = mappings[i].at;
        return 0;
    }
    struct mapping *more = realloc(mappings, (mapping_count + 1) * sizeof *mappings);
    if (more == NULL) return -ENOMEM;
    mappings = more;
#ifdef K80_SERVE_LEASE
    if (k80_guard_stops() != 0) return refusal();
#endif
    void *got = is_quarantined() ? (errno = ESHUTDOWN, MAP_FAILED) : sys->mmap((int)fd, size, window);
    if (got == MAP_FAILED) return refusal();
    mappings[mapping_count++] = (struct mapping){.file = file, .window = window, .bytes = size, .at = got};
    *at = got;
    return 0;
}

static int64_t unmap(size_t i) {
    if (DEVICE(sys->munmap(mappings[i].at, mappings[i].bytes)) != 0) return refusal();
    mappings[i] = mappings[--mapping_count];
    return 0;
}

/* `whole` bytes at `at` of the memfd, from memory or to it. One side of each copy is ours, so only the other can fail. */
static int64_t through(int out, unsigned char *memory, size_t whole) {
    for (size_t done = 0; done < whole;) {
        ssize_t n = out ? DEVICE(sys->pwrite(bounce, memory + done, whole - done, (off_t)done))
                        : DEVICE(sys->pread(bounce, memory + done, whole - done, (off_t)done));
        if (n < 0) return refusal();
        if (n == 0) return -EIO;
        done += (size_t)n;
    }
    return 0;
}

static int64_t do_copy(struct job *j) {
    unsigned char *at = NULL;
    int64_t result = map(j->file, j->window, j->size, &at);
    if (result != 0 || j->data_bytes == 0) return result;
    if (bounce < 0) bounce = memfd_create("k80-drm-copy", MFD_CLOEXEC);
    if (bounce < 0 || ftruncate(bounce, (off_t)j->data_bytes) != 0) return refusal();
    if (j->operation == STORE) {
        result = through(1, j->data, j->data_bytes);
        return result != 0 ? result : through(0, at + j->from, j->data_bytes);
    }
    result = through(1, at + j->from, j->data_bytes);
    return result != 0 ? result : through(0, j->data, j->data_bytes);
}

static int64_t do_unmap(const struct job *j) {
    int64_t fd = fd_of(j->file);
    if (fd < 0) return fd;
    for (size_t i = 0; i < mapping_count; i++) {
        if (mappings[i].file == j->file && mappings[i].window == j->window) return unmap(i);
    }
    return 0;
}

static int64_t do_close(const struct job *j) {
    int64_t fd = fd_of(j->file);
    if (fd < 0) return fd;
    int64_t wrong = 0;
    for (size_t i = mapping_count; i-- > 0;) {
        if (mappings[i].file != j->file) continue;
        int64_t result = unmap(i);
        if (is_quarantined()) return -ESHUTDOWN;
        if (result != 0) {
            if (wrong == 0) wrong = result;
            /* The file is closing either way; drop the record so this mapping is never touched again. */
            mappings[i] = mappings[--mapping_count];
        }
    }
    if (is_quarantined()) return -ESHUTDOWN;
    /* Linux lets go of the number whatever close says, so it is never tried twice. */
    files[j->file - 1].fd = -1;
#ifdef K80_SERVE_LEASE
    k80_guard_closing(j->file);
#endif
    int64_t closed = DEVICE(sys->close((int)fd)) == 0 ? 0 : refusal();
    return wrong != 0 ? wrong : closed;
}

static int64_t perform(struct job *j) {
    switch (j->operation) {
    case OPEN: return do_open(j);
    case IOCTL: return do_ioctl(j);
    case STORE:
    case LOAD: return do_copy(j);
    case UNMAP: return do_unmap(j);
    case CLOSE: return do_close(j);
    }
    return -EINVAL;
}

/* ---- Between the callers and the worker ---- */

static pthread_mutex_t callers = PTHREAD_MUTEX_INITIALIZER; /* one at a time */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;    /* guards `waiting` and each job's `finished` */
static pthread_cond_t work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t answer;
static struct job *waiting;
static int started; /* guarded by `callers` */

static void *worker(void *unused) {
    (void)unused;
    pthread_mutex_lock(&lock);
    for (;;) {
        while (waiting == NULL && !is_quarantined()) pthread_cond_wait(&work, &lock);
        if (is_quarantined()) break;
        struct job *j = waiting;
        waiting = NULL;
        pthread_mutex_unlock(&lock);
        int64_t result = perform(j);
#ifdef K80_SERVE_LEASE
        /* What was done under a lease that is gone by now is not handed out. */
        if (result >= 0 && k80_guard_stops() != 0) result = refusal();
#endif
        pthread_mutex_lock(&lock);
        /* Set under the same lock. Nobody waits for this job any more, and its memory stays, because we cannot know what else
         * the kernel kept of it. */
        if (is_quarantined()) break;
        j->result = result;
        j->finished = 1;
        pthread_cond_signal(&answer);
    }
    pthread_mutex_unlock(&lock);
    return NULL;
}

/* A thread that no signal interrupts, so EINTR cannot leave a call half done. */
static int start(void) {
    pthread_condattr_t monotonic;
    pthread_attr_t detached;
    sigset_t all, before;
    pthread_t thread;
    int condattr_ok = 0, cond_ok = 0, attr_ok = 0;
    int wrong = pthread_condattr_init(&monotonic);
    if (wrong == 0) {
        condattr_ok = 1;
        wrong = pthread_condattr_setclock(&monotonic, CLOCK_MONOTONIC);
    }
    if (wrong == 0) {
        wrong = pthread_cond_init(&answer, &monotonic);
        if (wrong == 0) cond_ok = 1;
    }
    if (condattr_ok) (void)pthread_condattr_destroy(&monotonic);
    if (wrong == 0) {
        wrong = pthread_attr_init(&detached);
        if (wrong == 0) {
            attr_ok = 1;
            wrong = pthread_attr_setdetachstate(&detached, PTHREAD_CREATE_DETACHED);
        }
    }
    if (wrong == 0) {
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        wrong = pthread_create(&thread, &detached, worker, NULL);
        pthread_sigmask(SIG_SETMASK, &before, NULL);
    }
    if (attr_ok) (void)pthread_attr_destroy(&detached);
    if (wrong != 0 && cond_ok) (void)pthread_cond_destroy(&answer);
    return wrong;
}

/* Once the worker has let go of it. An abandoned job stays, because we cannot know what the kernel still writes to. */
static void discard(struct job *j) {
    if (j == NULL || j->abandoned) return;
    free(j->path);
    free(j->record);
    free(j->pointers);
    free(j->arrays);
    free(j->data);
    free(j);
}

/* Caller holds lock. Wake an idle worker too if a job could not be sent. */
static void quarantine_locked(void) {
    atomic_store_explicit(&quarantined, 1, memory_order_release);
    pthread_cond_signal(&work);
}

/* Hands the job over and waits. Caller holds `callers`. */
static int64_t submit_locked(struct job *j, uint32_t timeout_ms) {
    if (is_quarantined()) return K80_DRM_SILENT;
    if (!started) {
        int wrong = start();
        if (wrong != 0) return -wrong;
        started = 1;
    }
    struct timespec until;
    /* Callers are serialized. A close without a trustworthy deadline
     * must leave the file and Blood's windows intact, just like a hang. */
    static struct timespec last;
    if (clock_gettime(CLOCK_MONOTONIC, &until) != 0 || until.tv_sec < last.tv_sec ||
        (until.tv_sec == last.tv_sec && until.tv_nsec < last.tv_nsec)) {
        pthread_mutex_lock(&lock);
        quarantine_locked();
        pthread_mutex_unlock(&lock);
        return K80_DRM_SILENT;
    }
    last = until;
#ifdef K80_SERVE_LEASE
    /* The other half of the time is the kernel's. */
    j->rest_until = (uint64_t)until.tv_sec * UINT64_C(1000000000) + (uint64_t)until.tv_nsec + (uint64_t)timeout_ms * 500000;
#endif
    until.tv_sec += timeout_ms / 1000;
    until.tv_nsec += (long)(timeout_ms % 1000) * 1000000;
    if (until.tv_nsec >= 1000000000) {
        until.tv_nsec -= 1000000000;
        until.tv_sec++;
    }
    pthread_mutex_lock(&lock);
    waiting = j;
    pthread_cond_signal(&work);
    int wait = 0;
    while (!j->finished && wait == 0) wait = pthread_cond_timedwait(&answer, &lock, &until);
    int64_t result = j->finished ? j->result : K80_DRM_SILENT;
    if (!j->finished) {
        j->abandoned = 1;
        quarantine_locked();
    }
    pthread_mutex_unlock(&lock);
    return result;
}

static int64_t submit(struct job *j, uint32_t timeout_ms) {
    pthread_mutex_lock(&callers);
    int64_t result = submit_locked(j, timeout_ms);
    pthread_mutex_unlock(&callers);
    return result;
}

static int copy_in(void **to, size_t *to_bytes, const void *from, size_t bytes) {
    *to = malloc(bytes == 0 ? 1 : bytes);
    if (*to == NULL) return 0;
    if (bytes != 0) memcpy(*to, from, bytes);
    if (to_bytes != NULL) *to_bytes = bytes;
    return 1;
}

static struct job *new_job(enum operation operation, uint64_t file) {
    struct job *j = calloc(1, sizeof *j);
    if (j != NULL) {
        j->operation = operation;
        j->file = file;
    }
    return j;
}

static int64_t finish(struct job *j, int64_t result) {
    discard(j);
    return result;
}

/* ---- For Blood. A slice is a pointer and its length. ---- */

static int64_t open_node(const uint8_t *path, size_t bytes, uint32_t timeout_ms, int peer) {
    if (bytes == 0 || bytes >= 4096 || memchr(path, 0, bytes) != NULL) return -EINVAL;
    struct job *j = new_job(OPEN, peer);
    if (j == NULL || (j->path = calloc(1, bytes + 1)) == NULL) return finish(j, -ENOMEM);
    memcpy(j->path, path, bytes);
    return finish(j, submit(j, timeout_ms));
}

int64_t k80_drm_open(const uint8_t *path, size_t bytes, uint32_t timeout_ms) {
    return open_node(path, bytes, timeout_ms, 0);
}

int64_t k80_drm_open_peer(const uint8_t *path, size_t bytes, uint32_t timeout_ms) {
    return open_node(path, bytes, timeout_ms, 1);
}

/* `record` goes in and comes out. `pointers` are pairs as in struct job. */
int64_t k80_drm_ioctl(uint64_t file, uint32_t request, uint8_t *record, size_t record_bytes, const uint32_t *pointers,
                      size_t pointer_words, const uint8_t *arrays, size_t arrays_bytes, uint32_t timeout_ms) {
    if (_IOC_TYPE(request) != DRM_IOCTL_BASE || _IOC_SIZE(request) != record_bytes) return -EINVAL;
    if (arrays_bytes > MOST_ARGUMENT || pointer_words % 2 != 0 || pointer_words > 16) return -EINVAL;
    for (size_t i = 0; i < pointer_words; i += 2) {
        if (pointers[i] % 8 != 0 || record_bytes < 8 || pointers[i] > record_bytes - 8) return -EINVAL;
        if (pointers[i + 1] % 8 != 0 || pointers[i + 1] >= arrays_bytes) return -EINVAL;
    }
    struct job *j = new_job(IOCTL, file);
    if (j == NULL || !copy_in((void **)&j->record, &j->record_bytes, record, record_bytes) ||
        !copy_in((void **)&j->pointers, NULL, pointers, pointer_words * sizeof *pointers) ||
        !copy_in((void **)&j->arrays, &j->arrays_bytes, arrays, arrays_bytes)) return finish(j, -ENOMEM);
    j->request = request;
    j->pointer_count = pointer_words / 2;
    int64_t result = submit(j, timeout_ms);
    if (result == 0 && record_bytes != 0) memcpy(record, j->record, record_bytes);
    return finish(j, result);
}

static int64_t copy(enum operation operation, uint64_t file, uint64_t window, uint64_t size, uint64_t from, uint8_t *data,
                    size_t bytes, uint32_t timeout_ms) {
    if (size == 0 || size % PAGE_BYTES != 0 || window % PAGE_BYTES != 0 || window > INT64_MAX) return -EINVAL;
    if (bytes > MOST_COPY || from > size || bytes > size - from) return -EFAULT;
    struct job *j = new_job(operation, file);
    if (j == NULL) return -ENOMEM;
    if (operation == STORE) {
        if (!copy_in((void **)&j->data, &j->data_bytes, data, bytes)) return finish(j, -ENOMEM);
    } else {
        if ((j->data = calloc(1, bytes == 0 ? 1 : bytes)) == NULL) return finish(j, -ENOMEM);
        j->data_bytes = bytes;
    }
    j->window = window;
    j->size = size;
    j->from = from;
    int64_t result = submit(j, timeout_ms);
    if (result == 0 && operation == LOAD && bytes != 0) memcpy(data, j->data, bytes);
    return finish(j, result);
}

/* Through a mapping of the `size` bytes at `window`, which stays until k80_drm_unmap or k80_drm_close. */
int64_t k80_drm_store(uint64_t file, uint64_t window, uint64_t size, uint64_t from, const uint8_t *data, size_t bytes, uint32_t timeout_ms) {
    return copy(STORE, file, window, size, from, (uint8_t *)(uintptr_t)data, bytes, timeout_ms);
}

int64_t k80_drm_load(uint64_t file, uint64_t window, uint64_t size, uint64_t from, uint8_t *data, size_t bytes, uint32_t timeout_ms) {
    return copy(LOAD, file, window, size, from, data, bytes, timeout_ms);
}

/* 0 too if nothing was mapped there. */
int64_t k80_drm_unmap(uint64_t file, uint64_t window, uint32_t timeout_ms) {
    struct job *j = new_job(UNMAP, file);
    if (j == NULL) return -ENOMEM;
    j->window = window;
    return finish(j, submit(j, timeout_ms));
}

/* Guarded by `callers` so close never fails with ENOMEM before reaching the worker; once abandoned, quarantine blocks reuse. */
static struct job close_job;

int64_t k80_drm_close(uint64_t file, uint32_t timeout_ms) {
    pthread_mutex_lock(&callers);
    if (is_quarantined()) {
        pthread_mutex_unlock(&callers);
        return K80_DRM_SILENT;
    }
    memset(&close_job, 0, sizeof close_job);
    close_job.operation = CLOSE;
    close_job.file = file;
    int64_t result = submit_locked(&close_job, timeout_ms);
    pthread_mutex_unlock(&callers);
    return result;
}

int32_t k80_drm_quarantined(void) { return is_quarantined(); }

#ifdef K80_SERVE_LEASE
int32_t k80_drm_guard_start(void) {
    pthread_mutex_lock(&callers);
    int32_t why = k80_guard_begin(started || is_quarantined());
    pthread_mutex_unlock(&callers);
    return why;
}
#endif

/* On the caller's thread. The device has no part in it. */
void k80_drm_sleep(uint32_t microseconds) {
    struct timespec t = {.tv_sec = microseconds / 1000000, .tv_nsec = (long)(microseconds % 1000000) * 1000};
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &t, &t) == EINTR) {}
}
