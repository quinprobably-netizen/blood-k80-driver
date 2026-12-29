/* fake_drm.c with a clock. Linked in place of linux_ops.c by check.sh, and only there.
 *
 * The fake has no time: a launch is over after three looks. Here each launch takes FAKE_CLOCK_MS milliseconds from its EXEC,
 * and until then every look says EBUSY. The fake computes a launch inside the look that ends it, on the thread of
 * drm_worker.c, so a die would seem to wait for the other one's arithmetic. That time is taken out of the clock.
 *
 * How often the program looks at unfinished work depends on the time, so FAKE_DRM_FAULT would hit another call in each run.
 * Here such a look, with the load of the fence behind it, is a wait. Every other call is a step, and a program makes the same
 * number of steps each time.
 *   FAKE_CLOCK_FAULT=step:N:E    step number N, from 0, fails with errno E and does nothing. E may be `hang`
 *   FAKE_CLOCK_FAULT=wait:N:E    the same for a wait
 *
 * FAKE_CLOCK_LOG names a file for what happened, one line each:
 *   launch DIE FROM TO FIRST LAST
 *                                seconds, from EXEC to the look that found the kernel idle, and the steps that these two were
 *   end WRITES BYTES DURING DURING_BYTES LEFT RIGHT STEPS WAITS FAULT
 *                                writes of the host into memory of the dies, those among them that went to a die while a
 *                                launch of it ran, whether each die still had work when the program ended, and the number of
 *                                the call that FAKE_CLOCK_FAULT hit, or -1
 *
 * The duration is made up. The order of calls, the one EXEC for each die and the overlap are those of the real program.
 */
#define k80_linux_calls fake_drm_calls
#include "fake_drm.c"
#undef k80_linux_calls

static struct { int busy, launch; double from, ready; uint64_t first; } on[2];
static struct { unsigned char *at; size_t bytes; int die; } windows[2 * MOST];
static int window_count;
static double computing;
static uint64_t writes, written, during, during_bytes;
static FILE *diary;
static uint64_t counted[2]; /* steps and waits */
static int unlucky = -1, how;
static int fence_next; /* copies that still belong to a wait */
static uint64_t unlucky_number;

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static double now(void) { return seconds() - computing; }

static double duration(void) {
    const char *ms = getenv("FAKE_CLOCK_MS");
    return (ms ? strtod(ms, NULL) : 5) * 1e-3;
}

/* Everything from here on runs on the one thread of drm_worker.c. */

/* Before each call. The fake then fails its next one, which is this. */
static void count(int wait) {
    if (counted[wait]++ != unlucky_number || wait != unlucky) return;
    fault_at = (int64_t)calls;
    fault_how = how;
}

static int clock_ioctl(int fd, unsigned long request, void *arg) {
    struct device *d = of(fd);
    double t = now();
    int look = d != NULL && request == DRM_IOCTL_NOUVEAU_GEM_CPU_PREP && on[d->die].busy;
    int wait = look && (t < on[d->die].ready || d->job.looks > 1);
    count(wait);
    /* After an EXEC without commands nobody looks at a fence. */
    fence_next = wait && on[d->die].launch ? 2 : 0;
    if (d != NULL && request == DRM_IOCTL_NOUVEAU_EXEC) {
        int launch = ((const struct drm_nouveau_exec *)arg)->push_count != 0;
        if (on[d->die].busy) return bad("a second EXEC on a die");
        double from = now();
        uint64_t first = counted[0] - 1;
        int result = fake_ioctl(fd, request, arg);
        if (result == 0) {
            on[d->die].first = first;
            on[d->die].busy = 1;
            on[d->die].launch = launch;
            on[d->die].from = from;
            on[d->die].ready = now() + (launch ? duration() : 0);
        }
        return result;
    }
    if (look) {
        if (t < on[d->die].ready && fault_at != (int64_t)calls) return wrong(EBUSY);
        double from = seconds();
        int result = fake_ioctl(fd, request, arg), why = errno;
        computing += seconds() - from;
        if (!d->job.live) {
            on[d->die].busy = 0;
            if (on[d->die].launch && diary) {
                fprintf(diary, "launch %d %.6f %.6f %llu %llu\n", d->die, on[d->die].from, now(),
                        (unsigned long long)on[d->die].first, (unsigned long long)counted[0] - 1);
            }
        }
        errno = why;
        return result;
    }
    return fake_ioctl(fd, request, arg);
}

/* Any other call. */
static void step(void) {
    count(0);
    fence_next = 0;
}

static void *clock_mmap(int fd, size_t bytes, uint64_t window) {
    step();
    void *at = fake_mmap(fd, bytes, window);
    struct device *d = of(fd);
    if (at != MAP_FAILED && d != NULL) {
        if (window_count == 2 * MOST) abort();
        windows[window_count].at = at;
        windows[window_count].bytes = bytes;
        windows[window_count++].die = d->die;
    }
    return at;
}

static int clock_munmap(void *at, size_t bytes) {
    step();
    for (int i = 0; i < window_count; i++) if (windows[i].at == at) windows[i--] = windows[--window_count];
    return fake_munmap(at, bytes);
}

/* The two copies of a load are a write from the window into the worker's own file and a read from there. */
static void copy(void) {
    count(fence_next > 0);
    if (fence_next > 0) fence_next--;
}

static ssize_t clock_pwrite(int fd, const void *from, size_t bytes, off_t to) {
    copy();
    return fake_pwrite(fd, from, bytes, to);
}

/* A store ends with a read into the window. */
static ssize_t clock_pread(int fd, void *to, size_t bytes, off_t from) {
    copy();
    for (int i = 0; i < window_count; i++) {
        if ((unsigned char *)to < windows[i].at || (unsigned char *)to >= windows[i].at + windows[i].bytes) continue;
        int die = windows[i].die;
        writes++;
        written += bytes;
        if (on[die].busy && on[die].launch && now() < on[die].ready) {
            during++;
            during_bytes += bytes;
        }
    }
    return fake_pread(fd, to, bytes, from);
}

static int clock_open(const char *path) {
    step();
    return fake_open(path);
}

static int clock_fstat(int fd, struct stat *st) {
    step();
    return fake_fstat(fd, st);
}

static int clock_close(int fd) {
    step();
    return fake_close(fd);
}

const struct k80_drm_ops k80_linux_calls = {
    .open = clock_open, .fstat = clock_fstat, .ioctl = clock_ioctl, .mmap = clock_mmap,
    .munmap = clock_munmap, .close = clock_close, .pread = clock_pread, .pwrite = clock_pwrite,
};

__attribute__((constructor)) static void open_diary(void) {
    const char *path = getenv("FAKE_CLOCK_LOG");
    if (path != NULL && (diary = fopen(path, "we")) == NULL) abort();
    const char *fault = getenv("FAKE_CLOCK_FAULT");
    if (fault == NULL) return;
    char kind[5], what[8];
    unsigned long long number;
    if (sscanf(fault, "%4[a-z]:%llu:%7s", kind, &number, what) != 3) abort();
    unlucky = strcmp(kind, "step") != 0;
    if (unlucky && strcmp(kind, "wait") != 0) abort();
    unlucky_number = number;
    how = strcmp(what, "hang") == 0 ? HANG : atoi(what);
    if (how == 0) abort();
}

__attribute__((destructor)) static void close_diary(void) {
    if (diary == NULL) return;
    fprintf(diary, "end %llu %llu %llu %llu %d %d %llu %llu %lld\n", (unsigned long long)writes, (unsigned long long)written,
            (unsigned long long)during, (unsigned long long)during_bytes, on[0].busy, on[1].busy,
            (unsigned long long)counted[0], (unsigned long long)counted[1], (long long)fault_at);
    fclose(diary);
}
