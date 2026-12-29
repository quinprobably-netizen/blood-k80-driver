/* drm_worker.c with the lease, without Blood, over the card in card.c. check.sh builds it plain and under Clang's sanitizers.
 *
 *   start      what k80_drm_guard_start refuses, and that no device call follows a refusal
 *   fixtures   the read decisions of the reviewed lease fixtures, from standard input, with the clock stopped
 *   sticky     a lease that goes bad between two calls: every kind of call is refused, also once the page is good again
 *   during     a lease that goes bad inside a call, for every device call of a whole session
 *   hang       a call that never comes back, for every device call of a whole session
 *   pace       both dies at once, at 100, 50, 30, 10 and 1 percent
 *   change     the pace changes during a launch and during a rest
 *   revoke     the lease goes bad during a rest
 *   deadline   a rest that the caller would not wait for
 *   end        which buffers show that a launch is over
 *   dies       each die once, and no way around EXEC
 *   board      a board that doesn't name two dies, and nodes that belong to another die than the one whose turn it is
 *   simulated  a guard built with -DFITQ_TEST_DEVICE, which needs no board and takes none. No other mode is for that build
 *   visible    what the guard asks does not hide anything from the caller
 *   calls      the number of device calls of a session, `off` without a start
 *
 * Each case is a process of its own, because the guard and the quarantine are for good. Exit status 0 if all went as it should. */
#define _GNU_SOURCE
#include "card.h"

#include <drm/drm.h>
#include <drm/nouveau_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int64_t k80_drm_open(const uint8_t *path, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_open_peer(const uint8_t *path, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_ioctl(uint64_t file, uint32_t request, uint8_t *record, size_t record_bytes, const uint32_t *pointers,
                      size_t pointer_words, const uint8_t *arrays, size_t arrays_bytes, uint32_t timeout_ms);
int64_t k80_drm_store(uint64_t file, uint64_t window, uint64_t size, uint64_t from, const uint8_t *data, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_load(uint64_t file, uint64_t window, uint64_t size, uint64_t from, uint8_t *data, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_unmap(uint64_t file, uint64_t window, uint32_t timeout_ms);
int64_t k80_drm_close(uint64_t file, uint32_t timeout_ms);
int32_t k80_drm_quarantined(void);
void k80_drm_sleep(uint32_t microseconds);
#ifdef K80_SERVE_LEASE
int32_t k80_drm_guard_start(void);
int32_t k80_drm_guard_check(void);
#else
static int32_t k80_drm_guard_start(void) { return ENOSYS; }
static int32_t k80_drm_guard_check(void) { return ENOSYS; }
#endif

#ifdef FITQ_TEST_DEVICE
uint64_t fake_drm_count(int32_t what) { return what == 0 ? card_calls() : 0; } /* as in fake_drm.c */
#endif

#define SILENT INT64_C(-1000000)
#define MS UINT64_C(1000000)
#define MUST(x) do { if (!(x)) { fprintf(stderr, "guard_check.c:%d: %s\n", __LINE__, #x); return 1; } } while (0)
#define EQUAL(a, b) do { int64_t a_ = (int64_t)(a), b_ = (int64_t)(b); if (a_ != b_) { \
    fprintf(stderr, "guard_check.c:%d: %s is %lld, not %lld\n", __LINE__, #a, (long long)a_, (long long)b_); return 1; } } while (0)

/* ---- The clock, which one test stops ---- */

static _Atomic uint64_t stopped_at;
int __real_clock_gettime(clockid_t id, struct timespec *ts);
int __wrap_clock_gettime(clockid_t id, struct timespec *ts) {
    uint64_t at = stopped_at;
    if (at == 0 || id != CLOCK_MONOTONIC) return __real_clock_gettime(id, ts);
    *ts = (struct timespec){.tv_sec = (time_t)(at / 1000000000), .tv_nsec = (long)(at % 1000000000)};
    return 0;
}

/* ---- The supervisor ---- */

static int page_fd;
static _Atomic uint64_t *page;
static pthread_mutex_t writing = PTHREAD_MUTEX_INITIALIZER;
static uint32_t pace; /* what the supervisor writes every 20 ms, 0 if it has gone. Under `writing` */

static void put(uint32_t percent, uint32_t age_ms) {
    atomic_store(page, (uint64_t)((uint32_t)(card_now() / MS) - age_ms) << 32 | percent);
}

static void *supervisor(void *unused) {
    (void)unused;
    for (;;) {
        pthread_mutex_lock(&writing);
        if (pace != 0) put(pace, 0);
        pthread_mutex_unlock(&writing);
        usleep(20000);
    }
    return NULL;
}

static void set_pace(uint32_t percent) {
    pthread_mutex_lock(&writing);
    pace = percent;
    if (percent != 0) put(percent, 0);
    pthread_mutex_unlock(&writing);
}

/* Three ways for a lease to end, and what the guard has to call them. */
enum { ZERO, OLD, HIGH, WAYS };
static const int WHY[WAYS] = {EKEYREVOKED, EKEYEXPIRED, EKEYREJECTED};
static void spoil(int way) {
    pthread_mutex_lock(&writing);
    pace = 0;
    if (way == ZERO) put(0, 0);
    if (way == OLD) put(50, 480);
    if (way == HIGH) put(101, 0);
    pthread_mutex_unlock(&writing);
}

/* What the supervisor's program passes on beside the page. The nodes in card.c belong to these two dies and to a third. */
#define BOARD "0000:03:00.0,0000:04:00.0"
#ifdef FITQ_TEST_DEVICE
static const char *board;
#else
static const char *board = BOARD;
#endif

static void name_page(int fd) {
    char text[16];
    snprintf(text, sizeof text, "%d", fd);
    setenv("NANO_GUARD_FD", text, 1);
}
static void new_page(off_t bytes, int seals) {
    page_fd = memfd_create("lease", MFD_ALLOW_SEALING);
    if (page_fd < 3 || ftruncate(page_fd, bytes) != 0) abort();
    page = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, page_fd, 0);
    if (page == MAP_FAILED || fcntl(page_fd, F_ADD_SEALS, seals) != 0) abort();
    name_page(page_fd);
    if (board == NULL) unsetenv("NANO_GUARD_BOARD");
    else setenv("NANO_GUARD_BOARD", board, 1);
}
enum { FIXED = F_SEAL_SHRINK | F_SEAL_GROW };

/* A supervisor at work and a worker that has accepted its lease. */
static int begin(uint32_t percent) {
    pthread_t thread;
    new_page(4096, FIXED);
    set_pace(percent);
    if (pthread_create(&thread, NULL, supervisor, NULL) != 0) abort();
    pthread_detach(thread);
    EQUAL(k80_drm_guard_start(), 0);
    EQUAL(k80_drm_guard_check(), 0);
    return 0;
}

struct later { uint32_t after_ms; uint32_t percent; int way; };
static void *do_later(void *arg) {
    struct later *l = arg;
    usleep(l->after_ms * 1000);
    if (l->percent != 0) set_pace(l->percent);
    else spoil(l->way);
    return NULL;
}
static pthread_t later(struct later *l) {
    pthread_t thread;
    if (pthread_create(&thread, NULL, do_later, l) != 0) abort();
    return thread;
}

/* ---- Calls as LinuxKernel in Blood makes them ---- */

static uint32_t limit = 4000;
static int jobs; /* calls into drm_worker.c so far. Each may make several device calls */
static int64_t open_die(const char *path, int peer) {
    jobs++;
    return (peer ? k80_drm_open_peer : k80_drm_open)((const uint8_t *)path, strlen(path), limit);
}
static int64_t call(uint64_t file, unsigned long request, void *record, size_t bytes) {
    jobs++;
    return k80_drm_ioctl(file, (uint32_t)request, record, bytes, NULL, 0, NULL, 0, limit);
}
static int64_t new_buffer(uint64_t file) {
    struct drm_nouveau_gem_new gem = {.info = {.size = 4096, .domain = NOUVEAU_GEM_DOMAIN_GART}};
    return call(file, DRM_IOCTL_NOUVEAU_GEM_NEW, &gem, sizeof gem);
}
static uint64_t window_of(uint32_t handle) { return (uint64_t)handle << 24; }
static uint64_t address_of(uint32_t slot) { return UINT64_C(0x100000000) + slot * UINT64_C(0x40000); }
static int64_t bind(uint64_t file, uint32_t op, uint32_t handle, uint32_t slot) {
    struct drm_nouveau_vm_bind b = {.op_count = 1};
    struct drm_nouveau_vm_bind_op o = {.op = op, .handle = handle, .addr = address_of(slot), .range = 4096};
    uint32_t pointers[2] = {(uint32_t)offsetof(struct drm_nouveau_vm_bind, op_ptr), 0};
    jobs++;
    return k80_drm_ioctl(file, (uint32_t)DRM_IOCTL_NOUVEAU_VM_BIND, (uint8_t *)&b, sizeof b, pointers, 2, (const uint8_t *)&o, sizeof o, limit);
}
static int64_t map(uint64_t file, uint32_t handle, uint32_t slot) { return bind(file, DRM_NOUVEAU_VM_BIND_OP_MAP, handle, slot); }
static int64_t take(uint64_t file, uint32_t slot) { return bind(file, DRM_NOUVEAU_VM_BIND_OP_UNMAP, 0, slot); }
static int64_t exec(uint64_t file, int commands) {
    struct drm_nouveau_exec e = {.channel = 1, .push_count = commands != 0};
    struct drm_nouveau_exec_push p = {.va = address_of(1), .va_len = 408};
    uint32_t pointers[2] = {(uint32_t)offsetof(struct drm_nouveau_exec, push_ptr), 0};
    jobs++;
    return k80_drm_ioctl(file, (uint32_t)DRM_IOCTL_NOUVEAU_EXEC, (uint8_t *)&e, sizeof e, pointers, commands ? 2 : 0,
                         (const uint8_t *)&p, commands ? sizeof p : 0, limit);
}
static int64_t prep(uint64_t file, uint32_t handle) {
    struct drm_nouveau_gem_cpu_prep a = {.handle = handle, .flags = NOUVEAU_GEM_CPU_PREP_NOWAIT};
    return call(file, DRM_IOCTL_NOUVEAU_GEM_CPU_PREP, &a, sizeof a);
}
static int64_t close_handle(uint64_t file, uint32_t handle) {
    struct drm_gem_close a = {.handle = handle};
    return call(file, DRM_IOCTL_GEM_CLOSE, &a, sizeof a);
}
/* Until the launch is over, as queue.Session and execute do it. */
static int64_t wait_for(uint64_t file, uint32_t handle) {
    int64_t r;
    while ((r = prep(file, handle)) == -EBUSY) k80_drm_sleep(100);
    return r;
}

/* Both dies with two buffers each, mapped. */
static int64_t set_up(void) {
    int64_t r = open_die("/die/0", 0);
    if (r != 1) return r;
    r = open_die("/die/1", 1);
    if (r != 2) return r;
    for (uint64_t file = 1; file <= 2; file++) {
        for (uint32_t i = 1; i <= 2; i++) {
            if ((r = new_buffer(file)) != 0 || (r = map(file, i, i)) != 0) return r;
        }
    }
    return 0;
}

/* From the first open to the last close. The first result below 0 ends it. */
static int64_t session(void) {
    uint8_t bytes[64] = {1}, got[64];
    int64_t r = set_up();
    for (uint64_t f = 1; r == 0 && f <= 2; f++) {
        jobs++;
        if ((r = k80_drm_store(f, window_of(1), 4096, 0, bytes, 64, limit)) != 0) break;
        jobs++;
        memset(got, 0, sizeof got);
        if ((r = k80_drm_load(f, window_of(1), 4096, 0, got, 64, limit)) != 0 && got[0] != 0) return 1;
    }
    for (int i = 0; r == 0 && i < 2; i++) {
        if ((r = exec(1, 1)) == 0) r = exec(2, 1);
        if (r == 0) r = wait_for(1, 2);
        if (r == 0) r = wait_for(2, 2);
    }
    for (uint64_t f = 1; r == 0 && f <= 2; f++) {
        if ((r = take(f, 1)) == 0) r = take(f, 2);
        if (r == 0) jobs++, r = k80_drm_unmap(f, window_of(1), limit);
        for (uint32_t i = 1; r == 0 && i <= 2; i++) r = close_handle(f, i);
        if (r == 0) jobs++, r = k80_drm_close(f, limit);
    }
    return r;
}

/* Nothing works, nothing reaches the device, and a good page changes neither. */
static int dead(int why) {
    uint8_t bytes[64] = {0};
    uint64_t before = card_calls();
    for (int round = 0; round < 2; round++) {
        EQUAL(k80_drm_guard_check(), why);
        EQUAL(open_die("/die/0", 0), -why);
        /* A file that was never opened is refused before the lease is looked at. */
        for (uint64_t f = 1; f <= 2; f++) {
            int64_t r[] = {new_buffer(f), map(f, 1, 1), take(f, 1), exec(f, 1), exec(f, 0), prep(f, 1), close_handle(f, 2),
                           k80_drm_store(f, window_of(1), 4096, 0, bytes, 64, limit), k80_drm_load(f, window_of(1), 4096, 0, bytes, 64, limit),
                           k80_drm_unmap(f, window_of(1), limit)};
            for (size_t i = 0; i < sizeof r / sizeof *r; i++) {
                if (r[i] == -why || r[i] == -EBADF) continue;
                /* The copy through memory of ours needs no mapping to be refused, and an unmap without one has nothing to do. */
                if (i == 9 && r[i] == 0) continue;
                fprintf(stderr, "guard_check.c: call %zu on file %llu gave %lld after the end\n", i, (unsigned long long)f, (long long)r[i]);
                return 1;
            }
        }
        EQUAL(k80_drm_guard_start(), why);
        set_pace(100);
    }
    for (uint64_t f = 1; f <= 2; f++) MUST(k80_drm_close(f, limit) < 0);
    EQUAL(card_calls(), before);
    EQUAL(k80_drm_quarantined(), 0);
    return 0;
}

/* ---- Cases ---- */

static int in_child(int (*f)(int, int), int a, int b) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(60);
        int r = f(a, b);
        fflush(NULL);
        _exit(r);
    }
    int status;
    if (pid < 0 || waitpid(pid, &status, 0) != pid) abort();
    if (WIFSIGNALED(status)) fprintf(stderr, "case %d %d: signal %d\n", a, b, WTERMSIG(status));
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}

static int bad_start(int i, int unused) {
    (void)unused;
    static const char *const NAMES[] = {NULL, "", "x", "3x", "-1", "+5", " 5", "05", "2", "0", "900", "99999999999", "5 "};
    enum { NAMES_COUNT = sizeof NAMES / sizeof *NAMES };
    int why = ENOKEY, pipes[2];
    new_page(4096, FIXED);
    put(50, 0);
    if (i < NAMES_COUNT) {
        if (NAMES[i] == NULL) unsetenv("NANO_GUARD_FD");
        else setenv("NANO_GUARD_FD", NAMES[i], 1);
        EQUAL(k80_drm_guard_start(), why);
        return dead(why);
    }
    switch (i - NAMES_COUNT) {
    case 0: put(0, 0); why = EKEYREVOKED; break;
    case 1: put(101, 0); why = EKEYREJECTED; break;
    case 2: put(UINT32_MAX, 0); why = EKEYREJECTED; break;
    case 3: put(50, 480); why = EKEYEXPIRED; break;
    case 4: put(50, (uint32_t)-5); why = EKEYEXPIRED; break;
    case 5: atomic_store(page, 0); why = EKEYREVOKED; break;
    /* The wrong size, then pages that somebody could still cut off. */
    case 6: { /* the test goes on writing to the good one */
        _Atomic uint64_t *good = page;
        new_page(0, FIXED);
        page = good;
        why = EKEYREJECTED;
        break;
    }
    case 7: new_page(4095, FIXED); put(50, 0); why = EKEYREJECTED; break;
    case 8: new_page(8192, FIXED); put(50, 0); why = EKEYREJECTED; break;
    case 9: new_page(4096, 0); put(50, 0); why = EKEYREJECTED; break;
    case 10: new_page(4096, F_SEAL_GROW); put(50, 0); why = EKEYREJECTED; break;
    case 11: new_page(4096, F_SEAL_SHRINK); put(50, 0); why = EKEYREJECTED; break;
    case 12: { /* a file on a disk */
        FILE *f = tmpfile();
        if (f == NULL || ftruncate(fileno(f), 4096) != 0) abort();
        name_page(fileno(f));
        why = EKEYREJECTED;
        break;
    }
    case 13:
        if (pipe(pipes) != 0) abort();
        name_page(pipes[0]);
        why = EKEYREJECTED;
        break;
    case 14: /* after a device call */
        EQUAL(open_die("/die/0", 0), 1);
        why = EBUSY;
        break;
    case 15: /* a second start is refused, and changes nothing */
        EQUAL(k80_drm_guard_start(), 0);
        EQUAL(k80_drm_guard_start(), EALREADY);
        EQUAL(open_die("/die/0", 0), 1);
        return 0;
    case 16: { /* opened again for reading only, as layer2/serve does. Nobody can cut it off */
        char path[32];
        snprintf(path, sizeof path, "/proc/self/fd/%d", page_fd);
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 3) abort();
        name_page(fd);
        EQUAL(k80_drm_guard_start(), 0);
        EQUAL(open_die("/die/0", 0), 1);
        MUST(ftruncate(page_fd, 0) != 0 && errno == EPERM);
        EQUAL(k80_drm_guard_check(), 0);
        return 0;
    }
    default: return 42;
    }
    EQUAL(k80_drm_guard_start(), why);
    return dead(why);
}

static int start(void) {
    int n = 0, r;
    while ((r = in_child(bad_start, n, 0)) == 0) n++;
    if (r != 42) { fprintf(stderr, "start: case %d\n", n); return 1; }
    printf("start: %d cases, and no device call after a refusal\n", n);
    return 0;
}

static unsigned long long fixture_now;
static unsigned fixture_pace, fixture_stamp, fixture_good;
static int fixture(int at_start, int unused) {
    (void)unused;
    new_page(4096, FIXED);
    uint64_t word = (uint64_t)fixture_stamp << 32 | fixture_pace;
    if (!at_start) {
        stopped_at = 1000 * MS;
        atomic_store(page, UINT64_C(1000) << 32 | 50);
        EQUAL(k80_drm_guard_start(), 0);
    }
    stopped_at = fixture_now;
    atomic_store(page, word);
    MUST((at_start ? k80_drm_guard_start() == 0 : k80_drm_guard_check() == 0) == (int)fixture_good);
    MUST(atomic_load(page) == word);
    return 0;
}
static int fixtures(void) {
    int good = 0, bad = 0;
    while (scanf("%llu %u %u %u", &fixture_now, &fixture_pace, &fixture_stamp, &fixture_good) == 4) {
        MUST(in_child(fixture, 1, 0) == 0 && in_child(fixture, 0, 0) == 0);
        *(fixture_good ? &good : &bad) += 1;
    }
    printf("fixtures: %d accepted, %d refused, at the start and later\n", good, bad);
    return good + bad == 0;
}

static int spoiled(int way, int done) {
    uint8_t bytes[64] = {0};
    if (begin(100) != 0) return 1;
    EQUAL(set_up(), 0);
    /* A mapping of the CPU for one buffer, and work under way on die 1. */
    if (done >= 1) EQUAL(k80_drm_store(1, window_of(1), 4096, 0, bytes, 64, limit), 0);
    card_work_ns[1] = 1000 * MS;
    if (done >= 2) EQUAL(exec(2, 1), 0);
    spoil(way);
    return dead(WHY[way]);
}
static int sticky(void) {
    for (int way = 0; way < WAYS; way++) for (int done = 0; done < 3; done++) MUST(in_child(spoiled, way, done) == 0);
    printf("sticky: 3 bad leases, 3 states, 11 kinds of calls, before and after the page is good again\n");
    return 0;
}

static int64_t trap_at = -1;
static int trap_way, trap_job;
static void trap(uint64_t call_number) {
    if ((int64_t)call_number != trap_at) return;
    trap_job = jobs;
    spoil(trap_way);
}
static int lost_inside(int at, int way) {
    if (begin(50) != 0) return 1;
    card_work_ns[0] = card_work_ns[1] = 0;
    trap_at = at;
    trap_way = way;
    card_inside = trap;
    int64_t r = session();
    if (r == 0) return card_calls() <= (uint64_t)at ? 42 : 1;
    EQUAL(r, -WHY[way]);
    EQUAL(card_calls(), at + 1);
    /* The caller hears of it from this very call, and not from the next one. */
    EQUAL(jobs, trap_job);
    return dead(WHY[way]);
}
static int during(void) {
    int n = 0;
    for (int way = 0; way < WAYS; way++) {
        int at = 0, r;
        while ((r = in_child(lost_inside, at, way)) == 0) at++;
        if (r != 42) { fprintf(stderr, "during: way %d, call %d\n", way, at); return 1; }
        n += at;
    }
    printf("during: lost inside each of %d device calls, 3 ways. That call was the last and its result was not handed out\n", n / WAYS);
    return 0;
}

static int stuck(int at, int unused) {
    (void)unused;
    if (begin(50) != 0) return 1;
    limit = 200;
    card_work_ns[0] = card_work_ns[1] = 0;
    card_hangs_at = at;
    uint64_t from = card_now();
    int64_t r = session();
    if (r == 0) return card_hung() == 0 ? 42 : 1;
    EQUAL(r, SILENT);
    MUST(card_now() - from < 5000 * MS);
    EQUAL(k80_drm_quarantined(), 1);
    EQUAL(k80_drm_guard_check(), ESHUTDOWN);
    uint64_t before = card_calls();
    EQUAL(before, at + 1);
    MUST(exec(1, 1) == SILENT && prep(2, 1) == SILENT && take(1, 1) == SILENT && k80_drm_close(1, limit) == SILENT && k80_drm_close(2, limit) == SILENT);
    card_release();
    usleep(20000);
    MUST(exec(1, 1) == SILENT && k80_drm_close(2, limit) == SILENT);
    EQUAL(card_calls(), before);
    return 0;
}
/* The guard's own question to die 1, while die 0 rests. */
static int stuck_asking(int unused, int unused2) {
    (void)unused; (void)unused2;
    if (begin(20) != 0) return 1;
    limit = 1000;
    EQUAL(set_up(), 0);
    card_work_ns[0] = 20 * MS;
    card_work_ns[1] = 500 * MS;
    MUST(exec(1, 1) == 0 && exec(2, 1) == 0 && wait_for(1, 2) == 0);
    uint64_t from = card_now();
    int ran = card_launches(&(const struct card_launch *){0});
    card_hangs_request = DRM_COMMAND_BASE + DRM_NOUVEAU_GEM_CPU_PREP;
    card_hangs_at = 3;
    EQUAL(exec(1, 1), SILENT);
    MUST(card_now() - from >= 1000 * MS && card_now() - from < 3000 * MS);
    uint64_t before = card_calls();
    card_release();
    usleep(100000);
    EQUAL(card_calls(), before);
    EQUAL(card_launches(&(const struct card_launch *){0}), ran);
    EQUAL(k80_drm_guard_check(), ESHUTDOWN);
    return 0;
}
static int hang(void) {
    int at = 0, r;
    while ((r = in_child(stuck, at, 0)) == 0) at++;
    if (r != 42) { fprintf(stderr, "hang: call %d\n", at); return 1; }
    MUST(in_child(stuck_asking, 0, 0) == 0);
    printf("hang: each of %d device calls, and a question of the guard. Silent within the limit, and no call after it came back\n", at);
    return 0;
}

/* Against the card's own record: after every launch the die was left alone for its share of the time. */
static int rested(uint32_t percent) {
    const struct card_launch *all, *last[2] = {NULL, NULL};
    int n = card_launches(&all);
    for (int i = 0; i < n; i++) {
        const struct card_launch *l = &all[i], *p = last[l->die];
        if (p != NULL && (l->from < p->to || (l->from - p->to) * percent < (p->to - p->from) * (100 - percent))) {
            fprintf(stderr, "launch %d on die %d: %.3f ms of rest after %.3f ms of work at %u %%\n", i, l->die,
                    ((double)l->from - (double)p->to) / 1e6, (double)(p->to - p->from) / 1e6, percent);
            return 0;
        }
        last[l->die] = l;
    }
    return card_overlaps() == 0;
}

static int both_dies(int percent, int count) {
    if (begin((uint32_t)percent) != 0) return 1;
    EQUAL(set_up(), 0);
    /* Each launch is followed by the question whether the channel is well, which is an EXEC too. */
    const uint64_t work[2] = {4 * MS, 7 * MS}, small = MS / 20;
    int flying[2] = {0, 0}, done[2] = {0, 0};
    while (done[0] < 2 * count || done[1] < 2 * count) {
        int news = 0;
        for (int d = 0; d < 2; d++) {
            if (done[d] == 2 * count) continue;
            if (!flying[d]) {
                card_work_ns[d] = done[d] % 2 ? small : work[d];
                EQUAL(exec((uint64_t)d + 1, done[d] % 2 == 0), 0);
                flying[d] = news = 1;
            } else {
                int64_t r = prep((uint64_t)d + 1, 2);
                if (r == -EBUSY) continue;
                EQUAL(r, 0);
                flying[d] = 0;
                done[d]++;
                news = 1;
            }
        }
        if (!news) k80_drm_sleep(100);
    }
    const struct card_launch *all;
    int n = card_launches(&all);
    MUST(n == 4 * count && rested((uint32_t)percent));
    uint64_t together = 0, busy[2] = {0, 0};
    for (int i = 0; i < n; i++) {
        busy[all[i].die] += all[i].to - all[i].from;
        for (int j = 0; j < n && all[i].die == 0; j++) {
            uint64_t from = all[i].from > all[j].from ? all[i].from : all[j].from, to = all[i].to < all[j].to ? all[i].to : all[j].to;
            if (all[j].die == 1 && from < to) together += to - from;
        }
    }
    uint64_t end = 0;
    for (int i = 0; i < n; i++) if (all[i].to > end) end = all[i].to;
    double took = (double)(end - all[0].from), least = (double)busy[1] * 100 / percent;
    printf("pace %3d: die 0 worked %4.1f %% and die 1 %4.1f %% of the time, together %2.0f %% of die 0's work. %.2f times the least time\n",
           percent, 100 * (double)busy[0] / took, 100 * (double)busy[1] / took, 100 * (double)together / (double)busy[0], took / least);
    /* A rest that delays the look at the other die would make this grow without end. */
    MUST(took < 2.5 * least);
    if (percent == 100) MUST(together * 2 > busy[0]);
    return 0;
}
static int pacing(void) {
    static const int RUNS[][2] = {{100, 60}, {50, 40}, {30, 30}, {10, 10}, {1, 2}};
    for (size_t i = 0; i < sizeof RUNS / sizeof *RUNS; i++) {
        int r = in_child(both_dies, RUNS[i][0], RUNS[i][1]);
        if (r != 0) { fprintf(stderr, "pace %d\n", RUNS[i][0]); return 1; }
    }
    return 0;
}

static int changed(int which, int unused) {
    (void)unused;
    static const uint32_t FIRST[] = {50, 50, 25}, THEN[] = {20, 25, 100}, LEAST[] = {20, 25, 25};
    if (begin(FIRST[which]) != 0) return 1;
    EQUAL(set_up(), 0);
    card_work_ns[0] = 40 * MS;
    /* 0: lower for a while during the launch. 1: lower during the rest. 2: higher during the rest. */
    struct later a = {.after_ms = which == 0 ? 10 : 60, .percent = THEN[which]}, b = {.after_ms = 25, .percent = 50};
    EQUAL(exec(1, 1), 0);
    pthread_t first = later(&a), second = 0;
    if (which == 0) second = later(&b);
    EQUAL(wait_for(1, 2), 0);
    EQUAL(exec(1, 1), 0);
    pthread_join(first, NULL);
    if (second) pthread_join(second, NULL);
    const struct card_launch *all;
    MUST(card_launches(&all) == 2 && rested(LEAST[which]));
    printf("change %d: %u to %u %%, rest of %.0f ms after %.0f\n", which, FIRST[which], THEN[which],
           (double)(all[1].from - all[0].to) / 1e6, (double)(all[0].to - all[0].from) / 1e6);
    return 0;
}
static int change(void) {
    for (int i = 0; i < 3; i++) MUST(in_child(changed, i, 0) == 0);
    return 0;
}

static int revoked(int way, int other_busy) {
    if (begin(5) != 0) return 1;
    EQUAL(set_up(), 0);
    card_work_ns[0] = 50 * MS;
    card_work_ns[1] = 1500 * MS;
    if (other_busy) EQUAL(exec(2, 1), 0);
    MUST(exec(1, 1) == 0 && wait_for(1, 2) == 0);
    /* 950 ms of rest are due. */
    struct later l = {.after_ms = 100, .way = way};
    int ran = card_launches(&(const struct card_launch *){0});
    uint64_t from = card_now();
    pthread_t thread = later(&l);
    EQUAL(exec(1, 1), -WHY[way]);
    uint64_t took = card_now() - from;
    pthread_join(thread, NULL);
    MUST(took >= 90 * MS && took < 600 * MS);
    EQUAL(card_launches(&(const struct card_launch *){0}), ran);
    return dead(WHY[way]);
}
/* The supervisor is gone without a word. */
static int abandoned(int unused, int unused2) {
    (void)unused; (void)unused2;
    if (begin(5) != 0) return 1;
    EQUAL(set_up(), 0);
    card_work_ns[0] = 50 * MS;
    MUST(exec(1, 1) == 0 && wait_for(1, 2) == 0);
    set_pace(0);
    uint64_t from = card_now();
    EQUAL(exec(1, 1), -EKEYEXPIRED);
    MUST(card_now() - from >= 400 * MS && card_now() - from < 900 * MS);
    return dead(EKEYEXPIRED);
}
static int revokes(void) {
    for (int way = 0; way < WAYS; way++) for (int other = 0; other < 2; other++) MUST(in_child(revoked, way, other) == 0);
    MUST(in_child(abandoned, 0, 0) == 0);
    printf("revoke: a rest ends at once when the lease does, and after 480 ms without a supervisor. No launch\n");
    return 0;
}

static int too_long(int which, int unused) {
    (void)unused;
    if (begin(which == 0 ? 1 : 50) != 0) return 1;
    EQUAL(set_up(), 0);
    limit = 1000;
    card_work_ns[0] = which == 0 ? 30 * MS : 100 * MS;
    MUST(exec(1, 1) == 0 && wait_for(1, 2) == 0);
    int ran = card_launches(&(const struct card_launch *){0});
    /* 1: the rest is short enough, until the pace falls. 2: another EXEC while one runs, longer than the caller waits. */
    struct later l = {.after_ms = 30, .percent = 5};
    pthread_t thread = 0;
    if (which == 1) thread = later(&l);
    if (which == 2) {
        card_work_ns[0] = 3000 * MS;
        EQUAL(exec(1, 1), 0);
        ran++;
    }
    uint64_t from = card_now();
    EQUAL(exec(1, 1), -ETIME);
    uint64_t took = card_now() - from;
    if (thread) pthread_join(thread, NULL);
    MUST(took < (which == 0 ? 300 : which == 1 ? 400 : 900) * MS);
    EQUAL(card_launches(&(const struct card_launch *){0}), ran);
    EQUAL(card_overlaps(), 0);
    return dead(ETIME);
}
static int deadline(void) {
    for (int i = 0; i < 3; i++) MUST(in_child(too_long, i, 0) == 0);
    printf("deadline: a rest of more than half the limit is refused before it begins, or when it becomes too long. Never silent\n");
    return 0;
}

static int ends(int which, int unused) {
    (void)unused;
    if (begin(50) != 0) return 1;
    EQUAL(set_up(), 0);
    card_work_ns[0] = 60 * MS;
    const struct card_launch *all;
    switch (which) {
    case 0: /* a buffer from after the EXEC is idle all the time */
        MUST(exec(1, 1) == 0 && new_buffer(1) == 0 && map(1, 3, 3) == 0 && prep(1, 3) == 0);
        EQUAL(exec(1, 1), 0);
        break;
    case 1: /* the buffer to ask about goes while the launch runs, and another comes */
        MUST(exec(1, 1) == 0 && take(1, 1) == 0 && new_buffer(1) == 0 && map(1, 3, 3) == 0);
        MUST(prep(1, 3) == 0 && wait_for(1, 2) == 0);
        EQUAL(exec(1, 1), -ENXIO);
        EQUAL(card_launches(&all), 1);
        return dead(ENXIO);
    case 2: /* no buffer that could tell */
        MUST(take(1, 1) == 0 && take(1, 2) == 0);
        EQUAL(exec(1, 1), -ENXIO);
        EQUAL(card_launches(&all), 0);
        return dead(ENXIO);
    case 3: /* gone while nothing runs, and another comes */
        MUST(exec(1, 1) == 0 && wait_for(1, 2) == 0 && take(1, 1) == 0 && new_buffer(1) == 0 && map(1, 3, 3) == 0);
        MUST(exec(1, 1) == 0 && prep(1, 1) == 0 && wait_for(1, 3) == 0 && exec(1, 1) == 0);
        break;
    case 4: /* another in its place */
        MUST(new_buffer(1) == 0 && map(1, 3, 1) == 0 && exec(1, 1) == 0 && prep(1, 1) == 0 && exec(1, 1) == 0);
        break;
    case 5: /* its handle closed */
        MUST(close_handle(1, 1) == 0 && new_buffer(1) == 0 && map(1, 3, 3) == 0 && exec(1, 1) == 0 && exec(1, 1) == 0);
        break;
    case 6: /* two without a look in between */
        MUST(exec(1, 1) == 0 && exec(1, 0) == 0 && exec(1, 1) == 0);
        break;
    default: return 42;
    }
    MUST(card_launches(&all) >= 2 && rested(50));
    return 0;
}
static int end(void) {
    int n = 0, r;
    while ((r = in_child(ends, n, 0)) == 0) n++;
    if (r != 42) { fprintf(stderr, "end: case %d\n", n); return 1; }
    printf("end: %d cases. A launch is over only when a buffer that it knew is idle\n", n);
    return 0;
}

static int other_ways(int which, int unused) {
    (void)unused;
    if (begin(50) != 0) return 1;
    struct drm_nouveau_gem_pushbuf old = {.channel = 1};
    switch (which) {
    case 0:
        MUST(open_die("/die/0", 0) == 1 && k80_drm_close(1, limit) == 0);
        EQUAL(open_die("/die/0", 0), -EEXIST);
        return dead(EEXIST);
    case 1:
        MUST(open_die("/die/0", 0) == 1);
        EQUAL(open_die("/die/0", 0), -EEXIST);
        return dead(EEXIST);
    case 2:
        MUST(open_die("/die/0", 0) == 1 && open_die("/die/1", 1) == 2);
        EQUAL(open_die("/die/2", 0), -EMFILE);
        return dead(EMFILE);
    case 3:
        EQUAL(set_up(), 0);
        uint64_t before = card_calls();
        EQUAL(call(1, DRM_IOCTL_NOUVEAU_GEM_PUSHBUF, &old, sizeof old), -EPERM);
        EQUAL(card_calls(), before);
        return dead(EPERM);
    default: return 42;
    }
}
static int dies(void) {
    int n = 0, r;
    while ((r = in_child(other_ways, n, 0)) == 0) n++;
    if (r != 42) { fprintf(stderr, "dies: case %d\n", n); return 1; }
    printf("dies: each die once, two at most, and work only by EXEC\n");
    return 0;
}

/* Refused at the start, so nothing is opened. */
static int no_board(int i, int unused) {
    (void)unused;
    static const char *const BOARDS[] = {
        "0000:03:20.0,0000:04:00.0", "0000:03:00.0,0000:04:ff.0",
        NULL, "", ",", "0000:03:00.0", "0000:03:00.0,", ",0000:04:00.0", "0000:03:00.0,0000:03:00.0" /* one die twice */,
        "0000:03:00.0,0000:04:00.0,", "0000:03:00.0,0000:04:00.0,0000:05:00.0", "0000:03:00.0,0000:04:00.0\n", " 0000:03:00.0,0000:04:00.0",
        "0000:03:00.0 0000:04:00.0", "0000:03:00.0,0000:04:00.8", "0000:03:00.0,0000:04:00.x", "0000:03:00.0,0000:04:0g.0",
        "0000:0A:00.0,0000:0B:00.0" /* the kernel writes small letters */, "0000.03:00.0,0000:04:00.0", "0000:03:00:0,0000:04:00.0",
        "03:00.0,04:00.0", "/dev/dri/renderD128,renderD129",
    };
    if (i == sizeof BOARDS / sizeof *BOARDS) return 42;
    board = BOARDS[i];
    new_page(4096, FIXED);
    put(50, 0);
    EQUAL(k80_drm_guard_start(), EDESTADDRREQ);
    return dead(EDESTADDRREQ);
}

/* Each file is asked about once, when it is opened, before anything else is done with it. */
static int right_dies(int unused, int unused2) {
    (void)unused; (void)unused2;
    if (begin(100) != 0) return 1;
    EQUAL(open_die("/die/0", 0), 1);
    MUST(strcmp(card_asked, "0") == 0);
    EQUAL(open_die("/die/1", 1), 2);
    MUST(strcmp(card_asked, "01") == 0);
    EQUAL(card_calls(), 8);
    for (uint64_t f = 1; f <= 2; f++) MUST(new_buffer(f) == 0 && map(f, 1, 1) == 0 && exec(f, 1) == 0 && wait_for(f, 1) == 0);
    MUST(strcmp(card_asked, "01") == 0);
    return 0;
}

/* Refused at an open. `dead` then opens the right die, and tries every call on what was open before. */
static int wrong_die(int i, int unused) {
    (void)unused;
    static const struct { const char *board; int node; const char *belongs, *first, *second; int why; } CASES[] = {
        /* The nodes the other way round, a card that nobody watches in either place, and the board the other way round. */
        {BOARD, 0, "../../../0000:03:00.0", "/die/1", NULL, EXDEV},
        {BOARD, 0, "../../../0000:03:00.0", "/die/2", NULL, EXDEV},
        {BOARD, 0, "../../../0000:03:00.0", "/die/0", "/die/2", EXDEV},
        {"0000:04:00.0,0000:03:00.0", 0, "../../../0000:03:00.0", "/die/0", NULL, EXDEV},
        /* The right names, but the nodes have gone to other cards since the supervisor looked. Then two nodes of one die. */
        {BOARD, 0, "../../../0000:05:00.0", "/die/0", NULL, EXDEV},
        {BOARD, 1, "../../../0000:05:00.0", "/die/0", "/die/1", EXDEV},
        {BOARD, 1, "../../../0000:03:00.0", "/die/0", "/die/1", EXDEV},
        /* The kernel doesn't know the node any more. */
        {BOARD, 0, NULL, "/die/0", NULL, ENOENT},
        {BOARD, 1, NULL, "/die/0", "/die/1", ENOENT},
        /* Almost right. */
        {BOARD, 0, "", "/die/0", NULL, EXDEV},
        {BOARD, 0, "../../../0000:03:00.", "/die/0", NULL, EXDEV},
        {BOARD, 0, "../../../0000:03:00.1", "/die/0", NULL, EXDEV},
        {BOARD, 0, "../../../0001:03:00.0", "/die/0", NULL, EXDEV},
        {BOARD, 0, "../../../0000:03:00.0/virtio0", "/die/0", NULL, EXDEV},
    };
    if (i == sizeof CASES / sizeof *CASES) return 42;
    board = CASES[i].board;
    if (begin(100) != 0) return 1;
    card_belongs[CASES[i].node] = CASES[i].belongs;
    if (CASES[i].second != NULL) EQUAL(open_die(CASES[i].first, 0), 1);
    uint64_t before = card_calls();
    EQUAL(open_die(CASES[i].second != NULL ? CASES[i].second : CASES[i].first, CASES[i].second != NULL), -CASES[i].why);
    /* The open, its fstat, the driver's name and the question to sysfs. Not even a close. */
    EQUAL(card_calls(), before + 4);
    EQUAL(card_launches(&(const struct card_launch *){0}), 0);
    return dead(CASES[i].why);
}

/* The lease ends while sysfs is asked about a node that is the wrong one too. The lease is what the caller hears about. */
static int revoked_asking(int way, int unused) {
    (void)unused;
    if (begin(100) != 0) return 1;
    trap_at = 3;
    trap_way = way;
    card_inside = trap;
    EQUAL(open_die("/die/1", 0), -WHY[way]);
    EQUAL(card_calls(), 4);
    return dead(WHY[way]);
}

static int boards(void) {
    int starts = 0, opens = 0, r;
    MUST(in_child(right_dies, 0, 0) == 0);
    while ((r = in_child(no_board, starts, 0)) == 0) starts++;
    if (r != 42) { fprintf(stderr, "board: start %d\n", starts); return 1; }
    while ((r = in_child(wrong_die, opens, 0)) == 0) opens++;
    if (r != 42) { fprintf(stderr, "board: open %d\n", opens); return 1; }
    for (int way = 0; way < WAYS; way++) MUST(in_child(revoked_asking, way, 0) == 0);
    printf("board: both dies asked about once and in order. %d boards refused at the start and %d nodes at an open, each for good\n", starts, opens);
    return 0;
}

#ifdef FITQ_TEST_DEVICE
static int off_the_bus(int i, int unused) {
    (void)unused;
    static const char *const NOT_ABSENT[] = {"", BOARD, "x"};
    if (i == 0) {
        if (begin(100) != 0) return 1;
        EQUAL(session(), 0);
        MUST(strcmp(card_asked, "") == 0);
        return 0;
    }
    board = NOT_ABSENT[i - 1];
    new_page(4096, FIXED);
    put(50, 0);
    EQUAL(k80_drm_guard_start(), EDESTADDRREQ);
    return dead(EDESTADDRREQ);
}
static int simulated(void) {
    for (int i = 0; i < 4; i++) MUST(in_child(off_the_bus, i, 0) == 0);
    printf("simulated: a session without a board, and sysfs isn't asked. A board is refused at the start, also an empty one\n");
    return 0;
}
#endif

static int seen(int killed, int unused) {
    (void)unused;
    if (begin(50) != 0) return 1;
    EQUAL(set_up(), 0);
    uint32_t word = 0;
    card_work_ns[0] = 40 * MS;
    card_work_ns[1] = 60 * MS;
    card_kills[1] = killed;
    MUST(exec(1, 1) == 0 && exec(2, 1) == 0 && wait_for(1, 2) == 0);
    EQUAL(prep(2, 2), -EBUSY);
    /* Die 1 ends while die 0 rests, and only the guard is there to see it. */
    EQUAL(exec(1, 1), 0);
    const struct card_launch *all;
    MUST(card_launches(&all) == 3 && all[2].from > all[1].to && rested(50));
    EQUAL(prep(2, 2), 0);
    EQUAL(prep(2, 1), 0);
    EQUAL(k80_drm_load(2, window_of(1), 4096, 0, (uint8_t *)&word, 4, limit), 0);
    EQUAL(word, killed ? 0 : 2);
    for (int i = 0; i < 2; i++) {
        card_work_ns[1] = 0;
        EQUAL(exec(2, 0), killed ? -ENODEV : 0);
        EQUAL(wait_for(2, 2), 0);
    }
    return 0;
}
static int visible(void) {
    MUST(in_child(seen, 0, 0) == 0 && in_child(seen, 1, 0) == 0);
    printf("visible: the caller still gets idle, the fence and a dead channel after the guard asked first\n");
    return 0;
}

static int count_calls(int guarded) {
    card_work_ns[0] = card_work_ns[1] = 0;
    if (guarded && begin(100) != 0) return 1;
    EQUAL(session(), 0);
    if (!guarded) MUST(k80_drm_guard_check() != 0);
    MUST(k80_drm_quarantined() == 0);
    printf("%llu device calls, %d launches\n", (unsigned long long)card_calls(), card_launches(&(const struct card_launch *){0}));
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "";
    static const struct { const char *name; int (*f)(void); } MODES[] = {
        {"start", start}, {"fixtures", fixtures}, {"sticky", sticky}, {"during", during}, {"hang", hang}, {"pace", pacing},
        {"change", change}, {"revoke", revokes}, {"deadline", deadline}, {"end", end}, {"dies", dies}, {"visible", visible}, {"board", boards},
#ifdef FITQ_TEST_DEVICE
        {"simulated", simulated},
#endif
    };
    setvbuf(stdout, NULL, _IOLBF, 0);
    for (size_t i = 0; i < sizeof MODES / sizeof *MODES; i++) if (strcmp(mode, MODES[i].name) == 0) return MODES[i].f();
    if (strcmp(mode, "calls") == 0) return count_calls(argc < 3);
    fprintf(stderr, "guard_check: no mode %s\n", mode);
    return 2;
}
