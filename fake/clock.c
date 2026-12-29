// Used only inside the sandboxed tests. Start 5 ms before the lease stamp
// wraps. Unless a wait test supplies explicit offsets, only sleeps advance it.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static uint64_t now = ((UINT64_C(1) << 32) - 5) * 1000000;
static const char *ticks;

// One fresh process per reviewed GC lease read or phase write. The projection
// tests leave this unset and start at the wrap boundary above.
__attribute__((constructor)) static void start_clock(void) {
    const char *ns = getenv("K80_TEST_NOW_NS");
    if (ns) now = strtoull(ns, NULL, 10);
    ticks = getenv("K80_WAIT_MS");
}

int clock_gettime(clockid_t id, struct timespec *ts) {
    if (id != CLOCK_MONOTONIC) return syscall(SYS_clock_gettime, id, ts);
    uint64_t sample = now;
    if (ticks) {
        // Millisecond offsets from a fixed origin, repeating the last tick.
        // A negative tick simulates a failed read, not a wrapped timestamp.
        long offset = strtol(ticks, NULL, 10);
        const char *next = strchr(ticks, ',');
        if (next) ticks = next + 1;
        if (offset < 0) { errno = EINVAL; return -1; }
        sample += (uint64_t)offset * 1000000;
    }
    ts->tv_sec = sample / 1000000000;
    ts->tv_nsec = sample % 1000000000;
    return 0;
}

int nanosleep(const struct timespec *req, struct timespec *rem) {
    (void)rem;
    int log = open("/log/calls", O_APPEND | O_WRONLY | O_CLOEXEC);
    if (log < 0 || req->tv_sec || req->tv_nsec <= 0 || req->tv_nsec > 10000000) _exit(97);
    dprintf(log, "sleep_ns %ld\n", req->tv_nsec);
    close(log);
    if (getenv("FAKE_SLEEP_INTERRUPT")) {
        errno = EINTR;
        return -1;
    }
    now += req->tv_nsec;
    return 0;
}
