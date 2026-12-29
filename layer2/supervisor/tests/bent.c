/* Preloaded into a supervisor for what a test can't arrange from outside. BENT names it. The clocks only bend one to two seconds after the
 * first look at one, when there is a lease.
 *
 *   slept     the machine has slept for a minute
 *   stopped   there is no clock any more
 *   undead    SIGKILL does nothing, as to a process that is stuck in a driver */
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int bent(const char *how) {
    const char *b = getenv("BENT");
    return b != NULL && strcmp(b, how) == 0;
}

int clock_gettime(clockid_t id, struct timespec *t) {
    static time_t first;
    struct timespec now;
    if (syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &now) != 0) return -1;
    if (first == 0) first = now.tv_sec;
    int late = now.tv_sec >= first + 2;
    if (late && bent("stopped")) {
        errno = EINVAL;
        return -1;
    }
    if (syscall(SYS_clock_gettime, id, t) != 0) return -1;
    if (late && bent("slept") && id == CLOCK_BOOTTIME) t->tv_sec += 60;
    return 0;
}

int kill(pid_t pid, int number) {
    if (bent("undead") && number == SIGKILL) return 0;
    return (int)syscall(SYS_kill, pid, number);
}
