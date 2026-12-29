// The system calls of progress.blood. Nothing here installs a handler, maps a file or touches standard output or error.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// A regular file without content that is not standard input, output or error under another name. The output is empty until
// the end of a run, and the last record comes after it.
static int fresh(int fd) {
    struct stat st, other;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size) return 0;
    for (int i = 0; i < 3; ++i) if (!fstat(i, &other) && other.st_dev == st.st_dev && other.st_ino == st.st_ino) return 0;
    return 1;
}

// A new or empty file, made `bytes` long at once, so that a full disk shows now and not in the middle of a run. It never gets
// the number of a standard descriptor that the caller has closed. -1 if it cannot be.
int32_t qmodel_progress_open(const char *path, uint64_t bytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_CLOEXEC | O_NONBLOCK | O_NOCTTY, 0600);
    if (fd > 2 && fresh(fd) && !posix_fallocate(fd, 0, (off_t)bytes)) return fd;
    if (fd >= 0) close(fd);
    return -1;
}

static uint64_t ns(clockid_t clock) {
    struct timespec t;
    return clock_gettime(clock, &t) ? 0 : (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

// As many as there is room for: the time since the machine started, the CPU time of the process, and how often it had to
// wait for a page of a file. All threads count, because the decoder has one of its own and the two never work at once.
void qmodel_progress_clock(uint64_t *now, size_t n) {
    struct rusage used;
    if (n > 0) now[0] = ns(CLOCK_MONOTONIC);
    if (n > 1) now[1] = ns(CLOCK_PROCESS_CPUTIME_ID);
    if (n > 2) now[2] = getrusage(RUSAGE_SELF, &used) ? 0 : (uint64_t)used.ru_majflt;
}

// 0 if the whole record is in the file, else -1.
int32_t qmodel_progress_put(int32_t fd, const uint64_t *words, size_t n, uint64_t at) {
    return pwrite(fd, words, n * sizeof *words, (off_t)at) == (ssize_t)(n * sizeof *words) ? 0 : -1;
}

// Wait up to timeout_ms for stdin to be readable, EOF, or HUP so serve can recheck the lease while idle.
// Returns 1 if ready, 0 on timeout or EINTR, -1 on poll error.
int32_t qmodel_progress_stdin_ready(int32_t timeout_ms) {
    struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN, .revents = 0 };
    int rc = poll(&pfd, 1, timeout_ms);
    if (rc > 0) return 1;
    if (rc == 0 || errno == EINTR) return 0;
    return -1;
}
