// Only the status request from hostpolicy daemon protocol. Never wait for
// the socket on a telemetry tick. The Blood owner supplies the 1 s deadline.
#define _GNU_SOURCE
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

// Connect nonblockingly. Returns fd >= 0 on connect, -2 on transient EINTR or
// AF_UNIX backlog EAGAIN (retry within Blood's 1 s deadline), or -1 on error.
int32_t k80_hostpolicy_begin(void) {
    static const struct sockaddr_un addr = {
        .sun_family = AF_UNIX, .sun_path = "/run/hostpolicy/ctl.sock"
    };
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) return -1;
    if (connect(fd, (const struct sockaddr *)&addr, sizeof(addr)) == 0) return fd;
    int err = errno;
    close(fd);
    if (err == EINTR || err == EAGAIN || err == EWOULDBLOCK) return -2;
    return -1;
}

// Write the fixed status request without blocking. Tracks progress in `*sent`
// across short writes, EINTR and EAGAIN. 0 pending, 1 complete, -1 failure.
int32_t k80_hostpolicy_write(int32_t fd, uint32_t *sent) {
    static const char request[] = "{\"cmd\":\"status\"}\n";
    const size_t total = sizeof(request) - 1;
    if (fd < 0 || !sent || *sent > total) return -1;
    while (*sent < total) {
        ssize_t n = send(fd, request + *sent, total - *sent, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            if ((size_t)n > total - *sent) return -1;
            *sent += (uint32_t)n;
            continue;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
        return -1;
    }
    return 1;
}

// Accumulate a single newline-framed CtlResponse. 0 pending (including EAGAIN
// and EINTR), 1 complete, -1 for EOF before newline, oversized record, or error.
int32_t k80_hostpolicy_read(int32_t fd, uint8_t *dst, size_t capacity, uint32_t *used) {
    if (fd < 0 || !dst || !used || *used >= capacity || capacity > UINT32_MAX) return -1;
    uint8_t *tail = dst + *used;
    ssize_t n = recv(fd, tail, capacity - *used, MSG_DONTWAIT);
    if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) return 0;
    if (n <= 0) return -1;
    if ((size_t)n > capacity - *used) return -1;
    *used += (uint32_t)n;
    const uint8_t *end = memchr(tail, '\n', (size_t)n);
    if (!end) return *used == capacity ? -1 : 0;
    return end == tail + n - 1 ? 1 : -1;
}

void k80_hostpolicy_close(int32_t fd) {
    if (fd >= 0) close(fd);
}
