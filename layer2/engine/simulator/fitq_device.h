/* The FITQ half of the test card. fake_drm.c includes this under FITQ_TEST_DEVICE and calls fitq_launch for a descriptor whose
 * entry is 0. Never part of a real build: linux_ops.c does not know it.
 *
 * Nothing is computed here. One launch goes to device.py over the socket in FITQ_TEST_FD: this device's memfd, every mapping
 * of its address space, and where code, descriptor and stack are. The answer comes back after the results are in the memfd.
 * Without the socket, or after anything odd, the launch fails and the channel dies, as for any descriptor the fake can't read.
 */
#include <limits.h>
#include <stddef.h>
/* fake_drm.c has a function of its own by the name bind. Hiding the library's here leaves the ordinary fake as it is. */
#define bind fitq_library_bind
#include <sys/socket.h>
#undef bind
#include <sys/uio.h>

#define FITQ_MAGIC UINT32_C(0x51544946)

/* device.py reads and writes these by the same layouts, "<4I5Q2I", "<3Q2I" and "<2IiIQ200s". */
struct fitq_ask {
    uint32_t magic, sequence, die, launch;
    uint64_t code, descriptor, stack, share, file_bytes;
    uint32_t maps, peer_busy;
};
struct fitq_map { uint64_t at, bytes, offset; uint32_t buffer, video; };
struct fitq_answer {
    uint32_t magic, sequence;
    int32_t status;
    uint32_t words;
    uint64_t out;
    char why[200];
};
_Static_assert(sizeof(struct fitq_ask) == 64 && sizeof(struct fitq_map) == 32 && sizeof(struct fitq_answer) == 224, "layout");

static int fitq_socket(void) {
    static int fd = -2;
    if (fd != -2) return fd;
    fd = -1;
    const char *s = getenv("FITQ_TEST_FD");
    if (s == NULL) return fd;
    char *end;
    long n = strtol(s, &end, 10);
    int type = 0;
    socklen_t size = sizeof type;
    if (end == s || *end || n < 3 || n > INT_MAX || getsockopt((int)n, SOL_SOCKET, SO_TYPE, &type, &size) != 0 || type != SOCK_SEQPACKET) return fd;
    return fd = (int)n;
}

static int fitq_failed(const char *why) {
    fprintf(stderr, "fitq: %s\n", why);
    return -1;
}

/* 0 once every result is in memory. `out` is the first word stored and `words` how many, both 0 for a kernel that stored none. */
static int fitq_launch(const struct device *d, uint64_t descriptor, uint64_t *out, uint32_t *words) {
    static uint32_t sequence;
    static struct fitq_map maps[MOST];
    int fd = fitq_socket();
    if (fd < 0) return fitq_failed("a launch with entry 0, and no test device in FITQ_TEST_FD");
    struct stat file;
    if (fstat(d->fd, &file) != 0) return fitq_failed("fstat");
    struct fitq_ask ask = {
        .magic = FITQ_MAGIC, .sequence = sequence++, .die = (uint32_t)d->die, .launch = (uint32_t)launches,
        .code = wide(d->registers, 0x1608), .descriptor = descriptor, .stack = wide(d->registers, 0x790),
        .share = wide(d->registers, 0x2e4), .file_bytes = (uint64_t)file.st_size, .maps = (uint32_t)d->map_count,
    };
    /* Count pending compute submissions, excluding the empty health EXECs. */
    for (int i = 0; i < device_count; i++) {
        const struct device *peer = &devices[i];
        if (peer != d && peer->open && peer->job.live && peer->job.words) ask.peer_busy++;
    }
    for (int i = 0; i < d->map_count; i++) {
        const struct mapped *m = &d->maps[i];
        maps[i] = (struct fitq_map){m->at, m->bytes, d->buffers[m->buffer].window + m->from, (uint32_t)m->buffer, (uint32_t)d->buffers[m->buffer].video};
    }
    struct iovec parts[2] = {{&ask, sizeof ask}, {maps, (size_t)d->map_count * sizeof *maps}};
    union { struct cmsghdr align; char bytes[CMSG_SPACE(sizeof(int))]; } control;
    memset(&control, 0, sizeof control);
    struct msghdr message = {.msg_iov = parts, .msg_iovlen = 2, .msg_control = control.bytes, .msg_controllen = sizeof control.bytes};
    struct cmsghdr *c = CMSG_FIRSTHDR(&message);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &d->fd, sizeof(int));
    ssize_t n;
    do n = sendmsg(fd, &message, MSG_NOSIGNAL); while (n < 0 && errno == EINTR);
    if (n != (ssize_t)(parts[0].iov_len + parts[1].iov_len)) return fitq_failed("the test device does not take a launch");
    struct fitq_answer answer;
    /* MSG_TRUNC gives the real length, so a longer answer is no answer. */
    do n = recv(fd, &answer, sizeof answer, MSG_TRUNC); while (n < 0 && errno == EINTR);
    if (n != (ssize_t)sizeof answer || answer.magic != FITQ_MAGIC || answer.sequence != ask.sequence) return fitq_failed("no answer from the test device");
    answer.why[sizeof answer.why - 1] = 0;
    if (answer.status != 0) {
        fprintf(stderr, "fitq: launch %u on die %u: %s\n", ask.sequence, ask.die, answer.why);
        return -1;
    }
    *out = answer.out;
    *words = answer.words;
    return 0;
}
