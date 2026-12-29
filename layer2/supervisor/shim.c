/* What Blood can't do itself: the lease page, a process that reads, the clock, and every way out. README.md has the rules.
 *
 * Two processes. The first one owns the lease, standard input and the signals. It makes no call that a driver could hold up. The second,
 * `k80-reader`, opens and reads the kernel's files for it, and has neither the lease nor standard input, output or error. A driver that
 * hangs keeps the reader, and the supervisor still sees its deadline, the end of its input and a signal.
 *
 * All ways out revoke the lease: the end of the input, a signal, a late or dead reader, exit, a trap of Blood and a fault such as SIGSEGV.
 * After SIGKILL nothing can. The lease is then too old after 480 ms.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/capability.h>
#include <linux/magic.h>
#include <linux/openat2.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* 0 if there is no clock. Then every deadline has passed, and hwmon's guard refuses a reading that began at 0. */
static uint64_t clock_ns(clockid_t id) {
    struct timespec t;
    if (clock_gettime(id, &t) != 0 || t.tv_sec < 0) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

uint64_t k80_sup_now(void) { return clock_ns(CLOCK_MONOTONIC); }

static int passed(uint64_t when) {
    uint64_t now = clock_ns(CLOCK_MONOTONIC);
    return now == 0 || now >= when;
}

/* How long the machine has slept since it started. CLOCK_MONOTONIC stands still meanwhile, so a lease would look young afterwards. */
int64_t k80_sup_slept(void) {
    uint64_t running = clock_ns(CLOCK_MONOTONIC), all = clock_ns(CLOCK_BOOTTIME);
    return (int64_t)(all - running);
}

/* ---- The lease ---- */

/* The page of serve/lease.py: at 0 one 64-bit word, the pace below and the milliseconds above. At 64 the time and name of what began last. */
enum { PAGE_BYTES = 4096, PHASE_AT = 64, TAG_AT = 72, TAG_BYTES = 56 };
_Static_assert(sizeof(_Atomic uint64_t) == 8 && _Alignof(_Atomic uint64_t) == 8, "the word is written at once");
_Static_assert(sizeof(double) == 8, "the time of a phase");

static _Atomic(_Atomic uint64_t *) word;
static uint64_t held;    /* the word as this process wrote it last */
static _Atomic int over; /* revoked, for good */

static uint64_t word_of(uint64_t ns, uint32_t pace) { return (uint64_t)(uint32_t)(ns / 1000000) << 32 | pace; }

/* Safe in a signal handler. */
static void take_back(void) {
    atomic_store(&over, 1);
    _Atomic uint64_t *w = atomic_load(&word);
    if (w != NULL) atomic_store(w, word_of(clock_ns(CLOCK_MONOTONIC), 0));
}

/* 0, or 1 for a file that isn't a sealed page of 4096 bytes, or 2 if somebody's lease is in it. */
int32_t k80_sup_lease_open(int32_t fd) {
    const int fixed = F_SEAL_SHRINK | F_SEAL_GROW;
    struct stat st;
    if (fd < 3) return 1;
    /* The seals first. Without them the size is only what it was a moment ago, and a page that is cut off is SIGBUS. */
    int seals = fcntl(fd, F_GET_SEALS);
    if (seals < 0 || (seals & fixed) != fixed || fstat(fd, &st) != 0 || st.st_size != PAGE_BYTES) return 1;
    void *page = mmap(NULL, PAGE_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (page == MAP_FAILED) return 1;
    uint64_t now = atomic_load((_Atomic uint64_t *)page);
    if ((uint32_t)now != 0) {
        munmap(page, PAGE_BYTES);
        return 2;
    }
    held = now;
    atomic_store(&word, (_Atomic uint64_t *)page);
    return 0;
}

/* `began` is when the oldest reading behind this lease was started. 0, or 1 if somebody else wrote the word, 2 after a revocation, 3 if
 * the reading is `limit` old already. Everything but 0 revokes. */
int32_t k80_sup_lease_renew(uint64_t began, uint32_t pace, uint64_t limit) {
    _Atomic uint64_t *w = atomic_load(&word);
    uint64_t now = clock_ns(CLOCK_MONOTONIC), next = word_of(began, pace), expected = held;
    int32_t why = 0;
    if (w == NULL || atomic_load(&over) || pace > 100) why = 2;
    else if (now == 0 || now < began || now - began >= limit) why = 3;
    else if (!atomic_compare_exchange_strong(w, &expected, next)) why = 1;
    if (why != 0) take_back();
    else held = next;
    return why;
}

/* Before everything that can take long, so that whoever finds a stale lease can say what hangs. */
void k80_sup_phase(const uint8_t *tag, size_t length) {
    uint8_t *page = (uint8_t *)atomic_load(&word);
    if (page == NULL) return;
    char text[TAG_BYTES] = {0};
    if (length > TAG_BYTES - 1) length = TAG_BYTES - 1;
    if (length > 0) memcpy(text, tag, length);
    double seconds = (double)clock_ns(CLOCK_MONOTONIC) * 1e-9;
    uint64_t bits;
    memcpy(&bits, &seconds, sizeof bits);
    memcpy(page + TAG_AT, text, sizeof text);
    atomic_store((_Atomic uint64_t *)(void *)(page + PHASE_AT), bits);
}

/* ---- The reader ---- */

enum { OPEN = 1, READ, LINK, LIST, RECORD, USABLE, SETTLE };
enum { FOLDER = 1, SYSFS, PROCFS, KERNEL_LOG };
enum { SLOTS = 96, MOST = 16384 };
/* Below every errno. */
enum { LATE = -5001, GONE = -5002, ENDED = -5003, FOREIGN = -5004, UNMARKED = -5005 };

struct question {
    uint32_t serial, op, slot;
    uint32_t kind; /* for READ how many bytes at most, 0 for all, and where to begin times 65536 */
    char path[240];
};
struct answer {
    uint32_t serial;
    int32_t result; /* bytes, a slot, or below zero why not */
    uint8_t data[MOST];
};

static const char MARK[] = "k80-synthetic/1\n";
static int slots[SLOTS]; /* descriptors. One of the first three can have the reason why there is none, which is below zero. */
static int slot_count;
static int synthetic;
static off_t log_at;

static int32_t failed(void) { return errno > 0 ? -errno : -EIO; }

/* No more capabilities, for good. The kernel asks whether the file was opened with them, so all that is open can still be read. */
static int32_t give_up_rights(void) {
    struct __user_cap_header_struct self = {.version = _LINUX_CAPABILITY_VERSION_3};
    struct __user_cap_data_struct none[_LINUX_CAPABILITY_U32S_3] = {0};
    return prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 && syscall(SYS_capset, &self, none) == 0 ? 0 : failed();
}

/* No link, no "..", and no file system mounted in between. */
static int beneath(int folder, const char *path, int flags) {
    struct open_how how = {.flags = (uint64_t)(unsigned)flags | O_CLOEXEC,
                           .resolve = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS | RESOLVE_NO_XDEV};
    return (int)syscall(SYS_openat2, folder, path, &how, sizeof how);
}

/* Whether the kernel itself answers for this file. A synthetic tree is the reverse: nothing in it may be the kernel's. */
static int genuine(int fd, uint32_t kind) {
    struct stat st;
    struct statfs fs;
    if (fstat(fd, &st) != 0 || fstatfs(fd, &fs) != 0) return 0;
    int kernels = fs.f_type == SYSFS_MAGIC || fs.f_type == PROC_SUPER_MAGIC;
    if (synthetic) return !kernels && (kind == FOLDER ? S_ISDIR(st.st_mode) : S_ISREG(st.st_mode));
    if (kind == KERNEL_LOG) return S_ISCHR(st.st_mode) && st.st_rdev == makedev(1, 11);
    if (kind == FOLDER) return kernels && S_ISDIR(st.st_mode);
    return S_ISREG(st.st_mode) && fs.f_type == (kind == PROCFS ? PROC_SUPER_MAGIC : SYSFS_MAGIC);
}

static int32_t keep(int fd, uint32_t kind) {
    if (fd < 0) return failed();
    if (!genuine(fd, kind) || slot_count == SLOTS) {
        close(fd);
        return FOREIGN;
    }
    slots[slot_count] = fd;
    return slot_count++;
}

/* The root of a mounted sysfs or procfs has inode 1. Something else could be a part of it that was mounted over it. */
static int32_t keep_root(const char *path) {
    struct stat st;
    int fd = open(path, O_PATH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0 && (fstat(fd, &st) != 0 || st.st_ino != 1)) {
        close(fd);
        return FOREIGN;
    }
    return keep(fd, FOLDER);
}

/* The top of a synthetic tree, or why it is none. */
static int32_t marked(const char *root) {
    char mark[sizeof MARK] = {0};
    int top = open(root, O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (top < 0) return failed();
    int fd = beneath(top, "SYNTHETIC", O_RDONLY | O_NONBLOCK);
    if (fd < 0 || !genuine(fd, SYSFS) || read(fd, mark, sizeof mark) != sizeof MARK - 1 || memcmp(mark, MARK, sizeof MARK - 1) != 0) return UNMARKED;
    close(fd);
    return top;
}

/* keep() has put in what is open. This puts in the reason where there is nothing, so the first three places are always taken. */
static void base(int32_t slot) {
    if (slot < 0) slots[slot_count++] = slot;
}

/* The folder of sysfs, that of procfs and the kernel's log. Every other path is below one of the first two. */
static void keep_bases(const char *root) {
    if (root[0] == 0) {
        base(keep_root("/sys"));
        base(keep_root("/proc"));
        base(keep(open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC), KERNEL_LOG));
        return;
    }
    synthetic = 1;
    int32_t top = marked(root);
    base(top < 0 ? top : keep(beneath(top, "sys", O_PATH | O_DIRECTORY), FOLDER));
    base(top < 0 ? top : keep(beneath(top, "proc", O_PATH | O_DIRECTORY), FOLDER));
    base(top < 0 ? top : keep(beneath(top, "dev/kmsg", O_RDONLY | O_NONBLOCK), KERNEL_LOG));
}

/* Whoever changes a synthetic file holds its lock, so nobody reads half a change. A test that keeps the lock has a driver that hangs. */
static ssize_t read_at(int fd, uint8_t *out, size_t most, off_t at) {
    if (synthetic && flock(fd, LOCK_SH) != 0) return -1;
    ssize_t n = pread(fd, out, most, at);
    if (synthetic && flock(fd, LOCK_UN) != 0) return -1;
    return n;
}

/* Never on from the last read. sysfs and procfs then ask the driver again, and answer ENODEV once it is gone. */
static int32_t read_again(int fd, uint32_t from, uint32_t most, uint8_t *out) {
    struct stat st;
    if (most == 0 || most > MOST) most = MOST;
    ssize_t n = read_at(fd, out, most, from);
    if (n < 0) return failed();
    if (n == MOST) return -EFBIG;
    if (synthetic && (fstat(fd, &st) != 0 || st.st_nlink == 0)) return -ENODEV;
    return (int32_t)n;
}

/* One record of the kernel log: a line, and the lines after it that begin with a space. The device gives one for each read. */
static int32_t read_record(int fd, uint8_t *out) {
    struct stat st;
    if (!synthetic) {
        ssize_t n = read(fd, out, MOST);
        return n < 0 ? failed() : (int32_t)n;
    }
    ssize_t n = read_at(fd, out, MOST, log_at);
    if (n < 0 || fstat(fd, &st) != 0) return failed();
    if (st.st_nlink == 0) return -ENODEV;
    if (st.st_size < log_at) return -EPIPE;
    ssize_t end = 0;
    do {
        const uint8_t *line = memchr(out + end, '\n', (size_t)(n - end));
        if (line == NULL) return n == MOST ? -EFBIG : -EAGAIN;
        end = line - out + 1;
    } while (end < n && out[end] == ' ');
    log_at += end;
    return (int32_t)end;
}

/* Names, each with a newline. */
static int32_t list(int folder, const char *path, uint8_t *out) {
    int fd = beneath(folder, path, O_RDONLY | O_DIRECTORY);
    if (fd < 0) return failed();
    if (!genuine(fd, FOLDER)) {
        close(fd);
        return FOREIGN;
    }
    _Alignas(struct dirent64) char block[4096];
    int32_t used = 0;
    ssize_t n;
    while ((n = getdents64(fd, block, sizeof block)) > 0) {
        for (ssize_t at = 0; at < n;) {
            const struct dirent64 *d = (const void *)(block + at);
            size_t length = strlen(d->d_name);
            at += d->d_reclen;
            if (strcmp(d->d_name, ".") == 0 || strcmp(d->d_name, "..") == 0) continue;
            if ((size_t)used + length + 1 > MOST) {
                close(fd);
                return -EFBIG;
            }
            memcpy(out + used, d->d_name, length);
            used += (int32_t)length;
            out[used++] = '\n';
        }
    }
    int32_t why = n < 0 ? failed() : used;
    close(fd);
    return why;
}

static int32_t reply_to(const struct question *q, uint8_t *out) {
    if (q->slot >= (uint32_t)slot_count) return -EBADF;
    int at = slots[q->slot];
    if (at < 0) return at;
    switch (q->op) {
    case OPEN: return keep(beneath(at, q->path, q->kind == FOLDER ? O_PATH | O_DIRECTORY : O_RDONLY | O_NONBLOCK), q->kind);
    case READ: return read_again(at, q->kind >> 16, q->kind & 0xffff, out);
    case LINK: {
        /* The last part of a path only. A link on the way would be followed. */
        if (strchr(q->path, '/') != NULL) return -EINVAL;
        ssize_t n = readlinkat(at, q->path, (char *)out, MOST);
        return n < 0 ? failed() : (int32_t)n;
    }
    case LIST: return list(at, q->path, out);
    case RECORD: return read_record(at, out);
    case USABLE: return 0;
    case SETTLE: return give_up_rights();
    default: return -EINVAL;
    }
}

/* Without _exit, which would be the supervisor's and revoke. This process has no page, but nothing here should depend on that. */
static _Noreturn void leave(int status) {
    for (;;) syscall(SYS_exit_group, status);
}

static _Noreturn void reader(int given, pid_t parent, const char *root) {
    static struct question q;
    static struct answer a;
    const int line = 3;
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != parent) leave(1);
    prctl(PR_SET_NAME, "k80-reader");
    /* Nothing of the supervisor's stays open here, the page above all. */
    if (given != line && dup3(given, line, O_CLOEXEC) != line) leave(1);
    if (close_range(line + 1, ~0U, 0) != 0) leave(1);
    int nothing = open("/dev/null", O_RDWR | O_CLOEXEC);
    if (nothing < 0 || dup2(nothing, 0) != 0 || dup2(nothing, 1) != 1 || dup2(nothing, 2) != 2) leave(1);
    keep_bases(root);
    for (;;) {
        ssize_t n = recv(line, &q, sizeof q, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n != sizeof q) leave(0);
        q.path[sizeof q.path - 1] = 0;
        a.serial = q.serial;
        a.result = reply_to(&q, a.data);
        size_t bytes = q.op != OPEN && a.result > 0 ? (size_t)a.result : 0;
        if (send(line, &a, offsetof(struct answer, data) + bytes, MSG_NOSIGNAL) < 0) leave(1);
    }
}

/* ---- The supervisor's side ---- */

enum { STILL = 0, INPUT_ENDED = 1, INPUT_TALKS = 2, SIGNAL = 100 };

static pid_t reader_pid;
static int reader_line = -1;
static int signals = -1;
static uint32_t serial;
static int32_t ended; /* why this process is to end */
static int input;     /* 0, or -1 if its end means nothing */
static struct sigaction before[NSIG];

/* A trap of Blood ends the program here, without a signal and without atexit. */
_Noreturn void _exit(int status) {
    take_back();
    leave(status);
}

static void on_fault(int number, siginfo_t *info, void *context) {
    (void)context;
    take_back();
    sigaction(number, &before[number], NULL);
    /* A real fault happens again right away. One that somebody sent has to be sent again. */
    if (info->si_code <= 0) raise(number);
}

/* Starts the reader on `root`, or on the machine itself for an empty one. Without `follow` the end of standard input ends nothing.
 * 0 or an errno. */
int32_t k80_sup_begin(const uint8_t *root, size_t length, int32_t follow) {
    static char path[4096];
    static const int faults[] = {SIGILL, SIGTRAP, SIGABRT, SIGSEGV, SIGBUS, SIGFPE, SIGSYS};
    /* These don't end a process. SIGPIPE would, and is ignored below. */
    static const int others[] = {SIGCHLD, SIGCONT, SIGTSTP, SIGTTIN, SIGTTOU, SIGURG, SIGWINCH, SIGPIPE};
    int pair[2];
    sigset_t ends;
    if (length >= sizeof path) return EINVAL;
    if (length > 0) memcpy(path, root, length);
    if (strlen(path) != length) return EINVAL;
    input = follow ? 0 : -1;
    for (int fd = 0; fd < 3; fd++) if (fcntl(fd, F_GETFD) < 0) return EBADF;
    /* Every signal that would end this process waits in `signals` instead, SIGKILL aside. The reader inherits this, because what is sent
     * to the whole group must reach the supervisor first. */
    sigfillset(&ends);
    for (size_t i = 0; i < sizeof faults / sizeof *faults; i++) sigdelset(&ends, faults[i]);
    for (size_t i = 0; i < sizeof others / sizeof *others; i++) sigdelset(&ends, others[i]);
    if (sigprocmask(SIG_SETMASK, &ends, NULL) != 0) return errno;
    if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, pair) != 0) return errno;
    pid_t parent = getpid();
    reader_pid = fork();
    if (reader_pid < 0) return errno;
    if (reader_pid == 0) reader(pair[1], parent, path);
    close(pair[1]);
    reader_line = pair[0];
    int32_t kept = give_up_rights();
    if (kept != 0) return -kept;
    signals = signalfd(-1, &ends, SFD_CLOEXEC | SFD_NONBLOCK);
    if (signals < 0) return errno;
    signal(SIGPIPE, SIG_IGN);
    for (size_t i = 0; i < sizeof faults / sizeof *faults; i++) {
        struct sigaction act = {.sa_sigaction = on_fault, .sa_flags = SA_SIGINFO | SA_ONSTACK};
        if (sigaction(faults[i], &act, &before[faults[i]]) != 0) return errno;
    }
    return atexit(take_back) == 0 ? 0 : ENOMEM;
}

int32_t k80_sup_ended(void) { return ended; }

static void end_with(int32_t why) {
    take_back();
    if (ended == STILL || why >= SIGNAL) ended = why;
}

/* Waits until `until` for the reader, for an end or for the time. Not for an end that is known. 1 if the reader has something. */
static int watch(uint64_t until) {
    struct pollfd p[] = {{.fd = reader_line, .events = POLLIN}, {.fd = ended == STILL ? input : -1, .events = POLLIN}, {.fd = signals, .events = POLLIN}};
    uint64_t now = clock_ns(CLOCK_MONOTONIC), rest = now != 0 && until > now ? until - now : 0;
    struct timespec t = {.tv_sec = (time_t)(rest / 1000000000), .tv_nsec = (long)(rest % 1000000000)};
    if (ppoll(p, 3, &t, NULL) <= 0) return 0;
    if (p[2].revents != 0) {
        struct signalfd_siginfo s;
        if (read(signals, &s, sizeof s) == sizeof s) end_with(SIGNAL + (int32_t)s.ssi_signo);
    }
    if (p[1].revents != 0) {
        char some[64];
        ssize_t n = read(0, some, sizeof some);
        if (n > 0) end_with(INPUT_TALKS);
        else if (n == 0 || (errno != EAGAIN && errno != EINTR)) end_with(INPUT_ENDED);
    }
    return p[0].revents != 0;
}

/* Puts one question to the reader. Bytes or a slot, or below zero an errno, LATE, GONE, ENDED after a signal, or FOREIGN. The end of
 * the input revokes at once and doesn't cut the question short: whether a read comes back is worth knowing. */
int64_t k80_sup_ask(uint32_t op, uint32_t slot, uint32_t kind, const uint8_t *path, size_t length, uint8_t *out, size_t room, uint64_t deadline) {
    static struct answer a;
    struct question q = {.serial = ++serial, .op = op, .slot = slot, .kind = kind};
    if (reader_line < 0) return GONE;
    if (length >= sizeof q.path) return -ENAMETOOLONG;
    if (length > 0) memcpy(q.path, path, length);
    int64_t why = GONE;
    if (send(reader_line, &q, sizeof q, MSG_NOSIGNAL | MSG_DONTWAIT) == sizeof q) {
        for (;;) {
            if (passed(deadline)) {
                why = LATE;
                break;
            }
            int ready = watch(deadline);
            if (ended >= SIGNAL) return ENDED;
            if (!ready) continue;
            ssize_t n = recv(reader_line, &a, sizeof a, MSG_DONTWAIT);
            if (n < 0 && (errno == EAGAIN || errno == EINTR)) continue;
            size_t bytes = n < (ssize_t)offsetof(struct answer, data) ? 0 : (size_t)n - offsetof(struct answer, data);
            if (n < (ssize_t)offsetof(struct answer, data) || a.serial != q.serial || bytes > room) break;
            if (op != OPEN && a.result >= 0 && (size_t)a.result != bytes) break;
            if (bytes > 0) memcpy(out, a.data, bytes);
            return a.result;
        }
    }
    /* No second question to a reader that owes an answer. */
    close(reader_line);
    reader_line = -1;
    take_back();
    return why;
}

/* Until the next look. 0 when it is time, 1 if this process is to end, 2 if the reader has gone. */
int32_t k80_sup_wait(uint64_t until) {
    for (;;) {
        int spoke = watch(until);
        if (ended != STILL) return 1;
        if (spoke) {
            take_back();
            return 2;
        }
        if (passed(until)) return 0;
    }
}

/* Ends the reader. 0, or its process number if it is still inside the kernel after a tenth of a second. */
int32_t k80_sup_dismiss(void) {
    take_back();
    if (reader_pid <= 0) return 0;
    kill(reader_pid, SIGKILL);
    for (int i = 0; i < 100; i++) {
        pid_t got = waitpid(reader_pid, NULL, WNOHANG);
        if (got == reader_pid || (got < 0 && errno == ECHILD)) return 0;
        struct timespec t = {.tv_nsec = 1000000};
        nanosleep(&t, NULL);
    }
    return reader_pid;
}

/* Ends this process by the signal that asked for it. */
void k80_sup_die(int32_t number) {
    sigset_t one;
    take_back();
    signal(number, SIG_DFL);
    sigemptyset(&one);
    sigaddset(&one, number);
    raise(number);
    sigprocmask(SIG_UNBLOCK, &one, NULL);
}
