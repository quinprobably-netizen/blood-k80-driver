/* Link exactly one operations table. The native program uses these system calls. */
#define _GNU_SOURCE
#include "drm_worker.h"
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

static int real_open(const char *path) { return open(path, O_RDWR | O_CLOEXEC); }
static int real_ioctl(int fd, unsigned long request, void *arg) { return ioctl(fd, request, arg); }
static void *real_mmap(int fd, size_t bytes, uint64_t window) {
    return mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)window);
}
const struct k80_drm_ops k80_linux_calls = {
    .open = real_open, .fstat = fstat, .ioctl = real_ioctl, .mmap = real_mmap,
    .munmap = munmap, .close = close, .pread = pread, .pwrite = pwrite,
};
