/* What drm_worker.c needs from an operating system, so that fake_drm.c can be one. */
#ifndef K80_DRM_WORKER_H
#define K80_DRM_WORKER_H

#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>

struct k80_drm_ops {
    int (*open)(const char *path);
    int (*fstat)(int fd, struct stat *st);
    int (*ioctl)(int fd, unsigned long request, void *arg);
    void *(*mmap)(int fd, size_t bytes, uint64_t window);
    int (*munmap)(void *at, size_t bytes);
    int (*close)(int fd);
    /* Between a mapping of the device and a file of ours, never a buffer directly. */
    ssize_t (*pread)(int fd, void *to, size_t bytes, off_t from);
    ssize_t (*pwrite)(int fd, const void *from, size_t bytes, off_t to);
};

/* linux_ops.c in the program, fake_drm.c in sandboxed tests. */
extern const struct k80_drm_ops k80_linux_calls;

#endif
