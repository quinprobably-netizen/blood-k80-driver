#define _POSIX_C_SOURCE 200809L
#include "cu_abi.h"
#include <elf.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// One cell per pointwise kernel parameter, matching the 32-byte parameter area at c[0][0x140].
struct pointwise_cells {
    CUdeviceptr q;
    float scale;
    CUdeviceptr x;
    CUdeviceptr out;
};
_Static_assert(offsetof(struct pointwise_cells, q) == 0 && sizeof((struct pointwise_cells){0}.q) == 8, "q");
_Static_assert(offsetof(struct pointwise_cells, scale) == 8 && sizeof((struct pointwise_cells){0}.scale) == 4, "scale");
_Static_assert(offsetof(struct pointwise_cells, x) == 16 && sizeof((struct pointwise_cells){0}.x) == 8, "x");
_Static_assert(offsetof(struct pointwise_cells, out) == 24 && sizeof((struct pointwise_cells){0}.out) == 8, "out");
_Static_assert(sizeof(struct pointwise_cells) == 32, "parameter area");

int32_t k80_launch_pointwise(uint64_t function, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                             uint32_t block_x, uint32_t block_y, uint32_t block_z,
                             uint64_t stream, uint64_t q, float scale, uint64_t x, uint64_t out) {
    struct pointwise_cells cells = {q, scale, x, out};
    void *params[] = {&cells.q, &cells.scale, &cells.x, &cells.out};
    return cuLaunchKernel((CUfunction)(uintptr_t)function, grid_x, grid_y, grid_z,
                          block_x, block_y, block_z, 0, (CUstream)(uintptr_t)stream, params, NULL);
}

// Generic u64-slot kernel launcher, matching grouped/device.hpp::kernel().
// Every FITQ2 and resident kernel takes up to 32 little-endian 64-bit slots (32-bit parameters
// live in the low 4 bytes; the driver reads each parameter's width from the cubin metadata).
int32_t k80_launch_u64(uint64_t function, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t block_x, uint32_t block_y, uint32_t block_z,
                       uint32_t shared_bytes, uint64_t stream,
                       const uint64_t *args, size_t nargs) {
    if (nargs > 32 || (nargs > 0 && args == NULL)) return -1;
    uint64_t values[32];
    void *params[32];
    for (size_t i = 0; i < nargs; ++i) {
        values[i] = args[i];
        params[i] = &values[i];
    }
    return cuLaunchKernel((CUfunction)(uintptr_t)function, grid_x, grid_y, grid_z,
                          block_x, block_y, block_z, shared_bytes,
                          (CUstream)(uintptr_t)stream, nargs ? params : NULL, NULL);
}

int32_t k80_copy_htod_async_raw(uint64_t dst_dev, uint64_t src_host, size_t bytes, uint64_t stream) {
    if (src_host == 0) return -1;
    return cuMemcpyHtoDAsync_v2(dst_dev, (const void *)(uintptr_t)src_host, bytes,
                                (CUstream)(uintptr_t)stream);
}

int32_t k80_copy_dtoh_async_raw(uint64_t dst_host, uint64_t src_dev, size_t bytes, uint64_t stream) {
    if (dst_host == 0) return -1;
    return cuMemcpyDtoHAsync_v2((void *)(uintptr_t)dst_host, src_dev, bytes,
                                (CUstream)(uintptr_t)stream);
}

int32_t k80_memcpy_2d_async(uint32_t src_type, uint64_t src_host, uint64_t src_device, size_t src_pitch,
                            uint32_t dst_type, uint64_t dst_host, uint64_t dst_device, size_t dst_pitch,
                            size_t width, size_t height, uint64_t stream) {
    if ((src_type != 1 && src_type != 2) || (dst_type != 1 && dst_type != 2)) return -1;
    if (width == 0 || height == 0) return -1;
    if (src_type == 1 && src_host == 0) return -1;
    if (dst_type == 1 && dst_host == 0) return -1;
    CUDA_MEMCPY2D_v2 desc;
    memset(&desc, 0, sizeof desc);
    desc.srcMemoryType = (int32_t)src_type;
    desc.srcHost = (const void *)(uintptr_t)src_host;
    desc.srcDevice = src_device;
    desc.srcPitch = src_pitch;
    desc.dstMemoryType = (int32_t)dst_type;
    desc.dstHost = (void *)(uintptr_t)dst_host;
    desc.dstDevice = dst_device;
    desc.dstPitch = dst_pitch;
    desc.WidthInBytes = width;
    desc.Height = height;
    return cuMemcpy2DAsync_v2(&desc, (CUstream)(uintptr_t)stream);
}

// Validates that `path` is a regular file (<= 64 MiB) containing a complete 64-bit LE EM_CUDA ELF
// before allowing cuModuleLoad to touch it (prevents PTX JIT, truncated images, or FIFO hangs).
static uint64_t read_le(const uint8_t *b, size_t at, size_t width) {
    uint64_t v = 0;
    for (size_t i = 0; i < width; ++i) v |= ((uint64_t)b[at + i]) << (8 * i);
    return v;
}

static int fits_u64(size_t total, uint64_t at, uint64_t len) {
    return at <= total && len <= (uint64_t)total - at;
}

static int check_whole_elf(const uint8_t *img, size_t len) {
    if (len < 64 || read_le(img, 0, 4) != 0x464c457fU || img[4] != 2 || img[5] != 1) return 0;
    if (read_le(img, 18, 2) != EM_CUDA) return 0;
    uint64_t seg_at = read_le(img, 32, 8);
    uint64_t sec_at = read_le(img, 40, 8);
    uint64_t segs = read_le(img, 56, 2);
    uint64_t secs = read_le(img, 60, 2);
    uint64_t names = read_le(img, 62, 2);
    if (segs != 0 && read_le(img, 54, 2) != 56) return 0;
    if (read_le(img, 58, 2) != 64 || names >= secs) return 0;
    if (!fits_u64(len, seg_at, 56 * segs) || !fits_u64(len, sec_at, 64 * secs)) return 0;
    for (uint64_t i = 0; i < segs; ++i) {
        uint64_t row = seg_at + 56 * i;
        if (!fits_u64(len, read_le(img, row + 8, 8), read_le(img, row + 32, 8))) return 0;
    }
    uint64_t tab = sec_at + 64 * names;
    uint64_t txt = read_le(img, tab + 24, 8);
    uint64_t tsz = read_le(img, tab + 32, 8);
    if (read_le(img, tab + 4, 4) != SHT_STRTAB || tsz == 0 || !fits_u64(len, txt, tsz) || img[txt + tsz - 1] != 0)
        return 0;
    for (uint64_t i = 0; i < secs; ++i) {
        uint64_t row = sec_at + 64 * i;
        int absent = read_le(img, row + 4, 4) == SHT_NOBITS;
        if (!absent && !fits_u64(len, read_le(img, row + 24, 8), read_le(img, row + 32, 8))) return 0;
        if (read_le(img, row, 4) >= tsz) return 0;
    }
    return 1;
}

int32_t k80_validate_cubin_file(const char *path) {
    if (path == NULL || *path == '\0') return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 64 || st.st_size > 64 * 1024 * 1024) {
        close(fd);
        return -1;
    }
    size_t len = (size_t)st.st_size;
    uint8_t *buf = malloc(len);
    if (!buf) {
        close(fd);
        return -1;
    }
    size_t got = 0;
    while (got < len) {
        ssize_t n = read(fd, buf + got, len - got);
        if (n <= 0) {
            free(buf);
            close(fd);
            return -1;
        }
        got += (size_t)n;
    }
    close(fd);
    int ok = check_whole_elf(buf, len);
    free(buf);
    return ok ? 0 : -1;
}

// Bounds-checked by cuda.blood's Pinned wrapper before entry.
void k80_host_write(uint64_t dst_host, const uint8_t *src, size_t bytes) {
    if (bytes > 0) memcpy((void *)(uintptr_t)dst_host, src, bytes);
}

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "FITQ streams require little-endian words");
void k80_host_write_u32(uint64_t dst_host, const uint32_t *src, size_t count) {
    if (count > 0) memcpy((void *)(uintptr_t)dst_host, src, count * sizeof(*src));
}

void k80_host_read(uint8_t *dst, size_t bytes, uint64_t src_host) {
    if (bytes > 0) memcpy(dst, (const void *)(uintptr_t)src_host, bytes);
}

void k80_host_copy(uint64_t dst_host, uint64_t src_host, size_t bytes) {
    if (bytes > 0) memcpy((void *)(uintptr_t)dst_host, (const void *)(uintptr_t)src_host, bytes);
}

void k80_host_zero(uint64_t dst_host, size_t bytes) {
    if (bytes > 0) memset((void *)(uintptr_t)dst_host, 0, bytes);
}

void k80_host_fill_u32(uint64_t dst_host, uint32_t word, size_t words) {
    uint8_t *p = (uint8_t *)(uintptr_t)dst_host;
    for (size_t i = 0; i < words; ++i) memcpy(p + i * 4, &word, 4);
}

// Process-wide quarantine latch. Never reopens once latched.
static _Atomic int32_t latched;

void k80_quarantine(void) { atomic_store_explicit(&latched, 1, memory_order_release); }
int32_t k80_quarantined(void) { return atomic_load_explicit(&latched, memory_order_acquire); }

// The projection pacer measures sub-millisecond work. Lease stamps remain milliseconds.
uint64_t k80_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

uint64_t k80_monotonic_ms(void) {
    return k80_monotonic_ns() / UINT64_C(1000000);
}

// One short relative sleep. Interruption must not silently forgive unpaid rest.
int32_t k80_sleep_ns(uint32_t ns) {
    const struct timespec delay = { .tv_sec = 0, .tv_nsec = ns };
    return nanosleep(&delay, NULL);
}

// Shared-memory control page reader matching Frank's NANO_GUARD_FD contract:
// 4096-byte regular/memfd file; word 0 = pace (0..100), word 1 = lower 32 bits of monotonic ms.
// Loaded as one aligned 64-bit atomic acquire so a 64-bit writer cannot tear (old_pace, new_stamp).
_Static_assert(sizeof(_Atomic uint64_t) == 8 && _Alignof(_Atomic uint64_t) == 8, "64-bit atomic lease pair");

int32_t k80_lease_map_fd(int32_t fd, uint64_t *out_addr) {
    if (fd < 3 || out_addr == NULL) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != 4096) return -1;
    void *page = mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0);
    if (page == MAP_FAILED) return -1;
    *out_addr = (uint64_t)(uintptr_t)page;
    return 0;
}

int32_t k80_lease_read(uint64_t addr, uint32_t *out_pace, uint32_t *out_age_ms) {
    if (addr == 0 || (addr % 8) != 0 || out_pace == NULL || out_age_ms == NULL) return -1;
    const _Atomic uint64_t *pair_ptr = (const _Atomic uint64_t *)(uintptr_t)addr;
    uint64_t pair = atomic_load_explicit(pair_ptr, memory_order_acquire);
    uint32_t pace = (uint32_t)(pair & UINT64_C(0xffffffff));
    uint32_t stamp = (uint32_t)(pair >> 32);
    uint64_t now_ns = k80_monotonic_ns();
    if (!now_ns) return -1;
    uint32_t now_ms = (uint32_t)(now_ns / UINT64_C(1000000));
    *out_pace = pace;
    *out_age_ms = now_ms - stamp;
    return 0;
}

int32_t k80_lease_unmap(uint64_t addr) {
    if (addr == 0) return -1;
    return munmap((void *)(uintptr_t)addr, 4096) == 0 ? 0 : -1;
}
