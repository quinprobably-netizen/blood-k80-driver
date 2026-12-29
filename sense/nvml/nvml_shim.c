#define _POSIX_C_SOURCE 200809L
#include "nvml_abi.h"
#include <stdatomic.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

// Struct out-parameters. A driver that reports success without writing leaves the caller's
// starting values, which nvml.blood picks so that every limit check refuses them.
int32_t k80_nvml_memory_info(uint64_t device, uint64_t *total, uint64_t *free_bytes, uint64_t *used) {
    nvmlMemory_t memory = {*total, *free_bytes, *used};
    int32_t code = nvmlDeviceGetMemoryInfo((nvmlDevice_t)(uintptr_t)device, &memory);
    *total = memory.total;
    *free_bytes = memory.free;
    *used = memory.used;
    return code;
}

int32_t k80_nvml_utilization(uint64_t device, uint32_t *gpu, uint32_t *memory) {
    nvmlUtilization_t rates = {*gpu, *memory};
    int32_t code = nvmlDeviceGetUtilizationRates((nvmlDevice_t)(uintptr_t)device, &rates);
    *gpu = rates.gpu;
    *memory = rates.memory;
    return code;
}

// Compute processes of one die. `count` returns what the driver counted, also when that is more than
// `room` (NVML then answers INSUFFICIENT_SIZE and no row is copied).
enum { MAX_PROCESSES = 64 };

int32_t k80_nvml_compute_processes(uint64_t device, uint32_t *count, uint32_t *pids, size_t room) {
    nvmlProcessInfo_t rows[MAX_PROCESSES];
    if (count == NULL || pids == NULL || room == 0 || room > MAX_PROCESSES) return -1;
    memset(rows, 0, sizeof rows);
    unsigned int n = (unsigned int)room;
    int32_t code = nvmlDeviceGetComputeRunningProcesses_v2((nvmlDevice_t)(uintptr_t)device, &n, rows);
    *count = n;
    if (code == 0 && n > room) return -1;
    if (code == 0) {
        for (unsigned int i = 0; i < n; ++i) pids[i] = rows[i].pid;
    }
    return code;
}

// CLOCK_MONOTONIC, the clock behind Python's time.monotonic() and k80_monotonic_ms in cuda/launch.c.
uint64_t k80_nvml_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    if (ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1000000000L) return 0;
    uint64_t sec = (uint64_t)ts.tv_sec;
    uint64_t nsec = (uint64_t)ts.tv_nsec;
    if (sec > (UINT64_MAX - nsec) / UINT64_C(1000000000)) return 0;
    return sec * UINT64_C(1000000000) + nsec;
}

// The 4096-byte NANO_GUARD_FD page that cuda/launch.c reads.
//   offset 0   one aligned 64-bit word: (stamp_ms << 32) | pace
//   offset 64  double monotonic seconds, then char[56], NUL padded: the operation being entered
_Static_assert(sizeof(_Atomic uint64_t) == 8 && _Alignof(_Atomic uint64_t) == 8, "64-bit atomic lease pair");
_Static_assert(sizeof(double) == 8, "64-bit phase stamp");
enum { PAGE_BYTES = 4096, PHASE_AT = 64, TAG_AT = 72, TAG_BYTES = 56 };

int32_t k80_nvml_page_map(int32_t fd, uint64_t *address) {
    if (fd < 3 || address == NULL) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size != PAGE_BYTES) return -1;
    void *page = mmap(NULL, PAGE_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (page == MAP_FAILED) return -1;
    *address = (uint64_t)(uintptr_t)page;
    return 0;
}

// Renews the lease, only if the word is still `*held`, the one this process wrote last. Anybody may
// revoke by changing the 64-bit word (storing a fresh stamp with pace 0 — note that writing 0 over an
// already-zero pre-grant warmup word is a no-op unless the timestamp half changes), and a revoked lease
// stays revoked: the next renewal fails with 1.
int32_t k80_nvml_lease_renew(uint64_t address, uint64_t *held, uint32_t stamp_ms, uint32_t pace) {
    if (address == 0 || address % 8 != 0 || held == NULL || pace > 100) return -1;
    _Atomic uint64_t *word = (_Atomic uint64_t *)(uintptr_t)address;
    uint64_t next = ((uint64_t)stamp_ms << 32) | pace;
    uint64_t expected = *held;
    if (!atomic_compare_exchange_strong_explicit(word, &expected, next, memory_order_acq_rel, memory_order_acquire))
        return 1;
    *held = next;
    return 0;
}

int32_t k80_nvml_lease_revoke(uint64_t address, uint32_t stamp_ms) {
    if (address == 0 || address % 8 != 0) return -1;
    atomic_store_explicit((_Atomic uint64_t *)(uintptr_t)address, (uint64_t)stamp_ms << 32, memory_order_release);
    return 0;
}

// Written before each operation that could hang, so whoever finds a stale lease can name the call.
int32_t k80_nvml_phase(uint64_t address, const uint8_t *tag, size_t length) {
    if (address == 0 || address % 8 != 0 || (length > 0 && tag == NULL)) return -1;
    char text[TAG_BYTES] = {0};
    if (length > TAG_BYTES - 1) length = TAG_BYTES - 1;
    if (length > 0) memcpy(text, tag, length);
    double seconds = (double)k80_nvml_monotonic_ns() * 1e-9;
    uint64_t bits;
    memcpy(&bits, &seconds, sizeof bits);
    uint8_t *page = (uint8_t *)(uintptr_t)address;
    memcpy(page + TAG_AT, text, sizeof text);
    atomic_store_explicit((_Atomic uint64_t *)(void *)(page + PHASE_AT), bits, memory_order_release);
    return 0;
}
