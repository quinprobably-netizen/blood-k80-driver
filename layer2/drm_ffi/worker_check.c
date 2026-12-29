/* drm_worker.c alone, without Blood, so that Clang's sanitizers can watch both threads. check.py builds it twice, for data races
 * and for memory, and runs these modes:
 *   clock, rollback   a failed or regressing deadline clock prevents close and quarantines both files
 *   clean       normal ops with pointers/arrays, unmap, close, and fake_drm_pull() SIGBUS->EFAULT (runs with detect_leaks=1)
 *   hang        DO_AND_HANG (-2) + concurrent caller thread racing on callers/quarantine
 *   hang-before HANG (-1) on VM_BIND with pointers/arrays, then fake_drm_release() + fake_drm_count(GPU_MAPS)
 * Exit status 0 if every step went as it should. */
#include <drm/drm.h>
#include <drm/nouveau_drm.h>
#include <errno.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int64_t k80_drm_open(const uint8_t *path, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_ioctl(uint64_t file, uint32_t request, uint8_t *record, size_t record_bytes, const uint32_t *pointers,
                      size_t pointer_words, const uint8_t *arrays, size_t arrays_bytes, uint32_t timeout_ms);
int64_t k80_drm_store(uint64_t file, uint64_t window, uint64_t size, uint64_t from, const uint8_t *data, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_load(uint64_t file, uint64_t window, uint64_t size, uint64_t from, uint8_t *data, size_t bytes, uint32_t timeout_ms);
int64_t k80_drm_unmap(uint64_t file, uint64_t window, uint32_t timeout_ms);
int64_t k80_drm_close(uint64_t file, uint32_t timeout_ms);
int32_t k80_drm_quarantined(void);
void fake_drm_fault(uint64_t at, int32_t how);
void fake_drm_release(void);
void fake_drm_pull(void);
uint64_t fake_drm_count(int32_t what);

#define SILENT INT64_C(-1000000)
#define MUST(x) do { if (!(x)) { fprintf(stderr, "worker_check.c:%d: %s\n", __LINE__, #x); return 1; } } while (0)

static const char *PATH = "/fake/nouveau";

#include <time.h>

static int64_t new_buffer(uint64_t file, struct drm_nouveau_gem_new *gem) {
    memset(gem, 0, sizeof *gem);
    gem->info.domain = NOUVEAU_GEM_DOMAIN_GART | NOUVEAU_GEM_DOMAIN_MAPPABLE | NOUVEAU_GEM_DOMAIN_COHERENT;
    gem->info.size = 4096;
    return k80_drm_ioctl(file, (uint32_t)DRM_IOCTL_NOUVEAU_GEM_NEW, (uint8_t *)gem, sizeof *gem, NULL, 0, NULL, 0, 2000);
}

static int64_t vm_init(uint64_t file) {
    struct drm_nouveau_vm_init vm = {.kernel_managed_addr = UINT64_C(0xf000000000), .kernel_managed_size = UINT64_C(0x1000000000)};
    return k80_drm_ioctl(file, (uint32_t)DRM_IOCTL_NOUVEAU_VM_INIT, (uint8_t *)&vm, sizeof vm, NULL, 0, NULL, 0, 2000);
}

static int64_t vm_bind_op(uint64_t file, uint32_t op, uint32_t handle, uint64_t addr, uint32_t timeout_ms) {
    struct drm_nouveau_vm_bind bind = {.op_count = 1};
    struct drm_nouveau_vm_bind_op item = {.op = op, .handle = handle, .addr = addr, .range = 4096};
    uint32_t pointers[2] = {(uint32_t)offsetof(struct drm_nouveau_vm_bind, op_ptr), 0};
    return k80_drm_ioctl(file, (uint32_t)DRM_IOCTL_NOUVEAU_VM_BIND, (uint8_t *)&bind, sizeof bind,
                         pointers, 2, (const uint8_t *)&item, sizeof item, timeout_ms);
}

static int64_t gem_close(uint64_t file, uint32_t handle) {
    struct drm_gem_close close_req = {.handle = handle};
    return k80_drm_ioctl(file, (uint32_t)DRM_IOCTL_GEM_CLOSE, (uint8_t *)&close_req, sizeof close_req, NULL, 0, NULL, 0, 2000);
}

static int run_clean(void) {
    struct drm_nouveau_gem_new gem;
    uint8_t bytes[64], back[64];
    int64_t f1 = k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000);
    MUST(f1 == 1 && vm_init(1) == 0);
    for (int i = 0; i < 64; i++) {
        MUST(new_buffer(1, &gem) == 0);
        uint64_t addr = UINT64_C(0x1000000) + (uint64_t)i * 0x20000;
        MUST(vm_bind_op(1, DRM_NOUVEAU_VM_BIND_OP_MAP, gem.info.handle, addr, 2000) == 0);
        memset(bytes, i, sizeof bytes);
        MUST(k80_drm_store(1, gem.info.map_handle, 4096, 100, bytes, sizeof bytes, 2000) == 0);
        MUST(k80_drm_load(1, gem.info.map_handle, 4096, 100, back, sizeof back, 2000) == 0 && memcmp(bytes, back, sizeof back) == 0);
        MUST(vm_bind_op(1, DRM_NOUVEAU_VM_BIND_OP_UNMAP, 0, addr, 2000) == 0);
        MUST(k80_drm_unmap(1, gem.info.map_handle, 2000) == 0);
        MUST(gem_close(1, gem.info.handle) == 0);
    }
    /* Exercise SIGBUS -> EFAULT path via fake_drm_pull() under ASan/UBSan/TSan. */
    MUST(new_buffer(1, &gem) == 0);
    memset(bytes, 0x42, sizeof bytes);
    MUST(k80_drm_store(1, gem.info.map_handle, 4096, 0, bytes, sizeof bytes, 2000) == 0);
    fake_drm_pull();
    MUST(k80_drm_load(1, gem.info.map_handle, 4096, 0, back, sizeof back, 2000) == -EFAULT);
    MUST(k80_drm_store(1, gem.info.map_handle, 4096, 0, bytes, sizeof bytes, 2000) == -EFAULT);
    MUST(k80_drm_close(1, 2000) == 0);
    MUST(k80_drm_quarantined() == 0 && fake_drm_count(2) == 0 && fake_drm_count(3) == 0 && fake_drm_count(7) == 0);

    /* Partial close: failed munmap on one mapping still unmaps the other and closes the fd one-shot. */
    struct drm_nouveau_gem_new g1, g2;
    int64_t f2 = k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000);
    MUST(f2 == 2 && vm_init(2) == 0 && new_buffer(2, &g1) == 0 && new_buffer(2, &g2) == 0);
    MUST(k80_drm_store(2, g1.info.map_handle, 4096, 0, bytes, sizeof bytes, 2000) == 0);
    MUST(k80_drm_store(2, g2.info.map_handle, 4096, 0, bytes, sizeof bytes, 2000) == 0);
    fake_drm_fault(0, ENOMEM);
    MUST(k80_drm_close(2, 2000) == -ENOMEM);
    MUST(fake_drm_count(7) == 0 && fake_drm_count(3) == 1 && fake_drm_count(2) == 0 && k80_drm_quarantined() == 0);
    uint64_t calls = fake_drm_count(0);
    MUST(k80_drm_close(2, 2000) == -EBADF && k80_drm_unmap(2, g1.info.map_handle, 2000) == -EBADF);
    MUST(k80_drm_load(2, g2.info.map_handle, 4096, 0, back, sizeof back, 2000) == -EBADF && fake_drm_count(0) == calls);

    /* Refused close(2): unmaps cleanly, retires fd one-shot, never retries close(2). */
    int64_t f3 = k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000);
    MUST(f3 == 3 && vm_init(3) == 0 && new_buffer(3, &g1) == 0);
    MUST(k80_drm_store(3, g1.info.map_handle, 4096, 0, bytes, sizeof bytes, 2000) == 0);
    fake_drm_fault(1, EIO);
    MUST(k80_drm_close(3, 2000) == -EIO);
    MUST(fake_drm_count(7) == 0 && fake_drm_count(3) == 1 && fake_drm_count(2) == 0 && k80_drm_quarantined() == 0);
    calls = fake_drm_count(0);
    MUST(k80_drm_close(3, 2000) == -EBADF && fake_drm_count(0) == calls);
    return 0;
}

struct peer_arg {
    uint64_t after_calls;
    int64_t result;
};

static void *contender(void *arg) {
    struct peer_arg *p = arg;
    struct timespec ms = {.tv_nsec = 1000000};
    while (fake_drm_count(0) <= p->after_calls && !k80_drm_quarantined()) nanosleep(&ms, NULL);
    p->result = k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000);
    return NULL;
}

static int run_hang(void) {
    struct drm_nouveau_gem_new gem, before;
    uint8_t bytes[64], back[64];
    MUST(k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000) == 1 && vm_init(1) == 0);
    for (int i = 0; i < 100; i++) {
        MUST(new_buffer(1, &gem) == 0);
        memset(bytes, i, sizeof bytes);
        MUST(k80_drm_store(1, gem.info.map_handle, 4096, 100, bytes, sizeof bytes, 2000) == 0);
        MUST(k80_drm_load(1, gem.info.map_handle, 4096, 100, back, sizeof back, 2000) == 0 && memcmp(bytes, back, sizeof back) == 0);
    }
    /* The fake fills in the answer and then hangs, while a second caller thread contends on callers/quarantine. */
    struct peer_arg peer_state = {.after_calls = fake_drm_count(0), .result = 0};
    fake_drm_fault(0, -2);
    pthread_t peer;
    MUST(pthread_create(&peer, NULL, contender, &peer_state) == 0);
    MUST(new_buffer(1, &gem) == SILENT && k80_drm_quarantined() == 1);
    MUST(pthread_join(peer, NULL) == 0 && peer_state.result == SILENT);
    memcpy(&before, &gem, sizeof before);
    uint64_t calls = fake_drm_count(0);
    MUST(k80_drm_close(1, 2000) == SILENT && k80_drm_load(1, 0x100000, 4096, 0, back, 1, 2000) == SILENT);
    fake_drm_release();
    MUST(memcmp(&before, &gem, sizeof before) == 0 && fake_drm_count(0) == calls && fake_drm_count(1) == 0);
    MUST(k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000) == SILENT && fake_drm_count(0) == calls);
    return 0;
}

static int run_hang_before(void) {
    struct drm_nouveau_gem_new gem;
    MUST(k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000) == 1 && vm_init(1) == 0);
    MUST(new_buffer(1, &gem) == 0);
    /* HANG (-1) before VM_BIND executes: exercises pointers/arrays across timeout and synchronized fake_drm_release(). */
    fake_drm_fault(0, -1);
    MUST(vm_bind_op(1, DRM_NOUVEAU_VM_BIND_OP_MAP, gem.info.handle, UINT64_C(0x7800000000), 300) == SILENT);
    MUST(k80_drm_quarantined() == 1 && fake_drm_count(5) == 0);
    uint64_t calls = fake_drm_count(0);
    fake_drm_release();
    MUST(fake_drm_count(5) == 1 && fake_drm_count(0) == calls && fake_drm_count(1) == 0);
    return 0;
}

/* Only the sanitizer harness links with --wrap=clock_gettime. Other clocks
 * and all calls outside the fault window use the real implementation. */
static _Thread_local int clock_fault;
int __real_clock_gettime(clockid_t id, struct timespec *ts);
int __wrap_clock_gettime(clockid_t id, struct timespec *ts) {
    if (!clock_fault || id != CLOCK_MONOTONIC) return __real_clock_gettime(id, ts);
    if (clock_fault == 1) {
        *ts = (struct timespec){.tv_sec = 2000000000};
        errno = EIO;
        return -1;
    }
    *ts = (struct timespec){.tv_sec = 1};
    return 0;
}

static int run_clock(int fault) {
    MUST(k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000) == 1);
    MUST(k80_drm_open((const uint8_t *)PATH, strlen(PATH), 2000) == 2);
    uint64_t calls = fake_drm_count(0);
    clock_fault = fault;
    int64_t result = k80_drm_close(1, 2000);
    clock_fault = 0;
    MUST(result == SILENT && k80_drm_quarantined());
    MUST(k80_drm_close(2, 2000) == SILENT && k80_drm_close(1, 2000) == SILENT);
    MUST(fake_drm_count(0) == calls && fake_drm_count(7) == 2);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "hang";
    if (strcmp(mode, "clock") == 0) return run_clock(1);
    if (strcmp(mode, "rollback") == 0) return run_clock(2);
    if (strcmp(mode, "clean") == 0) return run_clean();
    if (strcmp(mode, "hang-before") == 0) return run_hang_before();
    return run_hang();
}
