// The fake libcuda of ../../fake, with three changes for check.py. Never install it.
//
//   - A launch runs the machine code of the loaded image. It goes to the interpreter behind QEPLER_FD, with its shape, the
//     parameter bytes as the image lays them out, and the whole bank of the die. The bank that comes back replaces it.
//   - Each cuCtxSetCurrent waits for an answer from there, so that a lease can end while it runs.
//   - Time stands still but for sleeps, and QEPLER_LAUNCH_NS for each launch. This needs the library in LD_PRELOAD.
#define cuLaunchKernel reference_launch
#define cuCtxSetCurrent reference_set_current
#include "../../fake/fake_cuda.c"
#undef cuLaunchKernel
#undef cuCtxSetCurrent
#include <errno.h>
#include <time.h>

CUresult cuLaunchKernel(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void **, void **);
CUresult cuCtxSetCurrent(CUcontext);

enum { LAUNCH = 1, SWITCH = 2 };

struct message {
    uint32_t kind, die, grid[3], block[3], shared, zero;
    char name[32];
    // Eight pointers and two 32-bit numbers, from c[0x0][0x140] on.
    unsigned char params[0x48];
    uint64_t base, bytes;
};
_Static_assert(sizeof(struct message) == 160, "check.py reads this layout");

static uint64_t now_ns = UINT64_C(5000000000);

static void all(int writes, void *data, size_t bytes) {
    static int fd = -1;
    if (fd < 0) {
        const char *text = getenv("QEPLER_FD");
        if (!text) _exit(96);
        fd = atoi(text);
    }
    for (size_t done = 0; done < bytes;) {
        ssize_t n = writes ? write(fd, (char *)data + done, bytes - done) : read(fd, (char *)data + done, bytes - done);
        if (n <= 0) _exit(95);
        done += n;
    }
}

static int32_t ask(struct message *m, void *bank) {
    int32_t code;
    all(1, m, sizeof *m);
    if (m->bytes) all(1, bank, m->bytes);
    all(0, &code, sizeof code);
    if (!code && m->bytes) all(0, bank, m->bytes);
    return code;
}

CUresult cuCtxSetCurrent(CUcontext context) {
    CUresult code = reference_set_current(context);
    struct message m = { .kind = SWITCH, .die = current_ctx };
    ask(&m, NULL);
    return code;
}

CUresult cuLaunchKernel(CUfunction function, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                        unsigned block_x, unsigned block_y, unsigned block_z,
                        unsigned shared_bytes, CUstream stream, void **params, void **extra) {
    struct fn_slot *f = ready && current_ctx >= 0 && ctxs[current_ctx].live ? find_func(&ctxs[current_ctx], function) : NULL;
    CALL("cuLaunchKernel die=%d func=%s grid=%u,%u,%u block=%u,%u,%u shared=%u", current_ctx, f ? f->name : "?",
         grid_x, grid_y, grid_z, block_x, block_y, block_z, shared_bytes);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    struct stream_slot *s = find_stream(c, stream);
    NEED(f && s, INVALID_HANDLE);
    NEED(params && !extra && grid_x && grid_y && grid_z && block_x && block_y && block_z, INVALID_VALUE);
    NEED((uint64_t)block_x * block_y * block_z <= (unsigned)f->max_threads, INVALID_VALUE);
    s->issued_seq += 1;

    struct message m = { .kind = LAUNCH, .die = current_ctx, .grid = {grid_x, grid_y, grid_z},
                         .block = {block_x, block_y, block_z}, .shared = shared_bytes };
    NEED(strlen(f->name) < sizeof m.name, INVALID_VALUE);
    strcpy(m.name, f->name);
    for (int k = 0; k < 10; ++k) {
        NEED(params[k], INVALID_VALUE);
        memcpy(m.params + (k < 8 ? 8 * k : 0x20 + 4 * k), params[k], k < 8 ? 8 : 4);
    }
    int banks = 0;
    struct dev_slot *bank = NULL;
    for (int i = 0; i < MAX_SLOTS; ++i) if (c->mem[i].live) { bank = &c->mem[i]; ++banks; }
    NEED(banks == 1, INVALID_VALUE);
    m.base = bank->base;
    m.bytes = bank->bytes;
    const char *took = getenv("QEPLER_LAUNCH_NS");
    if (took) now_ns += strtoull(took, NULL, 10);
    return end(ask(&m, bank->host));
}

int clock_gettime(clockid_t id, struct timespec *ts) {
    if (id != CLOCK_MONOTONIC) return syscall(SYS_clock_gettime, id, ts);
    ts->tv_sec = now_ns / 1000000000;
    ts->tv_nsec = now_ns % 1000000000;
    return 0;
}

int nanosleep(const struct timespec *wanted, struct timespec *left) {
    (void)left;
    if (wanted->tv_sec || wanted->tv_nsec <= 0) _exit(94);
    say("sleep_ns %ld", wanted->tv_nsec);
    now_ns += wanted->tv_nsec;
    return 0;
}
