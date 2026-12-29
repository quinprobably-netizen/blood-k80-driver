// Stand-in libcuda.so.1 for offline dual-die K80 tests (31 Driver API symbols). Never install it.
//
// Models two GK210 dies (PCI bus 03 and 04, CC 3.7), per-context modules/functions/streams/events/
// VRAM banks (via mmap so 289 MiB lm_head banks work fast), page-locked host buffers, 1D/2D async
// copies, inter-stream event waits, pointwise + FITQ2 + fork/join kernels, and fault injection.
//
// Real-R470 hazard policing built into the fake:
//   - Validates every async host pointer lies inside a live cuMemAllocHost_v2 slab.
//   - Records a hash of every async HtoD pinned source region and verifies at cuEventQuery -> OK
//     that the CPU did not overwrite the pinned buffer while DMA was still pending on the stream.
//   - Rejects cuMemcpyHtoD_v2 (legacy default stream) if any non-blocking stream has pending async work.
//   - Rejects cuEventRecord on an event that is still pending (catches event-handle aliasing).
//   - Rejects cuStreamDestroy_v2 / cuMemFree_v2 / cuMemFreeHost while async work is pending on the die.
//
//   FAKE_CUDA_LOG         file to append call transcripts to
//   FAKE_CUDA_FAULT       "K MODE CODE;..." (refuse, late, hollow, hang)
//   FAKE_CUDA_OP          pointwise op override (signed-mul, signed-add, unsigned-mul, unsigned-add)
//   FAKE_CUDA_PENDING     number of CUDA_ERROR_NOT_READY (600) replies before an event completes
//   FAKE_CUDA_SLOW_SWITCH delay the first switch back to die 1 by 10 ms on the test clock
//   FAKE_CUDA_VRAM_MB     override per-die VRAM size in MiB (default 11441 MiB = real K80 die)
//   FAKE_CUDA_MAX_THREADS override cuFuncGetAttribute MAX_THREADS_PER_BLOCK (default 1024)
//   FAKE_CUDA_SKIP_ROW    leave one FITQ2 output row untouched (to test UNWRITTEN NaN detection)
//
// Built with -DK80_BLOOD_CUBIN=<sha256> and sm37_cpu.c it also runs the kernels of the Blood image with that digest, from the
// bytes that were loaded. See qepler/emulate/README.md. For those launches only:
//   FAKE_CUDA_FLIP        "N WORD BIT", flip one bit of the output of Blood launch N, counted from 1 over both dies
//   FAKE_CUDA_FLIP_BIT    "1", flip bit 0 of y[0] of the first fitq_project_fq1p5
#define _GNU_SOURCE
#include "../cuda/cu_abi.h"
#include <elf.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#ifdef K80_BLOOD_CUBIN
#include "sm37_cpu.h"
#endif

static pid_t owner_thread(void) { return (pid_t)syscall(SYS_gettid); }

enum {
    OK = 0,
    INVALID_VALUE = 1,
    OUT_OF_MEMORY = 2,
    NOT_INITIALIZED = 3,
    INVALID_DEVICE = 101,
    INVALID_IMAGE = 200,
    INVALID_CONTEXT = 201,
    INVALID_HANDLE = 400,
    NOT_FOUND = 500,
    NOT_READY = 600,
    ILLEGAL_ADDRESS = 700,
    LAUNCH_FAILED = 719,
};

#define FIRST_DEVICE 100
#define MAX_MODS 4
#define MAX_FUNCS 32
#define MAX_SLOTS 16
#define MAX_HOST_SLOTS 16
#define MAX_STREAMS 12  // main, side and up to ten Qepler expert streams per die
#define MAX_EVENTS 16
#define MAX_PINNED_WATCH 16

static const uint64_t CTX_HANDLE[2] = { UINT64_C(0xc0a7e87000000001), UINT64_C(0xc0a7e87000000002) };
static const uint64_t DIE_ADDR_BASE[2] = { UINT64_C(0x0000700500000100), UINT64_C(0x0000710500000100) };
static const uint64_t ADDR_STRIDE = UINT64_C(0x0000000100010000);
static const uint64_t TILE_WORDS[9] = { 12, 14, 16, 20, 32, 36, 40, 44, 48 };

enum mode { REFUSE, LATE, HOLLOW, HANG, MODES };
static struct fault { int at, code; enum mode mode; } faults[32], *faulting;
static int log_fd = -1, calls, planned;
static int ready, current_ctx = -1;
static int known_dev[2];
static uint64_t next_handle_seq = 1;
static int env_pending_polls = 0;
static int env_max_threads = 1024;
static int env_skip_row = -1;
static size_t env_vram_bytes = (size_t)11441 * 1024 * 1024;

struct mod_slot {
    int live;
    uint64_t handle;
    int entry_count;
    char entries[32][128];
#ifdef K80_BLOOD_CUBIN
    enum { OTHER, BLOOD, BLOOD_PAIRED, BLOOD_COMPAT, BLOOD_COMPAT_PAIRED, REVIEWED } kind;
#endif
};

struct fn_slot {
    int live;
    uint64_t handle;
    uint64_t mod_handle;
    char name[128];
    int max_threads;
};

struct dev_slot {
    int live;
    uint64_t base;
    size_t bytes;
    unsigned char *host;
};

struct pinned_watch {
    int active;
    uint64_t seq;
    const unsigned char *ptr;
    size_t bytes;
    uint64_t hash;
};

struct stream_slot {
    int live;
    uint64_t handle;
    unsigned flags;
    uint64_t issued_seq;
    uint64_t drained_seq;
    uint64_t waited_event;
    uint64_t waited_stream_handle;
    uint64_t waited_stream_seq;
    struct pinned_watch watches[MAX_PINNED_WATCH];
};

struct event_slot {
    int live;
    uint64_t handle;
    unsigned flags;
    int recorded;
    uint64_t recorded_stream;
    uint64_t recorded_seq;
    int remaining_polls;
};

struct die_ctx {
    int live;
    pid_t thread;
    uint64_t next_addr;
    size_t allocated_bytes;
    struct mod_slot mods[MAX_MODS];
    struct fn_slot funcs[MAX_FUNCS];
    struct dev_slot mem[MAX_SLOTS];
    struct stream_slot streams[MAX_STREAMS];
    struct event_slot events[MAX_EVENTS];
    int pw_pending;
    CUstream pw_stream;
    uint64_t pw_seq;
    int pw_op;
    struct { uint64_t q, x, out; float scale; unsigned n; } pw_job;
    int side_ran;
};

static struct die_ctx ctxs[2];

struct host_slot {
    int live;
    void *ptr;
    size_t bytes;
    int ctx_idx;
};
static struct host_slot host_slots[MAX_HOST_SLOTS];

static void say(const char *format, ...) {
    char line[512];
    va_list args;
    va_start(args, format);
    int n = vsnprintf(line, sizeof line - 1, format, args);
    va_end(args);
    if (n > (int)sizeof line - 2) n = sizeof line - 2;
    line[n++] = '\n';
    if (log_fd >= 0 && write(log_fd, line, n) != n) _exit(99);
}

static void malformed_in(const char *variable) {
    dprintf(2, "fake libcuda: malformed %s\n", variable);
    _exit(98);
}
static void malformed(void) { malformed_in("FAKE_CUDA_FAULT"); }

static int number(const char **text) {
    const char *at = *text;
    int value = 0;
    while (*at >= '0' && *at <= '9') {
        if (at - *text == 9 || (at > *text && !value)) malformed();
        value = 10 * value + (*at++ - '0');
    }
    if (at == *text) malformed();
    *text = at;
    return value;
}

static void plan_faults(const char *text) {
    static const char *modes[MODES] = {"refuse ", "late ", "hollow ", "hang "};
    for (;;) {
        if (planned == (int)(sizeof faults / sizeof *faults)) malformed();
        struct fault *next = &faults[planned];
        next->at = number(&text);
        for (int i = 0; i < planned; ++i) if (faults[i].at == next->at) malformed();
        if (!next->at || *text++ != ' ') malformed();
        int mode = 0;
        while (mode < MODES && strncmp(text, modes[mode], strlen(modes[mode]))) ++mode;
        if (mode == MODES) malformed();
        text += strlen(modes[mode]);
        next->mode = mode;
        int sign = *text == '-' ? -1 : 1;
        text += sign < 0;
        next->code = sign * number(&text);
        if ((mode == REFUSE || mode == LATE) ? !next->code : next->code || sign < 0) malformed();
        ++planned;
        if (!*text) return;
        if (*text++ != ';') malformed();
    }
}

#ifdef K80_BLOOD_CUBIN
// One bit of one output. `launch` 0 stands for the first fitq_project_fq1p5.
static struct { int wanted, done; unsigned launch, word, bit; } flip;
static unsigned blood_launches;

static void plan_flip(const char *exact, const char *first) {
    if (first && *first) {
        if (strcmp(first, "1") || (exact && *exact)) malformed_in("FAKE_CUDA_FLIP_BIT");
        flip.wanted = 1;
        return;
    }
    if (!exact || !*exact) return;
    char more;
    if (strspn(exact, "0123456789 ") != strlen(exact) || strlen(exact) > 24 ||
        sscanf(exact, "%9u %9u %2u%c", &flip.launch, &flip.word, &flip.bit, &more) != 3 || !flip.launch || flip.bit > 31)
        malformed_in("FAKE_CUDA_FLIP");
    flip.wanted = 1;
}
#endif

__attribute__((constructor)) static void loaded(void) {
    const char *path = getenv("FAKE_CUDA_LOG");
    const char *plan = getenv("FAKE_CUDA_FAULT");
    const char *pend = getenv("FAKE_CUDA_PENDING");
    const char *vram = getenv("FAKE_CUDA_VRAM_MB");
    const char *maxt = getenv("FAKE_CUDA_MAX_THREADS");
    const char *skip = getenv("FAKE_CUDA_SKIP_ROW");
    if (path) log_fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
    if (plan) plan_faults(plan);
    if (pend && *pend) env_pending_polls = atoi(pend);
    if (vram && *vram) env_vram_bytes = (size_t)strtoull(vram, NULL, 10) * 1024 * 1024;
    if (maxt && *maxt) env_max_threads = atoi(maxt);
    if (skip && *skip) env_skip_row = atoi(skip);
#ifdef K80_BLOOD_CUBIN
    plan_flip(getenv("FAKE_CUDA_FLIP"), getenv("FAKE_CUDA_FLIP_BIT"));
#endif
    say("loaded");
}

__attribute__((destructor)) static void unloaded(void) {
    int n_ctx = 0, n_mod = 0, n_mem = 0, n_host = 0, n_stream = 0, n_event = 0;
    for (int d = 0; d < 2; ++d) {
        if (ctxs[d].live) ++n_ctx;
        for (int i = 0; i < MAX_MODS; ++i) n_mod += ctxs[d].mods[i].live;
        for (int i = 0; i < MAX_SLOTS; ++i) n_mem += ctxs[d].mem[i].live;
        for (int i = 0; i < MAX_STREAMS; ++i) n_stream += ctxs[d].streams[i].live;
        for (int i = 0; i < MAX_EVENTS; ++i) n_event += ctxs[d].events[i].live;
    }
    for (int i = 0; i < MAX_HOST_SLOTS; ++i) n_host += host_slots[i].live;
#ifdef K80_BLOOD_CUBIN
    if (flip.wanted && !flip.done) say("the flip that was asked for never happened, after %u launches", blood_launches);
#endif
    say("exit calls=%d context=%d module=%d memory=%d host_memory=%d streams=%d events=%d",
        calls, n_ctx, n_mod, n_mem, n_host, n_stream, n_event);
}

int32_t k80_fake_driver(void) { return 1; }

static int begin(void) {
    ++calls;
    faulting = 0;
    for (int i = 0; i < planned; ++i) if (faults[i].at == calls) faulting = &faults[i];
    while (faulting && faulting->mode == HANG) pause();
    return faulting && faulting->mode != LATE;
}

static CUresult end(CUresult code) {
    if (faulting) code = faulting->code;
    say("  = %d", code);
    return code;
}

#define CALL(...) do { say(__VA_ARGS__); if (begin()) return end(OK); } while (0)
#define NEED(condition, code) do { if (!(condition)) return end(code); } while (0)
#define NEED_CONTEXT do { \
    NEED(ready, NOT_INITIALIZED); \
    NEED(current_ctx >= 0 && current_ctx < 2 && ctxs[current_ctx].live && \
         ctxs[current_ctx].thread == owner_thread(), INVALID_CONTEXT); \
} while (0)

static int dev_index(CUdevice dev) {
    if (dev == FIRST_DEVICE && known_dev[0]) return 0;
    if (dev == FIRST_DEVICE + 1 && known_dev[1]) return 1;
    return -1;
}

static const char *shown_dev(CUdevice dev) {
    static char text[16];
    int idx = dev_index(dev);
    if (idx >= 0) snprintf(text, sizeof text, "%d", idx);
    else snprintf(text, sizeof text, "?%d", dev);
    return text;
}

static unsigned char *resolve_dev(struct die_ctx *c, uint64_t address, uint64_t bytes) {
    for (int i = 0; i < MAX_SLOTS; ++i) {
        if (c->mem[i].live && address >= c->mem[i].base &&
            address - c->mem[i].base <= c->mem[i].bytes &&
            bytes <= c->mem[i].bytes - (address - c->mem[i].base)) {
            return c->mem[i].host + (address - c->mem[i].base);
        }
    }
    return NULL;
}

// Verifies that [ptr, ptr+bytes) lies wholly inside a live cuMemAllocHost_v2 slab.
static int is_pinned_range(const void *ptr, size_t bytes) {
    if (!ptr) return 0;
    uintptr_t a = (uintptr_t)ptr;
    for (int i = 0; i < MAX_HOST_SLOTS; ++i) {
        if (!host_slots[i].live) continue;
        uintptr_t base = (uintptr_t)host_slots[i].ptr;
        if (a >= base && a - base <= host_slots[i].bytes && bytes <= host_slots[i].bytes - (a - base))
            return 1;
    }
    return 0;
}

static uint64_t sample_hash(const unsigned char *p, size_t n) {
    uint64_t h = UINT64_C(14695981039346656037);
    if (n <= 4096) {
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    } else {
        // Hash first 2 KiB, middle 2 KiB, and last 2 KiB so even 8 MiB chunks hash in microseconds.
        size_t offs[3] = { 0, (n - 2048) / 2, n - 2048 };
        for (int k = 0; k < 3; ++k) {
            for (size_t i = 0; i < 2048; ++i) {
                h ^= p[offs[k] + i];
                h *= UINT64_C(1099511628211);
            }
        }
    }
    return h;
}

static int watch_pinned_source(struct stream_slot *s, const unsigned char *ptr, size_t bytes) {
    if (!s || bytes == 0) return 1;
    uint64_t h = sample_hash(ptr, bytes);
    for (int i = 0; i < MAX_PINNED_WATCH; ++i) {
        if (!s->watches[i].active) {
            s->watches[i].active = 1;
            s->watches[i].seq = s->issued_seq;
            s->watches[i].ptr = ptr;
            s->watches[i].bytes = bytes;
            s->watches[i].hash = h;
            return 1;
        }
    }
    return 0;
}

// Verifies no active pinned source buffer on `s` was overwritten before `drain_seq`.
static int verify_and_drain_stream(struct die_ctx *c, struct stream_slot *s, uint64_t drain_seq) {
    if (!s) return 1;
    for (int i = 0; i < MAX_PINNED_WATCH; ++i) {
        if (s->watches[i].active && s->watches[i].seq <= drain_seq) {
            uint64_t now_h = sample_hash(s->watches[i].ptr, s->watches[i].bytes);
            if (now_h != s->watches[i].hash) return 0;  // CPU overwrote pinned DMA source while pending!
            s->watches[i].active = 0;
        }
    }
    if (drain_seq > s->drained_seq) s->drained_seq = drain_seq;
    // Stream FIFO order: any earlier event recorded on `s` at or before `drain_seq` is now complete.
    for (int i = 0; i < MAX_EVENTS; ++i) {
        if (c->events[i].live && c->events[i].recorded &&
            c->events[i].recorded_stream == s->handle && c->events[i].recorded_seq <= s->drained_seq) {
            c->events[i].remaining_polls = 0;
        }
    }
    // Transitive inter-stream wait: if `s` waited on an event recorded on another stream, that stream drained too.
    if (s->waited_stream_handle != 0) {
        for (int i = 0; i < MAX_STREAMS; ++i) {
            if (c->streams[i].live && c->streams[i].handle == s->waited_stream_handle) {
                uint64_t wseq = s->waited_stream_seq;
                s->waited_stream_handle = 0;
                s->waited_stream_seq = 0;
                if (!verify_and_drain_stream(c, &c->streams[i], wseq)) return 0;
                break;
            }
        }
    }
    return 1;
}

static int has_pending_nonblocking(struct die_ctx *c) {
    for (int i = 0; i < MAX_STREAMS; ++i) {
        if (c->streams[i].live && (c->streams[i].flags & 1u) &&
            c->streams[i].issued_seq > c->streams[i].drained_seq) {
            return 1;
        }
    }
    return 0;
}

static int has_pending_any_stream(struct die_ctx *c) {
    for (int i = 0; i < MAX_STREAMS; ++i) {
        if (c->streams[i].live && c->streams[i].issued_seq > c->streams[i].drained_seq) return 1;
    }
    return 0;
}

static struct stream_slot *find_stream(struct die_ctx *c, CUstream s) {
    uint64_t h = (uint64_t)(uintptr_t)s;
    for (int i = 0; i < MAX_STREAMS; ++i)
        if (c->streams[i].live && c->streams[i].handle == h) return &c->streams[i];
    return NULL;
}

static struct event_slot *find_event(struct die_ctx *c, CUevent e) {
    uint64_t h = (uint64_t)(uintptr_t)e;
    for (int i = 0; i < MAX_EVENTS; ++i)
        if (c->events[i].live && c->events[i].handle == h) return &c->events[i];
    return NULL;
}

static struct fn_slot *find_func(struct die_ctx *c, CUfunction f) {
    uint64_t h = (uint64_t)(uintptr_t)f;
    for (int i = 0; i < MAX_FUNCS; ++i)
        if (c->funcs[i].live && c->funcs[i].handle == h) return &c->funcs[i];
    return NULL;
}

static int parse_elf_entries(const unsigned char *image, size_t max_len, struct mod_slot *m) {
    if (max_len < sizeof(Elf64_Ehdr)) return 0;
    const Elf64_Ehdr *header = (const void *)image;
    if (memcmp(header->e_ident, ELFMAG, SELFMAG) || header->e_machine != EM_CUDA) return 0;
    if (header->e_shentsize != sizeof(Elf64_Shdr) || header->e_shstrndx >= header->e_shnum) return 0;
    if (header->e_shoff > max_len || (size_t)header->e_shnum * sizeof(Elf64_Shdr) > max_len - header->e_shoff)
        return 0;
    const Elf64_Shdr *sections = (const void *)(image + header->e_shoff);
    const Elf64_Shdr *strtab = &sections[header->e_shstrndx];
    if (strtab->sh_type != SHT_STRTAB || strtab->sh_size == 0 ||
        strtab->sh_offset > max_len || strtab->sh_size > max_len - strtab->sh_offset)
        return 0;
    const char *names = (const char *)(image + strtab->sh_offset);
    if (names[strtab->sh_size - 1] != '\0') return 0;
    int count = 0;
    memset(m->entries, 0, sizeof m->entries);
    for (unsigned i = 0; i < header->e_shnum && count < 32; ++i) {
        if (sections[i].sh_name >= strtab->sh_size) return 0;
        const char *name = names + sections[i].sh_name;
        if (!strncmp(name, ".text.", 6)) {
            snprintf(m->entries[count++], sizeof m->entries[0], "%s", name + 6);
        }
    }
    m->entry_count = count;
    return count;
}

static int fitq_code_from_list(const char *name, const char *prefix) {
    static const char *names[9] = {
        "fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"
    };
    size_t len = strlen(prefix);
    if (strncmp(name, prefix, len)) return -1;
    name += len;
    for (int i = 0; i < 9; ++i) if (!strcmp(name, names[i])) return i;
    return -1;
}

static int fitq_code_from_name(const char *name) {
    int code = fitq_code_from_list(name, "fitq_project_");
    return code >= 0 ? code : fitq_code_from_list(name, "fitq_s30_project_");
}

static int fitq_pair_code_from_name(const char *name) {
    return fitq_code_from_list(name, "fitq_project2_");
}

static int fitq_compat_code_from_name(const char *name) {
    return fitq_code_from_list(name, "fitq_compat_project_");
}

static int fitq_compat_pair_code_from_name(const char *name) {
    return fitq_code_from_list(name, "fitq_compat_project2_");
}

static int pointwise_op_from_name(const char *name) {
    static const char *frozen[4] = {"dequant", "offset", "unsigned_weight", "unsigned_offset"};
    static const char *ops[4] = {"signed-mul", "signed-add", "unsigned-mul", "unsigned-add"};
    const char *chosen = getenv("FAKE_CUDA_OP");
    for (int i = 0; i < 4; ++i)
        if (chosen ? !strcmp(chosen, ops[i]) : !strcmp(name, frozen[i])) return i;
    return -1;
}

// --- Core & Device API ---

CUresult cuInit(unsigned flags) {
    CALL("cuInit flags=%#x", flags);
    NEED(flags == 0, INVALID_VALUE);
    ready = 1;
    return end(OK);
}

CUresult cuDeviceGetCount(int *count) {
    CALL("cuDeviceGetCount");
    NEED(ready, NOT_INITIALIZED);
    NEED(count, INVALID_VALUE);
    *count = 2;
    return end(OK);
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    CALL("cuDeviceGet ordinal=%d", ordinal);
    NEED(ready, NOT_INITIALIZED);
    NEED(device, INVALID_VALUE);
    NEED(ordinal == 0 || ordinal == 1, INVALID_DEVICE);
    known_dev[ordinal] = 1;
    *device = FIRST_DEVICE + ordinal;
    return end(OK);
}

CUresult cuDeviceGetAttribute(int *value, int attribute, CUdevice device) {
    CALL("cuDeviceGetAttribute attribute=%d device=%s", attribute, shown_dev(device));
    NEED(ready, NOT_INITIALIZED);
    int idx = dev_index(device);
    NEED(idx >= 0, INVALID_DEVICE);
    NEED(value, INVALID_VALUE);
    if (attribute == 75) *value = 3;
    else if (attribute == 76) *value = 7;
    else if (attribute == 33) *value = 3 + idx;
    else if (attribute == 1 || attribute == 2) *value = 1024;
    else return end(INVALID_VALUE);
    return end(OK);
}

// --- Context API ---

CUresult cuCtxCreate_v2(CUcontext *context, unsigned flags, CUdevice device) {
    CALL("cuCtxCreate_v2 flags=%#x device=%s", flags, shown_dev(device));
    NEED(ready, NOT_INITIALIZED);
    int idx = dev_index(device);
    NEED(idx >= 0, INVALID_DEVICE);
    NEED(context && !(flags & ~7u) && !ctxs[idx].live, INVALID_VALUE);
    memset(&ctxs[idx], 0, sizeof ctxs[idx]);
    ctxs[idx].live = 1;
    ctxs[idx].thread = owner_thread();
    ctxs[idx].next_addr = DIE_ADDR_BASE[idx];
    current_ctx = idx;
    *context = (CUcontext)CTX_HANDLE[idx];
    return end(OK);
}

CUresult cuCtxSetCurrent(CUcontext context) {
    CALL("cuCtxSetCurrent context=%#lx", (uint64_t)(uintptr_t)context);
    NEED(ready, NOT_INITIALIZED);
    if (context == NULL) {
        current_ctx = -1;
        return end(OK);
    }
    int idx = -1;
    for (int d = 0; d < 2; ++d)
        if (ctxs[d].live && (uint64_t)(uintptr_t)context == CTX_HANDLE[d]) idx = d;
    NEED(idx >= 0 && ctxs[idx].thread == owner_thread(), INVALID_CONTEXT);
    current_ctx = idx;
    static int delayed;
    if (idx == 1 && !delayed && getenv("FAKE_CUDA_SLOW_SWITCH")) {
        delayed = 1;
        if (nanosleep(&(struct timespec){.tv_nsec = 10000000}, NULL) != 0) _exit(97);
    }
    return end(OK);
}

CUresult cuCtxDestroy_v2(CUcontext context) {
    CALL("cuCtxDestroy_v2 context=%#lx", (uint64_t)(uintptr_t)context);
    NEED(ready, NOT_INITIALIZED);
    int idx = -1;
    for (int d = 0; d < 2; ++d)
        if (ctxs[d].live && (uint64_t)(uintptr_t)context == CTX_HANDLE[d]) idx = d;
    NEED(idx >= 0 && ctxs[idx].thread == owner_thread(), INVALID_CONTEXT);
    ctxs[idx].live = 0;
    ctxs[idx].pw_pending = 0;
    if (current_ctx == idx) current_ctx = -1;
    return end(OK);
}

static CUresult finish_pointwise(struct die_ctx *c) {
    if (c->pw_pending) {
        c->pw_pending = 0;
        const unsigned char *q = resolve_dev(c, c->pw_job.q, c->pw_job.n);
        const unsigned char *x = resolve_dev(c, c->pw_job.x, 4 * (uint64_t)c->pw_job.n);
        unsigned char *out = resolve_dev(c, c->pw_job.out, 4 * (uint64_t)c->pw_job.n);
        NEED(q && x && out, ILLEGAL_ADDRESS);
        for (unsigned i = 0; i < c->pw_job.n; ++i) {
            float value;
            float scaled = (float)(c->pw_op & 2 ? (int)q[i] : (int)(signed char)q[i]) * c->pw_job.scale;
            memcpy(&value, x + 4 * i, 4);
            value = c->pw_op & 1 ? scaled + value : scaled * value;
            memcpy(out + 4 * i, &value, 4);
        }
    }
    return end(OK);
}

CUresult cuCtxSynchronize(void) {
    CALL("cuCtxSynchronize");
    NEED_CONTEXT;
    return finish_pointwise(&ctxs[current_ctx]);
}

// --- Module & Function API ---

#ifdef K80_BLOOD_CUBIN
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)
static const char BLOOD_CUBIN[] = TEXT(K80_BLOOD_CUBIN);
_Static_assert(sizeof BLOOD_CUBIN == 65, "K80_BLOOD_CUBIN is a SHA-256 in hexadecimal, without quotes");
#ifdef K80_BLOOD_COMPAT_CUBIN
static const char BLOOD_COMPAT_CUBIN[] = TEXT(K80_BLOOD_COMPAT_CUBIN);
_Static_assert(sizeof BLOOD_COMPAT_CUBIN == 65, "K80_BLOOD_COMPAT_CUBIN is a SHA-256 in hexadecimal, without quotes");
static struct sm37_kernel blood_compat[10];
#endif
#ifdef K80_BLOOD_PAIRED_CUBIN
static const char BLOOD_PAIRED_CUBIN[] = TEXT(K80_BLOOD_PAIRED_CUBIN);
_Static_assert(sizeof BLOOD_PAIRED_CUBIN == 65, "K80_BLOOD_PAIRED_CUBIN is a SHA-256 in hexadecimal, without quotes");
static struct sm37_kernel blood_paired[20];
#endif
#ifdef K80_BLOOD_COMPAT_PAIRED_CUBIN
static const char BLOOD_COMPAT_PAIRED_CUBIN[] = TEXT(K80_BLOOD_COMPAT_PAIRED_CUBIN);
_Static_assert(sizeof BLOOD_COMPAT_PAIRED_CUBIN == 65, "K80_BLOOD_COMPAT_PAIRED_CUBIN is a SHA-256 in hexadecimal, without quotes");
static struct sm37_kernel blood_compat_paired[20];
#endif

// The ten programs of `fitq37 cubin all`: fitq_input, then the format codes. Read from the first image that has the digest, and
// so the same for every other one.
static struct sm37_kernel blood[10];

// Says why in the log and refuses the call.
static CUresult refuse(CUresult code, const char *format, ...) {
    char why[SM37_WHY + 64];
    va_list args;
    va_start(args, format);
    vsnprintf(why, sizeof why, format, args);
    va_end(args);
    say("  refused: %s", why);
    return end(code);
}

// The names of v4 are also those of NVIDIA's image and of a Blood image from another compiler. Only a digest tells them apart.
static int v4_name(const char *name) {
    return !strcmp(name, "fitq_input") || !strcmp(name, "fitq_input2") ||
           !strncmp(name, "fitq_project_", 13) || !strncmp(name, "fitq_project2_", 14);
}
static int compat_name(const char *name) {
    return !strcmp(name, "fitq_compat_input") || !strcmp(name, "fitq_compat_input2") ||
           !strncmp(name, "fitq_compat_project_", 20) || !strncmp(name, "fitq_compat_project2_", 21);
}

// What the fake does with the launches of a module. 0, or -1 with the reason.
static int identify(struct mod_slot *m, const unsigned char *image, size_t max_len, char why[SM37_WHY]) {
    char digest[65] = "none";
    size_t bytes = sm37_image_bytes(image, max_len);
    if (bytes) sm37_sha256(image, bytes, digest);
    m->kind = OTHER;
#ifdef K80_V4C_CPU
    if (!strcmp(digest, "a77f868dc6b5727e68828c4fffc01f98f9842cddd477c8fd82a0c3f7d9ae1ef3")) m->kind = REVIEWED;
#endif
#ifdef K80_S30_CPU
    if (!strcmp(digest, "d4690718bad0eaffbf43a4f5aea160a7eae5d9f7aef2eb3338570a6f6d8d3076")) m->kind = REVIEWED;
#endif
    static const char *names[20] = {
        "fitq_input", "fitq_project_fq1p5", "fitq_project_fq1p75", "fitq_project_fq2", "fitq_project_fq2p5",
        "fitq_project_fq4", "fitq_project_fq4p5", "fitq_project_fq5", "fitq_project_fq5p5", "fitq_project_fq6",
        "fitq_input2", "fitq_project2_fq1p5", "fitq_project2_fq1p75", "fitq_project2_fq2", "fitq_project2_fq2p5",
        "fitq_project2_fq4", "fitq_project2_fq4p5", "fitq_project2_fq5", "fitq_project2_fq5p5", "fitq_project2_fq6"
    };
#if defined(K80_BLOOD_COMPAT_CUBIN) || defined(K80_BLOOD_COMPAT_PAIRED_CUBIN)
    static const char *compat_names[20] = {
        "fitq_compat_input", "fitq_compat_project_fq1p5", "fitq_compat_project_fq1p75", "fitq_compat_project_fq2", "fitq_compat_project_fq2p5",
        "fitq_compat_project_fq4", "fitq_compat_project_fq4p5", "fitq_compat_project_fq5", "fitq_compat_project_fq5p5", "fitq_compat_project_fq6",
        "fitq_compat_input2", "fitq_compat_project2_fq1p5", "fitq_compat_project2_fq1p75", "fitq_compat_project2_fq2", "fitq_compat_project2_fq2p5",
        "fitq_compat_project2_fq4", "fitq_compat_project2_fq4p5", "fitq_compat_project2_fq5", "fitq_compat_project2_fq5p5", "fitq_compat_project2_fq6"
    };
#endif
#ifdef K80_BLOOD_COMPAT_CUBIN
    if (!strcmp(digest, BLOOD_COMPAT_CUBIN)) {
        for (int i = 0; i < 10; ++i)
            if (!blood_compat[i].program.code && sm37_read(image, bytes, compat_names[i], &blood_compat[i], why)) return -1;
        if (m->entry_count != 10) {
            snprintf(why, SM37_WHY, "%d kernels in the Blood compat image, not ten", m->entry_count);
            return -1;
        }
        m->kind = BLOOD_COMPAT;
        say("  blood image=%s bytes=%zu kernels=10 order=compat", digest, bytes);
        return 0;
    }
#endif
#ifdef K80_BLOOD_COMPAT_PAIRED_CUBIN
    if (!strcmp(digest, BLOOD_COMPAT_PAIRED_CUBIN)) {
        for (int i = 0; i < 20; ++i)
            if (!blood_compat_paired[i].program.code && sm37_read(image, bytes, compat_names[i], &blood_compat_paired[i], why)) return -1;
        if (m->entry_count != 20) {
            snprintf(why, SM37_WHY, "%d kernels in the Blood compat paired image, not twenty", m->entry_count);
            return -1;
        }
        m->kind = BLOOD_COMPAT_PAIRED;
        say("  blood image=%s bytes=%zu kernels=20 order=compat paired=1", digest, bytes);
        return 0;
    }
#endif
#ifdef K80_BLOOD_PAIRED_CUBIN
    if (!strcmp(digest, BLOOD_PAIRED_CUBIN)) {
        for (int i = 0; i < 20; ++i)
            if (!blood_paired[i].program.code && sm37_read(image, bytes, names[i], &blood_paired[i], why)) return -1;
        if (m->entry_count != 20) {
            snprintf(why, SM37_WHY, "%d kernels in the Blood paired image, not twenty", m->entry_count);
            return -1;
        }
        m->kind = BLOOD_PAIRED;
        say("  blood image=%s bytes=%zu kernels=20 paired=1", digest, bytes);
        return 0;
    }
#endif
    if (strcmp(digest, BLOOD_CUBIN)) {
        for (int i = 0; i < m->entry_count; ++i)
            if (compat_name(m->entries[i]) || (m->kind == OTHER && v4_name(m->entries[i]))) {
                snprintf(why, SM37_WHY, "%s in an image %s, not the Blood image of this build", m->entries[i], digest);
                return -1;
            }
        return 0;
    }
    for (int i = 0; i < 10; ++i)
        if (!blood[i].program.code && sm37_read(image, bytes, names[i], &blood[i], why)) return -1;
    if (m->entry_count != 10) {
        snprintf(why, SM37_WHY, "%d kernels in the Blood image, not ten", m->entry_count);
        return -1;
    }
    m->kind = BLOOD;
    say("  blood image=%s bytes=%zu kernels=10", digest, bytes);
    return 0;
}
#endif

static CUresult load_module_bytes(CUmodule *module, const unsigned char *image, size_t max_len) {
    struct die_ctx *c = &ctxs[current_ctx];
    int slot = -1;
    for (int i = 0; i < MAX_MODS; ++i) if (!c->mods[i].live) { slot = i; break; }
    NEED(slot >= 0, OUT_OF_MEMORY);
    NEED(parse_elf_entries(image, max_len, &c->mods[slot]) > 0, INVALID_IMAGE);
#ifdef K80_BLOOD_CUBIN
    char why[SM37_WHY];
    if (identify(&c->mods[slot], image, max_len, why)) return refuse(INVALID_IMAGE, "%s", why);
#endif
    c->mods[slot].live = 1;
    c->mods[slot].handle = UINT64_C(0x90d01e0000000000) | (next_handle_seq++);
    *module = (CUmodule)(uintptr_t)c->mods[slot].handle;
    return end(OK);
}

CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    CALL("cuModuleLoad fname=%s", fname ? fname : "(null)");
    NEED_CONTEXT;
    NEED(module && fname && *fname, INVALID_VALUE);
    int fd = open(fname, O_RDONLY | O_CLOEXEC);
    NEED(fd >= 0, NOT_FOUND);
    off_t sz = lseek(fd, 0, SEEK_END);
    if (sz <= 0 || sz > 64 * 1024 * 1024) { close(fd); return end(INVALID_IMAGE); }
    unsigned char *buf = malloc((size_t)sz);
    if (!buf) { close(fd); _exit(97); }
    ssize_t got = pread(fd, buf, (size_t)sz, 0);
    close(fd);
    if (got != sz) { free(buf); return end(INVALID_IMAGE); }
    CUresult rc = load_module_bytes(module, buf, (size_t)sz);
    free(buf);
    return rc;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    CALL("cuModuleLoadData image=%s", image ? "set" : "null");
    NEED_CONTEXT;
    NEED(module && image, INVALID_VALUE);
    return load_module_bytes(module, (const unsigned char *)image, 64 * 1024 * 1024);
}

CUresult cuModuleUnload(CUmodule module) {
    CALL("cuModuleUnload module=%#lx", (uint64_t)(uintptr_t)module);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    NEED(!has_pending_any_stream(c), INVALID_VALUE);
    uint64_t h = (uint64_t)(uintptr_t)module;
    int slot = -1;
    for (int i = 0; i < MAX_MODS; ++i)
        if (c->mods[i].live && c->mods[i].handle == h) { slot = i; break; }
    NEED(slot >= 0, INVALID_HANDLE);
    c->mods[slot].live = 0;
    for (int i = 0; i < MAX_FUNCS; ++i)
        if (c->funcs[i].live && c->funcs[i].mod_handle == h) c->funcs[i].live = 0;
    return end(OK);
}

CUresult cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name) {
    CALL("cuModuleGetFunction module=%#lx name=%s", (uint64_t)(uintptr_t)module, name ? name : "(null)");
    NEED_CONTEXT;
    NEED(function && name && *name, INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    uint64_t mh = (uint64_t)(uintptr_t)module;
    struct mod_slot *m = NULL;
    for (int i = 0; i < MAX_MODS; ++i)
        if (c->mods[i].live && c->mods[i].handle == mh) { m = &c->mods[i]; break; }
    NEED(m != NULL, INVALID_HANDLE);
    int found = 0;
    for (int i = 0; i < m->entry_count; ++i)
        if (!strcmp(m->entries[i], name)) { found = 1; break; }
    NEED(found, NOT_FOUND);
    int fslot = -1;
    for (int i = 0; i < MAX_FUNCS; ++i) if (!c->funcs[i].live) { fslot = i; break; }
    NEED(fslot >= 0, OUT_OF_MEMORY);
    c->funcs[fslot].live = 1;
    c->funcs[fslot].handle = UINT64_C(0xf0c7104000000000) | (next_handle_seq++);
    c->funcs[fslot].mod_handle = mh;
    snprintf(c->funcs[fslot].name, sizeof c->funcs[fslot].name, "%s", name);
    c->funcs[fslot].max_threads = env_max_threads;
    *function = (CUfunction)(uintptr_t)c->funcs[fslot].handle;
    return end(OK);
}

CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
    CALL("cuFuncGetAttribute attrib=%d func=%#lx", attrib, (uint64_t)(uintptr_t)hfunc);
    NEED_CONTEXT;
    NEED(pi && attrib == 0, INVALID_VALUE);
    struct fn_slot *f = find_func(&ctxs[current_ctx], hfunc);
    NEED(f != NULL, INVALID_HANDLE);
    *pi = f->max_threads;
    return end(OK);
}

// --- Memory API ---

CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes) {
    CALL("cuMemGetInfo_v2 die=%d", current_ctx);
    NEED_CONTEXT;
    NEED(free_bytes && total_bytes, INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    *total_bytes = env_vram_bytes;
    *free_bytes = c->allocated_bytes <= env_vram_bytes ? env_vram_bytes - c->allocated_bytes : 0;
    return end(OK);
}

CUresult cuMemAlloc_v2(CUdeviceptr *address, size_t bytes) {
    CALL("cuMemAlloc_v2 die=%d bytes=%zu", current_ctx, bytes);
    NEED_CONTEXT;
    NEED(address && bytes > 0, INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    NEED(bytes <= env_vram_bytes && c->allocated_bytes <= env_vram_bytes - bytes, OUT_OF_MEMORY);
    int i = 0;
    while (i < MAX_SLOTS && c->mem[i].live) ++i;
    NEED(i < MAX_SLOTS, OUT_OF_MEMORY);
    void *buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) return end(OUT_OF_MEMORY);
    if (bytes <= 32 * 1024 * 1024) {
        memset(buf, 0xa5, bytes);
    } else {
        memset(buf, 0xa5, 65536);
        memset((unsigned char *)buf + bytes - 65536, 0xa5, 65536);
    }
    c->mem[i].live = 1;
    c->mem[i].base = c->next_addr;
    c->mem[i].bytes = bytes;
    c->mem[i].host = (unsigned char *)buf;
    c->allocated_bytes += bytes;
    uint64_t step = bytes > ADDR_STRIDE ? ((bytes + 0xfffffull) & ~UINT64_C(0xfffff)) + 0x10000 : ADDR_STRIDE;
    c->next_addr += step;
    *address = c->mem[i].base;
    say("  at %#lx", c->mem[i].base);
    return end(OK);
}

CUresult cuMemFree_v2(CUdeviceptr address) {
    CALL("cuMemFree_v2 die=%d at=%#lx", current_ctx, address);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    NEED(!has_pending_any_stream(c), INVALID_VALUE);
    int i = 0;
    while (i < MAX_SLOTS && !(c->mem[i].live && c->mem[i].base == address)) ++i;
    NEED(i < MAX_SLOTS, INVALID_VALUE);
    munmap(c->mem[i].host, c->mem[i].bytes);
    c->allocated_bytes -= c->mem[i].bytes;
    c->mem[i].live = 0;
    c->mem[i].host = NULL;
    return end(OK);
}

CUresult cuMemAllocHost_v2(void **pp, size_t bytesize) {
    CALL("cuMemAllocHost_v2 die=%d bytes=%zu", current_ctx, bytesize);
    NEED_CONTEXT;
    NEED(pp && bytesize > 0 && bytesize <= 128 * 1024 * 1024, INVALID_VALUE);
    int i = 0;
    while (i < MAX_HOST_SLOTS && host_slots[i].live) ++i;
    NEED(i < MAX_HOST_SLOTS, OUT_OF_MEMORY);
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096, bytesize) != 0 || !ptr) return end(OUT_OF_MEMORY);
    memset(ptr, 0x5a, bytesize <= 16 * 1024 * 1024 ? bytesize : 16 * 1024 * 1024);
    host_slots[i].live = 1;
    host_slots[i].ptr = ptr;
    host_slots[i].bytes = bytesize;
    host_slots[i].ctx_idx = current_ctx;
    *pp = ptr;
    return end(OK);
}

CUresult cuMemFreeHost(void *p) {
    CALL("cuMemFreeHost die=%d ptr=%p", current_ctx, p);
    NEED_CONTEXT;
    NEED(!has_pending_any_stream(&ctxs[current_ctx]), INVALID_VALUE);
    NEED(p != NULL, INVALID_VALUE);
    int i = 0;
    while (i < MAX_HOST_SLOTS && !(host_slots[i].live && host_slots[i].ptr == p)) ++i;
    NEED(i < MAX_HOST_SLOTS, INVALID_VALUE);
    free(host_slots[i].ptr);
    host_slots[i].live = 0;
    host_slots[i].ptr = NULL;
    return end(OK);
}

// --- Copy API ---

CUresult cuMemcpyHtoD_v2(CUdeviceptr to, const void *from, size_t bytes) {
    CALL("cuMemcpyHtoD_v2 die=%d to=%#lx bytes=%zu", current_ctx, to, bytes);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    // Catch R470 hazard: synchronous cuMemcpyHtoD_v2 does NOT synchronize with CU_STREAM_NON_BLOCKING.
    NEED(!has_pending_nonblocking(c), INVALID_VALUE);
    unsigned char *dst = resolve_dev(c, to, bytes);
    NEED(dst && from, INVALID_VALUE);
    if (bytes > 0) memcpy(dst, from, bytes);
    return end(OK);
}

CUresult cuMemcpyDtoH_v2(void *to, CUdeviceptr from, size_t bytes) {
    CALL("cuMemcpyDtoH_v2 die=%d from=%#lx bytes=%zu", current_ctx, from, bytes);
    NEED_CONTEXT;
    const unsigned char *src = resolve_dev(&ctxs[current_ctx], from, bytes);
    NEED(src && to, INVALID_VALUE);
    if (bytes > 0) memcpy(to, src, bytes);
    return end(OK);
}

CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr to, const void *from, size_t bytes, CUstream stream) {
    CALL("cuMemcpyHtoDAsync_v2 die=%d to=%#lx bytes=%zu stream=%#lx",
         current_ctx, to, bytes, (uint64_t)(uintptr_t)stream);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    struct stream_slot *s = stream != NULL ? find_stream(c, stream) : NULL;
    if (stream != NULL) NEED(s != NULL, INVALID_HANDLE);
    NEED(is_pinned_range(from, bytes), INVALID_VALUE);
    unsigned char *dst = resolve_dev(c, to, bytes);
    NEED(dst && from, INVALID_VALUE);
    if (s) {
        s->issued_seq += 1;
        NEED(watch_pinned_source(s, (const unsigned char *)from, bytes), OUT_OF_MEMORY);
    }
    if (bytes > 0) memcpy(dst, from, bytes);
    return end(OK);
}

CUresult cuMemcpyDtoHAsync_v2(void *to, CUdeviceptr from, size_t bytes, CUstream stream) {
    CALL("cuMemcpyDtoHAsync_v2 die=%d from=%#lx bytes=%zu stream=%#lx",
         current_ctx, from, bytes, (uint64_t)(uintptr_t)stream);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    struct stream_slot *s = stream != NULL ? find_stream(c, stream) : NULL;
    if (stream != NULL) NEED(s != NULL, INVALID_HANDLE);
    NEED(is_pinned_range(to, bytes), INVALID_VALUE);
    const unsigned char *src = resolve_dev(c, from, bytes);
    NEED(src && to, INVALID_VALUE);
    if (s) s->issued_seq += 1;
    if (bytes > 0) memcpy(to, src, bytes);
    return end(OK);
}

CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D_v2 *pCopy, CUstream stream) {
    CALL("cuMemcpy2DAsync_v2 die=%d srcType=%d dstType=%d w=%zu h=%zu sp=%zu dp=%zu stream=%#lx",
         current_ctx, pCopy ? pCopy->srcMemoryType : -1, pCopy ? pCopy->dstMemoryType : -1,
         pCopy ? pCopy->WidthInBytes : 0, pCopy ? pCopy->Height : 0,
         pCopy ? pCopy->srcPitch : 0, pCopy ? pCopy->dstPitch : 0,
         (uint64_t)(uintptr_t)stream);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    struct stream_slot *s = stream != NULL ? find_stream(c, stream) : NULL;
    if (stream != NULL) NEED(s != NULL, INVALID_HANDLE);
    NEED(pCopy != NULL, INVALID_VALUE);
    NEED(pCopy->srcXInBytes == 0 && pCopy->srcY == 0 && pCopy->srcArray == NULL, INVALID_VALUE);
    NEED(pCopy->dstXInBytes == 0 && pCopy->dstY == 0 && pCopy->dstArray == NULL, INVALID_VALUE);
    NEED(pCopy->WidthInBytes > 0 && pCopy->Height > 0, INVALID_VALUE);
    NEED(pCopy->srcPitch >= pCopy->WidthInBytes && pCopy->dstPitch >= pCopy->WidthInBytes, INVALID_VALUE);
    size_t src_span = (pCopy->Height - 1) * pCopy->srcPitch + pCopy->WidthInBytes;
    size_t dst_span = (pCopy->Height - 1) * pCopy->dstPitch + pCopy->WidthInBytes;
    const unsigned char *src = NULL;
    unsigned char *dst = NULL;
    if (pCopy->srcMemoryType == 1) {
        NEED(pCopy->srcHost != NULL && pCopy->srcDevice == 0, INVALID_VALUE);
        NEED(is_pinned_range(pCopy->srcHost, src_span), INVALID_VALUE);
        src = (const unsigned char *)pCopy->srcHost;
    } else if (pCopy->srcMemoryType == 2) {
        NEED(pCopy->srcHost == NULL, INVALID_VALUE);
        src = resolve_dev(c, pCopy->srcDevice, src_span);
        NEED(src != NULL, INVALID_VALUE);
    } else {
        return end(INVALID_VALUE);
    }
    if (pCopy->dstMemoryType == 1) {
        NEED(pCopy->dstHost != NULL && pCopy->dstDevice == 0, INVALID_VALUE);
        NEED(is_pinned_range(pCopy->dstHost, dst_span), INVALID_VALUE);
        dst = (unsigned char *)pCopy->dstHost;
    } else if (pCopy->dstMemoryType == 2) {
        NEED(pCopy->dstHost == NULL, INVALID_VALUE);
        dst = resolve_dev(c, pCopy->dstDevice, dst_span);
        NEED(dst != NULL, INVALID_VALUE);
    } else {
        return end(INVALID_VALUE);
    }
    if (s) {
        s->issued_seq += 1;
        if (pCopy->srcMemoryType == 1) {
            NEED(watch_pinned_source(s, src, src_span), OUT_OF_MEMORY);
        }
    }
    for (size_t row = 0; row < pCopy->Height; ++row) {
        memcpy(dst + row * pCopy->dstPitch, src + row * pCopy->srcPitch, pCopy->WidthInBytes);
    }
    return end(OK);
}

// --- Stream & Event API ---

CUresult cuStreamCreate(CUstream *phStream, unsigned flags) {
    CALL("cuStreamCreate die=%d flags=%#x", current_ctx, flags);
    NEED_CONTEXT;
    NEED(phStream && (flags == 0 || flags == 1), INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    int i = 0;
    while (i < MAX_STREAMS && c->streams[i].live) ++i;
    NEED(i < MAX_STREAMS, OUT_OF_MEMORY);
    memset(&c->streams[i], 0, sizeof c->streams[i]);
    c->streams[i].live = 1;
    c->streams[i].flags = flags;
    c->streams[i].handle = UINT64_C(0x57ea000000000000) | (next_handle_seq++);
    *phStream = (CUstream)(uintptr_t)c->streams[i].handle;
    return end(OK);
}

CUresult cuStreamDestroy_v2(CUstream hStream) {
    CALL("cuStreamDestroy_v2 die=%d stream=%#lx", current_ctx, (uint64_t)(uintptr_t)hStream);
    NEED_CONTEXT;
    struct stream_slot *s = find_stream(&ctxs[current_ctx], hStream);
    NEED(s != NULL, INVALID_HANDLE);
    NEED(s->issued_seq == s->drained_seq, INVALID_VALUE);
    s->live = 0;
    return end(OK);
}

CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned flags) {
    CALL("cuStreamWaitEvent die=%d stream=%#lx event=%#lx flags=%#x",
         current_ctx, (uint64_t)(uintptr_t)hStream, (uint64_t)(uintptr_t)hEvent, flags);
    NEED_CONTEXT;
    NEED(flags == 0, INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    struct stream_slot *s = find_stream(c, hStream);
    struct event_slot *e = find_event(c, hEvent);
    NEED(s != NULL && e != NULL, INVALID_HANDLE);
    NEED(e->recorded, INVALID_VALUE);
    s->waited_event = e->handle;
    s->waited_stream_handle = e->recorded_stream;
    s->waited_stream_seq = e->recorded_seq;
    // Waiting on an event consumes its GPU-side fence (not host-polled, so clear pending polls on it).
    e->remaining_polls = 0;
    return end(OK);
}

CUresult cuEventCreate(CUevent *phEvent, unsigned flags) {
    CALL("cuEventCreate die=%d flags=%#x", current_ctx, flags);
    NEED_CONTEXT;
    NEED(phEvent && !(flags & ~3u), INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    int i = 0;
    while (i < MAX_EVENTS && c->events[i].live) ++i;
    NEED(i < MAX_EVENTS, OUT_OF_MEMORY);
    memset(&c->events[i], 0, sizeof c->events[i]);
    c->events[i].live = 1;
    c->events[i].flags = flags;
    c->events[i].handle = UINT64_C(0xebe0000000000000) | (next_handle_seq++);
    *phEvent = (CUevent)(uintptr_t)c->events[i].handle;
    return end(OK);
}

CUresult cuEventDestroy_v2(CUevent hEvent) {
    CALL("cuEventDestroy_v2 die=%d event=%#lx", current_ctx, (uint64_t)(uintptr_t)hEvent);
    NEED_CONTEXT;
    struct event_slot *e = find_event(&ctxs[current_ctx], hEvent);
    NEED(e != NULL, INVALID_HANDLE);
    e->live = 0;
    return end(OK);
}

CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    CALL("cuEventRecord die=%d event=%#lx stream=%#lx",
         current_ctx, (uint64_t)(uintptr_t)hEvent, (uint64_t)(uintptr_t)hStream);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    struct event_slot *e = find_event(c, hEvent);
    NEED(e != NULL, INVALID_HANDLE);
    // Catch event-handle aliasing: refusing to overwrite an event still actively pending host poll.
    NEED(e->remaining_polls == 0, INVALID_VALUE);
    struct stream_slot *s = hStream != NULL ? find_stream(c, hStream) : NULL;
    if (hStream != NULL) NEED(s != NULL, INVALID_HANDLE);
    e->recorded = 1;
    e->recorded_stream = (uint64_t)(uintptr_t)hStream;
    e->recorded_seq = s ? s->issued_seq : 0;
    e->remaining_polls = env_pending_polls;
    return end(OK);
}

CUresult cuEventQuery(CUevent hEvent) {
    CALL("cuEventQuery die=%d event=%#lx", current_ctx, (uint64_t)(uintptr_t)hEvent);
    NEED_CONTEXT;
    struct die_ctx *c = &ctxs[current_ctx];
    struct event_slot *e = find_event(c, hEvent);
    NEED(e != NULL, INVALID_HANDLE);
    if (e->remaining_polls > 0) {
        e->remaining_polls -= 1;
        return end(NOT_READY);
    }
    if (e->recorded && e->recorded_stream != 0) {
        struct stream_slot *s = find_stream(c, (CUstream)(uintptr_t)e->recorded_stream);
        if (s != NULL) {
            // Verify no pinned HtoD source buffer was overwritten while DMA was still in flight!
            NEED(verify_and_drain_stream(c, s, e->recorded_seq), LAUNCH_FAILED);
            if (c->pw_pending && (uintptr_t)c->pw_stream == e->recorded_stream &&
                    c->pw_seq <= e->recorded_seq)
                return finish_pointwise(c);
        }
    }
    return end(OK);
}

// --- Kernel Launch API ---

#ifdef K80_V4C_CPU
// Only the vector test library links the pinned GC CPU fallback. Arguments
// below come from the same stream, bank and launch checks as any other test.
extern int fitq_cpu_input(const uint32_t *, const float *, float *, int, int);
extern int fitq_cpu_project(const char *, const uint32_t *, const float *, const uint32_t *,
                            const uint8_t *, float *, const float *, int, int, int, int, int);
#endif

#ifdef K80_S30_CPU
extern int fitq_s30_cpu_project(const char *, const uint32_t *, const uint8_t *, float *, const float *, int, int);
#endif

static CUresult run_fitq_input(struct die_ctx *c, int packed, unsigned gx, unsigned gy, unsigned gz,
                               unsigned bx, unsigned by, unsigned bz, unsigned shared,
                               void **params) {
    NEED(params && shared == 0 && gy >= 1 && gz == 1 && bx == 32 && by == 1 && bz == 1, INVALID_VALUE);
    uint64_t a[10];
    for (int k = 0; k < 10; ++k) {
        NEED(params[k] != NULL, INVALID_VALUE);
        memcpy(&a[k], params[k], 8);
    }
    uint64_t n_out = (uint32_t)a[8], n_in = (uint32_t)a[9];
    NEED(n_out > 0 && n_out % 128 == 0 && n_in > 0 && n_in % 128 == 0 && n_in <= 16384, INVALID_VALUE);
    NEED(gx == n_in / 128 && a[6] == 0, INVALID_VALUE);
    if (packed) {
        NEED(a[1] % 16 == 0 && a[3] == 0 && a[4] == 0, INVALID_VALUE);
        NEED(resolve_dev(c, a[1], n_out / 128 * 480), ILLEGAL_ADDRESS);
    }
    NEED((a[2] % 16) == 0 && (a[5] % 16) == 0 && (a[7] % 16) == 0, INVALID_VALUE);

    const uint32_t *in_signs = (const uint32_t *)resolve_dev(c, a[2], n_in / 8);
    const float *x = (const float *)resolve_dev(c, a[5], n_in * 4);
    float *scratch = (float *)resolve_dev(c, a[7], (n_in + 128) * 4);
    NEED(in_signs && x && scratch, ILLEGAL_ADDRESS);

#ifdef K80_V4C_CPU
    NEED(gy == 1 && !fitq_cpu_input(in_signs, x, scratch, n_in, 1), LAUNCH_FAILED);
#else
    for (uint64_t j = 0; j < n_in; ++j) {
        float sign = ((in_signs[j / 32] >> (j % 32)) & 1u) ? -1.0f : 1.0f;
        scratch[j] = x[j] * sign;
    }
    for (uint64_t b = 0; b < 128; ++b) scratch[n_in + b] = 0.0f;
    for (uint64_t b = 0; b < n_in / 128; ++b) {
        float sum = 0.0f;
        for (uint64_t k = 0; k < 128; ++k) sum += scratch[b * 128 + k];
        scratch[n_in + b] = sum;
    }
#endif
    return end(OK);
}

static CUresult run_fitq_project(struct die_ctx *c, int code, int packed, unsigned gx, unsigned gy, unsigned gz,
                                 unsigned bx, unsigned by, unsigned bz, unsigned shared,
                                 void **params) {
    NEED(params && gy == 1 && gz == 1 && bx == 32 && by >= 1 && by <= 32 && bz == 1, INVALID_VALUE);
    NEED(shared == by * 512u, INVALID_VALUE);
    uint64_t a[10];
    for (int k = 0; k < 10; ++k) {
        NEED(params[k] != NULL, INVALID_VALUE);
        memcpy(&a[k], params[k], 8);
    }
    uint64_t n_out = (uint32_t)a[8], n_in = (uint32_t)a[9];
    NEED(n_out > 0 && n_out % 128 == 0 && n_in > 0 && n_in % 128 == 0 && n_in <= 16384, INVALID_VALUE);
    NEED(gx == n_out / 128 && a[6] != 0, INVALID_VALUE);
    NEED((a[0] % 16) == 0 && (a[1] % 16) == 0 && (a[3] % 16) == 0 && (a[6] % 16) == 0 && (a[7] % 16) == 0,
         INVALID_VALUE);
    if (a[4] != 0) NEED((a[4] % 16) == 0, INVALID_VALUE);

    uint64_t stream_words = (n_out / 16) * (n_in / 16) * TILE_WORDS[code];
    const uint32_t *streams = (const uint32_t *)resolve_dev(c, a[0], stream_words * 4);
    float *y = (float *)resolve_dev(c, a[6], n_out * 4);
    const float *scratch = (const float *)resolve_dev(c, a[7], (n_in + 128) * 4);
    NEED(streams && y && scratch, ILLEGAL_ADDRESS);

    uint32_t s0 = 0;
    memcpy(&s0, scratch, 4);
    NEED((s0 & 0x7f800000u) != 0x7f800000u, LAUNCH_FAILED);

#ifdef K80_V4C_CPU
    NEED(env_skip_row < 0, INVALID_VALUE);
    const char *fmt[] = {"fq1p5", "fq1p75", "fq2", "fq2p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6"};
#endif
    if (packed) {
#ifdef K80_S30_CPU
        NEED(a[3] == 0 && a[4] == 0, INVALID_VALUE);
        const uint8_t *rows = resolve_dev(c, a[1], n_out / 128 * 480);
        NEED(rows, ILLEGAL_ADDRESS);
        NEED(!fitq_s30_cpu_project(fmt[code], streams, rows, y, scratch, n_out, n_in), LAUNCH_FAILED);
        if (getenv("FAKE_CUDA_BAD_RESULT")) y[0] = 1e20f;
        return end(OK);
#else
        return end(INVALID_VALUE);
#endif
    }
    const float *scales = (const float *)resolve_dev(c, a[1], n_out * 4);
    const uint32_t *out_signs = (const uint32_t *)resolve_dev(c, a[3], n_out / 8);
    const unsigned char *mask = a[4] ? resolve_dev(c, a[4], n_out) : NULL;
    NEED(scales && out_signs && (!a[4] || mask), ILLEGAL_ADDRESS);
#ifdef K80_V4C_CPU
    NEED(!fitq_cpu_project(fmt[code], streams, scales, out_signs, mask, y, scratch,
                           n_out, n_in, 1, 0, n_out), LAUNCH_FAILED);
    // An apparently successful launch that returned a finite but incorrect result.
    if (getenv("FAKE_CUDA_BAD_RESULT")) y[0] = 1e20f;
#else
    float total_x = 0.0f;
    for (uint64_t b = 0; b < n_in / 128; ++b) total_x += scratch[n_in + b];
    uint64_t tile_w = TILE_WORDS[code];
    uint64_t tiles_per_col = n_out / 16;
    uint64_t last_col_base = ((n_in / 16) - 1) * tiles_per_col * tile_w;

    for (uint64_t r = 0; r < n_out; ++r) {
        if ((int)r == env_skip_row) continue;
        if (mask && mask[r] == 0) {
            y[r] = 0.0f;
            continue;
        }
        uint64_t tr = r / 16;
        uint32_t w_first = streams[tr * tile_w + (r % tile_w)];
        uint32_t w_last = streams[last_col_base + tr * tile_w + ((r + 3) % tile_w)];
        float sign = ((out_signs[r / 32] >> (r % 32)) & 1u) ? -1.0f : 1.0f;
        float weight = (float)((int)((w_first ^ w_last) & 0xffu) - 128) * 0.0625f;
        y[r] = sign * scales[r] * (total_x * 0.015625f + weight);
    }
#endif
    return end(OK);
}

#ifdef K80_BLOOD_CUBIN
static struct mod_slot *module_of(struct die_ctx *c, const struct fn_slot *f) {
    for (int i = 0; i < MAX_MODS; ++i)
        if (c->mods[i].live && c->mods[i].handle == f->mod_handle) return &c->mods[i];
    return NULL;
}

// One launch of a program of the Blood image, from its bytes. Geometry and arguments are those of
// layer2/fitq37/projection/README.md. With a wrong shape the code would leave on its own without storing anything, and a
// pointer that leads elsewhere in the bank would go unnoticed, so both are refused here before anything runs.
static CUresult run_blood(struct die_ctx *c, struct stream_slot *s, const struct sm37_kernel *table, int code, unsigned vectors, const char *name,
                          const unsigned grid[3], const unsigned shape[3], unsigned shared, void **params) {
    const struct sm37_kernel *k = &table[code + 1];
    if (vectors != 1 && vectors != 2) return refuse(INVALID_VALUE, "vectors=%u, expected 1 or 2", vectors);
    if (shape[0] != 32 || shape[1] != 1 || shape[2] != 1)
        return refuse(INVALID_VALUE, "block %u,%u,%u, and a Blood kernel takes 32,1,1", shape[0], shape[1], shape[2]);
    if (shared) return refuse(INVALID_VALUE, "%u bytes of shared memory, and a Blood kernel has none", shared);

    // The bank as the driver fills it. The image says where each parameter goes and how wide it is.
    struct sm37_bank bank = {0};
    for (int i = 0; i < 3; ++i) bank.word[0x28 / 4 + i] = shape[i], bank.word[0x34 / 4 + i] = grid[i];
    memset(&bank.given[0x28 / 4], 1, 6);
    bank.given[0x44 / 4] = 1;  // the stack pointer, which no kernel here uses
    const unsigned need_params = vectors == 2 ? 12 : 10;
    uint64_t a[12] = {0};
    if (k->params != need_params || !params) return refuse(INVALID_VALUE, "%u parameters, given %s", k->params, params ? "some" : "none");
    for (unsigned i = 0; i < need_params; ++i) {
        if (!params[i]) return refuse(INVALID_VALUE, "parameter %u is missing", i);
        a[i] = 0;
        memcpy(&a[i], params[i], k->param[i].bytes);
        unsigned at = 0x140 + k->param[i].at;
        memcpy((unsigned char *)bank.word + at, params[i], k->param[i].bytes);
        memset(&bank.given[at / 4], 1, k->param[i].bytes / 4);
    }
    if (vectors == 2 && (!bank.given[0x18c / 4] || bank.word[0x18c / 4] != 2))
        return refuse(INVALID_VALUE, "paired kernel requires c[0x0][0x18c]==2, got %u", bank.word[0x18c / 4]);
    const uint64_t rows = a[8], inputs = a[9];
    if (!rows || rows % 128 || rows > 1048576 || !inputs || inputs % 128 || inputs > 16384)
        return refuse(INVALID_VALUE, "%lu rows by %lu inputs", rows, inputs);
    const uint64_t blocks = (code < 0 ? inputs : rows) / 128;
    if (grid[0] != blocks || grid[1] != 1 || grid[2] != 1)
        return refuse(INVALID_VALUE, "grid %u,%u,%u, and this launch takes %lu,1,1", grid[0], grid[1], grid[2], blocks);

    // Only what this kernel reads and writes. The others may lead nowhere.
    struct { const char *name; uint64_t at, bytes; unsigned aligned; } want[6];
    unsigned count = 0;
#define WANT(name_, argument, bytes_, aligned_) \
    (want[count].name = name_, want[count].at = a[argument], want[count].bytes = bytes_, want[count++].aligned = aligned_)
    if (code < 0) {
        WANT("scratch", 7, 4 * vectors * (inputs + 128), 16);
        WANT("input signs", 2, inputs / 8, 4);
        WANT("x", 5, 4 * vectors * inputs, 16);
    } else {
        WANT("y", 6, 4 * vectors * rows, 16);
        WANT("streams", 0, rows / 16 * (inputs / 16) * TILE_WORDS[code] * 4, 16);
        WANT("row scales", 1, 4 * rows, 16);
        WANT("output signs", 3, rows / 8, 4);
        WANT("scratch", 7, 4 * vectors * (inputs + 128), 16);
        if (a[4]) WANT("mask", 4, rows, 4);
    }
#undef WANT
    struct sm37_buffer buffers[6];
    unsigned char *out = NULL;
    for (unsigned i = 0; i < count; ++i) {
        if (want[i].at % want[i].aligned) return refuse(INVALID_VALUE, "%s at %#lx, not a multiple of %u", want[i].name, want[i].at, want[i].aligned);
        unsigned char *host = resolve_dev(c, want[i].at, want[i].bytes);
        if (!host) return refuse(ILLEGAL_ADDRESS, "%s: %lu bytes at %#lx are not in memory of die %d", want[i].name, want[i].bytes, want[i].at, current_ctx);
        if (i && want[i].at < want[0].at + want[0].bytes && want[0].at < want[i].at + want[i].bytes)
            return refuse(INVALID_VALUE, "%s lies in %s, which this launch stores to", want[i].name, want[0].name);
        if (!i) out = host;
        buffers[i] = (struct sm37_buffer){.name = want[i].name, .at = want[i].at, .bytes = want[i].bytes, .in = host};
    }

    // Stores wait beside the memory until the whole launch is over.
    const uint64_t words = want[0].bytes / 4;
    const uint64_t per_vec = code < 0 ? inputs + inputs / 128 : rows;
    const uint64_t stride = code < 0 ? inputs + 128 : rows;
    const uint64_t due = vectors * per_vec;
    uint32_t *stored = malloc(want[0].bytes);
    uint8_t *seen = calloc(words, 1);
    if (!stored || !seen) _exit(97);
    buffers[0].in = NULL;
    buffers[0].out = stored;
    buffers[0].seen = seen;
    char why[SM37_WHY];
    uint64_t steps = sm37_run(&k->program, &bank, (unsigned)blocks, buffers, count, vectors * (10000 + 200 * inputs), NULL, why);
    uint64_t done = 0;
    for (uint64_t i = 0; i < words; ++i) done += seen[i];
    // For single input, all `per_vec` words from 0. For paired input, each vector writes `per_vec` words at 0 and `stride`,
    // leaving `128 - inputs / 128` unwritten gap words in between when inputs < 16384.
    int whole = steps && done == due && !memchr(seen, 0, per_vec) && (vectors == 1 || !memchr(seen + stride, 0, per_vec));
    if (!whole) {
        free(stored);
        free(seen);
        if (steps) snprintf(why, sizeof why, "stored %lu words of %lu", done, due);
        dprintf(2, "fake libcuda: %s on die %d: %s\n", name, current_ctx, why);
        return refuse(LAUNCH_FAILED, "%s", why);
    }
    ++blood_launches;
    if (flip.wanted && !flip.done && (flip.launch ? flip.launch == blood_launches : code == 0)) {
        if (flip.word >= words || !seen[flip.word]) malformed_in("FAKE_CUDA_FLIP, the output has fewer words");
        stored[flip.word] ^= 1u << flip.bit;
        flip.done = 1;
        say("  flipped bit %u of word %u", flip.bit, flip.word);
    }
    for (uint64_t v = 0; v < vectors; ++v) {
        for (uint64_t i = 0; i < per_vec; ++i) {
            uint64_t idx = v * stride + i;
            if (code < 0 || (int64_t)idx != env_skip_row) memcpy(out + 4 * idx, &stored[idx], 4);
        }
    }
    // An apparently successful launch that returned a finite but incorrect result.
    const float bad = 1e20f;
    if (code >= 0 && getenv("FAKE_CUDA_BAD_RESULT")) memcpy(out, &bad, 4);
    char landed[65];
    if (vectors == 2 && code < 0) {
        uint32_t *packed_out = malloc(4 * due);
        if (!packed_out) _exit(97);
        memcpy(packed_out, out, 4 * per_vec);
        memcpy(packed_out + per_vec, out + 4 * stride, 4 * per_vec);
        sm37_sha256((const unsigned char *)packed_out, 4 * due, landed);
        free(packed_out);
    } else {
        sm37_sha256(out, 4 * due, landed);
    }
    say("  blood launch=%u die=%d func=%s grid=%lu code=%s instructions=%lu stored=%lu output=%s",
        blood_launches, current_ctx, name, blocks, k->sha256, steps, done, landed);
    free(stored);
    free(seen);
    if (s) s->issued_seq += 1;
    return end(OK);
}
#endif

static CUresult run_fork_test(struct die_ctx *c, const char *name, CUstream stream, void **params) {
    struct stream_slot *s = find_stream(c, stream);
    NEED(s != NULL && params && params[0] && params[1], INVALID_VALUE);
    uint64_t addr = 0, val = 0;
    memcpy(&addr, params[0], 8);
    memcpy(&val, params[1], 8);
    uint32_t *cell = (uint32_t *)resolve_dev(c, addr, 4);
    NEED(cell != NULL, ILLEGAL_ADDRESS);
    if (!strcmp(name, "side_mark")) {
        NEED(s->waited_event != 0, INVALID_VALUE);
        *cell = (uint32_t)val;
        c->side_ran = 1;
        return end(OK);
    }
    NEED(s->waited_event != 0 && c->side_ran, INVALID_VALUE);
    *cell = *cell + (uint32_t)val;
    c->side_ran = 0;
    return end(OK);
}

CUresult cuLaunchKernel(CUfunction function, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                        unsigned block_x, unsigned block_y, unsigned block_z,
                        unsigned shared_bytes, CUstream stream, void **params, void **extra) {
    struct fn_slot *f = (ready && current_ctx >= 0 && current_ctx < 2 && ctxs[current_ctx].live)
                            ? find_func(&ctxs[current_ctx], function)
                            : NULL;
    int packed = f && !strncmp(f->name, "fitq_s30_", 9);
    int input = f && !strcmp(f->name, packed ? "fitq_s30_input" : "fitq_input");
    int code = f ? fitq_code_from_name(f->name) : -1;
    int pair_input = f && !strcmp(f->name, "fitq_input2");
    int pair_code = f ? fitq_pair_code_from_name(f->name) : -1;
    int is_pair = pair_input || pair_code >= 0;
    int compat_input = f && !strcmp(f->name, "fitq_compat_input");
    int compat_code = f ? fitq_compat_code_from_name(f->name) : -1;
    int compat_pair_input = f && !strcmp(f->name, "fitq_compat_input2");
    int compat_pair_code = f ? fitq_compat_pair_code_from_name(f->name) : -1;
    int is_compat = compat_input || compat_code >= 0;
    int is_compat_pair = compat_pair_input || compat_pair_code >= 0;
    if (f && (input || code >= 0 || is_pair || is_compat || is_compat_pair ||
              !strcmp(f->name, "side_mark") || !strcmp(f->name, "main_combine"))) {
        CALL("cuLaunchKernel die=%d func=%s grid=%u,%u,%u block=%u,%u,%u shared=%u stream=%#lx extra=%#lx",
             current_ctx, f->name, grid_x, grid_y, grid_z, block_x, block_y, block_z,
             shared_bytes, (uint64_t)(uintptr_t)stream, (uint64_t)(uintptr_t)extra);
        NEED_CONTEXT;
        NEED(extra == NULL, INVALID_VALUE);
        NEED(block_x * block_y * block_z <= (unsigned)f->max_threads, INVALID_VALUE);
        struct stream_slot *s = stream != NULL ? find_stream(&ctxs[current_ctx], stream) : NULL;
        if (stream != NULL) NEED(s != NULL, INVALID_HANDLE);
#ifdef K80_BLOOD_CUBIN
        const struct mod_slot *m = module_of(&ctxs[current_ctx], f);
        if (m && m->kind == BLOOD) {
            if (!input && code < 0)
                return refuse(INVALID_IMAGE, "%s is not a default single Blood kernel", f->name);
            return run_blood(&ctxs[current_ctx], s, blood, code, 1, f->name, (unsigned[]){grid_x, grid_y, grid_z}, (unsigned[]){block_x, block_y, block_z},
                             shared_bytes, params);
        }
#ifdef K80_BLOOD_PAIRED_CUBIN
        if (m && m->kind == BLOOD_PAIRED) {
            if (!input && code < 0 && !is_pair)
                return refuse(INVALID_IMAGE, "%s is not a default Blood kernel", f->name);
            const struct sm37_kernel *tbl = is_pair ? &blood_paired[10] : blood_paired;
            int kc = is_pair ? pair_code : code;
            unsigned vecs = is_pair ? 2 : 1;
            return run_blood(&ctxs[current_ctx], s, tbl, kc, vecs, f->name, (unsigned[]){grid_x, grid_y, grid_z}, (unsigned[]){block_x, block_y, block_z},
                             shared_bytes, params);
        }
#endif
#ifdef K80_BLOOD_COMPAT_CUBIN
        if (m && m->kind == BLOOD_COMPAT) {
            if (!is_compat)
                return refuse(INVALID_IMAGE, "%s is not a Blood single compat kernel", f->name);
            return run_blood(&ctxs[current_ctx], s, blood_compat, compat_code, 1, f->name, (unsigned[]){grid_x, grid_y, grid_z}, (unsigned[]){block_x, block_y, block_z},
                             shared_bytes, params);
        }
#endif
#ifdef K80_BLOOD_COMPAT_PAIRED_CUBIN
        if (m && m->kind == BLOOD_COMPAT_PAIRED) {
            if (!is_compat && !is_compat_pair)
                return refuse(INVALID_IMAGE, "%s is not a Blood compat kernel", f->name);
            const struct sm37_kernel *tbl = is_compat_pair ? &blood_compat_paired[10] : blood_compat_paired;
            int kc = is_compat_pair ? compat_pair_code : compat_code;
            unsigned vecs = is_compat_pair ? 2 : 1;
            return run_blood(&ctxs[current_ctx], s, tbl, kc, vecs, f->name, (unsigned[]){grid_x, grid_y, grid_z}, (unsigned[]){block_x, block_y, block_z},
                             shared_bytes, params);
        }
#endif
        if (is_pair || is_compat || is_compat_pair || ((input || code >= 0) && (!m || m->kind != REVIEWED)))
            return refuse(INVALID_IMAGE, "%s is from an image that this build knows no reference for", f->name);
#else
        if (is_pair || is_compat || is_compat_pair) return end(INVALID_IMAGE);
#endif
        if (s) s->issued_seq += 1;
        if (input)
            return run_fitq_input(&ctxs[current_ctx], packed, grid_x, grid_y, grid_z, block_x, block_y, block_z, shared_bytes, params);
        if (code >= 0)
            return run_fitq_project(&ctxs[current_ctx], code, packed, grid_x, grid_y, grid_z, block_x, block_y, block_z, shared_bytes, params);
        return run_fork_test(&ctxs[current_ctx], f->name, stream, params);
    }

    uint64_t q = 0, x = 0, out = 0;
    float scale_f = 0.0f;
    uint32_t scale_bits = 0;
    if (params && params[0] && params[1] && params[2] && params[3]) {
        memcpy(&q, params[0], 8);
        memcpy(&scale_f, params[1], 4);
        memcpy(&scale_bits, params[1], 4);
        memcpy(&x, params[2], 8);
        memcpy(&out, params[3], 8);
    }
    CALL("cuLaunchKernel function=%#lx grid=%u,%u,%u block=%u,%u,%u shared=%u stream=%#lx extra=%#lx "
         "q=%#lx scale=%#x x=%#lx out=%#lx",
         (uint64_t)(uintptr_t)function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
         shared_bytes, (uint64_t)(uintptr_t)stream, (uint64_t)(uintptr_t)extra,
         q, scale_bits, x, out);
    NEED_CONTEXT;
    NEED(f != NULL, INVALID_HANDLE);
    int op = pointwise_op_from_name(f->name);
    NEED(op >= 0, NOT_FOUND);
    NEED(params && params[0] && params[1] && params[2] && params[3], INVALID_VALUE);
    NEED(grid_x == 1 && grid_y == 1 && grid_z == 1 && block_x && block_x <= 1024 &&
         block_y == 1 && block_z == 1 && !shared_bytes && !extra, INVALID_VALUE);
    struct die_ctx *c = &ctxs[current_ctx];
    NEED(!c->pw_pending, INVALID_VALUE);
    struct stream_slot *s = stream ? find_stream(c, stream) : NULL;
    NEED(!stream || s, INVALID_HANDLE);
    c->pw_stream = stream;
    c->pw_seq = s ? ++s->issued_seq : 0;
    c->pw_pending = 1;
    c->pw_op = op;
    c->pw_job.q = q;
    c->pw_job.scale = scale_f;
    c->pw_job.x = x;
    c->pw_job.out = out;
    c->pw_job.n = block_x;
    return end(OK);
}

#define OLD(name) int name(void) { say("old " #name); return 999; }
OLD(cuCtxCreate)
OLD(cuCtxDestroy)
OLD(cuMemAlloc)
OLD(cuMemFree)
OLD(cuMemAllocHost)
OLD(cuMemGetInfo)
OLD(cuMemcpyHtoD)
OLD(cuMemcpyDtoH)
OLD(cuMemcpyHtoDAsync)
OLD(cuMemcpyDtoHAsync)
OLD(cuMemcpy2DAsync)
OLD(cuStreamDestroy)
OLD(cuEventDestroy)
