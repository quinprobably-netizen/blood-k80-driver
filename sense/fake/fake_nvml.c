// A libnvidia-ml.so.1 that answers for a healthy Tesla K80 without touching any device.
//
//   FAKE_NVML_LOG    file that gets one line per call
//   FAKE_NVML_LOOK   active (default), loaded (idle with Qwen in memory) or vacant
//   FAKE_NVML_SET    comma-separated DIE.KEY=VALUE changes, see `keys` below, and driver=TEXT
//   FAKE_NVML_TRACE  file of "C0 MW0 C1 MW1" lines, one per sample. The last line repeats
//   FAKE_NVML_FAULT  SYMBOL:NTH:MODE[:CODE]. The nth call of SYMBOL is refused with CODE, answers success
//                    without writing (hollow), stalls for CODE milliseconds (delay), or never returns (hang)
//
// k80_fake_nvml is the lock that sense/smoke needs to start. No NVIDIA library has it.
#define _GNU_SOURCE
#include "../nvml/nvml_abi.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define EXPORT __attribute__((visibility("default")))
enum { INVALID_ARGUMENT = 2, INSUFFICIENT_SIZE = 7, UNINITIALIZED = 1 };
enum { DIES = 2, PIDS = 8 };

// Handles above 4 GiB, so a binding that cuts them to 32 bits fails.
#define HANDLE(i) (UINT64_C(0x7e55000000001000) + (uint64_t)(i) * 0x100)

struct die {
    unsigned long long temp, power, limit, gr, mem, appgr, appmem, vcorr, vunc, acorr, aunc;
    unsigned long long eccmode, eccpend, sbe, dbe, pending, used, util, pstate, throttle, gen, width;
    unsigned pids[PIDS];
    unsigned npids;
    unsigned next_pids[PIDS];
    unsigned next_npids;
    int has_next_pids;
    char name[64], uuid[96], bus[32];
};

static struct die dies[DIES];
static char driver[80] = "470.256.02";
static int ready, started, samples;

static const struct { const char *key; size_t at; } keys[] = {
#define KEY(k) {#k, offsetof(struct die, k)}
    KEY(temp), KEY(power), KEY(limit), KEY(gr), KEY(mem), KEY(appgr), KEY(appmem), KEY(vcorr), KEY(vunc),
    KEY(acorr), KEY(aunc), KEY(eccmode), KEY(eccpend), KEY(sbe), KEY(dbe), KEY(pending), KEY(used), KEY(util),
    KEY(pstate), KEY(throttle), KEY(gen), KEY(width),
};

static void die_out(const char *why) {
    fprintf(stderr, "fake nvml: %s\n", why);
    _exit(99);
}

static void change(char *item) {
    char *eq = strchr(item, '=');
    if (!eq) die_out("FAKE_NVML_SET");
    *eq = 0;
    const char *value = eq + 1;
    if (strcmp(item, "driver") == 0) {
        snprintf(driver, sizeof driver, "%s", value);
        return;
    }
    if ((item[0] != '0' && item[0] != '1') || item[1] != '.') die_out("FAKE_NVML_SET die");
    struct die *d = &dies[item[0] - '0'];
    const char *key = item + 2;
    if (strcmp(key, "name") == 0) { snprintf(d->name, sizeof d->name, "%s", value); return; }
    if (strcmp(key, "uuid") == 0) { snprintf(d->uuid, sizeof d->uuid, "%s", value); return; }
    if (strcmp(key, "bus") == 0) { snprintf(d->bus, sizeof d->bus, "%s", value); return; }
    if (strcmp(key, "pids") == 0) {
        d->npids = 0;
        for (char *p = (char *)value; *p && d->npids < PIDS; ) {
            d->pids[d->npids++] = (unsigned)strtoul(p, &p, 10);
            if (*p == '+') ++p;
        }
        return;
    }
    if (strcmp(key, "pids_next") == 0) {
        d->next_npids = 0;
        d->has_next_pids = 1;
        for (char *p = (char *)value; *p && d->next_npids < PIDS; ) {
            d->next_pids[d->next_npids++] = (unsigned)strtoul(p, &p, 10);
            if (*p == '+') ++p;
        }
        return;
    }
    for (size_t i = 0; i < sizeof keys / sizeof *keys; ++i) {
        if (strcmp(key, keys[i].key) == 0) {
            *(unsigned long long *)((char *)d + keys[i].at) = strtoull(value, NULL, 0);
            return;
        }
    }
    die_out(key);
}

static void setup(void) {
    if (ready) return;
    ready = 1;
    const char *look = getenv("FAKE_NVML_LOOK");
    int loaded = look && strcmp(look, "loaded") == 0, vacant = look && strcmp(look, "vacant") == 0;
    dies[0] = (struct die){.temp = 49, .power = 82000, .limit = 103000, .name = "Tesla K80", .bus = "00000000:03:00.0",
                           .uuid = "GPU-00000000-0000-0000-0000-000000000000"};
    dies[1] = (struct die){.temp = 42, .power = 95000, .limit = 117000, .name = "Tesla K80", .bus = "00000000:04:00.0",
                           .uuid = "GPU-00000000-0000-0000-0000-000000000001",
                           .vcorr = 1, .acorr = 1283, .aunc = 161, .sbe = 1, .dbe = 7};
    for (int i = 0; i < DIES; ++i) {
        struct die *d = &dies[i];
        d->appgr = d->gr = 562;
        d->appmem = d->mem = 2505;
        d->eccmode = d->eccpend = 1;
        d->gen = 3;
        d->width = 16;
        d->util = 90;
        d->used = UINT64_C(11000) << 20;
        d->throttle = 0x2;  // the application clock setting, which is always on at 562 MHz
        d->npids = 2;
        d->pids[0] = 4100;
        d->pids[1] = 4242;
        if (loaded || vacant) {
            d->util = 0;
            d->power = i ? 71600 : 57300;
            d->throttle = 0x1;
        }
        if (vacant) {
            d->used = 0;
            d->npids = 0;
            d->pstate = 8;
            d->gr = d->mem = 324;
            d->gen = 1;
        }
    }
    const char *set = getenv("FAKE_NVML_SET");
    if (set) {
        char *copy = strdup(set), *rest = copy, *item;
        while ((item = strsep(&rest, ",")) != NULL) if (*item) change(item);
        free(copy);
    }
}

static void trace(void) {
    const char *path = getenv("FAKE_NVML_TRACE");
    if (!path) return;
    FILE *f = fopen(path, "r");
    if (!f) die_out("FAKE_NVML_TRACE");
    unsigned long long t0, p0, t1, p1;
    for (int i = 0; i <= samples && fscanf(f, "%llu %llu %llu %llu", &t0, &p0, &t1, &p1) == 4; ++i) {
        dies[0].temp = t0;
        dies[0].power = p0;
        dies[1].temp = t1;
        dies[1].power = p1;
    }
    fclose(f);
    ++samples;
}

static struct die *find(nvmlDevice_t device) {
    for (int i = 0; i < DIES; ++i)
        if ((uint64_t)(uintptr_t)device == HANDLE(i)) return &dies[i];
    return NULL;
}

// Logs the call, then applies FAKE_NVML_FAULT. 0 go on, -1 return success without writing, else the code.
__attribute__((format(printf, 2, 3))) static int enter(const char *symbol, const char *format, ...) {
    setup();
    const char *path = getenv("FAKE_NVML_LOG");
    if (path) {
        FILE *f = fopen(path, "a");
        if (!f) die_out("FAKE_NVML_LOG");
        fprintf(f, "%s ", symbol);
        va_list args;
        va_start(args, format);
        vfprintf(f, format, args);
        va_end(args);
        fputc('\n', f);
        fclose(f);
    }
    const char *fault = getenv("FAKE_NVML_FAULT");
    char name[64], mode[16];
    int nth, code = 0;
    if (fault && sscanf(fault, "%63[^:]:%d:%15[^:]:%d", name, &nth, mode, &code) >= 3 && strcmp(name, symbol) == 0) {
        static int seen;
        if (++seen == nth) {
            if (strcmp(mode, "sbe") == 0) {
                ++dies[1].vcorr;
                ++dies[1].acorr;
                return 0;
            }
            if (strcmp(mode, "delay") == 0 && code > 0 && code <= 10000) {
                if (usleep((unsigned)code * 1000) != 0) die_out("NVML delay interrupted");
                return 0;
            }
            if (strcmp(mode, "hang") == 0) for (;;) pause();
            if (strcmp(mode, "hollow") == 0) return -1;
            if (strcmp(mode, "refuse") == 0) return code;
            die_out("FAKE_NVML_FAULT");
        }
    }
    if (!started && strcmp(symbol, "nvmlInit_v2") != 0) return UNINITIALIZED;
    return 0;
}

#define ENTER(symbol, ...)                         \
    do {                                           \
        int rc_ = enter(#symbol, __VA_ARGS__);     \
        if (rc_ != 0) return rc_ == -1 ? 0 : rc_;  \
    } while (0)
#define DIE_CALL(symbol, out, ...)                 \
    ENTER(symbol, __VA_ARGS__);                    \
    struct die *d = find(device);                  \
    if (!d || !(out)) return INVALID_ARGUMENT
#define AT ((unsigned long long)(uintptr_t)device)

static nvmlReturn_t put_text(char *to, unsigned int length, const char *text) {
    if (length <= strlen(text)) return INSUFFICIENT_SIZE;
    strcpy(to, text);
    return 0;
}

EXPORT int32_t k80_fake_nvml(void) { return 1; }

EXPORT nvmlReturn_t nvmlInit_v2(void) {
    ENTER(nvmlInit_v2, "-");
    started = 1;
    return 0;
}

EXPORT nvmlReturn_t nvmlShutdown(void) {
    ENTER(nvmlShutdown, "-");
    started = 0;
    return 0;
}

EXPORT nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length) {
    ENTER(nvmlSystemGetDriverVersion, "length=%u", length);
    return version ? put_text(version, length, driver) : INVALID_ARGUMENT;
}

EXPORT nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device) {
    ENTER(nvmlDeviceGetHandleByIndex_v2, "index=%u", index);
    if (index >= DIES || !device) return INVALID_ARGUMENT;
    *device = (nvmlDevice_t)(uintptr_t)HANDLE(index);
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char *bus, nvmlDevice_t *device) {
    ENTER(nvmlDeviceGetHandleByPciBusId_v2, "bus=%s", bus ? bus : "null");
    if (!bus || !device) return INVALID_ARGUMENT;
    for (int i = 0; i < DIES; ++i) {
        if (strcmp(bus, dies[i].bus) == 0) {
            *device = (nvmlDevice_t)(uintptr_t)HANDLE(i);
            return 0;
        }
    }
    return 6;
}

EXPORT nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length) {
    DIE_CALL(nvmlDeviceGetName, name, "device=%llx length=%u", AT, length);
    return put_text(name, length, d->name);
}

EXPORT nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length) {
    DIE_CALL(nvmlDeviceGetUUID, uuid, "device=%llx length=%u", AT, length);
    return put_text(uuid, length, d->uuid);
}

EXPORT nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, int sensor, unsigned int *celsius) {
    DIE_CALL(nvmlDeviceGetTemperature, celsius, "device=%llx sensor=%d", AT, sensor);
    if (sensor != 0) return INVALID_ARGUMENT;
    if (d == &dies[0]) trace();
    *celsius = (unsigned)d->temp;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int *milliwatts) {
    DIE_CALL(nvmlDeviceGetPowerUsage, milliwatts, "device=%llx", AT);
    *milliwatts = (unsigned)d->power;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t device, unsigned int *milliwatts) {
    DIE_CALL(nvmlDeviceGetEnforcedPowerLimit, milliwatts, "device=%llx", AT);
    *milliwatts = (unsigned)d->limit;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, int clock, unsigned int *mhz) {
    DIE_CALL(nvmlDeviceGetClockInfo, mhz, "device=%llx clock=%d", AT, clock);
    if (clock != 0 && clock != 2) return INVALID_ARGUMENT;
    *mhz = (unsigned)(clock == 0 ? d->gr : d->mem);
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetApplicationsClock(nvmlDevice_t device, int clock, unsigned int *mhz) {
    DIE_CALL(nvmlDeviceGetApplicationsClock, mhz, "device=%llx clock=%d", AT, clock);
    if (clock != 0 && clock != 2) return INVALID_ARGUMENT;
    *mhz = (unsigned)(clock == 0 ? d->appgr : d->appmem);
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetTotalEccErrors(nvmlDevice_t device, int kind, int counter, unsigned long long *count) {
    DIE_CALL(nvmlDeviceGetTotalEccErrors, count, "device=%llx kind=%d counter=%d", AT, kind, counter);
    if (kind < 0 || kind > 1 || counter != 0) return INVALID_ARGUMENT;
    *count = kind ? d->vunc : d->vcorr;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetMemoryErrorCounter(nvmlDevice_t device, int kind, int counter, int location,
                                                    unsigned long long *count) {
    DIE_CALL(nvmlDeviceGetMemoryErrorCounter, count, "device=%llx kind=%d counter=%d location=%d", AT, kind, counter,
             location);
    if (kind < 0 || kind > 1 || counter != 1 || location != 2) return INVALID_ARGUMENT;
    *count = kind ? d->aunc : d->acorr;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetEccMode(nvmlDevice_t device, int *current, int *pending) {
    DIE_CALL(nvmlDeviceGetEccMode, current && pending, "device=%llx", AT);
    *current = (int)d->eccmode;
    *pending = (int)d->eccpend;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetRetiredPages(nvmlDevice_t device, int cause, unsigned int *count,
                                              unsigned long long *addresses) {
    DIE_CALL(nvmlDeviceGetRetiredPages, count, "device=%llx cause=%d room=%u", AT, cause, count ? *count : 0);
    if (cause != 0 && cause != 1) return INVALID_ARGUMENT;
    unsigned long long pages = cause ? d->dbe : d->sbe;
    unsigned int room = *count;
    *count = (unsigned)pages;
    if (pages > room || (pages > 0 && !addresses)) return INSUFFICIENT_SIZE;
    for (unsigned long long i = 0; i < pages; ++i) addresses[i] = 0x100000 + i * 0x10000;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetRetiredPagesPendingStatus(nvmlDevice_t device, int *pending) {
    DIE_CALL(nvmlDeviceGetRetiredPagesPendingStatus, pending, "device=%llx", AT);
    *pending = (int)d->pending;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory) {
    DIE_CALL(nvmlDeviceGetMemoryInfo, memory, "device=%llx", AT);
    *memory = (nvmlMemory_t){UINT64_C(11441) << 20, (UINT64_C(11441) << 20) - d->used, d->used};
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t *rates) {
    DIE_CALL(nvmlDeviceGetUtilizationRates, rates, "device=%llx", AT);
    *rates = (nvmlUtilization_t){(unsigned)d->util, 77};
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int *count,
                                                            nvmlProcessInfo_t *rows) {
    DIE_CALL(nvmlDeviceGetComputeRunningProcesses_v2, count, "device=%llx room=%u", AT, count ? *count : 0);
    unsigned int room = *count;
    *count = d->npids;
    if (d->npids > room || (d->npids > 0 && !rows)) return INSUFFICIENT_SIZE;
    for (unsigned i = 0; i < d->npids; ++i)
        rows[i] = (nvmlProcessInfo_t){d->pids[i], UINT64_C(5500) << 20, 0xffffffff, 0xffffffff};
    if (d->has_next_pids) {
        memcpy(d->pids, d->next_pids, sizeof d->pids);
        d->npids = d->next_npids;
        d->has_next_pids = 0;
    }
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, int *state) {
    DIE_CALL(nvmlDeviceGetPerformanceState, state, "device=%llx", AT);
    *state = (int)d->pstate;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetCurrentClocksThrottleReasons(nvmlDevice_t device, unsigned long long *reasons) {
    DIE_CALL(nvmlDeviceGetCurrentClocksThrottleReasons, reasons, "device=%llx", AT);
    *reasons = d->throttle;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t device, unsigned int *generation) {
    DIE_CALL(nvmlDeviceGetCurrPcieLinkGeneration, generation, "device=%llx", AT);
    *generation = (unsigned)d->gen;
    return 0;
}

EXPORT nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t device, unsigned int *width) {
    DIE_CALL(nvmlDeviceGetCurrPcieLinkWidth, width, "device=%llx", AT);
    *width = (unsigned)d->width;
    return 0;
}
