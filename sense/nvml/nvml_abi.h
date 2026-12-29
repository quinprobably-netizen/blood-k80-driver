// The 24 NVML entries this project imports, for 64-bit Linux, CUDA 11.4.3 and driver 470.
// ../../nvml_abi.txt holds the same signatures as clang reads them from NVIDIA's own nvml.h, and
// sense/check.py compares these structs and enum values with that header field by field.
//
// The _v2 names are part of the ABI. The unsuffixed nvmlDeviceGetComputeRunningProcesses still
// exists in the library and writes 16-byte rows, so a caller expecting 24-byte rows reads garbage.
#ifndef K80_NVML_ABI_H
#define K80_NVML_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef int32_t nvmlReturn_t;
typedef struct nvmlDevice_st *nvmlDevice_t;

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct nvmlUtilization_st {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

typedef struct nvmlProcessInfo_st {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
} nvmlProcessInfo_t;

_Static_assert(sizeof(void *) == 8, "64-bit handles");
_Static_assert(sizeof(unsigned int) == 4, "32-bit counts and enums");
_Static_assert(sizeof(unsigned long long) == 8, "64-bit counters");

_Static_assert(sizeof(nvmlMemory_t) == 24 && _Alignof(nvmlMemory_t) == 8, "nvmlMemory_t size");
_Static_assert(offsetof(nvmlMemory_t, total) == 0, "total");
_Static_assert(offsetof(nvmlMemory_t, free) == 8, "free");
_Static_assert(offsetof(nvmlMemory_t, used) == 16, "used");

_Static_assert(sizeof(nvmlUtilization_t) == 8 && _Alignof(nvmlUtilization_t) == 4, "nvmlUtilization_t size");
_Static_assert(offsetof(nvmlUtilization_t, gpu) == 0, "gpu");
_Static_assert(offsetof(nvmlUtilization_t, memory) == 4, "memory");

_Static_assert(sizeof(nvmlProcessInfo_t) == 24 && _Alignof(nvmlProcessInfo_t) == 8, "nvmlProcessInfo_t size");
_Static_assert(offsetof(nvmlProcessInfo_t, pid) == 0, "pid");
_Static_assert(offsetof(nvmlProcessInfo_t, usedGpuMemory) == 8, "usedGpuMemory");
_Static_assert(offsetof(nvmlProcessInfo_t, gpuInstanceId) == 16, "gpuInstanceId");
_Static_assert(offsetof(nvmlProcessInfo_t, computeInstanceId) == 20, "computeInstanceId");

// NVML's enums are plain C enums, so every enum parameter is a 32-bit integer.
nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlSystemGetDriverVersion(char *version, unsigned int length);
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int index, nvmlDevice_t *device);
nvmlReturn_t nvmlDeviceGetHandleByPciBusId_v2(const char *bus, nvmlDevice_t *device);
nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int length);
nvmlReturn_t nvmlDeviceGetUUID(nvmlDevice_t device, char *uuid, unsigned int length);
nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, int sensor, unsigned int *celsius);
nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t device, unsigned int *milliwatts);
nvmlReturn_t nvmlDeviceGetEnforcedPowerLimit(nvmlDevice_t device, unsigned int *milliwatts);
nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, int clock, unsigned int *mhz);
nvmlReturn_t nvmlDeviceGetApplicationsClock(nvmlDevice_t device, int clock, unsigned int *mhz);
nvmlReturn_t nvmlDeviceGetTotalEccErrors(nvmlDevice_t device, int kind, int counter, unsigned long long *count);
nvmlReturn_t nvmlDeviceGetMemoryErrorCounter(nvmlDevice_t device, int kind, int counter, int location,
                                             unsigned long long *count);
nvmlReturn_t nvmlDeviceGetEccMode(nvmlDevice_t device, int *current, int *pending);
nvmlReturn_t nvmlDeviceGetRetiredPages(nvmlDevice_t device, int cause, unsigned int *count,
                                       unsigned long long *addresses);
nvmlReturn_t nvmlDeviceGetRetiredPagesPendingStatus(nvmlDevice_t device, int *pending);
nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, nvmlMemory_t *memory);
nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t device, nvmlUtilization_t *rates);
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v2(nvmlDevice_t device, unsigned int *count,
                                                     nvmlProcessInfo_t *rows);
nvmlReturn_t nvmlDeviceGetPerformanceState(nvmlDevice_t device, int *state);
nvmlReturn_t nvmlDeviceGetCurrentClocksThrottleReasons(nvmlDevice_t device, unsigned long long *reasons);
nvmlReturn_t nvmlDeviceGetCurrPcieLinkGeneration(nvmlDevice_t device, unsigned int *generation);
nvmlReturn_t nvmlDeviceGetCurrPcieLinkWidth(nvmlDevice_t device, unsigned int *width);

#endif
