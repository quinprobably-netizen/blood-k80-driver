#!/usr/bin/env bash
# Read the 31 CUDA Driver API signatures and 24 NVML signatures from NVIDIA's own CUDA 11.4.3 headers,
# verify all enum constants and CUDA_MEMCPY2D layout offsets, and compare against abi.txt and nvml_abi.txt.
#   abi.sh           compare
#   abi.sh --write   replace abi.txt and nvml_abi.txt
# Needs the local CUDA 11.4.3 image. Runs with no network and no device nodes.
set -euo pipefail
# Keep signature ordering identical under the desktop and queue locales.
export LC_ALL=C
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$HOME/.cache/tmp/k80-abi.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

podman run --pull=never --rm --network=none --cap-drop=all --security-opt=no-new-privileges \
  --entrypoint /bin/cat docker.io/nvidia/cuda:11.4.3-devel-ubuntu20.04 \
  /usr/local/cuda-11.4/targets/x86_64-linux/include/cuda.h > "$work/cuda.h"

podman run --pull=never --rm --network=none --cap-drop=all --security-opt=no-new-privileges \
  --entrypoint /bin/cat docker.io/nvidia/cuda:11.4.3-devel-ubuntu20.04 \
  /usr/local/cuda-11.4/targets/x86_64-linux/include/nvml.h > "$work/nvml.h"

# Plain API names on purpose: the headers' own version macros must turn them into exported _v2 names.
cat > "$work/use_cuda.c" <<'C'
#include "cuda.h"
#include <stddef.h>

_Static_assert(CUDA_VERSION == 11040, "CUDA 11.4");
_Static_assert(CUDA_SUCCESS == 0, "success");
_Static_assert(CUDA_ERROR_NOT_READY == 600, "not ready");
_Static_assert(CUDA_ERROR_UNKNOWN == 999, "unknown");
_Static_assert(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK == 1, "thread limit");
_Static_assert(CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X == 2, "block limit");
_Static_assert(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID == 33, "pci bus");
_Static_assert(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR == 75, "major");
_Static_assert(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR == 76, "minor");
_Static_assert(CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK == 0, "func max threads");
_Static_assert(CU_CTX_SCHED_AUTO == 0, "ctx auto");
_Static_assert(CU_CTX_SCHED_SPIN == 1, "ctx spin");
_Static_assert(CU_STREAM_NON_BLOCKING == 1, "stream non-blocking");
_Static_assert(CU_EVENT_DISABLE_TIMING == 2, "event disable timing");
_Static_assert(CU_MEMORYTYPE_HOST == 1, "mem host");
_Static_assert(CU_MEMORYTYPE_DEVICE == 2, "mem device");

_Static_assert(sizeof(CUDA_MEMCPY2D) == 128, "CUDA_MEMCPY2D size");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcXInBytes) == 0, "srcXInBytes");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcY) == 8, "srcY");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcMemoryType) == 16, "srcMemoryType");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcHost) == 24, "srcHost");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcDevice) == 32, "srcDevice");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcArray) == 40, "srcArray");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcPitch) == 48, "srcPitch");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstXInBytes) == 56, "dstXInBytes");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstY) == 64, "dstY");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstMemoryType) == 72, "dstMemoryType");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstHost) == 80, "dstHost");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstDevice) == 88, "dstDevice");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstArray) == 96, "dstArray");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstPitch) == 104, "dstPitch");
_Static_assert(offsetof(CUDA_MEMCPY2D, WidthInBytes) == 112, "WidthInBytes");
_Static_assert(offsetof(CUDA_MEMCPY2D, Height) == 120, "Height");

void *use_cuda[] = {
    cuInit, cuDeviceGetCount, cuDeviceGet, cuDeviceGetAttribute,
    cuCtxCreate, cuCtxDestroy, cuCtxSetCurrent, cuCtxSynchronize,
    cuModuleLoad, cuModuleLoadData, cuModuleUnload, cuModuleGetFunction,
    cuFuncGetAttribute, cuMemGetInfo, cuMemAlloc, cuMemFree,
    cuMemAllocHost, cuMemFreeHost,
    cuMemcpyHtoD, cuMemcpyDtoH, cuMemcpyHtoDAsync, cuMemcpyDtoHAsync, cuMemcpy2DAsync,
    cuStreamCreate, cuStreamDestroy, cuStreamWaitEvent,
    cuEventCreate, cuEventDestroy, cuEventRecord, cuEventQuery,
    cuLaunchKernel
};
C

cat > "$work/use_nvml.c" <<'C'
#include "nvml.h"

_Static_assert(NVML_SUCCESS == 0, "nvml success");
_Static_assert(NVML_TEMPERATURE_GPU == 0, "temp gpu");
_Static_assert(NVML_CLOCK_GRAPHICS == 0, "clk gr");
_Static_assert(NVML_CLOCK_MEM == 2, "clk mem");
_Static_assert(NVML_MEMORY_ERROR_TYPE_CORRECTED == 0, "ecc corr");
_Static_assert(NVML_MEMORY_ERROR_TYPE_UNCORRECTED == 1, "ecc uncorr");
_Static_assert(NVML_VOLATILE_ECC == 0, "volatile ecc");
_Static_assert(NVML_AGGREGATE_ECC == 1, "aggregate ecc");
_Static_assert(NVML_MEMORY_LOCATION_DEVICE_MEMORY == 2, "dram location");

void *use_nvml[] = {
    nvmlInit, nvmlShutdown,
    nvmlDeviceGetHandleByIndex, nvmlDeviceGetHandleByPciBusId,
    nvmlDeviceGetTemperature, nvmlDeviceGetPowerUsage, nvmlDeviceGetEnforcedPowerLimit,
    nvmlDeviceGetClockInfo, nvmlDeviceGetTotalEccErrors, nvmlDeviceGetMemoryErrorCounter,
    nvmlDeviceGetRetiredPagesPendingStatus,
    nvmlDeviceGetMemoryInfo, nvmlDeviceGetComputeRunningProcesses, nvmlDeviceGetUtilizationRates,
    nvmlDeviceGetPerformanceState, nvmlDeviceGetCurrentClocksThrottleReasons, nvmlDeviceGetEccMode,
    nvmlDeviceGetApplicationsClock, nvmlDeviceGetCurrPcieLinkGeneration, nvmlDeviceGetCurrPcieLinkWidth,
    nvmlDeviceGetUUID, nvmlDeviceGetName, nvmlSystemGetDriverVersion, nvmlDeviceGetRetiredPages
};
C

env -u SSH_AUTH_SOCK bwrap --ro-bind / / --dev /dev --proc /proc --bind "$work" "$work" \
  --unshare-net --die-with-parent --chdir "$work" \
  /usr/bin/clang -S -emit-llvm -w -o use_cuda.ll use_cuda.c

env -u SSH_AUTH_SOCK bwrap --ro-bind / / --dev /dev --proc /proc --bind "$work" "$work" \
  --unshare-net --die-with-parent --chdir "$work" \
  /usr/bin/clang -S -emit-llvm -w -o use_nvml.ll use_nvml.c

{
  echo "# clang's reading of cuda.h from CUDA 11.4.3, sha256 $(sha256sum < "$work/cuda.h" | cut -d' ' -f1)"
  echo "# symbol, result, parameters. ptr covers opaque handles as well as out-parameters."
  python3 -IB "$here/signatures.py" --prefix=cu "$work/use_cuda.ll" | sort
} > "$work/abi.txt"

{
  echo "# clang's reading of nvml.h from CUDA 11.4.3, sha256 $(sha256sum < "$work/nvml.h" | cut -d' ' -f1)"
  echo "# symbol, result, parameters. ptr covers opaque handles as well as out-parameters."
  python3 -IB "$here/signatures.py" --prefix=nvml "$work/use_nvml.ll" | sort
} > "$work/nvml_abi.txt"

if [ "${1:-}" = --write ]; then
  cp "$work/abi.txt" "$here/abi.txt"
  cp "$work/nvml_abi.txt" "$here/nvml_abi.txt"
fi
diff -u "$here/abi.txt" "$work/abi.txt"
diff -u "$here/nvml_abi.txt" "$work/nvml_abi.txt"
echo "abi.txt (31 CUDA symbols + CUDA_MEMCPY2D layout) and nvml_abi.txt (24 NVML symbols) match CUDA 11.4.3 headers"
