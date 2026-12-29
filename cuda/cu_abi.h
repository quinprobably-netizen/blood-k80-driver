// The 31 Driver API entries this project imports, for 64-bit Linux and CUDA 11.4 (driver 470).
// Covers all 24 symbols used by the dual-die FITQ2 worker, 4 pointwise compatibility symbols,
// and 3 explicit teardown symbols. abi.txt holds the same signatures as clang reads them from
// NVIDIA's own cuda.h.
//
// The _v2 names are part of the ABI. The library also exports several without a suffix, which
// take 32-bit device addresses or legacy structs. Never use them.
#ifndef K80_CU_ABI_H
#define K80_CU_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef int32_t CUresult;
typedef int32_t CUdevice;
typedef uint64_t CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;
typedef struct CUarray_st *CUarray;

typedef struct CUDA_MEMCPY2D_st {
    size_t srcXInBytes;
    size_t srcY;
    int32_t srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes;
    size_t dstY;
    int32_t dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes;
    size_t Height;
} CUDA_MEMCPY2D_v2;

_Static_assert(sizeof(void *) == 8, "64-bit host pointers");
_Static_assert(sizeof(size_t) == 8, "64-bit sizes");
_Static_assert(sizeof(unsigned) == 4, "32-bit dimensions and flags");
_Static_assert(sizeof(CUDA_MEMCPY2D_v2) == 128, "CUDA_MEMCPY2D_v2 size");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcXInBytes) == 0, "srcXInBytes");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcY) == 8, "srcY");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcMemoryType) == 16, "srcMemoryType");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcHost) == 24, "srcHost");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcDevice) == 32, "srcDevice");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcArray) == 40, "srcArray");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, srcPitch) == 48, "srcPitch");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstXInBytes) == 56, "dstXInBytes");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstY) == 64, "dstY");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstMemoryType) == 72, "dstMemoryType");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstHost) == 80, "dstHost");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstDevice) == 88, "dstDevice");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstArray) == 96, "dstArray");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, dstPitch) == 104, "dstPitch");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, WidthInBytes) == 112, "WidthInBytes");
_Static_assert(offsetof(CUDA_MEMCPY2D_v2, Height) == 120, "Height");

CUresult cuInit(unsigned flags);
CUresult cuDeviceGetCount(int *count);
CUresult cuDeviceGet(CUdevice *device, int ordinal);
CUresult cuDeviceGetAttribute(int *value, int attribute, CUdevice device);
CUresult cuCtxCreate_v2(CUcontext *context, unsigned flags, CUdevice device);
CUresult cuCtxDestroy_v2(CUcontext context);
CUresult cuCtxSetCurrent(CUcontext context);
CUresult cuCtxSynchronize(void);
CUresult cuModuleLoad(CUmodule *module, const char *fname);
CUresult cuModuleLoadData(CUmodule *module, const void *image);
CUresult cuModuleUnload(CUmodule module);
CUresult cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name);
CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc);
CUresult cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes);
CUresult cuMemAlloc_v2(CUdeviceptr *address, size_t bytes);
CUresult cuMemFree_v2(CUdeviceptr address);
CUresult cuMemAllocHost_v2(void **pp, size_t bytesize);
CUresult cuMemFreeHost(void *p);
CUresult cuMemcpyHtoD_v2(CUdeviceptr to, const void *from, size_t bytes);
CUresult cuMemcpyDtoH_v2(void *to, CUdeviceptr from, size_t bytes);
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr to, const void *from, size_t bytes, CUstream stream);
CUresult cuMemcpyDtoHAsync_v2(void *to, CUdeviceptr from, size_t bytes, CUstream stream);
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D_v2 *pCopy, CUstream stream);
CUresult cuStreamCreate(CUstream *phStream, unsigned flags);
CUresult cuStreamDestroy_v2(CUstream hStream);
CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned flags);
CUresult cuEventCreate(CUevent *phEvent, unsigned flags);
CUresult cuEventDestroy_v2(CUevent hEvent);
CUresult cuEventRecord(CUevent hEvent, CUstream hStream);
CUresult cuEventQuery(CUevent hEvent);
CUresult cuLaunchKernel(CUfunction function, unsigned grid_x, unsigned grid_y, unsigned grid_z,
                        unsigned block_x, unsigned block_y, unsigned block_z,
                        unsigned shared_bytes, CUstream stream, void **params, void **extra);

#endif
