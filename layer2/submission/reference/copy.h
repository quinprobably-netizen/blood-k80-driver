/* What uvm_kepler_ce.c of NVIDIA's driver needs of the rest of that driver, for copy.c. The push buffer is an array of this process. */
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#include "nvtypes.h"
#include "nvmisc.h"

#define UVM_ASSERT(x) do { if (!(x)) { fprintf(stderr, "refused: %s\n", #x); exit(1); } } while (0)
#define UVM_ASSERT_MSG(x, ...) do { if (!(x)) { fprintf(stderr, "refused: %s: ", #x); fprintf(stderr, __VA_ARGS__); exit(1); } } while (0)
#define BUILD_BUG_ON(x) _Static_assert(!(x), #x)
#define min(a, b) ((a) < (b) ? (a) : (b))
#define UVM_MAX_PUSH_SIZE 4096
#define NvOffset_HI32(n) ((NvU32)((NvU64)(n) >> 32))
#define NvOffset_LO32(n) ((NvU32)(n))
#define uvm_global_is_suspended() false

typedef enum { UVM_APERTURE_VID, UVM_APERTURE_SYS } uvm_aperture_t;
typedef struct { NvU64 address; uvm_aperture_t aperture; bool is_virtual; } uvm_gpu_address_t;
typedef enum { UVM_PUSH_FLAG_CE_NEXT_PIPELINED, UVM_PUSH_FLAG_CE_NEXT_MEMBAR_NONE, UVM_PUSH_FLAG_CE_NEXT_MEMBAR_GPU, UVM_PUSH_FLAG_COUNT } uvm_push_flag_t;
typedef struct { NvU32 *begin, *next; bool flags[UVM_PUSH_FLAG_COUNT]; } uvm_push_t;

struct host_hal { void (*wait_for_idle)(uvm_push_t *), (*membar_gpu)(uvm_push_t *), (*membar_sys)(uvm_push_t *); };
struct ce_hal {
    NvU32 (*phys_mode)(uvm_push_t *, uvm_gpu_address_t, uvm_gpu_address_t);
    NvU32 (*plc_mode)(void);
    void (*offset_in_out)(uvm_push_t *, NvU64, NvU64);
    void (*offset_out)(uvm_push_t *, NvU64);
};
struct parent { struct { NvU32 ceClass; } rm_info; const struct host_hal *host_hal; const struct ce_hal *ce_hal; };
typedef struct { struct parent *parent; } uvm_gpu_t;

extern uvm_gpu_t the_gpu;
#define uvm_push_get_gpu(push) ((void)(push), &the_gpu)
#define uvm_push_get_size(push) ((NvU32)((push)->next - (push)->begin) * 4)
#define uvm_gpu_is_gk110_plus(gpu) ((void)(gpu), true)
#define uvm_gpu_name(gpu) ((void)(gpu), "GK210")

static inline bool uvm_push_get_and_reset_flag(uvm_push_t *push, uvm_push_flag_t flag) {
    bool was = push->flags[flag];
    push->flags[flag] = false;
    return was;
}

static inline uvm_gpu_address_t uvm_gpu_address_virtual(NvU64 va) { return (uvm_gpu_address_t){.address = va, .is_virtual = true}; }

#include "uvm_push_macros.h"
