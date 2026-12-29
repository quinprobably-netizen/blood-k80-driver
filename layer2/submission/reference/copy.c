/* Prints the words that NVIDIA's own driver sends to the copy engine of a Kepler, as they stand in ../copy_tests.blood. copy.sh puts
 * uvm_kepler_ce.c of that driver beside this. Its functions run here, unchanged, and write into an array. */
#include "uvm_kepler_ce.c"

static struct parent parent;
uvm_gpu_t the_gpu = {&parent};

/* Which flags are set decides what these functions send, so here is what they are.
 *   Copies: MEMBAR_NONE, and not PIPELINED, as in test_non_pipelined of uvm_ce_test.c. Without MEMBAR_NONE a copy is followed by a
 *   wait for idle and a barrier of the channel (uvm_kepler_ce.c:149-165). We do not send those, and barrier() below makes sure of it.
 *   The number: neither MEMBAR_NONE nor MEMBAR_GPU, as uvm_channel_end_push sees to (uvm_channel.c:314-322). Only then does the engine
 *   flush all that it copied before it writes the number (uvm_kepler_ce.c:55-77). A flush on a copy itself does not do that. */
static void copy(uvm_push_t *push, NvU64 to, NvU64 from, size_t bytes) {
    push->flags[UVM_PUSH_FLAG_CE_NEXT_MEMBAR_NONE] = true;
    uvm_hal_kepler_ce_memcopy_v_to_v(push, to, from, bytes);
}

static void end(uvm_push_t *push, NvU64 at, NvU32 number) {
    /* Each copy has used its own up. */
    for (int i = 0; i < UVM_PUSH_FLAG_COUNT; i++) UVM_ASSERT(!push->flags[i]);
    uvm_hal_kepler_ce_semaphore_release(push, at, number);
}

/* What uvm_hal_kepler_ce_init sends, on the subchannel that its comment recommends for the graphics engine's channel. */
static void set_object(uvm_push_t *push) { __NV_PUSH_1U(UVM_SUBCHANNEL_CE, 1, NVA06F_SET_OBJECT, 0xa0b5); }

static void barrier(uvm_push_t *push) {
    (void)push;
    fprintf(stderr, "refused: a barrier of the channel\n");
    exit(1);
}

static void show(const uvm_push_t *push) {
    printf("[0x%08xu32", push->begin[0]);
    for (const NvU32 *w = push->begin + 1; w < push->next; w++) printf(", 0x%x", *w);
    printf("]\n");
}

int main(void) {
    static const struct host_hal host = {barrier, barrier, barrier};
    static const struct ce_hal ce = {uvm_hal_kepler_ce_phys_mode, uvm_hal_kepler_ce_plc_mode, uvm_hal_kepler_ce_offset_in_out, uvm_hal_kepler_ce_offset_out};
    parent = (struct parent){{0xa0b5}, &host, &ce};
    NvU32 words[64];
    const NvU64 stage = 0x100000000, there = 0x23456789ab;

    /* There, back and the number, then either alone. */
    for (int way = 3; way > 0; way--) {
        uvm_push_t push = {words, words, {false}};
        set_object(&push);
        if (way & 1) copy(&push, there, stage + 0x2000, 0x12345);
        if (way & 2) copy(&push, stage + 0x1000, there, 0x12345);
        end(&push, stage + 0xff0, 0xfedcba98 + way);
        show(&push);
    }
    return 0;
}
