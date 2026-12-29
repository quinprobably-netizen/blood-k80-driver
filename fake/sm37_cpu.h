// Reads kernels out of a cubin and runs their GK210 code on the CPU, for the offline fake driver only.
//
// One warp of 32 lanes a block, one block after the other. It knows the instruction forms of
// layer2/fitq37/projection/verify/decode.py and does what machine.py there does with them. qepler/emulate/check.sh compares
// the two after every instruction. It knows no FITQ format and no expected answer, and it says nothing about time.
#ifndef K80_SM37_CPU_H
#define K80_SM37_CPU_H

#include <stddef.h>
#include <stdint.h>

#define SM37_LANES 32
#define SM37_BANK_WORDS 128
#define SM37_PARAMS 16
#define SM37_WHY 192

struct sm37_form {
    const char *name;
    uint64_t base;      // the word without operands and guard
    uint64_t operands;  // the bits that operands take
    uint32_t uses;
};
extern const struct sm37_form sm37_forms[];
extern const unsigned sm37_form_count;

// `form` is an index into sm37_forms. `imm` is the immediate, bank word, shift, selector, offset or target of a form.
struct sm37_inst {
    uint8_t form, guard, d, a, b, c, p;
    uint32_t imm;
};

// As many instructions as the section has words. Those at multiples of eight are control words and never run.
struct sm37_program {
    struct sm37_inst *code;
    unsigned words, registers;
};

struct sm37_kernel {
    char name[64];
    char sha256[65];  // of the code section
    struct sm37_program program;
    // From .nv.info: where in the parameter area each parameter goes, and its size.
    unsigned params, param_bytes;
    struct { uint16_t at, bytes; } param[SM37_PARAMS];
};

// c[0x0]. Reading a word that isn't `given` ends the launch.
struct sm37_bank {
    uint32_t word[SM37_BANK_WORDS];
    uint8_t given[SM37_BANK_WORDS];
};

// A part of device memory that a launch may touch. `in` is for loads. With `out` the launch stores there instead, each word
// at most once, and `seen` has one byte a word.
struct sm37_buffer {
    const char *name;
    uint64_t at, bytes;
    const unsigned char *in;
    uint32_t *out;
    uint8_t *seen;
};

struct sm37_warp {
    uint32_t r[256][SM37_LANES];
    uint32_t have[256];  // lanes that wrote the register. All of them for R255, which is RZ.
    uint32_t p[8], known[8];
    uint32_t carry, carry_known;
    uint32_t active;
};

// Called after each instruction with its byte address. For the comparison with machine.py.
typedef void (*sm37_trace)(unsigned at, const struct sm37_warp *);

void sm37_sha256(const void *data, size_t bytes, char hex[65]);

// The size of an ELF file by its own headers, or 0. An image comes to the driver without its size.
size_t sm37_image_bytes(const unsigned char *image, size_t most);

// 0, or -1 with the reason in `why`. The caller frees `program.code`.
int sm37_read(const unsigned char *image, size_t bytes, const char *name, struct sm37_kernel *, char why[SM37_WHY]);
int sm37_decode(const unsigned char *code, size_t bytes, unsigned registers, struct sm37_program *, char why[SM37_WHY]);

// Runs blocks 0 to `blocks` - 1 along x. Returns how many instructions the warps issued, or 0 with the reason in `why`.
// `limit` is for one block.
uint64_t sm37_run(const struct sm37_program *, const struct sm37_bank *, unsigned blocks, struct sm37_buffer *, unsigned buffers,
                  uint64_t limit, sm37_trace, char why[SM37_WHY]);

#endif
