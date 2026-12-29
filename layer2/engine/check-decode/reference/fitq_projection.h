// FITQ 2.0 packed projection for sm_37, version 4: kernel names, launch shapes, sizes, word reorder and the CPU fallback.
// Plain C++11, no CUDA headers. Format by Morrowmake (CC BY 4.0), see README.md.
//
// STREAMS AND SCRATCH ARE NOT THOSE OF EARLIER VERSIONS:
// - Scratch is v3's scaled scratch (see fitq_scratch_scale()): never mix v1/v2 scratch with v3/v4 kernels or fallback.
// - Streams use the v4 word order for fq1p5, fq1p75, fq2p5, fq4p5, fq5 and fq5p5 (fitq_reorder()). Never mix v3 and v4
//   streams: the names, arguments and sizes are identical, so nothing fails and the numbers come out wrong.
//   One cubin and one CPU fallback of version 4 are safe together.
//
//   y = mask * out_sign * H128( unit * s_row * (W - centre) * H128( in_sign * x ) )
//
// Every single kernel takes the same ten arguments, in this order (the batch kernels, further down, take a table):
//   0 u64 streams       u32 [n_in/16][n_out/16][words], input_major, reordered in place with fitq_reorder()
//   1 u64 row_scales    f32 [n_out], s_row as stored. The unit comes from the code
//   2 u64 input_signs   u32 [n_in/32],  as stored
//   3 u64 output_signs  u32 [n_out/32], as stored
//   4 u64 mask          u8  [n_out] of 0/1, or 0 for none
//   5 u64 x             f32 [tokens][n_in]
//   6 u64 y             f32 [tokens][n_out]
//   7 u64 scratch       f32 [tokens][n_in + 128], written by fitq_input, read by fitq_project*. Scaled, see below
//   8 i32 n_out         multiple of 128
//   9 i32 n_in          multiple of 128, at most 16384
// The code is in the name of the project kernel.
// Alignment: all device pointers that a GPU kernel uses (including streams) must be 16-byte aligned. Every single tile
// of the non-wide codes (fq2, fq2p5, fq4, fq4p5, fq5, fq6) and every 8-tile slab of the wide codes (fq1p5, fq1p75, fq5p5)
// is a multiple of 16 bytes, so 16-byte alignment of streams guarantees alignment of every uint4 load. On the host,
// fitq_reorder(), fitq_reorder_inverse() and the CPU fallback need only natural alignment (4 bytes for streams).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>

#ifndef FITQ_MANY_TYPES_ONLY
#if defined(__GNUC__) || defined(__clang__)
#define FITQ_WARN_UNUSED __attribute__((warn_unused_result))
#else
#define FITQ_WARN_UNUSED
#endif

struct FitqArgs {
    uint64_t streams, row_scales, input_signs, output_signs, mask, x, y, scratch;
    int32_t n_out, n_in;
};

struct FitqCode { const char *name; int words; float centre, unit; };
static const FitqCode FITQ_CODES[] = {
    {"fq1p5",  12,  15.0f, 0.150325134f}, {"fq1p75", 14,  15.0f, 0.161062643f},
    {"fq2",    16,  22.5f, 0.125244856f},  {"fq2p5",  20,  22.5f, 0.130254656f},
    {"fq4",    32,  28.5f, 0.120198838f}, {"fq4p5",  36,  28.5f, 0.12347699f},
    {"fq5",    40, 114.5f, 0.0330174901f}, {"fq5p5",  44,  97.5f, 0.0385400467f},
    {"fq6",    48, 120.0f, 0.0354977548f},
};

struct FitqLaunch { unsigned gx, gy, gz, bx, by, bz, shared_bytes; };  // cuLaunchKernel's order

// Bytes of scratch for one input. It depends on (x, input_signs) only, so projections that share both share it.
static inline size_t fitq_scratch_bytes(int n_in, int tokens) { return size_t(tokens) * (n_in + 128) * 4; }

// Scratch of a token: rotated activation i times fitq_scratch_scale(i), for i below n_in, then the n_in / 128 sums of
// the rotated activations as they are. The kernels read byte k of a level as the float with the same bits, which is
// u * 2^(8k - 149), so activation i carries 2^(64 - 8k) with k = i % 4, and 2^64 for k = 3, whose byte they shift down.
static inline float fitq_scratch_scale(int i) { return (i & 3) == 1 ? 0x1p56f : (i & 3) == 2 ? 0x1p48f : 0x1p64f; }

// "fitq_input": once per (x, input_signs), any number of tokens.
static inline FitqLaunch fitq_input_launch(int n_in, int tokens) {
    return {unsigned(n_in / 128), unsigned(tokens), 1, 32, 1, 1, 0};
}

// How many warps share the inputs of 128 output rows. Any 1..32 gives right results (1..8 for the 8-token kernels).
// It decides how full the card is, and which FP32 rounding the last bits have. These defaults are guesses to start
// measuring from: enough warps for the 13 multiprocessors of a die, and not too little work for each.
static inline int fitq_split(int n_out) {
    return n_out >= 8192 ? 4 : n_out >= 3072 ? 8 : n_out >= 1536 ? 16 : 32;
}

// The warps that ran fastest for a single launch on one K80 die, fitq-everest/probe-run/run/probe-live-w11, by shape
// and code. Elsewhere fitq_split(). A SPLIT OTHER THAN fitq_split() CHANGES THE LAST BITS OF y, see README.md, so this
// is for a caller that chooses it, and fitq_split() stays as in v1. code: fitq_code().
static inline int fitq_split_w11(int n_out, int n_in, int code) {
    static const struct { int n_out, n_in, code, split; } measured[] = {
        {1536, 3072, 4, 32}, {1536, 3072, 5, 32}, {3072, 768, 6, 16}, {3072, 768, 7, 16}, {3072, 768, 8, 16},
        {3072, 1536, 5, 16}, {3072, 1536, 6, 32}, {3072, 1536, 7, 32}, {3072, 1536, 8, 16}, {3072, 3072, 4, 32},
        {3072, 3072, 5, 32}, {3072, 4096, 4, 32}, {3072, 4096, 5, 32}, {3072, 4096, 6, 32}, {3072, 4096, 7, 32},
        {3072, 4096, 8, 32}, {3072, 12288, 4, 32}, {3072, 12288, 5, 32}, {4096, 768, 1, 16}, {4096, 768, 2, 16},
        {4096, 768, 3, 16}, {4096, 3072, 4, 32}, {4096, 3072, 5, 32}, {4096, 3072, 6, 32}, {4096, 3072, 7, 32},
        {4608, 3072, 4, 16}, {4608, 3072, 5, 16}, {9216, 3072, 4, 32}, {9216, 3072, 5, 8}, {12288, 3072, 4, 8},
        {12288, 3072, 5, 16},
    };
    // lm_head: 65536 of its rows were measured, on a die.
    if (n_out >= 65536 && code == 8) return 8;
    for (const auto &m : measured)
        if (m.n_out == n_out && m.n_in == n_in && m.code == code) return m.split;
    return fitq_split(n_out);
}

static inline int fitq_split8(int n_out, int groups) {
    const int blocks = n_out / 128 * groups;
    return blocks >= 256 ? 1 : blocks >= 128 ? 2 : blocks >= 64 ? 4 : 8;
}

// "fitq_project_<code>": one token. shared_bytes is dynamic shared memory and must be passed.
static inline FitqLaunch fitq_project_launch(int n_out, int split) {
    return {unsigned(n_out / 128), 1, 1, 32, unsigned(split), 1, unsigned(split) * 512};
}

// "fitq_project8_<code>": exactly 8 * groups tokens. Do the rest one at a time, or fill up with zero inputs.
static inline FitqLaunch fitq_project8_launch(int n_out, int split, int groups) {
    return {unsigned(n_out / 128), unsigned(groups), 1, 32, unsigned(split), 1, unsigned(split) * 4096};
}

// ---- Batches: "fitq_input_many" and "fitq_many" ----
//
// Each takes one argument, the u64 device address of a table of FitqJob, 16-byte aligned. A launch has a fixed number
// of slots, grid.y, and block (x, y) does rows (or inputs) 128 x .. 128 x + 127 of slot y, or returns at once if the
// entry has none there. So the grid does not depend on what the entries are, and a kernel on the die can write them:
// see fitq_router.h. An unused slot has n_out = 0 and n_in = 0. An entry of zeros is one.
//
// fitq_many        projects every entry: any code and shape per entry. One token, the same results as
//                  fitq_project_<code> at the same split, bit for bit. No entry may read what another one writes.
// fitq_input_many  rotates a.x with a.input_signs into a.scratch for every entry, a.n_in values. It reads nothing
//                  else. List each (x, input_signs) once. Entries that share one rotated input name the same scratch.
struct FitqJob {
    FitqArgs a;            // as for the single kernels: plain device addresses
    int32_t code;          // index into FITQ_CODES. Anything else: the slot is skipped, y stays as it was
    int32_t reserved;      // 0
};
static_assert(sizeof(FitqJob) == 80, "table layout");

// The code of a packed tensor with this many words a tile, or -1.
static inline int fitq_code(int words) {
    for (int i = 0; i < 9; ++i)
        if (FITQ_CODES[i].words == words) return i;
    return -1;
}

// A die has 13 multiprocessors, and each holds at most 64 warps and 16 blocks.
//
// Warps per block of fitq_many. blocks: n_out / 128 summed over the used entries. fill: the warps a multiprocessor is
// asked to hold when all these blocks run at once. It is the number to sweep on the card; 64 is all that one holds.
// Below 16 x 13 blocks every one can run at once, above that they come in waves whatever the split.
// Any result 1..32 is right. Like fitq_split(), it decides the FP32 rounding of the last bits.
static inline int fitq_many_split(int blocks, int fill) {
    int each = (blocks + 12) / 13;
    each = each < 1 ? 1 : each > 16 ? 16 : each;
    const int split = fill / each;
    return split < 1 ? 1 : split > 32 ? 32 : split;
}

// n_out, n_in: the largest of any entry that the launch may hold. slots: entries in the table, used or not.
static inline FitqLaunch fitq_many_launch(int n_out, int slots, int split) {
    return {unsigned(n_out / 128), unsigned(slots), 1, 32, unsigned(split), 1, unsigned(split) * 512};
}

static inline FitqLaunch fitq_input_many_launch(int n_in, int slots) {
    return {unsigned(n_in / 128), unsigned(slots), 1, 32, 1, 1, 0};
}
#endif  // FITQ_MANY_TYPES_ONLY

// ---- Multi-token expert batches: "fitq_many2", "fitq_many4", "fitq_many8" ----
//
// Each takes one argument, the u64 device address of a 16-byte-aligned table of FitqJob2 (80 B), FitqJob4 (112 B)
// or FitqJob8 (176 B). One slot is one matrix half for up to T = 2, 4 or 8 non-contiguous tokens (each token names
// its own y and scratch pointer). Only the four expert codes (0..3: fq1p5, fq1p75, fq2, fq2p5) are handled; any other
// code, an unused slot (blockIdx.x * 128 >= n_out), or a slot with all tokens absent skips the slot and writes nothing.
// An absent token has y == 0 or scratch == 0 (canonical: {0, 0}) and writes nothing. Live tokens are bit for bit equal
// to fitq_many at the same split. Valid splits: 1..32 for fitq_many2, 1..24 for fitq_many4, 1..8 for fitq_many8.
// No two live tokens across a launch may write the same y rows.
struct FitqMatrix {
    uint64_t streams, row_scales;     // uint4 0: plain 16-byte-aligned device pointers
    uint64_t output_signs, mask;      // uint4 1: mask may be 0 for none
    int32_t n_out, n_in;              // uint4 2 (.x, .y): multiples of 128 (0, 0 for unused slot)
    int32_t code, reserved;           // uint4 2 (.z, .w): 0..3 (fq1p5..fq2p5); anything else skips the slot
};
static_assert(sizeof(FitqMatrix) == 48, "matrix header layout");

struct FitqSlotToken {
    uint64_t y, scratch;              // uint4: 16-byte-aligned device pointers; 0 marks an absent token
};
static_assert(sizeof(FitqSlotToken) == 16, "slot token layout");

struct FitqJob2 { FitqMatrix m; FitqSlotToken tok[2]; };
struct FitqJob4 { FitqMatrix m; FitqSlotToken tok[4]; };
struct FitqJob8 { FitqMatrix m; FitqSlotToken tok[8]; };
static_assert(sizeof(FitqJob2) == 80 && sizeof(FitqJob4) == 112 && sizeof(FitqJob8) == 176, "multi-token job layout");

static inline FitqLaunch fitq_many2_launch(int n_out, int slots, int split) {
    return {unsigned(n_out / 128), unsigned(slots), 1, 32, unsigned(split), 1, unsigned(split) * 1024};
}

static inline FitqLaunch fitq_many4_launch(int n_out, int slots, int split) {
    return {unsigned(n_out / 128), unsigned(slots), 1, 32, unsigned(split), 1, unsigned(split) * 2048};
}

static inline FitqLaunch fitq_many8_launch(int n_out, int slots, int split) {
    return {unsigned(n_out / 128), unsigned(slots), 1, 32, unsigned(split), 1, unsigned(split) * 4096};
}

#ifndef FITQ_MANY_TYPES_ONLY
// ---- Version 4 word order ----
//
// Stored (v1-v3) streams are input_major: uint32_t[n_in/16][n_out/16][words]. Version 4 reorders words in place so
// that GPU warps read weights in 16-byte pieces:
//   fq2, fq4, fq6            unchanged (no-op)
//   fq2p5, fq4p5, fq5        in place, one tile at a time (20, 36, 40 words)
//   fq1p5, fq1p75, fq5p5     in place, eight neighbouring tiles (128 output rows) at a time (96, 112, 352 words)
//
// Alignment: streams needs only natural 4-byte (uint32_t) alignment on the host; device pointers passed to GPU kernels
// must be 16-byte aligned (every tile of fq2/fq2p5/fq4/fq4p5/fq5/fq6 and every 8-tile slab of fq1p5/fq1p75/fq5p5 is a
// multiple of 16 bytes).
//
// Multithreading: fitq_reorder() and fitq_reorder_inverse() hold no shared state and touch each unit (1 tile or 8-tile
// slab) independently. Split the n_in / 16 input slices across threads: thread t calls
//   fitq_reorder(streams + size_t(k0) * (n_out / 16) * FITQ_CODES[code].words, n_out, (k1 - k0) * 16, code)
// or split a single slice (n_in = 16) across multiples of 128 output rows.
//
// Validation: n_out must be a positive multiple of 128, n_in a positive multiple of 16, code in 0..8, streams non-null.
// Checked even for no-op codes; on error, prints a diagnostic to stderr and returns -1 without touching streams.

static inline int fitq_reorder_check(const char *fn, const uint32_t *streams, int n_out, int n_in, int code) {
    if (!streams) {
        std::fprintf(stderr, "%s: streams is null\n", fn);
        return -1;
    }
    if (code < 0 || code >= 9) {
        std::fprintf(stderr, "%s: invalid code %d (expected 0..8)\n", fn, code);
        return -1;
    }
    if (n_out <= 0 || n_out % 128 != 0) {
        std::fprintf(stderr, "%s: n_out=%d must be a positive multiple of 128\n", fn, n_out);
        return -1;
    }
    if (n_in <= 0 || n_in % 16 != 0) {
        std::fprintf(stderr, "%s: n_in=%d must be a positive multiple of 16\n", fn, n_in);
        return -1;
    }
    return 0;
}

static inline FITQ_WARN_UNUSED int fitq_reorder(uint32_t *streams, int n_out, int n_in, int code) {
    if (fitq_reorder_check("fitq_reorder", streams, n_out, n_in, code) != 0) return -1;
    if (code == 2 || code == 4 || code == 8) return 0;  // fq2, fq4, fq6: word order unchanged

    const size_t tiles = size_t(n_in / 16) * size_t(n_out / 16);
    const size_t slabs = tiles / 8;

    if (code == 3) {  // fq2p5: 20 words/tile -> [g0..3: w1..4 (16), g0..3: w5 (4)]
        for (size_t t = 0; t < tiles; ++t) {
            uint32_t *p = streams + t * 20;
            uint32_t tmp[20];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 4; ++j) tmp[g * 4 + j] = p[g * 5 + j];
                tmp[16 + g] = p[g * 5 + 4];
            }
            for (int i = 0; i < 20; ++i) p[i] = tmp[i];
        }
    } else if (code == 5) {  // fq4p5: 36 words/tile -> [g0..3: w1..4 (16), g0..3: f0..3 (16), g0..3: w5 (4)]
        for (size_t t = 0; t < tiles; ++t) {
            uint32_t *p = streams + t * 36;
            uint32_t tmp[36];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 4; ++j) tmp[g * 4 + j] = p[g * 5 + j];
                for (int j = 0; j < 4; ++j) tmp[16 + g * 4 + j] = p[20 + g * 4 + j];
                tmp[32 + g] = p[g * 5 + 4];
            }
            for (int i = 0; i < 36; ++i) p[i] = tmp[i];
        }
    } else if (code == 6) {  // fq5: 40 words/tile -> coarse [0..15] unchanged; fine -> [g0..3: f0..3 (16), g0..3: f4..5 (8)]
        for (size_t t = 0; t < tiles; ++t) {
            uint32_t *f = streams + t * 40 + 16;
            uint32_t tmp[24];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 4; ++j) tmp[g * 4 + j] = f[g * 6 + j];
                tmp[16 + g * 2 + 0] = f[g * 6 + 4];
                tmp[16 + g * 2 + 1] = f[g * 6 + 5];
            }
            for (int i = 0; i < 24; ++i) f[i] = tmp[i];
        }
    } else if (code == 0) {  // fq1p5: 8 tiles (96 words) -> 24 uint4 pieces
        for (size_t s = 0; s < slabs; ++s) {
            uint32_t *p = streams + s * 96;
            uint32_t tmp[96];
            for (int l = 0; l < 24; ++l) {
                tmp[l * 4 + 0] = p[l * 3 + 0];
                tmp[l * 4 + 1] = p[l * 3 + 1];
                tmp[l * 4 + 2] = p[l * 3 + 2];
            }
            for (int k = 0; k < 8; ++k) {
                tmp[(k + 0) * 4 + 3] = p[(24 + k) * 3 + 0];
                tmp[(k + 8) * 4 + 3] = p[(24 + k) * 3 + 1];
                tmp[(k + 16) * 4 + 3] = p[(24 + k) * 3 + 2];
            }
            for (int i = 0; i < 96; ++i) p[i] = tmp[i];
        }
    } else if (code == 1) {  // fq1p75: 8 tiles (112 words) -> 28 uint4 pieces, odd groups pre-aligned
        for (size_t s = 0; s < slabs; ++s) {
            uint32_t *p = streams + s * 112;
            uint32_t x0[32], x1[32], x2[32], h16[32];
            for (int tau = 0; tau < 8; ++tau) {
                const uint32_t *r = p + tau * 14;
                const int b = tau * 4;
                x0[b + 0] = r[0]; x1[b + 0] = r[1]; x2[b + 0] = r[2]; h16[b + 0] = r[3] >> 16;
                x0[b + 1] = (r[3] << 16) | (r[4] >> 16);
                x1[b + 1] = (r[4] << 16) | (r[5] >> 16);
                x2[b + 1] = (r[5] << 16) | (r[6] >> 16);
                h16[b + 1] = r[6] & 0xffffu;
                x0[b + 2] = r[7]; x1[b + 2] = r[8]; x2[b + 2] = r[9]; h16[b + 2] = r[10] >> 16;
                x0[b + 3] = (r[10] << 16) | (r[11] >> 16);
                x1[b + 3] = (r[11] << 16) | (r[12] >> 16);
                x2[b + 3] = (r[12] << 16) | (r[13] >> 16);
                h16[b + 3] = r[13] & 0xffffu;
            }
            for (int l = 0; l < 28; ++l) {
                p[l * 4 + 0] = x0[l];
                p[l * 4 + 1] = x1[l];
                p[l * 4 + 2] = x2[l];
            }
            for (int pair = 0; pair < 16; ++pair)
                p[pair * 4 + 3] = (h16[pair * 2] << 16) | h16[pair * 2 + 1];
            for (int k = 0; k < 4; ++k) {
                p[(16 + k) * 4 + 3] = x2[28 + k];
                p[(20 + k) * 4 + 3] = x1[28 + k];
                p[(24 + k) * 4 + 3] = x0[28 + k];
            }
        }
    } else if (code == 7) {  // fq5p5: 8 tiles (352 words) -> 24 uint4 coarse (96) + 32 x 8 fine (256)
        for (size_t s = 0; s < slabs; ++s) {
            uint32_t *p = streams + s * 352;
            uint32_t tmp[352];
            for (int l = 0; l < 24; ++l) {
                const uint32_t *c = p + (l / 4) * 44 + (l % 4) * 3;
                tmp[l * 4 + 0] = c[0];
                tmp[l * 4 + 1] = c[1];
                tmp[l * 4 + 2] = c[2];
            }
            for (int k = 0; k < 8; ++k) {
                const int l = 24 + k;
                const uint32_t *c = p + (l / 4) * 44 + (l % 4) * 3;
                tmp[(k + 0) * 4 + 3] = c[0];
                tmp[(k + 8) * 4 + 3] = c[1];
                tmp[(k + 16) * 4 + 3] = c[2];
            }
            for (int l = 0; l < 32; ++l) {
                const uint32_t *f = p + (l / 4) * 44 + 12 + (l % 4) * 8;
                for (int j = 0; j < 8; ++j) tmp[96 + l * 8 + j] = f[j];
            }
            for (int i = 0; i < 352; ++i) p[i] = tmp[i];
        }
    }
    return 0;
}

static inline FITQ_WARN_UNUSED int fitq_reorder_inverse(uint32_t *streams, int n_out, int n_in, int code) {
    if (fitq_reorder_check("fitq_reorder_inverse", streams, n_out, n_in, code) != 0) return -1;
    if (code == 2 || code == 4 || code == 8) return 0;  // fq2, fq4, fq6: word order unchanged

    const size_t tiles = size_t(n_in / 16) * size_t(n_out / 16);
    const size_t slabs = tiles / 8;

    if (code == 3) {  // fq2p5
        for (size_t t = 0; t < tiles; ++t) {
            uint32_t *p = streams + t * 20;
            uint32_t tmp[20];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 4; ++j) tmp[g * 5 + j] = p[g * 4 + j];
                tmp[g * 5 + 4] = p[16 + g];
            }
            for (int i = 0; i < 20; ++i) p[i] = tmp[i];
        }
    } else if (code == 5) {  // fq4p5
        for (size_t t = 0; t < tiles; ++t) {
            uint32_t *p = streams + t * 36;
            uint32_t tmp[36];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 4; ++j) tmp[g * 5 + j] = p[g * 4 + j];
                tmp[g * 5 + 4] = p[32 + g];
                for (int j = 0; j < 4; ++j) tmp[20 + g * 4 + j] = p[16 + g * 4 + j];
            }
            for (int i = 0; i < 36; ++i) p[i] = tmp[i];
        }
    } else if (code == 6) {  // fq5
        for (size_t t = 0; t < tiles; ++t) {
            uint32_t *f = streams + t * 40 + 16;
            uint32_t tmp[24];
            for (int g = 0; g < 4; ++g) {
                for (int j = 0; j < 4; ++j) tmp[g * 6 + j] = f[g * 4 + j];
                tmp[g * 6 + 4] = f[16 + g * 2 + 0];
                tmp[g * 6 + 5] = f[16 + g * 2 + 1];
            }
            for (int i = 0; i < 24; ++i) f[i] = tmp[i];
        }
    } else if (code == 0) {  // fq1p5
        for (size_t s = 0; s < slabs; ++s) {
            uint32_t *p = streams + s * 96;
            uint32_t tmp[96];
            for (int l = 0; l < 24; ++l) {
                tmp[l * 3 + 0] = p[l * 4 + 0];
                tmp[l * 3 + 1] = p[l * 4 + 1];
                tmp[l * 3 + 2] = p[l * 4 + 2];
            }
            for (int k = 0; k < 8; ++k) {
                tmp[(24 + k) * 3 + 0] = p[(k + 0) * 4 + 3];
                tmp[(24 + k) * 3 + 1] = p[(k + 8) * 4 + 3];
                tmp[(24 + k) * 3 + 2] = p[(k + 16) * 4 + 3];
            }
            for (int i = 0; i < 96; ++i) p[i] = tmp[i];
        }
    } else if (code == 1) {  // fq1p75
        for (size_t s = 0; s < slabs; ++s) {
            uint32_t *p = streams + s * 112;
            uint32_t x0[32], x1[32], x2[32], h16[32];
            for (int l = 0; l < 28; ++l) {
                x0[l] = p[l * 4 + 0];
                x1[l] = p[l * 4 + 1];
                x2[l] = p[l * 4 + 2];
            }
            for (int pair = 0; pair < 16; ++pair) {
                h16[pair * 2] = p[pair * 4 + 3] >> 16;
                h16[pair * 2 + 1] = p[pair * 4 + 3] & 0xffffu;
            }
            for (int k = 0; k < 4; ++k) {
                x2[28 + k] = p[(16 + k) * 4 + 3];
                x1[28 + k] = p[(20 + k) * 4 + 3];
                x0[28 + k] = p[(24 + k) * 4 + 3];
            }
            for (int tau = 0; tau < 8; ++tau) {
                uint32_t *r = p + tau * 14;
                const int b = tau * 4;
                r[0] = x0[b + 0]; r[1] = x1[b + 0]; r[2] = x2[b + 0];
                r[3] = (h16[b + 0] << 16) | (x0[b + 1] >> 16);
                r[4] = (x0[b + 1] << 16) | (x1[b + 1] >> 16);
                r[5] = (x1[b + 1] << 16) | (x2[b + 1] >> 16);
                r[6] = (x2[b + 1] << 16) | h16[b + 1];
                r[7] = x0[b + 2]; r[8] = x1[b + 2]; r[9] = x2[b + 2];
                r[10] = (h16[b + 2] << 16) | (x0[b + 3] >> 16);
                r[11] = (x0[b + 3] << 16) | (x1[b + 3] >> 16);
                r[12] = (x1[b + 3] << 16) | (x2[b + 3] >> 16);
                r[13] = (x2[b + 3] << 16) | h16[b + 3];
            }
        }
    } else if (code == 7) {  // fq5p5
        for (size_t s = 0; s < slabs; ++s) {
            uint32_t *p = streams + s * 352;
            uint32_t tmp[352];
            for (int l = 0; l < 24; ++l) {
                uint32_t *c = tmp + (l / 4) * 44 + (l % 4) * 3;
                c[0] = p[l * 4 + 0];
                c[1] = p[l * 4 + 1];
                c[2] = p[l * 4 + 2];
            }
            for (int k = 0; k < 8; ++k) {
                const int l = 24 + k;
                uint32_t *c = tmp + (l / 4) * 44 + (l % 4) * 3;
                c[0] = p[(k + 0) * 4 + 3];
                c[1] = p[(k + 8) * 4 + 3];
                c[2] = p[(k + 16) * 4 + 3];
            }
            for (int l = 0; l < 32; ++l) {
                uint32_t *f = tmp + (l / 4) * 44 + 12 + (l % 4) * 8;
                for (int j = 0; j < 8; ++j) f[j] = p[96 + l * 8 + j];
            }
            for (int i = 0; i < 352; ++i) p[i] = tmp[i];
        }
    }
    return 0;
}

// CPU fallback, fitq_cpu.cpp. Reads the v4 word order and the v3/v4 scaled scratch, so one cubin and one CPU fallback
// of version 4 are safe together. Never give it v1-v3 streams (for codes that reorder) or v1-v2 scratch.
// No threads inside: split the rows between callers. first and last are rows, multiples of 128. Returns 0, or -1 if
// the code or a size is wrong. No pointer needs more than its natural alignment.
extern "C" int fitq_cpu_input(const uint32_t *input_signs, const float *x, float *scratch, int n_in, int tokens);
extern "C" int fitq_cpu_project(const char *code, const uint32_t *streams, const float *row_scales,
                                const uint32_t *output_signs, const uint8_t *mask, float *y, const float *scratch,
                                int n_out, int n_in, int tokens, int first, int last);
#endif  // FITQ_MANY_TYPES_ONLY
