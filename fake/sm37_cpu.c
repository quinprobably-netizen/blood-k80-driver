// See sm37_cpu.h. Offline tests only.
#include "sm37_cpu.h"
#include <elf.h>
#include <fenv.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "device memory is little-endian");

#define RZ 255
#define ALL 0xffffffffu
#define EACH for (unsigned k = 0; k < SM37_LANES; ++k)

static int wrong(char why[SM37_WHY], const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(why, SM37_WHY, format, args);
    va_end(args);
    return -1;
}

// --- Instruction forms ----------------------------------------------------------------------------

#define D (UINT64_C(0xff) << 2)
#define A (UINT64_C(0xff) << 10)
#define B (UINT64_C(0xff) << 23)
#define C (UINT64_C(0xff) << 42)
#define IMM (UINT64_C(0xffffffff) << 23)
#define BANK (UINT64_C(0x3fff) << 23)
#define FIVE (UINT64_C(0x1f) << 23)
#define SELECT (UINT64_C(0x7fff) << 23)
#define FAR (UINT64_C(0xffffff) << 23)
#define P (UINT64_C(7) << 5)
#define GUARD (UINT64_C(15) << 18)

// What the fields of a form are, for the checks that every instruction needs.
enum { READS_A = 1, READS_B = 2, READS_C = 4, WRITES_D = 8, READS_D = 16, WRITES_P = 32, ADDRESS = 64, TWO = 128, FOUR = 256,
       // FP64 operands, two registers each.
       PAIR_A = 512, PAIR_B = 1024, PAIR_D = 2048 };

enum {
    MOV_BANK, MOV, MOV32I, S2R, IADD32I, IADD32I_CC, IADD, IADD_CC, IADD_X, ISUB, IADD_CC_BANK, IADD_X_BANK, IMUL32I, SHL, SHR,
    SHF_R, SHF_R_W, AND32I, OR, XOR, PRMT, FFMA, FFMA_MINUS, FADD, FADD_MINUS, FMUL, FMUL32I, F2F_WIDEN, F2F_NARROW, DADD, DADD_MINUS, DMUL, ICMP_NE, ISETP_NE, ISETP_GT,
    ISETP_GE, LOAD, LOAD_64, LOAD_128, STORE, STORE_128, SHFL_BFLY, SHFL_QUAD, SHFL_IDX, SHFL_LANE, BRA, EXIT, NOP, FORMS
};

// The rows of decode.py in its order. qepler/emulate/check.py compares them.
const struct sm37_form sm37_forms[] = {
    [MOV_BANK] = {"MOV", 0x64c03c0000000002, D | BANK, WRITES_D},
    [MOV] = {"MOV", 0xe4c03c0000000002, D | B, READS_B | WRITES_D},
    [MOV32I] = {"MOV32I", 0x740000000003c002, D | IMM, WRITES_D},
    [S2R] = {"S2R", 0x8640000000000002, D | B, WRITES_D},
    [IADD32I] = {"IADD32I", 0x4000000000000001, D | A | IMM, READS_A | WRITES_D},
    [IADD32I_CC] = {"IADD32I", 0x4080000000000001, D | A | IMM, READS_A | WRITES_D},
    [IADD] = {"IADD", 0xe080000000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [IADD_CC] = {"IADD", 0xe084000000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [IADD_X] = {"IADD.X", 0xe080400000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [ISUB] = {"ISUB", 0xe088000000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [IADD_CC_BANK] = {"IADD", 0x6084000000000002, D | A | BANK, READS_A | WRITES_D},
    [IADD_X_BANK] = {"IADD.X", 0x6080400000000002, D | A | BANK, READS_A | WRITES_D},
    [IMUL32I] = {"IMUL32I", 0x2e00000000000002, D | A | IMM, READS_A | WRITES_D},
    [SHL] = {"SHL", 0xc240000000000001, D | A | FIVE, READS_A | WRITES_D},
    [SHR] = {"SHR.U32", 0xc140000000000001, D | A | FIVE, READS_A | WRITES_D},
    [SHF_R] = {"SHF.R", 0xe7c0000000000002, D | A | B | C, READS_A | READS_B | READS_C | WRITES_D},
    [SHF_R_W] = {"SHF.R.W", 0xc7e0000000000001, D | A | FIVE | C, READS_A | READS_C | WRITES_D},
    [AND32I] = {"LOP32I.AND", 0x2000000000000000, D | A | IMM, READS_A | WRITES_D},
    [OR] = {"LOP.OR", 0xe200100000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [XOR] = {"LOP.XOR", 0xe200200000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [PRMT] = {"PRMT", 0xb600000000000001, D | A | SELECT | C, READS_A | READS_C | WRITES_D},
    [FFMA] = {"FFMA", 0xcc00000000000002, D | A | B | C, READS_A | READS_B | READS_C | WRITES_D},
    [FFMA_MINUS] = {"FFMA", 0xcc10000000000002, D | A | B | C, READS_A | READS_B | READS_C | WRITES_D},
    [FADD] = {"FADD", 0xe2c0000000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [FADD_MINUS] = {"FADD", 0xe2c1000000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [FMUL] = {"FMUL", 0xe340000000000002, D | A | B, READS_A | READS_B | WRITES_D},
    [FMUL32I] = {"FMUL32I", 0x2000000000000002, D | A | IMM, READS_A | WRITES_D},
    [F2F_WIDEN] = {"F2F.F64.F32", 0xe540000000002c02, D | B, READS_B | WRITES_D | PAIR_D},
    [F2F_NARROW] = {"F2F.F32.F64", 0xe540000000003802, D | B, READS_B | WRITES_D | PAIR_B},
    [DADD] = {"DADD", 0xe380000000000002, D | A | B, READS_A | READS_B | WRITES_D | PAIR_A | PAIR_B | PAIR_D},
    [DADD_MINUS] = {"DADD", 0xe381000000000002, D | A | B, READS_A | READS_B | WRITES_D | PAIR_A | PAIR_B | PAIR_D},
    [DMUL] = {"DMUL", 0xe400000000000002, D | A | B, READS_A | READS_B | WRITES_D | PAIR_A | PAIR_B | PAIR_D},
    [ICMP_NE] = {"ICMP.NE", 0xda58000000000002, D | A | B | C, READS_A | READS_B | READS_C | WRITES_D},
    [ISETP_NE] = {"ISETP.NE.AND", 0xdb581c000000001e, A | B | P, READS_A | READS_B | WRITES_P},
    [ISETP_GT] = {"ISETP.GT.U32.AND", 0xdb401c000000001e, A | B | P, READS_A | READS_B | WRITES_P},
    [ISETP_GE] = {"ISETP.GE.U32.AND", 0xdb601c000000001e, A | B | P, READS_A | READS_B | WRITES_P},
    [LOAD] = {"LD.E", 0xc480000000000000, D | A | IMM, ADDRESS | WRITES_D},
    [LOAD_64] = {"LD.E.64", 0xc580000000000000, D | A | IMM, ADDRESS | WRITES_D | TWO},
    [LOAD_128] = {"LD.E.128", 0xc680000000000000, D | A | IMM, ADDRESS | WRITES_D | FOUR},
    [STORE] = {"ST.E", 0xe480000000000000, D | A | IMM, ADDRESS | READS_D},
    [STORE_128] = {"ST.E.128", 0xe680000000000000, D | A | IMM, ADDRESS | READS_D | FOUR},
    // An exchange reads the registers of other lanes, so it checks A itself.
    [SHFL_BFLY] = {"SHFL.BFLY", 0x78b803e780000002, D | A | FIVE, WRITES_D},
    [SHFL_QUAD] = {"SHFL.IDX", 0x78bb83e100000002, D | A | B, READS_B | WRITES_D},
    [SHFL_IDX] = {"SHFL.IDX", 0x78b803e100000002, D | A | B, READS_B | WRITES_D},
    [SHFL_LANE] = {"SHFL.IDX", 0x78b803e180000002, D | A | FIVE, WRITES_D},
    [BRA] = {"BRA", 0x120000000000003c, FAR, 0},
    [EXIT] = {"EXIT", 0x180000000000003c, 0, 0},
    [NOP] = {"NOP", 0x8580000000003c02, 0, 0},
};
const unsigned sm37_form_count = FORMS;

static uint64_t load64(const unsigned char *at) {
    uint64_t v;
    memcpy(&v, at, 8);
    return v;
}

static uint32_t load32(const unsigned char *at) {
    uint32_t v;
    memcpy(&v, at, 4);
    return v;
}

// Special registers by their number in S2R.
enum { TID_X = 0x21, CTAID_X = 0x25, CTAID_Y = 0x26 };

static unsigned words_of(uint32_t uses) { return uses & FOUR ? 4 : uses & TWO ? 2 : 1; }

static int decode_word(uint64_t w, unsigned at, size_t bytes, unsigned registers, struct sm37_inst *i, char why[SM37_WHY]) {
    unsigned form = 0;
    while (form < FORMS && (w & ~(sm37_forms[form].operands | GUARD)) != sm37_forms[form].base) ++form;
    if (form == FORMS) return wrong(why, "%#x: no form for %#018llx", at, (unsigned long long)w);
    const char *name = sm37_forms[form].name;
    uint32_t uses = sm37_forms[form].uses;
    *i = (struct sm37_inst){
        .form = form, .guard = w >> 18 & 15, .d = w >> 2, .a = w >> 10, .b = w >> 23, .c = w >> 42, .p = w >> 5 & 7, .imm = w >> 23,
    };
    if (i->guard == 15) return wrong(why, "%#x %s: guard that never holds", at, name);
    if (form == S2R && i->b != TID_X && i->b != CTAID_X && i->b != CTAID_Y)
        return wrong(why, "%#x S2R: special register %#x", at, i->b);
    if (uses & WRITES_P && i->p == 7) return wrong(why, "%#x %s: writes PT", at, name);

    if (form == MOV_BANK || form == IADD_CC_BANK || form == IADD_X_BANK) i->imm &= 0x3fff;
    else if (form == SHL || form == SHR || form == SHF_R_W || form == SHFL_BFLY || form == SHFL_LANE) i->imm &= 31;
    else if (form == PRMT) i->imm &= 0x7fff;
    else if (form == BRA) {
        // A target is relative to the next word. It can be the control word in front of a group.
        int64_t to = (int64_t)at + 8 + ((int64_t)((i->imm & 0xffffff) ^ 0x800000) - 0x800000);
        if (to < 0 || to % 8 || (uint64_t)to >= bytes) return wrong(why, "%#x BRA: leads to %#llx", at, (long long)to);
        i->imm = (uint32_t)(to / 8);
    }

    unsigned group = words_of(uses);
    if (uses & ADDRESS && (i->a == RZ || i->a % 2)) return wrong(why, "%#x %s: address in R%u", at, name, i->a);
    if (uses & ADDRESS && i->d != RZ && i->d % group) return wrong(why, "%#x %s: R%u doesn't start a group", at, name, i->d);
    if (uses & ADDRESS && i->d == RZ && (group > 1 || uses & WRITES_D)) return wrong(why, "%#x %s: RZ as data", at, name);
    if ((uses & PAIR_A && (i->a == RZ || i->a % 2)) || (uses & PAIR_B && (i->b == RZ || i->b % 2)) || (uses & PAIR_D && (i->d == RZ || i->d % 2)))
        return wrong(why, "%#x %s: a register that doesn't start a pair", at, name);
    const struct { uint8_t n; unsigned length; int used; } named[] = {
        {i->a, uses & (ADDRESS | PAIR_A) ? 2 : 1, (uses & (READS_A | ADDRESS)) || form >= SHFL_BFLY},
        {i->b, uses & PAIR_B ? 2 : 1, uses & READS_B}, {i->c, 1, uses & READS_C}, {i->d, uses & PAIR_D ? 2 : group, uses & (WRITES_D | READS_D)},
    };
    if (form < BRA)
        for (unsigned k = 0; k < 4; ++k)
            if (named[k].used && named[k].n != RZ && named[k].n + named[k].length > registers)
                return wrong(why, "%#x %s: R%u, but the kernel has %u registers", at, name, named[k].n + named[k].length - 1, registers);
    return 0;
}

int sm37_decode(const unsigned char *code, size_t bytes, unsigned registers, struct sm37_program *p, char why[SM37_WHY]) {
    p->code = NULL;
    if (!bytes || bytes % 64 || bytes > 1 << 20) return wrong(why, "a code section of %zu bytes", bytes);
    if (!registers || registers > 255) return wrong(why, "%u registers", registers);
    p->words = (unsigned)(bytes / 8);
    p->registers = registers;
    p->code = calloc(p->words, sizeof *p->code);
    if (!p->code) return wrong(why, "no memory");
    for (unsigned n = 0; n < p->words; ++n) {
        uint64_t w = load64(code + 8 * n);
        int bad = 0;
        // A control word holds seven hint bytes. They are about time, so nothing here looks at them.
        if (n % 8 == 0) bad = (w & ~(((UINT64_C(1) << 56) - 1) << 2)) != UINT64_C(8) << 56 ? wrong(why, "%#x: no control word", 8 * n) : 0;
        else bad = decode_word(w, 8 * n, bytes, registers, &p->code[n], why);
        if (bad) {
            free(p->code);
            p->code = NULL;
            return -1;
        }
    }
    return 0;
}

// --- One warp ---------------------------------------------------------------------------------------

struct run {
    const struct sm37_bank *bank;
    struct sm37_buffer *buffers;
    unsigned count, last;  // the buffer of the last access, which the next one mostly hits too
    unsigned block;
    char *why;
};

static float real(uint32_t bits) {
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

// The card gives this NaN for every operation that has none to pass on.
static uint32_t bits(float v) {
    uint32_t w;
    memcpy(&w, &v, 4);
    return v != v ? 0x7fffffffu : w;
}

static double real64(uint32_t low, uint32_t high) {
    uint64_t w = (uint64_t)high << 32 | low;
    double v;
    memcpy(&v, &w, 8);
    return v;
}

static uint64_t bits64(double v) {
    uint64_t w;
    memcpy(&w, &v, 8);
    return v != v ? UINT64_C(0x7fffffffffffffff) : w;
}

static struct sm37_buffer *find(struct run *x, uint64_t at, unsigned bytes, int store) {
    const char *what = store ? "store" : "load";
    if (at % bytes) {
        wrong(x->why, "address %#llx is not a multiple of %u", (unsigned long long)at, bytes);
        return NULL;
    }
    for (unsigned k = 0; k < x->count; ++k) {
        unsigned n = (x->last + k) % x->count;
        struct sm37_buffer *b = &x->buffers[n];
        if (at < b->at || b->bytes < bytes || at - b->at > b->bytes - bytes) continue;
        x->last = n;
        if (store == !!b->out) return b;
        wrong(x->why, "%s of %u bytes at %#llx, which is in %s", what, bytes, (unsigned long long)at, b->name);
        return NULL;
    }
    wrong(x->why, "%s of %u bytes at %#llx is outside every buffer", what, bytes, (unsigned long long)at);
    return NULL;
}

static int access(struct run *x, struct sm37_warp *w, const struct sm37_inst *i, uint32_t on, uint32_t uses) {
    unsigned words = words_of(uses);
    int store = !!(uses & READS_D);
    EACH {
        if (!(on >> k & 1)) continue;
        uint64_t at = (w->r[i->a][k] | (uint64_t)w->r[i->a + 1][k] << 32) + (uint64_t)(int64_t)(int32_t)i->imm;
        struct sm37_buffer *b = find(x, at, 4 * words, store);
        if (!b) return -1;
        size_t n = (at - b->at) / 4;
        for (unsigned j = 0; j < words; ++j) {
            // RZ is one register, and only a single word can come from it.
            if (!store) memcpy(&w->r[i->d + j][k], b->in + 4 * (n + j), 4);
            else if (b->seen[n + j]) return wrong(x->why, "two stores to %s[%zu]", b->name, n + j);
            else {
                b->seen[n + j] = 1;
                b->out[n + j] = w->r[i->d + j][k];
            }
        }
    }
    if (!store) for (unsigned j = 0; j < words; ++j) w->have[i->d + j] |= on;
    return 0;
}

// All lanes read before any writes.
static int exchange(struct run *x, struct sm37_warp *w, const struct sm37_inst *i, uint32_t on, uint32_t v[SM37_LANES]) {
    if (on != w->active) return wrong(x->why, "exchange under a guard");
    EACH {
        if (!(on >> k & 1)) continue;
        uint32_t from = i->form == SHFL_BFLY ? k ^ i->imm : i->form == SHFL_LANE ? i->imm : w->r[i->b][k];
        if (i->form == SHFL_QUAD) {
            if (from > 3) return wrong(x->why, "no lane of the four has that number");
            from |= k & 28;
        }
        from &= 31;
        if (!(on >> from & 1)) return wrong(x->why, "exchange with a lane that has left");
        if (!(w->have[i->a] >> from & 1)) return wrong(x->why, "R%u is read before it is written", i->a);
        v[k] = w->r[i->a][from];
    }
    return 0;
}

// 0, or -1 with the reason in x->why.
#if defined(__x86_64__)
__attribute__((target("avx2,fma")))
#endif
static int step(struct run *x, struct sm37_warp *w, const struct sm37_inst *i, uint32_t on) {
    const uint32_t uses = sm37_forms[i->form].uses;
    const uint32_t *a = w->r[i->a], *b = w->r[i->b], *c = w->r[i->c], imm = i->imm;
    uint32_t v[SM37_LANES], upper[SM37_LANES], wide = 0, set = 0, fixed = 0;
#define NEEDS(when, n) if ((when) && on & ~w->have[n]) return wrong(x->why, "R%u is read before it is written", (unsigned)(n))
    NEEDS(uses & (READS_A | ADDRESS), i->a);
    NEEDS(uses & ADDRESS, i->a + 1);
    NEEDS(uses & READS_B, i->b);
    NEEDS(uses & READS_C, i->c);
    NEEDS(uses & PAIR_A, i->a + 1);
    NEEDS(uses & PAIR_B, i->b + 1);
    if (uses & READS_D) for (unsigned j = 0; j < words_of(uses); ++j) NEEDS(1, i->d + j);
#undef NEEDS
    if (uses & ADDRESS) return access(x, w, i, on, uses);
    if (i->form == MOV_BANK || i->form == IADD_CC_BANK || i->form == IADD_X_BANK) {
        if (imm >= SM37_BANK_WORDS || !x->bank->given[imm]) return wrong(x->why, "c[0x0][%#x] is read, which this launch doesn't set", 4 * imm);
        fixed = x->bank->word[imm];
    }
    if ((i->form == IADD_X || i->form == IADD_X_BANK) && on & ~w->carry_known) return wrong(x->why, "the carry is read before it is written");

    // A sum with its carry in `wide`.
#define SUM(q, more) EACH { uint64_t s = (uint64_t)a[k] + (q) + (more); v[k] = (uint32_t)s; wide |= (uint32_t)(s >> 32) << k; }
    switch (i->form) {
    case MOV_BANK: EACH v[k] = fixed; break;
    case MOV: EACH v[k] = b[k]; break;
    case MOV32I: EACH v[k] = imm; break;
    case S2R: EACH v[k] = i->b == TID_X ? k : i->b == CTAID_X ? x->block : 0; break;
    case IADD32I: EACH v[k] = a[k] + imm; break;
    case IADD32I_CC: SUM(imm, 0) break;
    case IADD: EACH v[k] = a[k] + b[k]; break;
    case IADD_CC: SUM(b[k], 0) break;
    case IADD_X: EACH v[k] = a[k] + b[k] + (w->carry >> k & 1); break;
    case ISUB: EACH v[k] = a[k] - b[k]; break;
    case IADD_CC_BANK: SUM(fixed, 0) break;
    case IADD_X_BANK: EACH v[k] = a[k] + fixed + (w->carry >> k & 1); break;
    case IMUL32I: EACH v[k] = a[k] * imm; break;
    case SHL: EACH v[k] = a[k] << imm; break;
    case SHR: EACH v[k] = a[k] >> imm; break;
    case SHF_R: EACH v[k] = (uint32_t)(((uint64_t)c[k] << 32 | a[k]) >> (b[k] < 32 ? b[k] : 32)); break;
    case SHF_R_W: EACH v[k] = (uint32_t)(((uint64_t)c[k] << 32 | a[k]) >> imm); break;
    case AND32I: EACH v[k] = a[k] & imm; break;
    case OR: EACH v[k] = a[k] | b[k]; break;
    case XOR: EACH v[k] = a[k] ^ b[k]; break;
    case PRMT:
        EACH {
            uint64_t both = (uint64_t)c[k] << 32 | a[k];
            v[k] = 0;
            for (unsigned j = 0; j < 4; ++j) v[k] |= (uint32_t)(both >> 8 * (imm >> 4 * j & 7) & 0xff) << 8 * j;
        }
        break;
    case FFMA: EACH v[k] = bits(__builtin_fmaf(real(a[k]), real(b[k]), real(c[k]))); break;
    case FFMA_MINUS: EACH v[k] = bits(__builtin_fmaf(real(a[k]), real(b[k]), real(c[k] ^ 0x80000000u))); break;
    case FADD: EACH v[k] = bits(real(a[k]) + real(b[k])); break;
    case FADD_MINUS: EACH v[k] = bits(real(a[k]) + real(b[k] ^ 0x80000000u)); break;
    case FMUL: EACH v[k] = bits(real(a[k]) * real(b[k])); break;
    case FMUL32I: EACH v[k] = bits(real(a[k]) * real(imm)); break;
#define A64 real64(a[k], w->r[i->a + 1][k])
#define B64 real64(b[k], w->r[i->b + 1][k])
#define PAIR(value) EACH { uint64_t whole = bits64(value); v[k] = (uint32_t)whole; upper[k] = (uint32_t)(whole >> 32); }
    case F2F_WIDEN: PAIR((double)real(b[k])) break;
    case F2F_NARROW: EACH v[k] = bits((float)B64); break;
    case DADD: PAIR(A64 + B64) break;
    case DADD_MINUS: PAIR(A64 - B64) break;
    case DMUL: PAIR(A64 * B64) break;
#undef PAIR
#undef B64
#undef A64
    case ICMP_NE: EACH v[k] = c[k] ? a[k] : b[k]; break;
    case ISETP_NE: EACH set |= (uint32_t)(a[k] != b[k]) << k; break;
    case ISETP_GT: EACH set |= (uint32_t)(a[k] > b[k]) << k; break;
    case ISETP_GE: EACH set |= (uint32_t)(a[k] >= b[k]) << k; break;
    case SHFL_BFLY: case SHFL_QUAD: case SHFL_IDX: case SHFL_LANE:
        if (exchange(x, w, i, on, v)) return -1;
        break;
    default: return wrong(x->why, "no such form");
    }
#undef SUM
    if (i->form == IADD32I_CC || i->form == IADD_CC || i->form == IADD_CC_BANK) {
        w->carry = (w->carry & ~on) | (wide & on);
        w->carry_known |= on;
    }
    if (uses & WRITES_P) {
        w->p[i->p] = (w->p[i->p] & ~on) | (set & on);
        w->known[i->p] |= on;
    } else if (i->d != RZ) {
        uint32_t *d = w->r[i->d];
        if (on == ALL) memcpy(d, v, sizeof v);
        else EACH d[k] = on >> k & 1 ? v[k] : d[k];
        w->have[i->d] |= on;
        if (uses & PAIR_D) {
            d = w->r[i->d + 1];
            EACH d[k] = on >> k & 1 ? upper[k] : d[k];
            w->have[i->d + 1] |= on;
        }
    }
    return 0;
}

// Until every lane has left. Lanes may leave one by one, but a branch needs them all to agree. Returns the instructions
// issued, or 0 with the reason.
static uint64_t block(struct run *x, const struct sm37_program *p, struct sm37_warp *w, uint64_t limit, sm37_trace trace) {
    uint64_t steps = 0;
    memset(w, 0, sizeof *w);
    w->have[RZ] = w->known[7] = w->p[7] = w->active = ALL;
    for (unsigned pc = 0; w->active;) {
        if (pc % 8 == 0) ++pc;
        if (pc >= p->words) return wrong(x->why, "runs off the end"), 0;
        const struct sm37_inst *i = &p->code[pc];
        const unsigned at = 8 * pc++;
        char why[SM37_WHY];
        int bad = 0;
        uint32_t on = w->active;
        unsigned guard = i->guard & 7;
        if (++steps > limit) bad = wrong(x->why, "doesn't end");
        else if (w->active & ~w->known[guard]) bad = wrong(x->why, "P%u is read before it is written", guard);
        else {
            on &= i->guard & 8 ? ~w->p[guard] : w->p[guard];
            if (i->form == BRA) {
                if (on && on != w->active) bad = wrong(x->why, "lanes part");
                else if (on) pc = i->imm;
            } else if (i->form == EXIT) w->active &= ~on;
            else if (i->form != NOP && (on || i->form >= SHFL_BFLY)) bad = step(x, w, i, on);
        }
        if (bad) {
            memcpy(why, x->why, sizeof why);
            wrong(x->why, "block %u, %#x %s: %.120s", x->block, at, sm37_forms[i->form].name, why);
            return 0;
        }
        if (trace) trace(at, w);
    }
    return steps;
}

uint64_t sm37_run(const struct sm37_program *p, const struct sm37_bank *bank, unsigned blocks, struct sm37_buffer *buffers, unsigned count,
                  uint64_t limit, sm37_trace trace, char why[SM37_WHY]) {
    struct run x = {.bank = bank, .buffers = buffers, .count = count, .why = why};
    uint64_t total = 0;
    static _Thread_local struct sm37_warp warp;
    if (!p->code || !blocks || !count) return wrong(why, "nothing to run"), 0;
    // Whatever the program under test does to rounding or subnormals is not the card's.
    fenv_t before;
    fegetenv(&before);
    fesetenv(FE_DFL_ENV);
    for (x.block = 0; x.block < blocks; ++x.block) {
        uint64_t steps = block(&x, p, &warp, limit, trace);
        if (!steps) {
            total = 0;
            break;
        }
        total += steps;
    }
    fesetenv(&before);
    return total;
}

// --- The cubin ---------------------------------------------------------------------------------------

static int inside(uint64_t at, uint64_t length, uint64_t bytes) { return at <= bytes && length <= bytes - at; }

size_t sm37_image_bytes(const unsigned char *image, size_t most) {
    Elf64_Ehdr h;
    if (most < sizeof h) return 0;
    memcpy(&h, image, sizeof h);
    if (memcmp(h.e_ident, ELFMAG, SELFMAG) || h.e_ident[EI_CLASS] != ELFCLASS64 || h.e_ident[EI_DATA] != ELFDATA2LSB || h.e_machine != EM_CUDA ||
        h.e_shentsize != sizeof(Elf64_Shdr) || (h.e_phnum && h.e_phentsize != sizeof(Elf64_Phdr))) return 0;
    uint64_t heads = (uint64_t)h.e_shnum * sizeof(Elf64_Shdr), segments = (uint64_t)h.e_phnum * sizeof(Elf64_Phdr), end = sizeof h;
    if (!inside(h.e_shoff, heads, most) || !inside(h.e_phoff, segments, most)) return 0;
    if (heads && h.e_shoff + heads > end) end = h.e_shoff + heads;
    if (segments && h.e_phoff + segments > end) end = h.e_phoff + segments;
    for (unsigned n = 0; n < h.e_shnum; ++n) {
        Elf64_Shdr s;
        memcpy(&s, image + h.e_shoff + n * sizeof s, sizeof s);
        if (s.sh_type == SHT_NULL || s.sh_type == SHT_NOBITS) continue;
        if (!inside(s.sh_offset, s.sh_size, most)) return 0;
        if (s.sh_offset + s.sh_size > end) end = s.sh_offset + s.sh_size;
    }
    return end;
}

// The section `prefix``name`, or -1.
static int section(const unsigned char *image, size_t bytes, const char *prefix, const char *name, Elf64_Shdr *out) {
    Elf64_Ehdr h;
    memcpy(&h, image, sizeof h);
    Elf64_Shdr strings;
    if (h.e_shstrndx >= h.e_shnum) return -1;
    memcpy(&strings, image + h.e_shoff + h.e_shstrndx * sizeof strings, sizeof strings);
    size_t first = strlen(prefix), length = first + strlen(name) + 1;
    for (unsigned n = 0; n < h.e_shnum; ++n) {
        memcpy(out, image + h.e_shoff + n * sizeof *out, sizeof *out);
        if (out->sh_type == SHT_NULL || out->sh_type == SHT_NOBITS || !inside(out->sh_offset, out->sh_size, bytes)) continue;
        if (!inside(out->sh_name, length, strings.sh_size) || !inside(strings.sh_offset, strings.sh_size, bytes)) continue;
        const char *said = (const char *)image + strings.sh_offset + out->sh_name;
        if (!memcmp(said, prefix, first) && !memcmp(said + first, name, length - first)) return 0;
    }
    return -1;
}

int sm37_read(const unsigned char *image, size_t bytes, const char *name, struct sm37_kernel *k, char why[SM37_WHY]) {
    Elf64_Shdr text, info, constants;
    memset(k, 0, sizeof *k);
    if (strlen(name) >= sizeof k->name) return wrong(why, "a name that long");
    if (!bytes || sm37_image_bytes(image, bytes) != bytes) return wrong(why, "not a whole cubin");
    if (section(image, bytes, ".text.", name, &text) || section(image, bytes, ".nv.info.", name, &info) ||
        section(image, bytes, ".nv.constant0.", name, &constants)) return wrong(why, "%s: no code, facts or constants", name);
    strcpy(k->name, name);
    // Records of a format byte, a tag, and either a value of 16 bits or a length and that many bytes.
    const unsigned char *at = image + info.sh_offset, *end = at + info.sh_size;
    unsigned seen = 0, area = 0;
    while (at < end) {
        if (end - at < 4) return wrong(why, "%s: .nv.info is cut off", name);
        unsigned format = at[0], tag = at[1], value = at[2] | at[3] << 8;
        const unsigned char *body = at + 4;
        size_t length = format == 4 ? value : 0;
        if (format < 1 || format > 4 || (size_t)(end - body) < length) return wrong(why, "%s: .nv.info record %#x", name, format);
        if (format == 3 && tag == 0x19) k->param_bytes = value;
        if (format == 4 && tag == 0x0a && length == 8) area = load32(body + 4);
        if (format == 4 && tag == 0x17) {
            if (length != 12) return wrong(why, "%s: a parameter record of %zu bytes", name, length);
            uint32_t place = load32(body + 4), n = place & 0xffff, size = load32(body + 8) >> 18;
            if (n >= SM37_PARAMS || seen >> n & 1 || (size != 4 && size != 8) || (place >> 16) % size) return wrong(why, "%s: parameter %u", name, n);
            seen |= 1u << n;
            ++k->params;
            k->param[n].at = (uint16_t)(place >> 16);
            k->param[n].bytes = (uint16_t)size;
        }
        at = body + length;
    }
    if (!k->params || seen != (1u << k->params) - 1) return wrong(why, "%s: parameters are missing", name);
    for (unsigned n = 0; n < k->params; ++n)
        if (k->param[n].at + k->param[n].bytes > k->param_bytes) return wrong(why, "%s: parameter %u is outside the area", name, n);
    if (area != (0x140 | k->param_bytes << 16) || constants.sh_size != 0x140 + k->param_bytes || constants.sh_size > 4 * SM37_BANK_WORDS)
        return wrong(why, "%s: a constant bank of %llu bytes", name, (unsigned long long)constants.sh_size);
    sm37_sha256(image + text.sh_offset, text.sh_size, k->sha256);
    char more[SM37_WHY];
    if (sm37_decode(image + text.sh_offset, text.sh_size, text.sh_info >> 24, &k->program, more)) return wrong(why, "%s: %.120s", name, more);
    return 0;
}

// --- SHA-256 -----------------------------------------------------------------------------------------

static uint32_t turn(uint32_t v, unsigned n) { return v >> n | v << (32 - n); }

static void mix(uint32_t h[8], const unsigned char *in) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
        0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
        0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
        0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
        0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t w[64], s[8];
    for (unsigned n = 0; n < 16; ++n) w[n] = (uint32_t)in[4 * n] << 24 | (uint32_t)in[4 * n + 1] << 16 | (uint32_t)in[4 * n + 2] << 8 | in[4 * n + 3];
    for (unsigned n = 16; n < 64; ++n) {
        uint32_t p = w[n - 15], q = w[n - 2];
        w[n] = w[n - 16] + (turn(p, 7) ^ turn(p, 18) ^ p >> 3) + w[n - 7] + (turn(q, 17) ^ turn(q, 19) ^ q >> 10);
    }
    memcpy(s, h, sizeof s);
    for (unsigned n = 0; n < 64; ++n) {
        uint32_t e = s[4], a = s[0];
        uint32_t t = s[7] + (turn(e, 6) ^ turn(e, 11) ^ turn(e, 25)) + ((e & s[5]) ^ (~e & s[6])) + K[n] + w[n];
        uint32_t u = (turn(a, 2) ^ turn(a, 13) ^ turn(a, 22)) + ((a & s[1]) ^ (a & s[2]) ^ (s[1] & s[2]));
        memmove(s + 1, s, 7 * sizeof *s);
        s[4] += t;
        s[0] = t + u;
    }
    for (unsigned n = 0; n < 8; ++n) h[n] += s[n];
}

void sm37_sha256(const void *data, size_t bytes, char hex[65]) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const unsigned char *in = data;
    size_t left = bytes;
    for (; left >= 64; in += 64, left -= 64) mix(h, in);
    unsigned char last[128] = {0};
    if (left) memcpy(last, in, left);
    last[left] = 0x80;
    size_t end = left < 56 ? 64 : 128;
    for (unsigned n = 0; n < 8; ++n) last[end - 1 - n] = (unsigned char)((uint64_t)bytes * 8 >> 8 * n);
    for (size_t n = 0; n < end; n += 64) mix(h, last + n);
    for (unsigned n = 0; n < 8; ++n) snprintf(hex + 8 * n, 9, "%08x", h[n]);
}
