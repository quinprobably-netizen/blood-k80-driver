// The packed format itself: FITQ 2.0 trellis windows, hashes and refinement bits.
// Shared by the CUDA kernels and the CPU fallback. Format by Morrowmake (CC BY 4.0), FORMAT.md sections 2-3.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define FQ_FN __host__ __device__ __forceinline__
#else
#define FQ_FN inline
#endif

namespace fitq {

// V weights and Step stream bits per trellis step, Nibbles summed per weight (2, 3 or 4),
// Fine extra bits per weight, level = Scale * sum + Delta * fine.
template<int V_, int Step_, int Nibbles_, int Fine_, int Scale_, int Delta_, int Centre2_, uint32_t Unit_>
struct Code {
    static const int V = V_, Step = Step_, Nibbles = Nibbles_, Fine = Fine_, Scale = Scale_, Delta = Delta_;
    static const int Steps = 64 / V;                 // in a group of four rows by 16 inputs
    static const int Coarse = 1024 / V * Step / 128; // words in the ring of a tile
    static const int Words = Coarse + 8 * Fine;
    static const int Window = Step == 6 ? 24 : 32;   // state bits
    static const int Centre2 = Centre2_;
    static const uint32_t Unit = Unit_;
};
// The shifts in levels() cover these pairs of Scale and Delta only.
typedef Code<8, 12, 2, 0, 1, 0,  30, 0x3E19EED5u> fq1p5;
typedef Code<4,  7, 2, 0, 1, 0,  30, 0x3E24ED9Bu> fq1p75;
typedef Code<4,  8, 3, 0, 1, 0,  45, 0x3E004030u> fq2;
typedef Code<4, 10, 3, 0, 1, 0,  45, 0x3E05617Au> fq2p5;
typedef Code<4,  8, 3, 2, 1, 4,  57, 0x3DF62ACFu> fq4;
typedef Code<4, 10, 3, 2, 1, 4,  57, 0x3DFCE181u> fq4p5;
typedef Code<4,  8, 3, 3, 4, 7, 229, 0x3D073D59u> fq5;
typedef Code<4,  6, 3, 4, 3, 4, 195, 0x3D1DDC2Bu> fq5p5;
typedef Code<4,  8, 4, 4, 3, 4, 240, 0x3D116618u> fq6;

// A tile is 16 rows by 16 inputs. Four neighbouring rows ("group" g of 0..3) are a run of the ring that starts
// at a word, so all shifts below are known when compiling. Only fq1p75 starts odd groups in the middle of a word.
template<class C> struct Ring {
    static const int Bits = C::Steps * C::Step;      // of one group
    static const int Take = (Bits + 31) / 32 + 1;    // words to load, the one before the group first
    static const bool Half = Bits % 32 != 0;
};

// Which word of the tile is the i-th to load for group g.
template<class C> FQ_FN int ring_word(int g, int i) {
    int at = g * Ring<C>::Bits / 32 + i - 1;
    return at < 0 ? at + C::Coarse : at;
}

FQ_FN uint32_t funnel(uint32_t hi, uint32_t lo, int right) {  // (hi:lo) >> right, 0 < right < 32
#ifdef __CUDA_ARCH__
    return __funnelshift_r(lo, hi, right);
#else
    return hi << (32 - right) | lo >> right;
#endif
}

// fq1p75, odd groups: move the run to the start of a word. The last word keeps 16 useful bits.
template<class C> FQ_FN void align(uint32_t *w, int g) {
    if (!Ring<C>::Half) return;
    const int n = Ring<C>::Take;
    const int half = (g & 1) * 16;
    for (int i = 0; i < n; ++i) {
        const uint32_t next = i + 1 < n ? w[i + 1] : 0;
#ifdef __CUDA_ARCH__
        w[i] = __funnelshift_l(next, w[i], half);
#else
        w[i] = half ? w[i] << 16 | next >> 16 : w[i];
#endif
    }
}

// The state after step t of the group, from the loaded words.
template<class C> FQ_FN uint32_t state(const uint32_t *w, int t) {
    const int end = (t + 1) * C::Step, word = (end + 31) / 32, right = word * 32 - end;
    const uint32_t s = right ? funnel(w[word - 1], w[word], right) : w[word];
    return C::Window == 32 ? s : s & 0xffffffu;
}

FQ_FN uint32_t low(uint32_t a) { return a & 0x0f0f0f0fu; }

// Four levels, one per byte, for part 0 (the only one if V is 4) or 1 of a step. fine: that step's extra bits.
template<class C> FQ_FN uint32_t levels(uint32_t s, int t, int part, uint32_t fine) {
    const int phase = t & 3;
    const uint32_t k0 = phase == 0 ? 0xA4B0A0D3u : phase == 1 ? 0x56A38BFBu : phase == 2 ? 0x67BC822Du : 0xED744423u;
    const uint32_t k1 = phase == 0 ? 0xCA260199u : phase == 1 ? 0xE0A3BAE7u : phase == 2 ? 0x30541CA5u : 0x6764AA37u;
    if (C::V == 8) {
        const uint32_t a = s * (part ? k1 : k0);
        return low(a) + low(a >> 4);
    }
    const uint32_t a = s * k0;
    uint32_t c = low(a) + low(a >> 4);
    if (C::Nibbles > 2) {
        const uint32_t b = s * k1;
        c += low(b);
        if (C::Nibbles > 3) c += low(b >> 4);
    }
    // Scale * c + Delta * fine by shifts, as integer multiplies are slow on GK210.
    if (C::Scale == 4) return (c << 2) + ((fine << 3) - fine);     // 4, 7
    if (C::Scale == 3) return (c << 1) + ((fine << 2) + c);        // 3, 4
    return C::Fine ? (fine << 2) + c : c;                          // 1, 4
}

// The refinement words of a group follow the ring: 2 * Fine words per group.
template<class C> FQ_FN uint32_t fine_bits(const uint32_t *f, int t) {
    if (C::Fine == 0) return 0;
    if (C::Fine == 2) return f[t / 4] >> 2 * (t % 4) & 0x03030303u;
    if (C::Fine == 4) return f[t / 2] >> 4 * (t % 2) & 0x0f0f0f0fu;
    // Three bits: steps 0..5 of 8 sit in the low six bits of three words, 6 and 7 in the bits left over.
    const uint32_t *u = f + t / 8 * 3;
    const int j = t % 8;
    if (j == 6) return (u[0] >> 6 & 0x03030303u) | (u[1] >> 4 & 0x04040404u);
    if (j == 7) return (u[1] >> 7 & 0x01010101u) | (u[2] >> 5 & 0x06060606u);
    return u[j / 2] >> 3 * (j % 2) & 0x07070707u;
}

}  // namespace fitq
