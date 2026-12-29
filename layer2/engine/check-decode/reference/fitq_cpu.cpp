// CPU fallback for the kernels in fitq_projection.cu, on the same format code (fitq_core.h). Version 4:
// - Reads streams in the v4 word order (fitq_reorder()). Never give it v1-v3 streams for codes that reorder.
// - Reads and writes v3/v4 scaled scratch (fitq_scratch_scale()). Never give it v1 or v2 scratch.
// One cubin and one CPU fallback of version 4 are safe together. y is bit for bit that of the v1/v3 fallback.
// g++ -O3 -march=native -fopenmp-simd -c fitq_cpu.cpp
#include "fitq_core.h"
#include "fitq_projection.h"

#include <cstring>

using namespace fitq;

static void hadamard(float *v) {
    for (int m = 1; m < 128; m *= 2)
        for (int i = 0; i < 128; i += 2 * m)
            for (int j = i; j < i + m; ++j) {
                const float a = v[j], b = v[j + m];
                v[j] = a + b;
                v[j + m] = a - b;
            }
    for (int i = 0; i < 128; ++i) v[i] *= 0.0883883461f;
}

static float sign(const uint32_t *signs, int i) { return signs[i / 32] >> (i % 32) & 1 ? -1.0f : 1.0f; }

static bool whole(int n, int most) { return n > 0 && n <= most && n % 128 == 0; }

int fitq_cpu_input(const uint32_t *input_signs, const float *x, float *scratch, int n_in, int tokens) {
    if (!whole(n_in, 16384) || tokens < 1) return -1;
    for (int t = 0; t < tokens; ++t, x += n_in, scratch += n_in + 128)
        for (int b = 0; b < n_in / 128; ++b) {
            float v[128];
            double sum = 0;  // times the centre later, so its rounding would be most of the error in y
            for (int i = 0; i < 128; ++i) v[i] = x[b * 128 + i] * sign(input_signs, b * 128 + i);
            hadamard(v);
            for (int i = 0; i < 128; ++i) sum += v[i];
            for (int i = 0; i < 128; ++i) scratch[b * 128 + i] = v[i] * fitq_scratch_scale(i);
            scratch[n_in + b] = float(sum);
        }
    return 0;
}

static inline void unpack_coarse12(const uint32_t *slab, int l, uint32_t &x0, uint32_t &x1, uint32_t &x2) {
    if (l < 24) {
        x0 = slab[l * 4 + 0]; x1 = slab[l * 4 + 1]; x2 = slab[l * 4 + 2];
    } else {
        const int k = l - 24;
        x0 = slab[(k + 0) * 4 + 3]; x1 = slab[(k + 8) * 4 + 3]; x2 = slab[(k + 16) * 4 + 3];
    }
}

static inline void unpack_lane14(const uint32_t *slab, int l, uint32_t &x0, uint32_t &x1, uint32_t &x2, uint32_t &w4) {
    if (l < 28) {
        x0 = slab[l * 4 + 0]; x1 = slab[l * 4 + 1]; x2 = slab[l * 4 + 2];
    } else {
        const int k = l - 28;
        x0 = slab[(24 + k) * 4 + 3]; x1 = slab[(20 + k) * 4 + 3]; x2 = slab[(16 + k) * 4 + 3];
    }
    w4 = slab[(l >> 1) * 4 + 3] << ((l & 1) * 16);
}

#if defined(__GNUC__) || defined(__clang__)
#define FQ_NOINLINE __attribute__((noinline))
#else
#define FQ_NOINLINE
#endif

// The levels of rows 4*lane..4*lane+3 of an 8-tile (128-row) slab in v4 word order, 16 inputs each.
template<class C> static FQ_NOINLINE void decode_v4(const uint32_t *slab, int lane, uint8_t out[4][16]) {
    uint32_t w[Ring<C>::Take], f[2 * C::Fine + 1] = {};
    const int tau = lane >> 2, g = lane & 3, prev_g = (g + 3) & 3;
    const int prev_lane = (lane & ~3) | prev_g;

    if (C::Words == 14) {  // fq1p75: 8-tile slab, odd groups already aligned
        uint32_t p0, p1, p2, pw4;
        unpack_lane14(slab, lane, w[1], w[2], w[3], w[4]);
        unpack_lane14(slab, prev_lane, p0, p1, p2, pw4);
        w[0] = (p2 << 16) | (pw4 >> 16);
    } else if (C::Coarse == 12) {  // fq1p5, fq5p5: 8-tile slab
        uint32_t p0, p1, p2;
        unpack_coarse12(slab, lane, w[1], w[2], w[3]);
        unpack_coarse12(slab, prev_lane, p0, p1, p2);
        w[0] = p2;
        if (C::Fine == 4) {
            for (int j = 0; j < 8; ++j) f[j] = slab[96 + lane * 8 + j];
        }
    } else {  // single-tile layouts: fq2, fq2p5, fq4, fq4p5, fq5, fq6
        const uint32_t *tile = slab + tau * C::Words;
        for (int j = 0; j < 4; ++j) w[1 + j] = tile[g * 4 + j];
        if (C::Coarse == 20) {
            const int w5_off = C::Fine == 2 ? 32 : 16;
            w[5] = tile[w5_off + g];
            w[0] = tile[w5_off + prev_g];
        } else {
            w[0] = tile[prev_g * 4 + 3];
        }
        if (C::Fine == 2) {
            for (int j = 0; j < 4; ++j) f[j] = tile[16 + g * 4 + j];
        } else if (C::Fine == 3) {
            for (int j = 0; j < 4; ++j) f[j] = tile[16 + g * 4 + j];
            f[4] = tile[32 + g * 2 + 0];
            f[5] = tile[32 + g * 2 + 1];
        } else if (C::Fine == 4) {
            for (int j = 0; j < 8; ++j) f[j] = tile[16 + g * 8 + j];
        }
    }

    for (int r = 0; r < 4; ++r)
        for (int q = 0; q < 4; ++q) {
            const int t = C::V == 8 ? r * 2 + q / 2 : r * 4 + q;
            const uint32_t u = levels<C>(state<C>(w, t), t, q % 2, fine_bits<C>(f, t));
            for (int i = 0; i < 4; ++i) out[r][q * 4 + i] = uint8_t(u >> 8 * i);
        }
}

template<class C> static void project(const uint32_t *streams, const float *row_scales, const uint32_t *output_signs,
                                      const uint8_t *mask, float *y, const float *scratch, int n_out, int n_in,
                                      int tokens, int first, int last) {
    float unit;
    const uint32_t bits = C::Unit;
    std::memcpy(&unit, &bits, 4);
    enum { Batch = 16 };
    for (int t0 = 0; t0 < tokens; t0 += Batch) {
        const int batch = tokens - t0 < Batch ? tokens - t0 : int(Batch);
        for (int n0 = first; n0 < last; n0 += 128) {
            double acc[Batch][128] = {};
            for (int k = 0; k < n_in / 16; ++k) {
                float plain[Batch][16];  // the 16 activations of each token without their scale, exact
                for (int t = 0; t < batch; ++t)
                    for (int i = 0; i < 16; ++i)
                        plain[t][i] = scratch[size_t(t0 + t) * (n_in + 128) + k * 16 + i] / fitq_scratch_scale(i);
                const uint32_t *slab = streams + (size_t(k) * (n_out / 16) + n0 / 16) * C::Words;
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t level[4][16];
                    decode_v4<C>(slab, lane, level);
                    for (int r = 0; r < 4; ++r) {
                        float w[16];
                        for (int i = 0; i < 16; ++i) w[i] = level[r][i];
                        for (int t = 0; t < batch; ++t) {
                            const float *a = plain[t];
                            float s = 0;
#pragma omp simd reduction(+ : s)
                            for (int i = 0; i < 16; ++i) s += a[i] * w[i];
                            acc[t][lane * 4 + r] += s;
                        }
                    }
                }
            }
            for (int t = 0; t < batch; ++t) {
                const float *sums = scratch + size_t(t0 + t) * (n_in + 128) + n_in;
                double centre = 0;
                for (int b = 0; b < n_in / 128; ++b) centre += sums[b];
                centre *= 0.5 * C::Centre2;
                float v[128];
                for (int i = 0; i < 128; ++i) v[i] = float((acc[t][i] - centre) * unit * row_scales[n0 + i]);
                hadamard(v);
                float *out = y + size_t(t0 + t) * n_out + n0;
                for (int i = 0; i < 128; ++i)
                    out[i] = mask && !mask[n0 + i] ? 0.0f : v[i] * sign(output_signs, n0 + i);
            }
        }
    }
}

int fitq_cpu_project(const char *code, const uint32_t *streams, const float *row_scales, const uint32_t *output_signs,
                     const uint8_t *mask, float *y, const float *scratch, int n_out, int n_in, int tokens, int first,
                     int last) {
    if (!whole(n_in, 16384) || !whole(n_out, 1 << 30) || tokens < 1 || first < 0 || first > last || last > n_out ||
        first % 128 || last % 128)
        return -1;
#define CODE(c) \
    if (!std::strcmp(code, #c)) \
        return project<c>(streams, row_scales, output_signs, mask, y, scratch, n_out, n_in, tokens, first, last), 0;
    CODE(fq1p5) CODE(fq1p75) CODE(fq2) CODE(fq2p5) CODE(fq4) CODE(fq4p5) CODE(fq5) CODE(fq5p5) CODE(fq6)
    return -1;
}
