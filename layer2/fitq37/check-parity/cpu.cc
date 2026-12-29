// Runs jobs from standard input on the projection of the original engine, reference/fitq_cpu.cpp as it is and compiled on its own.
//
// With an argument it runs a model of another arithmetic instead, to show how far each lands from the original:
//   today    the production kernels: all products of a row in one FP32 chain, sums as FP32 trees, a transform with a fused step
//   chain    16 products in an FP32 chain, each chain added in FP64. Input sums, centre, scales and transform as in the original
//   fp64     every product added in FP64, and the rest as in the original
//
// A job is a code name of 8 bytes, rows, inputs and 1 with a mask as 32-bit integers, then input signs, x, streams, row scales,
// output signs and mask without gaps. The answer is the scratch, inputs + 128 words, and y. Words that nobody wrote are 7fc0dead.
#include "fitq_projection.h"
#include <cmath>
#include <vector>
// The text once more under other names, for its decoder and its transform.
#define fitq_cpu_input again_input
#define fitq_cpu_project again_project
#include "fitq_cpu.cpp"
#undef fitq_cpu_input
#undef fitq_cpu_project

static float tree(const float *values, int length) {
    std::vector<float> v(values, values + length);
    for (; length > 1; length /= 2)
        for (int i = 0; i < length / 2; ++i) v[i] = v[2 * i] + v[2 * i + 1];
    return v[0];
}

static void sums_as_trees(float *scratch, int inputs) {
    for (int b = 0; b < inputs / 128; ++b) {
        float plain[128];
        for (int i = 0; i < 128; ++i) plain[i] = scratch[b * 128 + i] / fitq_scratch_scale(i);
        scratch[inputs + b] = tree(plain, 128);
    }
}

// The transform without its first step, which has the scales in it.
static void rest_of_hadamard(float *v) {
    for (int m = 2; m < 128; m *= 2)
        for (int i = 0; i < 128; i += 2 * m)
            for (int j = i; j < i + m; ++j) {
                const float a = v[j], b = v[j + m];
                v[j] = a + b;
                v[j + m] = a - b;
            }
    for (int i = 0; i < 128; ++i) v[i] *= 0.0883883461f;
}

template<class C> static void model(char way, const uint32_t *streams, const float *scales, const uint32_t *signs, const uint8_t *mask,
                                    float *y, const float *scratch, int rows, int inputs) {
    float unit;
    const uint32_t bits = C::Unit;
    std::memcpy(&unit, &bits, 4);
    for (int first = 0; first < rows; first += 128) {
        double wide[128] = {};
        float narrow[128] = {}, v[128];
        for (int k = 0; k < inputs / 16; ++k)
            for (int lane = 0; lane < 32; ++lane) {
                uint8_t level[4][16];
                decode_v4<C>(streams + (size_t(k) * (rows / 16) + first / 16) * C::Words, lane, level);
                for (int r = 0; r < 4; ++r) {
                    const int row = lane * 4 + r;
                    float chain = way == 't' ? narrow[row] : 0;
                    for (int i = 0; i < 16; ++i) {
                        const float a = scratch[k * 16 + i] / fitq_scratch_scale(i), w = level[r][i];
                        if (way == 'f') wide[row] += double(a) * w;
                        else chain = std::fma(a, w, chain);
                    }
                    if (way == 't') narrow[row] = chain;
                    else if (way == 'c') wide[row] += chain;
                }
            }
        if (way == 't') {
            float lanes[32] = {};
            for (int b = 0; b < inputs / 128; ++b) lanes[b % 32] += scratch[inputs + b];
            const float total = tree(lanes, 32), centre = -0.5f * C::Centre2;
            for (int i = 0; i < 128; i += 2) {
                const float even = std::fma(total, centre, narrow[i]), scale = unit * scales[first + i];
                const float odd = std::fma(total, centre, narrow[i + 1]) * (unit * scales[first + i + 1]);
                v[i] = std::fma(even, scale, odd);
                v[i + 1] = std::fma(even, scale, -odd);
            }
            rest_of_hadamard(v);
        } else {
            double centre = 0;
            for (int b = 0; b < inputs / 128; ++b) centre += scratch[inputs + b];
            centre *= 0.5 * C::Centre2;
            for (int i = 0; i < 128; ++i) v[i] = float((wide[i] - centre) * unit * scales[first + i]);
            hadamard(v);
        }
        for (int i = 0; i < 128; ++i) y[first + i] = mask && !mask[first + i] ? 0.0f : v[i] * sign(signs, first + i);
    }
}

template<class T> static bool take(std::vector<T> &v, size_t n) {
    v.resize(n);
    return std::fread(v.data(), sizeof(T), n, stdin) == n;
}

int main(int argc, char **argv) {
    const char way = argc > 1 ? argv[1][0] : 0;
    struct { char code[8]; int32_t rows, inputs, masked; } head;
    while (std::fread(&head, sizeof head, 1, stdin) == 1) {
        int words = 0;
        for (const FitqCode &c : FITQ_CODES) if (!std::strncmp(c.name, head.code, 8)) words = c.words;
        if (!words || head.rows < 128 || head.inputs < 128 || head.rows % 128 || head.inputs % 128) return 2;
        const size_t rows = head.rows, inputs = head.inputs;
        std::vector<uint32_t> input_signs, streams, output_signs;
        std::vector<float> x, scales;
        std::vector<uint8_t> mask;
        if (!take(input_signs, inputs / 32) || !take(x, inputs) || !take(streams, inputs / 16 * (rows / 16) * words) ||
            !take(scales, rows) || !take(output_signs, rows / 32) || !take(mask, head.masked ? rows : 0)) return 3;
        const uint32_t fill = 0x7fc0dead;
        float nobody;
        std::memcpy(&nobody, &fill, 4);
        std::vector<float> scratch(inputs + 128, nobody), y(rows, nobody);
        const uint8_t *kept = head.masked ? mask.data() : nullptr;
        if (fitq_cpu_input(input_signs.data(), x.data(), scratch.data(), head.inputs, 1)) return 4;
        if (way == 't') sums_as_trees(scratch.data(), head.inputs);
        if (!way) {
            if (fitq_cpu_project(head.code, streams.data(), scales.data(), output_signs.data(), kept, y.data(), scratch.data(), head.rows,
                                 head.inputs, 1, 0, head.rows)) return 4;
        }
#define MODEL(c) \
        else if (!std::strncmp(head.code, #c, 8)) \
            model<c>(way, streams.data(), scales.data(), output_signs.data(), kept, y.data(), scratch.data(), head.rows, head.inputs);
        MODEL(fq1p5) MODEL(fq1p75) MODEL(fq2) MODEL(fq2p5) MODEL(fq4) MODEL(fq4p5) MODEL(fq5) MODEL(fq5p5) MODEL(fq6)
        for (const auto *v : {&scratch, &y}) if (std::fwrite(v->data(), 4, v->size(), stdout) != v->size()) return 5;
    }
    return std::ferror(stdin) || std::fflush(stdout) ? 6 : 0;
}
