// The projections of `decode parity` from the code that goes to the card, inside the C++ engine. For parity.py, and never a
// reference: `Weights::host` of a private copy calls launch::project() where the engine has its own CPU code.
//
// The kernels run on the interpreter of fake/sm37_cpu.c. It takes their instructions from an image of the compiler and
// knows no weight format. What the host does before and after a launch is written here a second time, after the text of
// ../decode/parity.blood and not after its code.
//
// IMAGE is the path of a cubin with the nine projection kernels for VECTORS (1 or 2) vectors a launch.
#pragma once
extern "C" {
#include "sm37_cpu.h"
}

namespace launch {

struct Kernels {
    sm37_kernel code[9];
    std::atomic<long> launches{0}, rows{0}, instructions{0};

    Kernels() {
        std::ifstream f(IMAGE, std::ios::binary);
        const string bytes((std::istreambuf_iterator<char>(f)), {});
        for (int i = 0; i < 9; ++i) {
            const string name = string(VECTORS == 2 ? "fitq_project2_" : "fitq_project_") + FITQ_CODES[i].name;
            char why[SM37_WHY] = "";
            require(!sm37_read(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), name.c_str(), &code[i], why), why);
            // For two there are two more, a word that nobody reads and the number of vectors.
            require(code[i].params == (VECTORS == 2 ? 12 : 10), name + ": parameters");
        }
    }
    ~Kernels() {
        std::cerr << "  " << launches << " launches of " << VECTORS << (VECTORS == 2 ? " vectors, " : " vector, ") << rows << " rows, "
                  << instructions << " instructions\n";
    }
};

inline Kernels &kernels() {
    static Kernels all;
    return all;
}

// One launch over whole blocks of 128 rows. y gets every word from the kernel, or this throws.
inline void run(int code, const std::vector<uint32_t> &streams, const float *scales, const uint32_t *signs, const uint8_t *mask,
                const float *scratch, float *y, int rows, int inputs) {
    Kernels &all = kernels();
    const sm37_kernel &k = all.code[code];
    const size_t words = size_t(VECTORS) * rows;
    std::vector<uint32_t> out(words);
    std::vector<uint8_t> seen(words);
    const auto bytes = [](const void *p) { return static_cast<const unsigned char *>(p); };
    // Each argument in a region of its own, so that an access beside its buffer is in none.
    const auto region = [](uint64_t n) { return (n + 1) << 36; };
    sm37_buffer buffers[] = {
        {"y", region(6), 4 * words, nullptr, out.data(), seen.data()},
        {"streams", region(0), 4 * streams.size(), bytes(streams.data()), nullptr, nullptr},
        {"row scales", region(1), 4 * uint64_t(rows), bytes(scales), nullptr, nullptr},
        {"output signs", region(3), uint64_t(rows) / 8, bytes(signs), nullptr, nullptr},
        {"scratch", region(7), 4 * uint64_t(VECTORS) * (inputs + 128), bytes(scratch), nullptr, nullptr},
        {"mask", region(4), uint64_t(rows), mask, nullptr, nullptr},
    };
    sm37_bank bank{};
    const auto put = [&](unsigned at, uint32_t word) { bank.word[at / 4] = word, bank.given[at / 4] = 1; };
    const uint32_t block[] = {32, 1, 1}, grid[] = {uint32_t(rows / 128), 1, 1};
    for (int i = 0; i < 3; ++i) put(0x28 + 4 * i, block[i]), put(0x34 + 4 * i, grid[i]);
    put(0x44, 0);  // the stack pointer. The code loads it and uses no stack
    for (int n = 0; n < 8; ++n) {
        // Input signs and x get an address with nothing behind it: they are the input kernel's. No mask is 0.
        const uint64_t at = n == 4 && !mask ? 0 : region(n);
        put(0x140 + k.param[n].at, uint32_t(at)), put(0x144 + k.param[n].at, uint32_t(at >> 32));
    }
    put(0x140 + k.param[8].at, uint32_t(rows)), put(0x140 + k.param[9].at, uint32_t(inputs));
    put(0x18c, VECTORS == 2 ? 2 : 0);
    char why[SM37_WHY] = "";
    const uint64_t steps = sm37_run(&k.program, &bank, grid[0], buffers, mask ? 6 : 5, 10000 + 400 * uint64_t(inputs), nullptr, why);
    require(steps, string(k.name) + ": " + why);
    require(!std::memchr(seen.data(), 0, words), string(k.name) + ": a row is missing");
    std::memcpy(y, out.data(), 4 * words);
    ++all.launches, all.rows += long(words), all.instructions += long(steps);
}

// A power of two above x, and at most twice as large. 1 for 0.
inline double power_above(double x) {
    if (x == 0) return 1;
    int e;
    std::frexp(x, &e);
    return std::ldexp(1.0, e);
}

// An input as fitq_input leaves it, cut into two that are laid out like it: high, then low.
inline V parts(const V &whole, int code) {
    const int inputs = int(whole.size()) - 128;
    V turned(inputs);
    double up = 0, down = 0;
    for (int i = 0; i < inputs; ++i) {
        turned[i] = whole[i] / fitq_scratch_scale(i);
        (turned[i] < 0 ? down : up) += std::fabs(double(turned[i]));
    }
    // No sum of the high part passes 2^24 steps, with levels from 0 to `most` and half a step more on each input.
    const double most = 2 * double(FITQ_CODES[code].centre);
    const double step = power_above(most * std::max(up, down) / (0x1p24 - most * inputs / 2));
    V out(2 * size_t(inputs + 128));
    float *high = out.data(), *low = high + inputs + 128;
    for (int b = 0; b < inputs / 128; ++b) {
        double sums[2] = {};
        for (int i = 128 * b; i < 128 * (b + 1); ++i) {
            const float h = float(std::nearbyint(turned[i] / step) * step), l = turned[i] - h;
            require(double(h) + double(l) == double(turned[i]), "the parts are not the whole");
            sums[0] += h, sums[1] += l;
            high[i] = h * fitq_scratch_scale(i), low[i] = l * fitq_scratch_scale(i);
        }
        high[inputs + b] = float(sums[0]), low[inputs + b] = float(sums[1]);
    }
    return out;
}

// y = m x from launches alone. Each task of the pool takes a share of the rows, as each die does.
inline void project(Pool &pool, const Matrix &m, const V &x, V &y) {
    const int code = fitq_code(m.words), inputs = m.cols;
    require(code >= 0, "packed format");
    V whole(inputs + 128);
    require(!fitq_cpu_input(m.input, x.data(), whole.data(), inputs, 1), "CPU input");
    const V scratch = parts(whole, code);
    kernels();
    const int blocks = m.rows / 128, shares = std::min(pool.size(), blocks);
    pool.for_each(shares, [&](int s) {
        const int first = 128 * int(long(blocks) * s / shares), rows = 128 * int(long(blocks) * (s + 1) / shares) - first;
        const size_t group = size_t(rows / 16) * m.words, stored = size_t(m.rows / 16) * m.words;
        std::vector<uint32_t> streams(group * (inputs / 16));
        for (int k = 0; k < inputs / 16; ++k)
            std::memcpy(streams.data() + k * group, m.raw + 4 * (k * stored + size_t(first / 16) * m.words), 4 * group);
        require(!fitq_reorder(streams.data(), rows, inputs, code), "reorder");
        V both(2 * size_t(rows));
        for (int v = 0; v < 2; v += VECTORS)
            run(code, streams, m.scale + first, m.output + first / 32, m.mask ? m.mask + first : nullptr,
                scratch.data() + v * size_t(inputs + 128), both.data() + v * size_t(rows), rows, inputs);
        for (int r = 0; r < rows; ++r) y[first + r] = float(double(both[r]) + double(both[rows + r]));
    });
}

}  // namespace launch
