// The original engine with every projection done by kernels. The engine is reference/ of ../../engine/check-decode, and this prints what
// k80_engine.cc there prints. It hands packed matrices to an Offload, which is where it expects its two dies. The Offload here runs the
// code of the kernels on the interpreter of ../../../fake.
//
// usage: decoder IMAGE FAMILY VECTORS ROOT INDEX RUN...
//   IMAGE     a cubin with the kernels
//   FAMILY    how their names start: fitq_compat, or fitq for those of today
//   VECTORS   1, or 2 for the kernels of two vectors. An input then shares its launches with the last one of its length, and is the first
//             and the second vector by turns
#include "inference.hpp"
#include <map>
extern "C" {
#include "sm37_cpu.h"
}

// At most this many rows a launch, because the streams are a copy in the order of version 4 and the largest matrix has 600 MB of them.
static constexpr int ROWS = 16384;
static constexpr uint32_t FILL = 0x7fc0dead;  // a NaN, and the engine takes no NaN for a result

struct Kernels : Offload {
    std::array<sm37_program, 9> projections;
    sm37_program rotation;
    const int vectors;
    int turn = 0;
    std::unordered_map<int, V> before;  // the last input of each length
    uint64_t launches = 0, zeros = 0;
    float least = INFINITY, most = 0;

    Kernels(const string &file, const string &family, int n) : vectors(n) {
        std::ifstream f(file, std::ios::binary);
        const string image((std::istreambuf_iterator<char>(f)), {}), two = n == 2 ? "2" : "";
        const auto read = [&](const string &name) {
            sm37_kernel k;
            char why[SM37_WHY];
            require(!sm37_read(reinterpret_cast<const unsigned char *>(image.data()), image.size(), name.c_str(), &k, why), name + ": " + why);
            return k.program;
        };
        rotation = read(family + "_input" + two);
        for (int c = 0; c < 9; ++c) projections[c] = read(family + "_project" + two + "_" + FITQ_CODES[c].name);
    }
    bool owns(const Matrix &) const override { return true; }
    void finish() override {}
    void start(const std::vector<Job> &jobs) override { for (const Job &j : jobs) project(*j.m, *j.x, *j.y); }

    // `in` has the buffers to read from, by the number of the argument, and `out` is the number of the one to write. Each has 4 GiB of
    // addresses of its own and its exact size.
    using Buffers = std::map<int, std::pair<const void *, size_t>>;
    std::vector<uint32_t> launch(const sm37_program &p, int blocks, int rows, int inputs, const Buffers &in, int out, size_t words) {
        sm37_bank bank{};
        const auto give = [&](unsigned at, uint32_t word) { bank.word[at / 4] = word, bank.given[at / 4] = 1; };
        give(0x28, 32), give(0x2c, 1), give(0x44, 0), give(0x180, rows), give(0x184, inputs);
        if (vectors == 2) give(0x18c, 2);
        std::vector<uint32_t> result(words, FILL);
        std::vector<uint8_t> seen(words);
        std::vector<sm37_buffer> buffers;
        for (int n = 0; n < 8; ++n) {
            const auto it = in.find(n);
            const bool there = n == out || it != in.end();
            const uint64_t at = there ? uint64_t(n + 1) << 32 : 0;
            give(0x140 + 8 * n, uint32_t(at)), give(0x144 + 8 * n, uint32_t(at >> 32));
            if (n == out) buffers.push_back({"out", at, 4 * words, nullptr, result.data(), seen.data()});
            else if (there) buffers.push_back({"in", at, it->second.second, static_cast<const unsigned char *>(it->second.first), nullptr, nullptr});
        }
        char why[SM37_WHY];
        require(sm37_run(&p, &bank, blocks, buffers.data(), unsigned(buffers.size()), 1u << 30, nullptr, why), why);
        ++launches;
        return result;
    }

    void project(const Matrix &m, const V &x, V &y) {
        const int inputs = m.cols, code = fitq_code(m.words), wide = inputs + 128;
        V both = x;
        int mine = 0;
        if (vectors == 2) {
            V &last = before[inputs];
            if (last.empty()) last.assign(inputs, 1.0f);
            mine = turn ^= 1;
            both.insert(mine ? both.begin() : both.end(), last.begin(), last.end());
            last = x;
        }
        const auto scratch = launch(rotation, inputs / 128, m.rows, inputs, {{2, {m.input, size_t(inputs) / 8}}, {5, {both.data(), 4 * both.size()}}},
                                    7, size_t(vectors) * wide);
        for (int i = 0; i < inputs; ++i) {
            float v;
            std::memcpy(&v, &scratch[size_t(mine) * wide + i], 4);
            v = std::fabs(v / fitq_scratch_scale(i));
            if (v == 0) ++zeros;
            else least = std::min(least, v), most = std::max(most, v);
        }
        for (int first = 0; first < m.rows; first += ROWS) {
            const int rows = std::min(ROWS, m.rows - first);
            const size_t part = size_t(rows) / 16 * m.words, whole = size_t(m.rows) / 16 * m.words, skip = size_t(first) / 16 * m.words;
            std::vector<uint32_t> streams(part * (inputs / 16));
            for (int k = 0; k < inputs / 16; ++k) std::memcpy(streams.data() + part * k, m.raw + 4 * (whole * k + skip), 4 * part);
            require(!fitq_reorder(streams.data(), rows, inputs, code), "reorder");
            Buffers in{{0, {streams.data(), 4 * streams.size()}}, {1, {m.scale + first, size_t(rows) * 4}},
                       {3, {m.output + first / 32, size_t(rows) / 8}}, {7, {scratch.data(), 4 * scratch.size()}}};
            if (m.mask) in[4] = {m.mask + first, size_t(rows)};
            const auto out = launch(projections[code], rows / 128, rows, inputs, in, 6, size_t(vectors) * rows);
            std::memcpy(y.data() + first, out.data() + size_t(mine) * rows, size_t(rows) * 4);
        }
    }
};

static void put(const V &x) { std::fwrite(x.data(), 4, x.size(), stdout); }

int main(int argc, char **argv) {
    require(argc > 6, "usage: decoder IMAGE FAMILY VECTORS ROOT INDEX RUN...");
    Weights w(argv[4], argv[5], 1);
    auto *kernels = new Kernels(argv[1], argv[2], std::stoi(argv[3]));
    w.gpu.reset(kernels);
    Forward model(w);
    for (int i = 6; i < argc; ++i) {
        std::vector<int> tokens;
        std::istringstream in(argv[i]);
        for (string t; std::getline(in, t, ',');) tokens.push_back(std::stoi(t));
        put(model.feed(tokens));
    }
    for (const History &h : model.hist) put(h.state), put(h.conv), put(h.keys), put(h.values), put(h.index);
    std::cerr << kernels->launches << " launches, rotated inputs from 2^" << std::ilogb(kernels->least) << " to below 2^" << std::ilogb(kernels->most) + 1
              << " and " << kernels->zeros << " zeros";
    return std::fflush(stdout) ? 1 : 0;
}
