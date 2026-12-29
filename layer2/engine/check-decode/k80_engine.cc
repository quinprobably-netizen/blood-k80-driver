// The CPU side of the K80 engine (reference/), fed like `decode trace` and with the same output.
// usage: k80_engine ROOT INDEX RUN...
#include "inference.hpp"

static void put(const V &x) { std::fwrite(x.data(), 4, x.size(), stdout); }

int main(int argc, char **argv) {
    require(argc > 3, "usage: k80_engine ROOT INDEX RUN...");
    Weights w(argv[1], argv[2], 1);
    Forward model(w);
    for (int i = 3; i < argc; ++i) {
        std::vector<int> tokens;
        std::istringstream in(argv[i]);
        for (string t; std::getline(in, t, ',');) tokens.push_back(std::stoi(t));
        put(model.feed(tokens));
    }
    for (int l = 0; l < LAYERS; ++l) {
        const History &h = model.hist[l];
        put(h.state), put(h.conv), put(h.keys), put(h.values), put(h.index);
    }
    return std::fflush(stdout) ? 1 : 0;
}
