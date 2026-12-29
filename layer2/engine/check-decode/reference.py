"""Builds the CPU side of the K80 engine for the sizes of the fixture.

reference/ has six files of the engine as they are (`SHA256SUMS`). Its sizes are numbers in the source, so a copy gets
other numbers. Every change is one line here with the number of places it has to be found in, and nothing but sizes and
the root of the size of a key is changed.
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c++17", "-O2", "-march=x86-64-v3", "-fopenmp-simd", "-pthread", "-DWITH_CPU"]

SIZES = {
    "inference.hpp": [
        ("static constexpr int MAX_CONTEXT=17920;", "static constexpr int MAX_CONTEXT=80, LAYERS=4;", 1),
        ("scale.size()==3072", "scale.size()==128", 1),
        ("V x(3072);", "V x(128);", 1),
        ("i<3072", "i<128", 3),
        ("y.size()==3072", "y.size()==128", 1),
        ("std::array<History,40>", "std::array<History,LAYERS>", 1),
        ("l<40", "l<LAYERS", 1),
        ("constexpr int C=16896;", "constexpr int C=896;", 1),
        ("q.size()==3072 && k.size()==9216 && v.size()==4608", "q.size()==128 && k.size()==384 && v.size()==384", 1),
        ("beta.size()==72 && gate.size()==1536 && decay.size()==24&&dt.size()==24&&a.size()==24",
         "beta.size()==6 && gate.size()==128 && decay.size()==2&&dt.size()==2&&a.size()==2", 1),
        ("h.state.resize(24*128*64)", "h.state.resize(2*64*64)", 1),
        ("V out(1536);", "V out(128);", 1),
        ("w.pool.for_each(24,", "w.pool.for_each(2,", 1),
        ("head*8192", "head*4096", 1),
        ("q.data()+head*128", "q.data()+head*64", 1),
        ("convolve(query,head*128,128);", "convolve(query,head*64,64);", 1),
        ("l2(query,128);", "l2(query,64);", 1),
        ("i<8192", "i<4096", 1),
        ("k.data()+row*128", "k.data()+row*64", 1),
        ("convolve(key,3072+channel*128,128);", "convolve(key,128+channel*64,64);", 1),
        ("convolve(value,12288+channel*64,64);", "convolve(value,512+channel*64,64);", 1),
        ("l2(key,128);", "l2(key,64);", 1),
        ("r<128;++r", "r<64;++r", 1),
        ("std::sqrt(128.f)", "std::sqrt(64.f)", 1),
        ("q.size()==4096&&k.size()==256&&v.size()==256", "q.size()==256&&k.size()==128&&v.size()==128", 1),
        ("ik.size()==128", "ik.size()==32", 1),
        ("h.index.size()/128", "h.index.size()/32", 1),
        ("2048", "6", 3),
        ("iq.size()==512", "iq.size()==128", 1),
        ("dot(iq.data()+i*128,h.index.data()+j*128,128)", "dot(iq.data()+i*32,h.index.data()+j*32,32)", 1),
        ("V out(4096);", "V out(256);", 1),
        ("w.pool.for_each(16,", "w.pool.for_each(2,", 1),
        ("dot(q.data()+head*256,h.keys.data()+indices[j]*256,256)/16", "dot(q.data()+head*128,h.keys.data()+indices[j]*128,128)/std::sqrt(128.f)", 1),
        ("out.data()+head*256", "out.data()+head*128", 1),
        ("h.values.data()+indices[j]*256", "h.values.data()+indices[j]*128", 1),
        ("a<256", "a<128", 1),
        ("sum(768)", "sum(128)", 1),
        ("size()==768", "size()==128", 1),
        ("i<768", "i<128", 1),
        ("two[0].size()==3072 && update.size()==3072", "two[0].size()==128 && update.size()==128", 1),
    ],
    "weights.hpp": [
        ("count==29664", "count==128", 1),
        ("id<262144", "id<256", 1),
        ("unpack(id*3072,3072)", "unpack(id*128,128)", 1),
    ],
    "nano.hpp": [
        ("for(int i=0;i<128;++i)", "for(int i=0;i<64;++i)", 2),
        ("scores.size()==512&&bias.size()==512", "scores.size()==8&&bias.size()==8", 1),
        ("i<512", "i<8", 1),
        ("r.begin()+10", "r.begin()+3", 1),
        ("r.resize(10)", "r.resize(3)", 1),
    ],
    "fitq_core.h": [], "fitq_projection.h": [], "fitq_cpu.cpp": [],
}


def build(out, published=False, *, projection=None):
    """Build in a fresh folder. The published reference is unchanged unless a diagnostic supplies a transform."""
    out.mkdir()
    for name, changes in SIZES.items():
        text = (HERE / "reference" / name).read_text()
        for old, new, places in [] if published else changes:
            assert text.count(old) == places, f"{name}: {old!r} is there {text.count(old)} times, not {places}"
            text = text.replace(old, new)
        if name == "fitq_cpu.cpp" and projection is not None:
            text = projection(text)
        (out / name).write_text(text)
    program = out / "k80_engine"
    subprocess.run(
        ["/usr/bin/g++", *FLAGS, *(["-DLAYERS=40"] if published else []), f"-I{out}",
         HERE / "k80_engine.cc", out / "fitq_cpu.cpp", "-o", program], check=True)
    return program
