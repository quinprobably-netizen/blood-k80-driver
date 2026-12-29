"""Compares the scalar functions of `decode compat` with the math library of this host.

usage: libm.py [--all] DECODE_FOLDER EMPTY_DIR

The original engine calls expf, log1pf and tanhf of the library that it is linked with, and `compat` has to give their
bits. The functions come from libm.blood as it is, and tanh from Blood. By default this takes every 1,009th FP32 number and
the ones that need care. --all takes all 4,294,967,296, a minute or two on three threads.
"""
import argparse
import shutil
import subprocess
from pathlib import Path

EXPORTS = """namespace decode

@export("compat_exp") pub fn exported_exp(x: f32) -> f32 { libm_exp(x) }
@export("compat_log1p") pub fn exported_log1p(x: f32) -> f32 { libm_log1p(x) }
@export("compat_tanh") pub fn exported_tanh(x: f32) -> f32 { std.f32.tanh(x) }
"""
COMPARE = r"""
#include "compat.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static float real(uint32_t bits) { float x; std::memcpy(&x, &bits, 4); return x; }
static uint32_t bits(float x) { uint32_t b; std::memcpy(&b, &x, 4); return b; }

// Next to the ends of exp, and where an FP64 logarithm lands on the wrong side of the middle.
static const uint32_t care[] = {
    0x42b17217, 0x42b17218, 0xc2ce8ecf, 0xc2ce8ed0, 0xc2cff1b4, 0xc2cff1b5, 0x7f800000, 0xff800000, 0x7fc00000, 0x80000000,
    0x35400003, 0x3710001b, 0x3efd81ad, 0x41078feb, 0x65d890d3, 0x6f31a8ec, 0xb53ffffd, 0xb70fffe5, 0xbb0ec8c4,
};

int main(int, char **argv) {
    const bool exp = !std::strcmp(argv[1], "exp"), log1p = !std::strcmp(argv[1], "log1p");
    const uint64_t step = std::strtoull(argv[2], nullptr, 10);
    if (blood_thread_enter()) return 3;
    uint64_t seen = 0, wrong = 0;
    const auto compare = [&](uint32_t at) {
        const float x = real(at);
        const float ours = exp ? compat_exp(x) : log1p ? compat_log1p(x) : compat_tanh(x);
        const float theirs = exp ? ::expf(x) : log1p ? ::log1pf(x) : ::tanhf(x);
        ++seen;
        if (bits(ours) == bits(theirs) || (std::isnan(ours) && std::isnan(theirs))) return;
        if (wrong++ < 8) std::printf("  %s(%08x): %08x here, %08x in the library\n", argv[1], at, bits(ours), bits(theirs));
    };
    for (uint64_t at = 0; at < uint64_t(1) << 32; at += step) compare(uint32_t(at));
    for (uint32_t at : care) compare(at);
    if (blood_cdylib_last_trap()) return 4;
    blood_thread_leave();
    std::printf("%s: %llu of %llu numbers differ\n", argv[1], (unsigned long long)wrong, (unsigned long long)seen);
    return wrong != 0;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("decode", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    assert not any(args.work.iterdir()), "the folder has to be empty"
    package = args.work / "decode"
    package.mkdir()
    shutil.copy(args.decode / "libm.blood", package)
    (package / "export.blood").write_text(EXPORTS)
    (package / "package.blood").write_text('Package {\n    name: "decode"\n    ffi: Ffi { symbols: ["compat_*"] }\n}\n')
    (args.work / "workspace.blood").write_text('Workspace { members: ["decode"] }\n')
    (args.work / "compare.cc").write_text(COMPARE)
    subprocess.run(["blood", "build", "decode", "--release", "--emit", "cdylib", "--emit-header", "compat.h", "-o", "libcompat.so"],
                   cwd=args.work, check=True)
    subprocess.run(["/usr/bin/g++", "-std=c++17", "-O2", "-march=x86-64-v3", "compare.cc", "-L.", "-lcompat", "-Wl,-rpath,$ORIGIN",
                    "-o", "compare"], cwd=args.work, check=True)
    jobs = [subprocess.Popen([(args.work / "compare").resolve(), name, "1" if args.all else "1009"], stdout=subprocess.PIPE, text=True)
            for name in ("exp", "log1p", "tanh")]
    outputs = [(job.communicate()[0], job.returncode) for job in jobs]
    print("".join(out for out, _ in outputs), end="")
    assert not any(status for _, status in outputs), "the math library of this host is not the one that compat was written for"


if __name__ == "__main__":
    main()
