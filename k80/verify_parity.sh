#!/usr/bin/env bash
# Bit-for-bit C++ vs Blood parity verification for Track A1:
#   - k80/reorder.blood vs grouped-cal/fitq_projection.h (all 9 codes, forward & inverse)
#   - k80/rest.blood    vs grouped-cal/rest.hpp (all tables + 54 steps, exact IEEE-754 bits)
#   - blood check, blood lint (0 findings), and blood test --engine vm on a scratch copy of the workspace.
#
# Runs entirely in a disposable directory under $HOME/.cache/tmp and leaves zero stray files in the workspace.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REF_DIR="${FITQ_REF_DIR:?set FITQ_REF_DIR to grouped-cal reference directory}"
BLOOD="${BLOOD:-$HOME/.local/blood/blood}"
CXX="${CXX:-clang++}"
CC="${CC:-clang}"

if [ ! -f "$REF_DIR/fitq_projection.h" ] || [ ! -f "$REF_DIR/rest.hpp" ]; then
    echo "ERROR: read-only reference headers not found in $REF_DIR" >&2
    exit 1
fi
if [ ! -x "$BLOOD" ]; then
    echo "ERROR: blood binary not found at $BLOOD" >&2
    exit 1
fi

mkdir -p "$HOME/.cache/tmp"
SCRATCH="$(mktemp -d "$HOME/.cache/tmp/k80_parity.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

# ---------------------------------------------------------------------------
# 1. Blood check, lint (0 findings), and VM test suite on a scratch copy
# ---------------------------------------------------------------------------
echo "==> [1/4] blood check, blood lint, blood test --engine vm (scratch copy)"
cp -a "$ROOT/." "$SCRATCH/ws"
rm -rf "$SCRATCH/ws/.blood"

BLOOD_ENV=(
    HOME="$SCRATCH/home"
    XDG_CACHE_HOME="$SCRATCH/cache"
    BLOOD_NO_VERDICT_CACHE=1
)
mkdir -p "$SCRATCH/home" "$SCRATCH/cache"

(
    cd "$SCRATCH/ws"
    env "${BLOOD_ENV[@]}" "$BLOOD" check
    LINT_OUT="$(env "${BLOOD_ENV[@]}" "$BLOOD" lint)"
    echo "$LINT_OUT"
    if ! grep -q "0 lint findings" <<<"$LINT_OUT"; then
        echo "ERROR: expected 0 lint findings" >&2
        exit 1
    fi
    env "${BLOOD_ENV[@]}" "$BLOOD" test --engine vm
)

# ---------------------------------------------------------------------------
# 2. Build and run the C++ reference parity harness directly against headers
# ---------------------------------------------------------------------------
echo "==> [2/4] compile and run C++ reference harness"
cat > "$SCRATCH/cpp_parity.cpp" << 'EOF'
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "fitq_projection.h"
#include "rest.hpp"

static uint64_t f64_bits(double v) {
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

static uint32_t gen_word(uint64_t code, uint64_t shape_id, uint64_t idx) {
    uint32_t x = static_cast<uint32_t>(
        (idx + 1ULL) * 2654435761ULL +
        code * 2246822519ULL +
        shape_id * 3266489917ULL +
        0x13572468ULL
    );
    return x ^ (x >> 13) ^ 0xa5a55a5aU;
}

static void dump_words(const char *tag, int shape_id, int code, const std::vector<uint32_t> &v) {
    std::printf("%s s=%d c=%d n=%zu\n", tag, shape_id, code, v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        if (i % 8 == 0 && i > 0) std::putchar('\n');
        else if (i % 8 != 0) std::putchar(' ');
        std::printf("%08x", v[i]);
    }
    std::putchar('\n');
}

static void emit_step(int step, const Rest &r, double owed, double settled) {
    std::printf(
        "step %02d owed=%016llx settle=%016llx d0=%016llx d1=%016llx j0=%016llx j1=%016llx end=%016llx\n",
        step,
        static_cast<unsigned long long>(f64_bits(owed)),
        static_cast<unsigned long long>(f64_bits(settled)),
        static_cast<unsigned long long>(f64_bits(r.debt[0])),
        static_cast<unsigned long long>(f64_bits(r.debt[1])),
        static_cast<unsigned long long>(f64_bits(r.joules[0])),
        static_cast<unsigned long long>(f64_bits(r.joules[1])),
        static_cast<unsigned long long>(f64_bits(r.ended))
    );
}

int main() {
    // --- Part A: FITQ2 v4 reorder & inverse across all 9 codes, 3 multi-slice/multi-slab shapes
    const int shapes[3][2] = {{128, 16}, {256, 32}, {384, 48}};
    for (int sid = 0; sid < 3; ++sid) {
        const int n_out = shapes[sid][0];
        const int n_in = shapes[sid][1];
        for (int code = 0; code < 9; ++code) {
            const size_t total = static_cast<size_t>(n_in / 16) * static_cast<size_t>(n_out / 16) *
                                 static_cast<size_t>(FITQ_CODES[code].words);
            std::vector<uint32_t> orig(total);
            for (size_t i = 0; i < total; ++i) {
                orig[i] = gen_word(static_cast<uint64_t>(code), static_cast<uint64_t>(sid), i);
            }
            std::vector<uint32_t> fwd = orig;
            if (fitq_reorder(fwd.data(), n_out, n_in, code) != 0) {
                std::fprintf(stderr, "fitq_reorder failed\n");
                return 2;
            }
            dump_words("fwd", sid, code, fwd);

            std::vector<uint32_t> rt = fwd;
            if (fitq_reorder_inverse(rt.data(), n_out, n_in, code) != 0) {
                std::fprintf(stderr, "fitq_reorder_inverse(rt) failed\n");
                return 3;
            }
            if (rt != orig) {
                std::fprintf(stderr, "roundtrip mismatch sid=%d code=%d\n", sid, code);
                return 4;
            }

            std::vector<uint32_t> inv = orig;
            if (fitq_reorder_inverse(inv.data(), n_out, n_in, code) != 0) {
                std::fprintf(stderr, "fitq_reorder_inverse(raw) failed\n");
                return 5;
            }
            dump_words("inv", sid, code, inv);
        }
    }

    // --- Part B: Rest static constants and tables
    std::printf("const ref0=%016llx ref1=%016llx credit=%016llx\n",
        static_cast<unsigned long long>(f64_bits(Rest::REF_W0)),
        static_cast<unsigned long long>(f64_bits(Rest::REF_W1)),
        static_cast<unsigned long long>(f64_bits(Rest::CREDIT)));
    for (int d = 0; d < 2; ++d) {
        std::printf("die %d ref=%016llx other=%016llx base=%016llx exp0=%016llx exp1=%016llx\n",
            d,
            static_cast<unsigned long long>(f64_bits(Rest::ref_w(d))),
            static_cast<unsigned long long>(f64_bits(Rest::other_w(d))),
            static_cast<unsigned long long>(f64_bits(Rest::j_other_base(d))),
            static_cast<unsigned long long>(f64_bits(Rest::pj_expert(d, false))),
            static_cast<unsigned long long>(f64_bits(Rest::pj_expert(d, true))));
    }
    for (int c = 0; c < 9; ++c) {
        std::printf("v4 %d %016llx\n", c, static_cast<unsigned long long>(f64_bits(Rest::v4(c))));
    }
    const int codes[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99};
    for (int d = 0; d < 2; ++d) {
        for (int ci = 0; ci < 11; ++ci) {
            int c = codes[ci];
            std::printf("pj d=%d c=%d one=%016llx eight=%016llx\n",
                d, c,
                static_cast<unsigned long long>(f64_bits(Rest::pj_per_weight(d, c, false))),
                static_cast<unsigned long long>(f64_bits(Rest::pj_per_weight(d, c, true))));
        }
    }
    for (int d = 0; d < 2; ++d) {
        for (int n = 0; n <= 65; ++n) {
            std::printf("batch d=%d n=%d val=%016llx\n", d, n,
                static_cast<unsigned long long>(f64_bits(Rest::j_other_batch(d, n))));
        }
    }
    const int positions[] = {0, 1, 63, 64, 65, 512, 2047, 2048, 2049, 4096, 16383, 16384, 17920};
    for (int d = 0; d < 2; ++d) {
        for (int pi = 0; pi < 13; ++pi) {
            int pos = positions[pi];
            std::printf("mqa d=%d pos=%d val=%016llx\n",
                d, pos, static_cast<unsigned long long>(f64_bits(Rest::j_mqa_extra(d, pos))));
        }
    }
    const double idled_cases[6][2] = {
        {0.020, 0.005}, {0.020, 0.020}, {0.020, 0.050},
        {0.0, 0.010}, {-0.003, 0.010}, {-0.005, 100.0}
    };
    for (int i = 0; i < 6; ++i) {
        std::printf("idled %d %016llx\n",
            i, static_cast<unsigned long long>(f64_bits(Rest::idled(idled_cases[i][0], idled_cases[i][1]))));
    }

    // --- Part C: 50-step stateful Rest trace
    Rest r;
    double t = 1.0;

    // Steps 0..8: 1-token projections for all 9 codes (0..8) with varying paces
    const unsigned paces_0_8[9] = {100, 90, 80, 73, 60, 50, 40, 30, 20};
    for (int k = 0; k < 9; ++k) {
        double from = t + 0.001 * (k % 3);
        double to = from + 0.004 + 0.001 * k;
        double w0 = 3072.0 * (1024.0 + 512.0 * k);
        double w1 = 3072.0 * (1280.0 + 384.0 * k);
        r.add_projection(0, w0, k, false);
        r.add_projection(1, w1, k, false);
        r.worked(from, to, paces_0_8[k]);
        double now = to + 0.0005;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(k, r, ow, st);
        t = now + st;
    }

    // Steps 9..17: 8-token projections for all 9 codes (0..8)
    const unsigned paces_9_17[9] = {100, 85, 75, 65, 50, 35, 25, 15, 10};
    for (int c = 0; c < 9; ++c) {
        int step = 9 + c;
        double from = t + 0.002;
        double to = from + 0.012;
        r.add_projection(0, 8.0 * 3072.0 * 3072.0, c, true);
        r.add_projection(1, 8.0 * 3072.0 * 4096.0, c, true);
        r.worked(from, to, paces_9_17[c]);
        double now = to + 0.001;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(step, r, ow, st);
        t = now + st;
    }

    // Steps 18..19: unknown code fallback (9 and 42) + pace clamp (0 -> 1, 150 -> 100)
    {
        double from = t;
        double to = from + 0.003;
        r.add_projection(0, 4096.0 * 3072.0, 9, false);
        r.add_projection(1, 4096.0 * 3072.0, 42, true);
        r.worked(from, to, 0);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(18, r, ow, st);
        t = to + st;
    }
    {
        double from = t + 0.005;
        double to = from + 0.015;
        r.add_projection(0, 1024.0 * 1024.0, 12, false);
        r.worked(from, to, 150);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(19, r, ow, st);
        t = to + st;
    }

    // Steps 20..23: routed experts w1/w2 + asymmetric single-die stretches
    for (int i = 0; i < 4; ++i) {
        int step = 20 + i;
        double from = t + 0.001;
        double to = from + 0.006;
        if (i == 0) {
            r.add_experts(0, 8.0 * 768.0 * 4096.0, false);
            r.add_experts(1, 8.0 * 768.0 * 4096.0, false);
        } else if (i == 1) {
            r.add_experts(0, 8.0 * 4096.0 * 768.0, true);
            r.add_experts(1, 8.0 * 4096.0 * 768.0, true);
        } else if (i == 2) {
            // Die 0 hot, die 1 idle
            r.add_experts(0, 16.0 * 4096.0 * 768.0, false);
        } else {
            // Die 1 hot, die 0 idle
            r.add_experts(1, 16.0 * 4096.0 * 768.0, true);
        }
        r.worked(from, to, i % 2 == 0 ? 55u : 80u);
        double now = to + 0.0005;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(step, r, ow, st);
        t = now + st;
    }

    // Steps 24..30: MQA extra at positions 0, 63, 64, 2047, 2048, 16384, 17920 + base + kernel/other
    const int mqa_pos[7] = {0, 63, 64, 2047, 2048, 16384, 17920};
    for (int i = 0; i < 7; ++i) {
        int step = 24 + i;
        double from = t;
        double to = from + 0.008;
        r.add_joules(0, Rest::j_other_base(0) + 10.0 * Rest::j_mqa_extra(0, mqa_pos[i]));
        r.add_joules(1, Rest::j_other_base(1) + 10.0 * Rest::j_mqa_extra(1, mqa_pos[i]));
        r.add_other(0, 0.002);
        r.add_kernel(1, 29.7, 0.0015);
        r.worked(from, to, 60u + static_cast<unsigned>(i * 5));
        double now = to;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(step, r, ow, st);
        t = now + st;
    }

    // Steps 31..35: credit accumulation to -CREDIT, idle gap preserving credit, then hot lm_head consuming credit
    {
        // Step 31: cool stretch builds credit on both dies (capped at -0.005)
        double from = t;
        double to = from + 0.030;
        r.add_joules(0, 0.05);
        r.add_joules(1, 0.05);
        r.worked(from, to, 100);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(31, r, ow, st);
        t = to;
    }
    {
        // Step 32: long idle gap (0.5s) preserves negative credit; small stretch stays negative
        double from = t + 0.500;
        double to = from + 0.010;
        r.add_joules(0, 0.10);
        r.worked(from, to, 100);
        double ow = r.owed(to + 0.250);
        double st = r.settle(to + 0.250);
        emit_step(32, r, ow, st);
        t = to + 0.250;
    }
    {
        // Step 33: hot lm_head (131072 x 3072 fq6 per die) consumes credit first
        double from = t;
        double to = from + 0.010;
        r.add_projection(0, 131072.0 * 3072.0, 8, false);
        r.add_projection(1, 131072.0 * 3072.0, 8, false);
        r.worked(from, to, 50);
        double now = to + 0.001;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(33, r, ow, st);
        t = now + st;
    }
    {
        // Step 34: partial credit on die 0 (-0.002), positive debt on die 1 -> settle decays die 1 only
        double from = t;
        double to = from + 0.004;
        r.add_joules(0, 63.0 * 0.002);
        r.add_joules(1, 66.0 * 0.010);
        r.worked(from, to, 100);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(34, r, ow, st);
        t = to + st;
    }
    {
        // Step 35: verify die 0 kept its -0.002 credit while die 1 rested to 0
        double from = t + 0.050;
        double to = from + 0.001;
        r.add_joules(0, 63.0 * 0.005);
        r.worked(from, to, 100);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(35, r, ow, st);
        t = to + st;
    }

    // Steps 36..40: clear_stretch + time-based fallback (drops credit) + pace bounds
    {
        // Step 36: build credit first
        double from = t;
        double to = from + 0.020;
        r.add_joules(0, 0.01);
        r.add_joules(1, 0.01);
        r.worked(from, to, 100);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(36, r, ow, st);
        t = to;
    }
    {
        // Step 37: add joules, then clear_stretch() -> falls back to time mode, dropping credit
        r.add_projection(0, 1e9, 8, false);
        r.add_joules(1, 5.0);
        r.clear_stretch();
        double from = t;
        double to = from + 0.010;
        r.worked(from, to, 50);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(37, r, ow, st);
        t = to + st;
    }
    {
        // Step 38: time fallback with pace=0 (clamped to 1)
        double from = t;
        double to = from + 0.0005;
        r.worked(from, to, 0);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(38, r, ow, st);
        t = to + st;
    }
    {
        // Step 39: time fallback with pace=200 (clamped to 100)
        double from = t;
        double to = from + 0.020;
        r.worked(from, to, 200);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(39, r, ow, st);
        t = to + st;
    }
    {
        // Step 40: time fallback with pace=33 and partial decay before settle
        double from = t;
        double to = from + 0.005;
        r.worked(from, to, 33);
        double now = to + 0.002;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(40, r, ow, st);
        t = now + st;
    }

    // Steps 41..44: sub-0.1ms carry-over (settle returns 0.0 without clearing debt)
    for (int i = 0; i < 4; ++i) {
        int step = 41 + i;
        double from = t;
        double to = from + 0.001;
        // 0.00004 s net debt per step at 100% pace -> steps 41,42 stay < 0.0001; step 43 crosses 0.0001!
        r.add_joules(0, 63.0 * 0.00104);
        r.add_joules(1, 66.0 * 0.00102);
        r.worked(from, to, 100);
        double ow = r.owed(to);
        double st = r.settle(to);
        emit_step(step, r, ow, st);
        t = to + st;
    }

    // Steps 45..47: non-monotonic timestamps, zero dt, and non-positive add_* guards
    {
        // Step 45: non-positive args ignored, from < ended, to < from
        r.add_projection(0, 0.0, 4, false);
        r.add_projection(1, -500.0, 4, true);
        r.add_experts(0, -1.0, false);
        r.add_kernel(1, 0.0, 1.0);
        r.add_kernel(1, 10.0, -2.0);
        r.add_other(0, 0.0);
        r.add_joules(1, -0.5);
        r.worked(t - 0.5, t - 0.6, 50);
        double ow = r.owed(t - 1.0);
        double st = r.settle(t - 1.0);
        emit_step(45, r, ow, st);
    }
    {
        // Step 46: zero-duration stretch (from == to) with joules
        double at = t;
        r.add_joules(0, 0.25);
        r.worked(at, at, 75);
        double ow = r.owed(at);
        double st = r.settle(at);
        emit_step(46, r, ow, st);
        t = at + st;
    }
    {
        // Step 47: settle with now < ended does not move ended backwards
        r.add_joules(0, 0.50);
        r.worked(t, t + 0.002, 50);
        double ow = r.owed(t);
        double st = r.settle(t);
        emit_step(47, r, ow, st);
        t = t + 0.002 + st;
    }

    // Steps 48..49: full dual-die decode token simulations at 17920 ctx, paces 68% and 42%
    for (int i = 0; i < 2; ++i) {
        int step = 48 + i;
        double from = t + 0.001;
        double to = from + 0.045;
        for (int c = 0; c < 8; ++c) {
            r.add_projection(0, 4.0 * 3072.0 * 1536.0, c, false);
            r.add_projection(1, 4.0 * 3072.0 * 1536.0, c, false);
        }
        r.add_experts(0, 40.0 * 4.0 * 768.0 * 4096.0, false);
        r.add_experts(1, 40.0 * 4.0 * 768.0 * 4096.0, false);
        r.add_experts(0, 40.0 * 4.0 * 4096.0 * 768.0, true);
        r.add_experts(1, 40.0 * 4.0 * 4096.0 * 768.0, true);
        r.add_projection(0, 131072.0 * 3072.0, 8, false);
        r.add_projection(1, 131072.0 * 3072.0, 8, false);
        r.add_joules(0, Rest::j_other_base(0) + 20.0 * Rest::j_mqa_extra(0, 17920));
        r.add_joules(1, Rest::j_other_base(1) + 20.0 * Rest::j_mqa_extra(1, 17920));
        r.worked(from, to, i == 0 ? 68u : 42u);
        double now = to + 0.0005;
        double ow = r.owed(now);
        double st = r.settle(now);
        emit_step(step, r, ow, st);
        t = now + st;
    }

    // A precharged batch, an accounted stretch, then two unpriced stretches.
    Rest batch;
    batch.add_joules(0, 64.0 * Rest::j_other_batch(0, 64));
    batch.add_joules(1, 64.0 * Rest::j_other_batch(1, 64));
    for (int i = 0; i < 4; ++i) {
        if (i == 1 || i == 3) batch.mark_accounted();
        if (i == 3) batch.clear_stretch();
        double end = (i + 1) * 0.01;
        batch.worked(i * 0.01, end, 47);
        emit_step(50 + i, batch, batch.owed(end), 0.0);
    }
    return 0;
}
EOF

"$CXX" -std=c++11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    -I"$REF_DIR" "$SCRATCH/cpp_parity.cpp" -o "$SCRATCH/cpp_parity"
"$SCRATCH/cpp_parity" > "$SCRATCH/cpp_out.txt"

# ---------------------------------------------------------------------------
# 3. Build and run the Blood parity harness against k80/reorder.blood & k80/rest.blood
# ---------------------------------------------------------------------------
echo "==> [3/4] compile and run Blood parity harness (dev + release)"

# Create a dummy link stub in the scratch workspace (identical mechanism to check.py)
# so `blood build` links cleanly offline without touching host NVIDIA libraries.
mkdir -p "$SCRATCH/ws/cuda/link"
python3 - "$ROOT/abi.txt" "$SCRATCH/stub.c" << 'PY'
import sys
with open(sys.argv[1]) as f:
    names = [l.split()[0] for l in f if l.strip() and not l.startswith("#")]
names.append("k80_fake_driver")
with open(sys.argv[2], "w") as out:
    for n in names:
        out.write(f"int {n}(void) {{ return 34; }}\n")
PY
"$CC" -shared -fPIC -nostdlib -Wl,-soname,libcuda.so.1 \
    -o "$SCRATCH/ws/cuda/link/libk80_cuda_link.so" "$SCRATCH/stub.c"
mkdir -p "$SCRATCH/rtlib"
cp "$SCRATCH/ws/cuda/link/libk80_cuda_link.so" "$SCRATCH/rtlib/libcuda.so.1"

mkdir -p "$SCRATCH/ws/parity"
cat > "$SCRATCH/ws/parity/package.blood" << 'EOF'
Package {
    name: "parity"
    version: "0.1.0"
    deps: [
        Dep { name: "k80", source: .Path { path: "../k80" }, allow_ffi: true }
    ]
}
EOF

cat > "$SCRATCH/ws/workspace.blood" << 'EOF'
Workspace { members: ["cuda", "k80", "parity"] }
EOF

cat > "$SCRATCH/ws/parity/parity.blood" << 'EOF'
namespace parity

priv fn push_hex(mut b: std.bytes.Bytes, v: u64, digits: u64) {
    let hex: [u8; 16] = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f']
    for i in 0..digits {
        let shift = (digits - 1 - i) * 4
        let nib = (v >> shift) & 15
        b.push_byte(hex[nib])
    }
}

priv fn push_f64_hex(mut b: std.bytes.Bytes, v: f64) {
    push_hex(mut b, std.f64.to_bits(v), 16)
}

priv fn push_u64_2d(mut b: std.bytes.Bytes, v: u64) {
    if v < 10 { b.push_byte('0') }
    b.push_u64(v)
}

@overflow(wrap)
priv fn gen_word(code: u64, shape_id: u64, idx: u64) -> u32 {
    let x = ((idx + 1) * 2654435761 + code * 2246822519 + shape_id * 3266489917 + 0x13572468).to_u32()
    x ^ (x >> 13) ^ 0xa5a55a5a
}

priv fn dump_words(mut out: std.bytes.Bytes, tag: str, shape_id: u64, code: u64, v: [u32]) {
    out.push_str(tag)
    out.push_str(" s=")
    out.push_u64(shape_id)
    out.push_str(" c=")
    out.push_u64(code)
    out.push_str(" n=")
    out.push_u64(v.len())
    out.push_byte('\n')
    for i in 0..v.len() {
        if i % 8 == 0 && i > 0 {
            out.push_byte('\n')
        } else if i % 8 != 0 {
            out.push_byte(' ')
        }
        push_hex(mut out, v[i].to_u64(), 8)
    }
    out.push_byte('\n')
}

priv fn emit_step(mut out: std.bytes.Bytes, step: u64, r: k80.Rest, owed: f64, settled: f64) {
    out.push_str("step ")
    push_u64_2d(mut out, step)
    out.push_str(" owed=")
    push_f64_hex(mut out, owed)
    out.push_str(" settle=")
    push_f64_hex(mut out, settled)
    out.push_str(" d0=")
    push_f64_hex(mut out, r.debt[0])
    out.push_str(" d1=")
    push_f64_hex(mut out, r.debt[1])
    out.push_str(" j0=")
    push_f64_hex(mut out, r.joules[0])
    out.push_str(" j1=")
    push_f64_hex(mut out, r.joules[1])
    out.push_str(" end=")
    push_f64_hex(mut out, r.ended)
    out.push_byte('\n')
}

priv fn run_all() -> std.bytes.Bytes fails { k80.Fault } {
    let out = std.bytes.Bytes.with_capacity(1048576)

    // --- Part A: FITQ2 v4 reorder & inverse across all 9 codes, 3 multi-slice/multi-slab shapes
    let shapes_out: [u64; 3] = [128, 256, 384]
    let shapes_in: [u64; 3] = [16, 32, 48]
    for sid in 0..3 {
        let n_out = shapes_out[sid]
        let n_in = shapes_in[sid]
        for code in 0..9 {
            let total = (n_in / 16) * (n_out / 16) * k80.TILE_WORDS[code]
            let orig: Vec<u32> = Vec.with_capacity(total)
            for i in 0..total {
                orig.push(gen_word(code, sid, i))
            }
            let fwd = orig.clone()
            k80.reorder_streams(mut fwd, n_out, n_in, code)?
            dump_words(mut out, "fwd", sid, code, fwd.view_of())

            let rt = fwd.clone()
            k80.reorder_streams_inverse(mut rt, n_out, n_in, code)?
            for i in 0..total {
                if rt[i] != orig[i] {
                    fail k80.Fault.OutputInvalid("roundtrip mismatch")
                }
            }

            let inv = orig.clone()
            k80.reorder_streams_inverse(mut inv, n_out, n_in, code)?
            dump_words(mut out, "inv", sid, code, inv.view_of())
        }
    }

    // --- Part B: Rest static constants and tables
    out.push_str("const ref0=")
    push_f64_hex(mut out, k80.Rest.REF_W0)
    out.push_str(" ref1=")
    push_f64_hex(mut out, k80.Rest.REF_W1)
    out.push_str(" credit=")
    push_f64_hex(mut out, k80.Rest.CREDIT)
    out.push_byte('\n')

    for die in [k80.Die.Zero, .One] {
        out.push_str("die ")
        out.push_u64(die.index())
        out.push_str(" ref=")
        push_f64_hex(mut out, k80.Rest.ref_w(die))
        out.push_str(" other=")
        push_f64_hex(mut out, k80.Rest.other_w(die))
        out.push_str(" base=")
        push_f64_hex(mut out, k80.Rest.j_other_base(die))
        out.push_str(" exp0=")
        push_f64_hex(mut out, k80.Rest.pj_expert(die, false))
        out.push_str(" exp1=")
        push_f64_hex(mut out, k80.Rest.pj_expert(die, true))
        out.push_byte('\n')
    }
    for c in 0..9 {
        out.push_str("v4 ")
        out.push_u64(c)
        out.push_byte(' ')
        push_f64_hex(mut out, k80.Rest.v4(c))
        out.push_byte('\n')
    }
    let codes: [u64; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99]
    for die in [k80.Die.Zero, .One] {
        for c in codes {
            out.push_str("pj d=")
            out.push_u64(die.index())
            out.push_str(" c=")
            out.push_u64(c)
            out.push_str(" one=")
            push_f64_hex(mut out, k80.Rest.pj_per_weight(die, c, false))
            out.push_str(" eight=")
            push_f64_hex(mut out, k80.Rest.pj_per_weight(die, c, true))
            out.push_byte('\n')
        }
    }
    for die in [k80.Die.Zero, .One] {
        for n in 0..66 {
            out.push_str("batch d=${die.index()} n=$n val=")
            push_f64_hex(mut out, k80.Rest.j_other_batch(die, n))
            out.push_byte('\n')
        }
    }
    let positions: [u64; 13] = [0, 1, 63, 64, 65, 512, 2047, 2048, 2049, 4096, 16383, 16384, 17920]
    for die in [k80.Die.Zero, .One] {
        for pos in positions {
            out.push_str("mqa d=")
            out.push_u64(die.index())
            out.push_str(" pos=")
            out.push_u64(pos)
            out.push_str(" val=")
            push_f64_hex(mut out, k80.Rest.j_mqa_extra(die, pos))
            out.push_byte('\n')
        }
    }
    let idled_d: [f64; 6] = [0.020, 0.020, 0.020, 0.0, -0.003, -0.005]
    let idled_s: [f64; 6] = [0.005, 0.020, 0.050, 0.010, 0.010, 100.0]
    for i in 0..6 {
        out.push_str("idled ")
        out.push_u64(i)
        out.push_byte(' ')
        push_f64_hex(mut out, k80.Rest.idled(idled_d[i], idled_s[i]))
        out.push_byte('\n')
    }

    // --- Part C: 50-step stateful Rest trace (identical to cpp_parity.cpp)
    let r = k80.Rest.new()
    let t: f64 = 1.0

    // Steps 0..8: 1-token projections for all 9 codes (0..8)
    let paces_0_8: [u32; 9] = [100, 90, 80, 73, 60, 50, 40, 30, 20]
    for k in 0..9 {
        let from = t + 0.001 * (k % 3).to_f64()
        let to = from + 0.004 + 0.001 * k.to_f64()
        let w0 = 3072.0 * (1024.0 + 512.0 * k.to_f64())
        let w1 = 3072.0 * (1280.0 + 384.0 * k.to_f64())
        r.add_projection(.Zero, w0, k, false)
        r.add_projection(.One, w1, k, false)
        r.worked(from, to, paces_0_8[k])
        let now = to + 0.0005
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, k, r, ow, st)
        t = now + st
    }

    // Steps 9..17: 8-token projections for all 9 codes (0..8)
    let paces_9_17: [u32; 9] = [100, 85, 75, 65, 50, 35, 25, 15, 10]
    for c in 0..9 {
        let step = 9 + c
        let from = t + 0.002
        let to = from + 0.012
        r.add_projection(.Zero, 8.0 * 3072.0 * 3072.0, c, true)
        r.add_projection(.One, 8.0 * 3072.0 * 4096.0, c, true)
        r.worked(from, to, paces_9_17[c])
        let now = to + 0.001
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, step, r, ow, st)
        t = now + st
    }

    // Steps 18..19: unknown code fallback (9 and 42) + pace clamp (0 -> 1, 150 -> 100)
    {
        let from = t
        let to = from + 0.003
        r.add_projection(.Zero, 4096.0 * 3072.0, 9, false)
        r.add_projection(.One, 4096.0 * 3072.0, 42, true)
        r.worked(from, to, 0)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 18, r, ow, st)
        t = to + st
    }
    {
        let from = t + 0.005
        let to = from + 0.015
        r.add_projection(.Zero, 1024.0 * 1024.0, 12, false)
        r.worked(from, to, 150)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 19, r, ow, st)
        t = to + st
    }

    // Steps 20..23: routed experts w1/w2 + asymmetric single-die stretches
    for i in 0..4 {
        let step = 20 + i
        let from = t + 0.001
        let to = from + 0.006
        if i == 0 {
            r.add_experts(.Zero, 8.0 * 768.0 * 4096.0, false)
            r.add_experts(.One, 8.0 * 768.0 * 4096.0, false)
        } else if i == 1 {
            r.add_experts(.Zero, 8.0 * 4096.0 * 768.0, true)
            r.add_experts(.One, 8.0 * 4096.0 * 768.0, true)
        } else if i == 2 {
            r.add_experts(.Zero, 16.0 * 4096.0 * 768.0, false)
        } else {
            r.add_experts(.One, 16.0 * 4096.0 * 768.0, true)
        }
        let pct: u32 = if i % 2 == 0 { 55 } else { 80 }
        r.worked(from, to, pct)
        let now = to + 0.0005
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, step, r, ow, st)
        t = now + st
    }

    // Steps 24..30: MQA extra at 0, 63, 64, 2047, 2048, 16384, 17920 + base + kernel/other
    let mqa_pos: [u64; 7] = [0, 63, 64, 2047, 2048, 16384, 17920]
    for i in 0..7 {
        let step = 24 + i
        let from = t
        let to = from + 0.008
        r.add_joules(.Zero, k80.Rest.j_other_base(.Zero) + 10.0 * k80.Rest.j_mqa_extra(.Zero, mqa_pos[i]))
        r.add_joules(.One, k80.Rest.j_other_base(.One) + 10.0 * k80.Rest.j_mqa_extra(.One, mqa_pos[i]))
        r.add_other(.Zero, 0.002)
        r.add_kernel(.One, 29.7, 0.0015)
        r.worked(from, to, (60 + i * 5).to_u32())
        let now = to
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, step, r, ow, st)
        t = now + st
    }

    // Steps 31..35: credit accumulation, idle gap preserving credit, hot lm_head consuming credit
    {
        let from = t
        let to = from + 0.030
        r.add_joules(.Zero, 0.05)
        r.add_joules(.One, 0.05)
        r.worked(from, to, 100)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 31, r, ow, st)
        t = to
    }
    {
        let from = t + 0.500
        let to = from + 0.010
        r.add_joules(.Zero, 0.10)
        r.worked(from, to, 100)
        let ow = r.owed(to + 0.250)
        let st = r.settle(to + 0.250)
        emit_step(mut out, 32, r, ow, st)
        t = to + 0.250
    }
    {
        let from = t
        let to = from + 0.010
        r.add_projection(.Zero, 131072.0 * 3072.0, 8, false)
        r.add_projection(.One, 131072.0 * 3072.0, 8, false)
        r.worked(from, to, 50)
        let now = to + 0.001
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, 33, r, ow, st)
        t = now + st
    }
    {
        let from = t
        let to = from + 0.004
        r.add_joules(.Zero, 63.0 * 0.002)
        r.add_joules(.One, 66.0 * 0.010)
        r.worked(from, to, 100)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 34, r, ow, st)
        t = to + st
    }
    {
        let from = t + 0.050
        let to = from + 0.001
        r.add_joules(.Zero, 63.0 * 0.005)
        r.worked(from, to, 100)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 35, r, ow, st)
        t = to + st
    }

    // Steps 36..40: clear_stretch + time-based fallback + pace bounds
    {
        let from = t
        let to = from + 0.020
        r.add_joules(.Zero, 0.01)
        r.add_joules(.One, 0.01)
        r.worked(from, to, 100)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 36, r, ow, st)
        t = to
    }
    {
        r.add_projection(.Zero, 1e9, 8, false)
        r.add_joules(.One, 5.0)
        r.clear_stretch()
        let from = t
        let to = from + 0.010
        r.worked(from, to, 50)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 37, r, ow, st)
        t = to + st
    }
    {
        let from = t
        let to = from + 0.0005
        r.worked(from, to, 0)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 38, r, ow, st)
        t = to + st
    }
    {
        let from = t
        let to = from + 0.020
        r.worked(from, to, 200)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, 39, r, ow, st)
        t = to + st
    }
    {
        let from = t
        let to = from + 0.005
        r.worked(from, to, 33)
        let now = to + 0.002
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, 40, r, ow, st)
        t = now + st
    }

    // Steps 41..44: sub-0.1ms carry-over
    for i in 0..4 {
        let step = 41 + i
        let from = t
        let to = from + 0.001
        r.add_joules(.Zero, 63.0 * 0.00104)
        r.add_joules(.One, 66.0 * 0.00102)
        r.worked(from, to, 100)
        let ow = r.owed(to)
        let st = r.settle(to)
        emit_step(mut out, step, r, ow, st)
        t = to + st
    }

    // Steps 45..47: non-monotonic timestamps, zero dt, non-positive add_* guards
    {
        r.add_projection(.Zero, 0.0, 4, false)
        r.add_projection(.One, -500.0, 4, true)
        r.add_experts(.Zero, -1.0, false)
        r.add_kernel(.One, 0.0, 1.0)
        r.add_kernel(.One, 10.0, -2.0)
        r.add_other(.Zero, 0.0)
        r.add_joules(.One, -0.5)
        r.worked(t - 0.5, t - 0.6, 50)
        let ow = r.owed(t - 1.0)
        let st = r.settle(t - 1.0)
        emit_step(mut out, 45, r, ow, st)
    }
    {
        let at = t
        r.add_joules(.Zero, 0.25)
        r.worked(at, at, 75)
        let ow = r.owed(at)
        let st = r.settle(at)
        emit_step(mut out, 46, r, ow, st)
        t = at + st
    }
    {
        r.add_joules(.Zero, 0.50)
        r.worked(t, t + 0.002, 50)
        let ow = r.owed(t)
        let st = r.settle(t)
        emit_step(mut out, 47, r, ow, st)
        t = t + 0.002 + st
    }

    // Steps 48..49: full dual-die decode token simulations at 17920 ctx
    for i in 0..2 {
        let step = 48 + i
        let from = t + 0.001
        let to = from + 0.045
        for c in 0..8 {
            r.add_projection(.Zero, 4.0 * 3072.0 * 1536.0, c, false)
            r.add_projection(.One, 4.0 * 3072.0 * 1536.0, c, false)
        }
        r.add_experts(.Zero, 40.0 * 4.0 * 768.0 * 4096.0, false)
        r.add_experts(.One, 40.0 * 4.0 * 768.0 * 4096.0, false)
        r.add_experts(.Zero, 40.0 * 4.0 * 4096.0 * 768.0, true)
        r.add_experts(.One, 40.0 * 4.0 * 4096.0 * 768.0, true)
        r.add_projection(.Zero, 131072.0 * 3072.0, 8, false)
        r.add_projection(.One, 131072.0 * 3072.0, 8, false)
        r.add_joules(.Zero, k80.Rest.j_other_base(.Zero) + 20.0 * k80.Rest.j_mqa_extra(.Zero, 17920))
        r.add_joules(.One, k80.Rest.j_other_base(.One) + 20.0 * k80.Rest.j_mqa_extra(.One, 17920))
        let pct: u32 = if i == 0 { 68 } else { 42 }
        r.worked(from, to, pct)
        let now = to + 0.0005
        let ow = r.owed(now)
        let st = r.settle(now)
        emit_step(mut out, step, r, ow, st)
        t = now + st
    }

    let batch = k80.Rest.new()
    batch.add_joules(.Zero, 64.0 * k80.Rest.j_other_batch(.Zero, 64))
    batch.add_joules(.One, 64.0 * k80.Rest.j_other_batch(.One, 64))
    for i in 0..4 {
        if i == 1 || i == 3 { batch.mark_accounted() }
        if i == 3 { batch.clear_stretch() }
        let end = (i + 1).to_f64() * 0.01
        batch.worked(i.to_f64() * 0.01, end, 47)
        emit_step(mut out, 50 + i, batch, batch.owed(end), 0.0)
    }
    out
}

pub fn main() -> u8 {
    provide { std.sys.Host } {
        match (try run_all()) {
            .Ok(buf) => {
                try {
                    std.sys.Stdio.write_out(buf.view_of())?
                    0u8
                } catch {
                    std.sys.IoError { .. } => 2u8
                }
            }
            .Err(f) => {
                std.sys.Stdio.eprintln("parity fault: $f")
                1u8
            }
        }
    }
}
EOF

(
    cd "$SCRATCH/ws"
    env "${BLOOD_ENV[@]}" "$BLOOD" build --dev parity.main -o "$SCRATCH/blood_parity_dev"
    env "${BLOOD_ENV[@]}" "$BLOOD" build --release parity.main -o "$SCRATCH/blood_parity_rel"
)

LD_LIBRARY_PATH="$SCRATCH/rtlib" "$SCRATCH/blood_parity_dev" > "$SCRATCH/blood_out_dev.txt"
LD_LIBRARY_PATH="$SCRATCH/rtlib" "$SCRATCH/blood_parity_rel" > "$SCRATCH/blood_out_rel.txt"

# ---------------------------------------------------------------------------
# 4. Compare byte-for-byte
# ---------------------------------------------------------------------------
echo "==> [4/4] byte-for-byte comparison (C++ vs Blood dev & release)"
diff -u "$SCRATCH/cpp_out.txt" "$SCRATCH/blood_out_dev.txt"
diff -u "$SCRATCH/cpp_out.txt" "$SCRATCH/blood_out_rel.txt"

LINES="$(wc -l < "$SCRATCH/cpp_out.txt")"
BYTES="$(wc -c < "$SCRATCH/cpp_out.txt")"
STEPS="$(grep -c '^step ' "$SCRATCH/cpp_out.txt")"
REORDER_BLOCKS="$(grep -cE '^(fwd|inv) ' "$SCRATCH/cpp_out.txt")"

if [ -e "$ROOT/.blood" ]; then
    echo "ERROR: unexpected .blood directory created in real workspace $ROOT" >&2
    exit 1
fi

echo "PASS: 100% bit-for-bit C++ parity verified (dev + release)"
echo "  - reorder blocks compared: $REORDER_BLOCKS (all 9 codes x 3 multi-slice/multi-slab shapes x fwd+inv)"
echo "  - Rest stateful trace steps: $STEPS (exact 64-bit IEEE-754 hex bit patterns)"
echo "  - Total identical output: $LINES lines / $BYTES bytes (0 diffs)"
