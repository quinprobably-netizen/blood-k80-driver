"""Control for published.py. Change only how the C++ engine rounds projections.

The six reference files stay unchanged. This second build never serves as the acceptance reference.
Run in a fresh folder, giving the synthetic model folder and the same token groups as published.py.
Stdout is a binary trace with the same layout as k80_engine.
"""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference


def projection(source):
    """Use the reduction tree, serial FMAs and fused first butterfly of the submitted programs.

    The C++ decoder already exposes levels as bytes. We work in unscaled units to avoid a subnormal
    operand in every FMA. Scaling by a power of two is exact in the normal range of this fixture.
    """
    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"reference changed at {old!r}")
        source = source.replace(old, new)

    replace("#include <cstring>", """#include <cstring>
#include <cmath>
static float tree(float *values, int length) {
    while (length > 1) {
        for (int i = 0; i < length / 2; ++i) values[i] = values[2*i] + values[2*i+1];
        length /= 2;
    }
    return values[0];
}""")
    replace("hadamard(float *v)", "hadamard(float *v, int first = 1)")
    replace("int m = 1; m < 128", "int m = first; m < 128")
    replace("double sum = 0;  // times the centre later, so its rounding would be most of the error in y", "")
    replace("for (int i = 0; i < 128; ++i) sum += v[i];", "")
    replace("scratch[n_in + b] = float(sum);", "scratch[n_in + b] = tree(v, 128);")
    replace("double acc[Batch]", "float acc[Batch]")
    replace("""float s = 0;
#pragma omp simd reduction(+ : s)
                            for (int i = 0; i < 16; ++i) s += a[i] * w[i];
                            acc[t][lane * 4 + r] += s;""", """float &s = acc[t][lane * 4 + r];
                            for (int i = 0; i < 16; ++i) s = std::fma(a[i], w[i], s);""")
    replace("""double centre = 0;
                for (int b = 0; b < n_in / 128; ++b) centre += sums[b];
                centre *= 0.5 * C::Centre2;
                float v[128];
                for (int i = 0; i < 128; ++i) v[i] = float((acc[t][i] - centre) * unit * row_scales[n0 + i]);
                hadamard(v);""", """float lanes[32] = {};
                for (int b = 0; b < n_in / 128; ++b) lanes[b % 32] += sums[b];
                const float total = tree(lanes, 32);
                float v[128];
                for (int i = 0; i < 128; i += 2) {
                    const float even = std::fma(total, -0.5f * C::Centre2, acc[t][i]);
                    const float odd = std::fma(total, -0.5f * C::Centre2, acc[t][i+1]) * (unit * row_scales[n0 + i+1]);
                    const float scale = unit * row_scales[n0 + i];
                    v[i]   = std::fma(even, scale, odd);
                    v[i+1] = std::fma(even, scale, -odd);
                }
                hadamard(v, 2);""")
    return source


if __name__ == "__main__":
    model = Path(sys.argv[1]).resolve()
    runs = sys.argv[2:] or ["5,262143", "1000"]
    program = reference.build(Path.cwd() / "ordered", published=True, projection=projection)
    os.execv(program, [program, model, model / "index", *runs])
