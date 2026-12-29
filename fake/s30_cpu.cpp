// Offline only. Decode the bytes read through the actual launch pointers with
// the reference implementation. No Blood packing code or expected y is linked.
#include "scale30.h"
#include "fitq_projection.h"
#include <cstdlib>

extern "C" int fitq_s30_cpu_project(const char *code, const uint32_t *streams,
                                    const uint8_t *packed, float *y, const float *scratch,
                                    int rows, int cols) {
    if (rows < 128 || rows > 1048576 || rows % 128) return -1;
    auto *scales = static_cast<float *>(std::malloc(rows * sizeof(float)));
    auto *signs = static_cast<uint32_t *>(std::malloc(rows / 8));
    auto *keep = static_cast<uint8_t *>(std::malloc(rows));
    int result = -1;
    if (scales && signs && keep) {
        for (int r = 0; r < rows; r += 128) {
            uint32_t bits[128];
            s30_unpack(packed + (r / 128) * S30_BYTES, bits, signs + r / 32, keep + r);
            memcpy(scales + r, bits, sizeof bits);
        }
        result = fitq_cpu_project(code, streams, scales, signs, keep, y, scratch, rows, cols, 1, 0, rows);
        if (!result && std::getenv("FAKE_S30_NEGATIVE_ZERO")) {
            for (int r = 0; r < rows; ++r) {
                if (!keep[r]) {
                    y[r] = -0.0f;
                    break;
                }
            }
        }
    }
    std::free(scales);
    std::free(signs);
    std::free(keep);
    return result;
}
