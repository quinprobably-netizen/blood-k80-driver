// What a projection in the order of the CPU needs beyond FP32, for NVIDIA's compiler to schedule. Never run: only its listing is used,
// for the words of the double-precision forms and for the shortest distances between them. No weights and no format in here.
#define EACH(n) for (int n = 0; n < 4; ++n)

// Four rows of 16 products in eight sums, added in series, into FP64.
extern "C" __global__ void rows(double *out, const float *x, const uint4 *w, int n) {
    double acc[4] = {0, 0, 0, 0};
    for (int k = 0; k < n; ++k) {
        float a[16];
        #pragma unroll
        for (int q = 0; q < 4; ++q) { const float4 v = ((const float4 *)x)[4*k + q]; a[4*q] = v.x; a[4*q+1] = v.y; a[4*q+2] = v.z; a[4*q+3] = v.w; }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 u = w[4*k + r]; const unsigned int word[4] = {u.x, u.y, u.z, u.w};
            float p[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) p[i] = a[i] * __int_as_float((word[i/4] >> 8*(i%4)) & 255);
            #pragma unroll
            for (int i = 0; i < 8; ++i) p[i] = __fmaf_rn(a[8+i], __int_as_float((word[2+i/4] >> 8*(i%4)) & 255), p[i]);
            float s = p[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) s += p[i];
            acc[r] += s;
        }
    }
    EACH(r) out[4*threadIdx.x + r] = acc[r];
}

// The centre off and both scales on, in FP64, then the first two steps of the transform in FP32.
extern "C" __global__ void tail(float4 *y, const double *acc, const float4 *scale, const float *sums, double middle, double unit) {
    const int t = threadIdx.x;
    const float mine = sums[t];
    double centre = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) centre += __shfl_sync(~0u, mine, j);
    centre *= middle;
    const float4 s = scale[t]; const float each[4] = {s.x, s.y, s.z, s.w};
    float v[4];
    #pragma unroll
    EACH(r) v[r] = float((acc[4*t + r] - centre) * unit * each[r]);
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    y[t] = make_float4(a + c, b + d, a - c, b - d);
}

// 128 values in FP64, one after the other, four in each lane.
extern "C" __global__ void total(float *out, const float4 *x) {
    const float4 v = x[threadIdx.x]; const float mine[4] = {v.x, v.y, v.z, v.w};
    double s = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j)
        #pragma unroll
        EACH(r) s += __shfl_sync(~0u, mine[r], j);
    if (threadIdx.x == 0) out[blockIdx.x] = float(s);
}

// Two sums whose additions a predicate decides over.
extern "C" __global__ void guarded(double *out, const float4 *x, const int *w) {
    const int t = threadIdx.x;
    double s = 0, u = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 v = x[k];
        const double a = v.x, b = v.y, c = v.z, d = v.w;
        if (w[k] & t) { s += a; u += b; s += c; u += d; } else { u -= a; s -= b; }
    }
    out[2*t] = s; out[2*t + 1] = u;
}

// Independent streams of every form, so that the scheduler can put them as close as it dares.
extern "C" __global__ void streams(double *out, float *narrow, const double *a, const float *b) {
    const int t = threadIdx.x;
    double v[8]; float f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = a[8*t + i]; f[i] = b[8*t + i]; }
    #pragma unroll
    for (int turn = 0; turn < 3; ++turn) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = v[i] * v[(i + 1) % 8] - double(f[i]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = float(v[i] * v[i]) + f[(i + 3) % 8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (v[i] + double(f[i])) + v[(i + 5) % 8];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { out[8*t + i] = v[i]; narrow[8*t + i] = float(v[i]) * f[i]; }
}
