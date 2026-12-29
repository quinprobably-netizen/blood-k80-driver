// Small CUDA 11.4 sm_37 register-pressure probe exercising tight FP64/F2F WAR reuse pairs
// (e.g. F2F.F64.F32 source reused immediately by FADD) alongside layer2/fitq37/check-parity/fp64.cu.
extern "C" __global__ void fp64_tight(const float *a, const float *b, float *out, double *dout, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i + 1 >= n) return;
    float x = a[i], y = b[i], z = a[i + 1], w = b[i + 1];
    double d0 = (double)x, d1 = (double)y, d2 = (double)z, d3 = (double)w;
    #pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        double t0 = d0 + d1;
        double t1 = d1 + d2;
        double t2 = d2 + d3;
        double t3 = d3 + d0;
        d0 = t0 + (double)(x + 1.0f);
        d1 = t1 * d2;
        d2 = t2 + (double)(y * 2.0f);
        d3 = t3 * d0;
        x = (float)d0 + z;
        y = __uint_as_float(__float_as_uint(y) << 1) + (float)d1;
        z = (float)d2 - w;
        w = (float)d3 + x;
        d0 = (double)x;
        d1 = (double)y;
    }
    out[i] = x + y + z + w;
    dout[i] = d0 + d1 + d2 + d3;
}
