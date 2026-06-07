//@ name: ampere_mma_fp64
//@ family: Ampere
//@ arch: sm_80
//@ feature: FP64 (double-precision) tensor-core MMA (DMMA)
//@ desc: Double-precision tensor cores, new in A100 (mma.sync m8n8k4 f64)
//@ expect_ptx: mma\.sync\.aligned\.m8n8k4\.row\.col\.f64\.f64\.f64\.f64
//@ expect_sass: DMMA
//
// A100 added double-precision tensor cores. The fp64 mma.sync lowers to DMMA.

extern "C" __global__ void ampere_mma_fp64(const double* a, const double* b,
                                           double* d) {
    double a0 = a[0];
    double b0 = b[0];
    double c0 = 0.0, c1 = 0.0;
    double d0, d1;

    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0,%1}, {%2}, {%3}, {%4,%5};\n"
        : "=d"(d0), "=d"(d1)
        : "d"(a0), "d"(b0), "d"(c0), "d"(c1));

    d[threadIdx.x * 2 + 0] = d0;
    d[threadIdx.x * 2 + 1] = d1;
}
