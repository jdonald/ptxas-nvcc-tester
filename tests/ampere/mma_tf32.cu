//@ name: ampere_mma_tf32
//@ family: Ampere
//@ arch: sm_80
//@ feature: TF32 tensor-core MMA (mma.sync m16n8k8, HMMA)
//@ desc: Third-gen tensor cores running a TF32 warp-level MMA
//@ expect_ptx: mma\.sync\.aligned\.m16n8k8\.row\.col\.f32\.tf32\.tf32\.f32
//@ expect_sass: HMMA
//
// TF32 input tensor-core math was introduced with Ampere. The warp-level
// mma.sync instruction lowers to HMMA in SASS.

extern "C" __global__ void ampere_mma_tf32(const unsigned* a, const unsigned* b,
                                           float* d) {
    unsigned a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3];
    unsigned b0 = b[0], b1 = b[1];
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    float d0, d1, d2, d3;

    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));

    d[threadIdx.x * 4 + 0] = d0;
    d[threadIdx.x * 4 + 1] = d1;
    d[threadIdx.x * 4 + 2] = d2;
    d[threadIdx.x * 4 + 3] = d3;
}
