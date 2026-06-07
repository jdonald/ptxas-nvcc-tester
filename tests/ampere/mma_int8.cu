//@ name: ampere_mma_int8
//@ family: Ampere
//@ arch: sm_80
//@ feature: INT8 tensor-core MMA (mma.sync m16n8k16 s8, IMMA)
//@ desc: Integer (s8) tensor-core MMA, lowers to IMMA in SASS
//@ expect_ptx: mma\.sync\.aligned\.m16n8k16\.row\.col\.s32\.s8\.s8\.s32
//@ expect_sass: IMMA
//
// Each .b32 'a' register packs four s8 values; 'b' packs four s8.

extern "C" __global__ void ampere_mma_int8(const unsigned* a, const unsigned* b,
                                           int* d) {
    unsigned a0 = a[0], a1 = a[1];
    unsigned b0 = b[0];
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int d0, d1, d2, d3;

    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));

    d[threadIdx.x * 4 + 0] = d0;
    d[threadIdx.x * 4 + 1] = d1;
    d[threadIdx.x * 4 + 2] = d2;
    d[threadIdx.x * 4 + 3] = d3;
}
