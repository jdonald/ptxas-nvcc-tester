//@ name: hopper_wgmma
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Warpgroup async MMA (wgmma.mma_async, GMMA)
//@ desc: Hopper 4th-gen tensor cores: warpgroup-wide async MMA from shared-mem descriptors
//@ expect_ptx: wgmma\.mma_async\.sync\.aligned\.m64n8k16\.f32\.f16\.f16
//@ expect_ptx: wgmma\.fence
//@ expect_ptx: wgmma\.commit_group
//@ expect_sass: GMMA
//
// Hopper (H100, sm_90a) introduced warpgroup MMA (WGMMA): a single async
// instruction issued by a 128-thread warpgroup that reads its operands from
// shared memory via 64-bit "matrix descriptors". It lowers to the *GMMA family
// of SASS instructions (HGMMA for fp16 inputs).
//
// The descriptor values below are placeholders -- the kernel is never launched;
// we only require ptxas to accept and lower the instruction, then confirm via
// cuobjdump that the binary contains it.


extern "C" __global__ void hopper_wgmma(float* out, unsigned long long desc_a, unsigned long long desc_b) {
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
        "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "l"(desc_a), "l"(desc_b));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

    out[threadIdx.x] = d0 + d1 + d2 + d3;
}
