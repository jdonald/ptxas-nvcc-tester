//@ name: ampere_cp_async
//@ family: Ampere
//@ arch: sm_80
//@ feature: Asynchronous global->shared copy (cp.async / LDGSTS)
//@ desc: Ampere async copy bypassing registers (cp.async, LDGSTS in SASS)
//@ expect_ptx: cp\.async\.cg\.shared\.global
//@ expect_ptx: cp\.async\.commit_group
//@ expect_sass: LDGSTS
//
// Ampere (A100, sm_80) introduced cp.async: copy global -> shared memory
// without staging through registers. It lowers to the LDGSTS SASS instruction.


extern "C" __global__ void ampere_cp_async(const float4* __restrict__ in,
                                           float4* __restrict__ out) {
    __shared__ float4 smem[32];
    unsigned smem_addr =
        static_cast<unsigned>(__cvta_generic_to_shared(&smem[threadIdx.x]));
    const float4* src = in + threadIdx.x;

    // 16-byte cache-global async copy.
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(src) : "memory");
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    out[threadIdx.x] = smem[threadIdx.x];
}
