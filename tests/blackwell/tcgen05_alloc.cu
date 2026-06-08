//@ name: blackwell_tcgen05_alloc
//@ family: Blackwell
//@ arch: sm_100a
//@ feature: Tensor Memory allocation (tcgen05.alloc / dealloc)
//@ desc: Blackwell dedicated Tensor Memory (TMEM): allocate/relinquish/deallocate columns
//@ expect_ptx: tcgen05\.alloc\.cta_group::1\.sync\.aligned\.shared::cta\.b32
//@ expect_ptx: tcgen05\.relinquish_alloc_permit
//@ expect_ptx: tcgen05\.dealloc
//@ expect_sass: UTCATOMSWS
//
// Blackwell (B200, sm_100a) introduced a separate on-chip "Tensor Memory" (TMEM)
// that feeds the 5th-gen tensor cores. tcgen05.alloc reserves a number of TMEM
// columns and writes the allocated TMEM address back to shared memory.


extern "C" __global__ void blackwell_tcgen05_alloc(unsigned* out) {
    __shared__ alignas(16) unsigned tmem_ptr;
    unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&tmem_ptr));
    unsigned ncols = 128;

    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(dst), "r"(ncols) : "memory");
    asm volatile(
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n"
        ::: "memory");
    __syncthreads();

    unsigned taddr = tmem_ptr;
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(taddr), "r"(ncols) : "memory");

    out[threadIdx.x] = taddr;
}
