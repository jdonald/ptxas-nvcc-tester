//@ name: blackwell_tcgen05_mma_narrow
//@ family: Blackwell
//@ arch: sm_100a
//@ feature: Narrow-precision MMA: FP8/FP6/FP4 (tcgen05.mma kind::f8f6f4)
//@ desc: Blackwell mixed sub-byte (FP8/FP6/FP4) tensor-core MMA path
//@ expect_ptx: tcgen05\.mma\.cta_group::1\.kind::f8f6f4
//@ expect_sass: UTCQMMA
//
// Blackwell's 5th-gen tensor cores add sub-byte formats. The f8f6f4 MMA kind
// covers the FP8/FP6/FP4 operand family used for low-precision inference.


extern "C" __global__ void blackwell_tcgen05_mma_narrow(unsigned d_tmem,
                                                        unsigned long long a_desc, unsigned long long b_desc,
                                                        unsigned idesc) {
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(1)
        : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}
