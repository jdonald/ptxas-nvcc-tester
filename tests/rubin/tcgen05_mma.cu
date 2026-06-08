//@ name: rubin_tcgen05_mma
//@ family: Rubin
//@ arch_any: sm_110a, sm_110f
//@ feature: Tensor-core MMA into Tensor Memory carried forward to Rubin (tcgen05.mma)
//@ desc: Rubin (sm_110a) still accepts the Blackwell-generation tensor-memory MMA path
//@ expect_ptx: tcgen05\.mma\.cta_group::1\.kind::f16
//@ expect_ptx: tcgen05\.commit\.cta_group::1
//@ expect_sass: UTCHMMA
//
// Rubin builds on Blackwell's Tensor Memory tensor cores: the tcgen05 MMA path
// (single-thread issue, shared-memory matrix descriptors, accumulation into
// Tensor Memory) assembles for the Rubin accelerated target. This confirms the
// feature line is preserved on the newer architecture. Descriptor operands are
// placeholders -- the kernel is never launched.

extern "C" __global__ void rubin_tcgen05_mma(unsigned d_tmem,
                                             unsigned long long a_desc,
                                             unsigned long long b_desc,
                                             unsigned idesc) {
    __shared__ alignas(8) unsigned long long bar;
    unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));

    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(1)
        : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(bar_addr) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}
