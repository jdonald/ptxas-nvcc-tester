//@ name: blackwell_tcgen05_mma_2cta
//@ family: Blackwell
//@ arch: sm_100a
//@ feature: 2-CTA cooperative tensor-core MMA (tcgen05.mma cta_group::2)
//@ desc: Blackwell paired-CTA MMA where two CTAs cooperate on one larger MMA across their Tensor Memory
//@ expect_ptx: tcgen05\.mma\.cta_group::2\.kind::f16
//@ expect_ptx: tcgen05\.commit\.cta_group::2
//@ expect_sass: UTCHMMA\.2CTA
//
// Blackwell can run an MMA across a *pair* of CTAs (cta_group::2): the two CTAs
// in a cluster jointly produce a larger output, each owning half in its Tensor
// Memory. This is the Blackwell evolution of Hopper's multi-CTA cooperation.


extern "C" __global__ void blackwell_tcgen05_mma_2cta(unsigned d_tmem,
                                                      unsigned long long a_desc, unsigned long long b_desc,
                                                      unsigned idesc) {
    __shared__ alignas(8) unsigned long long bar;
    unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));

    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
        "}\n"
        :: "r"(d_tmem), "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(1)
        : "memory");
    asm volatile(
        "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(bar_addr) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}
