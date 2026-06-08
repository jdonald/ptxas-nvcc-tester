//@ name: blackwell_tcgen05_mma
//@ family: Blackwell
//@ arch: sm_100a
//@ feature: 5th-gen tensor-core MMA into Tensor Memory (tcgen05.mma, single CTA)
//@ desc: Blackwell single-CTA tensor-core MMA accumulating into Tensor Memory
//@ expect_ptx: tcgen05\.mma\.cta_group::1\.kind::f16
//@ expect_ptx: tcgen05\.fence
//@ expect_ptx: tcgen05\.commit\.cta_group::1
//@ expect_sass: UTCHMMA
//
// Blackwell's MMA (tcgen05.mma) is issued by a single thread, reads operands via
// shared-memory matrix descriptors, and accumulates into a Tensor Memory address.
// Completion is signalled to an mbarrier via tcgen05.commit. Operand descriptor
// values are placeholders (the kernel is never launched).


extern "C" __global__ void blackwell_tcgen05_mma(unsigned d_tmem,
                                                 unsigned long long a_desc, unsigned long long b_desc,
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
