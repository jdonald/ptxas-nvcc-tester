//@ name: blackwell_tcgen05_ldst
//@ family: Blackwell
//@ arch: sm_100a
//@ feature: Tensor Memory load/store (tcgen05.ld / tcgen05.st)
//@ desc: Move data between registers and Blackwell Tensor Memory
//@ expect_ptx: tcgen05\.ld\.sync\.aligned\.32x32b\.x4\.b32
//@ expect_ptx: tcgen05\.st\.sync\.aligned\.32x32b\.x4\.b32
//@ expect_ptx: tcgen05\.wait::ld
//@ expect_sass: LDTM
//@ expect_sass: STTM
//
// Results of a 5th-gen tensor-core MMA land in Tensor Memory; tcgen05.ld brings
// them into registers (and tcgen05.st writes registers back to TMEM).

extern "C" __global__ void blackwell_tcgen05_ldst(unsigned taddr, unsigned* out) {
    unsigned r0, r1, r2, r3;

    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x4.b32 [%0], {%1,%2,%3,%4};\n"
        :: "r"(taddr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

    out[threadIdx.x] = r0 + r1 + r2 + r3;
}
