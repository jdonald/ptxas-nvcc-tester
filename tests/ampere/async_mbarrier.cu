//@ name: ampere_async_mbarrier
//@ family: Ampere
//@ arch: sm_80
//@ feature: Asynchronous barrier objects (mbarrier)
//@ desc: Ampere mbarrier arrive/wait shared-memory barrier objects
//@ expect_ptx: mbarrier\.init\.shared
//@ expect_ptx: mbarrier\.arrive\.shared
//@ expect_sass: ATOMS\.ARRIVE
//
// Ampere introduced mbarrier shared-memory barrier objects used to track
// completion of asynchronous operations (e.g. cp.async).


extern "C" __global__ void ampere_async_mbarrier(unsigned* out) {
    __shared__ alignas(8) unsigned long long bar;
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));

    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared.b64 [%0], %1;\n"
                     :: "r"(addr), "r"(blockDim.x) : "memory");
    __syncthreads();

    unsigned long long state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n"
                 : "=l"(state) : "r"(addr) : "memory");

    unsigned ready = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "mbarrier.test_wait.shared.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t"
        "}\n"
        : "=r"(ready) : "r"(addr), "l"(state) : "memory");

    out[threadIdx.x] = ready;
}
