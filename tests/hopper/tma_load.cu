//@ name: hopper_tma_load
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Tensor Memory Accelerator bulk tensor copy (cp.async.bulk.tensor)
//@ desc: Hopper TMA: hardware-accelerated global<->shared tiled tensor copy driven by a tensor map
//@ expect_ptx: cp\.async\.bulk\.tensor\.2d\.shared
//@ expect_ptx: mbarrier\.arrive\.expect_tx
//@ expect_sass_any: UTMALDG
//@ expect_sass_any: UBLKCP
//
// Hopper's Tensor Memory Accelerator (TMA) performs bulk, multi-dimensional
// global<->shared copies described by a "tensor map" object, with completion
// signalled through an mbarrier. The tensor_map pointer is a placeholder.


extern "C" __global__ void hopper_tma_load(const void* tensor_map, int x, int y) {
    __shared__ alignas(128) unsigned char smem[1024];
    __shared__ alignas(8) unsigned long long bar;

    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));

    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared.b64 [%0], 1;\n"
                     :: "r"(bar_addr) : "memory");
        // Arrive and tell the barrier how many bytes the async copy will deliver.
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
                     :: "r"(bar_addr), "r"(1024) : "memory");
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
            ".mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
            :: "r"(smem_addr), "l"(tensor_map), "r"(x), "r"(y), "r"(bar_addr)
            : "memory");
    }
    __syncthreads();
}
