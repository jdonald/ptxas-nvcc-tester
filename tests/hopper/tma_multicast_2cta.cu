//@ name: hopper_tma_multicast_2cta
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Multi-CTA communication via TMA cluster multicast
//@ desc: One TMA load broadcast into the shared memory of multiple CTAs in a cluster (2-CTA+ communication)
//@ expect_ptx: cp\.async\.bulk\.tensor\.2d\.shared::cluster\.global\.tile\.mbarrier::complete_tx::bytes\.multicast::cluster
//@ expect_sass: UTMALDG\.2D\.MULTICAST
//
// A key Hopper inter-CTA communication primitive: a single TMA tensor copy whose
// result is multicast into the shared memory of several CTAs of the cluster,
// selected by a CTA mask. This is how producer CTAs feed multiple consumer CTAs
// (e.g. 2-CTA cooperative GEMM) without redundant global traffic.


extern "C" __global__ void hopper_tma_multicast_2cta(const void* tensor_map,
                                                     int x, int y,
                                                     unsigned short cta_mask) {
    __shared__ alignas(128) unsigned char smem[1024];
    __shared__ alignas(8) unsigned long long bar;

    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    unsigned bar_addr = static_cast<unsigned>(__cvta_generic_to_shared(&bar));

    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared.b64 [%0], 1;\n"
                     :: "r"(bar_addr) : "memory");
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cluster.global.tile"
            ".mbarrier::complete_tx::bytes.multicast::cluster"
            " [%0], [%1, {%2, %3}], [%4], %5;\n"
            :: "r"(smem_addr), "l"(tensor_map), "r"(x), "r"(y),
               "r"(bar_addr), "h"(cta_mask)
            : "memory");
    }
    __syncthreads();
}
