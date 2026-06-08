//@ name: hopper_cluster
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Thread-block clusters + distributed shared memory (mapa, barrier.cluster)
//@ desc: Hopper cluster-scope barriers and cross-CTA shared-memory address mapping
//@ expect_ptx: barrier\.cluster\.arrive
//@ expect_ptx: barrier\.cluster\.wait
//@ expect_ptx: mapa\.shared::cluster
//@ expect_ptx: %cluster_ctarank
//@ expect_sass: UCGABAR
//
// Hopper introduced thread-block clusters: a group of CTAs that can synchronise
// at cluster scope (barrier.cluster) and directly address each other's shared
// memory ("distributed shared memory") via mapa.shared::cluster.

extern "C" __global__ void hopper_cluster(int* out) {
    unsigned rank, nrank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(nrank));

    asm volatile("barrier.cluster.arrive;\n" ::: "memory");
    asm volatile("barrier.cluster.wait;\n" ::: "memory");

    __shared__ int s;
    unsigned saddr = static_cast<unsigned>(__cvta_generic_to_shared(&s));

    // Map our shared address into the address space of CTA 0 of the cluster.
    unsigned mapped;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                 : "=r"(mapped) : "r"(saddr), "r"(0));

    out[threadIdx.x] = static_cast<int>(rank + nrank + mapped);
}
