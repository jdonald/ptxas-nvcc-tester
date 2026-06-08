//@ name: hopper_elect
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Leader-thread election (elect.sync)
//@ desc: Hopper single-instruction election of one leader lane from a warp subset
//@ expect_ptx: elect\.sync
//@ expect_sass: ELECT
//
// elect.sync picks a single "leader" lane among a member mask in one instruction,
// commonly used so that exactly one thread issues TMA / mbarrier operations.

extern "C" __global__ void hopper_elect(int* out) {
    unsigned leader_lane;
    int is_leader;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "elect.sync %0|p, 0xffffffff;\n\t"
        "selp.b32 %1, 1, 0, p;\n\t"
        "}\n"
        : "=r"(leader_lane), "=r"(is_leader));

    out[threadIdx.x] = is_leader + static_cast<int>(leader_lane);
}
