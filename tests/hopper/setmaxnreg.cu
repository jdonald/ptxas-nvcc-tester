//@ name: hopper_setmaxnreg
//@ family: Hopper
//@ arch: sm_90a
//@ feature: Dynamic warpgroup register reallocation (setmaxnreg)
//@ desc: Hopper warp-specialization primitive to release/acquire registers per warpgroup
//@ expect_ptx: setmaxnreg\.dec\.sync\.aligned\.u32
//@ expect_ptx: setmaxnreg\.inc\.sync\.aligned\.u32
//
// setmaxnreg lets a warpgroup give back (dec) or take (inc) registers at runtime,
// the basis for producer/consumer warp specialization on Hopper.

extern "C" __global__ void hopper_setmaxnreg() {
    // Producer warpgroups typically release registers...
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    // ...and consumer warpgroups acquire more.
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");
}
