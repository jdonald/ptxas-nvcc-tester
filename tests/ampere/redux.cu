//@ name: ampere_redux
//@ family: Ampere
//@ arch: sm_80
//@ feature: Warp-wide reduction (redux.sync, REDUX)
//@ desc: Single-instruction warp reduction introduced on Ampere
//@ expect_ptx: redux\.sync\.add\.s32
//@ expect_sass: REDUX
//
// redux.sync performs a whole-warp reduction in one instruction (REDUX in SASS).

extern "C" __global__ void ampere_redux(const int* in, int* out) {
    int v = in[threadIdx.x];
    int r;
    asm volatile("redux.sync.add.s32 %0, %1, 0xffffffff;\n"
                 : "=r"(r) : "r"(v));
    out[threadIdx.x] = r;
}
