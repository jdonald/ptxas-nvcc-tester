//@ name: rubin_codegen_probe
//@ family: Rubin
//@ arch_any: sm_110a, sm_110, sm_115a, sm_115, sm_130a, sm_130
//@ feature: Next-gen (Rubin) architecture code generation probe
//@ desc: Probe whether the installed toolkit can already target a Rubin-class SM and emit a valid binary
//
// NOTE: At the time of writing, the compute capability for NVIDIA "Rubin" has
// not been published. The arch_any list above is a set of best-effort
// placeholders -- the harness builds whichever candidate the installed
// nvcc/ptxas actually supports, and reports SKIP if none are (every shipping
// toolkit today). The moment a CUDA release adds the real Rubin target, either
// it is already in this list (and the test goes live automatically) or you add
// it here.
//
// Tip: run `python3 run_tests.py --list-arch` to see exactly which SMs your
// toolkit supports -- that is the ground truth for whether Rubin is available.
//
// We keep the kernel deliberately simple (no inline PTX) so it depends only on
// the SM existing, not on any specific new instruction whose syntax we cannot
// yet know.

extern "C" __global__ void rubin_codegen_probe(const float* a, const float* b,
                                               float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a[i] * b[i] + a[i];
}
