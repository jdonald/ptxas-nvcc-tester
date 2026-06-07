//@ name: rubin_codegen_probe
//@ family: Rubin
//@ arch: sm_110a
//@ feature: Next-gen (Rubin) architecture code generation probe
//@ desc: Probe whether the installed toolkit can already target a Rubin-class SM and emit a valid binary
//
// NOTE: At the time of writing, the compute capability for NVIDIA "Rubin" has
// not been published. sm_110a is a best-effort placeholder. This test simply
// asks whether the installed nvcc/ptxas can target that SM at all -- if it
// cannot (every shipping toolkit today), the harness reports SKIP. The moment a
// CUDA release adds the real Rubin target, update the `//@ arch:` line and this
// turns into a live codegen check.
//
// We keep the kernel deliberately simple (no inline PTX) so it depends only on
// the SM existing, not on any specific new instruction whose syntax we cannot
// yet know.

extern "C" __global__ void rubin_codegen_probe(const float* a, const float* b,
                                               float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a[i] * b[i] + a[i];
}
