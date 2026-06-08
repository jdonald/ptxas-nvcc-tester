//@ name: rubin_codegen_probe
//@ family: Rubin
//@ arch_any: sm_110a, sm_110, sm_110f
//@ feature: Rubin (sm_110) architecture code generation
//@ desc: Validate the toolkit targets a Rubin-class SM and emits valid SASS
//@ expect_sass: FFMA
//
// NVIDIA "Rubin" is compute capability sm_110 (with the sm_110a accelerated and
// sm_110f family-specific variants), available since CUDA 13.0. The arch_any
// list lets the harness build whichever Rubin variant the installed toolkit
// supports, and report SKIP on toolkits older than 13.0 that lack it.
//
// Run `python3 run_tests.py --list-arch` to see exactly which SMs your toolkit
// supports -- on CUDA 13.x you should see sm_110/sm_110a/sm_110f listed.
//
// This kernel is plain CUDA C++ (no inline PTX): a fused multiply-add, which we
// confirm lowers to an FFMA instruction in the Rubin SASS via cuobjdump.

extern "C" __global__ void rubin_codegen_probe(const float* a, const float* b,
                                               float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = a[i] * b[i] + a[i];
}
