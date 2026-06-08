//@ name: hopper_fp8
//@ family: Hopper
//@ arch: sm_90a
//@ feature: FP8 (E4M3 / E5M2) conversions
//@ desc: 8-bit floating point conversion instructions (E4M3/E5M2) used by Hopper FP8 math
//@ expect_ptx: cvt\.rn\.satfinite\.e4m3x2\.f32
//@ expect_ptx: cvt\.rn\.satfinite\.e5m2x2\.f32
//@ expect_sass: F2FP\.SATFINITE\.E4M3
//@ expect_sass: F2FP\.SATFINITE\.E5M2
//
// Hopper added native FP8 formats E4M3 and E5M2. cvt.*.e4m3x2/e5m2x2 packs two
// fp32 values into a .b16 holding two 8-bit floats.


extern "C" __global__ void hopper_fp8(const float* in, unsigned short* out) {
    float x = in[2 * threadIdx.x + 0];
    float y = in[2 * threadIdx.x + 1];

    unsigned short e4m3, e5m2;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
                 : "=h"(e4m3) : "f"(y), "f"(x));
    asm volatile("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;\n"
                 : "=h"(e5m2) : "f"(y), "f"(x));

    out[2 * threadIdx.x + 0] = e4m3;
    out[2 * threadIdx.x + 1] = e5m2;
}
