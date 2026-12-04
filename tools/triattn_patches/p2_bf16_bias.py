# p2_bf16_bias.py (applied by tools/build_triattn_variant.py after p1_early_pack.py, same globals): the pair bias staged and streamed as bf16 instead of fp32.
# The staged tensor holds the RAW bias (bf16, exact for a bf16 bias input; an fp32 bias input is rounded to bf16) in fragment order, with the two
# m-tiles of a warp's 32 queries adjacent: one 16-byte chunk = [q0][k0], [q0][k0+1], [q0+8][..], [q0+16][..], [q0+24][..] (q0 = 32 wq + gi), so a lane
# reads the C fragments of BOTH m-tiles with one 128-bit load and multiplies by 1/scale in the kernel (the same product the fp32 staging stored).
# The bias box of a ring slot shrinks from BM x 128 B to BM x 64 B (4 x 128 geometry: slot 32 KB -> 24 KB), and so does the L2 traffic of the bias.
import os
p = os.path.join(NATIVE, "triattn_sm80.cuh")
s = open(p).read()

rep("  static constexpr int BIAS_BOX = BM * BH * 4;           // [BM q x 32 keys] fp32",
    "  static constexpr int BIAS_BOX = BM * BH * 2;           // [BM q x 32 keys] bf16")
rep("  float c1;                // scale * log2(e)\n", "  float c1;                // scale * log2(e)\n  float inv_scale;         // 1 / scale: the staged bias is the raw bf16 bias\n")
rep("TS_DEVI float4 lds128f(uint32_t addr) {",
    "TS_DEVI uint4 lds128u(uint32_t addr) {\n"
    "  uint4 v; asm volatile(\"ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n\" : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w) : \"r\"(addr)); return v;\n}\n"
    "TS_DEVI float4 lds128f(uint32_t addr) {")
rep("struct Lanes { uint32_t bA, bB, kLane[2], vLane[4]; };", "struct Lanes { uint32_t bA, bB, kLane[2], vLane[4]; float is; };")
rep("  const float4 v0 = lds128f(a), v1 = lds128f(a + 2048);\n"
    "  const float cb0[4] = {v0.x, v0.y, v0.z, v0.w}, cb1[4] = {v1.x, v1.y, v1.z, v1.w};\n",
    "  const uint4 bw = lds128u(a);                                 // 8 bf16: the C fragments of both m-tiles\n"
    "  const float is = L.is;\n"
    "  const float cb0[4] = {bf_lo(bw.x) * is, bf_hi(bw.x) * is, bf_lo(bw.y) * is, bf_hi(bw.y) * is};\n"
    "  const float cb1[4] = {bf_lo(bw.z) * is, bf_hi(bw.z) * is, bf_lo(bw.w) * is, bf_hi(bw.w) * is};\n")
rep("    L.bA = wq * 4096 + g * 256 + t * 16 + (g & 1) * 64; L.bB = L.bA - (g & 1) * 128;",
    "    L.is = p.inv_scale;\n    L.bA = wq * 2048 + g * 256 + t * 16 + (g & 1) * 64; L.bB = L.bA - (g & 1) * 128;")
# loader: bias rows of the box are 64 bytes (4 chunks)
rep("  static constexpr int RSTEP = T::THREADS / 8; ", "  static constexpr int RSTEP = T::THREADS / 4; ")
rep("    const int br = tid >> 3, bc = tid & 7;\n", "    const int br = tid >> 2, bc = tid & 3;\n")
rep("    bsrc = reinterpret_cast<const char*>(p.bias + (((long long)b * p.H + h) * p.S128 + q_base + br) * (long long)p.S64 + (long long)u0 * BH + bc * 4);",
    "    bsrc = reinterpret_cast<const char*>(reinterpret_cast<const __nv_bfloat16*>(p.bias) + (((long long)b * p.H + h) * p.S128 + q_base + br) * (long long)p.S64 + (long long)u0 * BH + bc * 8);")
rep("    bdst = (uint32_t)(br * 128 + bc * 16);", "    bdst = (uint32_t)(br * 64 + bc * 16);")
rep("    const long long brow = (long long)RSTEP * p.S64 * 4; ", "    const long long brow = (long long)RSTEP * p.S64 * 2; ")
rep("cp_async16(s0 + bdst + it * (RSTEP * 128), bsrc + it * brow, (okbits >> it) & 1u);", "cp_async16(s0 + bdst + it * (RSTEP * 64), bsrc + it * brow, (okbits >> it) & 1u);")
rep("    bsrc += BH * 4; ksrc +=", "    bsrc += BH * 2; ksrc +=")
# staging
a = s.index("    const int qt = rr >> 7, r = rr & 127, kb32 = cc >> 5, c = cc & 31;")
b = s.index("    out[idx] = v;\n")
s = s[:a] + (
    "    const int qt = rr >> 7, r = rr & 127, kb32 = cc >> 5, c = cc & 31;\n"
    "    const int wq = r >> 5, rl = r & 31, gi = rl >> 2, pk = ((rl & 3) << 2) + (c >> 3), e = c & 7;\n"
    "    const int kp = pk ^ ((gi & 1) << 2);\n"
    "    const int q = (qt << 7) + 32 * wq + gi + 8 * (e >> 1), k = (kb32 << 5) + 2 * kp + (e & 1);\n"
    "    float v = 0.f;\n"
    "    const bool keyok = k < S && (!keyany || keyany[(long long)bb * S64 + k] != 0);\n"
    "    if (q < S) v = keyok ? to_f32(bias[bb * sB + hh * sH + (long long)q * sQ + (long long)k * sK]) : -INFINITY;\n"
    "    else if (k >= S) v = -INFINITY;\n"
    "    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(v);\n") + s[b + len("    out[idx] = v;\n"):]
assert "inv_scale) {\n  const long long n = (long long)B * H * S128 * S64;" in s
open(p, "w").write(s)

x = os.path.join(ROOT, "triattn_xla", "csrc", "triattn_sm80_xla.cu")
t = open(x).read()
old = "  a.c1 = (float)((double)c->scale * 1.4426950408889634);"
assert t.count(old) == 1
t = t.replace(old, old + "\n  a.inv_scale = (float)(1.0 / (double)c->scale);")
open(x, "w").write(t)

