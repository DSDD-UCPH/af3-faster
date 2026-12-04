# p1_early_pack.py (applied by tools/build_triattn_variant.py; globals ROOT, NATIVE): row sums of P by ordinary arithmetic instead of the ones-column mma (4 of the 36 tensor instructions of
# a 32-key half), with the bf16 pack moved to the END of the phase that takes the exponentials ("early pack"): the packed A fragments of a 16-key
# slice live in FragT::pa across the phase boundary (instead of the fp32 exponentials in c), so the pack and the sums depend on that phase's
# exponentials and trail them, while the phase's tensor work (P V of the previous slice, S of the next columns) is ready from its first instruction.
# Each lane keeps the PARTIAL sum of its own four keys of every slice in l4[mt][2*hh]; the four lanes of a row are added where the row sum is
# needed (renormalisation -- rare path -- and the final normalisation).  The sum is that of the bf16-rounded P, as in the kit.
# Renormalisation trigger: a lane's partial above 2^-46 (then so is the row sum, and the row is rescaled); window [2^-84, 2^-46].
import os
p = os.path.join(NATIVE, "triattn_sm80.cuh")
s = open(p).read()

def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:70])
    s = s.replace(old, new)

SUMS = ("    f.l4[mt][0] += (bf_lo(pa[mt][0]) + bf_hi(pa[mt][0])) + (bf_lo(pa[mt][2]) + bf_hi(pa[mt][2]));\n"
        "    f.l4[mt][2] += (bf_lo(pa[mt][1]) + bf_hi(pa[mt][1])) + (bf_lo(pa[mt][3]) + bf_hi(pa[mt][3]));\n")

rep("constexpr uint32_t RN_LO = (uint32_t)(127 - SHIFT - 20) << 23, RN_WIDTH = 40u << 23;",
    "constexpr uint32_t RN_LO = (uint32_t)(127 - SHIFT - 20) << 23, RN_WIDTH = 38u << 23, RN_HI = RN_LO + RN_WIDTH;   // row sums inside [2^-84, 2^-46]")
rep("template <typename U> TS_DEVI U opaque(U x)",
    "TS_DEVI float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }             // the two bf16 of a packed word, as fp32 (exact)\n"
    "TS_DEVI float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }\n"
    "TS_DEVI float row4(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }   // sum over the four lanes of a row\n"
    "template <typename U> TS_DEVI U opaque(U x)")
rep("struct FragT { float o[2][T::DN][4]; float l4[2][4]; float m[2][2]; uint32_t qa[2][T::KK][4]; uint32_t seeded; };",
    "struct FragT { float o[2][T::DN][4]; float l4[2][4]; float m[2][2]; uint32_t qa[2][T::KK][4]; uint32_t seeded; uint32_t pa[2][4]; };   // pa: packed P of the pending slice (pipelined form)")

# plain form: pack + ALU sums in place
rep("    mma16816(f.l4[mt], pa[mt], ones);\n", SUMS)

# pipelined form
a = s.index("template <class T, bool DEF>\nTS_DEVI void phaseA(")
b = s.index("// Seeding (PORTING.md 2)")
NEW = r'''// pack_sum: columns 2kl, 2kl+1 of p (exponentials just taken) -> f.pa, the bf16 A fragments of the 16-key slice kl, and their row sums.
template <class T>
TS_DEVI void pack_sum(FragT<T>& f, const CFrag& c, int kl) {
  uint32_t (&pa)[2][4] = f.pa;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    pa[mt][0] = pack_bf16(c[mt][2 * kl][0], c[mt][2 * kl][1]);         pa[mt][1] = pack_bf16(c[mt][2 * kl][2], c[mt][2 * kl][3]);
    pa[mt][2] = pack_bf16(c[mt][2 * kl + 1][0], c[mt][2 * kl + 1][1]); pa[mt][3] = pack_bf16(c[mt][2 * kl + 1][2], c[mt][2 * kl + 1][3]);
SUMS  }
}
// State of a warp in pipelined form at the start of half u: columns 0,1 of c = S(u); f.pa = packed P of keys 16-31 of half u-1 (already in the
// row sums), whose O += P V (V of slot u-1) is pending.
//   phaseA<DEF>: exps of columns 0,1 of u  ||  [DEF: that pending P V (slot sP) + S of columns 2,3 of u (slot sS)];  then pack + row sums of columns 0,1.
//   phaseB:      exps of columns 2,3 of u  ||  [NEXT: S of columns 0,1 of u+1 (slot sN)] + O += P V of keys 0-15 of u;  then pack + row sums of columns 2,3.
//   flush:       the pending P V of u and [NEXT: S of columns 2,3 of u+1]: back to the plain form (S(u+1) complete).
template <class T, bool DEF>
TS_DEVI void phaseA(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sP, uint32_t sS, float c1, const uint32_t* ones, int t) {
  constexpr unsigned ALL = (1u << T::RW) - 1u;
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 0, c1);
    if (DEF) pv_slice<T>(f[w], L, sP, 1, f[w].pa, w);
  }
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 1, c1);
    if (DEF) s_column<T, false>(c, f, L, sS, T::RW == 1 ? 2 : 2 + w, ALL, nullptr, t);   // RW=2: column 2 next to row 0's exps, column 3 next to row 1's
  }
  if (DEF && T::RW == 1) s_column<T, false>(c, f, L, sS, 3, ALL, nullptr, t);
#pragma unroll
  for (int w = 0; w < T::RW; ++w) pack_sum<T>(f[w], c[w], 0);
}
template <class T, bool NEXT>
TS_DEVI void phaseB(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sS, uint32_t sN, float c1, const uint32_t* ones, int t) {
  constexpr unsigned ALL = (1u << T::RW) - 1u;
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 2, c1);
    if (NEXT) s_column<T, false>(c, f, L, sN, T::RW == 1 ? 0 : w, ALL, nullptr, t);
  }
  if (NEXT && T::RW == 1) s_column<T, false>(c, f, L, sN, 1, ALL, nullptr, t);
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    exp_column<T>(c[w], f[w], 3, c1);
    pv_slice<T>(f[w], L, sS, 0, f[w].pa, w);
  }
#pragma unroll
  for (int w = 0; w < T::RW; ++w) pack_sum<T>(f[w], c[w], 1);
}
template <class T, bool NEXT>
TS_DEVI void flush(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sS, uint32_t sN, const uint32_t* ones, int t) {
  constexpr unsigned ALL = (1u << T::RW) - 1u;
#pragma unroll
  for (int w = 0; w < T::RW; ++w) {
    pv_slice<T>(f[w], L, sS, 1, f[w].pa, w);
    if (NEXT) s_column<T, false>(c, f, L, sN, T::RW == 1 ? 2 : 2 + w, ALL, nullptr, t);
  }
  if (NEXT && T::RW == 1) s_column<T, false>(c, f, L, sN, 3, ALL, nullptr, t);
}

'''.replace("SUMS", SUMS)
s = s[:a] + NEW + s[b:]

# renormalise: decide on the row sum; pending values are the packed words now
rep("      const float l = f.l4[mt][2 * hh];\n      if (l > 0.f && (__float_as_uint(l) - RN_LO) > RN_WIDTH) {",
    "      const float l = row4(f.l4[mt][2 * hh]);\n      if (l > 0.f && (__float_as_uint(l) - RN_LO) > RN_WIDTH) {")
rep("        f.l4[mt][2 * hh] *= corr; f.l4[mt][2 * hh + 1] *= corr;\n#pragma unroll\n        for (int dn = 0; dn < T::DN; ++dn) { f.o[mt][dn][2 * hh] *= corr; f.o[mt][dn][2 * hh + 1] *= corr; }\n"
    "        if (pend) { c[mt][2][2 * hh] *= corr; c[mt][2][2 * hh + 1] *= corr; c[mt][3][2 * hh] *= corr; c[mt][3][2 * hh + 1] *= corr; }",
    "        f.l4[mt][2 * hh] *= corr;\n#pragma unroll\n        for (int dn = 0; dn < T::DN; ++dn) { f.o[mt][dn][2 * hh] *= corr; f.o[mt][dn][2 * hh + 1] *= corr; }\n"
    "        if (pend) {                                                // the packed pending slice (exact: a power of two)\n"
    "          f.pa[mt][hh] = pack_bf16(bf_lo(f.pa[mt][hh]) * corr, bf_hi(f.pa[mt][hh]) * corr);\n"
    "          f.pa[mt][2 + hh] = pack_bf16(bf_lo(f.pa[mt][2 + hh]) * corr, bf_hi(f.pa[mt][2 + hh]) * corr);\n"
    "        }")
rep("          f.l4[mt][2 * hh] *= corr; f.l4[mt][2 * hh + 1] *= corr;\n", "          f.l4[mt][2 * hh] *= corr;\n")
rep("          for (int hh = 0; hh < 2; ++hh) rn |= (__float_as_uint(f[w].l4[mt][2 * hh]) - RN_LO) > RN_WIDTH;",
    "          for (int hh = 0; hh < 2; ++hh) rn |= __float_as_uint(f[w].l4[mt][2 * hh]) > RN_HI;      // a lane's partial sum above the window: so is the row sum")
rep("        const float l = f[w].l4[mt][2 * hh];\n        const float inv = l > 0.f ? 1.f / l : 0.f;",
    "        const float l = row4(f[w].l4[mt][2 * hh]);\n        const float inv = l > 0.f ? 1.f / l : 0.f;")
open(p, "w").write(s)

