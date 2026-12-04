# p3_refill_in_phase.py (applied by tools/build_triattn_variant.py after p1 and p2, same globals): the ring refill of the pipelined form issued
# INSIDE phaseB, after its first tensor group, instead of right after the barrier.  After the barrier every warp of the CTA starts at the same
# instruction; the refill is ~80 non-tensor instructions per warp (addresses + cp.async), and with the two warps of an SM sub-partition both in it the
# tensor pipe idles.  With the loads of the first S column of the next half ahead of the cp.async instructions, its mma are ready from the barrier on
# and the refill is scheduled under them.  -DTSI_AT=1: S column first, then the refill, then the exponentials (the order compute capability 12.0 uses).
import os
p = os.path.join(NATIVE, "triattn_sm80.cuh")
s = open(p).read()

rep("template <class T, bool NEXT>\n"
    "TS_DEVI void phaseB(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sS, uint32_t sN, float c1, const uint32_t* ones, int t) {\n"
    "  constexpr unsigned ALL = (1u << T::RW) - 1u;\n"
    "#pragma unroll\n"
    "  for (int w = 0; w < T::RW; ++w) {\n"
    "    exp_column<T>(c[w], f[w], 2, c1);\n"
    "    if (NEXT) s_column<T, false>(c, f, L, sN, T::RW == 1 ? 0 : w, ALL, nullptr, t);\n"
    "  }\n",
    "#ifndef TSI_AT\n#define TSI_AT 0\n#endif\n#ifndef TSI_DEP\n#define TSI_DEP 0\n#endif\n"
    "template <class T, bool NEXT, class F>\n"
    "TS_DEVI void phaseB(CFrag* c, FragT<T>* f, const Lanes& L, uint32_t sS, uint32_t sN, float c1, const uint32_t* ones, int t, F&& mid) {\n"
    "  constexpr unsigned ALL = (1u << T::RW) - 1u;\n"
    "#pragma unroll\n"
    "  for (int w = 0; w < T::RW; ++w) {\n"
    "    if (TSI_AT == 1 && w == 0) {\n"
    "      if (NEXT) s_column<T, false>(c, f, L, sN, 0, ALL, nullptr, t);\n"
    "      mid();\n"
    "      exp_column<T>(c[w], f[w], 2, c1);\n"
    "      continue;\n"
    "    }\n"
    "    exp_column<T>(c[w], f[w], 2, c1);\n"
    "    if (NEXT) s_column<T, false>(c, f, L, sN, T::RW == 1 ? 0 : w, ALL, nullptr, t);\n"
    "    if (w == 0) mid();                                         // the ring refill (cta_tile): after the first tensor group's loads\n"
    "  }\n")
rep("    issue(u + T::LEAD + 1);\n",
    "    if (!(pipe || fast)) issue(u + T::LEAD + 1);                 // (pipelined form: issued inside phaseB)\n")
rep("      phaseB<T, !LAST>(cb, f, L, sS, sN, c1, ones, t);\n",
    "      phaseB<T, !LAST>(cb, f, L, sS, sN, c1, ones, t, [&] {\n"
    "#if TSI_DEP\n"
    "        // a runtime zero the compilers cannot fold, taken from the first S column: the refill's instructions cannot be scheduled ahead of that mma\n"
    "        const long long dep = (long long)(__float_as_uint(cb[0][0][0][0]) & zmask);\n"
    "        ld.bsrc += dep; ld.ksrc += dep; ld.vsrc += dep;\n"
    "#endif\n"
    "        issue(u + T::LEAD + 1); });\n")
rep("  auto issue = [&](int u) {",
    "  const uint32_t zmask = opaque((uint32_t)(p.S64 & 63));           // 0 (S64 is a multiple of 64), unknown to the compiler\n  auto issue = [&](int u) {")
open(p, "w").write(s)

