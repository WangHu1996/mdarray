#pragma once

#include <cmath>
#include <cstddef>

#if defined(__AVX512F__) || (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER)))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace md::detail::native_math {
#if defined(__AVX512F__)
using V = __m512d;
inline constexpr size_t width = 8;
inline V load(const double* x) { return _mm512_loadu_pd(x); }
inline void store(double* x, V a) { _mm512_storeu_pd(x, a); }
inline V splat(double x) { return _mm512_set1_pd(x); }
inline V mul(V a, V b) { return _mm512_mul_pd(a, b); }
inline V madd(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }
inline V sub(V a, V b) { return _mm512_sub_pd(a, b); }
inline bool within(V x, double limit) { return _mm512_cmp_pd_mask(_mm512_abs_pd(x), splat(limit), _CMP_LE_OQ) == 0xff; }
inline V preserve_zero(V x, V r) { return _mm512_mask_mov_pd(r, _mm512_cmp_pd_mask(x, splat(0), _CMP_EQ_OQ), x); }
inline V scale(V biased) {
  return _mm512_castsi512_pd(
      _mm512_slli_epi64(_mm512_add_epi64(_mm512_castpd_si512(biased), _mm512_set1_epi64(1023)), 52));
}
inline void quadrant(V biased, V s, V c, double* sine, double* cosine) {
  auto q = _mm512_castpd_si512(biased);
  auto odd = _mm512_test_epi64_mask(q, _mm512_set1_epi64(1));
  auto sign = _mm512_test_epi64_mask(q, _mm512_set1_epi64(2));
  auto sign_bit = _mm512_castpd_si512(splat(-0.0));
  auto a = _mm512_castpd_si512(_mm512_mask_blend_pd(odd, s, c));
  auto b = _mm512_castpd_si512(_mm512_mask_blend_pd(odd, c, s));
  store(sine, _mm512_castsi512_pd(_mm512_mask_xor_epi64(a, sign, a, sign_bit)));
  store(cosine, _mm512_castsi512_pd(_mm512_mask_xor_epi64(b, sign ^ odd, b, sign_bit)));
}
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
using V = __m256d;
inline constexpr size_t width = 4;
inline V load(const double* x) { return _mm256_loadu_pd(x); }
inline void store(double* x, V a) { _mm256_storeu_pd(x, a); }
inline V splat(double x) { return _mm256_set1_pd(x); }
inline V mul(V a, V b) { return _mm256_mul_pd(a, b); }
inline V madd(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
inline V sub(V a, V b) { return _mm256_sub_pd(a, b); }
inline bool within(V x, double limit) {
  auto a = _mm256_andnot_pd(splat(-0.0), x);
  return _mm256_movemask_pd(_mm256_cmp_pd(a, splat(limit), _CMP_LE_OQ)) == 15;
}
inline V preserve_zero(V x, V r) { return _mm256_blendv_pd(r, x, _mm256_cmp_pd(x, splat(0), _CMP_EQ_OQ)); }
inline V scale(V biased) {
  return _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_add_epi64(_mm256_castpd_si256(biased), _mm256_set1_epi64x(1023)), 52));
}
inline void quadrant(V biased, V s, V c, double* sine, double* cosine) {
  auto q = _mm256_castpd_si256(biased);
  auto odd = _mm256_castsi256_pd(_mm256_slli_epi64(q, 63));
  auto sign = _mm256_castsi256_pd(_mm256_slli_epi64(q, 62));
  sign = _mm256_and_pd(sign, splat(-0.0));
  store(sine, _mm256_xor_pd(_mm256_blendv_pd(s, c, odd), sign));
  store(cosine, _mm256_xor_pd(_mm256_blendv_pd(c, s, odd), _mm256_xor_pd(sign, odd)));
}
#elif defined(__aarch64__)
using V = float64x2_t;
inline constexpr size_t width = 2;
inline V load(const double* x) { return vld1q_f64(x); }
inline void store(double* x, V a) { vst1q_f64(x, a); }
inline V splat(double x) { return vdupq_n_f64(x); }
inline V mul(V a, V b) { return vmulq_f64(a, b); }
inline V madd(V a, V b, V c) { return vfmaq_f64(c, a, b); }
inline V sub(V a, V b) { return vsubq_f64(a, b); }
inline bool within(V x, double limit) {
  return vminvq_u32(vreinterpretq_u32_u64(vcleq_f64(vabsq_f64(x), splat(limit)))) == 0xffffffffu;
}
inline V preserve_zero(V x, V r) { return vbslq_f64(vceqq_f64(x, splat(0)), x, r); }
inline V scale(V biased) {
  return vreinterpretq_f64_u64(vshlq_n_u64(vaddq_u64(vreinterpretq_u64_f64(biased), vdupq_n_u64(1023)), 52));
}
inline void quadrant(V biased, V s, V c, double* sine, double* cosine) {
  auto q = vreinterpretq_u64_f64(biased);
  auto odd = vshlq_n_u64(q, 63);
  auto mask = vceqq_u64(odd, vdupq_n_u64(0));
  auto sign = vshlq_n_u64(vshrq_n_u64(vshlq_n_u64(q, 62), 63), 63);
  auto a = vreinterpretq_u64_f64(vbslq_f64(mask, s, c));
  auto b = vreinterpretq_u64_f64(vbslq_f64(mask, c, s));
  store(sine, vreinterpretq_f64_u64(veorq_u64(a, sign)));
  store(cosine, vreinterpretq_f64_u64(veorq_u64(b, veorq_u64(sign, odd))));
}
#endif

#if defined(__AVX512F__) || (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || defined(__aarch64__)
// Round to nearest integer in binary64. The biased value retains its low
// integer bits for quadrant selection and construction of normal powers of 2.
inline constexpr double bias = 0x1.8p52;

template <bool Fast>
inline bool trig_pack(const double* x, double* sine, double* cosine) {
  const V a = load(x);
  if (!within(a, 0x1p18)) return false;
  const V b = madd(a, splat(0x1.45f306dc9c883p-1), splat(bias));
  const V n = sub(b, splat(bias));
  // Split pi/2 into three parts to retain precision near its multiples.
  V r = madd(n, splat(-0x1.921fb54442d18p0), a);
  r = madd(n, splat(-0x1.1a62633145c07p-54), r);
  r = preserve_zero(a, madd(n, splat(0x1.f1976b7ed8fbcp-110), r));
  const V z = mul(r, r);
  V s = splat(1.0 / 6227020800.0), c = splat(1.0 / 479001600.0);
  if constexpr (!Fast) {
    s = madd(z, splat(1.0 / 355687428096000.0), splat(-1.0 / 1307674368000.0));
    c = madd(z, splat(1.0 / 20922789888000.0), splat(-1.0 / 87178291200.0));
    s = madd(z, s, splat(1.0 / 6227020800.0));
    c = madd(z, c, splat(1.0 / 479001600.0));
  }
  s = madd(z, s, splat(-1.0 / 39916800.0));
  c = madd(z, c, splat(-1.0 / 3628800.0));
  s = madd(z, s, splat(1.0 / 362880.0));
  c = madd(z, c, splat(1.0 / 40320.0));
  s = madd(z, s, splat(-1.0 / 5040.0));
  c = madd(z, c, splat(-1.0 / 720.0));
  s = madd(z, s, splat(1.0 / 120.0));
  c = madd(z, c, splat(1.0 / 24.0));
  s = madd(z, s, splat(-1.0 / 6.0));
  c = madd(z, c, splat(-0.5));
  quadrant(b, mul(r, madd(z, s, splat(1))), madd(z, c, splat(1)), sine, cosine);
  return true;
}

template <bool Fast>
inline bool exp_pack(const double* x, double* out) {
  const V a = load(x);
  if (!within(a, 700.0)) return false;
  const V b = madd(a, splat(0x1.71547652b82fep0), splat(bias));
  const V n = sub(b, splat(bias));
  V r = madd(n, splat(-0x1.62e42fefa39efp-1), a);
  r = madd(n, splat(-0x1.abc9e3b39803fp-56), r);
  const V z = mul(r, r);
  V even = splat(1.0 / 3628800.0), odd = splat(1.0 / 362880.0);
  if constexpr (!Fast) {
    even = madd(z, splat(1.0 / 87178291200.0), splat(1.0 / 479001600.0));
    odd = madd(z, splat(1.0 / 6227020800.0), splat(1.0 / 39916800.0));
    even = madd(z, even, splat(1.0 / 3628800.0));
    odd = madd(z, odd, splat(1.0 / 362880.0));
  }
  even = madd(z, even, splat(1.0 / 40320.0));
  odd = madd(z, odd, splat(1.0 / 5040.0));
  even = madd(z, even, splat(1.0 / 720.0));
  odd = madd(z, odd, splat(1.0 / 120.0));
  even = madd(z, even, splat(1.0 / 24.0));
  odd = madd(z, odd, splat(1.0 / 6.0));
  even = madd(z, even, splat(0.5));
  odd = madd(z, odd, splat(1));
  store(out, mul(scale(b), madd(r, odd, madd(z, even, splat(1)))));
  return true;
}
#else
inline constexpr size_t width = 1;
template <bool>
inline bool trig_pack(const double*, double*, double*) {
  return false;
}
template <bool>
inline bool exp_pack(const double*, double*) {
  return false;
}
#endif
}  // namespace md::detail::native_math
