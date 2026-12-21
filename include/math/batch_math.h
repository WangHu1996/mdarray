#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <mdspan>
#include <stdexcept>
#include "../simd/native_math.h"
#ifdef MDARRAY_USE_MKL
#include <mkl_vml.h>
#endif

namespace md {
enum class math_backend {
  native,
  scalar,
#ifdef MDARRAY_USE_MKL
  mkl,
#endif
};
enum class accuracy { high, fast };

namespace detail {
template <class C>
concept batch_input = requires(const C& c) {
  { c.data() } -> std::convertible_to<const double*>;
  { c.size() } -> std::convertible_to<size_t>;
} && (!requires { typename C::layout_type; } || !std::same_as<typename C::layout_type, std::layout_stride>);

template <class C>
concept batch_output = batch_input<C> && requires(C& c) {
  { c.data() } -> std::convertible_to<double*>;
};

inline bool overlap(const double* a, const double* b, size_t n) {
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  return (x > y ? x - y : y - x) < n * sizeof(double);
}

template <bool Trig, math_backend Backend, accuracy Accuracy>
inline void batch_eval(const double* input, double* out, double* cosine, size_t n) {
  if (!n) return;
  constexpr bool fast = Accuracy == accuracy::fast;
#ifdef MDARRAY_USE_MKL
  if constexpr (Backend == math_backend::mkl) {
    constexpr auto mode = (fast ? VML_LA : VML_HA) | VML_ERRMODE_IGNORE;
    while (n) {
      const auto count = static_cast<MKL_INT>((std::min)(n, size_t((std::numeric_limits<MKL_INT>::max)())));
      if constexpr (Trig) {
        vmdSinCos(count, input, out, cosine, mode);
        cosine += count;
      } else {
        vmdExp(count, input, out, mode);
      }
      input += count;
      out += count;
      n -= count;
    }
    return;
  }
#endif
  size_t i = 0;
  while (i < n) {
    if constexpr (Backend == math_backend::native && native_math::width > 1) {
      if (n - i >= native_math::width) {
        bool ok;
        if constexpr (Trig)
          ok = native_math::trig_pack<fast>(input + i, out + i, cosine + i);
        else
          ok = native_math::exp_pack<fast>(input + i, out + i);
        if (ok) {
          i += native_math::width;
          continue;
        }
      }
    }
    const double x = input[i];
    if constexpr (Trig) {
      out[i] = std::sin(x);
      cosine[i] = std::cos(x);
    } else {
      out[i] = std::exp(x);
    }
    ++i;
  }
}
}  // namespace detail

// Eager contiguous operations. Inputs and outputs are traversed in storage order.
template <math_backend Backend = math_backend::native, accuracy Accuracy = accuracy::high, detail::batch_input X,
          detail::batch_output S, detail::batch_output C>
void sincos(const X& x, S& sine, C& cosine) {
  const size_t n = x.size();
  if (sine.size() != n || cosine.size() != n) throw std::invalid_argument("sincos size mismatch");
  if (detail::overlap(x.data(), sine.data(), n) || detail::overlap(x.data(), cosine.data(), n) ||
      detail::overlap(sine.data(), cosine.data(), n))
    throw std::invalid_argument("sincos overlapping buffers");
  detail::batch_eval<true, Backend, Accuracy>(x.data(), sine.data(), cosine.data(), n);
}

template <math_backend Backend = math_backend::native, accuracy Accuracy = accuracy::high, detail::batch_input X,
          detail::batch_output Y>
void exp(const X& x, Y& y) {
  if (x.size() != y.size()) throw std::invalid_argument("exp size mismatch");
  if (x.data() != y.data() && detail::overlap(x.data(), y.data(), x.size()))
    throw std::invalid_argument("exp partially overlapping buffers");
  detail::batch_eval<false, Backend, Accuracy>(x.data(), y.data(), nullptr, x.size());
}
}  // namespace md
