#pragma once

#include <tuple>
#include "math_function.h"

namespace md {
enum class reduction_order { ordered, simd };

namespace detail {
template <class T, bool Minus>
inline typename simd<T>::type fused_pack(typename simd<T>::type a, typename simd<T>::type b, typename simd<T>::type c) {
#if defined(__AVX512F__)
  if constexpr (std::same_as<T, double>)
    return Minus ? _mm512_fmsub_pd(a, b, c) : _mm512_fmadd_pd(a, b, c);
  else
    return Minus ? _mm512_fmsub_ps(a, b, c) : _mm512_fmadd_ps(a, b, c);
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
  if constexpr (std::same_as<T, double>)
    return Minus ? _mm256_fmsub_pd(a, b, c) : _mm256_fmadd_pd(a, b, c);
  else
    return Minus ? _mm256_fmsub_ps(a, b, c) : _mm256_fmadd_ps(a, b, c);
#elif defined(__aarch64__)
  if constexpr (std::same_as<T, double>)
    return vfmaq_f64(Minus ? vnegq_f64(c) : c, a, b);
  else
    return vfmaq_f32(Minus ? vnegq_f32(c) : c, a, b);
#else
  using S = simd<T>;
  T x[S::pack_size], y[S::pack_size], z[S::pack_size];
  S::storeu(x, a);
  S::storeu(y, b);
  S::storeu(z, c);
  for (size_t i = 0; i < S::pack_size; ++i) z[i] = std::fma(x[i], y[i], Minus ? -z[i] : z[i]);
  return S::loadu(z);
#endif
}

template <typename T, class A, class B, class C, bool Minus>
class fused_expr : public base_expr<fused_expr<T, A, B, C, Minus>, T> {
  AutoType<A> a_;
  AutoType<B> b_;
  AutoType<C> c_;

  template <class X>
  static T scalar(const X& x, size_t i) {
    if constexpr (X::rank_ == 0)
      return x[i];
    else
      return reduction_value(x, i);
  }

 public:
  using value_type = T;
  using layout_type = typename A::layout_type;
  static constexpr size_t rank_ = A::rank_;
  fused_expr(const A& a, const B& b, const C& c) : a_(a), b_(b), c_(c) {
    if constexpr (!std::is_arithmetic_v<B>) debug_check_same_shape(a, b);
    if constexpr (!std::is_arithmetic_v<C>) debug_check_same_shape(a, c);
  }
  size_t size() const { return a_.size(); }
  size_t used_size() const { return get_aligned_size<T>(size()); }
  auto extents() const { return a_.extents(); }
  template <typename U>
  typename simd<U>::type load_simd(size_t i) const {
    return fused_pack<U, Minus>(load_operand_simd<U>(a_, i), load_operand_simd<U>(b_, i), load_operand_simd<U>(c_, i));
  }
  template <typename U>
  typename simd<U>::type load_simd_mask(size_t i) const {
    return load_simd<U>(i);
  }
  T operator[](size_t i) const {
    const T c = scalar(c_, i);
    return std::fma(scalar(a_, i), scalar(b_, i), Minus ? -c : c);
  }
  template <typename Dest>
  bool requires_temporary(const Dest& dest) const {
    return a_.requires_temporary(dest) || b_.requires_temporary(dest) || c_.requires_temporary(dest);
  }
};

template <typename T, class A, class B, class C, bool Minus>
struct is_expression_node<fused_expr<T, A, B, C, Minus>> : std::true_type {};

template <class X, class T>
concept fused_operand = std::is_arithmetic_v<X> || std::same_as<typename X::value_type, T>;

template <typename T, class X>
decltype(auto) fused_input(const X& x) {
  if constexpr (std::is_arithmetic_v<X>)
    return static_cast<T>(x);
  else
    return (x);
}

template <bool Minus, class A, class T, class B, class C>
auto make_fused(const base_expr<A, T>& a, const B& b, const C& c) {
  using Y = std::conditional_t<std::is_arithmetic_v<B>, T, B>;
  using Z = std::conditional_t<std::is_arithmetic_v<C>, T, C>;
  return fused_expr<T, A, Y, Z, Minus>(a.derived(), fused_input<T>(b), fused_input<T>(c));
}
}  // namespace detail

template <class A, class T, detail::fused_operand<T> B, detail::fused_operand<T> C>
  requires(std::same_as<T, float> || std::same_as<T, double>)
auto fma(const base_expr<A, T>& a, const B& b, const C& c) {
  return detail::make_fused<false>(a, b, c);
}

template <class A, class T, detail::fused_operand<T> B, detail::fused_operand<T> C>
  requires(std::same_as<T, float> || std::same_as<T, double>)
auto fmsub(const base_expr<A, T>& a, const B& b, const C& c) {
  return detail::make_fused<true>(a, b, c);
}

// All accumulators advance together. Expressions stay lazy, including the
// scalar tail, so no full-length output arrays are needed.
template <reduction_order Order = reduction_order::simd, class A, class... Rest>
  requires(std::floating_point<typename A::value_type> &&
           (std::same_as<typename A::value_type, typename Rest::value_type> && ...))
auto multi_sum(const A& first, const Rest&... rest) {
  using T = typename A::value_type;
  constexpr size_t count = 1 + sizeof...(Rest);
  const size_t n = first.size();
  if (((rest.size() != n) || ...)) throw std::invalid_argument("multi_sum size mismatch");
  std::array<T, count> result{};
  size_t i = 0;
  auto reduce = [&]<size_t... I, class... E>(std::index_sequence<I...>, const E&... e) {
    if constexpr (Order == reduction_order::simd && detail::simd_reducible_v<T> &&
                  (detail::reduction_pack_access_v<E> && ...)) {
      using S = simd<T>;
      typename S::type accum[count];
      ((accum[I] = S::set1(0)), ...);
      for (; i + S::pack_size <= n; i += S::pack_size) ((accum[I] = S::add(accum[I], e.template load_simd<T>(i))), ...);
      for (size_t j = 0; j < count; ++j) {
        alignas(S::alignment) T lanes[S::pack_size];
        S::store(lanes, accum[j]);
        for (T x : lanes) result[j] += x;
      }
    }
    for (; i < n; ++i) ((result[I] += detail::reduction_value(e, i)), ...);
  };
  reduce(std::make_index_sequence<count>{}, first, rest...);
  return result;
}

namespace detail {
// A register value passed to the transform. The scalar tail uses the same
// callable with T, so both paths share the user's arithmetic.
template <class T>
struct sum_pack {
  using S = simd<T>;
  typename S::type value;
  friend sum_pack operator+(sum_pack a, sum_pack b) { return {S::add(a.value, b.value)}; }
  friend sum_pack operator-(sum_pack a, sum_pack b) { return {S::sub(a.value, b.value)}; }
  friend sum_pack operator*(sum_pack a, sum_pack b) { return {S::mul(a.value, b.value)}; }
  friend sum_pack operator/(sum_pack a, sum_pack b) { return {S::div(a.value, b.value)}; }
};

template <class C>
concept sum_input = requires(const C& input) {
  { input.data() } -> std::convertible_to<const typename C::value_type*>;
  { input.size() } -> std::convertible_to<size_t>;
} && (!requires { typename C::layout_type; } || !std::same_as<typename C::layout_type, std::layout_stride>);
}  // namespace detail

// For common subexpressions across multiple outputs, load each contiguous
// input once and return std::array{...} from a generic arithmetic lambda.
template <reduction_order Order = reduction_order::simd, class F, detail::sum_input A, detail::sum_input... Rest>
  requires((std::same_as<typename A::value_type, float> || std::same_as<typename A::value_type, double>) &&
           (std::same_as<typename A::value_type, typename Rest::value_type> && ...))
auto transform_sum(F transform, const A& first, const Rest&... rest) {
  using T = typename A::value_type;
  using Result = std::invoke_result_t<F&, T, typename Rest::value_type...>;
  constexpr size_t count = std::tuple_size_v<Result>;
  static_assert(std::same_as<Result, std::array<T, count>>);
  const size_t n = first.size();
  if (((rest.size() != n) || ...)) throw std::invalid_argument("transform_sum size mismatch");
  auto reduce = [&](const auto*... data) {
    Result result{};
    size_t i = 0;
    if constexpr (Order == reduction_order::simd) {
      using S = simd<T>;
      using Pack = detail::sum_pack<T>;
      std::array<Pack, count> accum{};
      for (; i + S::pack_size <= n; i += S::pack_size) {
        const auto values = transform(Pack{S::loadu(data + i)}...);
        static_assert(std::same_as<decltype(values), const std::array<Pack, count>>);
        for (size_t j = 0; j < count; ++j) accum[j] = accum[j] + values[j];
      }
      for (size_t j = 0; j < count; ++j) {
        alignas(S::alignment) T lanes[S::pack_size];
        S::store(lanes, accum[j].value);
        for (T x : lanes) result[j] += x;
      }
    }
    for (; i < n; ++i) {
      const auto values = transform(data[i]...);
      for (size_t j = 0; j < count; ++j) result[j] += values[j];
    }
    return result;
  };
  return reduce(first.data(), rest.data()...);
}

template <reduction_order Order, class A>
auto sum(const A& expr) {
  return multi_sum<Order>(expr)[0];
}
}  // namespace md
