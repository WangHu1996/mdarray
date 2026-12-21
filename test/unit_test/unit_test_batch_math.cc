#include "include_md_all.h"
#include <source_location>
#include <cstdio>
#include <random>
#include <span>
#include <stdexcept>

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
  if (!ok) std::fprintf(stderr, "failed line %u\n", loc.line());
  if (!ok) throw std::runtime_error("batch math test failed");
}
template <class F>
void invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  check(false);
}

template <md::math_backend B, md::accuracy Mode>
void accuracy_test() {
  std::mt19937_64 gen(42);
  std::vector<double> phase, depth;
  for (int i = 0; i < 100003; ++i) {
    double x = std::uniform_real_distribution<double>(-262144, 262144)(gen);
    if (i % 3 == 0) x = std::round(x / 2) * (std::acos(-1.) / 2);
    phase.push_back(x);
    depth.push_back(std::uniform_real_distribution<double>(-700, 700)(gen));
  }
  std::vector<double> s(phase.size()), c(s.size()), e(s.size());
  md::sincos<B, Mode>(phase, s, c);
  md::exp<B, Mode>(depth, e);
  double trig_error = 0, exp_error = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const double ref = std::exp(depth[i]);
    check(std::isfinite(s[i]) && std::isfinite(c[i]) && std::isfinite(e[i]));
    trig_error = (std::max)({trig_error, std::abs(s[i] - std::sin(phase[i])), std::abs(c[i] - std::cos(phase[i]))});
    exp_error = (std::max)(exp_error, std::abs((e[i] - ref) / ref));
  }
  std::printf("backend=%d accuracy=%d max trig abs %.3g exp rel %.3g\n", int(B), int(Mode), trig_error, exp_error);
  const double tol = Mode == md::accuracy::high ? 1e-15 : 2e-12;
  check(trig_error <= tol && exp_error <= tol);
}

template <class T>
void fused_test(size_t n) {
  md::vector<T, 1> a(n), b(n), c(n), out(n);
  T sum = 0;
  for (size_t i = 0; i < n; ++i) {
    a(i) = 1 + T(i) / 17;
    b(i) = 1 - T(i) / 19;
    c(i) = -1;
    sum += std::fma(a(i), b(i), c(i));
  }
  auto transform = [](auto x, auto y, auto z) {
    auto u = x * y;
    return std::array{u, z * u, x / z, y - z, z + x, x * u};
  };
  const auto fused = md::transform_sum(transform, a, b, c);
  const auto ordered = md::transform_sum<md::reduction_order::ordered>(transform, a, b, c);
  std::array<T, 6> reference{};
  for (size_t i = 0; i < n; ++i) {
    auto row = transform(a(i), b(i), c(i));
    for (size_t j = 0; j < row.size(); ++j) reference[j] += row[j];
  }
  for (size_t j = 0; j < ordered.size(); ++j) {
    check(ordered[j] == reference[j]);
    check(std::abs(fused[j] - reference[j]) < 1e-4);
  }
  auto f = md::fma(a, b, c);
  out = f;
  for (size_t i = 0; i < n; ++i) check(out(i) == std::fma(a(i), b(i), c(i)));
  out = md::fmsub(a, b, 1.);
  for (size_t i = 0; i < n; ++i) check(out(i) == std::fma(a(i), b(i), T(-1)));
  check(md::sum<md::reduction_order::ordered>(f) == sum);
  auto totals = md::multi_sum(f, a * b, md::fmsub(a, b, 1), a, b, md::fma(a, 2., c) + b);
  check(std::abs(totals[0] - sum) < 1e-4 && totals[2] == totals[0]);
  check(totals[1] == md::sum(a * b) && totals[3] == md::sum(a) && totals[4] == md::sum(b));
  check(totals[5] == md::sum(md::fma(a, 2., c) + b));
}
}  // namespace

int main() try {
  using enum md::math_backend;
  accuracy_test<native, md::accuracy::high>();
  accuracy_test<native, md::accuracy::fast>();
#ifdef MDARRAY_USE_MKL
  accuracy_test<mkl, md::accuracy::high>();
  accuracy_test<mkl, md::accuracy::fast>();
#endif
  for (size_t n = 1; n <= 33; ++n) {
    fused_test<float>(n);
    fused_test<double>(n);
    md::vector<double, 1> x(n), s(n), c(n);
    for (size_t i = 0; i < n; ++i) x(i) = 0.3 * i;
    md::sincos(x, s, c);
    md::exp(x, x);
    for (size_t i = 0; i < n; ++i) {
      check(std::abs(s(i) - std::sin(0.3 * i)) < 1e-15 && std::abs(c(i) - std::cos(0.3 * i)) < 1e-15);
      check(std::abs(x(i) / std::exp(0.3 * i) - 1) < 1e-15);
    }
  }
  std::vector<double> x{-0., 0., -0., 0., -750., -710., 710., 1e30, INFINITY, -INFINITY, NAN};
  std::vector<double> s(x.size()), c(x.size()), e(x.size());
  md::sincos(x, s, c);
  md::exp(x, e);
  check(std::signbit(s[0]) && !std::signbit(s[1]));
  for (size_t i = 4; i < x.size(); ++i) {
    check(std::isnan(s[i]) ? !std::isfinite(x[i]) : std::abs(s[i] - std::sin(x[i])) < 1e-15);
    check(std::isnan(e[i]) ? std::isnan(x[i]) : e[i] == std::exp(x[i]));
  }
  md::vector<double, 1> cancellation(17);
  for (size_t j = 0; j < 17; ++j) cancellation(j) = j == 0 ? 1e17 : j == 16 ? -1e17 : 1.;
  check(md::sum<md::reduction_order::ordered>(cancellation) == 0);
  check(md::multi_sum<md::reduction_order::ordered>(cancellation, cancellation)[1] == 0);
  std::array<double, 16> zero{}, sine{}, cosine{};
  zero.fill(-0.0);
  md::sincos(zero, sine, cosine);
  for (double z : sine) check(std::signbit(z));
  std::span<double> empty;
  md::sincos(empty, empty, empty);
  md::exp(empty, empty);
  auto a = std::span(x).first(5), b = std::span(x).subspan(1, 5);
  invalid([&] { md::sincos(x, s, s); });
  invalid([&] { md::exp(a, b); });
  auto pair = [](auto x, auto y) { return std::array{x + y, x - y}; };
  check(md::transform_sum(pair, empty, empty) == std::array<double, 2>{});
  invalid([&] { md::transform_sum(pair, a, x); });
  invalid([&] { md::exp(a, x); });
  md::vector<double, 1> u(2), v(3);
  invalid([&] { md::multi_sum(u, v); });
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
