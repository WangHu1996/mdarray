#include "include_md_all.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using Vec = md::vector<double, 1>;
volatile double sink;
template <class F>
double measure(size_t n, F run) {
  std::array<double, 7> times;
  const int repeats = int(500000 / n);
  for (double& t : times) {
    auto start = std::chrono::steady_clock::now();
    for (int j = 0; j < repeats; ++j) sink = run(j % n);
    t = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / (n * repeats);
  }
  std::sort(times.begin(), times.end());
  return times[3];
}

template <md::math_backend B>
void bench(size_t n, const char* name) {
  Vec phase(n), depth(n), s(n), c(n), e(n), k(n), a(n), st(n), ct(n);
  Vec dx(n), dy(n), vel(n), acc(n), reflected(n), plus(n), minus(n);
  std::mt19937 gen(123);
  std::uniform_real_distribution<double> random(0.001, 2.5);
  for (size_t i = 0; i < n; ++i) {
    k[i] = random(gen);
    phase[i] = k[i] * 32;
    depth[i] = -k[i] * 13;
    a[i] = random(gen) / n;
    dx[i] = std::cos(k[i]);
    dy[i] = -std::sin(k[i]);
    vel[i] = a[i] * k[i];
    acc[i] = vel[i] * k[i];
    reflected[i] = std::exp(-100 * k[i]);
    st[i] = std::sin(i * 0.1);
    ct[i] = std::cos(i * 0.1);
  }
  auto trig = measure(n, [&](size_t j) {
    md::sincos<B>(phase, s, c);
    return s[j] + c[j];
  });
  auto exponential = measure(n, [&](size_t j) {
    md::exp<B>(depth, e);
    return e[j];
  });
  auto six = [](auto x, auto y, auto v, auto a, auto p, auto m, auto sn, auto cs) {
    auto u = v * p * cs;
    auto h = a * p * sn;
    return std::array{x * u, y * u, v * m * sn, x * h, y * h, a * m * cs};
  };
  auto wave = measure(n, [&](size_t j) {
    for (size_t i = 0; i < n; ++i) phase[i] = k[i] * (32 + j * 0.001);
    md::sincos<B>(phase, s, c);
    double eta = 0;
    for (size_t i = 0; i < n; ++i) {
      double u = c[i], v = s[i];
      c[i] = u * ct[i] + v * st[i];
      s[i] = v * ct[i] - u * st[i];
      eta += a[i] * c[i];
    }
    for (size_t i = 0; i < n; ++i) depth[i] = k[i] * (-13 - eta);
    md::exp<B>(depth, e);
    for (size_t i = 0; i < n; ++i) {
      const double reflection = reflected[i] / e[i];
      plus[i] = e[i] + reflection;
      minus[i] = e[i] - reflection;
    }
    auto values = md::transform_sum(six, dx, dy, vel, acc, plus, minus, s, c);
    return eta + values[0] + values[1] + values[2] + values[3] + values[4] - values[5];
  });
  auto reduce = [&]<int Method>(size_t j) {
    // Vary one input to prevent hoisting the reduction outside the timing loop.
    plus[j] = e[j] + 1e-6 * j;
    auto u = vel * plus * c;
    auto axy = acc * plus * s;
    std::array<double, 6> values;
    if constexpr (Method == 0)
      values = {md::sum(dx * u),   md::sum(dy * u),   md::sum(vel * minus * s),
                md::sum(dx * axy), md::sum(dy * axy), md::sum(acc * minus * c)};
    else if constexpr (Method == 1)
      values = md::multi_sum(dx * u, dy * u, vel * minus * s, dx * axy, dy * axy, acc * minus * c);
    else if constexpr (Method == 2)
      values = md::transform_sum(six, dx, dy, vel, acc, plus, minus, s, c);
    else
      values = md::transform_sum<md::reduction_order::ordered>(six, dx, dy, vel, acc, plus, minus, s, c);
    return values[0] + values[1] + values[2] + values[3] + values[4] - values[5];
  };
  std::printf("%5zu %-8s %8.3f %8.3f %8.3f", n, name, trig, exponential, wave);
  if constexpr (B == md::math_backend::native) {
    const auto separate = measure(n, [&](size_t j) { return reduce.template operator()<0>(j); });
    const auto fused = measure(n, [&](size_t j) { return reduce.template operator()<1>(j); });
    const auto shared = measure(n, [&](size_t j) { return reduce.template operator()<2>(j); });
    const auto ordered = measure(n, [&](size_t j) { return reduce.template operator()<3>(j); });
    std::printf("    reduction: separate %.3f fused %.3f shared %.3f ordered %.3f", separate, fused, shared, ordered);
  }
  std::puts("");
}
}  // namespace

int main() {
  std::printf("Native double lanes: %zu\n", md::detail::native_math::width);
  std::puts("N backend sincos exp wave (median ns/component)");
  for (size_t n : {32, 256, 1024, 2049}) {
    bench<md::math_backend::scalar>(n, "scalar");
    bench<md::math_backend::native>(n, "native");
#ifdef MDARRAY_USE_MKL
    bench<md::math_backend::mkl>(n, "mkl");
#endif
  }
}
