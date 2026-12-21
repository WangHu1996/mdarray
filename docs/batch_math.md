# 批量数学函数与融合归约

面向双精度频谱叠加。默认使用编译目标支持的原生向量指令，无需外部数学库。接口不创建线程，计算中无堆分配。保持整个程序的指令集和后端宏一致，按实际部署 CPU 选择构建配置。

## 批量运算

```cpp
#include "include_md_all.h"

md::vector<double, 1> phase(1024), sn(1024), cs(1024), depth(1024);
// 由调用方填入 phase 和 depth
md::sincos(phase, sn, cs);
md::exp(depth, depth);
md::sincos<md::math_backend::scalar>(phase, sn, cs);
md::exp<md::math_backend::native, md::accuracy::fast>(depth, depth);
#ifdef MDARRAY_USE_MKL
md::sincos<md::math_backend::mkl>(phase, sn, cs);
#endif
```

- `math/batch_math.h` 可单独引入。输入输出是连续的 double 缓冲区，支持 md::vector、md::array、连续 md::span、std::vector、std::span 等。按物理存储顺序计算，元素总数须相同。sincos 三个缓冲区须互不重叠，exp 允许完全原地操作。已有单参数惰性表达式接口不变。
- 默认 high。原生 AVX2+FMA、AVX-512F 和 AArch64 NEON 使用相同的双精度多项式和分段常数。正余弦共用 π/2 约减，指数用 ln(2) 约减和二进制指数缩放。要求 IEEE binary64、舍入到最近偶数、关闭 fast-math。相位绝对值超过 262144、指数自变量绝对值超过 700、非有限数、尾部及不支持的目标可回退标量。fast 使用低阶多项式。MKL 的 high 和 fast 分别选 VML_HA 和 VML_LA。两种后端的 fast 精度不保证相同。
- 以 std 数学函数为参考，100003 个相位和深度样本，包含 π/2 整数倍附近。原生 high 正余弦最大绝对误差 1.11e-16，exp 最大相对误差 3.14e-16。fast 分别为 3.89e-13 和 2.98e-13。这是本机样本结果，不承诺全域正确舍入或跨平台逐位一致。

## 融合运算

```cpp
auto phase_x = md::fmsub(kx, x, ky * y);
auto projected = md::fma(direction, velocity, offset);
auto totals = md::multi_sum(phase_x, projected);
auto ordered = md::sum<md::reduction_order::ordered>(projected);

auto six = [](auto x, auto y, auto v, auto a, auto p, auto m, auto sn, auto cs) {
  auto u = v * p * cs;
  auto h = a * p * sn;
  return std::array{x*u, y*u, v*m*sn, x*h, y*h, a*m*cs};
};
auto [ux, uy, uz, ax, ay, neg_az] =
    md::transform_sum(six, dx, dy, vel, acc, plus, minus, sine, cosine);
```

- fma 和 fmsub 是 float 或 double 惰性表达式。首参数为数组或表达式，其余为同类型表达式或可转换的算术标量。fmsub 计算 a*b-c，硬件不支持时逐元素调用 std::fma。
- multi_sum 同步归约多个等长度表达式。transform_sum 接收等长度同类型的连续 float 或 double 数组，使用无副作用的泛型函数返回 std::array。函数体可用输入之间的加减乘除，显式保存公共中间值。向量和标量尾部均使用同一个函数体。水动力建议优先使用 transform_sum。
- 默认 SIMD 分组累加。显式传入 `md::reduction_order::ordered` 可保持按索引顺序逐元素累加。该选择不改变数学库或 FMA 舍入规则。生产接入时保留湿润判定、下溢保护和物理量符号约定。

## 构建与测试

```sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DBUILD_MD_DEMO=OFF -DBUILD_MD_BENCHMARK=OFF -DBUILD_MD_WAVE_BENCHMARK=ON -DSIMD_OPTION=AVX2
cmake --build build-native --config Release
ctest --test-dir build-native -C Release --output-on-failure
```

选择 AVX512 或 NEON 时相应替换 SIMD_OPTION。可选 MKL 对照使用 `-DMDARRAY_USE_MKL=ON -DMKL_LINK=static -DMKL_INTERFACE=lp64 -DMKL_DIR=<目录>`，目录内应有 MKLConfig.cmake，链接 mdarray::mdarray。开启后仍需在调用处显式选择 mkl。运行 benchmark_wave_math，可设置进程环境变量 MKL_ENABLE_INSTRUCTIONS=AVX2 限制 MKL。现有工程的不同构建共用 out 目录，切换配置应重新链接或分开保存可执行文件。

## 测试记录

Windows x64，Xeon Gold 6336Y，MSVC 19.44，Release，单线程，顺序版 MKL。每项 7 轮取中位数。表中为 1024 个分量的每分量耗时，单位 ns。wave 包含相位计算、波面叠加、指数、反射项和六分量 transform_sum。所有行共用同一构建内的归约实现，scalar 仅表示超越函数使用 std。输入为合成谱，不包含 GTSim 整机、湿长求交和海况文件读取。

| 编译目标 | 数学函数后端 | sincos | exp | wave |
|---|---|---:|---:|---:|
| AVX2 | std | 19.557 | 5.220 | 31.649 |
| AVX2 | 原生 | 2.214 | 1.392 | 9.482 |
| AVX2 | MKL 自动 | 1.519 | 0.624 | 8.041 |
| AVX2，限制 MKL 指令集的独立进程 | 原生 | 2.063 | 1.394 | 9.166 |
| AVX2，限制 MKL 指令集的独立进程 | MKL AVX2 | 4.082 | 1.181 | 11.096 |
| AVX-512 | std | 19.332 | 5.222 | 32.327 |
| AVX-512 | 原生 | 1.226 | 0.962 | 7.753 |
| AVX-512 | MKL 自动 | 1.416 | 0.548 | 7.638 |

| 六分量归约 | 六次独立 sum | multi_sum | transform_sum | transform_sum ordered |
|---|---:|---:|---:|---:|
| AVX2 | 2.005 | 3.333 | 1.025 | 2.659 |
| AVX-512 | 1.097 | 1.800 | 0.902 | 2.664 |

本机 32 分量时两种编译目标均为原生更快。长谱的 exp 使用 MKL 有优势，保留可选后端。未在 ARM 实机测量。
