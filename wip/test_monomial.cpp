#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>

template <int n>
inline float nth_rootf(float x) {
  const int ebits = 8;
  const int fbits = 23;

  int& i = (int&)x;
  const int bias = (1 << (ebits - 1)) - 1;
  i = (i - (bias << fbits)) / n + (bias << fbits);

  return x;
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline std::array<T, 2> getMonomial2D(std::size_t n) {
  // float32 max safe int should be 16777215, ok for all reasonable polynomials
  // degrees
  using real_t = float;
  // for ease of changing `real_t`
  constexpr real_t one = 1;
  constexpr real_t two = 2;
  constexpr real_t eight = 8;
  // solve the quadratic
  const real_t tria_lvl_f =
      (std::sqrt(one + eight * static_cast<real_t>(n)) - one) / two;
  // compiler by default should trunc (we need trunc and nothing else!)
  // possible packing in avx2: https://stackoverflow.com/q/41144668
  const T tria_lvl = static_cast<T>(tria_lvl_f);
  const T before = tria_lvl * (tria_lvl + T(1)) / T(2);
  assert(before <= n);
  assert(n < (tria_lvl + 1) * (tria_lvl + 2) / 2);
  const T remain = n - before;
  return {{tria_lvl - remain, remain}};
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline std::array<T, 2> getMonomial2D_v2(std::size_t n) {
  // float32 max safe int should be 16777215, ok for all reasonable polynomials
  // degrees
  using real_t = float;
  // for ease of changing `real_t`
  constexpr real_t one = 1;
  constexpr real_t two = 2;
  constexpr real_t eight = 8;
  // x(x+1)/2 = n_f
  //  xx + x - 2n = 0
  //  2x + 1 = 0
  //  x - (xx + x - 2n) / (2x + 1)
  //  (2xx + x - xx - x + 2n) / (2x + 1)
  //  (xx + 2n) / (2x + 1)
  //  solve the quadratic
  real_t n_f = static_cast<real_t>(n);
  real_t n_f2 = n_f * 2.0;
  real_t x = (nth_rootf<2>(one + eight * n_f) - one) / two;
  for (int i = 0; i < 2; ++i) x = (x * x + n_f2) / (2 * x + 1);

  const real_t tria_lvl_f = x + 1e-4;
  // compiler by default should trunc (we need trunc and nothing else!)
  // possible packing in avx2: https://stackoverflow.com/q/41144668
  const T tria_lvl = static_cast<T>(tria_lvl_f);
  const T before = tria_lvl * (tria_lvl + T(1)) / T(2);
  assert(before <= n);
  assert(n < (tria_lvl + 1) * (tria_lvl + 2) / 2);
  const T remain = n - before;
  return {{tria_lvl - remain, remain}};
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline std::array<T, 3> getMonomial3D(std::size_t n) {
  if (n == 0) return {0, 0, 0};
  using real_t = float;
    // for ease of changing `real_t`
  constexpr real_t one = 1;
  constexpr real_t two = 2;
  constexpr real_t three = 3;
  constexpr real_t six = 6;
  constexpr real_t cbrt6 = 1.817120592832139658891211756327;
  const real_t n_f = static_cast<real_t>(n);
  // solve the cubic: initial guess
  const real_t x = cbrt6 * std::cbrt(n_f) - one;
  // solve the cubic: newton iter
  const real_t pyramid_lvl_f =
      (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  // supposing compiler trunc the float   
  const T pyramid_lvl = static_cast<T>(pyramid_lvl_f);
  const T before = pyramid_lvl * (pyramid_lvl + 1) * (pyramid_lvl + 2) / 6;
  assert(before <= n);
  assert(n < (pyramid_lvl + 1) * (pyramid_lvl + 2) * (pyramid_lvl + 3) / 6);

  const T lvl_id = n - before;
  const std::array<T, 2> ij = getMonomial2D<T>(lvl_id);
  return {{pyramid_lvl - ij[0] - ij[1], ij[0], ij[1]}};
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline std::array<T, 3> getMonomial3D_v2(std::size_t n) {
  if (n == 0) return {0, 0, 0};
  using real_t = float;
  // for ease of changing `real_t`
  constexpr real_t two = 2;
  constexpr real_t three = 3;
  constexpr real_t six = 6;
  const real_t n_f = static_cast<real_t>(n);

  // solve the cubic: newton iter for x(x+1)(x+2)/6=n
  // nth_rootf works only with float
  static_assert(std::is_same_v<real_t, float>);
  real_t x = nth_rootf<3>(n_f);  // initial guess
  x = (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  x = (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  x = (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  x = (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  const real_t pyramid_lvl_f = x + 1e-4;

  // supposing compiler trunc the float
  const T pyramid_lvl = static_cast<T>(pyramid_lvl_f);
  const T before = pyramid_lvl * (pyramid_lvl + 1) * (pyramid_lvl + 2) / 6;
  assert(before <= n);
  assert(n < (pyramid_lvl + 1) * (pyramid_lvl + 2) * (pyramid_lvl + 3) / 6);

  const T lvl_id = n - before;
  const std::array<T, 2> ij = getMonomial2D<T>(lvl_id);
  return {{pyramid_lvl - ij[0] - ij[1], ij[0], ij[1]}};
}

int main() {
  volatile uint32_t monomial[3];
  {
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < 100000; i++) {
      for (size_t j = 0; j < 1000; ++j) {
        auto m = getMonomial3D_v2<uint32_t>(j);
        monomial[0] = m[0];
        monomial[1] = m[1];
        monomial[2] = m[2];
      }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    auto dt =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    std::cout << dt << std::endl;
  }

  {
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < 100000; i++) {
      for (size_t j = 0; j < 1000; ++j) {
        auto m = getMonomial3D_v2<uint32_t>(j);
        monomial[0] = m[0];
        monomial[1] = m[1];
        monomial[2] = m[2];
      }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    auto dt =
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

    std::cout << dt << std::endl;
  }
  return 0;
}