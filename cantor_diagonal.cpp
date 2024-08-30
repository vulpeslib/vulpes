#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

using std::size_t;

template <std::integral T>
inline std::array<T, 2> get_ij(size_t n) {
  // float32 max safe int should be 16777215, ok for all reasonable polynomials
  // degrees
  using real = float;
  constexpr real one = 1;
  constexpr real two = 2;
  constexpr real eight = 8;
  const real tria_lvl_f =
      (std::sqrt(one + eight * static_cast<real>(n)) - one) / two;
  // compiler by default should trunc (we need trunc and nothing else!)
  // possible packing in avx2: https://stackoverflow.com/q/41144668
  const T tria_lvl = static_cast<T>(tria_lvl_f);
  const T before = tria_lvl * (tria_lvl + T(1)) / T(2);
  assert(before <= n);
  assert(n < (tria_lvl + 1) * (tria_lvl + 2) / 2);
  const T remain = n - before;
  return {{tria_lvl - remain, remain}};
}

#define APPROX_CUBIC_ROOT

template <std::integral T>
std::array<T, 3> get_ijk(size_t n) {
  using real = double;
#ifdef APPROX_CUBIC_ROOT
  constexpr real one = 1;
  constexpr real two = 2;
  constexpr real three = 3;
  constexpr real six = 6;
  constexpr real cbrt6 = 1.817120592832139658891211756327;

  const real n_f = static_cast<real>(n);
  // initial guess
  const real x = cbrt6 * std::cbrt(n_f) - one;
  // newton iter
  const real pyramid_lvl_f =
      (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
#else
  constexpr real sqrt3 = 1.732050807568877293527446341505;
  constexpr real r243 = 243;
  constexpr real r27 = 27;
  constexpr real one = 1;
  constexpr real cbrt3 = 1.442249570307408382321638310780;
  constexpr real cbrt3sq = 2.080083823051904114530056824357;

  const real n_f = static_cast<real>(n);
  const real tmp =
      std::cbrt(sqrt3 * std::sqrt(r243 * n_f * n_f - one) + r27 * n_f);
  // the epsilon term is for numerical stability
  const real pyramid_lvl_f = (tmp / cbrt3sq + one / (cbrt3 * tmp) - one +
                              r27 * std::numeric_limits<real>::epsilon());
#endif

  const T pyramid_lvl = static_cast<T>(pyramid_lvl_f);
  const T before = pyramid_lvl * (pyramid_lvl + 1) * (pyramid_lvl + 2) / 6;
  assert(before <= n);
  assert(n < (pyramid_lvl + 1) * (pyramid_lvl + 2) * (pyramid_lvl + 3) / 6);

  const T lvl_id = n - before;
  const auto ij = get_ij<T>(lvl_id);
  return {{pyramid_lvl - ij[0] - ij[1], ij[0], ij[1]}};
}

int main() {
  constexpr int N = 100;
  std::vector<std::array<int, 3>> cache(N);

  using namespace std::chrono;
  const auto t0 = high_resolution_clock::now();
  for (int j = 0; j < 1000; ++j) {
    for (size_t i = 1; i < N; ++i) {
      cache[i] = get_ijk<int>(i);
      const auto &ij = cache.back();
      // std::cout << i << " " << ij[0] << " " << ij[1] << " " << ij[2]
      //           << std::endl;
    }
  }
  const auto t1 = high_resolution_clock::now();
  const auto dt = duration_cast<microseconds>(t1 - t0).count();
  std::cout << "elapsed: " << dt << std::endl;
  return 0;
}