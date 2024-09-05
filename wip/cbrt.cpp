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

constexpr float one = 1;
constexpr float two = 2;
constexpr float three = 3;
constexpr float six = 6;

inline float cbrt_v2(float n_f) {
  float x = nth_rootf<3>(n_f);
  for (int i = 0; i < 4; ++i) {
    x = (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  }
  return x;
}

inline float cbrt_v1(float n_f) {
  float x = 1.81712059283213965889121f * std::cbrt(n_f) - 1;
  return (six * n_f + (two * x + three) * x * x) /
         (three * x * (x + two) + two);
}

int main() {
  std::cout << 0.000000000000000000000000000000123456789013456789 << std::endl;
  float xx[1000];
  auto t0 = std::chrono::high_resolution_clock::now();
  for (size_t i = 0; i < 10000; i++) {
    for (size_t j = 0; j < 1000; ++j) {
      xx[j] = cbrt_v1(j);
    }
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  auto dt = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

  for(const auto &x : xx)
    std::cout << x;
  std::cout << std::endl;
  std::cout << dt << std::endl;
  return 0;
}
