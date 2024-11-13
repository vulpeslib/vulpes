#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>

using std::size_t;

double foo_v0(size_t n) {
  double bar = 0.0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      for (size_t k = 0; k < n; ++k) {
        bar += (double(i * j * k) / n / n / n) * rand() / double(RAND_MAX);
      }
    }
  }
  return bar;
}

double foo_v1(
    size_t n,
    const std::function<double(size_t i, size_t j, size_t k, size_t n)> &f) {
  double bar = 0.0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      for (size_t k = 0; k < n; ++k) {
        bar += f(i, j, k ,n);
      }
    }
  }
  return bar;
}

template <typename F>
double foo_v2(size_t n, F f) {
  double bar = 0.0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      for (size_t k = 0; k < n; ++k) {
        bar += f(i, j, k ,n);
      }
    }
  }
  return bar;
}

int main() {
  double r = 0.0;
  for (size_t i = 0; i < 9; ++i) {
    size_t n = 1 << i;
    {
      const auto start = std::chrono::high_resolution_clock::now();
      const double result = foo_v0(n);
      const auto end = std::chrono::high_resolution_clock::now();
      const auto duration = end - start;
      r += result;

      std::cout << "Time taken by foo_v0(" << n
                << "): " << duration.count() / 1e6 << " ms | ";
    }
    {
      const auto start = std::chrono::high_resolution_clock::now();
      const double result =
          foo_v1(n, [](size_t i, size_t j, size_t k, size_t n) {
            return (double(i * j * k) / n / n / n) * rand() / double(RAND_MAX);
          });
      const auto end = std::chrono::high_resolution_clock::now();
      const auto duration = end - start;
      r += result;
      std::cout << "foo_v1(" << n << "): " << duration.count() / 1e6
                << " ms | ";
    }
    {
      const auto start = std::chrono::high_resolution_clock::now();
      const double result =
          foo_v2(n, [](size_t i, size_t j, size_t k, size_t n) {
            return (double(i * j * k) / n / n / n) * rand() / double(RAND_MAX);
          });
      const auto end = std::chrono::high_resolution_clock::now();
      const auto duration = end - start;
      r += result;
      std::cout << "foo_v2(" << n << "): " << duration.count() / 1e6 << " ms\n";
    }
  }
  std::cout << "Result: " << r << "\n";

  return 0;
}
