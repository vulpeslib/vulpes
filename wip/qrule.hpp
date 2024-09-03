#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using std::size_t;

template <typename T, size_t N>
struct QuadraturePoint {
  std::array<T, N> point;
  T weight;
};

template <typename T, size_t N>
struct QuadratureRule {
  std::vector<QuadraturePoint<T, N>> nodes;
  size_t degree;
};

template <typename T>
T upow(T base, size_t exp) {
  T result = T(1);
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return result;
}

template <typename T>
T factorial(T n) {
  T result = T(1);
  while(n > 1) {
    result *= n;
    n -= T(1);
  }
  return result;
}