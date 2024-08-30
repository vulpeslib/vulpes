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