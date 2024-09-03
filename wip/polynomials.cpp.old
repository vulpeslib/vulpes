// ------------------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ------------------------------------------------------------------------------

// Author: A <B@b.it>

#include <cassert>
#include <concepts>
#include <iostream>
#include <numeric>
#include <stdfloat>
#include <vector>

#include "gauss.hpp"

template <typename T>
class Fraction {
  static constexpr T gcd(T a, T b) { return b == 0 ? a : gcd(b, a % b); }

  T n, d;

 public:
  constexpr Fraction(long long n) : n(n), d(1) {}
  constexpr Fraction(size_t n) : n(n), d(1) {}
  constexpr Fraction(int n) : n(n), d(1) {}
  constexpr Fraction(long long unsigned n) : n(n), d(1) {}
  constexpr Fraction(double n) : n(n * 1e5), d(1e5) {}

  constexpr Fraction(T n = 0, T d = 1) : n(n), d(d) { simplify(); }

  constexpr T num() const { return n; }
  constexpr T den() const { return d; }
  template <typename U>
  constexpr U approx() const {
    return U(n) / U(d);
  }

  void simplify() {
    const auto GCD = gcd(n, d);
    n /= GCD;
    d /= GCD;
    if (d < 0) {
      d *= -1;
      n *= -1;
    }
  }

  constexpr Fraction& operator*=(const Fraction& rhs) {
    n = n * rhs.n;
    d = d * rhs.d;
    simplify();
    return *this;
  }

  constexpr Fraction& operator/=(const Fraction& rhs) {
    n = n * rhs.d;
    d = d * rhs.n;
    simplify();
    return *this;
  }

  constexpr Fraction& operator+=(const Fraction& rhs) {
    n = (n * rhs.d + d * rhs.n);
    d = d * rhs.d;
    simplify();
    return *this;
  }

  constexpr Fraction& operator-=(const Fraction& rhs) {
    n = (n * rhs.d - d * rhs.n);
    d = d * rhs.d;
    simplify();
    return *this;
  }

  constexpr Fraction operator-() const { return Fraction(-n, d); }
};

template <typename T>
std::ostream& operator<<(std::ostream& out, const Fraction<T>& f) {
  return out << double(f.num()) / double(f.den());
}

template <typename T>
constexpr bool operator==(const Fraction<T>& lhs, const Fraction<T>& rhs) {
  return lhs.num() == rhs.num() && lhs.den() == rhs.den();
}

template <typename T>
constexpr bool operator!=(const Fraction<T>& lhs, const Fraction<T>& rhs) {
  return !(lhs == rhs);
}

template <typename T>
constexpr Fraction<T> operator*(Fraction<T> lhs, const Fraction<T>& rhs) {
  return lhs *= rhs;
}

template <typename T>
constexpr Fraction<T> operator/(Fraction<T> lhs, const Fraction<T>& rhs) {
  return lhs /= rhs;
}

template <typename T>
constexpr Fraction<T> operator+(Fraction<T> lhs, const Fraction<T>& rhs) {
  return lhs += rhs;
}

template <typename T>
constexpr Fraction<T> operator-(Fraction<T> lhs, const Fraction<T>& rhs) {
  return lhs -= rhs;
}
template <typename T>
inline bool operator<(const Fraction<T>& lhs, const Fraction<T>& rhs) {
  return lhs.num() * rhs.den() < lhs.den() * rhs.num();
}
template <typename T>
inline bool operator>(const Fraction<T>& lhs, const Fraction<T>& rhs) {
  return rhs < lhs;
}
template <typename T>
inline bool operator<=(const Fraction<T>& lhs, const Fraction<T>& rhs) {
  return !(lhs > rhs);
}
template <typename T>
inline bool operator>=(const Fraction<T>& lhs, const Fraction<T>& rhs) {
  return !(lhs < rhs);
}

using Fraction64 = Fraction<__int128>;

// Function to compute the Legendre polynomial coefficients as fractions
std::vector<std::vector<Fraction64>> computeLegendreCoefficients(
    __int128 degree) {
  // Initialize the coefficients vector
  std::vector<std::vector<Fraction64>> coefficients(degree + 1);

  // Initialize the coefficients for degree 0 and 1
  coefficients[0] = {Fraction64(1, 1)};
  coefficients[1] = {Fraction64(0, 1), Fraction64(1, 1)};

  // Compute coefficients for higher degrees using the recurrence relation
  for (__int128 n = 2; n <= degree; ++n) {
    // Allocate memory for coefficients of degree n
    coefficients[n].resize(n + 1);
    if (n % 2) {
      coefficients[n][1] = Fraction64(2 * n - 1, n) * coefficients[n - 1][0] -
                           Fraction64(n - 1, n) * coefficients[n - 2][1];
    } else {
      coefficients[n][0] = Fraction64(-n + 1, n) * coefficients[n - 2][0];
    }

    for (__int128 k = 2; k <= n; ++k) {
      coefficients[n][k] = Fraction64(-(n - k + 2) * (n + k - 1), k * (k - 1)) *
                           coefficients[n][k - 2];
    }
  }

  return coefficients;
}

// Function to pr__int128 Legendre polynomial coefficients as fractions
void printLegendreCoefficients(
    const std::vector<std::vector<Fraction64>>& coefficients) {
  __int128 degree = coefficients.size() - 1;
  for (__int128 n = 0; n <= degree; ++n) {
    std::cout << "Degree " << double(n) << " coefficients:";
    for (__int128 k = 0; k <= n; ++k) {
      std::cout << " " << coefficients[n][k] << ",";
    }
    std::cout << std::endl;
  }
}

Fraction64 evaluatePolynomial(const std::vector<Fraction64>& coefficients,
                              const Fraction64& x) {
  if (coefficients.empty()) {
    return {};
  }
  if (coefficients.size() == 1) {
    return coefficients[0];
  }
  Fraction result = coefficients.back();
  for (int i = coefficients.size() - 2; i >= 0; --i) {
    result = coefficients[i] + result * x;
  }
  return result;
}

template <typename T>
T evaluatePolynomial(const std::vector<Fraction64>& coefficients, T x) {
  if (coefficients.empty()) {
    return {};
  }
  if (coefficients.size() == 1) {
    return coefficients[0].approx<T>();
  }
  T result = coefficients.back().approx<T>();
  for (int i = coefficients.size() - 2; i >= 0; --i) {
    result = coefficients[i].approx<T>() + result * x;
  }
  return result;
}

std::vector<Fraction64> polynomialDerivative(
    const std::vector<Fraction64>& coefficients) {
  if (coefficients.empty()) {
    return {};
  }
  std::vector<Fraction64> derivativeCoefficients(coefficients.size() - 1);
  for (int i = 1; i < coefficients.size(); ++i) {
    derivativeCoefficients[i - 1] = coefficients[i] * Fraction64(i, 1);
  }

  return derivativeCoefficients;
}

int main() {
  __int128 degree = 10;
  std::vector<std::vector<Fraction64>> coefficients =
      computeLegendreCoefficients(degree);

  // PrT the Legendre polynomial coefficients
  printLegendreCoefficients(coefficients);

  using T = std::float128_t;

  T error_1 = 0.0, error_2 = 0.0, error_3 = 0;
  T error_1d = 0.0, error_2d = 0.0, error_3d = 0;
  T error_1dd = 0.0, error_2dd = 0.0, error_3dd = 0;
  for (__int128 i = 2; i <= 5; ++i) {
    const auto xwv = vulpes::quadrature::GaussLegendreQuadrature<Fraction64>(i);
    for (const auto& xw : xwv) {
      const auto p = vulpes::quadrature::EvaluateLegendre<Fraction64>(xw[0], i);
      std::cout << xw[0].approx<double>() << " " << p.approx<double>()
                << std::endl;
    }
    for (__int128 j = -2000; j <= 2000; ++j) {
      const auto MAX = 1000;
      const auto coefder = polynomialDerivative(coefficients[i]);
      const auto coefder2 = polynomialDerivative(coefder);
      const auto p = evaluatePolynomial(coefficients[i], Fraction64(j, MAX));
      const auto pd = evaluatePolynomial(coefder, Fraction64(j, MAX));
      const auto pdd = evaluatePolynomial(coefder2, Fraction64(j, MAX));
      const auto [p_, pd_, pdd_] =
          vulpes::quadrature::EvaluateLegendreDer2<T>(T(j) / MAX, i);

      const auto [pf_, pdf_, pddf_] =
          vulpes::quadrature::EvaluateLegendreDer2<Fraction64>(
              Fraction64(j, MAX), i);
      assert(pf_ == p);
      assert(pdf_ == pd);
      assert(pddf_ == pdd);
      const auto p__ = evaluatePolynomial<T>(coefficients[i], T(j) / MAX);
      const auto pd__ = evaluatePolynomial<T>(coefder, T(j) / MAX);
      const auto pdd__ = evaluatePolynomial<T>(coefder2, T(j) / MAX);

      // std::cout << double(i) << " " << double(j) / MAX << " " << pd << " "
      //           << double(std::abs(pd.approx<T>() - pd_)) << " "
      //           << double(std::abs(pd__ - pd_)) << " "
      //           << double(std::abs(pd__ - pd.approx<T>())) << std::endl;
      error_1 += std::abs(p_ - p.approx<T>());
      error_2 += std::abs(p__ - p.approx<T>());
      error_3 += std::abs(p__ - p_);
      error_1d += std::abs(pd_ - pd.approx<T>());
      error_2d += std::abs(pd__ - pd.approx<T>());
      error_3d += std::abs(pd__ - pd_);
      error_1dd += std::abs(pdd_ - pdd.approx<T>());
      error_2dd += std::abs(pdd__ - pdd.approx<T>());
      error_3dd += std::abs(pdd__ - pdd_);
    }
  }
  std::cout << "                 ref-vs-rec | ref-vs-hor | hor-vs-rec"
            << std::endl;
  std::cout << "Total error p  : " << double(error_1) << " " << double(error_2)
            << " " << double(error_3) << std::endl;
  std::cout << "Total error p' : " << double(error_1d) << " "
            << double(error_2d) << " " << double(error_3d) << std::endl;
  std::cout << "Total error p'': " << double(error_1dd) << " "
            << double(error_2dd) << " " << double(error_3dd) << std::endl;

  return 0;
}
