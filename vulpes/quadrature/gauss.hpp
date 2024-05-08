#ifndef VULEPES_QUADRATURE_GAUSS_HPP_
#define VULEPES_QUADRATURE_GAUSS_HPP_

#include <array>
#include <concepts>

namespace vulpes {
namespace quadrature {

/**
 * Evaluates the Legendre polynomial of degree n at the given value x.
 * Uses the Bonnet recursion formula.
 * Computations are stable only for $|x| < 1$
 * 
 * @param x The value at which to evaluate the Legendre polynomial.
 * @param n The degree of the Legendre polynomial.
 * @return The value of the Legendre polynomial at x.
 */
template <std::floating_point T>
T EvaluateLegendre(T x, size_t n) {
  if(n == 0)
    return 1.0;
  T p1 = 1.0;
  T p2 = x;
  T p3 = x;
  for(size_t i = 1; i < n; ++i) {
    p3 = (T(2ull * i + 1ull) * x * p2 - T(i) * p1) / T(i + 1ull);
    p1 = p2;
    p2 = p3;
  }
  return p3;
}

/**
 * Evaluate the Legendre polynomial and its derivative at a given point.
 * Uses the Bonnet recursion formula and (1) of https://math.stackexchange.com/a/4751616
 * Computations are stable only for $|x| < 1$
 *
 * @param x The point at which to evaluate the Legendre polynomial.
 * @param n The degree of the Legendre polynomial.
 * @return An array containing the value of the Legendre polynomial and its derivative.
 */
template<std::floating_point T>
std::array<T, 2> EvaluateLegendreDer(T x, size_t n) {
  if(n == 0)
    return {1.0, 0.0};
  T p1 = 1.0;
  T p2 = x;
  T p3 = x;
  T dp1 = 0.0;
  T dp2 = 1.0;
  T dp3 = 1.0;
  for(size_t i = 1; i < n; ++i) {
    p3 = (T(2ull * i + 1ull) * x * p2 - T(i) * p1) / T(i + 1ull);
    dp3 = T(i + 1ull) * p2 + x * dp2;
    p1 = p2;
    p2 = p3;
    dp1 = dp2;
    dp2 = dp3;
  }
  return {p3, dp3};
}


/**
 * Evaluate the second derivative of the Legendre polynomial of degree n at a given point x.
 * Uses the Bonnet recursion formula and (1) of https://math.stackexchange.com/a/4751616
 * Computations are stable only for $|x| < 1$
 * 
 * @param x The point at which to evaluate the second derivative.
 * @param n The degree of the Legendre polynomial.
 * @return An array containing the value of the Legendre polynomial, its first derivative, and its second derivative.
 */
template<std::floating_point T>
std::array<T, 3> EvaluateLegendreDer2(T x, size_t n) {
  if(n == 0)
    return {1.0, 0.0, 0.0};
  T p1 = 1.0;
  T p2 = x;
  T p3 = x;
  T dp1 = 0.0;
  T dp2 = 1.0;
  T dp3 = 1.0;
  T ddp1 = 0.0;
  T ddp2 = 0.0;
  T ddp3 = 0.0;
  for(size_t i = 1; i < n; ++i) {
    p3 = (T(2ull * i + 1ull) * x * p2 - T(i) * p1) / T(i + 1ull);
    dp3 = T(i + 1ull) * p2 + x * dp2;
    ddp3 = (T(2ull * i + 1ull) * (2ull * dp2 + x * ddp2) - T(i) * ddp1) / T(i + 1ull);
    p1 = p2;
    p2 = p3;
    dp1 = dp2;
    dp2 = dp3;
    ddp1 = ddp2;
    ddp2 = ddp3;
  }
  return {p3, dp3, ddp3};
}

} // namespace quadrature
} // namespace vulpes

#endif // VULEPES_QUADRATURE_GAUSS_HPP_