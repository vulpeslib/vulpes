// ----------------------------------------------------------------------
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
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_POLYNOMIALS_MONOMIAL_HPP_
#define VULPES_POLYNOMIALS_MONOMIAL_HPP_

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace vulpes {
namespace monomial {

/**
 * @brief Computes the 2D monomial exponents for a given linear index.
 *
 * @tparam T The integral type used for the return array elements.
 * @tparam Dummy A dummy template parameter used for SFINAE (Substitution
 * Failure Is Not An Error).
 * @param n The linear index for which the 2D monomial exponents are to be
 * computed.
 * @return A `std::array<T, 2>` containing the monomial exponents \f$(i, j)\f$
 * corresponding to the input index \f$n\f$.
 *
 * This function calculates the exponents \f$i\f$ and \f$j\f$ for the monomial
 * \f$x^i y^j\f$ that corresponds to the linear index \f$n\f$ in a 2D monomial
 * ordering scheme. The function assumes the index \f$n\f$ is non-negative and
 * within the range where the floating-point precision of `float` is sufficient
 * to handle the calculations. It uses a quadratic formula to determine the
 * level of the monomial and then computes the specific exponents within that
 * level. The triangle up to the \f$s\f$-th level contains \f$s(s+1)/2\f$
 * elements
 *
 * ### Example
 * - For \f$n = 0\f$, the result will be \f$(0, 0)\f$.
 * - For \f$n = 1\f$, the result will be \f$(1, 0)\f$.
 * - For \f$n = 2\f$, the result will be \f$(0, 1)\f$.
 *
 */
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

/**
 * @brief Computes the 3D monomial exponents for a given linear index.
 *
 * @tparam T The integral type used for the return array elements.
 * @tparam Dummy A dummy template parameter used for SFINAE (Substitution
 * Failure Is Not An Error).
 * @param n The linear index for which the 3D monomial exponents are to be
 * computed.
 * @return A `std::array<T, 3>` containing the monomial exponents \f$(i, j,
 * k)\f$ corresponding to the input index \f$n\f$.
 *
 * This function calculates the exponents \f$i\f$, \f$j\f$, and \f$k\f$ for the
 * monomial \f$x^i y^j z^k\f$ that corresponds to the linear index \f$n\f$ in a
 * 3D monomial ordering scheme. The function handles the case when \f$n = 0\f$
 * by returning \f$(0, 0, 0)\f$, and for \f$n > 0\f$, it uses a cubic root
 * approximation and Newton's method to determine the pyramid level. Namely,
 * the pyramid up to the \f$s\f$-th level contains \f$s(s+1)(s+2)/6\f$ elements
 * The specific exponents within that level are then computed using the
 * `getMonomial2D` function for the residual index.
 *
 * ### Example
 * - For \f$n = 0\f$, the result will be \f$(0, 0, 0)\f$.
 * - For \f$n = 1\f$, the result will be \f$(1, 0, 0)\f$.
 * - For \f$n = 2\f$, the result will be \f$(0, 1, 0)\f$.
 * - For \f$n = 3\f$, the result will be \f$(0, 0, 1)\f$.
 *
 */
template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline std::array<T, 3> getMonomial3D(std::size_t n) {
  if (n == 0) {
    return {0, 0, 0};
  }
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
}  // namespace monomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_MONOMIAL_HPP_
