// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <type_traits>

#include "vulpes/utils/macros.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {

namespace polynomial {
template <std::size_t Dim, typename IndexType, typename CoefType, bool IsScaled>
class SparsePolynomial;
}

namespace monomial {

namespace internal {
template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline constexpr std::array<T, 2> getMonomial2D_Impl(std::size_t n) {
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
  const std::size_t tria_lvl = static_cast<std::size_t>(tria_lvl_f);
  const std::size_t before =
      tria_lvl * (tria_lvl + std::size_t(1)) / std::size_t(2);
  assert(static_cast<std::size_t>(before) <= n);
  assert(n < static_cast<std::size_t>((tria_lvl + 1) * (tria_lvl + 2) / 2));
  const std::size_t remain = n - before;
  return {{static_cast<T>(tria_lvl - remain), static_cast<T>(remain)}};
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
inline constexpr std::array<T, 3> getMonomial3D_Impl(std::size_t n) {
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
  // the cubic: pyramid_lvl(pyramid_lvl+1)(pyramid_lvl+2)/6 = n
  // solve the cubic: initial guess
  const real_t x = cbrt6 * std::cbrt(n_f) - one;
  // solve the cubic: newton iter
  const real_t pyramid_lvl_f =
      (six * n_f + (two * x + three) * x * x) / (three * x * (x + two) + two);
  // supposing compiler trunc the float
  const std::size_t pyramid_lvl = static_cast<std::size_t>(pyramid_lvl_f);
  const std::size_t before =
      pyramid_lvl * (pyramid_lvl + 1) * (pyramid_lvl + 2) / 6;
  assert(static_cast<std::size_t>(before) <= n);
  assert(
      n < static_cast<std::size_t>(
              (pyramid_lvl + 1) * (pyramid_lvl + 2) * (pyramid_lvl + 3) / 6));
  const std::size_t lvl_id = n - before;
  const auto ij = getMonomial2D_Impl<std::size_t>(lvl_id);
  return {
      {static_cast<T>(pyramid_lvl - ij[0] - ij[1]), static_cast<T>(ij[0]),
       static_cast<T>(ij[1])}};
}
}  // namespace internal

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
  static constexpr std::size_t max_deg = 10;
  static constexpr std::size_t max_cache = (max_deg + 1) * (max_deg + 2) / 2;
  static constexpr std::array<std::array<T, 2>, max_cache> cache = []() {
    std::array<std::array<T, 2>, max_cache> cache;
    for (std::size_t i = 0; i < max_cache; ++i) {
      cache[i] = internal::getMonomial2D_Impl<T>(i);
    }
    return cache;
  }();
  if (VULPES_LIKELY(n < max_cache)) {
    return cache[n];
  } else {
    return internal::getMonomial2D_Impl<T>(n);
  }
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
  static constexpr std::size_t max_deg = 10;
  static constexpr std::size_t max_cache =
      (max_deg + 1) * (max_deg + 2) * (max_deg + 3) / 6;
  static constexpr std::array<std::array<T, 3>, max_cache> cache = []() {
    std::array<std::array<T, 3>, max_cache> cache;
    for (std::size_t i = 0; i < max_cache; ++i) {
      cache[i] = internal::getMonomial3D_Impl<T>(i);
    }
    return cache;
  }();
  if (VULPES_LIKELY(n < max_cache)) {
    return cache[n];
  } else {
    return internal::getMonomial3D_Impl<T>(n);
  }
}

/**
 * @brief Computes the Dim-D monomial exponents for a given linear index.
 */
template <std::size_t Dim, typename T>
inline std::array<T, Dim> getMonomial(std::size_t n) {
  if constexpr (Dim == 1) {
    return {n};
  } else if constexpr (Dim == 2) {
    return getMonomial2D<T>(n);
  } else if constexpr (Dim == 3) {
    return getMonomial3D<T>(n);
  } else {
    static_assert(Dim * 0 && "Not implemented for dimension > 3");
  }
}

/**
 * @brief Computes the linear index given the exponents of the monomial
 *
 * @note The linear index is not upcasted, you may experience overflow errors if
 * T is not wide enough (in terms of bits)
 */
template <std::size_t Dim, typename T>
inline T getLinearIndex(const std::array<T, Dim>& monomial) {
  if constexpr (Dim == 1) {
    return monomial[0];
  } else if constexpr (Dim == 2) {
    const T ij = monomial[0] + monomial[1];
    return ij * (ij + 1) / 2 + monomial[1];
  } else if constexpr (Dim == 3) {
    const T j_k = monomial[1] + monomial[2];
    const T i_j_k = monomial[0] + j_k;
    return i_j_k * (i_j_k + 1) * (i_j_k + 2) / 6 + j_k * (j_k + 1) / 2 +
           monomial[2];
  } else {
    static_assert(Dim * 0 && "Not implemented for dimension > 3");
  }
}

//////////////////////////////////////////////////////////////////////////////

namespace internal {
template <std::size_t Dim, typename IndexType, typename CoefType>
class ScaledMonomial {
 protected:
  CoefType m_scaling;
  std::array<IndexType, Dim> m_translation;
};
class NonScaledMonomial {};
}  // namespace internal

/**
 * @brief Class representing a (possibly scaled) monomial
 *
 * This class offers the possibility to work with monomials and scaled
 * monomials, that are monomials of the form \f$(\frac{x - x_0)}{h})^\alpha\f$.
 */
template <std::size_t Dim, typename IndexType, typename CoefType, bool IsScaled>
class Monomial : public std::conditional_t<
                     IsScaled,
                     internal::ScaledMonomial<Dim, IndexType, CoefType>,
                     internal::NonScaledMonomial> {
 public:
  /**
   * @brief Constructor for the zero monomial
   */
  constexpr Monomial() : m_coefficient(0) {
    m_exponent.fill(0);
    if constexpr (IsScaled) {
      this->m_scaling = 0;
      this->m_translation.fill(0);
    }
  }

  /**
   * @brief Constructor for the constant monomial
   */
  explicit constexpr Monomial(const CoefType& coeff) : m_coefficient(coeff) {
    m_exponent.fill(0);
    if constexpr (IsScaled) {
      this->m_scaling = 1;
      this->m_translation.fill(0);
    }
  }

  /**
   * @brief Constructor for a general non-scaled monomial
   */
  constexpr Monomial(
      const std::array<IndexType, Dim>& exponent, const CoefType& coefficient)
      : m_exponent(exponent), m_coefficient(coefficient) {
    if constexpr (IsScaled) {
      this->m_scaling = 1;          // Default scaling to 1
      this->m_translation.fill(0);  // Default translation to 0
    }
  }

  /**
   * @brief Constructor for a general scaled monomial
   */
  constexpr Monomial(
      const std::array<IndexType, Dim>& exponent,
      const CoefType& coefficient,
      const CoefType& scaling,
      const std::array<IndexType, Dim>& translation)
      : m_exponent(exponent), m_coefficient(coefficient) {
    if constexpr (IsScaled) {
      this->m_scaling = scaling;
      this->m_translation = translation;
    }
  }

  /**
   * @brief Evaluate the monomial in a point
   */
  constexpr CoefType evaluate(const Eigen::Vector<CoefType, Dim>& point) const {
    return evaluate(point.data());
  }

  /**
   * @brief Evaluate the monomial in a point passed as a raw buffer
   */
  constexpr CoefType evaluate(const CoefType* point) const {
    CoefType value = m_coefficient;
    for (std::size_t i = 0; i < Dim; ++i) {
      CoefType x = point[i];
      if constexpr (IsScaled) {
        x = (x - this->m_translation[i]) * this->m_scaling;
      }
      value *= vmath::pow(x, m_exponent[i]);
    }
    return value;
  }

  /**
   * @brief Compute the derivative
   *
   * If the monomial is scaled is expressed as linear combination of scaled
   * monomials with same scaling
   */
  constexpr Monomial derivative(std::size_t component) const {
    assert(component < Dim);

    if (m_exponent[component] == 0) {
      return Monomial{};
    }

    std::array<IndexType, Dim> new_exponent = m_exponent;
    new_exponent[component] -= 1;

    CoefType new_coefficient = m_coefficient * m_exponent[component];

    if constexpr (IsScaled) {
      return Monomial(
          new_exponent, new_coefficient, this->m_scaling, this->m_translation);
    } else {
      return Monomial(new_exponent, new_coefficient);
    }
  }

  /**
   * @brief Check if it is the zero monomial
   */
  constexpr bool empty() const { return m_coefficient == CoefType(0); }

  /**
   * @brief Compute the gradient of the monomial
   */
  constexpr Eigen::Vector<Monomial, Dim> gradient() const {
    Eigen::Vector<Monomial, Dim> grad;
    for (std::size_t d = 0; d < Dim; ++d) {
      grad[d] = this->derivative(d);
    }
    return grad;
  }

  /**
   * @brief Cast the monomial to a different underlying type
   */
  template <typename U>
  Monomial<Dim, IndexType, U, IsScaled> to() const {
    if constexpr (IsScaled) {
      std::array<U, Dim> trasl;
      for (std::size_t d = 0; d < Dim; ++d) {
        trasl[d] = vmath::to<U>(this->m_traslation[d]);
      }
      return Monomial<Dim, IndexType, U, IsScaled>(
          exp, vmath::to<U>(m_coefficient), vmath::to<U>(this->m_scaling),
          trasl);
    } else {
      return Monomial<Dim, IndexType, U, IsScaled>(
          m_exponent, vmath::to<U>(m_coefficient));
    }
  }

  template <std::size_t PreDim, std::size_t PostDim>
  Monomial<Dim + PreDim + PostDim, IndexType, CoefType, IsScaled>
  liftDimension() const {
    constexpr auto OutDim = Dim + PreDim + PostDim;
    std::array<IndexType, OutDim> exponent = {0};
    std::copy(exp().cbegin(), exp().cend(), exponent.begin() + PreDim);
    return {exponent, coef()};
  }

  /**
   * @brief Output operator
   */
  friend std::ostream& operator<<(std::ostream& os, const Monomial& monomial) {
    os << "Monomial(";
    os << "Coefficient: " << monomial.m_coefficient << ", ";

    os << "Exponents: [";
    for (std::size_t i = 0; i < Dim; ++i) {
      os << static_cast<std::size_t>(monomial.m_exponent[i]);
      if (i < Dim - 1) {
        os << ", ";
      }
    }
    os << "]";

    if constexpr (IsScaled) {
      os << ", Scaling: " << monomial.m_scaling << ", Translation: [";
      for (std::size_t i = 0; i < Dim; ++i) {
        os << monomial.m_translation[i];
        if (i < Dim - 1) {
          os << ", ";
        }
      }
      os << "]";
    }

    os << ")";
    return os;
  }

  /**
   * @brief Equality operator
   */
  friend constexpr bool operator==(const Monomial& lhs, const Monomial& rhs) {
    if constexpr (IsScaled) {
      return lhs.m_coefficient == rhs.m_coefficient &&
             lhs.m_exponent == rhs.m_exponent &&
             lhs.m_scaling == rhs.m_scaling &&
             lhs.m_translation == rhs.m_translation;
    } else {
      return lhs.m_coefficient == rhs.m_coefficient &&
             lhs.m_exponent == rhs.m_exponent;
    }
  }

  /**
   * @brief Less operator
   *
   * First compares exponents lexicographically, than the coefficients, than the
   * scaling factors and finally the translation lexicographically
   */
  friend constexpr bool operator<(const Monomial& lhs, const Monomial& rhs) {
    // Compare exponents lexicographically
    if (lhs.m_exponent != rhs.m_exponent) {
      return lhs.m_exponent < rhs.m_exponent;
    }

    // Compare coefficients
    if (lhs.m_coefficient != rhs.m_coefficient) {
      return lhs.m_coefficient < rhs.m_coefficient;
    }

    if constexpr (IsScaled) {
      // Compare scaling factors
      if (lhs.m_scaling != rhs.m_scaling) {
        return lhs.m_scaling < rhs.m_scaling;
      }

      // Compare translation factors lexicographically
      return lhs.m_translation < rhs.m_translation;
    }

    return false;
  }

  const auto& coef() const { return m_coefficient; }
  const auto& exp() const { return m_exponent; }

 protected:
  std::array<IndexType, Dim> m_exponent;
  CoefType m_coefficient;

  friend class polynomial::SparsePolynomial<Dim, IndexType, CoefType, IsScaled>;
};

}  // namespace monomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_MONOMIAL_HPP_
