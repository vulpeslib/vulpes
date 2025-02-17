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

#ifndef VULPES_POLYNOMIALS_POLYNOMIAL2D_HPP_
#define VULPES_POLYNOMIALS_POLYNOMIAL2D_HPP_

#include <cstddef>
#include <ostream>
#include <utility>
#include <vector>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace polynomial {

/**
 * @brief Template class to represent and operate on polynomials in 2D.
 *
 * This file contains the implementation of a polynomial class template
 * that supports various operations, including addition, subtraction,
 * multiplication, division, differentiation, integration, and more.
 *
 * @tparam IsSpaceP: select if the polynomial belongs to P space or Q space for
 * optimized storage
 *
 * @note The class is optimized for dense storage, meaning that it is adapt to
 * cases where most of the coefficients are different from zero. Once the
 * storage size is allocated when the class is constructed it cannot be changed.
 */
template <typename T, bool IsSpaceP = true>
class Polynomial2D : public PolynomialBase<T, 2, Polynomial2D<T, IsSpaceP>> {
 public:
  Polynomial2D() : m_coefficients(0) {}
  explicit Polynomial2D(std::size_t size) : m_coefficients(size) {}

  constexpr std::size_t dim() const { return m_coefficients.dim(); }
  constexpr std::size_t order() const { return m_coefficients.dim() - 1; }

  const T& coef(std::size_t i, std::size_t j) const {
    return m_coefficients(i, j);
  }
  T& coef(std::size_t i, std::size_t j) { return m_coefficients(i, j); }

  auto& data() { return m_coefficients; }
  const auto& data() const { return m_coefficients; }

  /**
   * @brief Computes the derivative of the polynomial.
   *
   * @return A new polynomial representing the derivative of the current
   * polynomial.
   */
  Polynomial2D<T, IsSpaceP> derivative(std::size_t component) const {
    assert(component < 2);
    Polynomial2D<T, IsSpaceP> result(dim());
    if (component == 0) {
      for (std::size_t i = 1; i < dim(); ++i) {
        const auto jmax = dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          result.coef(i - 1, j) = coef(i, j) * T(i);
        }
      }
    } else {
      for (std::size_t i = 0; i < dim(); ++i) {
        const auto jmax = dim() - IsSpaceP * i;
        for (std::size_t j = 1; j < jmax; ++j) {
          result.coef(i, j - 1) = coef(i, j) * T(j);
        }
      }
    }
    return result;
  }

  /**
   * @brief Computes the gradient of the polynomial.
   *
   * @return A new vector of polynomials representing the gradient of the
   * current polynomial.
   */
  Eigen::Vector<Polynomial2D<T, IsSpaceP>, 2> gradient() const {
    return Eigen::Vector<Polynomial2D<T, IsSpaceP>, 2>{
        derivative(0), derivative(1)};
  }

  /**
   * @brief Evaluation of the polynomial with Horner's rule
   */
  T evaluate(const Eigen::Vector<T, 2>& x) const { return evaluate(x.data()); }

  /**
   * @brief Evaluation of the polynomial with Horner's rule in a point passed as
   * a raw buffer
   */
  T evaluate(const T* x) const {
    // WARNING: this is not thread safe
    static std::vector<T> partial_eval;
    if (partial_eval.size() < dim()) {
      partial_eval.resize(dim());
    }

    // Step 1: Compute Q_i(y0) for each i using Horner's method in y
    for (std::size_t i = 0; i < dim(); ++i) {
      T Q_i = T(0);
      const auto jmax = dim() - IsSpaceP * i;
      for (std::size_t j = jmax - 1; j > 0; --j) {
        Q_i = Q_i * x[1] + m_coefficients(i, j);
      }
      partial_eval[i] = Q_i * x[1] + m_coefficients(i, 0);
    }

    // Step 2: Compute P(x0, y0) using Horner's method in x
    T eval = T(0);
    for (std::size_t i = dim() - 1; i > 0; --i) {
      eval = eval * x[0] + partial_eval[i];
    }

    return eval * x[0] + partial_eval[0];
  }

  T integrate(
      const Eigen::Map<Eigen::Vector<T, -1>>& monomial_integrals) const {
    assert(m_coefficients.size() <= monomial_integrals.size());
    T integral = 0.0;
    for (std::size_t i = 0; i < m_coefficients.size(); ++i) {
      integral += m_coefficients.data()[i] * monomial_integrals[i];
    }
    return integral;
  }

  /**
   * @brief Converts the underlying type of the polynomial's coefficients to
   * another type.
   *
   * @tparam U The target type to which the coefficients should be converted.
   * @return A new polynomial with the coefficients converted to type U.
   */
  template <typename U>
  Polynomial2D<U, IsSpaceP> to() const {
    Polynomial2D<U, IsSpaceP> result(dim());
    std::transform(
        m_coefficients.begin(), m_coefficients.end(), result.data().begin(),
        vmath::to<U, T>);
    return result;
  }

  /**
   * @brief Adds another polynomial to the current polynomial in place.
   *
   * @param other The polynomial to add.
   * @return A reference to the current polynomial after addition.
   */
  Polynomial2D<T, IsSpaceP>& operator+=(
      const Polynomial2D<T, IsSpaceP>& other) {
    return add_<true>(other);
  }

  /**
   * @brief Subtracts another polynomial from the current polynomial in place.
   *
   * @param other The polynomial to subtract.
   * @return A reference to the current polynomial after subtraction.
   */
  Polynomial2D<T, IsSpaceP>& operator-=(
      const Polynomial2D<T, IsSpaceP>& other) {
    return add_<false>(other);
  }

  /**
   * @brief Multiplies the current polynomial by another polynomial in place.
   *
   * @param other The polynomial to multiply with.
   * @return A reference to the current polynomial after multiplication.
   */
  Polynomial2D<T, IsSpaceP>& operator*=(
      const Polynomial2D<T, IsSpaceP>& other) {
    std::size_t new_dim = dim() + other.dim();
    decltype(m_coefficients) new_coeffs(new_dim);

    for (std::size_t i = 0; i < dim(); ++i) {
      const auto jmax = dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        for (std::size_t k = 0; k < other.dim(); ++k) {
          const auto lmax = other.dim() - IsSpaceP * k;
          for (std::size_t l = 0; l < lmax; ++l) {
            new_coeffs(i + k, j + l) += coef(i, j) * other.coef(k, l);
          }
        }
      }
    }

    m_coefficients = std::move(new_coeffs);
    return *this;
  }

  /**
   * @brief Multiplies the polynomial by a scalar in place.
   *
   * @param scalar The scalar to multiply with.
   * @return A reference to the current polynomial after multiplication.
   */
  Polynomial2D<T, IsSpaceP>& operator*=(const T& scalar) {
    std::transform(
        m_coefficients.begin(), m_coefficients.end(), m_coefficients.begin(),
        [&](const auto& val) { return val * scalar; });
    return *this;
  }

  /**
   * @brief Friend function to output a polynomial to an output stream.
   *
   * @param os The output stream.
   * @param poly The polynomial to output.
   * @return The output stream after outputting the polynomial.
   */
  friend std::ostream& operator<<(std::ostream& os, const Polynomial2D& poly) {
    for (std::size_t i = 0; i < poly.dim(); ++i) {
      const auto jmax = poly.dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        if (poly.m_coefficients(i, j) != T(0)) {
          if (i > 0 || j > 0) {
            os << " + ";
          }
          os << poly.m_coefficients(i, j);
          if (i > 0) {
            os << "x^" << i;
          }
          if (j > 0) {
            os << "y^" << j;
          }
        }
      }
    }
    return os;
  }

 protected:
  datastructure::TriMatrix<IsSpaceP, false, T, std::size_t> m_coefficients;

  /**
   * @brief add or subtract two polynomials depending of template parameter
   */
  template <bool Add>
  Polynomial2D<T, IsSpaceP>& add_(const Polynomial2D<T, IsSpaceP>& other) {
    if (dim() < other.dim()) {
      auto result_coef = other.m_coefficients;
      if constexpr (!Add) {
        // Negate coefficients for subtraction
        std::transform(
            result_coef.begin(), result_coef.end(), result_coef.begin(),
            [](const auto& val) { return -val; });
      }
      for (std::size_t i = 0; i < dim(); ++i) {
        const auto jmax = dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          result_coef(i, j) += coef(i, j);
        }
      }
      m_coefficients = std::move(result_coef);
    } else {
      for (std::size_t i = 0; i < other.dim(); ++i) {
        const auto jmax = other.dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          if constexpr (Add) {
            m_coefficients(i, j) += other.coef(i, j);
          } else {
            m_coefficients(i, j) -= other.coef(i, j);
          }
        }
      }
    }
    return *this;
  }
};

}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_POLYNOMIAL2D_HPP_
