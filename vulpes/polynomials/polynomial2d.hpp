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

#ifndef VULPES_POLYNOMIALS_POLYNOMIAL2D_HPP_
#define VULPES_POLYNOMIALS_POLYNOMIAL2D_HPP_

#include <cstddef>
#include <ostream>
#include <vector>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace polynomial {

template <typename T, bool IsSpaceP = true>
class Polynomial2D : public PolynomialBase<T, 2, Polynomial2D<T, IsSpaceP>> {
 private:
  datastructure::TriMatrix<IsSpaceP, false, T, std::size_t> m_coefficients;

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
    Polynomial2D<T, IsSpaceP> der_poly = *this;
    der_poly.derivative_(component);
    return der_poly;
  }

  /**
   * @brief Computes the derivative of the polynomial.
   *
   * @return A new polynomial representing the derivative of the current
   * polynomial.
   */
  Eigen::Vector<Polynomial2D<T, IsSpaceP>, 2> gradient() const {
    return Eigen::Vector<Polynomial2D<T, IsSpaceP>, 2>{derivative(0),
                                                       derivative(1)};
  }

  /**
   * @brief Computes the derivative of the polynomial in place.
   *
   * This function modifies the current polynomial to be its derivative.
   */
  void derivative_(std::size_t component) {
    assert(component < 2);
    if (component == 0) {
      for (std::size_t i = 1; i < m_coefficients.dim(); ++i) {
        const auto jmax = m_coefficients.dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          m_coefficients(i - 1, j) = m_coefficients(i, j) * T(i);
        }
        m_coefficients(i - 1, jmax) = T(0);
      }
      m_coefficients(m_coefficients.dim() - 1, 0) = T(0);
    } else {
      for (std::size_t i = 0; i < m_coefficients.dim(); ++i) {
        const auto jmax = m_coefficients.dim() - IsSpaceP * i;
        for (std::size_t j = 1; j < jmax; ++j) {
          m_coefficients(i, j - 1) = m_coefficients(i, j) * T(j);
        }
        m_coefficients(i, jmax - 1) = T(0);
      }
      m_coefficients(0, m_coefficients.dim() - 1) = T(0);
    }
  }

  T evaluate(const Eigen::Vector<T, 2>& x) const {
    static std::vector<T> partial_eval;
    partial_eval.resize(m_coefficients.dim());

    // Step 1: Compute Q_i(y0) for each i using Horner's method in y
    for (std::size_t i = 0; i < m_coefficients.dim(); ++i) {
      T Q_i = T(0);
      const auto jmax = m_coefficients.dim() - IsSpaceP * i;
      for (std::size_t j = jmax - 1; j > 0; --j) {
        Q_i = Q_i * x[1] + m_coefficients(i, j);
      }
      partial_eval[i] = Q_i * x[1] + m_coefficients(i, 0);
    }

    // Step 2: Compute P(x0, y0) using Horner's method in x
    T eval = T(0);
    for (std::size_t i = m_coefficients.dim() - 1; i > 0; --i) {
      eval = eval * x[0] + partial_eval[i];
    }

    return eval * x[0] + partial_eval[0];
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
    Polynomial2D<U, IsSpaceP> result(m_coefficients.dim());
    std::transform(m_coefficients.begin(), m_coefficients.end(),
                   result.data().begin(), vmath::to<T, U>);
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
    if (m_coefficients.dim() < other.dim()) {
      auto result_coef = other.m_coefficients;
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
          m_coefficients(i, j) += other.coef(i, j);
        }
      }
    }
    return *this;
  }

  /**
   * @brief Subtracts another polynomial from the current polynomial in place.
   *
   * @param other The polynomial to subtract.
   * @return A reference to the current polynomial after subtraction.
   */
  Polynomial2D<T, IsSpaceP>& operator-=(
      const Polynomial2D<T, IsSpaceP>& other) {
    if (m_coefficients.dim() < other.dim()) {
      auto result_coef = other.m_coefficients;
      std::transform(result_coef.begin(), result_coef.end(),
                     result_coef.begin(), [](const auto& val) { return -val; });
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
          m_coefficients(i, j) -= other.coef(i, j);
        }
      }
    }
    return *this;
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
      const auto jmax = m_coefficients.dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        for (std::size_t k = 0; k < other.dim(); ++k) {
          const auto lmax = other.m_coefficients.dim() - IsSpaceP * k;
          for (std::size_t l = 0; l < lmax; ++l) {
            new_coeffs(i + k, j + l) += coef(i, j) * other.coef(k, l);
          }
        }
      }
    }

    m_coefficients = new_coeffs;
    return *this;
  }

  /**
   * @brief Multiplies the polynomial by a scalar in place.
   *
   * @param scalar The scalar to multiply with.
   * @return A reference to the current polynomial after multiplication.
   */
  Polynomial2D<T, IsSpaceP>& operator*=(const T& scalar) {
    std::transform(m_coefficients.begin(), m_coefficients.end(),
                   m_coefficients.begin(),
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
    for (std::size_t i = 0; i < poly.m_coefficients.dim(); ++i) {
      const auto jmax = poly.m_coefficients.dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        if (poly.m_coefficients(i, j) != T(0)) {
          if (i > 0 || j > 0) os << " + ";
          os << poly.m_coefficients(i, j);
          if (i > 0) os << "x^" << i;
          if (j > 0) os << "y^" << j;
        }
      }
    }
    return os;
  }
};

}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_POLYNOMIAL2D_HPP_
