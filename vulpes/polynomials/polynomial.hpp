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

#ifndef VULPES_POLYNOMIALS_POLYNOMIAL_HPP_
#define VULPES_POLYNOMIALS_POLYNOMIAL_HPP_

#include <cstddef>
#include <ostream>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace polynomial {

/**
 * @brief Base template class for a general polynomial
 *
 * There are two main kind of polynomials depending of their storage: dense and
 * sparse. Dense ones are available in 1D, 2D, and 3D. Sparse one are available
 * in any dimension.
 */
template <typename T, std::size_t Dim, typename Polynomial>
class PolynomialBase {
 public:
  /**
   * @brief Evaluate the polynomial in a given point passed as a row array
   */
  T evaluate(const T* x) const { return self()->evaluate(x); }
  /**
   * @brief Evaluate the polynomial in a given point
   */
  T evaluate(const Eigen::Vector<T, Dim>& x) const {
    return self()->evaluate(x);
  }
  /**
   * @brief Integrate the polynomial given the monomials integrals
   */
  template <bool SimplexData>
  T integrate(
      const datastructure::SimplexDataView<Dim, SimplexData, T, std::size_t>&
          monomial_integrals) const {
    return self()->integrate(monomial_integrals);
  }
  /**
   * @brief Compute the gradient of the polynomial
   */
  Eigen::Vector<Polynomial, Dim> gradient() const { return self()->gradient(); }
  /**
   * @brief Compute the derivative of the polynomial
   */
  Polynomial derivative(std::size_t component) const {
    return self()->derivative(component);
  }
  /**
   * @brief Compute the primitive of the polynomial
   */
  Polynomial primitive(std::size_t component) const {
    return self()->primitive(component);
  }

  Polynomial& operator+=(const Polynomial& other) { return (*self()) += other; }
  Polynomial& operator-=(const Polynomial& other) { return (*self()) -= other; }
  Polynomial& operator*=(const Polynomial& other) { return (*self()) *= other; }
  Polynomial& operator*=(const T& scalar) { return (*self()) *= scalar; }
  friend Polynomial operator+(Polynomial lhs, const Polynomial& rhs) {
    return lhs += rhs;
  }
  friend Polynomial operator-(Polynomial lhs, const Polynomial& rhs) {
    return lhs -= rhs;
  }
  friend Polynomial operator*(Polynomial lhs, const Polynomial& rhs) {
    return lhs *= rhs;
  }
  friend Polynomial operator*(const T& lhs, Polynomial rhs) {
    return rhs *= lhs;
  }
  friend Polynomial operator*(Polynomial lhs, const T& rhs) {
    return lhs *= rhs;
  }

 protected:
  Polynomial* self() { return static_cast<Polynomial*>(this); }
  const Polynomial* self() const {
    return static_cast<const Polynomial*>(this);
  }
};

}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_POLYNOMIAL_HPP_
