// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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
// Author: Tommaso Vaccari <tommaso.vaccari@mail.polimi.it>

#ifndef VULPES_POLYNOMIALS_POLYNOMIAL1D_HPP_
#define VULPES_POLYNOMIALS_POLYNOMIAL1D_HPP_

#include <cstddef>
#include <ostream>
#include <vector>

#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace polynomial {

/**
 * @brief Template class to represent and operate on polynomials.
 *
 * This file contains the implementation of a polynomial class template
 * that supports various operations, including addition, subtraction,
 * multiplication, division, differentiation, integration, and more.
 */
template <typename T>
class Polynomial : public PolynomialBase<T, 1, Polynomial<T>> {
 public:
  /**
   * @brief Default constructor. Constructs a polynomial with a zero term
   */
  explicit Polynomial() : m_coefficients{0} {}

  /**
   * @brief Constructor. Constructs a polynomial with a given size
   */
  explicit Polynomial(std::size_t size) : m_coefficients(size) {}

  /**
   * @brief Constructs a polynomial with the given coefficients.
   *
   * @param coeffs Vector of coefficients, where the i-th element represents the
   * coefficient of the x^i term.
   */
  explicit Polynomial(const std::vector<T>& coeffs) : m_coefficients(coeffs) {
    trim();
  }

  auto& data() { return m_coefficients; }
  const auto& data() const { return m_coefficients; }

  /**
   * @brief Returns the degree of the polynomial.
   *
   * @return The degree of the polynomial.
   */
  std::size_t degree() const { return m_coefficients.size() - 1; }

  /**
   * @brief Returns the number of the monomials.
   *
   * @return The size of the underlying buffer.
   */
  constexpr std::size_t size() const { return m_coefficients.size(); }

  /**
   * @brief Accesses the coefficient of the x^i term.
   *
   * @param i The index of the coefficient to access.
   * @return The const reference to coefficient of the x^i term
   */
  const T& operator[](std::size_t i) const { return m_coefficients[i]; }

  /**
   * @brief Accesses the coefficient of the x^i term.
   *
   * @param i The index of the coefficient to access.
   * @return The const reference to coefficient of the x^i term
   */
  const T& coef(std::size_t i) const { return m_coefficients[i]; }

  /**
   * @brief Accesses the coefficient of the x^i term.
   *
   * @param i The index of the coefficient to access.
   * @return The reference to coefficient of the x^i term
   */
  T& coef(std::size_t i) { return m_coefficients[i]; }

  /**
   * @brief Computes the derivative of the polynomial.
   *
   * @return A new polynomial representing the derivative of the current
   * polynomial.
   */
  Polynomial<T> derivative() const {
    Polynomial<T> der_poly = *this;
    der_poly.derivative_();
    return der_poly;
  }

  /**
   * @brief Computes the derivative of the polynomial.
   *
   * @return A new polynomial representing the derivative of the current
   * polynomial.
   */
  Polynomial<T> derivative(std::size_t component) const {
    assert(component == 0);
    return derivative();
  }

  /**
   * @brief Computes the derivative of the polynomial.
   *
   * @return A new polynomial representing the derivative of the current
   * polynomial.
   */
  Eigen::Vector<Polynomial<T>, 1> gradient() const {
    return Eigen::Vector<Polynomial<T>, 1>{derivative()};
  }

  /**
   * @brief Computes the derivative of the polynomial in place.
   *
   * This function modifies the current polynomial to be its derivative.
   */
  void derivative_() {
    if (m_coefficients.size() == 1) {
      m_coefficients[0] = T(0);
      return;
    }
    for (std::size_t i = 1; i < m_coefficients.size(); ++i) {
      m_coefficients[i - 1] = m_coefficients[i] * T(i);
    }
    m_coefficients.resize(m_coefficients.size() - 1);
  }

  /**
   * @brief Computes the definite integral of the polynomial between two bounds.
   *
   * @param left The lower bound of the integration.
   * @param right The upper bound of the integration.
   * @return The definite integral of the polynomial between `left` and `right`.
   */
  T integrate(const T& left, const T& right) const {
    const auto primitive_inst = primitive();
    return primitive_inst.evaluate(right) - primitive_inst.evaluate(left);
  }

  /**
   * @brief Computes the indefinite integral (primitive) of the polynomial.
   *
   * @param c The constant of integration.
   * @return A new polynomial representing the indefinite integral of the
   * current polynomial.
   */
  Polynomial<T> primitive(const T& c = T(0)) const {
    Polynomial<T> prim_poly = *this;
    prim_poly.primitive_(c);
    return prim_poly;
  }

  /**
   * @brief Computes the indefinite integral (primitive) of the polynomial in
   * place.
   *
   * @param ordinate The ordinate (x-value) for which the integral at that point
   * should equal the target_value.
   * @param target_value The target value of the integral at the given ordinate.
   *
   * @note The method is not well-defined for integral point types.
   *       Ensure T is not an integral type.
   */
  void primitive_(const T& ordinate = T(0), const T& target_value = T(0)) {
    static_assert(
        !std::is_integral_v<T>,
        "Primitive is not well defined for integral polynomial types");
    m_coefficients.push_back(m_coefficients.back() / m_coefficients.size());
    for (std::size_t i = m_coefficients.size() - 2; i > 0; --i) {
      m_coefficients[i] = m_coefficients[i - 1] / T(i);
    }
    const auto ordinate_value = ordinate == T(0) ? T(0) : evaluate(ordinate);
    m_coefficients[0] = target_value - ordinate_value;
  }

  /**
   * @brief Evaluates the polynomial at a given point using Horner's method.
   *
   * Horner's method is used to efficiently evaluate the polynomial of degree
   * \f$ n \f$ at a given point \f$ x \f$. The polynomial:
   * \f[
   * P(x) = a_n x^n + a_{n-1} x^{n-1} + \dots + a_1 x + a_0
   * \f]
   * is rewritten using Horner's rule as:
   * \f[
   * P(x) = (((a_n x + a_{n-1}) x + a_{n-2}) x + \dots + a_1) x + a_0
   * \f]
   * This reduces the number of multiplications needed to evaluate the
   * polynomial.
   *
   * @param x The point at which to evaluate the polynomial.
   * @return The value of the polynomial at the point `x`.
   */
  T evaluate(const T& x) const {
    if (m_coefficients.size() == 1) {
      return m_coefficients[0];
    }
    T result = m_coefficients.back();
    for (std::size_t i = m_coefficients.size() - 2; i > 0; --i) {
      result = result * x + m_coefficients[i];
    }
    result = result * x + m_coefficients[0];
    return result;
  }

  T evaluate(const Eigen::Vector<T, 1>& x) const { return evaluate(x[0]); }
  T evaluate(const T* x) const { return evaluate(x[0]); }

  T integrate(
      const Eigen::Map<Eigen::Vector<T, -1>>& monomial_integrals) const {
    assert(m_coefficients.size() <= monomial_integrals.size());
    T integral = 0.0;
    for (std::size_t i = 0; i < m_coefficients.size(); ++i) {
      integral += m_coefficients[i] * monomial_integrals[i];
    }
    return integral;
  }

  /**
   * @brief Substitutes another polynomial into the current polynomial.
   *
   * @param poly The polynomial to substitute into the current polynomial.
   * @return A new polynomial resulting from the substitution.
   */
  Polynomial<T> substitute(const Polynomial<T>& poly) const {
    if (m_coefficients.size() == 1) {
      return poly;
    }
    Polynomial<T> result({m_coefficients.back()});
    for (std::size_t i = m_coefficients.size() - 2; i > 0; --i) {
      result = result * poly + m_coefficients[i];
    }
    result = result * poly + m_coefficients[0];
    return result;
  }

  /**
   * @brief Converts the underlying type of the polynomial's coefficients to
   * another type.
   *
   * @tparam U The target type to which the coefficients should be converted.
   * @return A new polynomial with the coefficients converted to type U.
   */
  template <typename U>
  Polynomial<U> to() const {
    std::vector<U> new_coefficients;
    for (const auto& curr_coef : m_coefficients) {
      new_coefficients.push_back(vmath::to<U>(curr_coef));
    }
    return Polynomial<U>(new_coefficients);
  }

  /**
   * @brief Adds another polynomial to the current polynomial in place.
   *
   * @param other The polynomial to add.
   * @return A reference to the current polynomial after addition.
   */
  Polynomial<T>& operator+=(const Polynomial<T>& other) {
    if (other.m_coefficients.size() > m_coefficients.size()) {
      m_coefficients.resize(other.m_coefficients.size(), T(0));
    }

    for (std::size_t i = 0; i < other.m_coefficients.size(); ++i) {
      m_coefficients[i] += other.m_coefficients[i];
    }

    trim();
    return *this;
  }

  /**
   * @brief Subtracts another polynomial from the current polynomial in place.
   *
   * @param other The polynomial to subtract.
   * @return A reference to the current polynomial after subtraction.
   */
  Polynomial<T>& operator-=(const Polynomial<T>& other) {
    if (other.m_coefficients.size() > m_coefficients.size()) {
      m_coefficients.resize(other.m_coefficients.size(), T(0));
    }

    for (std::size_t i = 0; i < other.m_coefficients.size(); ++i) {
      m_coefficients[i] -= other.m_coefficients[i];
    }

    trim();
    return *this;
  }

  /**
   * @brief Multiplies the current polynomial by another polynomial in place.
   *
   * @param other The polynomial to multiply with.
   * @return A reference to the current polynomial after multiplication.
   */
  Polynomial<T>& operator*=(const Polynomial<T>& other) {
    std::vector<T> result(
        m_coefficients.size() + other.m_coefficients.size() - 1, T(0));

    for (std::size_t i = 0; i < m_coefficients.size(); ++i) {
      for (std::size_t j = 0; j < other.m_coefficients.size(); ++j) {
        result[i + j] += m_coefficients[i] * other.m_coefficients[j];
      }
    }

    m_coefficients = result;
    trim();
    return *this;
  }

  /**
   * @brief Multiplies the polynomial by a scalar in place.
   *
   * @param scalar The scalar to multiply with.
   * @return A reference to the current polynomial after multiplication.
   */
  Polynomial<T>& operator*=(const T& scalar) {
    for (std::size_t i = 0; i < m_coefficients.size(); ++i) {
      m_coefficients[i] *= scalar;
    }
    return *this;
  }

  /**
   * @brief Divides the polynomial by a scalar in place.
   *
   * @param scalar The scalar to divide by.
   * @return A reference to the current polynomial after division.
   *
   * @note The method is not well-defined for integral point types.
   *       Ensure T is not an integral type.
   */
  Polynomial<T>& operator/=(const T& scalar) {
    static_assert(
        !std::is_integral_v<T>,
        "Division is not well defined for integral polynomial types");
    for (std::size_t i = 0; i < m_coefficients.size(); ++i) {
      m_coefficients[i] /= scalar;
    }
    return *this;
  }

  /**
   * @brief Divides one polynomial by another, updating the quotient and
   * remainder.
   *
   * @param divisor The polynomial to divide by.
   * @param quotient The quotient polynomial (output).
   * @param remainder The remainder polynomial (output).
   *
   * @note The method is not well-defined for integral point types.
   *       Ensure T is not an integral type.
   */
  static void divide(
      const Polynomial<T>& divisor,
      Polynomial<T>& quotient,
      Polynomial<T>& remainder) {
    static_assert(
        !std::is_integral_v<T>,
        "Division is not well defined for integral polynomial types");
    assert(divisor.m_coefficients.size() > 0);

    const auto is_zero = [](const Polynomial<T>& p) {
      return p.m_coefficients.empty() ||
             (p.m_coefficients.size() == 1 && p.m_coefficients[0] == T(0));
    };

    while (!is_zero(remainder) && remainder.degree() >= divisor.degree()) {
      const std::size_t degree_diff = remainder.degree() - divisor.degree();
      T leading_coeff =
          remainder.m_coefficients.back() / divisor.m_coefficients.back();

      std::vector<T> term(degree_diff + 1, T(0));
      term.back() = leading_coeff;

      Polynomial<T> term_poly(term);
      quotient += term_poly;
      remainder -= (term_poly * divisor);
      remainder.trim();
    }
  }

  /**
   * @brief Computes the remainder of dividing the current polynomial by another
   * polynomial in place.
   *
   * @param divisor The polynomial to divide by.
   * @return A reference to the current polynomial after computing the
   * remainder.
   */
  Polynomial<T>& operator%=(const Polynomial<T>& divisor) {
    Polynomial<T> quotient;
    Polynomial<T>::divide(divisor, quotient, *this);
    return *this;
  }

  /**
   * @brief Divides the current polynomial by another polynomial in place.
   *
   * @param divisor The polynomial to divide by.
   * @return A reference to the current polynomial after division.
   */
  Polynomial<T>& operator/=(const Polynomial<T>& divisor) {
    Polynomial<T> remainder = *this;
    m_coefficients.resize(1);
    m_coefficients[0] = T(0);
    Polynomial<T>::divide(divisor, *this, remainder);
    return *this;
  }

  /**
   * @brief Friend function to compute the remainder of dividing one polynomial
   * by another.
   *
   * @param lhs The left-hand side polynomial.
   * @param rhs The right-hand side polynomial.
   * @return A new polynomial representing the remainder when `lhs` is divided
   * by `rhs`.
   */
  friend Polynomial<T> operator/(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs /= rhs;
    return lhs;
  }

  /**
   * @brief Friend function to compute the remainder of dividing one polynomial
   * by another.
   *
   * @param lhs The left-hand side polynomial.
   * @param rhs The right-hand side polynomial.
   * @return A new polynomial representing the remainder when `lhs` is divided
   * by `rhs`.
   */
  friend Polynomial<T> operator%(Polynomial<T> lhs, const Polynomial<T>& rhs) {
    lhs %= rhs;
    return lhs;
  }

  /**
   * @brief Compares two polynomials for equality.
   *
   * @param lhs The left-hand side polynomial.
   * @param rhs The right-hand side polynomial.
   * @return `true` if the two polynomials are equal, `false` otherwise.
   */
  friend bool operator==(const Polynomial<T>& lhs, const Polynomial<T>& rhs) {
    return lhs.m_coefficients == rhs.m_coefficients;
  }

  /**
   * @brief Friend function to output a polynomial to an output stream.
   *
   * @param os The output stream.
   * @param poly The polynomial to output.
   * @return The output stream after outputting the polynomial.
   */
  friend std::ostream& operator<<(std::ostream& os, const Polynomial<T>& poly) {
    for (std::size_t j = 0; j <= poly.degree(); ++j) {
      const auto i = poly.degree() - j;
      if (poly[i] != T(0)) {
        if (i < poly.degree()) {
          if (poly[i] > 0) {
            os << " +";
          } else {
            os << " ";
          }
        }
        if (i == 0 || poly[i] != T(1)) {
          os << poly[i];
        }
        if (i > 0) {
          os << "x";
        }
        if (i > 1) {
          os << "^" << i;
        }
      }
    }
    return os;
  }

 protected:
  /**
   * @brief Vector storing the coefficients of the polynomial.
   */
  std::vector<T> m_coefficients;

  /**
   * @brief Removes leading zeros from the coefficients vector.
   *
   * This function trims the polynomial by removing any leading zeros from the
   * coefficients vector, ensuring the polynomial's degree is correctly
   * represented.
   */
  void trim() {
    while (m_coefficients.size() > 1 && m_coefficients.back() == T(0)) {
      m_coefficients.pop_back();
    }
    if (m_coefficients.size() == 0) {
      m_coefficients.push_back(T(0));
    }
  }
};

/**
 * @brief Builds a set of Legendre polynomials up to a given degree.
 *
 * The Legendre polynomials \f$ P_n(x) \f$ are generated using the recurrence
 * relation (Bonnet formula):
 * \f[
 * P_{n+1}(x) = \frac{(2n+1) \cdot x \cdot P_n(x) - n \cdot P_{n-1}(x)}{n+1}
 * \f]
 * with the initial conditions:
 * \f[
 * P_0(x) = 1, \quad P_1(x) = x
 * \f]
 *
 * @tparam T The type of the coefficients in the polynomials.
 * @param deg The degree up to which Legendre polynomials should be built.
 * @return A vector containing the Legendre polynomials from degree 0 to `deg`.
 */
template <typename T>
std::vector<Polynomial<T>> buildLegendrePolynomials(std::size_t deg) {
  std::vector<Polynomial<T>> legendre_polynomials;
  const Polynomial<T> one(std::vector<T>{1});
  legendre_polynomials.push_back(one);
  if (deg == 0) {
    return legendre_polynomials;
  }
  legendre_polynomials.push_back(Polynomial<T>({0, 1}));

  const Polynomial<T> X({0, 1});
  for (std::size_t n = 1; n < deg + 1; n++) {
    const auto& Pn_1 = legendre_polynomials[n - 1];
    const auto& Pn = legendre_polynomials[n];
    T coef1 = 2 * n + 1;
    T coef2 = n;
    legendre_polynomials.push_back(coef1 * X * Pn - coef2 * Pn_1);
    legendre_polynomials.back() /= T(n + 1);
  }
  return legendre_polynomials;
}

}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_POLYNOMIAL1D_HPP_
