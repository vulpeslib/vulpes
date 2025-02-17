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

#ifndef VULPES_POLYNOMIALS_POLYNOMIAL3D_HPP_
#define VULPES_POLYNOMIALS_POLYNOMIAL3D_HPP_

#include <cstddef>
#include <ostream>
#include <vector>
#include <utility>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace polynomial {

/**
 * @brief Template class to represent and operate on polynomials in 3D.
 *
 * This file contains the implementation of a polynomial class template
 * that supports various operations, including addition, subtraction,
 * multiplication, division, differentiation, integration, and more.
 *
 * @tparam IsSpaceP: select if the polynomial belongs to P space or Q space for
 * optimized storage
 *
 * @note The class is optimized for dense storage, meaning that it is adapt to
 * cases where most of the coefficients are different from zero.
 */
template <typename T, bool IsSpaceP = true>
class Polynomial3D : public PolynomialBase<T, 3, Polynomial3D<T, IsSpaceP>> {
 public:
  Polynomial3D() : m_coefficients(0) {}
  explicit Polynomial3D(std::size_t size) : m_coefficients(size) {}

  constexpr std::size_t dim() const { return m_coefficients.dim(); }
  constexpr std::size_t order() const { return m_coefficients.dim() - 1; }

  const T& coef(std::size_t i, std::size_t j, std::size_t k) const {
    return m_coefficients(i, j, k);
  }
  T& coef(std::size_t i, std::size_t j, std::size_t k) {
    return m_coefficients(i, j, k);
  }

  auto& data() { return m_coefficients; }
  const auto& data() const { return m_coefficients; }

  /**
   * @brief Computes the gradient of the polynomial.
   *
   * @return A new vector of polynomials representing the gradient of the
   * current polynomial.
   */
  Eigen::Vector<Polynomial3D<T, IsSpaceP>, 3> gradient() const {
    return Eigen::Vector<Polynomial3D<T, IsSpaceP>, 3>{
        derivative(0), derivative(1), derivative(2)};
  }

  /**
   * @brief Computes the derivative of the polynomial.
   *
   * @return A new polynomial representing the derivative of the current
   * polynomial.
   */
  Polynomial3D<T, IsSpaceP> derivative(std::size_t component) const {
    assert(component < 3);
    Polynomial3D<T, IsSpaceP> result(dim());
    if (component == 0) {
      for (std::size_t i = 1; i < dim(); ++i) {
        const auto jmax = dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          const auto kmax = dim() - IsSpaceP * (i + j);
          for (std::size_t k = 0; k < kmax; ++k) {
            result.coef(i - 1, j, k) = coef(i, j, k) * T(i);
          }
        }
      }

    } else if (component == 1) {
      for (std::size_t i = 0; i < dim(); ++i) {
        const auto jmax = dim() - IsSpaceP * i;
        for (std::size_t j = 1; j < jmax; ++j) {
          const auto kmax = dim() - IsSpaceP * (i + j);
          for (std::size_t k = 0; k < kmax; ++k) {
            result.coef(i, j - 1, k) = coef(i, j, k) * T(j);
          }
        }
      }
    } else {
      for (std::size_t i = 0; i < dim(); ++i) {
        const auto jmax = dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          const auto kmax = dim() - IsSpaceP * (i + j);
          for (std::size_t k = 1; k < kmax; ++k) {
            result.coef(i, j, k - 1) = coef(i, j, k) * T(k);
          }
        }
      }
    }
    return result;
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
   * @brief Evaluation of the polynomial with Horner's rule
   */
  T evaluate(const Eigen::Vector<T, 3>& x) const { return evaluate(x.data()); }

  /**
   * @brief Evaluation of the polynomial with Horner's rule in a point passed as
   * a raw buffer
   */
  T evaluate(const T* x) const {
    // WARNING: this is not thread safe
    static std::vector<T> partial_eval_yz;
    static std::vector<T> partial_eval_x;
    if (partial_eval_x.size() < dim()) {
      partial_eval_yz.resize(dim() * dim());
      partial_eval_x.resize(dim());
    }

    // Step 1: Evaluate in z for each (i,j)
    for (std::size_t i = 0; i < dim(); ++i) {
      const auto jmax = dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        T Q_ij = T(0);
        const auto kmax = dim() - IsSpaceP * (i + j);
        for (std::size_t k = kmax - 1; k > 0; --k) {
          Q_ij = Q_ij * x[2] + m_coefficients(i, j, k);
        }
        partial_eval_yz[i * dim() + j] = Q_ij * x[2] + m_coefficients(i, j, 0);
      }
    }

    // Step 2: Evaluate in y for each i
    for (std::size_t i = 0; i < dim(); ++i) {
      T Q_i = T(0);
      const auto jmax = dim() - IsSpaceP * i;
      for (std::size_t j = jmax - 1; j > 0; --j) {
        Q_i = Q_i * x[1] + partial_eval_yz[i * dim() + j];
      }
      partial_eval_x[i] = Q_i * x[1] + partial_eval_yz[i * dim()];
    }

    // Step 3: Final evaluation in x
    T result = T(0);
    for (std::size_t i = dim() - 1; i > 0; --i) {
      result = result * x[0] + partial_eval_x[i];
    }
    return result * x[0] + partial_eval_x[0];
  }

  /**
   * @brief Cast the polynomial to a different coefficient type
   */
  template <typename U>
  Polynomial3D<U, IsSpaceP> to() const {
    Polynomial3D<U, IsSpaceP> result(dim());
    std::transform(
        m_coefficients.begin(), m_coefficients.end(), result.data().begin(),
        vmath::to<U, T>);
    return result;
  }

  Polynomial3D<T, IsSpaceP>& operator+=(
      const Polynomial3D<T, IsSpaceP>& other) {
    return add_<true>(other);
  }

  Polynomial3D<T, IsSpaceP>& operator-=(
      const Polynomial3D<T, IsSpaceP>& other) {
    return add_<false>(other);
  }

  Polynomial3D<T, IsSpaceP>& operator*=(
      const Polynomial3D<T, IsSpaceP>& other) {
    std::size_t new_dim = dim() + other.dim();
    decltype(m_coefficients) new_coeffs(new_dim);

    for (std::size_t i = 0; i < dim(); ++i) {
      const auto jmax = dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        const auto kmax = dim() - IsSpaceP * (i + j);
        for (std::size_t k = 0; k < kmax; ++k) {
          for (std::size_t l = 0; l < other.dim(); ++l) {
            const auto mmax = other.dim() - IsSpaceP * l;
            for (std::size_t m = 0; m < mmax; ++m) {
              const auto nmax = other.dim() - IsSpaceP * (l + m);
              for (std::size_t n = 0; n < nmax; ++n) {
                new_coeffs(i + l, j + m, k + n) +=
                    coef(i, j, k) * other.coef(l, m, n);
              }
            }
          }
        }
      }
    }

    m_coefficients = std::move(new_coeffs);
    return *this;
  }

  Polynomial3D<T, IsSpaceP>& operator*=(const T& scalar) {
    std::transform(
        m_coefficients.begin(), m_coefficients.end(), m_coefficients.begin(),
        [&](const auto& val) { return val * scalar; });
    return *this;
  }

  friend std::ostream& operator<<(std::ostream& os, const Polynomial3D& poly) {
    for (std::size_t i = 0; i < poly.dim(); ++i) {
      const auto jmax = poly.dim() - IsSpaceP * i;
      for (std::size_t j = 0; j < jmax; ++j) {
        const auto kmax = poly.dim() - IsSpaceP * (i + j);
        for (std::size_t k = 0; k < kmax; ++k) {
          if (poly.m_coefficients(i, j, k) != T(0)) {
            if (i > 0 || j > 0 || k > 0) {
              os << " + ";
            }
            os << poly.m_coefficients(i, j, k);
            if (i > 0) {
              os << "x^" << i;
            }
            if (j > 0) {
              os << "y^" << j;
            }
            if (k > 0) {
              os << "z^" << k;
            }
          }
        }
      }
    }
    return os;
  }

 protected:
  datastructure::TetraTensor<IsSpaceP, false, T, std::size_t> m_coefficients;

  /**
   * @brief add or subtract two polynomials depending of template parameter
   */
  template <bool Add>
  Polynomial3D<T, IsSpaceP>& add_(const Polynomial3D<T, IsSpaceP>& other) {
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
          const auto kmax = dim() - IsSpaceP * (i + j);
          for (std::size_t k = 0; k < kmax; ++k) {
            result_coef(i, j, k) += coef(i, j, k);
          }
        }
      }
      m_coefficients = std::move(result_coef);
    } else {
      for (std::size_t i = 0; i < other.dim(); ++i) {
        const auto jmax = other.dim() - IsSpaceP * i;
        for (std::size_t j = 0; j < jmax; ++j) {
          const auto kmax = other.dim() - IsSpaceP * (i + j);
          for (std::size_t k = 0; k < kmax; ++k) {
            if constexpr (Add) {
              m_coefficients(i, j, k) += other.coef(i, j, k);
            } else {
              m_coefficients(i, j, k) -= other.coef(i, j, k);
            }
          }
        }
      }
    }
    return *this;
  }
};
}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_POLYNOMIAL3D_HPP_
