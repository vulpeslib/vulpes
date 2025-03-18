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

#ifndef VULPES_POLYNOMIALS_SPARSE_POLYNOMIAL_HPP_
#define VULPES_POLYNOMIALS_SPARSE_POLYNOMIAL_HPP_

#include <cstddef>
#include <ostream>
#include <set>
#include <utility>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace polynomial {

/**
 * @brief Template class to represent and operate on polynomials in nD.
 *
 * The class is able to handle also polynomials that are sum/difference
 * of scaled monomials, this comes particularly handy in VEM.
 *
 * The monomials are stored in a SmallVector, ensuring static allocation for a
 * small number of monomials.
 *
 * This file contains the implementation of a polynomial class template
 * that supports various operations, including addition, subtraction,
 * multiplication, division, differentiation, integration, and more.
 *
 * @note The class is optimized for sparse storage, meaning that it is adapt to
 * cases where most of the coefficients are zero.
 */
template <std::size_t Dim, typename IndexType, typename CoefType, bool IsScaled>
class SparsePolynomial
    : public PolynomialBase<
          CoefType,
          Dim,
          SparsePolynomial<Dim, IndexType, CoefType, IsScaled>> {
 public:
  inline static constexpr std::size_t dim = Dim;

  using MonomialType = monomial::Monomial<Dim, IndexType, CoefType, IsScaled>;

  SparsePolynomial() = default;

  /**
   * @brief Construct a sparse polynomial with one constant monomial with given
   * coefficient, that is a constant
   */
  explicit SparsePolynomial(const CoefType& coef)
      : m_monomials({MonomialType{coef}}) {};

  /**
   * @brief Construct a sparse polynomial with a single monomial
   */
  explicit SparsePolynomial(const MonomialType& coef) : m_monomials({coef}) {
    updateMaxExp();
  };

  /**
   * @brief Construct a sparse polynomial as a tensor product of Dim 1D
   * polynomials
   *
   * @note Since this is a sparse structure, this is effective if the 1D
   * polynomials have at least few zeros.
   */
  explicit SparsePolynomial(
      const std::array<const Polynomial<CoefType>*, Dim>& polynomials) {
    std::array<std::size_t, Dim> sizes;
    std::size_t size_nd = 1;
    for (std::size_t d = 0; d < Dim; ++d) {
      sizes[d] = polynomials[d]->size();
      size_nd *= sizes[d];
    }
    // loop on each element of the cartesian product
    for (std::size_t i = 0; i < size_nd; ++i) {
      // get the list of indices
      std::array<std::size_t, Dim> idxs;
      // this is like writing `i` in radix
      std::size_t idx = i;
      CoefType monomial_coef = CoefType(1);
      for (std::size_t d = 0; d < Dim; ++d) {
        idxs[d] = idx % sizes[d];
        monomial_coef *= (*polynomials[d])[idxs[d]];
        idx /= sizes[d];
      }
      if (monomial_coef != CoefType(0)) {
        m_monomials.emplace_back(idxs, monomial_coef);
      }
    }
    updateMaxExp();
  }

  CoefType evaluate(const Eigen::Vector<CoefType, Dim>& point) const {
    return evaluate(point.data());
  }

  CoefType evaluate(const CoefType* point) const {
    CoefType result = CoefType(0);
    for (const auto& monomial : m_monomials) {
      result += monomial.evaluate(point);
    }
    return result;
  }

  template <std::size_t IntegralDim, std::size_t EvalDim>
  CoefType evaluateAndIntegrate(
      const std::array<std::size_t, IntegralDim>& integral_idxs,
      const datastructure::
          SimplexDataView<IntegralDim, true, CoefType, std::size_t>&
              monomial_integrals,
      const std::array<std::size_t, EvalDim>& eval_idxs,
      const CoefType* val_ptr) const {
    static_assert(IntegralDim + EvalDim == Dim);
    // cache table of evaluations powers
    Eigen::Matrix<CoefType, EvalDim, -1> eval_table(EvalDim, m_max_exp + 1);
    eval_table.col(0) = Eigen::Vector<CoefType, EvalDim>::Ones();
    eval_table.col(1) = Eigen::Map<Eigen::Vector<CoefType, EvalDim>>(val_ptr);
    for (Eigen::Index i = 2; i < eval_table.cols(); ++i) {
      eval_table.col(i) =
          eval_table.col(i - 1).array() * eval_table.col(1).array();
    }
    // evaluate/integrate all monomials
    CoefType integral = 0.0;
    for (const auto& monomial : m_monomials) {
      CoefType monomial_integral = monomial.m_coefficient;
      // integrate part
      if constexpr (IntegralDim == 1) {
        monomial_integral *=
            monomial_integrals[monomial.m_exponent[integral_idxs[0]]];
      } else if constexpr (IntegralDim == 2) {
        monomial_integral *= monomial_integrals(
            monomial.m_exponent[integral_idxs[0]],
            monomial.m_exponent[integral_idxs[1]]);
      } else if constexpr (IntegralDim == 3) {
        monomial_integral *= monomial_integrals(
            monomial.m_exponent[integral_idxs[0]],
            monomial.m_exponent[integral_idxs[1]],
            monomial.m_exponent[integral_idxs[2]]);
      } else {
        static_assert(Dim * 0 && "NotImplemented");
      }
      // evaluate part
      for (std::size_t d = 0; d < EvalDim; ++d) {
        monomial_integral *=
            eval_table(eval_idxs[d], monomial.m_exponent[eval_idxs[d]]);
      }
      integral += monomial_integral;
    }
    return integral;
  }

  CoefType integrate(
      const datastructure::SimplexDataView<Dim, true, CoefType, std::size_t>&
          monomial_integrals) const {
    assert(m_monomials.size() <= monomial_integrals.numel());
    CoefType integral = 0.0;
    for (const auto& monomial : m_monomials) {
      if constexpr (Dim == 1) {
        integral +=
            monomial.m_coefficient * monomial_integrals[monomial.m_exponent[0]];
      } else if constexpr (Dim == 2) {
        integral +=
            monomial.m_coefficient *
            monomial_integrals(monomial.m_exponent[0], monomial.m_exponent[1]);
      } else if constexpr (Dim == 3) {
        integral += monomial.m_coefficient * monomial_integrals(
                                                 monomial.m_exponent[0],
                                                 monomial.m_exponent[1],
                                                 monomial.m_exponent[2]);
      } else {
        static_assert(Dim * 0 && "NotImplemented");
      }
    }
    return integral;
  }

  SparsePolynomial derivative(std::size_t component) const {
    SparsePolynomial result;
    for (const auto& monomial : m_monomials) {
      const auto monomial_der = monomial.derivative(component);
      if (!monomial_der.empty()) {
        result.m_monomials.push_back(monomial_der);
      }
    }
    return result;
  }

  auto& data() { return m_monomials; }
  const auto& data() const { return m_monomials; }

  Eigen::Vector<SparsePolynomial, Dim> gradient() const {
    Eigen::Vector<SparsePolynomial, Dim> result;
    for (std::size_t d = 0; d < Dim; ++d) {
      result[d] = this->derivative(d);
    }
    return result;
  }

  void updateMaxExp() {
    IndexType m_max_exp = 0;
    for (const auto& m : m_monomials) {
      auto it = std::max_element(m.exp().cbegin(), m.exp().cend());
      m_max_exp = std::max(m_max_exp, *it);
    }
  }

  SparsePolynomial<Dim * 3, IndexType, CoefType, IsScaled>
  applyCartesianMapping() const {
    using SparsePolynomial1D =
        SparsePolynomial<3, IndexType, CoefType, IsScaled>;
    using MonomialType1D = SparsePolynomial1D::MonomialType;
    // table of (ax + b)^n
    static std::vector<SparsePolynomial1D> table_1d_linear;
    // init static table
    if (table_1d_linear.size() == 0) {
      table_1d_linear.push_back(SparsePolynomial1D{1});
      // (ax + b)
      static SparsePolynomial1D linear_1d;
      linear_1d.data().push_back(
          MonomialType1D{std::array<IndexType, 3>{1, 1, 0}, 1});
      linear_1d.data().push_back(
          MonomialType1D{std::array<IndexType, 3>{0, 0, 1}, 1});
      table_1d_linear.push_back(linear_1d);
    }
    // update the table
    IndexType max_exp = 0;
    for (const auto& m : m_monomials) {
      auto it = std::max_element(m.exp().cbegin(), m.exp().cend());
      max_exp = std::max(max_exp, *it);
    }
    for (std::size_t i = table_1d_linear.size(); i <= max_exp; ++i) {
      table_1d_linear.push_back(table_1d_linear.back() * table_1d_linear[1]);
    }
    // make the product
    SparsePolynomial<Dim * 3, IndexType, CoefType, IsScaled> result;
    for (const auto& m : m_monomials) {
      auto prod = SparsePolynomial{m.coef()}.template liftDimension<Dim, Dim>();
      // constexpr for loop -> for(d = 0; d < Dim; ++d)
      [&]<std::size_t... d>(std::index_sequence<d...>) {
        ((prod *= table_1d_linear[m.exp()[d]]
                      .template liftDimension<3 * d, 3 * (Dim - 1 - d)>()),
         ...);
      }(std::make_index_sequence<Dim>{});
      for (const auto& m : prod.data()) {
        result.data().push_back(m);
      }
    }
    // permute the indexes so to have first all the initial variables
    // then the diagonal of the jacobian and then the translation
    if constexpr (Dim == 1) {
      result.permuteVariables({1, 0, 2});
    } else if constexpr (Dim == 2) {
      result.permuteVariables({1, 4, 0, 3, 2, 5});
    } else if constexpr (Dim == 3) {
      result.permuteVariables({1, 4, 7, 0, 3, 6, 2, 5, 8});
    } else {
      static_assert(Dim * 0 && "NotImplemented Error");
    }
    return result;
  }

  template <std::size_t PreDim, std::size_t PostDim>
  SparsePolynomial<Dim + PreDim + PostDim, IndexType, CoefType, IsScaled>
  liftDimension() const {
    constexpr auto OutDim = Dim + PreDim + PostDim;
    using OutMonomial =
        monomial::Monomial<OutDim, IndexType, CoefType, IsScaled>;
    SparsePolynomial<OutDim, IndexType, CoefType, IsScaled> result;
    std::array<IndexType, OutDim> exponent = {0};
    for (const auto& m : m_monomials) {
      std::copy(m.exp().cbegin(), m.exp().cend(), exponent.begin() + PreDim);
      result.data().push_back(OutMonomial{exponent, m.coef()});
    }
    return result;
  }

  void permuteVariables(const std::array<std::size_t, Dim>& permutation) {
    std::array<IndexType, Dim> tmp_exp;
    for (auto& m : m_monomials) {
      for (std::size_t d = 0; d < Dim; ++d) {
        tmp_exp[d] = m.exp()[permutation[d]];
      }
      m.m_exponent = tmp_exp;
    }
  }

  /**
   * @brief Cast the polynomial to a different underlying type
   */
  template <typename U>
  SparsePolynomial<Dim, IndexType, U, IsScaled> to() const {
    SparsePolynomial<Dim, IndexType, U, IsScaled> result;
    for (const auto& monomial : m_monomials) {
      result.data().push_back(monomial.template to<U>());
    }
    return result;
  }

  SparsePolynomial& operator+=(const SparsePolynomial& other) {
    return add<true>(other);
  }

  SparsePolynomial& operator-=(const SparsePolynomial& other) {
    return add<false>(other);
  }

  /**
   * @brief Multiplication by another polynomial
   *
   * @warning this might be expensive if the sparse polynomial has many
   * monomials
   */
  SparsePolynomial& operator*=(const SparsePolynomial& other) {
    decltype(m_monomials) result_monomials;
    for (const auto& monomial1 : m_monomials) {
      for (const auto& monomial2 : other.m_monomials) {
        // Multiply the coefficients
        CoefType new_coef = monomial1.m_coefficient * monomial2.m_coefficient;
        std::array<IndexType, Dim> new_exponent;
        for (std::size_t i = 0; i < Dim; ++i) {
          new_exponent[i] = monomial1.m_exponent[i] + monomial2.m_exponent[i];
        }
        // We need to check if the monomial already exists (if not scaled)
        if constexpr (IsScaled) {
          result_monomials.emplace_back(new_exponent, new_coef);
        } else {
          // WARNING
          // Linear search for merging, worth only if polynomial has few values
          bool found = false;
          for (auto& existing_monomial : result_monomials) {
            if (existing_monomial.m_exponent == new_exponent) {
              existing_monomial.m_coefficient += new_coef;
              found = true;
              break;
            }
          }
          // If no existing monomial was found, add the new monomial to the
          // result
          if (!found) {
            result_monomials.emplace_back(new_exponent, new_coef);
          }
        }
      }
    }

    m_monomials = std::move(result_monomials);
    return *this;
  }

  SparsePolynomial& operator*=(const CoefType& scalar) {
    for (auto& monomial : m_monomials) {
      monomial.m_coefficient *= scalar;
    }
    return *this;
  }

  friend std::ostream& operator<<(
      std::ostream& os, const SparsePolynomial& polynomial) {
    os << "SparsePolynomial {\n";
    for (const auto& monomial : polynomial.m_monomials) {
      os << "  " << monomial << "\n";
    }
    os << "}";
    return os;
  }

  /**
   * @brief Equality operator
   *
   * @warning very expensive, the monomials are put in a std::set
   */
  friend bool operator==(
      const SparsePolynomial& lhs, const SparsePolynomial& rhs) {
    const std::set<MonomialType> lhs_set(
        lhs.m_monomials.begin(), lhs.m_monomials.end());
    const std::set<MonomialType> rhs_set(
        rhs.m_monomials.begin(), rhs.m_monomials.end());
    return lhs_set == rhs_set;
  }

 protected:
  /**
   * @brief Sum or subtract two sparse polynomials
   */
  template <bool IsAddition>
  SparsePolynomial& add(const SparsePolynomial& other) {
    for (const auto& other_monomial : other.m_monomials) {
      if constexpr (IsScaled) {
        m_monomials.push_back(other_monomial);
      } else {
        bool found = false;
        for (auto& monomial : m_monomials) {
          if (monomial.m_exponent == other_monomial.m_exponent) {
            if constexpr (IsAddition) {
              monomial.m_coefficient += other_monomial.m_coefficient;
            } else {
              monomial.m_coefficient -= other_monomial.m_coefficient;
            }
            found = true;
            break;
          }
        }
        if (!found) {
          if constexpr (IsAddition) {
            m_monomials.push_back(other_monomial);
          } else {
            auto negated_monomial = other_monomial;
            negated_monomial.m_coefficient = -negated_monomial.m_coefficient;
            m_monomials.push_back(negated_monomial);
          }
        }
      }
    }
    return *this;
  }

  IndexType m_max_exp = 0;
  static inline constexpr std::size_t CacheSize =
      (Dim > 3) * 4 + (Dim <= 3) * 64;
  datastructure::SmallVector<MonomialType, CacheSize> m_monomials;
};

}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_SPARSE_POLYNOMIAL_HPP_
