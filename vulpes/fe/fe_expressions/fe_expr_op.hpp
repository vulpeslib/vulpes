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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_OP_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_OP_HPP_

#include <algorithm>
#include <type_traits>

#include "vulpes/fe/fe_expressions/fe_expr_base.hpp"

namespace vulpes {
namespace fe {

namespace internal {
// Helper struct for when FeSpaceType is not void
template <typename T, typename = void>
struct PolynomialTypeHelper {
  using type = std::decay_t<decltype(T{0}.getBasis()[0])>;
};

// Specialization for when FeSpaceType is void
template <typename T>
struct PolynomialTypeHelper<T, std::enable_if_t<std::is_same_v<T, void>>> {
  using type = void;
};
}  // namespace internal

// While I would like to avoid macros as much as possible this is a lot of
// boilerplate to copy and paste on each binary expression.
// Inheritance is out of the possibilities because it is needed to inherit
// directly from the base class to solve at compile time the `decltype(auto)`
// with the CRTP
#define FE_EXPRESSION_BINARY_IMPL(Dim, E1, E2)                              \
 public:                                                                    \
  static constexpr bool is_leaf = false;                                    \
  static constexpr uint8_t is_bilinear = E1::is_bilinear | E2::is_bilinear; \
  static_assert(                                                            \
      std::is_same_v<typename E1::FeSpaceType, void> ||                     \
      std::is_same_v<typename E2::FeSpaceType, void> ||                     \
      std::is_same_v<typename E1::FeSpaceType, typename E2::FeSpaceType>);  \
  using FeSpaceType = std::conditional_t<                                   \
      std::is_same_v<typename E1::FeSpaceType, void>,                       \
      typename E2::FeSpaceType, typename E1::FeSpaceType>;                  \
  constexpr const auto& feSpace() const {                                   \
    if constexpr (std::is_same_v<FeSpaceType, void>) {                      \
      /* this is always false, see static assert */                         \
      return nullptr;                                                       \
    } else if constexpr (std::is_same_v<typename E1::FeSpaceType, void>) {  \
      return m_v.feSpace();                                                 \
    } else {                                                                \
      return m_u.feSpace();                                                 \
    }                                                                       \
  }                                                                         \
  using PolynomialType = internal::PolynomialTypeHelper<FeSpaceType>::type; \
  static constexpr std::size_t k_index_begin =                              \
      std::min(E1::k_index_begin, E2::k_index_begin);                       \
  static constexpr std::size_t k_index_end =                                \
      std::max(E1::k_index_end, E2::k_index_end);                           \
  constexpr UpdateFlagsType computeUpdateFlags() const {                    \
    return m_u.computeUpdateFlags() | m_v.computeUpdateFlags();             \
  }                                                                         \
  constexpr bool precompute(                                                \
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {  \
    return m_u.precompute(fe_values, cells) &&                              \
           m_v.precompute(fe_values, cells);                                \
  }                                                                         \
                                                                            \
 protected:                                                                 \
  typename std::conditional_t<E1::is_leaf, const E1&, const E1> m_u;        \
  typename std::conditional_t<E2::is_leaf, const E2&, const E2> m_v;

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionInner
    : public FeExpressionBase<Dim, FeExpressionInner<Dim, E1, E2>> {
  FE_EXPRESSION_BINARY_IMPL(Dim, E1, E2)
 public:
  FeExpressionInner(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<J, I>(fe_values, j, i, q));
    using TypeEvalV = decltype(m_v.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else if constexpr (
        std::is_arithmetic_v<std::decay_t<TypeEvalU>> &&
        std::is_arithmetic_v<std::decay_t<TypeEvalV>>) {
      return m_u.template evaluate<J, I>(fe_values, j, i, q) *
             m_v.template evaluate<J, I>(fe_values, j, i, q);
    } else {
      return m_u.template evaluate<J, I>(fe_values, j, i, q)
          .cwiseProduct(m_v.template evaluate<J, I>(fe_values, j, i, q))
          .sum();
    }
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    // TODO: implement general case with different number of cols
    using TypeU =
        std::decay_t<decltype(m_u.evaluatePoly(fe_values, j, i, bi, bj))>;
    using TypeV =
        std::decay_t<decltype(m_v.evaluatePoly(fe_values, j, i, bi, bj))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      return m_v.evaluatePoly(fe_values, j, i, bi, bj).transpose().eval();
    } else if constexpr (std::is_same_v<void, TypeV>) {
      return m_u.evaluatePoly(fe_values, j, i, bi, bj).transpose().eval();
    } else {
      const auto [pu, pv] = internal::lift_to_same_space(
          m_u.evaluatePoly(fe_values, j, i, bi, bj),
          m_v.evaluatePoly(fe_values, j, i, bi, bj));
      using PolyLiftedType = decltype(pu)::Scalar;
      // on different rows we have different spatial components
      // on different cols we have different sum components of the final result
      // e.g. if we have u * v + inner(grad(u), grad(v))
      // the u * v and inner(grad(u), grad(v)) have different transformation
      // when mapping the integral from the reference element to the physical
      // space, thus, we keep each different addend of the sum on different cols
      assert(pu.rows() == pv.rows());
      if ((pu.cols() == pv.cols()) && (pu.cols() == 1)) {
        return Eigen::Matrix<PolyLiftedType, 1, -1>{
            pu.cwiseProduct(pv).reshaped()};
      } else {
        // for ex. this is the case of inner(sigma * grad(u), grad(v))
        // where sigma is a dim x dim tensor
        return Eigen::Matrix<PolyLiftedType, 1, -1>{
            internal::cartesian_hcat(pu, pv).reshaped()};
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    const auto cu = m_u.evaluatePolyCoef(mapping, fe_values, bi, bj);
    const auto cv = m_v.evaluatePolyCoef(mapping, fe_values, bi, bj);
    assert(cu.rows() == cv.rows());
    if ((cu.cols() == cv.cols()) && (cu.cols() == 1)) {
      return Eigen::Matrix<double, 1, -1>{(cu.cwiseProduct(cv)).transpose()};
    } else {
      return Eigen::Matrix<double, 1, -1>{
          internal::cartesian_hcat(cu, cv).reshaped()};
    }
  }
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionInner<Dim, FeExpressionU, FeExpressionV> inner(
    const FeExpressionBase<Dim, FeExpressionU>& u,
    const FeExpressionBase<Dim, FeExpressionV>& v) {
  return FeExpressionInner<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU*>(&u),
      *static_cast<const FeExpressionV*>(&v));
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionOuter
    : public FeExpressionBase<Dim, FeExpressionOuter<Dim, E1, E2>> {
  FE_EXPRESSION_BINARY_IMPL(Dim, E1, E2)
 public:
  FeExpressionOuter(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<J, I>(fe_values, j, i, q));
    using TypeEvalV = decltype(m_v.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else {
      return m_u.template evaluate<J, I>(fe_values, j, i, q) *
             m_v.template evaluate<J, I>(fe_values, j, i, q).transpose();
    }
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    using TypeU =
        std::decay_t<decltype(m_u.evaluatePoly(fe_values, j, i, bi, bj))>;
    using TypeV =
        std::decay_t<decltype(m_v.evaluatePoly(fe_values, j, i, bi, bj))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      const auto pv = m_v.evaluatePoly(fe_values, j, i, bi, bj);
      const Eigen::Index nrows = pv.rows();
      using PolyType = typename TypeV::Scalar;
      Eigen::Matrix<PolyType, -1, -1> result(nrows * nrows, pv.cols());
      for (Eigen::Index k = 0; k < pv.cols(); ++k) {
        result.col(k) = pv.col(k).transpose().replicate(nrows, 1).reshaped();
      }
      return result;
    } else if constexpr (std::is_same_v<void, TypeV>) {
      const auto pu = m_u.evaluatePoly(fe_values, j, i, bi, bj);
      const Eigen::Index nrows = pu.rows();
      using PolyType = typename TypeU::Scalar;
      Eigen::Matrix<PolyType, -1, -1> result(nrows * nrows, pu.cols());
      for (Eigen::Index k = 0; k < pu.cols(); ++k) {
        result.col(k) = pu.col(k).replicate(1, nrows).reshaped();
      }
      return result;
    } else {
      const auto [pu, pv] = internal::lift_to_same_space(
          m_u.evaluatePoly(fe_values, j, i, bi, bj),
          m_v.evaluatePoly(fe_values, j, i, bi, bj));
      assert(pu.rows() == pv.rows());
      const Eigen::Index nrows = pu.rows();
      using PolyLiftType = decltype(pu)::Scalar;
      Eigen::Matrix<PolyLiftType, -1, -1> result(
          nrows * nrows, pu.cols() * pv.cols());
      Eigen::Index idx = 0;
      for (Eigen::Index ki = 0; ki < pu.cols(); ++ki) {
        for (Eigen::Index kj = 0; kj < pv.cols(); ++kj) {
          result.col(idx++) = (pu.col(ki) * pv.col(kj).transpose()).reshaped();
        }
      }
      return result;
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    const auto cu = m_u.evaluatePolyCoef(mapping, fe_values, bi, bj);
    const auto cv = m_v.evaluatePolyCoef(mapping, fe_values, bi, bj);
    assert(cu.rows() == cv.rows());
    const Eigen::Index nrows = cu.rows();
    Eigen::Matrix<double, -1, -1> result(nrows * nrows, cu.cols() * cv.cols());
    Eigen::Index idx = 0;
    for (Eigen::Index i = 0; i < cu.cols(); ++i) {
      for (Eigen::Index j = 0; j < cv.cols(); ++j) {
        result.col(idx++) = (cu.col(i) * cv.col(j).transpose()).reshaped();
      }
    }
    return result;
  }
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionOuter<Dim, FeExpressionU, FeExpressionV> outer(
    const FeExpressionBase<Dim, FeExpressionU>& u,
    const FeExpressionBase<Dim, FeExpressionV>& v) {
  return FeExpressionOuter<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU*>(&u),
      *static_cast<const FeExpressionV*>(&v));
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionProduct
    : public FeExpressionBase<Dim, FeExpressionProduct<Dim, E1, E2>> {
  FE_EXPRESSION_BINARY_IMPL(Dim, E1, E2)
 public:
  FeExpressionProduct(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<J, I>(fe_values, j, i, q));
    using TypeEvalV = decltype(m_v.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else {
      return m_u.template evaluate<J, I>(fe_values, j, i, q) *
             m_v.template evaluate<J, I>(fe_values, j, i, q);
    }
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    using TypeU =
        std::decay_t<decltype(m_u.evaluatePoly(fe_values, j, i, bi, bj))>;
    using TypeV =
        std::decay_t<decltype(m_v.evaluatePoly(fe_values, j, i, bi, bj))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      // constant * v
      return m_v.evaluatePoly(fe_values, j, i, bi, bj);
    } else if constexpr (std::is_same_v<void, TypeV>) {
      // u * constant
      return m_u.evaluatePoly(fe_values, j, i, bi, bj);
    } else {
      auto [pu, pv] = internal::lift_to_same_space(
          m_u.evaluatePoly(fe_values, j, i, bi, bj),
          m_v.evaluatePoly(fe_values, j, i, bi, bj));
      using LiftedPolyType = decltype(pu)::Scalar;
      using ResultType = Eigen::Matrix<LiftedPolyType, -1, -1>;
      if ((pu.rows() == pv.rows()) && (pu.rows() == 1)) {
        // product between scalars
        return ResultType{internal::cartesian_hcat(pu, pv)};
      } else if ((pu.rows() == pv.rows() * pv.rows()) && (pv.rows() > 1)) {
        // matvec product
        const Eigen::Index nrows = pv.rows();
        Eigen::Map<ResultType> rpu(pu.data(), nrows, nrows * pu.cols());
        assert(rpu.size() == pu.size());
        // transpose nrows x nrows blocks to simulate mat vec product
        // indeed the cartesian hcat is a col-by-col prod
        // while the mat vec is row-by-col prod
        for (Eigen::Index k = 0; k < pu.cols(); ++k) {
          rpu.block(0, k * nrows, nrows, nrows).transposeInPlace();
        }
        auto tmp = internal::cartesian_hcat(rpu, pv);
        // transpose nrows x nrows blocks to simulate mat vec product
        for (Eigen::Index k = 0; k < pu.cols(); ++k) {
          tmp.block(0, k * nrows, nrows, nrows).transposeInPlace();
        }
        return ResultType{tmp};
      } else {
        // TODO: implement
        // - mat mat product
        // - vec (row) mat product
        assert(false);
        return ResultType{};
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    auto cu = m_u.evaluatePolyCoef(mapping, fe_values, bi, bj);
    auto cv = m_v.evaluatePolyCoef(mapping, fe_values, bi, bj);
    if ((cu.rows() == cv.rows()) && (cu.rows() == 1)) {
      // product between scalars
      return Eigen::MatrixXd{internal::cartesian_hcat(cu, cv)};
    } else if ((cu.rows() == cv.rows() * cv.rows()) && (cv.rows() > 1)) {
      // matvec product
      const Eigen::Index nrows = cv.rows();
      using ReshapedTypeU = Eigen::Matrix<double, -1, -1>;
      Eigen::Map<ReshapedTypeU> rcu(cu.data(), nrows, nrows * cu.cols());
      assert(rcu.size() == cu.size());
      // transpose nrows x nrows blocks to simulate mat vec product
      // indeed the cartesian hcat is a col-by-col prod
      // while the mat vec is row-by-col prod
      for (Eigen::Index k = 0; k < cu.cols(); ++k) {
        rcu.block(0, k * nrows, nrows, nrows).transposeInPlace();
      }
      auto tmp = internal::cartesian_hcat(rcu, cv);
      // transpose nrows x nrows blocks to simulate mat vec product
      for (Eigen::Index k = 0; k < cu.cols(); ++k) {
        tmp.block(0, k * nrows, nrows, nrows).transposeInPlace();
      }
      return Eigen::MatrixXd{tmp};
    } else {
      // TODO: implement
      // - mat mat product
      // - vec (row) mat product
      assert(false);
      return Eigen::MatrixXd{};
    }
  }
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionProduct<Dim, FeExpressionU, FeExpressionV> operator*(
    const FeExpressionBase<Dim, FeExpressionU>& u,
    const FeExpressionBase<Dim, FeExpressionV>& v) {
  return FeExpressionProduct<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU*>(&u),
      *static_cast<const FeExpressionV*>(&v));
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionSum
    : public FeExpressionBase<Dim, FeExpressionSum<Dim, E1, E2>> {
  FE_EXPRESSION_BINARY_IMPL(Dim, E1, E2)
 public:
  FeExpressionSum(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<J, I>(fe_values, j, i, q));
    using TypeEvalV = decltype(m_v.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> && std::is_same_v<TypeEvalV, void>) {
      return void();
    } else if constexpr (std::is_same_v<TypeEvalU, void>) {
      return m_v.template evaluate<J, I>(fe_values, j, i, q);
    } else if constexpr (std::is_same_v<TypeEvalV, void>) {
      return m_u.template evaluate<J, I>(fe_values, j, i, q);
    } else {
      return m_u.template evaluate<J, I>(fe_values, j, i, q) +
             m_v.template evaluate<J, I>(fe_values, j, i, q);
    }
  }

  constexpr std::size_t computeOrder() const {
    return std::max(m_u.computeOrder(), m_v.computeOrder());
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    return internal::hcat(
        m_u.evaluatePoly(fe_values, j, i, bi, bj),
        m_v.evaluatePoly(fe_values, j, i, bi, bj));
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return internal::hcat(
        m_u.evaluatePolyCoef(mapping, fe_values, bi, bj),
        m_v.evaluatePolyCoef(mapping, fe_values, bi, bj));
  }
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionSum<Dim, FeExpressionU, FeExpressionV> operator+(
    const FeExpressionBase<Dim, FeExpressionU>& u,
    const FeExpressionBase<Dim, FeExpressionV>& v) {
  return FeExpressionSum<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU*>(&u),
      *static_cast<const FeExpressionV*>(&v));
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionDifference
    : public FeExpressionBase<Dim, FeExpressionDifference<Dim, E1, E2>> {
  FE_EXPRESSION_BINARY_IMPL(Dim, E1, E2)
 public:
  FeExpressionDifference(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<J, I>(fe_values, j, i, q));
    using TypeEvalV = decltype(m_v.template evaluate<J, I>(fe_values, j, i, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> && std::is_same_v<TypeEvalV, void>) {
      return void();
    } else if constexpr (std::is_same_v<TypeEvalU, void>) {
      return -m_v.template evaluate<J, I>(fe_values, j, i, q);
    } else if constexpr (std::is_same_v<TypeEvalV, void>) {
      return m_u.template evaluate<J, I>(fe_values, j, i, q);
    } else {
      return m_u.template evaluate<J, I>(fe_values, j, i, q) -
             m_v.template evaluate<J, I>(fe_values, j, i, q);
    }
  }

  constexpr std::size_t computeOrder() const {
    return std::max(m_u.computeOrder(), m_v.computeOrder());
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t bi,
      std::size_t bj) const {
    return internal::hcat(
        m_u.evaluatePoly(fe_values, j, i, bi, bj),
        -m_v.evaluatePoly(fe_values, j, i, bi, bj));
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return internal::hcat(
        m_u.evaluatePolyCoef(mapping, fe_values, bi, bj),
        m_v.evaluatePolyCoef(mapping, fe_values, bi, bj));
  }
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionDifference<Dim, FeExpressionU, FeExpressionV> operator-(
    const FeExpressionBase<Dim, FeExpressionU>& u,
    const FeExpressionBase<Dim, FeExpressionV>& v) {
  return FeExpressionDifference<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU*>(&u),
      *static_cast<const FeExpressionV*>(&v));
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_OP_HPP_
