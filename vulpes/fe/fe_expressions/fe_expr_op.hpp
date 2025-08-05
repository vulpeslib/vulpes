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

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_OP_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_OP_HPP_

#include <algorithm>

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

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<I, J>(fe_values, i, j, q));
    using TypeEvalV = decltype(m_v.template evaluate<I, J>(fe_values, i, j, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else {
      return m_u.template evaluate<I, J>(fe_values, i, j, q)
          .cwiseProduct(m_v.template evaluate<I, J>(fe_values, i, j, q))
          .sum();
    }
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    // TODO: implement general case with different number of cols
    using TypeU =
        std::decay_t<decltype(m_u.evaluatePoly(fe_values, i, j, bi, bj))>;
    using TypeV =
        std::decay_t<decltype(m_v.evaluatePoly(fe_values, i, j, bi, bj))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      return m_v.evaluatePoly(fe_values, i, j, bi, bj).transpose().eval();
    } else if constexpr (std::is_same_v<void, TypeV>) {
      return m_u.evaluatePoly(fe_values, i, j, bi, bj).transpose().eval();
    } else {
      static_assert(
          static_cast<int>(TypeU::RowsAtCompileTime) ==
          static_cast<int>(TypeV::RowsAtCompileTime));
      constexpr auto Rows = TypeU::RowsAtCompileTime;
      constexpr auto ColsU = TypeU::ColsAtCompileTime;
      constexpr auto ColsV = TypeV::ColsAtCompileTime;
      const auto [pu, pv] = internal::lift_to_same_space(
          m_u.evaluatePoly(fe_values, i, j, bi, bj),
          m_v.evaluatePoly(fe_values, i, j, bi, bj));
      using PolyLiftedType = decltype(pu)::Scalar;
      // on different rows we have different spatial components
      // on different cols we have different sum components of the final result
      // e.g. if we have u * v + inner(grad(u), grad(v))
      // the u * v and inner(grad(u), grad(v)) have different transformation
      // when mapping the integral from the reference element to the physical
      // space, thus, we keep each different addend of the sum on different cols
      if constexpr (
          (static_cast<int>(ColsU) == static_cast<int>(ColsV)) &&
          (ColsU == 1)) {
        return Eigen::Matrix<PolyLiftedType, 1, Rows>{
            pu.cwiseProduct(pv).reshaped()};
      } else {
        // for ex. this is the case of inner(sigma * grad(u), grad(v))
        // where sigma is a dim x dim tensor
        return Eigen::Matrix<PolyLiftedType, 1, Rows * ColsU * ColsV>{
            internal::cartesian_hcat(pu, pv).reshaped()};
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    const auto coef_u = m_u.evaluatePolyCoef(mapping, fe_values, bi, bj);
    const auto coef_v = m_v.evaluatePolyCoef(mapping, fe_values, bi, bj);
    using TypeU = std::decay_t<decltype(coef_u)>;
    using TypeV = std::decay_t<decltype(coef_v)>;
    constexpr Eigen::Index RowsU = TypeU::RowsAtCompileTime;
    constexpr Eigen::Index RowsV = TypeV::RowsAtCompileTime;
    static_assert(RowsU == RowsV);
    constexpr Eigen::Index ColsU = TypeU::ColsAtCompileTime;
    constexpr Eigen::Index ColsV = TypeV::ColsAtCompileTime;
    if constexpr ((ColsU == ColsV) && (ColsU == 1)) {
      return Eigen::Matrix<double, 1, RowsU>{
          (coef_u.cwiseProduct(coef_v)).transpose()};
    } else {
      return Eigen::Matrix<double, 1, RowsU * ColsU * ColsV>{
          internal::cartesian_hcat(coef_u, coef_v).reshaped()};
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

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<I, J>(fe_values, i, j, q));
    using TypeEvalV = decltype(m_v.template evaluate<I, J>(fe_values, i, j, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else {
      return m_u.template evaluate<I, J>(fe_values, i, j, q) *
             m_v.template evaluate<I, J>(fe_values, i, j, q).transpose();
    }
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    using TypeU =
        std::decay_t<decltype(m_u.evaluatePoly(fe_values, i, j, bi, bj))>;
    using TypeV =
        std::decay_t<decltype(m_v.evaluatePoly(fe_values, i, j, bi, bj))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      static_assert(TypeV::ColsAtCompileTime == 1);
      return Eigen::Vector<typename TypeV::Scalar, Dim * Dim>{
          m_v.evaluatePoly(fe_values, i, j, bi, bj)
              .transpose()
              .replicate(Dim, 1)
              .reshaped()};
    } else if constexpr (std::is_same_v<void, TypeV>) {
      static_assert(TypeU::ColsAtCompileTime == 1);
      return Eigen::Vector<typename TypeU::Scalar, Dim * Dim>{
          m_u.evaluatePoly(fe_values, i, j, bi, bj)
              .replicate(1, Dim)
              .reshaped()};
    } else {
      static_assert(TypeU::ColsAtCompileTime == TypeV::ColsAtCompileTime);
      static_assert(TypeU::RowsAtCompileTime == TypeV::RowsAtCompileTime);
      static_assert(TypeU::ColsAtCompileTime == 1);
      constexpr auto Rows = TypeU::RowsAtCompileTime;
      constexpr auto Cols = TypeU::ColsAtCompileTime;
      const auto [pu, pv] = internal::lift_to_same_space(
          m_u.evaluatePoly(fe_values, i, j, bi, bj),
          m_v.evaluatePoly(fe_values, i, j, bi, bj));
      using PolyLiftedType = decltype(pu)::Scalar;
      return Eigen::Vector<PolyLiftedType, Rows * Rows>{
          (pu * pv.transpose()).reshaped()};
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    using TypeU = std::decay_t<decltype(m_u.evaluatePolyCoef(
        mapping, fe_values, bi, bj))>;
    constexpr auto NU = TypeU::RowsAtCompileTime;
    using TypeV = std::decay_t<decltype(m_v.evaluatePolyCoef(
        mapping, fe_values, bi, bj))>;
    constexpr auto NV = TypeV::RowsAtCompileTime;
    static_assert(TypeU::RowsAtCompileTime == Dim);
    static_assert(TypeV::RowsAtCompileTime == Dim);
    static_assert(TypeU::ColsAtCompileTime == 1);
    static_assert(TypeV::ColsAtCompileTime == 1);
    return Eigen::Vector<double, NU * NV>{
        (m_u.evaluatePolyCoef(mapping, fe_values, bi, bj) *
         m_v.evaluatePolyCoef(mapping, fe_values, bi, bj).transpose())
            .reshaped()};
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

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<I, J>(fe_values, i, j, q));
    using TypeEvalV = decltype(m_v.template evaluate<I, J>(fe_values, i, j, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else {
      return m_u.template evaluate<I, J>(fe_values, i, j, q) *
             m_v.template evaluate<I, J>(fe_values, i, j, q);
    }
  }

  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    using TypeU =
        std::decay_t<decltype(m_u.evaluatePoly(fe_values, i, j, bi, bj))>;
    using TypeV =
        std::decay_t<decltype(m_v.evaluatePoly(fe_values, i, j, bi, bj))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      // constant * v
      return m_v.evaluatePoly(fe_values, i, j, bi, bj);
    } else if constexpr (std::is_same_v<void, TypeV>) {
      // u * constant
      return m_u.evaluatePoly(fe_values, i, j, bi, bj);
    } else {
      auto [pu, pv] = internal::lift_to_same_space(
          m_u.evaluatePoly(fe_values, i, j, bi, bj),
          m_v.evaluatePoly(fe_values, i, j, bi, bj));
      using TypeU = std::decay_t<decltype(pu)>;
      using TypeV = std::decay_t<decltype(pv)>;
      constexpr Eigen::Index RowsU = TypeU::RowsAtCompileTime;
      constexpr Eigen::Index RowsV = TypeV::RowsAtCompileTime;
      if constexpr ((RowsU == RowsV) && (RowsU == 1)) {
        // product between scalars
        return internal::cartesian_hcat(pu, pv);
      } else if constexpr ((RowsU == Dim * Dim) && (RowsV == Dim)) {
        // matvec product
        using PolynomialType = TypeU::Scalar;
        constexpr Eigen::Index ColsU = TypeU::ColsAtCompileTime;
        using ReshapedTypeU = Eigen::Matrix<PolynomialType, Dim, Dim * ColsU>;
        Eigen::Map<ReshapedTypeU> rpu(pu.data());
        assert(rpu.size() == pu.size());
        // transpose Dim x Dim blocks to simulate mat vec product
        // indeed the cartesian hcat is a col-by-col prod
        // while the mat vec is row-by-col prod
        for (Eigen::Index k = 0; k < ColsU; ++k) {
          rpu.template block<Dim, Dim>(0, k * Dim).transposeInPlace();
        }
        auto tmp = internal::cartesian_hcat(rpu, pv);
        // transpose Dim x Dim blocks to simulate mat vec product
        for (Eigen::Index k = 0; k < ColsU; ++k) {
          tmp.template block<Dim, Dim>(0, k * Dim).transposeInPlace();
        }
        return tmp;
      } else {
        // TODO: implement vec mat product
        static_assert(Dim * 0);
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
    using TypeU = std::decay_t<decltype(cu)>;
    using TypeV = std::decay_t<decltype(cv)>;
    constexpr Eigen::Index RowsU = TypeU::RowsAtCompileTime;
    constexpr Eigen::Index RowsV = TypeV::RowsAtCompileTime;
    if constexpr ((RowsU == RowsV) && (RowsU == 1)) {
      // product between scalars
      return internal::cartesian_hcat(cu, cv);
    } else if constexpr ((RowsU == Dim * Dim) && (RowsV == Dim)) {
      // matvec product
      constexpr Eigen::Index ColsU = TypeU::ColsAtCompileTime;
      using ReshapedTypeU = Eigen::Matrix<double, Dim, Dim * ColsU>;
      Eigen::Map<ReshapedTypeU> rcu(cu.data());
      assert(rcu.size() == cu.size());
      // transpose Dim x Dim blocks to simulate mat vec product
      // indeed the cartesian hcat is a col-by-col prod
      // while the mat vec is row-by-col prod
      for (Eigen::Index k = 0; k < ColsU; ++k) {
        rcu.template block<Dim, Dim>(0, k * Dim).transposeInPlace();
      }
      auto tmp = internal::cartesian_hcat(rcu, cv);
      // transpose Dim x Dim blocks to simulate mat vec product
      for (Eigen::Index k = 0; k < ColsU; ++k) {
        tmp.template block<Dim, Dim>(0, k * Dim).transposeInPlace();
      }
      return tmp;
    } else {
      // TODO: implement vec mat product
      static_assert(Dim * 0);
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

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<I, J>(fe_values, i, j, q));
    using TypeEvalV = decltype(m_v.template evaluate<I, J>(fe_values, i, j, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else if constexpr (std::is_same_v<TypeEvalU, void>) {
      return m_v.template evaluate<I, J>(fe_values, i, j, q);
    } else if constexpr (std::is_same_v<TypeEvalV, void>) {
      return m_u.template evaluate<I, J>(fe_values, i, j, q);
    } else {
      return m_u.template evaluate<I, J>(fe_values, i, j, q) +
             m_v.template evaluate<I, J>(fe_values, i, j, q);
    }
  }

  constexpr std::size_t computeOrder() const {
    return std::max(m_u.computeOrder(), m_v.computeOrder());
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    return internal::hcat(
        m_u.evaluatePoly(fe_values, i, j, bi, bj),
        m_v.evaluatePoly(fe_values, i, j, bi, bj));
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

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    using TypeEvalU = decltype(m_u.template evaluate<I, J>(fe_values, i, j, q));
    using TypeEvalV = decltype(m_v.template evaluate<I, J>(fe_values, i, j, q));
    if constexpr (
        std::is_same_v<TypeEvalU, void> || std::is_same_v<TypeEvalV, void>) {
      return void();
    } else if constexpr (std::is_same_v<TypeEvalU, void>) {
      return -m_v.template evaluate<I, J>(fe_values, i, j, q);
    } else if constexpr (std::is_same_v<TypeEvalV, void>) {
      return m_u.template evaluate<I, J>(fe_values, i, j, q);
    } else {
      return m_u.template evaluate<I, J>(fe_values, i, j, q) -
             m_v.template evaluate<I, J>(fe_values, i, j, q);
    }
  }

  constexpr std::size_t computeOrder() const {
    return std::max(m_u.computeOrder(), m_v.computeOrder());
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    return internal::hcat(
        m_u.evaluatePoly(fe_values, i, j, bi, bj),
        -m_v.evaluatePoly(fe_values, i, j, bi, bj));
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
