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

#ifndef VULPES_FE_FE_EXPRESSION_HPP_
#define VULPES_FE_FE_EXPRESSION_HPP_

#include <algorithm>
#include <cstddef>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/utils/macros.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim>
using CellType = geometry::Cell<Dim, double, int32_t>;
template <std::size_t Dim>
using CellsType = std::vector<std::unique_ptr<CellType<Dim>>>;

template <std::size_t Dim, typename FeExpression>
class FeExpressionUnaryMinus;

enum IntegrationForm : uint8_t {
  IsNothing = 0,
  IsLinearTest = 1,
  IsLinearTrial = 2,
  IsBilinear = IsLinearTest | IsLinearTrial
};

namespace internal {
static inline VULPES_ALWAYS_INLINE auto hcat(const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyTypeU = typename TypeU::Scalar;
  constexpr int RowsU = TypeU::RowsAtCompileTime;
  constexpr int ColsU = TypeU::ColsAtCompileTime;
  static_assert(RowsU > 0);
  static_assert(ColsU > 0);
  using TypeV = std::decay_t<decltype(v)>;
  using PolyTypeV = typename TypeV::Scalar;
  constexpr int RowsV = TypeV::RowsAtCompileTime;
  constexpr int ColsV = TypeV::ColsAtCompileTime;
  static_assert(RowsV > 0);
  static_assert(ColsV > 0);
  static_assert(std::is_same_v<PolyTypeU, PolyTypeV>);
  static_assert(RowsU == RowsV);
  return Eigen::Matrix<PolyTypeU, RowsU, ColsU + ColsV>{
      (Eigen::Matrix<PolyTypeU, RowsU, ColsU + ColsV>() << u, v).finished()};
}

static inline VULPES_ALWAYS_INLINE auto cartesian_hcat(
    const auto& u, const auto& v) {
  using TypeU = std::decay_t<decltype(u)>;
  using PolyTypeU = typename TypeU::Scalar;
  constexpr int RowsU = TypeU::RowsAtCompileTime;
  constexpr int ColsU = TypeU::ColsAtCompileTime;
  static_assert(RowsU > 0);
  static_assert(ColsU > 0);

  using TypeV = std::decay_t<decltype(v)>;
  using PolyTypeV = typename TypeV::Scalar;
  constexpr int RowsV = TypeV::RowsAtCompileTime;
  constexpr int ColsV = TypeV::ColsAtCompileTime;
  static_assert(RowsV > 0);
  static_assert(ColsV > 0);
  static_assert(RowsU == RowsV);

  // one polynomial may be in higher dimension than the other
  // due to the cartesian mapping
  if constexpr (std::is_same_v<PolyTypeU, PolyTypeV>) {
    Eigen::Matrix<PolyTypeU, RowsU, ColsU * ColsV> result;
    Eigen::Index idx = 0;
    for (Eigen::Index i = 0; i < ColsU; ++i) {
      for (Eigen::Index j = 0; j < ColsV; ++j) {
        for (Eigen::Index k = 0; k < RowsU; ++k) {
          result(k, idx) = u(k, i) * v(k, j);
        }
        idx++;
      }
    }
    return Eigen::Matrix<PolyTypeU, RowsU, ColsU * ColsV>{result};
  } else {
    using PolyTypeFinal = std::conditional_t<
        (PolyTypeU::dim >= PolyTypeV::dim), PolyTypeU, PolyTypeV>;
    Eigen::Matrix<PolyTypeFinal, RowsU, ColsU * ColsV> result;

    Eigen::Index idx = 0;
    for (Eigen::Index i = 0; i < ColsU; ++i) {
      for (Eigen::Index j = 0; j < ColsV; ++j) {
        for (Eigen::Index k = 0; k < RowsU; ++k) {
          if constexpr (PolyTypeU::dim == PolyTypeV::dim) {
            result(k, idx) = u(k, i) * v(k, j);
          } else if constexpr (PolyTypeU::dim > PolyTypeV::dim) {
            result(k, idx) =
                u(k, i) *
                v(k, j).template liftDimension<0, 2 * PolyTypeV::dim>();
          } else {
            result(k, idx) =
                u(k, i).template liftDimension<0, 2 * PolyTypeU::dim>() *
                v(k, j);
          }
        }
        idx++;
      }
    }

    return Eigen::Matrix<PolyTypeFinal, RowsU, ColsU * ColsV>{result};
  }
}
}  // namespace internal

template <std::size_t Dim, typename FeExpression>
class FeExpressionBase {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsNothing;
  using FeSpaceType = void;

  constexpr const auto& feSpace() const { return self().feSpace(); }

  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    return self().evaluate(fe_values, i, j, q);
  }
  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    return self().evaluatePoly(fe_values, i, j);
  }
  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return self().evaluatePolyCoef(mapping);
  }
  constexpr UpdateFlagsType computeUpdateFlags() const {
    return self().computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return self().computeOrder(); }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return self().precompute(fe_values, cells);
  }

  FeExpressionUnaryMinus<Dim, FeExpression> operator-() const {
    return FeExpressionUnaryMinus<Dim, FeExpression>(self());
  }

 protected:
  const FeExpression& self() const {
    return static_cast<FeExpression const&>(*this);
  }
};

//////////////////////////////////////////////////////////////////////////////

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest = false>
class FeExpressionFunc
    : public FeExpressionBase<
          Dim,
          FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsTest ? IsLinearTest : IsLinearTrial;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  explicit constexpr FeExpressionFunc(const FeSpace& fe_space)
      : m_fe_space(fe_space) {};
  FeExpressionFunc(const FeExpressionFunc&) = delete;
  FeExpressionFunc& operator=(const FeExpressionFunc&) = delete;
  FeExpressionFunc(FeExpressionFunc&&) = delete;
  FeExpressionFunc& operator=(FeExpressionFunc&&) = delete;

  constexpr const FeSpace& feSpace() const { return m_fe_space; }

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        return fe_values.getShapeEval()(j, q);
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        return fe_values.getShapeEval()(i, q);
      } else {
        return void();
      }
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateValues; }
  constexpr std::size_t computeOrder() const { return m_fe_space.order(); }

  Eigen::Vector<PolynomialType, 1> evaluatePoly(
      const FeValues<Dim>&, std::size_t i, std::size_t j) const {
    if constexpr (IsTest) {
      return Eigen::Vector<PolynomialType, 1>{m_fe_space.getBasis()[j]};
    } else {
      return Eigen::Vector<PolynomialType, 1>{m_fe_space.getBasis()[i]};
    }
  }

  decltype(auto) evaluatePolyCoef(const auto&) const {
    return Eigen::Vector<double, 1>{1.0};
  }
  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const FeSpace& m_fe_space;
};

template <
    typename FeSpace,
    std::size_t IndexBegin = 0,
    std::size_t IndexEnd = 1>
using TrialFunction =
    FeExpressionFunc<IndexBegin, IndexEnd, FeSpace::dim, FeSpace, false>;

template <
    typename FeSpace,
    std::size_t IndexBegin = 0,
    std::size_t IndexEnd = 1>
using TestFunction =
    FeExpressionFunc<IndexBegin, IndexEnd, FeSpace::dim, FeSpace, true>;

//////////////////////////////////////////////////////////////////////////////

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest = false>
class FeExpressionGradFunc
    : public FeExpressionBase<
          Dim,
          FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsTest ? IsLinearTest : IsLinearTrial;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  explicit FeExpressionGradFunc(
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w)
      : m_w(w) {}

  constexpr const auto& feSpace() const { return m_w.feSpace(); }

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        return fe_values.getGradEval()(j, q);
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        return fe_values.getGradEval()(i, q);
      } else {
        return void();
      }
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateGradients;
  }
  constexpr std::size_t computeOrder() const {
    return m_w.computeOrder() > 0 ? m_w.computeOrder() - 1 : 0;
  }

  Eigen::Vector<PolynomialType, Dim> evaluatePoly(
      const FeValues<Dim>&, std::size_t i, std::size_t j) const {
    // WARNING, TODO
    // we are not caching the gradient, however the polynomial expression
    // evaluation should be cached in a dictionary, thus, this overhead
    // should be seldomly encountered
    if constexpr (IsTest) {
      return feSpace().getBasis()[j].gradient();
    } else {
      return feSpace().getBasis()[i].gradient();
    }
  }

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    using CoefType = std::decay_t<decltype(mapping.jacobianInv({}))>;
    static_assert(CoefType::RowsAtCompileTime > 0);
    static_assert(CoefType::ColsAtCompileTime == 1);
    return mapping.jacobianInv({});
  }

  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& m_w;
};

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest>
FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest> grad(
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w) {
  return FeExpressionGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>{w};
}

//////////////////////////////////////////////////////////////////////////////

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest = false>
class FeExpressionSymGradFunc
    : public FeExpressionBase<
          Dim,
          FeExpressionSymGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsTest ? IsLinearTest : IsLinearTrial;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  explicit FeExpressionSymGradFunc(
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w)
      : m_w(w) {}

  constexpr const auto& feSpace() const { return m_w.feSpace(); }

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    static constexpr auto DI = I - IndexBegin;
    static constexpr auto DJ = J - IndexBegin;
    static const Eigen::Array<double, Dim, 1> ci = []() {
      Eigen::Array<double, Dim, 1> result =
          Eigen::Array<double, Dim, 1>::Constant(Dim, 1, std::sqrt(2));
      result[DI] = 1.0;
      return result;
    }();
    static const Eigen::Array<double, Dim, 1> cj = []() {
      Eigen::Array<double, Dim, 1> result =
          Eigen::Array<double, Dim, 1>::Constant(Dim, 1, std::sqrt(2));
      result[DJ] = 1.0;
      return result;
    }();
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        return (fe_values.getGradEval()(j, q).array() * cj).matrix();
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        return (fe_values.getGradEval()(i, q).array() * ci).matrix();
      } else {
        return void();
      }
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateGradients;
  }
  constexpr std::size_t computeOrder() const {
    return m_w.computeOrder() > 0 ? m_w.computeOrder() - 1 : 0;
  }

  Eigen::Vector<PolynomialType, Dim> evaluatePoly(
      const FeValues<Dim>&, std::size_t i, std::size_t j) const {}

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {}

  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& m_w;
};

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest>
FeExpressionSymGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest> symgrad(
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w) {
  return FeExpressionSymGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>{w};
}

//////////////////////////////////////////////////////////////////////////////

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest = false>
class FeExpressionTraceSymGradFunc : public FeExpressionBase<
                                         Dim,
                                         FeExpressionTraceSymGradFunc<
                                             IndexBegin,
                                             IndexEnd,
                                             Dim,
                                             FeSpace,
                                             IsTest>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsTest ? IsLinearTest : IsLinearTrial;
  using FeSpaceType = FeSpace;
  using PolynomialType = std::decay_t<decltype(FeSpace{0}.getBasis()[0])>;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  explicit FeExpressionTraceSymGradFunc(
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w)
      : m_w(w) {}

  constexpr const auto& feSpace() const { return m_w.feSpace(); }

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    static constexpr auto DI = I - IndexBegin;
    static constexpr auto DJ = J - IndexBegin;
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        return fe_values.getGradEval()(j, q)[DJ];
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        return fe_values.getGradEval()(i, q)[DI];
      } else {
        return void();
      }
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateGradients;
  }
  constexpr std::size_t computeOrder() const {
    return m_w.computeOrder() > 0 ? m_w.computeOrder() - 1 : 0;
  }

  Eigen::Vector<PolynomialType, Dim> evaluatePoly(
      const FeValues<Dim>&, std::size_t i, std::size_t j) const {}

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {}

  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& m_w;
};

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest>
FeExpressionTraceSymGradFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>
trsymgrad(
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w) {
  return FeExpressionTraceSymGradFunc<
      IndexBegin, IndexEnd, Dim, FeSpace, IsTest>{w};
}

//////////////////////////////////////////////////////////////////////////////

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest>
class FeExpressionNeighborFunc : public FeExpressionBase<
                                     Dim,
                                     FeExpressionNeighborFunc<
                                         IndexBegin,
                                         IndexEnd,
                                         Dim,
                                         FeSpace,
                                         IsTest>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = IsTest ? IsLinearTest : IsLinearTrial;

  using FeSpaceType = FeSpace;

  static constexpr std::size_t k_index_begin = IndexBegin;
  static constexpr std::size_t k_index_end = IndexEnd;

  explicit FeExpressionNeighborFunc(
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w)
      : m_w(w) {}

  constexpr const auto& feSpace() const { return m_w.feSpace(); }

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    assert(&fe_values.neighValues());
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        return fe_values.neighValues().getShapeEval()(j, q);
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        return fe_values.neighValues().getShapeEval()(i, q);
      } else {
        return void();
      }
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateNeighborValues | UpdateNeighborCell;
  }
  constexpr std::size_t computeOrder() const { return m_w.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    using TypeW = std::decay_t<decltype(m_w.evaluatePoly(fe_values, i, j))>;
    constexpr int RowsW = TypeW::RowsAtCompileTime;
    constexpr int ColsW = TypeW::ColsAtCompileTime;
    using PolyTypeLifted =
        std::decay_t<decltype(m_w.evaluatePoly(fe_values, i, j)(0, 0)
                                  .applyCartesianMapping())>;
    return Eigen::Matrix<PolyTypeLifted, RowsW, ColsW>{
        m_w.evaluatePoly(fe_values, i, j).unaryExpr([](const auto& poly) {
          return poly.applyCartesianMapping();
        })};
  }

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return m_w.evaluatePolyCoef(mapping);
  }

  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& m_w;
};

template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest>
FeExpressionNeighborFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest> neigh(
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w) {
  return FeExpressionNeighborFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>{
      w};
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim>
class FeExpressionFaceNormal
    : public FeExpressionBase<Dim, FeExpressionFaceNormal<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  constexpr FeExpressionFaceNormal() = default;
  FeExpressionFaceNormal(const FeExpressionFaceNormal&) = delete;
  FeExpressionFaceNormal& operator=(const FeExpressionFaceNormal&) = delete;
  FeExpressionFaceNormal(FeExpressionFaceNormal&&) = delete;
  FeExpressionFaceNormal& operator=(FeExpressionFaceNormal&&) = delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return fe_values.getFaceNormal();
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateNormals; }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&, std::size_t, std::size_t) const {
    return;
  }
  decltype(auto) evaluatePolyCoef(const auto&) const { return m_normal; }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>&) const {
    m_normal = fe_values.getFaceNormal();
    return true;
  }

 protected:
  mutable Eigen::Vector<double, Dim> m_normal;
};

template <typename FeSpace>
const auto normal(const FeSpace&) {
  return FeExpressionFaceNormal<FeSpace::dim>();
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E>
class FeExpressionUnaryMinus
    : public FeExpressionBase<Dim, FeExpressionUnaryMinus<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;

  explicit constexpr FeExpressionUnaryMinus(const E& expr) : m_expr(expr) {};

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    return -m_expr.template evaluate<I, J>(fe_values, i, j, q);
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    return m_expr.evaluatePoly(fe_values, i, j);
  }
  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    using MatType = std::decay_t<decltype(m_expr.evaluatePolyCoef(mapping))>;
    return MatType{-m_expr.evaluatePolyCoef(mapping)};
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

//////////////////////////////////////////////////////////////////////////////

/**
 * @note: the m_val could be injected either in the evaluatePoly or the
 * evaluatePolyCoef. We choose the latter to avoid creating a constant
 * polynomial and avoid extra operations (returning void means returning the
 * identity).
 */
template <std::size_t Dim>
class FeExpressionConstant
    : public FeExpressionBase<Dim, FeExpressionConstant<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  explicit constexpr FeExpressionConstant(double val) : m_val(val) {};
  FeExpressionConstant(const FeExpressionConstant&) = delete;
  FeExpressionConstant& operator=(const FeExpressionConstant&) = delete;
  FeExpressionConstant(FeExpressionConstant&&) = delete;
  FeExpressionConstant& operator=(FeExpressionConstant&&) = delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateNothing; }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&, std::size_t, std::size_t) const {
    return;
  }
  decltype(auto) evaluatePolyCoef(const auto&) const {
    return Eigen::Vector<double, 1>{m_val};
  }
  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const double m_val;
};

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim>
class FeExpressionCellConstant
    : public FeExpressionBase<Dim, FeExpressionCellConstant<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using FuncType =
      std::function<double(const FeValues<Dim>&, const CellsType<Dim>&)>;

  explicit constexpr FeExpressionCellConstant(const FuncType& func)
      : m_func(func) {};
  FeExpressionCellConstant(const FeExpressionCellConstant&) = delete;
  FeExpressionCellConstant& operator=(const FeExpressionCellConstant&) = delete;
  FeExpressionCellConstant(FeExpressionCellConstant&&) = delete;
  FeExpressionCellConstant& operator=(FeExpressionCellConstant&&) = delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateNothing; }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&, std::size_t, std::size_t) const {
    return;
  }
  decltype(auto) evaluatePolyCoef(const auto&) const {
    return Eigen::Vector<double, 1>{m_val};
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    m_val = m_func(fe_values, cells);
    return true;
  }

 protected:
  const FuncType m_func;
  mutable double m_val = std::numeric_limits<double>::quiet_NaN();
};

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim>
class FeExpressionCellConstantNeedNeigh
    : public FeExpressionBase<Dim, FeExpressionCellConstantNeedNeigh<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using FuncType =
      std::function<double(const FeValues<Dim>&, const CellsType<Dim>&)>;

  explicit constexpr FeExpressionCellConstantNeedNeigh(const FuncType& func)
      : m_func(func) {};
  FeExpressionCellConstantNeedNeigh(const FeExpressionCellConstantNeedNeigh&) =
      delete;
  FeExpressionCellConstantNeedNeigh& operator=(
      const FeExpressionCellConstantNeedNeigh&) = delete;
  FeExpressionCellConstantNeedNeigh(FeExpressionCellConstantNeedNeigh&&) =
      delete;
  FeExpressionCellConstantNeedNeigh& operator=(
      FeExpressionCellConstantNeedNeigh&&) = delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateNeighborCell;
  }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&, std::size_t, std::size_t) const {
    return;
  }
  decltype(auto) evaluatePolyCoef(const auto&) const {
    return Eigen::Vector<double, 1>{m_val};
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    m_val = m_func(fe_values, cells);
    return true;
  }

 protected:
  const FuncType m_func;
  mutable double m_val;
};

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E>
class FeExpressionSkipper
    : public FeExpressionBase<Dim, FeExpressionSkipper<Dim, E>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E::is_bilinear;

  using FuncType =
      std::function<double(const FeValues<Dim>&, const CellsType<Dim>&)>;

  explicit constexpr FeExpressionSkipper(const FuncType& func, const E& expr)
      : m_func(func), m_expr(expr) {};
  FeExpressionSkipper(const FeExpressionSkipper&) = delete;
  FeExpressionSkipper& operator=(const FeExpressionSkipper&) = delete;
  FeExpressionSkipper(FeExpressionSkipper&&) = delete;
  FeExpressionSkipper& operator=(FeExpressionSkipper&&) = delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    return m_expr.template evaluate<I, J>(fe_values, i, j, q);
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    return m_expr.evaluatePoly(fe_values, i, j);
  }
  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return m_expr.evaluatePolyCoef(mapping);
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    if (!m_func(fe_values, cells)) {
      return false;
    }
    return m_expr.precompute(fe_values, cells);
  }

 protected:
  const FuncType m_func;
  typename std::conditional_t<E::is_leaf, const E&, const E> m_expr;
};

template <std::size_t Dim, typename E>
auto skip(
    const E& expr, const typename FeExpressionSkipper<Dim, E>::FuncType& func) {
  return FeExpressionSkipper<Dim, E>(func, expr);
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim>
class FeExpressionFunctionWrapper
    : public FeExpressionBase<Dim, FeExpressionFunctionWrapper<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  explicit constexpr FeExpressionFunctionWrapper(
      const std::function<double(const Eigen::Vector<double, Dim>&)>& func,
      std::size_t order = 0)
      : m_func(func), m_order(order) {};
  FeExpressionFunctionWrapper(const FeExpressionFunctionWrapper&) = delete;
  FeExpressionFunctionWrapper& operator=(const FeExpressionFunctionWrapper&) =
      delete;
  FeExpressionFunctionWrapper(FeExpressionFunctionWrapper&&) = delete;
  FeExpressionFunctionWrapper& operator=(FeExpressionFunctionWrapper&&) =
      delete;

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t q) const {
    return m_evals[q];
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateQuadraturePts;
  }
  constexpr std::size_t computeOrder() const { return m_order; }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>&) const {
    const std::size_t nqpts = fe_values.weights().size();
    m_evals.resize(nqpts);
    for (std::size_t q = 0; q < nqpts; ++q) {
      m_evals[q] = m_func(fe_values.qpts().col(q));
    }
    return true;
  }

 protected:
  const std::function<double(const Eigen::Vector<double, Dim>&)> m_func;
  mutable std::vector<double> m_evals;
  const std::size_t m_order = 0;
};

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionInner
    : public FeExpressionBase<Dim, FeExpressionInner<Dim, E1, E2>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E1::is_bilinear | E2::is_bilinear;

  static_assert(
      std::is_same_v<typename E1::FeSpaceType, void> ||
      std::is_same_v<typename E2::FeSpaceType, void> ||
      std::is_same_v<typename E1::FeSpaceType, typename E2::FeSpaceType>);
  using FeSpaceType = std::conditional_t<
      std::is_same_v<typename E1::FeSpaceType, void>,
      typename E2::FeSpaceType,
      typename E1::FeSpaceType>;
  constexpr const auto& feSpace() const {
    if constexpr (std::is_same_v<FeSpaceType, void>) {
      return nullptr;
    } else if constexpr (std::is_same_v<typename E1::FeSpaceType, void>) {
      return m_v.feSpace();
    } else {
      return m_u.feSpace();
    }
  }

  using PolynomialType = std::decay_t<decltype(FeSpaceType{0}.getBasis()[0])>;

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
          .dot(m_v.template evaluate<I, J>(fe_values, i, j, q));
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_u.computeUpdateFlags() | m_v.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    // TODO: implement general case with different number of cols
    using TypeU = std::decay_t<decltype(m_u.evaluatePoly(fe_values, i, j))>;
    using TypeV = std::decay_t<decltype(m_v.evaluatePoly(fe_values, i, j))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      return Eigen::Matrix<PolynomialType, 1, Dim>{
          m_v.evaluatePoly(fe_values, i, j).transpose()};
    } else if constexpr (std::is_same_v<void, TypeV>) {
      return Eigen::Matrix<PolynomialType, 1, Dim>{
          m_u.evaluatePoly(fe_values, i, j).transpose()};
    } else {
      static_assert(TypeU::ColsAtCompileTime == 1);
      static_assert(TypeV::ColsAtCompileTime == 1);
      static_assert(TypeU::RowsAtCompileTime == Dim);
      static_assert(TypeV::RowsAtCompileTime == Dim);
      // on different rows we have different spatial components
      // on different cols we have different sum components of the final result
      // e.g. if we have u * v + inner(grad(u), grad(v))
      // the u * v and inner(grad(u), grad(v)) have different transformation
      // when mapping the integral from the reference element to the physical
      // space, thus, we keep each different addend of the sum on different cols
      return Eigen::Matrix<PolynomialType, 1, Dim>{
          (m_u.evaluatePoly(fe_values, i, j).array() *
           m_v.evaluatePoly(fe_values, i, j).array())
              .transpose()};
    }
  }

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return Eigen::Matrix<double, 1, Dim>{
        (m_u.evaluatePolyCoef(mapping).array() *
         m_v.evaluatePolyCoef(mapping).array())
            .transpose()};
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_u.precompute(fe_values, cells) && m_v.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E1::is_leaf, const E1&, const E1> m_u;
  typename std::conditional_t<E2::is_leaf, const E2&, const E2> m_v;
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
class FeExpressionProduct
    : public FeExpressionBase<Dim, FeExpressionProduct<Dim, E1, E2>> {
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E1::is_bilinear | E2::is_bilinear;

  FeExpressionProduct(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  static_assert(
      std::is_same_v<typename E1::FeSpaceType, void> ||
      std::is_same_v<typename E2::FeSpaceType, void> ||
      std::is_same_v<typename E1::FeSpaceType, typename E2::FeSpaceType>);
  using FeSpaceType = std::conditional_t<
      std::is_same_v<typename E1::FeSpaceType, void>,
      typename E2::FeSpaceType,
      typename E1::FeSpaceType>;
  constexpr const auto& feSpace() const {
    if constexpr (std::is_same_v<FeSpaceType, void>) {
      return nullptr;
    } else if constexpr (std::is_same_v<typename E1::FeSpaceType, void>) {
      return m_v.feSpace();
    } else {
      return m_u.feSpace();
    }
  }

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

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_u.computeUpdateFlags() | m_v.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    using TypeU = std::decay_t<decltype(m_u.evaluatePoly(fe_values, i, j))>;
    using TypeV = std::decay_t<decltype(m_v.evaluatePoly(fe_values, i, j))>;
    if constexpr (std::is_same_v<void, TypeU>) {
      return m_v.evaluatePoly(fe_values, i, j);
    } else if constexpr (std::is_same_v<void, TypeV>) {
      return m_u.evaluatePoly(fe_values, i, j);
    } else {
      return internal::cartesian_hcat(
          m_u.evaluatePoly(fe_values, i, j), m_v.evaluatePoly(fe_values, i, j));
    }
  }

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return internal::cartesian_hcat(
        m_u.evaluatePolyCoef(mapping), m_v.evaluatePolyCoef(mapping));
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_u.precompute(fe_values, cells) && m_v.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E1::is_leaf, const E1&, const E1> m_u;
  typename std::conditional_t<E2::is_leaf, const E2&, const E2> m_v;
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
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E1::is_bilinear | E2::is_bilinear;

  FeExpressionSum(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  static_assert(
      std::is_same_v<typename E1::FeSpaceType, void> ||
      std::is_same_v<typename E2::FeSpaceType, void> ||
      std::is_same_v<typename E1::FeSpaceType, typename E2::FeSpaceType>);
  using FeSpaceType = std::conditional_t<
      std::is_same_v<typename E1::FeSpaceType, void>,
      typename E2::FeSpaceType,
      typename E1::FeSpaceType>;
  constexpr const auto& feSpace() const {
    if constexpr (std::is_same_v<FeSpaceType, void>) {
      return nullptr;
    } else if constexpr (std::is_same_v<typename E1::FeSpaceType, void>) {
      return m_v.feSpace();
    } else {
      return m_u.feSpace();
    }
  }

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

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_u.computeUpdateFlags() | m_v.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const {
    return std::max(m_u.computeOrder(), m_v.computeOrder());
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    return internal::hcat(
        m_u.evaluatePoly(fe_values, i, j), m_v.evaluatePoly(fe_values, i, j));
  }

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return internal::hcat(
        m_u.evaluatePolyCoef(mapping), m_v.evaluatePolyCoef(mapping));
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_u.precompute(fe_values, cells) && m_v.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E1::is_leaf, const E1&, const E1> m_u;
  typename std::conditional_t<E2::is_leaf, const E2&, const E2> m_v;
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
 public:
  static constexpr bool is_leaf = false;
  static constexpr uint8_t is_bilinear = E1::is_bilinear | E2::is_bilinear;

  FeExpressionDifference(E1 const& u, E2 const& v) : m_u(u), m_v(v) {}

  static_assert(
      std::is_same_v<typename E1::FeSpaceType, void> ||
      std::is_same_v<typename E2::FeSpaceType, void> ||
      std::is_same_v<typename E1::FeSpaceType, typename E2::FeSpaceType>);
  using FeSpaceType = std::conditional_t<
      std::is_same_v<typename E1::FeSpaceType, void>,
      typename E2::FeSpaceType,
      typename E1::FeSpaceType>;
  constexpr const auto& feSpace() const {
    if constexpr (std::is_same_v<FeSpaceType, void>) {
      return nullptr;
    } else if constexpr (std::is_same_v<typename E1::FeSpaceType, void>) {
      return m_v.feSpace();
    } else {
      return m_u.feSpace();
    }
  }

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

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_u.computeUpdateFlags() | m_v.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const {
    return std::max(m_u.computeOrder(), m_v.computeOrder());
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values, std::size_t i, std::size_t j) const {
    return internal::hcat(
        m_u.evaluatePoly(fe_values, i, j), -m_v.evaluatePoly(fe_values, i, j));
  }

  decltype(auto) evaluatePolyCoef(const auto& mapping) const {
    return internal::hcat(
        m_u.evaluatePolyCoef(mapping), m_v.evaluatePolyCoef(mapping));
  }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    return m_u.precompute(fe_values, cells) && m_v.precompute(fe_values, cells);
  }

 protected:
  typename std::conditional_t<E1::is_leaf, const E1&, const E1> m_u;
  typename std::conditional_t<E2::is_leaf, const E2&, const E2> m_v;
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

#endif  // VULPES_FE_FE_EXPRESSION_HPP_
