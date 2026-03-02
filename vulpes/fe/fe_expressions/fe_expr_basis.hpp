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

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASIS_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASIS_HPP_

#include "vulpes/fe/fe_expressions/fe_expr_base.hpp"
#include "vulpes/utils/eigen.hpp"

namespace vulpes {
namespace fe {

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
    using ScalarType = typename FeValues<Dim>::real_t;
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return fe_values.getShapeEval()(j, q);
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          static constexpr auto DJ = J - IndexBegin;
          return EigenVulpes::OneComponentVector<DJ, ScalarType, Dim>(
              fe_values.getShapeEval()(j, q));
        }
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return fe_values.getShapeEval()(i, q);
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          static constexpr auto DI = I - IndexBegin;
          return EigenVulpes::OneComponentVector<DI, ScalarType, Dim>(
              fe_values.getShapeEval()(i, q));
        }
      } else {
        return void();
      }
    }
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateValues; }
  constexpr std::size_t computeOrder() const { return m_fe_space.order(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    // TODO: in vectorial case return vector
    if constexpr (IsTest) {
      if (k_index_begin <= bj && bj < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, 1>{m_fe_space.getBasis()[j]};
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          Eigen::Vector<PolynomialType, Dim> result;
          result(bj - IndexBegin) = m_fe_space.getBasis()[j];
          return result;
        }
      } else {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, 1>{};
        } else {
          return Eigen::Vector<PolynomialType, Dim>{};
        }
      }
    } else {
      if (k_index_begin <= bi && bi < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, 1>{m_fe_space.getBasis()[i]};
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          Eigen::Vector<PolynomialType, Dim> result;
          result(bi - IndexBegin) = m_fe_space.getBasis()[i];
          return result;
        }
      } else {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, 1>{};
        } else {
          return Eigen::Vector<PolynomialType, Dim>{};
        }
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    using ScalarType = typename FeValues<Dim>::real_t;
    if constexpr (k_index_end - k_index_begin == 1) {
      return Eigen::Vector<ScalarType, 1>{1.0};
    } else {
      static_assert(k_index_end - k_index_begin == Dim);
      return Eigen::Vector<ScalarType, Dim>{
          Eigen::Vector<ScalarType, Dim>::Ones()};
    }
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
        if constexpr (k_index_end - k_index_begin == 1) {
          return fe_values.getGradEval()(j, q);
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          static constexpr auto DJ = J - IndexBegin;
          return EigenVulpes::makeRowMat<DJ>(fe_values.getGradEval()(j, q));
        }
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return fe_values.getGradEval()(i, q);
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          static constexpr auto DI = I - IndexBegin;
          return EigenVulpes::makeRowMat<DI>(fe_values.getGradEval()(i, q));
        }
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

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    // WARNING gradient is not cached, we expect to be done by the user
    // TODO: in vectorial case return matrix
    if constexpr (IsTest) {
      if (k_index_begin <= bj && bj < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return feSpace().getBasis()[j].gradient();
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          Eigen::Matrix<PolynomialType, Dim, Dim> result;
          result.row(bj - IndexBegin) = feSpace().getBasis()[j].gradient();
          return Eigen::Vector<PolynomialType, Dim * Dim>{result.reshaped()};
        }
      } else {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, Dim>{};
        } else {
          return Eigen::Vector<PolynomialType, Dim * Dim>{};
        }
      }
    } else {
      if (k_index_begin <= bi && bi < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return feSpace().getBasis()[i].gradient();
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          Eigen::Matrix<PolynomialType, Dim, Dim> result;
          result.row(bi - IndexBegin) = feSpace().getBasis()[i].gradient();
          return Eigen::Vector<PolynomialType, Dim * Dim>{result.reshaped()};
        }
      } else {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, Dim>{};
        } else {
          return Eigen::Vector<PolynomialType, Dim * Dim>{};
        }
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping, const auto&, std::size_t, std::size_t) const {
    using CoefType = std::decay_t<decltype(mapping.jacobianInv({}))>;
    static_assert(CoefType::RowsAtCompileTime > 0);
    static_assert(CoefType::ColsAtCompileTime == 1);
    if constexpr (k_index_end - k_index_begin == 1) {
      return mapping.jacobianInv({});
    } else {
      const auto row_jac = mapping.jacobianInv({});
      using ScalarType = typename FeValues<Dim>::real_t;
      Eigen::Vector<ScalarType, Dim * Dim> result;
      for (std::size_t i = 0; i < Dim * Dim; ++i) {
        result(i) = row_jac(i / Dim);
      }
      return result;
    }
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
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        static constexpr auto DJ = J - IndexBegin;
        return EigenVulpes::makeSymMat<DJ>(fe_values.getGradEval()(j, q));
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        static constexpr auto DI = I - IndexBegin;
        return EigenVulpes::makeSymMat<DI>(fe_values.getGradEval()(i, q));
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

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    // WARNING gradient is not cached, we expect to be done by the user
    // TODO: in vectorial case return matrix
    if constexpr (IsTest) {
      if (k_index_begin <= bj && bj < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return feSpace().getBasis()[j].gradient();
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          Eigen::Matrix<PolynomialType, Dim, Dim> result;
          using real_t = PolynomialType::ScalarType;
          const auto halfp = feSpace().getBasis()[j] * real_t(0.5);
          result.row(bj - IndexBegin) = halfp.gradient();
          result.col(bj - IndexBegin) += halfp.gradient();
          return Eigen::Vector<PolynomialType, Dim * Dim>{result.reshaped()};
        }
      } else {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, Dim>{};
        } else {
          return Eigen::Vector<PolynomialType, Dim * Dim>{};
        }
      }
    } else {
      if (k_index_begin <= bi && bi < k_index_end) {
        if constexpr (k_index_end - k_index_begin == 1) {
          return feSpace().getBasis()[i].gradient();
        } else {
          static_assert(k_index_end - k_index_begin == Dim);
          Eigen::Matrix<PolynomialType, Dim, Dim> result;
          using real_t = PolynomialType::ScalarType;
          const auto halfp = feSpace().getBasis()[i] * real_t(0.5);
          result.row(bi - IndexBegin) = halfp.gradient();
          result.col(bi - IndexBegin) += halfp.gradient();
          return Eigen::Vector<PolynomialType, Dim * Dim>{result.reshaped()};
        }
      } else {
        if constexpr (k_index_end - k_index_begin == 1) {
          return Eigen::Vector<PolynomialType, Dim>{};
        } else {
          return Eigen::Vector<PolynomialType, Dim * Dim>{};
        }
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping, const auto&, std::size_t bi, std::size_t bj) const {
    static_assert(
        k_index_end - k_index_begin == Dim &&
        "The SymGrad is defined only for vector spaces.");
    const auto jac_row = mapping.jacobianInv({});
    using ScalarType = typename FeValues<Dim>::real_t;
    Eigen::Matrix<ScalarType, Dim, Dim> jac_mat =
        Eigen::Matrix<ScalarType, Dim, Dim>::Zero();
    if constexpr (IsTest) {
      jac_mat.row(bj - IndexBegin) = jac_row;
      jac_mat.col(bj - IndexBegin) = jac_row;
    } else {
      jac_mat.row(bi - IndexBegin) = jac_row;
      jac_mat.col(bi - IndexBegin) = jac_row;
    }
    return Eigen::Vector<ScalarType, Dim * Dim>{jac_mat.reshaped()};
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
    if constexpr (IsTest) {
      if constexpr (k_index_begin <= J && J < k_index_end) {
        static constexpr auto DJ = J - IndexBegin;
        return fe_values.getGradEval()(j, q)[DJ];
      } else {
        return void();
      }
    } else {
      if constexpr (k_index_begin <= I && I < k_index_end) {
        static constexpr auto DI = I - IndexBegin;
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

  Eigen::Vector<PolynomialType, 1> evaluatePoly(
      const FeValues<Dim>&,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    if constexpr (IsTest) {
      if (k_index_begin <= bj && bj < k_index_end) {
        return Eigen::Vector<PolynomialType, 1>{
            feSpace().getBasis()[j].gradient()[bj - IndexBegin]};
      } else {
        return Eigen::Vector<PolynomialType, 1>{};
      }
    } else {
      if (k_index_begin <= bi && bi < k_index_end) {
        return Eigen::Vector<PolynomialType, 1>{
            feSpace().getBasis()[i].gradient()[bi - IndexBegin]};
      } else {
        return Eigen::Vector<PolynomialType, 1>{};
      }
    }
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping, const auto&, std::size_t bi, std::size_t bj) const {
    using CoefType = std::decay_t<decltype(mapping.jacobianInv({}))>;
    using ScalarType = typename FeValues<Dim>::real_t;
    static_assert(CoefType::RowsAtCompileTime > 0);
    static_assert(CoefType::ColsAtCompileTime == 1);
    if constexpr (IsTest) {
      const auto DJ = bj - IndexBegin;
      return Eigen::Vector<ScalarType, 1>{mapping.jacobianInv({})[DJ]};
    } else {
      const auto DI = bi - IndexBegin;
      return Eigen::Vector<ScalarType, 1>{mapping.jacobianInv({})[DI]};
    }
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
    return m_w.template evaluate<I, J>(fe_values.neighValues(), i, j, q);
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateNeighborValues | UpdateNeighborCell;
  }
  constexpr std::size_t computeOrder() const { return m_w.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    using TypeW =
        std::decay_t<decltype(m_w.evaluatePoly(fe_values, i, j, 0, 0))>;
    constexpr int RowsW = TypeW::RowsAtCompileTime;
    constexpr int ColsW = TypeW::ColsAtCompileTime;
    // NOLINTBEGIN
    using PolyTypeLifted =
        std::decay_t<decltype(TypeW{}(0, 0).applyCartesianMapping())>;
    // NOLINTEND
    return Eigen::Matrix<PolyTypeLifted, RowsW, ColsW>{
        m_w.evaluatePoly(fe_values, i, j, bi, bj)
            .unaryExpr(
                [](const auto& poly) { return poly.applyCartesianMapping(); })};
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return m_w.evaluatePolyCoef(mapping, fe_values, bi, bj);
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

// ============================================================================
// FeExpressionSelfFunc: Evaluates expression on current cell in per-face mode
// ============================================================================
// Similar to neigh() but evaluates the function using current cell values.
// This triggers UpdateNeighborValues (per-face evaluation) without UpdateNeighborCell.
// Use case: Outflow upwind flux where u_upwind = u_current but needs per-face integral.
template <
    std::size_t IndexBegin,
    std::size_t IndexEnd,
    std::size_t Dim,
    typename FeSpace,
    bool IsTest>
class FeExpressionSelfFunc : public FeExpressionBase<
                                  Dim,
                                  FeExpressionSelfFunc<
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

  explicit FeExpressionSelfFunc(
      const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w)
      : m_w(w) {}

  constexpr const auto& feSpace() const { return m_w.feSpace(); }

  template <std::size_t I = 0, std::size_t J = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t q) const {
    // Evaluate on CURRENT cell, but in per-face mode (set by UpdateNeighborValues flag)
    return m_w.template evaluate<I, J>(fe_values, i, j, q);
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    // Trigger per-face evaluation without requiring neighbor cell data
    return UpdateNeighborValues;
  }
  constexpr std::size_t computeOrder() const { return m_w.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t i,
      std::size_t j,
      std::size_t bi,
      std::size_t bj) const {
    using TypeW =
        std::decay_t<decltype(m_w.evaluatePoly(fe_values, i, j, 0, 0))>;
    constexpr int RowsW = TypeW::RowsAtCompileTime;
    constexpr int ColsW = TypeW::ColsAtCompileTime;
    // NOLINTBEGIN
    using PolyTypeLifted =
        std::decay_t<decltype(TypeW{}(0, 0).applyCartesianMapping())>;
    // NOLINTEND
    return Eigen::Matrix<PolyTypeLifted, RowsW, ColsW>{
        m_w.evaluatePoly(fe_values, i, j, bi, bj)
            .unaryExpr(
                [](const auto& poly) { return poly.applyCartesianMapping(); })};
  }

  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return m_w.evaluatePolyCoef(mapping, fe_values, bi, bj);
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
FeExpressionSelfFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest> self(
    const FeExpressionFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>& w) {
  return FeExpressionSelfFunc<IndexBegin, IndexEnd, Dim, FeSpace, IsTest>{w};
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_BASIS_HPP_
