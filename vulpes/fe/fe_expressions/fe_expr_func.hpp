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

// Author: Emanuele Caruso <emanuele1.caruso@mail.polimi.it>
// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_FE_FE_EXPRESSIONS_FE_EXPR_FUNC_HPP_
#define VULPES_FE_FE_EXPRESSIONS_FE_EXPR_FUNC_HPP_

#include <cstdint>
#include <limits>
#include <vector>

#include "vulpes/fe/fe_expressions/fe_expr_base.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace fe {

/**
 * @class FeExpressionFaceNormal
 * @brief Class that wraps the normal vector for the faces.
 */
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

  template <std::size_t J = 0, std::size_t I = 0>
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
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }
  decltype(auto) evaluatePolyCoef(
      const auto&, const auto& fe_values, std::size_t, std::size_t) const {
    return fe_values.getFaceNormal();
  }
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

/**
 * @class FeExpressionConstant
 * @brief Class that wraps a constant function.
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

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateNothing; }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }
  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    return Eigen::Vector<double, 1>{m_val};
  }
  constexpr bool precompute(const FeValues<Dim>&, const CellsType<Dim>&) const {
    return true;
  }

 protected:
  const double m_val;
};

//////////////////////////////////////////////////////////////////////////////
/**
 * @class FeExpressionCellConstant
 * @brief Class that wraps a cell constant function.
 */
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

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateNothing; }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }
  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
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
/**
 * @class FeExpressionCellConstantTensor
 * @brief Class that wraps a cell constant tensor.
 */
template <std::size_t Dim>
class FeExpressionCellConstantTensor
    : public FeExpressionBase<Dim, FeExpressionCellConstantTensor<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using TensorType = Eigen::Matrix<double, Dim, Dim>;
  using FuncType =
      std::function<TensorType(const FeValues<Dim>&, const CellsType<Dim>&)>;

  explicit constexpr FeExpressionCellConstantTensor(const FuncType& func)
      : m_func(func) {};
  FeExpressionCellConstantTensor(const FeExpressionCellConstantTensor&) =
      delete;
  FeExpressionCellConstantTensor& operator=(
      const FeExpressionCellConstantTensor&) = delete;
  FeExpressionCellConstantTensor(FeExpressionCellConstantTensor&&) = delete;
  FeExpressionCellConstantTensor& operator=(FeExpressionCellConstantTensor&&) =
      delete;

  template <std::size_t J = 0, std::size_t I = 0>
  const auto& evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateNothing; }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return Eigen::Vector<double, Dim * Dim>::Ones().eval();
  }
  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    return Eigen::Vector<double, Dim * Dim>{m_val.reshaped()};
  }
  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    m_val = m_func(fe_values, cells);
    return true;
  }

 protected:
  const FuncType m_func;
  mutable TensorType m_val =
      TensorType::Constant(std::numeric_limits<double>::quiet_NaN());
};

//////////////////////////////////////////////////////////////////////////////
/**
 * @class FeExpressionCellConstantNeedNeigh
 * @brief Class that wraps a function which is cell constant and need the
 * evaluation of neighbours (e.g. penalty coefficient).
 * @tparam ExtraFlags Update flags added to UpdateNeighborCell, e.g.
 * UpdateNeighborValues when the function reads neighbour values and the
 * form has no neigh(...) leaf.
 */
template <std::size_t Dim, UpdateFlagsType ExtraFlags = UpdateNothing>
class FeExpressionCellConstantNeedNeigh
    : public FeExpressionBase<
          Dim,
          FeExpressionCellConstantNeedNeigh<Dim, ExtraFlags>> {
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

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t) const {
    return m_val;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateNeighborCell | ExtraFlags;
  }
  constexpr std::size_t computeOrder() const { return 0; }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }
  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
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
/**
 * @class FeExpressionFacePointsNeedNeigh
 * @brief Class that wraps a face function given by one value per quadrature
 * point, filled by a user function that may read the neighbour's values at the
 * same physical points (`fe_values.neighValues()`), e.g. a numerical trace
 * built from both sides of the face.
 *
 * The user function receives the values vector sized to the number of
 * quadrature points. `order` is the polynomial degree assumed for the values
 * when quadrature rules are chosen. As for any leaf with UpdateNeighborValues,
 * forms using it are integrated only on faces with a neighbour.
 * @tparam ExtraFlags Update flags the user function needs on both sides,
 * added to UpdateNeighborCell | UpdateNeighborValues (default: shape values).
 */
template <std::size_t Dim, UpdateFlagsType ExtraFlags = UpdateValues>
class FeExpressionFacePointsNeedNeigh
    : public FeExpressionBase<
          Dim,
          FeExpressionFacePointsNeedNeigh<Dim, ExtraFlags>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using FuncType = std::function<void(
      const FeValues<Dim>&, const CellsType<Dim>&, std::vector<double>&)>;

  constexpr FeExpressionFacePointsNeedNeigh(
      const FuncType& func, std::size_t order)
      : m_func(func), m_order(order) {};
  FeExpressionFacePointsNeedNeigh(const FeExpressionFacePointsNeedNeigh&) =
      delete;
  FeExpressionFacePointsNeedNeigh& operator=(
      const FeExpressionFacePointsNeedNeigh&) = delete;
  FeExpressionFacePointsNeedNeigh(FeExpressionFacePointsNeedNeigh&&) = delete;
  FeExpressionFacePointsNeedNeigh& operator=(
      FeExpressionFacePointsNeedNeigh&&) = delete;

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t q) const {
    return m_vals[q];
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return UpdateNeighborCell | UpdateNeighborValues | ExtraFlags;
  }
  constexpr std::size_t computeOrder() const { return m_order; }

  bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>& cells) const {
    m_vals.resize(fe_values.weights().size());
    m_func(fe_values, cells, m_vals);
    return true;
  }

 protected:
  const FuncType m_func;
  const std::size_t m_order;
  mutable std::vector<double> m_vals;
};

//////////////////////////////////////////////////////////////////////////////
/**
 * @class FeExpressionSkipper
 * @brief Class that is used to skip the computation of the expression (first
 * parameter) if the rule is not verified (second parameter).
 */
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

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t q) const {
    return m_expr.template evaluate<J, I>(fe_values, j, i, q);
  }

  constexpr UpdateFlagsType computeUpdateFlags() const {
    return m_expr.computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return m_expr.computeOrder(); }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>& fe_values,
      std::size_t j,
      std::size_t i,
      std::size_t,
      std::size_t) const {
    return m_expr.evaluatePoly(fe_values, j, i);
  }
  decltype(auto) evaluatePolyCoef(
      const auto& mapping,
      const auto& fe_values,
      std::size_t bi,
      std::size_t bj) const {
    return m_expr.evaluatePolyCoef(mapping, fe_values, bi, bj);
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
/**
 * @class FeExpressionFunctionWrapper
 * @brief Class that wraps a user-provided function.
 *
 * `order` is the polynomial degree assumed for the function when quadrature
 * rules are chosen; it has no default. For a non-polynomial function use at
 * least p + 1, typically p + 3, where p is the degree of the FE space it is
 * integrated against.
 */
template <std::size_t Dim, std::size_t OutputDim = 1>
class FeExpressionFunctionWrapper
    : public FeExpressionBase<
          Dim,
          FeExpressionFunctionWrapper<Dim, OutputDim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using OutputType = std::
      conditional_t<OutputDim == 1, double, Eigen::Vector<double, OutputDim>>;
  using FuncT = std::function<OutputType(const Eigen::Vector<double, Dim>&)>;

  explicit constexpr FeExpressionFunctionWrapper(
      const FuncT& func, std::size_t order)
      : m_func(func), m_order(order) {};
  FeExpressionFunctionWrapper(const FeExpressionFunctionWrapper&) = delete;
  FeExpressionFunctionWrapper& operator=(const FeExpressionFunctionWrapper&) =
      delete;
  FeExpressionFunctionWrapper(FeExpressionFunctionWrapper&&) = delete;
  FeExpressionFunctionWrapper& operator=(FeExpressionFunctionWrapper&&) =
      delete;

  template <std::size_t J = 0, std::size_t I = 0>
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
    const Eigen::Index nqpts = fe_values.weights().size();
    assert(fe_values.qpts().cols() == nqpts);
    m_evals.resize(nqpts);
    for (Eigen::Index q = 0; q < nqpts; ++q) {
      m_evals[q] = m_func(fe_values.qpts().col(q));
    }
    return true;
  }

 protected:
  const FuncT m_func;
  mutable std::vector<OutputType> m_evals;
  const std::size_t m_order;
};

//////////////////////////////////////////////////////////////////////////////
/**
 * @class FeExpressionFeProjection
 * @brief Class that wraps the projected of a given vector of coefficients
 * on the FE space.
 */
template <
    std::size_t Dim,
    typename FeSpace,
    typename DofHandler,
    std::size_t OutputDim = 1>
class FeExpressionFeProjection
    : public FeExpressionBase<
          Dim,
          FeExpressionFeProjection<Dim, FeSpace, DofHandler, OutputDim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using OutputType = std::
      conditional_t<OutputDim == 1, double, Eigen::Vector<double, OutputDim>>;

  explicit constexpr FeExpressionFeProjection(
      const la::Vector& projection,
      const FeSpace& fe_space,
      const DofHandler& dof_handler)
      : m_projection(projection),
        m_fe_space(fe_space),
        m_dof_handler(dof_handler) {};
  FeExpressionFeProjection(const FeExpressionFeProjection&) = delete;
  FeExpressionFeProjection& operator=(const FeExpressionFeProjection&) = delete;
  FeExpressionFeProjection(FeExpressionFeProjection&&) = delete;
  FeExpressionFeProjection& operator=(FeExpressionFeProjection&&) = delete;

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t q) const {
    return m_evals[q];
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    const auto& basis = m_fe_space.getBasis();
    using PolynomialType = std::decay_t<decltype(basis[0])>;
    const Eigen::Index n_comps = vmath::binomial(m_fe_space.order() + Dim, Dim);
    assert(static_cast<std::size_t>(n_comps) == basis.size());
    Eigen::Matrix<PolynomialType, 1, -1> polys(1, n_comps);
    for (Eigen::Index i = 0; i < n_comps; ++i) {
      polys(0, i) = basis[i];
    }
    return polys;
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto& fe_values, std::size_t, std::size_t) const {
    using ScalarType = typename FeValues<Dim>::real_t;
    const Eigen::Index n_comps = vmath::binomial(m_fe_space.order() + Dim, Dim);
    const auto cell_id = fe_values.getCellId();
    const auto dof_ids = m_dof_handler.getCellToDof()[cell_id];
    Eigen::Matrix<ScalarType, 1, -1> coefs(1, n_comps);
    const auto range = m_projection.getOwnershipRange();
    const auto data = m_projection.toEigenMap();
    for (Eigen::Index i = 0; i < n_comps; ++i) {
      coefs(0, i) = data[dof_ids[i] - range[0]];
    }
    return coefs;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateValues; }

  constexpr std::size_t computeOrder() const { return m_fe_space.order(); }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>&) const {
    // values already computed for this content of fe_values and projection
    const auto stamp = fe_values.stamp();
    const auto state = m_projection.state();
    if (stamp != 0 && stamp == m_stamp && state == m_state) {
      return true;
    }
    m_stamp = stamp;
    m_state = state;
    const Eigen::Index nqpts = fe_values.weights().size();
    assert(fe_values.qpts().cols() == nqpts);
    m_evals.resize(nqpts);
    std::fill(m_evals.begin(), m_evals.end(), 0.0);
    const auto cell_id = fe_values.getCellId();
    const auto dof_ids = m_dof_handler.getCellToDof()[cell_id];
    const auto& basis = m_fe_space.getBasisFast();
    // tabulated values are reused only when they come from this basis
    const bool tabulated = fe_values.tabulatedBasis() == &basis;
    const auto& shapes = fe_values.getShapeEval();
    const auto range = m_projection.getOwnershipRange();
    const auto data = m_projection.toEigenMap();
    for (Eigen::Index q = 0; q < nqpts; ++q) {
      if (tabulated) {
        for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
          const auto local_id = dof_ids[fn_id] - range[0];
          m_evals[q] += data[local_id] * shapes(fn_id, q);
        }
      } else {
        const Eigen::Vector<double, Dim> ref_pt = fe_values.qptsRef().col(q);
        for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
          const auto local_id = dof_ids[fn_id] - range[0];
          m_evals[q] += data[local_id] * basis[fn_id].evaluate(ref_pt);
        }
      }
    }
    return true;
  }

 protected:
  const la::Vector& m_projection;
  const FeSpace& m_fe_space;
  const DofHandler& m_dof_handler;
  mutable std::vector<OutputType> m_evals;
  mutable std::uint64_t m_stamp = 0;
  mutable PetscObjectState m_state = -1;
};

//////////////////////////////////////////////////////////////////////////////
/**
 * @class FeExactExpressionFeProjection
 * @brief Class that wraps the projected of a given vector of coefficients on
 * the FE space.
 * @note This is used only for computing the projection for the exact solution
 * when the L2 error is computed.
 */
template <
    std::size_t Dim,
    typename FeSpace,
    typename DofHandler,
    std::size_t OutputDim = 1>
class FeExactExpressionFeProjection
    : public FeExpressionBase<
          Dim,
          FeExactExpressionFeProjection<Dim, FeSpace, DofHandler, OutputDim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  using OutputType = std::
      conditional_t<OutputDim == 1, double, Eigen::Vector<double, OutputDim>>;

  explicit constexpr FeExactExpressionFeProjection(
      const la::Vector& projection,
      const FeSpace& fe_space,
      const DofHandler& dof_handler)
      : m_projection(projection),
        m_fe_space(fe_space),
        m_dof_handler(dof_handler) {};
  FeExactExpressionFeProjection(const FeExactExpressionFeProjection&) = delete;
  FeExactExpressionFeProjection& operator=(
      const FeExactExpressionFeProjection&) = delete;
  FeExactExpressionFeProjection(FeExactExpressionFeProjection&&) = delete;
  FeExactExpressionFeProjection& operator=(FeExactExpressionFeProjection&&) =
      delete;

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const FeValues<Dim>&, std::size_t, std::size_t, std::size_t q) const {
    return m_evals[q];
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    const auto& basis = m_fe_space.getBasis();
    using PolynomialType = std::decay_t<decltype(basis[0])>;
    const Eigen::Index n_comps = vmath::binomial(m_fe_space.order() + Dim, Dim);
    assert(static_cast<std::size_t>(n_comps) == basis.size());
    Eigen::Matrix<PolynomialType, 1, -1> polys(1, n_comps);
    for (Eigen::Index i = 0; i < n_comps; ++i) {
      polys(0, i) = basis[i];
    }
    return polys;
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto& fe_values, std::size_t, std::size_t) const {
    using ScalarType = typename FeValues<Dim>::real_t;
    const Eigen::Index n_comps = vmath::binomial(m_fe_space.order() + Dim, Dim);
    const auto cell_id = fe_values.getCellId();
    const auto dof_ids = m_dof_handler.getCellToDof()[cell_id];
    Eigen::Matrix<ScalarType, 1, -1> coefs(1, n_comps);
    const auto range = m_projection.getOwnershipRange();
    const auto data = m_projection.toEigenMap();
    for (Eigen::Index i = 0; i < n_comps; ++i) {
      coefs(0, i) = data[dof_ids[i] - range[0]];
    }
    return coefs;
  }

  constexpr UpdateFlagsType computeUpdateFlags() const { return UpdateValues; }

  constexpr std::size_t computeOrder() const { return m_fe_space.order(); }

  constexpr bool precompute(
      const FeValues<Dim>& fe_values, const CellsType<Dim>&) const {
    const Eigen::Index nqpts = fe_values.weights().size();
    assert(fe_values.qpts().cols() == nqpts);
    m_evals.resize(nqpts);
    std::fill(m_evals.begin(), m_evals.end(), 0.0);
    const auto cell_id = fe_values.getCellId();
    const auto dof_ids = m_dof_handler.getCellToDof()[cell_id];
    const auto& basis = m_fe_space.getBasisFast();
    // tabulated values are reused only when they come from this basis
    const bool tabulated = fe_values.tabulatedBasis() == &basis;
    const auto& shapes = fe_values.getShapeEval();
    const auto range = m_projection.getOwnershipRange();
    const auto data = m_projection.toEigenMap();
    for (Eigen::Index q = 0; q < nqpts; ++q) {
      if (tabulated) {
        for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
          const auto local_id = dof_ids[fn_id] - range[0];
          m_evals[q] += data[local_id] * shapes(fn_id, q);
        }
      } else {
        const Eigen::Vector<double, Dim> ref_pt = fe_values.qptsRef().col(q);
        for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
          const auto local_id = dof_ids[fn_id] - range[0];
          m_evals[q] += data[local_id] * basis[fn_id].evaluate(ref_pt);
        }
      }

      if constexpr (m_fe_space.needBasisScaling()) {
        // `FeValues` does not store or expose the mapping object, so we
        // recover the necessary scaling factor from the quadrature weights.
        // For affine mappings the ratio weights/weightsRef is constant and
        // equal to the Jacobian determinant.  Using the weights has the
        // advantage of working even when the jacobian varies with the
        // quadrature point.
        const double weight_ref = fe_values.weightsRef()[q];
        const double weight_phys = fe_values.weights()[q];
        assert(weight_ref > 0.0);
        const double scaling = std::sqrt(weight_phys / weight_ref);
        m_evals[q] /= scaling;
      }
    }
    return true;
  }

 protected:
  const la::Vector& m_projection;
  const FeSpace& m_fe_space;
  const DofHandler& m_dof_handler;
  mutable std::vector<OutputType> m_evals;
};

//////////////////////////////////////////////////////////////////////////////
/**
 * @class FeGradProjectionExpr
 * @brief Physical gradient of a DG field given its DOF coefficient vector.
 *
 * Originally introduced to support H1 semi-norm error computation
 * (int_K |grad(u_h - u_ref)|^2 dK). Also suitable when the gradient of a
 * projected coefficient field is needed as a composable expression.
 *
 * Evaluates grad(u_h)(x_q) = sum_k c_k * grad(phi_k)(x_q) at every
 * quadrature point using the precomputed physical gradients from
 * fe_values.getGradEval(). Requires UpdateGradients.
 *
 * OutputType is Eigen::Vector<double,Dim>. computeOrder returns order-1
 * (gradient lowers polynomial degree by one). The expression is a pure
 * coefficient node (is_bilinear = IsNothing).
 *
 * Use the factory fe::grad_proj to construct:
 * @code
 *   auto grad_p = fe::grad_proj(p_vec, fe_space, dof_handler);
 *   // curl of a 2D vector field (d_x(q) - d_y(p)):
 *   auto curl = fe::spatial_component<0>(fe::grad_proj(q_vec, fe_space,
 * dof_handler))
 *             - fe::spatial_component<1>(fe::grad_proj(p_vec, fe_space,
 * dof_handler));
 * @endcode
 *
 * @tparam Dim            Spatial dimension.
 * @tparam FeSpaceType    FE space type.
 * @tparam DofHandlerType DOF handler type.
 */

template <std::size_t Dim, typename FeSpaceType, typename DofHandlerType>
class FeGradProjectionExpr
    : public fe::FeExpressionBase<
          Dim,
          FeGradProjectionExpr<Dim, FeSpaceType, DofHandlerType>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = fe::IsNothing;

  using OutputType = Eigen::Vector<double, Dim>;

  FeGradProjectionExpr(
      const la::Vector& uh,
      const FeSpaceType& fe_space,
      const DofHandlerType& dof_handler)
      : m_uh(uh), m_fe_space(fe_space), m_dof_handler(dof_handler) {}

  template <std::size_t J = 0, std::size_t I = 0>
  decltype(auto) evaluate(
      const fe::FeValues<Dim>&,
      std::size_t /*i*/,
      std::size_t /*j*/,
      std::size_t q) const {
    return m_evals[q];
  }

  constexpr fe::UpdateFlagsType computeUpdateFlags() const {
    return fe::UpdateGradients;
  }

  constexpr std::size_t computeOrder() const {
    return m_fe_space.order() > 0 ? m_fe_space.order() - 1 : 0;
  }

  constexpr bool precompute(
      const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>&) const {
    const Eigen::Index nqpts = fe_values.weights().size();
    m_evals.resize(nqpts);
    for (Eigen::Index q = 0; q < nqpts; ++q) {
      m_evals[q] = OutputType::Zero();
    }

    const auto cell_id = fe_values.getCellId();
    const auto& cell_dofs = m_dof_handler.getCellToDof()[cell_id];
    const auto range = m_uh.getOwnershipRange();
    const auto data = m_uh.toEigenMap();

    for (std::size_t k = 0; k < static_cast<std::size_t>(cell_dofs.size());
         ++k) {
      const auto local_id = cell_dofs[k] - range[0];
      const double coef = data[local_id];
      for (Eigen::Index q = 0; q < nqpts; ++q) {
        m_evals[q] += coef * fe_values.getGradEval()(k, q);
      }
    }

    if (m_fe_space.needBasisScaling()) {
      for (Eigen::Index q = 0; q < nqpts; ++q) {
        const double weight_ref = fe_values.weightsRef()[q];
        const double weight_phys = fe_values.weights()[q];
        m_evals[q] /= std::sqrt(weight_phys / weight_ref);
      }
    }
    return true;
  }

  decltype(auto) evaluatePoly(
      const fe::FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return void();
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    static_assert(false, "grad_proj is not supported by qfree integrators");
    return Eigen::Vector<double, Dim>{Eigen::Vector<double, Dim>::Zero()};
  }

 private:
  const la::Vector& m_uh;
  const FeSpaceType& m_fe_space;
  const DofHandlerType& m_dof_handler;
  mutable std::vector<OutputType> m_evals;
};

/**
 * @brief Factory for FeGradProjectionExpr: gradient of a DG field.
 *
 * @tparam Dim            Spatial dimension (deduced from FeSpaceType).
 * @tparam FeSpaceType    FE space type.
 * @tparam DofHandlerType DOF handler type.
 * @param uh          DOF coefficient vector of the field.
 * @param fe_space    FE space used to define the basis.
 * @param dof_handler DOF handler mapping cells to DOF indices.
 * @return FeGradProjectionExpr evaluating grad(u_h) at every quadrature point.
 */
template <typename FeSpaceType, typename DofHandlerType>
FeGradProjectionExpr<FeSpaceType::dim, FeSpaceType, DofHandlerType> grad_proj(
    const la::Vector& uh,
    const FeSpaceType& fe_space,
    const DofHandlerType& dof_handler) {
  return FeGradProjectionExpr<FeSpaceType::dim, FeSpaceType, DofHandlerType>(
      uh, fe_space, dof_handler);
}

//////////////////////////////////////////////////////////////////////////////

/**
 * @class FeExpressionFunctionWrapperTensor
 * @brief Class that wraps a user-provided function that returns a tensor,
 * evaluated at the quadrature points.
 *
 * `order` is the polynomial degree assumed for the function when quadrature
 * rules are chosen; it has no default. For a non-polynomial function use at
 * least p + 1, typically p + 3, where p is the degree of the FE space it is
 * integrated against.
 */

template <std::size_t Dim>
class FeExpressionFunctionWrapperTensor
    : public FeExpressionBase<Dim, FeExpressionFunctionWrapperTensor<Dim>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr uint8_t is_bilinear = IsNothing;

  // using OutputType = Eigen::Matrix<double, Dim * Dim, 1>;
  using OutputType = Eigen::Matrix<double, Dim, Dim>;
  using FuncT = std::function<OutputType(const Eigen::Vector<double, Dim>&)>;

  explicit constexpr FeExpressionFunctionWrapperTensor(
      const FuncT& func, std::size_t order)
      : m_func(func), m_order(order) {};
  FeExpressionFunctionWrapperTensor(const FeExpressionFunctionWrapperTensor&) =
      delete;
  FeExpressionFunctionWrapperTensor& operator=(
      const FeExpressionFunctionWrapperTensor&) = delete;
  FeExpressionFunctionWrapperTensor(FeExpressionFunctionWrapperTensor&&) =
      delete;
  FeExpressionFunctionWrapperTensor& operator=(
      FeExpressionFunctionWrapperTensor&&) = delete;

  template <std::size_t J = 0, std::size_t I = 0>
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
    const Eigen::Index nqpts = fe_values.weights().size();
    assert(fe_values.qpts().cols() == nqpts);
    m_evals.resize(nqpts);
    for (Eigen::Index q = 0; q < nqpts; ++q) {
      m_evals[q] = m_func(fe_values.qpts().col(q));
    }
    return true;
  }

  decltype(auto) evaluatePoly(
      const FeValues<Dim>&,
      std::size_t,
      std::size_t,
      std::size_t,
      std::size_t) const {
    return Eigen::Vector<double, Dim * Dim>::Ones().eval();
  }

  decltype(auto) evaluatePolyCoef(
      const auto&, const auto&, std::size_t, std::size_t) const {
    return Eigen::Vector<double, Dim * Dim>{m_evals[0].reshaped()};
  }

 protected:
  const FuncT m_func;
  mutable std::vector<OutputType> m_evals;
  const std::size_t m_order;
};

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSIONS_FE_EXPR_FUNC_HPP_
