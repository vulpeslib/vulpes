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

#ifndef VULPES_FE_FE_VALUES_HPP_
#define VULPES_FE_FE_VALUES_HPP_

#include <Eigen/Dense>
#include <cstddef>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace fe {

enum UpdateFlags {
  UpdateNothing = 0ULL,
  UpdateValues = 1ULL,
  UpdateGradients = (1ULL << 1ULL),
  UpdateHessians = (1ULL << 2ULL),
  UpdateWeights = (1ULL << 3ULL),
  UpdateQuadraturePts = (1ULL << 4ULL),
};

template <std::size_t Dim>
class FeValues {
 public:
  using real_t = double;
  using PhysicalQPts = Eigen::Matrix<real_t, Dim, -1>;
  using FeValuesScalar = Eigen::Matrix<real_t, -1, -1>;
  using FeValuesGrad = Eigen::Matrix<Eigen::Vector<real_t, Dim>, -1, -1>;
  using QuadtratureWeigths = Eigen::Vector<real_t, -1>;

  template <ShapeKind ShapeKindVal>
  constexpr const auto &getShape() const {
    if constexpr (ShapeKindVal == ShapeKind::Scalar) {
      return m_scalar_shapes;
    } else if constexpr (ShapeKindVal == ShapeKind::Grad) {
      return m_grads_shapes;
    } else {
      static_assert(ShapeKindVal * 0 &&
                    "getShape() not implemented for this ShapeKind");
    }
  }

  template <typename FloatType, typename DofPolicy, typename FeSpace>
  void evalOnReferenceFrame(
      const FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace> &fe_space,
      const qrule::QuadratureRule<FloatType, Dim> &qrule) {
    m_transformation_kind = fe_space.transformationKind();
    //
    const std::size_t basis_size = fe_space.getBasis().size();
    const std::size_t nodes_size = qrule.nodes.size();
    m_scalar_shapes_ref.resize(basis_size, nodes_size);
    m_grads_shapes_ref.resize(basis_size, nodes_size);
    m_scalar_shapes.resize(basis_size, nodes_size);
    m_grads_shapes.resize(basis_size, nodes_size);
    m_physical_qpts_ref.resize(Dim, nodes_size);
    m_quadrature_weights_ref.resize(nodes_size);
    m_quadrature_weights.resize(nodes_size);

    // TODO: choose carefully memory alignment
    for (std::size_t i = 0; i < basis_size; ++i) {
      const auto &basis_func = fe_space.getBasis()[i];
      const auto grad = basis_func.gradient();
      for (std::size_t j = 0; j < nodes_size; ++j) {
        m_scalar_shapes_ref(i, j) =
            vmath::to<real_t>(basis_func.evaluate(qrule.nodes[j].point.data()));
        for (std::size_t d = 0; d < Dim; ++d) {
          m_grads_shapes_ref(i, j)(d) =
              vmath::to<real_t>(grad[d].evaluate(qrule.nodes[j].point.data()));
        }
      }
    }

    for (std::size_t j = 0; j < nodes_size; ++j) {
      m_quadrature_weights_ref(j) = vmath::to<real_t>(qrule.nodes[j].weight);
      for (std::size_t d = 0; d < Dim; ++d) {
        m_physical_qpts_ref(d, j) = vmath::to<real_t>(qrule.nodes[j].point[d]);
      }
    }
  }

  // TODO: index type should be template parameter
  template <typename CellType>
  void evalAndApplyMapping(const CellType &cell, UpdateFlags flag) {
    assert(m_transformation_kind);
    // compute jacobian and stuff
    // TODO
    switch (m_transformation_kind) {
      case TransformationKind::None:
        break;
      case TransformationKind::Simplex:
        evalAndApplyMappingSimplex(cell, flag);
        break;
      case TransformationKind::Tensor:
        evalAndApplyMappingTensor(cell, flag);
        break;
      case TransformationKind::BBox:
        evalAndApplyMappingBBox(cell, flag);
        break;
      default:
        assert(false && "This TransformationKind is not implemented");
        break;
    }
  }

  const auto &weights() const { return m_quadrature_weights; }

 protected:
  real_t m_jacobian_det;
  FeValuesScalar m_scalar_shapes;
  FeValuesGrad m_grads_shapes;
  PhysicalQPts m_physical_qpts;
  QuadtratureWeigths m_quadrature_weights;
  //
  FeValuesScalar m_scalar_shapes_ref;
  FeValuesGrad m_grads_shapes_ref;
  PhysicalQPts m_physical_qpts_ref;
  TransformationKind m_transformation_kind;
  QuadtratureWeigths m_quadrature_weights_ref;

  template <typename CellType>
  void evalAndApplyMappingSimplex(const CellType &, UpdateFlags) {
    // const auto &vtxs = cell.vertices();
    // Eigen::Matrix<real_t, Dim, Dim> jacobian;
    // for (std::size_t d = 0; d < Dim; ++d) {
    //   jacobian.col(0) = vtxs.col(d + 1) - vtxs.col(0);
    // }
    // m_jacobian_det = vmath::abs(vmath::determinant(jacobian));
    // m_physical_qpts_ref = (jacobian * m_physical_qpts).colwise() +
    // vtxs.col(0);
  }
  template <typename CellType>
  void evalAndApplyMappingTensor(const CellType &, UpdateFlags) {}
  template <typename CellType>
  void evalAndApplyMappingBBox(const CellType &cell, UpdateFlags flag) {
    Eigen::Vector<real_t, Dim> jacobian_diag;
    m_jacobian_det = 1.0;
    for (std::size_t d = 0; d < Dim; ++d) {
      jacobian_diag(d) = (cell.bbox(d, 1) - cell.bbox(d, 0)) * 0.5;
      m_jacobian_det *= jacobian_diag(d);
    }

    Eigen::Vector<real_t, Dim> jacobian_diag_inv = {
        jacobian_diag(1) / m_jacobian_det, jacobian_diag(0) / m_jacobian_det};

    for (int64_t i = 0; i < m_quadrature_weights.size(); ++i) {
      m_quadrature_weights[i] = m_quadrature_weights_ref[i] * m_jacobian_det;
    }

    for (int64_t i = 0; i < m_grads_shapes.rows(); ++i) {
      for (int64_t j = 0; j < m_grads_shapes.cols(); ++j) {
        m_grads_shapes(i, j) =
            jacobian_diag_inv.array() * m_grads_shapes_ref(i, j).array();
      }
    }
  }
};
}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_VALUES_HPP_
