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
#include "vulpes/geometry/mapping.hpp"
#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace fe {

enum UpdateFlags : uint32_t {
  UpdateNothing = 0ULL,
  UpdateMapping = (1ULL << 0ULL),
  UpdateValues = (1ULL << 1ULL),
  UpdateGradients = (1ULL << 2ULL),
  UpdateHessians = (1ULL << 3ULL),
  UpdateWeights = (1ULL << 4ULL),
  UpdateQuadraturePts = (1ULL << 5ULL),
  UpdateNormals = (1ULL << 6ULL),
  UpdateId = (1ULL << 6ULL),
  UpdateAll = 0xFFFFFFFFUL,
};
using UpdateFlagsType = std::underlying_type_t<UpdateFlags>;

template <std::size_t Dim>
class FeValues {
 public:
  using real_t = double;
  using PhysicalQPts = Eigen::Matrix<real_t, Dim, -1>;
  using FeValuesScalar = Eigen::Matrix<real_t, -1, -1>;
  using FeValuesGrad = Eigen::Matrix<Eigen::Vector<real_t, Dim>, -1, -1>;
  using QuadtratureWeigths = Eigen::Vector<real_t, -1>;

  constexpr const auto &getShapeEval() const { return m_scalar_shapes; }
  constexpr const auto &getGradEval() const { return m_grads_shapes; }
  constexpr const Eigen::Vector<real_t, Dim> &getFaceNormal() const {
    return m_face_normal;
  }

  template <typename FloatType, typename Polynomial>
  void evalOnReferenceFrame(
      const std::vector<Polynomial> &basis,
      const qrule::QuadratureRule<FloatType, Dim> &qrule) {
    const int64_t basis_size = basis.size();
    const int64_t nodes_size = qrule.nodes.size();
    if ((m_scalar_shapes_ref.rows() != basis_size) ||
        (m_scalar_shapes_ref.cols() != nodes_size)) {
      m_scalar_shapes_ref.resize(basis_size, nodes_size);
      m_grads_shapes_ref.resize(basis_size, nodes_size);
      m_scalar_shapes.resize(basis_size, nodes_size);
      m_grads_shapes.resize(basis_size, nodes_size);
      m_physical_qpts_ref.resize(Dim, nodes_size);
      m_quadrature_weights_ref.resize(nodes_size);
      m_quadrature_weights.resize(nodes_size);
    }

    // TODO: choose carefully memory alignment
    for (int64_t i = 0; i < basis_size; ++i) {
      const auto &basis_func = basis[i];
      const auto grad = basis_func.gradient();
      for (int64_t j = 0; j < nodes_size; ++j) {
        m_scalar_shapes_ref(i, j) =
            vmath::to<real_t>(basis_func.evaluate(qrule.nodes[j].point.data()));
        for (std::size_t d = 0; d < Dim; ++d) {
          m_grads_shapes_ref(i, j)(d) =
              vmath::to<real_t>(grad[d].evaluate(qrule.nodes[j].point.data()));
        }
      }
    }

    for (int64_t j = 0; j < nodes_size; ++j) {
      m_quadrature_weights_ref(j) = vmath::to<real_t>(qrule.nodes[j].weight);
      for (std::size_t d = 0; d < Dim; ++d) {
        m_physical_qpts_ref(d, j) = vmath::to<real_t>(qrule.nodes[j].point[d]);
      }
    }
  }

  // TODO: index type should be template parameter
  template <typename CellType>
  void evalAndApplyMapping(const CellType &cell, UpdateFlagsType flags,
                           std::size_t face_id = 0) {
    if (flags & UpdateMapping) {
      const auto stretch = (cell.bbox().col(1) - cell.bbox().col(0)) * 0.5;
      const auto center = (cell.bbox().col(1) + cell.bbox().col(0)) * 0.5;
      using MappingType = decltype(m_mapping)::element_type;
      m_mapping = std::make_unique<MappingType>(stretch, center);
    }

    if (flags & UpdateWeights) {
      for (int64_t i = 0; i < m_quadrature_weights.size(); ++i) {
        m_quadrature_weights[i] =
            m_quadrature_weights_ref[i] * m_mapping->jacobianDet({});
      }
    }

    if (flags & UpdateGradients) {
      for (int64_t i = 0; i < m_grads_shapes.rows(); ++i) {
        for (int64_t j = 0; j < m_grads_shapes.cols(); ++j) {
          m_grads_shapes(i, j) = m_mapping->jacobianInv({}).array() *
                                 m_grads_shapes_ref(i, j).array();
        }
      }
    }

    if (flags & UpdateNormals) {
      m_face_normal = cell.normals().col(face_id);
    }
  }

  const auto &weights() const { return m_quadrature_weights; }
  const auto &getMapping() const { return *m_mapping; }

 protected:
  real_t m_jacobian_det;
  FeValuesScalar m_scalar_shapes;
  FeValuesGrad m_grads_shapes;
  PhysicalQPts m_physical_qpts;
  QuadtratureWeigths m_quadrature_weights;
  Eigen::Vector<real_t, Dim> m_face_normal;
  //
  FeValuesScalar m_scalar_shapes_ref;
  FeValuesGrad m_grads_shapes_ref;
  PhysicalQPts m_physical_qpts_ref;
  QuadtratureWeigths m_quadrature_weights_ref;
  //
  std::unique_ptr<geometry::CartesianMapping<real_t, Dim>> m_mapping;
};
}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_VALUES_HPP_
