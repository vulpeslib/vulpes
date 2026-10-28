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

#ifndef VULPES_FE_FE_VALUES_HPP_
#define VULPES_FE_FE_VALUES_HPP_

#include <cstddef>
#include <memory>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mapping.hpp"
#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace fe {

/**
 * @brief Flags that indicate which parts of FeValues shall be updated on each
 * cell
 */
enum UpdateFlags : uint32_t {
  UpdateNothing = 0ULL,
  UpdateMapping = (1ULL << 0ULL),
  UpdateValues = (1ULL << 1ULL),
  UpdateGradients = (1ULL << 2ULL),
  UpdateHessians = (1ULL << 3ULL),
  UpdateWeights = (1ULL << 4ULL),
  UpdateQuadraturePts = (1ULL << 5ULL),
  UpdateNormals = (1ULL << 6ULL),
  UpdateId = (1ULL << 7ULL),
  UpdateNeighborCell = (1ULL << 8ULL),
  UpdateNeighborValues = (1ULL << 9ULL),
  UpdateAll = 0xFFFFFFFFUL,
};
using UpdateFlagsType = std::underlying_type_t<UpdateFlags>;

/**
 *
 * @brief This class works as a cache table for computing efficiently the value
 * of the basis function and its derivatives for each cell.
 *
 * The values of the basis function and its derivatives are saved for the
 * reference element (when calling `evalOnReferenceFrame`) and the then they are
 * updated for each cell (when calling `evalAndApplyMapping`). Computing the
 * values on the reference cell is usually expensive since the polynomial of the
 * basis function is saved in arbitrary precision. The update is usually fast
 * and involves computing some properties of the mapping function. We minimize
 * the computations by indicating what needs an update using `UpdateFlags`.
 *
 * In DG elements it happens that a cell needs the values of the neighbour. To
 * accommodate this necessity the class *owns* a pointer to the `FeValues` of
 * the neighbour.
 */
template <std::size_t Dim>
class FeValues {
 public:
  using real_t = double;
  using index_t = int32_t;
  using PhysicalQPts = Eigen::Matrix<real_t, Dim, -1>;
  using FeValuesScalar = Eigen::Matrix<real_t, -1, -1>;
  using FeValuesGrad = Eigen::Matrix<Eigen::Vector<real_t, Dim>, -1, -1>;
  using QuadtratureWeigths = Eigen::Vector<real_t, -1>;

  constexpr const auto& getShapeEval() const { return m_scalar_shapes; }
  constexpr const auto& getGradEval() const { return m_grads_shapes; }
  constexpr const auto& weights() const { return m_quadrature_weights; }
  constexpr auto& weights() { return m_quadrature_weights; }
  constexpr const auto& qpts() const { return m_physical_qpts; }
  constexpr auto& qpts() { return m_physical_qpts; }
  constexpr const auto& weightsRef() const { return m_quadrature_weights_ref; }
  constexpr auto& weightsRef() { return m_quadrature_weights_ref; }
  constexpr const auto& qptsRef() const { return m_physical_qpts_ref; }
  constexpr auto& qptsRef() { return m_physical_qpts_ref; }
  /// Basis tabulated by the last evalOnReferenceFrame, to compare by address.
  constexpr const void* tabulatedBasis() const { return m_tabulated_basis; }

  constexpr const Eigen::Vector<real_t, Dim>& getFaceNormal() const {
    return m_face_normal;
  }
  void setFaceNormal(const Eigen::Vector<real_t, Dim>& normal) {
    m_face_normal = normal;
  }
  constexpr bool hasFaceNeigh() const { return m_face_has_neigh; }
  void setHasFaceNeigh(bool has_neigh) { m_face_has_neigh = has_neigh; }
  index_t getCellId() const { return m_cell_id; }
  void setCellId(index_t cell_id) { m_cell_id = cell_id; }
  /// sqrt(det J) of the cell mapping, the factor scaled bases are divided by
  real_t basisScaling() const { return m_basis_scaling; }
  void setBasisScaling(real_t scaling) { m_basis_scaling = scaling; }
  index_t getFaceId() const { return m_face_id; }
  void setFaceId(index_t face_id) { m_face_id = face_id; }

  /**
   * @brief Compute and cache the evaluation of the basis on the quadrature
   * points passed as argument. This is usually called just once with quadrature
   * points mapped on the reference cell.
   */
  template <typename FloatType, typename Polynomial>
  void evalOnReferenceFrame(
      const std::vector<Polynomial>& basis,
      const qrule::QuadratureRule<FloatType, Dim>& qrule) {
    const int64_t basis_size = basis.size();
    const int64_t nodes_size = qrule.nodes.size();
    if ((m_scalar_shapes_ref.rows() != basis_size) ||
        (m_scalar_shapes_ref.cols() != nodes_size)) {
      m_scalar_shapes_ref.resize(basis_size, nodes_size);
      m_grads_shapes_ref.resize(basis_size, nodes_size);
      m_scalar_shapes.resize(basis_size, nodes_size);
      m_grads_shapes.resize(basis_size, nodes_size);
      m_physical_qpts_ref.resize(Dim, nodes_size);
      m_physical_qpts.resize(Dim, nodes_size);
      m_quadrature_weights_ref.resize(nodes_size);
      m_quadrature_weights.resize(nodes_size);
    }

    // TODO: choose carefully memory alignment
    // TODO: update only what needed
    for (int64_t i = 0; i < basis_size; ++i) {
      const auto& basis_func = basis[i];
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
    m_tabulated_basis = &basis;
  }

  /**
   * @brief Update the local cache values on the physical element by passing the
   * mapping and a flag signaling which values to update (e.g., gradients,
   * quadrature points, ...)
   */
  template <typename MappingType>
  void evalAndApplyMapping(const MappingType& mapping, UpdateFlagsType flags) {
    if (flags & UpdateWeights) {
      for (int64_t i = 0; i < m_quadrature_weights.size(); ++i) {
        m_quadrature_weights[i] =
            m_quadrature_weights_ref[i] * mapping.jacobianDet({});
      }
    }

    if (flags & UpdateGradients) {
      for (int64_t i = 0; i < m_grads_shapes.rows(); ++i) {
        for (int64_t j = 0; j < m_grads_shapes.cols(); ++j) {
          m_grads_shapes(i, j) = mapping.jacobianInv({}).array() *
                                 m_grads_shapes_ref(i, j).array();
        }
      }
    }

    if (flags & UpdateValues) {
      m_scalar_shapes = m_scalar_shapes_ref;
    }

    if (flags & UpdateQuadraturePts) {
      mapping.transform(m_physical_qpts_ref, m_physical_qpts);
    }
  }

  void createNeighValues() {
    m_fe_values_neigh = std::make_unique<FeValues<Dim>>();
  }
  auto& neighValues() { return *m_fe_values_neigh; }
  const auto& neighValues() const { return *m_fe_values_neigh; }

 protected:
  // storage of values on physical cell
  FeValuesScalar m_scalar_shapes;
  FeValuesGrad m_grads_shapes;
  PhysicalQPts m_physical_qpts;
  QuadtratureWeigths m_quadrature_weights;
  Eigen::Vector<real_t, Dim> m_face_normal;
  bool m_face_has_neigh;
  index_t m_cell_id;
  real_t m_basis_scaling = 1.0;
  index_t m_face_id;
  // storage of values on reference cell
  FeValuesScalar m_scalar_shapes_ref;
  FeValuesGrad m_grads_shapes_ref;
  PhysicalQPts m_physical_qpts_ref;
  QuadtratureWeigths m_quadrature_weights_ref;
  const void* m_tabulated_basis = nullptr;
  // neighbor fe values
  std::unique_ptr<FeValues<Dim>> m_fe_values_neigh;
};
}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_VALUES_HPP_
