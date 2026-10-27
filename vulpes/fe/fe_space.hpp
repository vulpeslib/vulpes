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

#ifndef VULPES_FE_FE_SPACE_HPP_
#define VULPES_FE_FE_SPACE_HPP_

#include <gmpxx.h>

#include <cstddef>
#include <vector>

#include "vulpes/fe/dof_policy.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace fe {

template <typename DataType, std::size_t Dim>
using Point = geometry::Point<DataType, Dim>;

/**
 * Definition of the types of cells FE types
 */
enum FeType : uint8_t { Simplex, Tensor, Poly };

/**
 * @brief Class describing the template for a FeSpace
 *
 * A FeSpace class should define
 * - a basis of polynomial in arbitrary float precision
 * - a basis of polynomial in 32bit or 64bit float precision
 * - define on which types of elements `FeType` it can work with
 * - define how many dofs are on any geometrical entity (vertex, edge, ...) via
 * the DofPolicy
 * - define the dof interaction distance (at which cell distance, in the dual
 * map, two dofs may have non-zero integrals). For all continuous elements is 0,
 * for DG is 1 since we have the face-face coupling.
 * - polynomial order
 *
 * There are 11 available FE spaces:
 * - Lagrangian/Spectral on Simplex in both Continuous and Discontinuous
 * versions
 * - Lagrangian/Spectral on Tensors in both Continuous and Discontinuous
 * versions
 * - Modal on Simplex in discontinuous version
 * - Modal on Tensor in discontinuous version
 * - VEM (experimental: its integrator, integrator_vem.hpp, is a sketch)
 */
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
class FeSpaceBase {
 public:
  inline static constexpr std::size_t dim = Dim;
  inline static constexpr std::size_t fe_space_dim = 1;
  inline static constexpr bool needBasisScaling() { return false; }
  using real_t = FloatType;
  using FeSpaceType = FeSpace;

  explicit FeSpaceBase(std::size_t order)
      : m_order(order),
        m_dofs_for_subdim_entity(
            DofPolicyBase<Dim, DofPolicy>::buildDofSubdimEntity(order)),
        m_dof_policy(order) {
    if constexpr (std::is_same_v<FloatType, mpf_class>) {
      mpf_set_default_prec(256);
    }
  }

  /**
   * @brief get the polynomial basis in arbitrary precision
   * @return vector of Polynomial
   */
  const auto& getBasis() const { return self()->getBasis(); }
  /**
   * @brief get the polynomial basis in fixed precision
   * @return vector of Polynomial
   */
  const auto& getBasisFast() const { return self()->getBasisFast(); }

  /**
   * @brief constraint on cell shape (simplex, tensor, general)
   */
  inline static constexpr FeType elemType() { return FeSpace::elemType(); };

  /**
   * @brief Get the geometrical mapping that maps a cell to the reference
   * element (on which are defined the basis functions)
   */
  template <typename CellType>
  inline static constexpr auto getMapping(const CellType& cell) {
    return FeSpace::getMapping(cell);
  };

  /**
   * @brief Statically define which geometrical features of a cell are needed
   * during integration.
   */
  inline static constexpr geometry::CellInitOptionsType cellInitOptions() {
    return FeSpace::cellInitOptions();
  };

  /**
   * @brief number of DoFs associated with each geometric entity
   * (vtx = 0, edges = 1, faces = 2 or volume cells = 3)
   */
  std::size_t getNumDofsForSubdimEntity(std::size_t dim) const {
    return m_dofs_for_subdim_entity[dim];
  }

  /**
   * cell distance (on the dual graph) up to which compute dof interaction
   * e.g. in the continuous FE is 0 b.c. a dof belongs to all the cells
   *      in the discontinuous case is 1 b.c. each dof belongs to one cell and
   *      there are the coupling terms to take into consideration
   */
  static constexpr bool dofsInteractionDistance() {
    return DofPolicyBase<Dim, DofPolicy>::dofsInteractionDistance();
  };

  /**
   * @brief Get the polynomial order of the FE Space
   */
  constexpr std::size_t order() const { return m_order; }

  /**
   * @brief From the global descriptors of a dof, get the dof in local cell
   * enumeration.
   *
   * @param mesh the mesh
   * @param cell_id global id of the cell in consideration (with MPI is the
   * (global) id in local proc enumeration)
   * @param owning_enty_id id of the geometric entity that owns the dof (e.g.
   * the dof may belong to a vertex, an edge, a face or be internal to the cell)
   * @param enty_dim dimension of the entity, that is this specify if the entity
   * considered in the previous parameter is a vertex (0), and edge (2) etc.
   * @param enty_multiplicity id within the entity, e.g. to an edge might belong
   * more than one dof, this indicates which is the id within these
   */
  template <typename MeshType>
  constexpr MeshType::index_t dofToCellDof(
      const MeshType& mesh,
      MeshType::index_t cell_id,
      MeshType::index_t owning_enty_id,
      MeshType::index_t enty_dim,
      MeshType::index_t enty_multiplicity) const {
    return m_dof_policy.dofToCellDof(
        mesh, cell_id, owning_enty_id, enty_dim, enty_multiplicity);
  }

 protected:
  FeSpace* self() { return static_cast<FeSpace*>(this); }
  const FeSpace* self() const { return static_cast<const FeSpace*>(this); }

  const std::size_t m_order;
  std::array<std::size_t, Dim + 1> m_dofs_for_subdim_entity;
  DofPolicy m_dof_policy;
};

//////////////////////////////////////////////////////////////////////////////

namespace internal {
using real_t = mpf_class;

/**
 * @brief: Estimate condition number of a dense matrix using SVD
 */
inline double conditionNumber(const Eigen::MatrixXd& A) {
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A);
  const auto& singularValues = svd.singularValues();
  const double condNum =
      singularValues(0) / singularValues(singularValues.size() - 1);
  return condNum;
}

/**
 * @brief: Build Vandermonde matrix for a polynomial of P space
 */
template <typename FloatType, std::size_t Dim>
Eigen::Matrix<FloatType, -1, -1> buildVandermonde(
    const std::vector<Point<FloatType, Dim>>& points) {
  const auto n = points.size();

  Eigen::Matrix<FloatType, -1, -1> V = decltype(V)::Ones(n, n);
  for (std::size_t p = 0; p < n; ++p) {
    const auto& point = points[p];
    for (std::size_t l = 1; l < n; ++l) {
      const auto exps = monomial::getMonomial<Dim, std::size_t>(l);
      for (std::size_t d = 0; d < Dim; ++d) {
        V(p, l) *= vmath::pow(point[d], exps[d]);
      }
    }
  }

  return V;
}

/**
 * @brief: Invert a matrix, use partial pivot if we have exact arithmetic
 */
template <typename FloatType>
Eigen::Matrix<FloatType, -1, -1> computeInverse(
    const Eigen::Matrix<FloatType, -1, -1>& matrix) {
  using MatrixType = Eigen::Matrix<FloatType, -1, -1>;
  // if we have exact rational representation, minimize number of operations
  if constexpr (std::is_same_v<FloatType, mpq_class>) {
    Eigen::PartialPivLU<MatrixType> lu_decomp(matrix);
    return lu_decomp.inverse();
  } else {
    Eigen::FullPivLU<MatrixType> lu_decomp(matrix);
    return lu_decomp.inverse();
  }
}

/**
 * @brief: Compute the coefficients of interpolatory lagrangian polynomials of a
 * set of points
 */
template <std::size_t Dim, typename FloatType>
Eigen::Matrix<FloatType, -1, -1> computeLagrangianPolyCoef(
    const std::vector<Point<FloatType, Dim>>& points) {
  const auto V = buildVandermonde<FloatType, Dim>(points);
  return computeInverse(V);
}

}  // namespace internal

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACE_HPP_
