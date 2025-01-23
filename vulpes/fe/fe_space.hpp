// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

//////////////////////////////////////////////////////////////////////////////

/**
 * @brief Static class describing the template for a DoF policy
 *
 * A DoF policy is a static class that specify
 *  - buildDofSubdimEntity:
 *    describe how many dofs are associated to sub-dimensional entities
 *    i.e. how many dofs for each vertices, edges, faces, cell
 * - dofsInteractionDistance
 *    distance of interaction of dofs in different cells
 *    e.g. 0 for CG, 1 for DG
 */
template <std::size_t Dim, typename DofPolicy>
struct DofPolicyBase {
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    return DofPolicy::buildDofSubdimEntity(order);
  }
  static constexpr bool dofsInteractionDistance() {
    return DofPolicy::dofsInteractionDistance();
  };
};

/**
 * DoF policy for continuous elements on Q polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceCQ : public DofPolicyBase<Dim, DofPolicyFeSpaceCQ<Dim>> {
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - 1);
    }
    return ndofs;
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

/**
 * DoF policy for continuous elements on P polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceCP : public DofPolicyBase<Dim, DofPolicyFeSpaceCP<Dim>> {
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - d) / d;
    }
    return ndofs;
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

/**
 * DoF policy for discontinuous elements on Q polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceDQ : public DofPolicyBase<Dim, DofPolicyFeSpaceDQ<Dim>> {
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs = {0};
    ndofs[Dim] = vmath::pow(order + 1, Dim);
    return ndofs;
  }
  static constexpr bool dofsInteractionDistance() { return true; };
};

/**
 * DoF policy for discontinuous elements on P polynomial space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceDP : public DofPolicyBase<Dim, DofPolicyFeSpaceDP<Dim>> {
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs = {0};
    ndofs[Dim] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[Dim] *= (order + 1) / d;
    }
    return ndofs;
  }
  static constexpr bool dofsInteractionDistance() { return true; };
};

/**
 * DoF policy for VEM space
 * @see `DofPolicyBase`
 */
template <std::size_t Dim>
struct DofPolicyFeSpaceVEM
    : public DofPolicyBase<Dim, DofPolicyFeSpaceVEM<Dim>> {
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    assert(order > 0);
    std::array<std::size_t, Dim + 1> ndofs;
    using IndexType = decltype(order);
    if constexpr (Dim == 1) {
      ndofs[0] = 1;
      ndofs[1] = order > 1 ? (order - 2) : 0;
    } else if constexpr (Dim == 2) {
      ndofs[0] = 1;
      ndofs[1] = order > 1 ? (order - 2) : 0;
      ndofs[2] =
          order > 1 ? vmath::binomial(order, static_cast<IndexType>(2)) : 0;
    } else if constexpr (Dim == 3) {
      ndofs[0] = 1;
      ndofs[1] = order > 1 ? (order - 2) : 0;
      ndofs[2] =
          order > 1 ? vmath::binomial(order, static_cast<IndexType>(2)) : 0;
      ndofs[3] =
          order > 1 ? vmath::binomial(order + 1, static_cast<IndexType>(3)) : 0;
    } else {
      static_assert(Dim * 0 && "Not implemented");
    }
    return ndofs;
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

//////////////////////////////////////////////////////////////////////////////

/**
 * Definition of the types of cells FE types
 */
enum FeType { Simplex, Tensor, Poly };

/**
 * @brief Class describing the template for a FeSpace
 *
 * A FeSpace class should define
 * - a basis of polynomial in arbitrary float precision
 * - a basis of polynomial in 32bit or 64bit float precision
 * - define on which types of elements `FeType` it can work with
 * - define how many dofs are on any geometrical entity (vertex, edge, ...)
 * - define the dof interaction distance (at which cell distance, in the dual
 * map, two dofs may have non-zero integrals)
 * - polynomial order
 *
 * There are 11 avaiable FE spaces:
 * - Lagrangian/Spectral on Simplex in both Continuous and Discontinuous
 * versions
 * - Lagrangian/Spectral on Tensors in both Continuous and Discontinuous
 * versions
 * - Modal on Simplex in discontinuous version
 * - Modal on Tensor in discontinuous version
 * - VEM
 */
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
class FeSpaceBase {
 public:
  static constexpr std::size_t dim = Dim;
  using real_t = FloatType;
  using FeSpaceType = FeSpace;

  FeSpaceBase(std::size_t order) : m_order(order) {
    m_dofs_for_subdim_entity =
        DofPolicyBase<Dim, DofPolicy>::buildDofSubdimEntity(order);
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
  static constexpr FeType elemType() { return FeSpace::elemType(); };

  /**
   * @brief is defined on something that has [0, 1]^n bbox?
   */
  static constexpr bool needTrasformation() {
    return FeSpace::needTrasformation();
  };

  /**
   * @brief transform a point in [0, 1]^n to the needed space
   */
  static constexpr const auto& getMapping() { return FeSpace::getMapping(); };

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
   *      in the discontinous case is 1 b.c. each dof belongs to one cell and
   *      there are the coupling terms to take into consideration
   */
  static constexpr bool dofsInteractionDistance() {
    return DofPolicyBase<Dim, DofPolicy>::dofsInteractionDistance();
  };

  /**
   * @brief Get the polynomial order of the FE Space
   */
  constexpr std::size_t order() const { return m_order; }

 protected:
  FeSpace* self() { return static_cast<FeSpace*>(this); }
  const FeSpace* self() const { return static_cast<const FeSpace*>(this); }

  const std::size_t m_order;
  std::array<std::size_t, Dim + 1> m_dofs_for_subdim_entity;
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
