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

#ifndef VULPES_FE_FE_SPACE_HPP_
#define VULPES_FE_FE_SPACE_HPP_

#include <cstddef>
#include <vector>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace fe {

template <typename DataType, std::size_t Dim>
using Point = vulpes::geometry::Point<DataType, Dim>;

enum ShapeKind { Scalar, Grad, Hessian };
constexpr std::size_t k_num_shape_kinds = 3;

template <std::size_t Dim, typename FloatType, typename FeSpace>
class FeSpaceBase {
 public:
  static constexpr std::size_t dim = Dim;
  using real_t = FloatType;

  FeSpaceBase(std::size_t order)
      : m_order(order),
        m_num_dofs(computeNumDofs(order)),
        m_num_geo_dofs(computeNumGeoDofs(order)),
        m_dofs_for_subdim_entity(buildDofSubdimEntity(order)) {}

  template <typename MeshType>
  Point<FloatType, Dim> computeDofSupport(const MeshType& mesh,
                                          std::size_t enhanced_cell_id) const {
    return static_cast<const FeSpace*>(this)->computeDofSupport(
        mesh, enhanced_cell_id);
  };
  const std::vector<Point<FloatType, Dim>>& getReferenceSupport() const {
    return static_cast<const FeSpace*>(this)->getReferenceSupport();
  };
  std::size_t getNumDofs() const { return m_num_dofs; };
  std::size_t getNumGeoDofs() const { return m_num_geo_dofs; };

  // const Polynomial<Dim, FloatType> &getBasisFunc(std::size_t index) const {
  //   return static_cast<FeSpace *>(this)->getBasisFunc(index);
  // }

  // constraint on cell shape (simplex, tensor, general)
  static constexpr std::size_t cellConstraint() {
    return FeSpace::cellConstraint();
  };

  std::size_t getNumDofsForSubdimEntity(std::size_t dim) const {
    return m_dofs_for_subdim_entity[dim];
  }

  // cell distance (on the dual graph) up to which compute dof interaction
  // e.g. in the continuous FE is 0 b.c. a dof belongs to all the cells
  //      in the discontinous case is 1 b.c. each dof belongs to one cell and
  //      there are the coupling terms to take into consideration
  static constexpr bool dofsInteractionDistance() {
    return FeSpace::dofsInteractionDistance();
  };

 protected:
  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    return FeSpace::buildDofSubdimEntity(order);
  }
  static std::size_t computeNumDofs(std::size_t order) {
    return FeSpace::computeNumDofs(order);
  }
  static std::size_t computeNumGeoDofs(std::size_t order) {
    return FeSpace::computeNumGeoDofs(order);
  }

  const std::size_t m_order;
  const std::size_t m_num_dofs;
  const std::size_t m_num_geo_dofs;
  const std::array<std::size_t, Dim + 1> m_dofs_for_subdim_entity;
};

template <std::size_t Dim, typename FloatType>
class FeSpaceCQ
    : public FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>> {
 public:
  using FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>>::FeSpaceBase;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - 1);
    }
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    return vmath::upow(order + 1, Dim);
  }
  static std::size_t computeNumGeoDofs(std::size_t order) {
    return vmath::upow(order + 1, Dim);
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

template <std::size_t Dim, typename FloatType>
class FeSpaceCP
    : public FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>> {
 public:
  using FeSpaceBase<Dim, FloatType, FeSpaceCQ<Dim, FloatType>>::FeSpaceBase;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[0] = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      ndofs[d] = ndofs[d - 1] * (order - 1) / d;
    }
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    std::size_t res = 1;
    for (std::size_t d = 1; d < Dim + 1; ++d) {
      res *= (order + 1) / d;
    }
    return res;
  }
  static std::size_t computeNumGeoDofs(std::size_t order) {
    return FeSpaceCQ<Dim, FloatType>::computeNumDofs(order);
  }
  static constexpr bool dofsInteractionDistance() { return false; };
};

template <std::size_t Dim, typename FloatType>
class FeSpaceDQ
    : public FeSpaceBase<Dim, FloatType, FeSpaceDQ<Dim, FloatType>> {
 public:
  using FeSpaceBase<Dim, FloatType, FeSpaceDQ<Dim, FloatType>>::FeSpaceBase;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[Dim] = vmath::upow(order + 1, Dim);
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    return vmath::upow(order + 1, Dim);
  }
  static std::size_t computeNumGeoDofs(std::size_t order) {
    return vmath::upow(order + 1, Dim);
  }
  static constexpr bool dofsInteractionDistance() { return true; };
};

template <std::size_t Dim, typename FloatType>
class FeSpaceDModal
    : public FeSpaceBase<Dim, FloatType, FeSpaceDModal<Dim, FloatType>> {
 public:
  using FeSpaceBase<Dim, FloatType, FeSpaceDModal<Dim, FloatType>>::FeSpaceBase;

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    std::array<std::size_t, Dim + 1> ndofs;
    ndofs[Dim] = vmath::upow(order + 1, Dim);
    return ndofs;
  }
  static std::size_t computeNumDofs(std::size_t order) {
    return vmath::upow(order + 1, Dim);
  }
  static std::size_t computeNumGeoDofs(std::size_t order) {
    return vmath::upow(order + 1, Dim);
  }
  static constexpr bool dofsInteractionDistance() { return true; };
};

// template <std::size_t Dim, typename FloatType>
// class FeSpaceVem : FeSpaceBase<Dim, FloatType, FeSpaceVem> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceVem>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[0] = 1;
//     for (std::size_t d = 1; d < Dim + 1; ++d) {
//       ndofs[d] = ndofs[d - 1] * (order - 1);
//     }
//     return ndofs;
//   }
// };

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACE_HPP_
