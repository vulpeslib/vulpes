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

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace fe {

template <typename DataType, std::size_t Dim>
using Point = vulpes::geometry::Point<DataType, Dim>;

template <std::size_t Dim, typename FloatType, typename FeSpace>
class FeSpaceBase {
 public:
  static constexpr std::size_t dim = Dim;

  FeSpaceBase(std::size_t order)
      : m_order(order), m_dofs_for_subdim_entity(buildDofSubdimEntity(order)) {}

  template <typename MeshType>
  Point<FloatType, Dim> computeDofSupport(const MeshType &mesh,
                                          std::size_t enhanced_cell_id) const {
    return static_cast<const FeSpace *>(this)->computeDofSupport(mesh,
                                                           enhanced_cell_id);
  };
  const std::vector<Point<FloatType, Dim>> &getReferenceSupport() const {
    return static_cast<const FeSpace *>(this)->getReferenceSupport();
  };
  std::size_t getNumDofs() const {
    return static_cast<const FeSpace *>(this)->getNumDofs();
  };
  std::size_t getNumGeoDofs() const {
    return static_cast<const FeSpace *>(this)->getNumGeoDofs();
  };

  // const Polynomial<Dim, FloatType> &getBasisFunc(std::size_t index) const {
  //   return static_cast<FeSpace *>(this)->getBasisFunc(index);
  // }

  // constraint on cell shape (simplex, tensor, general)
  static constexpr std::size_t cellConstraint() {
    return FeSpace::cellConstraint();
  };

  static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
      std::size_t order) {
    return FeSpace::buildDofSubdimEntity(order);
  }

  std::size_t getNumDofsForSubdimEntity(std::size_t dim) const {
    return m_dofs_for_subdim_entity[dim];
  }

 protected:
  const std::size_t m_order;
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

  std::size_t getNumDofs() const { return vmath::upow(this->m_order + 1, Dim); }
};

// template <std::size_t Dim, typename FloatType>
// class FeSpaceDiscontinuous : FeSpaceBase<Dim, FloatType,
// FeSpaceDiscontinuous> {
//  public:
//   using FeSpaceBase<Dim, FloatType, FeSpaceDiscontinuous>::FeSpaceBase;

//   static std::array<std::size_t, Dim + 1> buildDofSubdimEntity(
//       std::size_t order) {
//     std::array<std::size_t, Dim + 1> ndofs;
//     ndofs[Dim] = vmath::upow(order + 1, Dim);
//     return ndofs;
//   }
// };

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
