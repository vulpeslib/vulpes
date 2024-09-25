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

#ifndef VULPES_GEOMETRY_MESH_HPP_
#define VULPES_GEOMETRY_MESH_HPP_

#include <cstddef>
#include <cstdint>

#include "vulpes/datastructure/crs_map.hpp"

namespace vulpes {
namespace geometry {

template <typename DataType, std::size_t Dim>
using Point = Eigen::Matrix<DataType, Dim, 1, Eigen::ColMajor>;

template <typename FloatType, typename IndexType, IndexType OuterDim,
          IndexType SelfDim, typename Derived>
class MeshBase {
 public:
  static constexpr IndexType outer_dim = OuterDim;
  static constexpr IndexType self_dim = SelfDim;
  static constexpr bool is_manifold = !(outer_dim == self_dim);
  using SelfPoint = Point<FloatType, SelfDim>;

 protected:
  std::vector<SelfPoint> m_vertexes;
  datastructure::CrsMap<FloatType, IndexType> m_dual_graph;
};

// TODO: specializations for fixes dimensions
// TODO: specialization for cartesian mesh

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_HPP_