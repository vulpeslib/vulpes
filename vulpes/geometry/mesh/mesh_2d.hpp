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

#ifndef VULPES_GEOMETRY_MESH_MESH_2D_HPP_
#define VULPES_GEOMETRY_MESH_MESH_2D_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkIdList.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataReader.h>
#include <vtkPolygon.h>
#include <vtkPolyhedron.h>
#include <vtkSmartPointer.h>
#include <vtkType.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/kdtree.hpp"
#include "vulpes/geometry/mesh/mesh_base.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

/**
 * Properties of the 2D mesh
 * - cell to vertex: vertex are ordered in CCW order for the cell
 * - cell to facet: facets are ordered according to vetexes in CCW order
 * - facet to vertex: two vertexes are always orderered increasingly
 * - facet to cell: the first is the one with correct orientation w.r.t.
 *   the CCW order, the second one is the other. One of the two is -1 if
 *   the facet is on the boundary of the mesh.
 */
template <typename FloatType, typename IndexType>
class Mesh2D : public MeshBase<
                   FloatType,
                   IndexType,
                   2,
                   2,
                   Mesh2D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 2>;
  using BaseType =
      MeshBase<FloatType, IndexType, 2, 2, Mesh2D<FloatType, IndexType>>;
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;
  static inline constexpr IndexType UNDEF = static_cast<IndexType>(-1);

  Mesh2D() = default;

  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildMesh();
  }

  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMap& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices;
    buildMesh();
  }

  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMap& cell_vertices,
      const MeshTag<2>& tags)
      : Mesh2D(vertexes, cell_vertices) {
    this->m_mesh_tags = tags;
  };
  explicit Mesh2D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices,
      const MeshTag<2>& tags)
      : Mesh2D(vertexes, cell_vertices) {
    this->m_mesh_tags = tags;
  };

  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& static_cast<BaseType&>(*this);
  }

  friend bool operator==(const Mesh2D& lhs, const Mesh2D& rhs) {
    return static_cast<const BaseType&>(lhs) ==
           static_cast<const BaseType&>(rhs);
  }

  constexpr IndexType nEntity(std::size_t dim) const {
    if (dim == 0) {
      return this->getVertexes().size();
    } else if (dim == 1) {
      return this->getFacetToCellMap().size();
    } else if (dim == 2) {
      assert(this->m_cell_to_facet.size() == this->m_dual_graph.size());
      return this->getDualMap().size();
    } else {
      assert(false);
      return -1;
    }
  }

  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    if constexpr (dim == 0) {
      return this->getVtxToCellMap();
    } else if constexpr (dim == 1) {
      return this->getFacetToCellMap();
    } else {
      static_assert(dim * 0);
    }
  }

  Mesh2D agglomerate(const std::vector<IndexType>& old_to_new_cell) const {
    auto agg_mesh = this->agglomerateBase(old_to_new_cell);
    PROFILE(agg_mesh.fixVertexAndFacetsOrders());
    return agg_mesh;
  }

  Mesh2D subMesh(const std::vector<IndexType>& cell_ids);

 protected:
  void buildMesh() {
    buildFacetToCellAndCellToFacetAndFacetToVertex();
    this->buildVtxToCell();
    this->buildDualGraph();
  }
  // necessitates m_cell_to_vtx
  void buildFacetToCellAndCellToFacetAndFacetToVertex();
  void fixVertexAndFacetsOrders();
};

extern template class Mesh2D<double, int32_t>;
extern template class Mesh2D<double, uint32_t>;
extern template class Mesh2D<double, int64_t>;
extern template class Mesh2D<double, uint64_t>;

namespace mesh2d {

namespace internal {
template <typename FloatType, typename IndexType>
std::array<std::vector<FloatType>, 2> buildCartesianBbox(
    const Mesh2D<FloatType, IndexType>& mesh,
    IndexType n_cells_x,
    FloatType stretch) {
  constexpr auto MAX = std::numeric_limits<FloatType>::max();
  Point<FloatType, 2> min_corner = Point<FloatType, 2>::Ones() * MAX;
  Point<FloatType, 2> max_corner = -Point<FloatType, 2>::Ones() * MAX;
  for (const auto& point : mesh.getVertexes()) {
    min_corner = min_corner.cwiseMin(point);
    max_corner = max_corner.cwiseMax(point);
  }
  // avoid exact match of cartesian grid with mesh by adding little extra space
  const Point<FloatType, 2> bbox_size = max_corner - min_corner;
  constexpr auto DELTA = 1e-2;
  min_corner -= bbox_size * DELTA;
  max_corner(0) += bbox_size(0) * DELTA;
  using Vectord = Eigen::Vector<FloatType, -1>;
  const Vectord x_grid =
      Vectord::LinSpaced(n_cells_x + 1, min_corner(0), max_corner(0));
  std::array<FloatType, 2> h = {(max_corner(0) - min_corner(0)) / n_cells_x, 0};
  h[1] = h[0] * stretch;
  std::array<std::vector<FloatType>, 2> grids = {
      std::vector<FloatType>{min_corner[0]},
      std::vector<FloatType>{min_corner[1]}};
  for (std::size_t d = 0; d < 2; ++d) {
    std::size_t i = 1;
    do {
      grids[d].push_back(grids[d][0] + i * h[d]);
      i++;
    } while (grids[d].back() < max_corner(d));
  }
  return grids;
}
}  // namespace internal

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> intersectCartesianGrid(
    const Mesh2D<FloatType, IndexType>& mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    FloatType agglomeration_threshold = 0.25);

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> intersectCartesianGrid(
    const Mesh2D<FloatType, IndexType>& mesh,
    IndexType n_cells_x,
    FloatType stretch = 1,
    FloatType agglomeration_threshold = 0.25) {
  const auto grids = internal::buildCartesianBbox(mesh, n_cells_x, stretch);
  return intersectCartesianGrid(mesh, grids, agglomeration_threshold);
};

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> mergeMeshes(
    const Mesh2D<FloatType, IndexType>& mesh_a,
    const Mesh2D<FloatType, IndexType>& mesh_b,
    FloatType atol = 0.0,
    FloatType rtol = 1e-4);

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> read(
    const std::string& filename,
    bool check_vtxs_unique = true,
    bool add_tags = true);

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements = false);

extern template Mesh2D<double, int32_t> intersectCartesianGrid<double, int32_t>(
    const Mesh2D<double, int32_t>&,
    const std::array<std::vector<double>, 2>&,
    double);

extern template Mesh2D<double, int32_t> mergeMeshes<double, int32_t>(
    const Mesh2D<double, int32_t>&,
    const Mesh2D<double, int32_t>&,
    double,
    double);

extern template Mesh2D<double, int32_t> read<double, int32_t>(
    const std::string&, bool, bool);
extern template Mesh2D<double, uint32_t> read<double, uint32_t>(
    const std::string&, bool, bool);
extern template Mesh2D<double, int64_t> read<double, int64_t>(
    const std::string&, bool, bool);
extern template Mesh2D<double, uint64_t> read<double, uint64_t>(
    const std::string&, bool, bool);

extern template Mesh2D<double, int32_t> rectangle<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool);
extern template Mesh2D<double, uint32_t> rectangle<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool);
extern template Mesh2D<double, int64_t> rectangle<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool);
extern template Mesh2D<double, uint64_t> rectangle<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool);

}  // namespace mesh2d

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_2D_HPP_
