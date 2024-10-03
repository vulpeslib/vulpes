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

#ifndef VULPES_GEOMETRY_MESHER_HPP_
#define VULPES_GEOMETRY_MESHER_HPP_

#include <Eigen/Dense>
#include <cassert>
#include <cstdint>
#include <random>
#include <unordered_map>

#include "vulpes/geometry/distance.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/voronoi.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/random/additive_recurrence.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace geometry {

namespace polymesher {

template <typename FloatType>
struct PolyMesherParams {
  const FloatType area_relax = 2.0;  // c
  const FloatType toll = 1e-4;
  const FloatType finite_difference_h = 1e-8;  // \epsilon
  const FloatType reflection_relax = 0.85;     // \eta
  const size_t max_iter = 1000;
  const FloatType clipping_relax = 0.3;
  const FloatType collapse_edge_toll = 0.1;  // \epsilon_a
};
}  // namespace polymesher

// Wrapper of voro++ and helper functions for polymesher
namespace {
template <typename FloatType>
void print(const std::vector<Point<FloatType, 2>>& pts, std::string s = "") {
  std::printf("# %ld %s\n", pts.size(), s.c_str());
  for (const auto& pt : pts) std::printf("%f,%f\n", pt[0], pt[1]);
}

template <typename FloatType>
void print(const std::vector<Point<FloatType, 3>>& pts, std::string s = "") {
  std::printf("# %ld %s\n", pts.size(), s.c_str());
  for (const auto& pt : pts) std::printf("%f,%f,%f\n", pt[0], pt[1], pt[2]);
}

std::pair<double, double> updateVoronoiCentroid2D(
    const std::array<Point<double, 2>, 2>& bbox,
    std::vector<Point<double, 2>>& points, size_t n_inside_seeds) {
  double err = 0.0;
  double total_area = 0.0;

  voronoi2D(bbox, points,
            [&](const voro::voronoicell_neighbor_2d& cell, auto id) {
              double cx, cy, area;
              cell.centroid(cx, cy, area);
              assert(area == cell.area());
              points[id][0] += cx;
              points[id][1] += cy;
              // the point may be outside due to the adjustment
              // however we are interested in an estimate of the error
              if (id < (int32_t)n_inside_seeds) {
                err += (cx * cx + cy * cy) * area * area;
                total_area += area;
              }
            });

  const double total_err =
      std::sqrt(err) * points.size() / std::pow(total_area, 1.5);
  return {total_err, total_area};
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
Point<FloatType, Dim> computeGradient(
    const Point<FloatType, Dim> x,
    const DistanceExpression<double, Dim, D>& distanceFunction, IndexType idx,
    FloatType finite_difference_h) {
  Point<FloatType, Dim> gradient;
  for (size_t d = 0; d < Dim; ++d) {
    Point<double, Dim> x_plus = x, x_minus = x;
    x_plus[d] += finite_difference_h;
    x_minus[d] -= finite_difference_h;
    // TODO: trunc computations of distance at j-th index
    const auto d_x_plus = computeDistance(x_plus, distanceFunction);
    const auto d_x_minus = computeDistance(x_minus, distanceFunction);
    if (idx == -1) {
      gradient[d] = d_x_plus.back() - d_x_minus.back();

    } else {
      gradient[d] = d_x_plus[idx] - d_x_minus[idx];
    }
    gradient[d] /= 2.0 * finite_difference_h;
  }
  return gradient;
}

template <int32_t Dim, typename D>
Mesh2D<double, int32_t> computeVoronoiMesh2D(
    const std::array<Point<double, 2>, 2>& bbox,
    const std::vector<Point<double, 2>>& points,
    const DistanceExpression<double, Dim, D>& distanceFunction) {
  // the square of the euclidean distance
  constexpr double same_vertex_distance_tol = 1e-30;

  datastructure::CrsMapUncompressed<int32_t, int32_t> vertices_idxs;
  std::vector<Point<double, 2>> vertices;
  std::vector<bool> visited(points.size(), false);
  std::vector<int32_t> neighs_buffer(128);
  std::vector<double> vertices_buffer(128);

  voronoi2D(
      bbox, points, [&](const voro::voronoicell_neighbor_2d& cell, auto id) {
        cell.neighbors(neighs_buffer);
        cell.ordered_vertices(points[id][0], points[id][1], vertices_buffer);
        const size_t n_cell_vtxs = vertices_buffer.size() / 2;

        // if the cell is internal to the domain
        if (computeDistance(points[id], distanceFunction).back() <= 0.0) {
          // for each vertex of this cell
          for (size_t vid = 0; vid < n_cell_vtxs; ++vid) {
            bool collision_found = false;
            // for each cell in the neighbourhood
            for (size_t cidn = 0;
                 cidn < neighs_buffer.size() && !collision_found; ++cidn) {
              const int32_t neigh = neighs_buffer[cidn];
              if (visited[neigh]) {
                const size_t n_neigh_vtxs = vertices_idxs.getRow(neigh).size();
                for (size_t vidn = 0; vidn < n_neigh_vtxs; ++vidn) {
                  const double dx =
                      vertices[vertices_idxs.getRow(neigh)[vidn]][0] -
                      vertices_buffer[2 * vid];
                  const double dy =
                      vertices[vertices_idxs.getRow(neigh)[vidn]][1] -
                      vertices_buffer[2 * vid + 1];
                  const double dist_sqrd = dx * dx + dy * dy;
                  if (dist_sqrd < same_vertex_distance_tol) {
                    collision_found = true;
                    vertices_idxs.getRow(id).push_back(
                        vertices_idxs.getRow(neigh)[vidn]);
                    break;
                  }
                }
              }
            }

            if (!collision_found) {
              vertices.emplace_back(vertices_buffer[2 * vid],
                                    vertices_buffer[2 * vid + 1]);
              vertices_idxs.getRow(id).push_back(vertices.size() - 1);
            }
          }
          visited[id] = true;
        }
      });
  return Mesh2D<double, int32_t>(vertices, vertices_idxs);
}

// FloatType updateVoronoiCentroid3D(const std::array<Point<FloatType, 3>, 2>
// &bbox,
//                                std::vector<Point<FloatType, 3>> &points,
//                                bool full = false) {
//   constexpr int particles_per_block = 8;
//   const int n =
//       std::round(std::cbrt(points.size() / (FloatType)particles_per_block));
//   voro::container voro_container(bbox[0][0], bbox[1][0], bbox[0][1],
//   bbox[1][1],
//                                  bbox[0][2], bbox[1][2], n, n, n, false,
//                                  false, false, particles_per_block);

//   for (size_t i = 0; i < points.size(); i++) {
//     voro_container.put(i, points[i][0], points[i][1], points[i][2]);
//   }

//   FloatType err = 0.0;
//   FloatType total_area = 0.0;

//   voro::c_loop_all vl(voro_container);
//   voro::voronoicell_neighbor cell;
//   if (vl.start()) {
//     do
//       if (voro_container.compute_cell(cell, vl)) {
//         const auto ijk = vl.ijk;
//         const auto q = vl.q;

//         // Get cell ID
//         const auto id = voro_container.id[ijk][q];

//         FloatType cx, cy, cz, area;
//         cell.centroid(cx, cy, cz, area);
//         const FloatType dx = cx - points[id][0], dy = cy - points[id][1],
//                      dz = cz - points[id][2];
//         err += std::sqrt(dx * dx + dy * dy + dz * dz) * area * area;
//         points[id][0] = cx;
//         points[id][1] = cy;
//         points[id][2] = cz;
//         total_area += area;
//       }
//     while (vl.inc());
//   }

//   return std::sqrt(err) * points.size() / std::pow(total_area, 1.5);
// }

template <typename FloatType, typename IndexType, IndexType Dim>
void polyMesherAdjustFixedPoints(
    const std::vector<Point<FloatType, Dim>>& fixed_pts,
    const std::vector<IndexType>& near_boundary_idxs,
    std::vector<Point<FloatType, Dim>>& seed_pts) {
  if (fixed_pts.empty()) return;

  for (const auto& fix_pt : fixed_pts) {
    // find the 2 * dim (TODO: or 2 + Dim?) closest points to `fix_pt`
    std::array<std::pair<IndexType, FloatType>, 2 * Dim> closest_seeds;
    for (size_t d = 0; d < closest_seeds.size(); ++d)
      closest_seeds[d] = {-1, std::numeric_limits<FloatType>::max()};
    // TODO: here we could be much faster with a data stucture like a kdtree
    // however this should have complexity sqrt(n_seeds) which is reasonable
    for (const IndexType idx : near_boundary_idxs) {
      const FloatType dist = (seed_pts[idx] - fix_pt).norm();
      auto max_it = std::max_element(closest_seeds.begin(), closest_seeds.end(),
                                     [](const auto& lhs, const auto& rhs) {
                                       return lhs.second < rhs.second;
                                     });
      if (dist < max_it->second) {
        max_it->second = dist;
        max_it->first = idx;
      }
    }

    // TODO: is this needed? we could move the points on any circumference
    std::sort(closest_seeds.begin(), closest_seeds.end(),
              [](const auto& lhs, const auto& rhs) {
                return lhs.second < rhs.second;
              });

    if (closest_seeds.back().first == -1) {
      std::cout << "WARNING: could not find enough points near the fixed point "
                << std::endl;
    } else {
      // fix the tesselation points
      for (size_t i = 1; i < closest_seeds.size(); ++i) {
        Point<FloatType, Dim> normal =
            seed_pts[closest_seeds[i].first] - fix_pt;
        seed_pts[closest_seeds[i].first] -=
            normal * (1.0 - closest_seeds[0].second / closest_seeds[i].second);
        // we are moving the points on the circle centered in `fix_pt`, check
        // the distance from center is always the same
        assert(std::abs((fix_pt - seed_pts[closest_seeds[i].first]).norm() -
                        (fix_pt - seed_pts[closest_seeds[0].first]).norm()) <
               2 * std::numeric_limits<FloatType>::epsilon());
      }
    }
  }
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
std::vector<IndexType> polyMesherReflect(
    const DistanceExpression<FloatType, Dim, D>& distanceFunction,
    FloatType alpha, const polymesher::PolyMesherParams<FloatType>& params,
    std::vector<Point<FloatType, Dim>>& seed_pts) {
  std::vector<IndexType> near_boundary_idxs;

  const size_t n_seed_pts = seed_pts.size();
  size_t near_boundary = 0;
  size_t reflected_with_success = 0;
  for (size_t i = 0; i < n_seed_pts; ++i) {
    const Point<FloatType, Dim> seed_pt_i = seed_pts[i];
    const auto d_i = computeDistance(seed_pt_i, distanceFunction);
    assert(d_i.back() < 0.0);
    if (-d_i.back() < alpha) {
      near_boundary++;
      near_boundary_idxs.push_back(i);
      bool reflection_inserted = false;
      // loop subdomains
      for (size_t j = 0; j < d_i.size() - 1; ++j) {
        // distance of point i from boundary j (might not be positive!)
        const FloatType d_seed_j = d_i[j];
        const FloatType d_seed_j_abs = std::abs(d_seed_j);
        if (d_seed_j_abs < alpha) {
          // compute reflection with finite difference
          // R(x) = x - 2d(x)\nabla d(x)
          const Point<FloatType, Dim> gradient =
              computeGradient(seed_pt_i, distanceFunction, (IndexType)j,
                              params.finite_difference_h);
          const Point<FloatType, Dim> rflc_pt =
              seed_pts[i] - 2.0 * d_seed_j * gradient;
          const auto pt_d = computeDistance(rflc_pt, distanceFunction);
          // distance is positive (is outside) and necessary for this subdomain
          if (pt_d.back() > 0 &&
              pt_d.back() > params.reflection_relax * d_seed_j_abs) {
            near_boundary_idxs.push_back(seed_pts.size());
            seed_pts.push_back(rflc_pt);
            reflection_inserted = true;
          }
        }
      }
      reflected_with_success += reflection_inserted;
    }
  }

  if (reflected_with_success < near_boundary) {
    std::printf(
        "WARNING: could not insert some reflections, succeeded: %ld / %ld\n",
        reflected_with_success, near_boundary);
  }

  return near_boundary_idxs;
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void polyMesherClipToBoundary(
    Mesh2D<FloatType, IndexType>& mesh, FloatType alpha,
    const DistanceExpression<FloatType, Dim, D>& distanceFunction,
    const polymesher::PolyMesherParams<FloatType>& params) {
  size_t possible_clipping = 0;
  size_t successfull_clipping = 0;
  for (auto& vtx : mesh.getVertexes()) {
    const auto distance_from_bnd =
        computeDistance(vtx, distanceFunction).back();
    // if close enough to the boundary we try to clip the point to it
    if (std::abs(distance_from_bnd) < params.clipping_relax * alpha) {
      possible_clipping++;
      const Point<FloatType, Dim> gradient = computeGradient(
          vtx, distanceFunction, -1, params.finite_difference_h);
      const Point<FloatType, Dim> new_vtx = vtx - distance_from_bnd * gradient;
      // check the adjustment improved the position
      // (gradient computaitons can be ill)
      const auto new_distance_from_bnd =
          computeDistance(new_vtx, distanceFunction).back();
      if (std::abs(new_distance_from_bnd) < std::abs(distance_from_bnd)) {
        vtx = new_vtx;
        successfull_clipping++;
      }
    }
  }
  std::cout << "possible_clipping: " << possible_clipping
            << " successfull_clipping: " << successfull_clipping << std::endl;
}

template <typename FloatType, typename IndexType>
FloatType polyMesherComputeEdgeAngle(const Mesh2D<FloatType, IndexType>& mesh,
                                     IndexType cell_id,
                                     const std::array<IndexType, 2>& edge) {
  if (cell_id == -1) {
    return std::numeric_limits<FloatType>::max();
  }
  const auto vtx_ids = mesh.getCellToVtxMap().getRow(cell_id);
  const auto& pts = mesh.getVertexes();

  FloatType meanvy = 0.0, meanvx = 0.0;
  for (const auto& vid : vtx_ids) {
    meanvx += pts[vid][0];
    meanvy += pts[vid][1];
  }
  meanvx /= vtx_ids.size();
  meanvy /= vtx_ids.size();

  constexpr FloatType pi2 = 2 * vmath::pi<FloatType>();
  FloatType angle =
      std::atan2(pts[edge[1]][1] - meanvy, pts[edge[1]][0] - meanvx) -
      std::atan2(pts[edge[0]][1] - meanvy, pts[edge[0]][0] - meanvx);

  // numerical stability
  constexpr auto min_angle =
      std::sqrt(std::numeric_limits<FloatType>::epsilon());
  angle += min_angle;
  angle = std::fmod(angle + pi2, pi2);
  assert((angle >= 0) && (angle <= vmath::pi<FloatType>()));
  return std::abs(angle) * vtx_ids.size() / pi2;
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void polyMesherCollapseEdges(
    Mesh2D<FloatType, IndexType>& mesh,
    const DistanceExpression<FloatType, Dim, D>& distanceFunction,
    FloatType edge_collapse_tol) {
  std::vector<IndexType> small_edges;
  const IndexType n_edges = mesh.getFacetToCellMap().size();
  for (IndexType i = 0; i < n_edges; ++i) {
    const auto edge = mesh.getFacetToVtxMap().getRow(i);
    const auto& cells = mesh.getFacetToCellMap()[i];
    // if the edge does not belong to any triangle
    const auto& map = mesh.getCellToVtxMap();
    if ((cells[0] == -1 || map.getRow(cells[0]).size() > 3) &&
        (cells[1] == -1 || map.getRow(cells[1]).size() > 3)) {
      //
      const FloatType angle_normalized_size_0 =
          polyMesherComputeEdgeAngle(mesh, cells[0], {edge[0], edge[1]});
      const FloatType angle_normalized_size_1 =
          polyMesherComputeEdgeAngle(mesh, cells[1], {edge[1], edge[0]});
      // if the edge is too small for one of the two cells
      if ((angle_normalized_size_0 < edge_collapse_tol) ||
          (angle_normalized_size_1 < edge_collapse_tol)) {
        small_edges.push_back(i);
      }
    }
  }

  // we remove only the edges that do not form a path (are "alone")
  // we build the vertex to edge map to check for this ^
  // TODO: remove this constraint, or at least pick the smallest edge of
  // the path and remove it
  std::unordered_map<IndexType, uint64_t> vertex_to_edges;
  for (size_t i = 0; i < small_edges.size(); ++i) {
    const auto edge_id = small_edges[i];
    const auto edge_vtx = mesh.getFacetToVtxMap().getRow(edge_id);
    // assume that the edges are no more than 2^32
    // we store both the count of edges and the edge id (which is overwritten if
    // we have more than one edge, but it is fine since we skip them)
    vertex_to_edges[edge_vtx[0]] += (1ULL << 32) + uint64_t(edge_id);
    vertex_to_edges[edge_vtx[1]] += (1ULL << 32) + uint64_t(edge_id);
  }

  std::unordered_map<IndexType, IndexType> vtxs_to_remove_in_edge;
  for (const auto& [vertex_id, edge_count_and_id] : vertex_to_edges) {
    // if the vertex belongs to only one edge, then we increase the number of
    // vertices that can be removed in that edge
    if ((edge_count_and_id >> 32) == 1) {
      vtxs_to_remove_in_edge[edge_count_and_id & 0xFFFFFFFFULL]++;
    }
  }

  std::vector<std::array<IndexType, 2>> vtxs_to_remove;
  auto new_cell_to_vtx = mesh.getCellToVtxMap();
  for (const auto& [edge_id, vtx_count] : vtxs_to_remove_in_edge) {
    // if we can remove either vertex
    if (vtx_count == 2) {
      // check which vertex is closest to the boundary and we keep it
      // for point inside the domain which we keep does not matter
      // but near the boundary this allows to better approximate the border
      const auto v1_id = mesh.getFacetToVtxMap().getRow(edge_id)[0];
      const auto v2_id = mesh.getFacetToVtxMap().getRow(edge_id)[1];
      const auto& pt1 = mesh.getVertexes()[v1_id];
      const auto& pt2 = mesh.getVertexes()[v2_id];
      const auto d1 = computeDistance(pt1, distanceFunction).back();
      const auto d2 = computeDistance(pt2, distanceFunction).back();
      // the first element in the array is the one to remove, then we have the
      // other: we need this information later
      if (std::abs(d1) < std::abs(d2)) {
        vtxs_to_remove.push_back({v2_id, v1_id});
      } else {
        vtxs_to_remove.push_back({v1_id, v2_id});
      }
      // remove the edge for the affected cells
      for (const auto& cell : mesh.getFacetToCellMap()[edge_id]) {
        if (cell != -1) {
          for (IndexType& vtx_id : new_cell_to_vtx.getRow(cell)) {
            if (vtx_id == vtxs_to_remove.back()[0]) {
              vtx_id = -1;
            }
          }
        }
      }
    }
  }

  // most important bit (sign bit for signed integer, largest 2 power for
  // unsigned)
  constexpr IndexType mask = IndexType(1)
                             << IndexType(sizeof(IndexType) * 8 - 1);
  // remove points
  std::sort(vtxs_to_remove.begin(), vtxs_to_remove.end(),
            [](const auto& lhs, const auto& rhs) { return lhs[0] < rhs[0]; });
  // dummy to avoid `j` problem in the merge
  vtxs_to_remove.push_back({-1, -1});
  std::vector<Point<FloatType, 2>> new_vxts;
  std::vector<IndexType> vtx_old_new_table;
  IndexType j = 0;  // vtx to remove idx
  const IndexType n_vtxs = mesh.getVertexes().size();
  for (IndexType i = 0; i < n_vtxs; ++i) {
    if (vtxs_to_remove[j][0] == i) {
      // We need to substitute this vertex with its correspoinding in the edge.
      // The mapping is incomplete, so we signal with a mask that it must be
      // recomputed
      vtx_old_new_table.push_back(vtxs_to_remove[j][1] | mask);
      j++;
      continue;
    }
    vtx_old_new_table.push_back(new_vxts.size());
    new_vxts.push_back(mesh.getVertexes()[i]);
  }
  assert(new_vxts.size() ==
         mesh.getVertexes().size() - vtxs_to_remove.size() + 1);

  // recompute cell to vtx map removing -1 from `new_cell_to_vtx`
  std::vector<IndexType> crs_indexes = {0};
  std::vector<IndexType> crs_data;
  for (IndexType i = 0; i < new_cell_to_vtx.size(); ++i) {
    const auto row = new_cell_to_vtx.getRow(i);
    for (const auto elem : row) {
      if (elem != -1) {
        const auto new_elem = vtx_old_new_table[elem];
        // requires recomputations since the vertex was removed
        if (mask & new_elem) {
          crs_data.push_back(vtx_old_new_table[new_elem & (~mask)]);
        } else {
          crs_data.push_back(new_elem);
        }
      }
    }
    crs_indexes.push_back(crs_data.size());
  }

  mesh = Mesh2D(new_vxts, datastructure::CrsMap<IndexType, IndexType>(
                              crs_data, crs_indexes));
}

}  // namespace

namespace polymesher {

enum RandomEngine { Pseudo, AdditiveRecurrence };

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void mesh(const DistanceExpression<FloatType, Dim, D>& distanceFunction,
          size_t n_elems,
          const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
          const PolyMesherParams<FloatType>& params = {}, size_t seed = 0) {
  const auto bbox = distanceFunction.bbox();

  std::mt19937 gen(seed);
  std::uniform_real_distribution<FloatType> dis(0.0, 1.0);

  RandomEngine engine_type = RandomEngine::AdditiveRecurrence;
  const auto gen_random_pt = [&](size_t iter) {
    std::array<FloatType, Dim> pt;
    switch (engine_type) {
      case RandomEngine::Pseudo: {
        for (size_t d = 0; d < Dim; ++d) {
          pt[d] = dis(gen);
        }
        break;
      }
      case RandomEngine::AdditiveRecurrence: {
        pt = random::additiveRecurrence<Dim>(iter, iter + 1)[0];
        break;
      }
      default: {
        assert(false);
      }
    }
    return pt;
  };

  std::vector<Point<FloatType, Dim>> seed_pts(n_elems);
  size_t found = 0;
  size_t count = 0;
  while (found < n_elems) {
    // random point in [0, 1]^Dim
    const auto raw_random_pt = gen_random_pt(count++);
    Eigen::Map<const Point<FloatType, Dim>> random_pt(raw_random_pt.data());
    // rescale in the bounding box
    const Point<FloatType, Dim> pt =
        bbox[0].array() + random_pt.array() * (bbox[1] - bbox[0]).array();
    // accept if internal
    const auto distance = computeDistance(pt, distanceFunction);
    if (distance.back() < 0) seed_pts[found++] = pt;
  }

  return mesh(seed_pts, distanceFunction, fixed_pts, params);
}
constexpr std::string_view VTU =
    R"(<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
   <UnstructuredGrid>
      <Piece NumberOfPoints="{}" NumberOfCells="{}">
         <Points>
            <DataArray type="Float32" NumberOfComponents="3" format="ascii">
{}
            </DataArray>
         </Points>
         <Cells>
            <DataArray type="Int32" Name="connectivity" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="offsets" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="types" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="faces" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="faceoffsets" format="ascii">
{}
            </DataArray>
         </Cells>
      </Piece>  
   </UnstructuredGrid>
</VTKFile>)";

constexpr std::string_view VTU_DATA =
    R"(<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
   <UnstructuredGrid>
      <Piece NumberOfPoints="{}" NumberOfCells="{}">
         <Points>
            <DataArray type="Float32" NumberOfComponents="3" format="ascii">
{}
            </DataArray>
         </Points>
         <PointData>
            <DataArray type="Float32" Name="distance" NumberOfComponents="1" format="ascii">
{}
            </DataArray>
         </PointData>
         <Cells>
            <DataArray type="Int32" Name="connectivity" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="offsets" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="types" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="faces" format="ascii">
{}
            </DataArray>
            <DataArray type="Int32" Name="faceoffsets" format="ascii">
{}
            </DataArray>
         </Cells>
      </Piece>  
   </UnstructuredGrid>
</VTKFile>)";

template <typename... Args>
std::string format_string(std::string_view format_str, Args&&... args) {
  return std::vformat(format_str, std::make_format_args(args...));
}

template <typename T>
std::ostream& print_vector(std::ostream& os, const std::vector<T>& vec) {
  for (size_t i = 0; i < vec.size(); ++i) {
    // if (i > 0) os << " ";  // Add space between elements
    os << vec[i] << " ";
  }
  os << std::flush;
  return os;
}

template <typename T>
std::string vector_to_string(const std::vector<T>& vec) {
  std::ostringstream oss;
  print_vector(oss, vec);
  return oss.str();
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void mesh(const std::vector<Point<FloatType, Dim>>& seed_pts,
          const DistanceExpression<FloatType, Dim, D>& distanceFunction,
          const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
          const PolyMesherParams<FloatType>& params = {}) {
  static_assert(Dim == 2 || Dim == 3);
  const size_t n_elems = seed_pts.size();
  const auto bbox = distanceFunction.bbox();
  // increase the bounding box of the half size of the box in each direction
  // the final size is thus two times the original
  const std::array<Point<FloatType, Dim>, 2> extended_bbox = {
      bbox[0].array() - 0.5 * (bbox[1] - bbox[0]).array(),
      bbox[1].array() + 0.5 * (bbox[1] - bbox[0]).array()};
  FloatType area = (bbox[1] - bbox[0]).prod();

  FloatType err = std::numeric_limits<FloatType>::infinity();
  std::vector<Point<FloatType, Dim>> center_pts = seed_pts;
  for (size_t it = 0; it < params.max_iter; ++it) {
    // average relaxed width of an element
    const FloatType alpha =
        params.area_relax * std::pow(area / n_elems, 1.0 / Dim);
    const auto near_boundary_idxs =
        polyMesherReflect(distanceFunction, alpha, params, center_pts);
    polyMesherAdjustFixedPoints(fixed_pts, near_boundary_idxs, center_pts);

    // we break the loop before updating the centroid since we are
    // re-computing the voronoi, and this task needs updated fixed points
    // and reflected points
    if (err < params.toll || it == (params.max_iter - 1)) {
      // Increase mesh quality by collapsing and clipping
      if constexpr (Dim == 2) {
        auto mesh =
            computeVoronoiMesh2D(extended_bbox, center_pts, distanceFunction);
        mesh.outputVTK("voro-0.vtk");

        polyMesherCollapseEdges<FloatType, IndexType>(
            mesh, distanceFunction, params.collapse_edge_toll);
        mesh.outputVTK("voro-1.vtk");
        const auto alpha = std::pow(area / n_elems, 1.0 / Dim);
        polyMesherClipToBoundary<FloatType, IndexType, Dim>(
            mesh, alpha, distanceFunction, params);
        mesh.outputVTK("voro-2.vtk");
      } else if constexpr (Dim == 3) {
        // TODO
      }
      break;
    }

    if constexpr (Dim == 2) {
      std::tie(err, area) =
          updateVoronoiCentroid2D(extended_bbox, center_pts, n_elems);
    } else if constexpr (Dim == 3) {
      // TODO:
      std::vector<double> vtk_pts;
      std::vector<double> vtk_data;
      std::vector<int> cell_type;
      std::vector<int> faces;
      std::vector<int> faceoffsets;
      std::vector<int> offsets;
      std::vector<int> connectivity;
      size_t n_cells = 0;

      voronoi3D(extended_bbox, center_pts, [&](auto& cell, int32_t id) {
        const auto dist =
            computeDistance(center_pts[id], distanceFunction).back();

        if (dist <= 0.0) {
          n_cells++;
          cell_type.push_back(42);

          std::vector<double> vertices;
          cell.vertices(center_pts[id][0], center_pts[id][1], center_pts[id][2],
                        vertices);
          assert(vertices.size() % 3 == 0);
          size_t prev_pts = vtk_pts.size() / 3;
          vtk_pts.insert(vtk_pts.end(), vertices.begin(), vertices.end());

          // Get the size of each face
          std::vector<int> faceOrders;
          cell.face_orders(faceOrders);

          // Get face-vertices connectivity
          std::vector<int> faceVertices;
          cell.face_vertices(faceVertices);

          std::vector<int> connectivity_loc;
          for (size_t j = 0; j < vertices.size() / 3; ++j)
            connectivity.push_back(connectivity.size());
          offsets.push_back(vtk_pts.size() / 3);

          faces.push_back(faceOrders.size());
          size_t count = 0;
          // for each face
          for (size_t j = 0; j < faceOrders.size(); ++j) {
            for (size_t k = 0; k < faceOrders[j] + 1; ++k) {
              assert(count < faceVertices.size());
              if (k == 0) {
                assert(faceVertices[count] == faceOrders[j]);
                faces.push_back(faceVertices[count++]);
              } else
                faces.push_back(faceVertices[count++] + prev_pts);
            }
          }
          assert(count == faceVertices.size());
          faceoffsets.push_back(faces.size());

          ///////////////////////////////////////////////////////////
          double cx, cy, cz, vol;
          cell.centroid(cx, cy, cz, vol);
          center_pts[id][0] += cx;
          center_pts[id][1] += cy;
          center_pts[id][1] += cz;
        }
      });

      assert(vtk_pts.size() % 3 == 0);
      auto n_pts = vtk_pts.size() / 3;
      const std::string vtu_content =
          format_string(VTU, n_pts, n_cells, vector_to_string(vtk_pts),
                        vector_to_string(connectivity),
                        vector_to_string(offsets), vector_to_string(cell_type),
                        vector_to_string(faces), vector_to_string(faceoffsets));
      //
      std::ofstream out(std::format("voro3d-{:06}.vtu", it));
      out << vtu_content;
      out.close();
    }

    // Select only the cells inside the domain
    std::vector<Point<FloatType, Dim>> new_center_pts;
    for (const auto& pt : center_pts) {
      if (computeDistance(pt, distanceFunction).back() <= 0.) {
        new_center_pts.push_back(pt);
      }
    }
    center_pts = new_center_pts;

    std::cout << "Polymesher: " << err << " " << it << std::endl;
  }

  return;
}

}  // namespace polymesher
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESHER_HPP_