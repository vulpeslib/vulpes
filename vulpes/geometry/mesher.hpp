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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

/**
 * @file mesher.hpp
 * @brief VulPoly centroidal Voronoi mesh generation for 2D and 3D domains.
 *
 * Centroidal relaxation, boundary reflection, fixed-point handling, and
 * short-edge removal are based on PolyMesher. Vulpes adds boundary-vertex
 * correction and adapts Voronoi cells to its mesh data structures.
 *
 * @par Reference
 * Talischi et al., "PolyMesher: a general-purpose mesh generator for polygonal
 * elements written in Matlab," Structural and Multidisciplinary Optimization
 * 45, 309-328 (2012). DOI: https://doi.org/10.1007/s00158-011-0706-z.
 */

#ifndef VULPES_GEOMETRY_MESHER_HPP_
#define VULPES_GEOMETRY_MESHER_HPP_

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/geometry/distance.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/voronoi.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/random/additive_recurrence.hpp"
#include "vulpes/utils/vmath.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

/** @brief VulPoly meshing options and algorithm parameters. */
namespace vulpoly {

/** @brief Parameters controlling VulPoly relaxation and mesh cleanup.
 * @tparam FloatType Scalar type for algorithm parameters.
 */
template <typename FloatType>
struct VulPolyParams {
  /// Multiplier for the characteristic cell width used during relaxation.
  const FloatType area_relax = 2.0;  // c
  /// Convergence tolerance for the normalized centroid displacement.
  const FloatType toll = 1e-4;
  /// Step size used in finite-difference boundary-gradient estimates.
  const FloatType finite_difference_h = 1e-8;  // \epsilon
  /// Minimum reflected-point clearance as a fraction of boundary distance.
  const FloatType reflection_relax = 0.85;  // \eta
  /// Maximum number of centroidal relaxation iterations.
  const size_t max_iter = 200;
  /// Maximum fraction of the characteristic width for boundary clipping.
  const FloatType clipping_relax = 0.3;
  /// Relative threshold below which a 2D edge may be collapsed.
  const FloatType collapse_edge_toll = 0.1;  // \epsilon_a
  /// Whether to project nearby output vertices toward the domain boundary.
  const bool clip_to_bnd = true;
};
}  // namespace vulpoly

/** @brief Helpers implementing VulPoly's Voronoi construction and cleanup.
 *
 * The PolyMesher-derived algorithms are identified in their documentation.
 * This namespace also adapts Voro++ output to Vulpes mesh data structures.
 */
namespace internal {
/**
 * @brief Move each Voronoi seed to its cell centroid and estimate relaxation
 * error.
 * @tparam Dim Spatial dimension.
 * @param bbox Two opposite corners of the box containing the Voronoi diagram.
 * @param points Seeds, updated in place by adding each cell's centroid offset.
 * @param n_inside_seeds Number of original in-domain seeds used for error and
 * area accumulation; appended reflected seeds are excluded.
 * @return The normalized centroid displacement error and summed in-domain
 * cell area/measure.
 * @note Centroidal Voronoi relaxation follows PolyMesher; see the file
 * reference.
 */
template <int32_t Dim>
std::pair<double, double> updateVoronoiCentroid(
    const std::array<Point<double, Dim>, 2>& bbox,
    std::vector<Point<double, Dim>>& points,
    int32_t n_inside_seeds) {
  double err = 0.0;
  double total_area = 0.0;

  voronoi<Dim>(bbox, points, [&](auto& cell, auto id) {
    double area_and_centroid[Dim + 1];
    cell.centroid(area_and_centroid);
    Eigen::Map<Point<double, Dim>> centroid(area_and_centroid + 1);
    points[id] += centroid;
    // the point may be outside due to the adjustment
    // however we are interested in an estimate of the error
    double area = area_and_centroid[0];
    if (id < n_inside_seeds) {
      err += centroid.cwiseAbs2().sum() * area * area;
      total_area += area;
    }
  });

  const double total_err =
      std::sqrt(err) * points.size() / std::pow(total_area, 1.5);
  return {total_err, total_area};
}

/** @brief Estimate a signed-distance gradient by centered finite differences.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Index type used for the selected distance component.
 * @tparam Dim Spatial dimension.
 * @tparam D Distance-expression implementation type.
 * @param x Point where the gradient is evaluated.
 * @param distanceFunction Signed-distance expression.
 * @param idx Distance component to differentiate, or -1 for the final domain
 * distance.
 * @param finite_difference_h Centered-difference step size.
 * @return Estimated gradient of the requested distance component.
 */
template <typename FloatType, typename IndexType, IndexType Dim, typename D>
Point<FloatType, Dim> computeGradient(
    const Point<FloatType, Dim> x,
    const DistanceExpression<double, Dim, D>& distanceFunction,
    IndexType idx,
    FloatType finite_difference_h) {
  Point<FloatType, Dim> gradient;
  for (size_t d = 0; d < Dim; ++d) {
    Point<double, Dim> x_plus = x;
    Point<double, Dim> x_minus = x;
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

/** @brief Convert in-domain 2D Voronoi cells into a Vulpes mesh.
 * @tparam Dim Dimension parameter of the distance expression.
 * @tparam D Distance-expression implementation type.
 * @param bbox Bounding box for Voronoi cell construction.
 * @param points Voronoi seeds.
 * @param distanceFunction Domain signed-distance expression used to retain
 * cells inside the domain.
 * @return A 2D mesh with coincident neighboring cell vertices merged.
 */
template <int32_t Dim, typename D>
Mesh2D<double, int32_t> computeVoronoiMesh2D(
    const std::array<Point<double, 2>, 2>& bbox,
    const std::vector<Point<double, 2>>& points,
    const DistanceExpression<double, Dim, D>& distanceFunction) {
  // the square of the euclidean distance
  constexpr double same_vertex_distance_tol = 1e-18;

  datastructure::CrsMapUncompressed<int32_t> vertices_idxs;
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
              // if neigh < 0, means the cell is touching the boundary bbox
              if (neigh >= 0 && visited[neigh]) {
                const size_t n_neigh_vtxs = vertices_idxs.getRow(neigh).size();
                for (size_t vidn = 0; vidn < n_neigh_vtxs; ++vidn) {
                  const Point<double, 2> vtx1 =
                      vertices[vertices_idxs.getRow(neigh)[vidn]];
                  const Eigen::Map<const Point<double, 2>> vtx2(
                      &vertices_buffer[2 * vid]);
                  const double dist_sqrd = (vtx1 - vtx2).cwiseAbs2().sum();
                  const double magn_sqrd =
                      vtx1.cwiseAbs2().sum() + vtx2.cwiseAbs2().sum();
                  if (dist_sqrd / magn_sqrd < same_vertex_distance_tol) {
                    collision_found = true;
                    const auto new_vtx_id = vertices_idxs.getRow(neigh)[vidn];
                    // workaround voro bug
                    auto& row = vertices_idxs.getRow(id);
                    if ((row.size() == 0) ||
                        ((new_vtx_id != row[row.size() - 1]) &&
                         (new_vtx_id != row[0]))) {
                      row.push_back(new_vtx_id);
                    }

                    break;
                  }
                }
              }
            }

            if (!collision_found) {
              vertices.emplace_back(
                  vertices_buffer[2 * vid], vertices_buffer[2 * vid + 1]);
              vertices_idxs.getRow(id).push_back(vertices.size() - 1);
            }
          }
          visited[id] = true;
        }
      });
  return Mesh2D<double, int32_t>(vertices, vertices_idxs);
}

/** @brief Convert in-domain 3D Voronoi cells into a Vulpes mesh.
 * @tparam Dim Dimension parameter of the distance expression.
 * @tparam D Distance-expression implementation type.
 * @param bbox Bounding box for Voronoi cell construction.
 * @param points Voronoi seeds.
 * @param distanceFunction Domain signed-distance expression used to retain
 * cells inside the domain.
 * @return A 3D mesh with shared vertices and face connectivity.
 */
template <int32_t Dim, typename D>
Mesh3D<double, int32_t> computeVoronoiMesh3D(
    const std::array<Point<double, 3>, 2>& bbox,
    const std::vector<Point<double, 3>>& points,
    const DistanceExpression<double, Dim, D>& distanceFunction) {
  // the square of the euclidean distance
  constexpr double same_vertex_distance_tol = 1e-18;

  datastructure::CrsMapUncompressed<int32_t> vertices_idxs;
  std::vector<Point<double, 3>> vertices;
  std::vector<int32_t> visited(points.size(), -1);
  std::vector<int32_t> neighs_buffer(128);
  std::vector<double> vertices_buffer(128);
  std::vector<std::vector<int32_t>> faces_staggered;
  std::vector<int32_t> face_sizes(128);
  std::vector<int32_t> face_vertices(512);
  int32_t curr_id = 0;

  voronoi3D(bbox, points, [&](auto& cell, auto id) {
    const auto dist = computeDistance(points[id], distanceFunction).back();

    if (dist <= 0.0) {
      auto& curr_cell_vtx = vertices_idxs.getRow(curr_id);
      cell.vertices(
          points[id][0], points[id][1], points[id][2], vertices_buffer);
      assert(vertices_buffer.size() % 3 == 0);
      cell.neighbors(neighs_buffer);
      // for each vertex of this cell
      const size_t n_cell_vtxs = vertices_buffer.size() / 3;
      for (size_t vid = 0; vid < n_cell_vtxs; ++vid) {
        bool collision_found = false;
        // for each cell in the neighbourhood
        const size_t n_neighs = neighs_buffer.size();
        for (size_t cidn = 0; cidn < n_neighs && !collision_found; ++cidn) {
          const int32_t neigh = neighs_buffer[cidn];
          // if neigh < 0, means the cell is touching the boundary bbox
          if (neigh >= 0 && (visited[neigh] != -1)) {
            auto& neigh_cell_vtx = vertices_idxs.getRow(visited[neigh]);
            const size_t n_neigh_vtxs = neigh_cell_vtx.size();
            for (size_t vidn = 0; vidn < n_neigh_vtxs; ++vidn) {
              const Point<double, 3> vtx1 = vertices[neigh_cell_vtx[vidn]];
              const Eigen::Map<const Point<double, 3>> vtx2(
                  &vertices_buffer[3 * vid]);
              const double dist_sqrd = (vtx1 - vtx2).cwiseAbs2().sum();
              const double magn_sqrd =
                  vtx1.cwiseAbs2().sum() + vtx2.cwiseAbs2().sum();
              if (dist_sqrd / magn_sqrd < same_vertex_distance_tol) {
                collision_found = true;
                curr_cell_vtx.push_back(neigh_cell_vtx[vidn]);
                break;
              }
            }
          }
        }

        if (!collision_found) {
          vertices.emplace_back(
              vertices_buffer[3 * vid], vertices_buffer[3 * vid + 1],
              vertices_buffer[3 * vid + 2]);
          curr_cell_vtx.push_back(vertices.size() - 1);
        }
      }
      visited[id] = curr_id++;

      // Get face-vertices connectivity
      cell.face_vertices(face_vertices, face_sizes);
      faces_staggered.emplace_back();
      auto& curr_cell_face_vtx = faces_staggered.back();
      size_t count = 0;
      // for each face
      for (size_t j = 0; j < face_sizes.size(); ++j) {
        for (int32_t k = 0; k < face_sizes[j] + 1; ++k) {
          assert(count < face_vertices.size());
          if (k == 0) {
            assert(face_vertices[count] == face_sizes[j]);
            curr_cell_face_vtx.push_back(face_vertices[count]);
          } else {
            curr_cell_face_vtx.push_back(curr_cell_vtx[face_vertices[count]]);
          }
          count++;
        }
        std::reverse(
            curr_cell_face_vtx.end() - face_sizes[j], curr_cell_face_vtx.end());
      }
      assert(count == face_vertices.size());
    }
  });
  return Mesh3D<double, int32_t>{vertices, vertices_idxs, faces_staggered};
}

/** @brief Adjust nearby seeds to keep fixed points represented in the mesh.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Seed index type.
 * @tparam Dim Spatial dimension.
 * @param fixed_pts Locations to preserve.
 * @param near_boundary_idxs Indices of seeds close to the domain boundary.
 * @param seed_pts Seeds to update in place.
 * @note Preserving fixed points during Voronoi relaxation follows the
 * PolyMesher approach; see the file reference.
 */
template <typename FloatType, typename IndexType, IndexType Dim>
void vulPolyAdjustFixedPoints(
    const std::vector<Point<FloatType, Dim>>& fixed_pts,
    const std::vector<IndexType>& near_boundary_idxs,
    std::vector<Point<FloatType, Dim>>& seed_pts) {
  if (fixed_pts.empty()) {
    return;
  }

  for (const auto& fix_pt : fixed_pts) {
    // find the 2 * dim (TODO: or 2 + Dim?) closest points to `fix_pt`
    std::array<std::pair<IndexType, FloatType>, 2 * Dim> closest_seeds;
    for (size_t d = 0; d < closest_seeds.size(); ++d) {
      closest_seeds[d] = {-1, std::numeric_limits<FloatType>::max()};
    }
    // TODO: here we could be much faster with a data structure like a kdtree
    // however this should have complexity sqrt(n_seeds) which is reasonable
    for (const IndexType idx : near_boundary_idxs) {
      const FloatType dist = (seed_pts[idx] - fix_pt).norm();
      auto max_it = std::max_element(
          closest_seeds.begin(), closest_seeds.end(),
          [](const auto& lhs, const auto& rhs) {
            return lhs.second < rhs.second;
          });
      if (dist < max_it->second) {
        max_it->second = dist;
        max_it->first = idx;
      }
    }

    // TODO: is this needed? we could move the points on any circumference
    std::sort(
        closest_seeds.begin(), closest_seeds.end(),
        [](const auto& lhs, const auto& rhs) {
          return lhs.second < rhs.second;
        });

    if (closest_seeds.back().first == -1) {
      std::cout << "WARNING: could not find enough points near the fixed point "
                << std::endl;
    } else {
      // fix the tessellation points
      for (size_t i = 1; i < closest_seeds.size(); ++i) {
        Point<FloatType, Dim> normal =
            seed_pts[closest_seeds[i].first] - fix_pt;
        seed_pts[closest_seeds[i].first] -=
            normal * (1.0 - closest_seeds[0].second / closest_seeds[i].second);
        // we are moving the points on the circle centered in `fix_pt`, check
        // the distance from center is always the same
        assert(
            std::abs(
                (fix_pt - seed_pts[closest_seeds[i].first]).norm() -
                (fix_pt - seed_pts[closest_seeds[0].first]).norm()) <
            2 * std::numeric_limits<FloatType>::epsilon());
      }
    }
  }
}

/** @brief Add reflected seeds near domain boundaries.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Seed index type.
 * @tparam Dim Spatial dimension.
 * @tparam D Distance-expression implementation type.
 * @param distanceFunction Domain signed-distance expression.
 * @param alpha Characteristic distance used to select seeds near boundaries.
 * @param params VulPoly algorithm parameters.
 * @param seed_pts Seeds, extended in place with successful reflections.
 * @return Indices of original seeds near the boundary and of the reflected
 * points appended to seed_pts.
 * @note Boundary reflection follows PolyMesher; see the file reference.
 */
template <typename FloatType, typename IndexType, IndexType Dim, typename D>
std::vector<IndexType> vulPolyReflect(
    const DistanceExpression<FloatType, Dim, D>& distanceFunction,
    FloatType alpha,
    const vulpoly::VulPolyParams<FloatType>& params,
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
          const Point<FloatType, Dim> gradient = computeGradient(
              seed_pt_i, distanceFunction, (IndexType)j,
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
    std::cout << "WARNING: could not insert some reflections, succeeded: "
              << reflected_with_success << " / " << near_boundary << std::endl;
  }

  return near_boundary_idxs;
}

/** @brief Improve positions of mesh vertices close to the domain boundary.
 * @tparam FloatType Coordinate scalar type.
 * @tparam MeshType Mesh type being modified.
 * @tparam D Distance-expression implementation type.
 * @param mesh Mesh whose vertices may be clipped.
 * @param alpha Characteristic cell width.
 * @param distanceFunction Domain signed-distance expression.
 * @param params VulPoly algorithm parameters.
 * @note This boundary-vertex correction is a Vulpes addition to the
 * PolyMesher-derived meshing procedure.
 */
template <typename FloatType, typename MeshType, typename D>
void vulPolyClipToBoundary(
    MeshType& mesh,
    FloatType alpha,
    const DistanceExpression<FloatType, MeshType::self_dim, D>&
        distanceFunction,
    const vulpoly::VulPolyParams<FloatType>& params) {
  constexpr auto Dim = MeshType::self_dim;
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

/** @brief Estimate an edge's normalized angular size in an adjacent cell.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Mesh index type.
 * @param mesh 2D mesh containing the cell and edge.
 * @param cell_id Adjacent cell index, or -1 for a boundary side.
 * @param edge The edge's two vertex indices in the requested orientation.
 * @return Normalized angular size, or the maximum scalar value for cell_id -1.
 */
template <typename FloatType, typename IndexType>
FloatType vulPolyComputeEdgeAngle(
    const Mesh2D<FloatType, IndexType>& mesh,
    IndexType cell_id,
    const std::array<IndexType, 2>& edge) {
  if (cell_id == -1) {
    return std::numeric_limits<FloatType>::max();
  }
  const auto vtx_ids = mesh.getCellToVtxMap().getRow(cell_id);
  const auto& pts = mesh.getVertexes();

  FloatType meanvy = 0.0;
  FloatType meanvx = 0.0;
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
  constexpr auto min_angle = 1e-8;
  angle += min_angle;
  angle = std::fmod(angle + pi2, pi2);
  assert((angle >= 0) && (angle <= vmath::pi<FloatType>()));
  return std::abs(angle) * vtx_ids.size() / pi2;
}

/** @brief Collapse isolated undersized edges in a 2D mesh.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Mesh index type.
 * @tparam Dim Dimension parameter of the distance expression.
 * @tparam D Distance-expression implementation type.
 * @param mesh Mesh to simplify in place.
 * @param distanceFunction Domain signed-distance expression, used to preserve
 * the boundary approximation.
 * @param edge_collapse_tol Threshold for an edge's normalized angular size.
 * @note Short-edge removal follows PolyMesher; see the file reference.
 */
template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void vulPolyCollapseEdges(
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
          vulPolyComputeEdgeAngle(mesh, cells[0], {edge[0], edge[1]});
      const FloatType angle_normalized_size_1 =
          vulPolyComputeEdgeAngle(mesh, cells[1], {edge[1], edge[0]});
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
      const IndexType v1_id = mesh.getFacetToVtxMap()(edge_id, 0);
      const IndexType v2_id = mesh.getFacetToVtxMap()(edge_id, 1);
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
  std::sort(
      vtxs_to_remove.begin(), vtxs_to_remove.end(),
      [](const auto& lhs, const auto& rhs) { return lhs[0] < rhs[0]; });
  // dummy to avoid `j` problem in the merge
  vtxs_to_remove.push_back({-1, -1});
  std::vector<Point<FloatType, 2>> new_vxts;
  std::vector<IndexType> vtx_old_new_table;
  IndexType j = 0;  // vtx to remove idx
  const IndexType n_vtxs = mesh.getVertexes().size();
  for (IndexType i = 0; i < n_vtxs; ++i) {
    if (vtxs_to_remove[j][0] == i) {
      // We need to substitute this vertex with its corresponding in the edge.
      // The mapping is incomplete, so we signal with a mask that it must be
      // recomputed
      vtx_old_new_table.push_back(vtxs_to_remove[j][1] | mask);
      j++;
      continue;
    }
    vtx_old_new_table.push_back(new_vxts.size());
    new_vxts.push_back(mesh.getVertexes()[i]);
  }
  assert(
      new_vxts.size() == mesh.getVertexes().size() - vtxs_to_remove.size() + 1);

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

  mesh = Mesh2D(
      new_vxts,
      datastructure::CrsMap<IndexType, IndexType>(crs_data, crs_indexes));
}

}  // namespace internal

/** @brief VulPoly mesh generation API.
 *
 * VulPoly adapts the PolyMesher approach; see the file reference.
 */
namespace vulpoly {

/// Available random or low-discrepancy seed generation strategies.
enum RandomEngine : std::uint8_t {
  /// Draw independent uniform samples from the unit box.
  Pseudo,
  /// Generate points with the additive recurrence sequence.
  AdditiveRecurrence
};

/// Select the concrete mesh type for a supported spatial dimension.
template <
    typename FloatType,
    typename IndexType,
    IndexType Dim,
    typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using Mesh = std::conditional_t<
    Dim == 2,
    Mesh2D<FloatType, IndexType>,
    Mesh3D<FloatType, IndexType>>;

/** @brief Generate a VulPoly mesh from a requested number of seeds.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Mesh index type.
 * @tparam Dim Spatial dimension; currently 2 or 3.
 * @tparam D Distance-expression implementation type.
 * @param distanceFunction Signed-distance expression describing the domain.
 * @param n_elems Number of in-domain seed points to create.
 * @param fixed_pts Optional locations to preserve during meshing.
 * @param params VulPoly relaxation and cleanup parameters.
 * @param seed Seed value for the pseudorandom strategy; the current
 * configuration selects additive recurrence points.
 * @return The generated mesh and the seed points updated by the meshing
 * procedure, including reflected points retained in the final iteration.
 * @note The centroidal Voronoi meshing algorithm and boundary reflection are
 * based on PolyMesher; see the file reference.
 */
template <typename FloatType, typename IndexType, IndexType Dim, typename D>
std::pair<Mesh<FloatType, IndexType, Dim>, std::vector<Point<FloatType, Dim>>>
mesh(
    const DistanceExpression<FloatType, Dim, D>& distanceFunction,
    size_t n_elems,
    const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
    const VulPolyParams<FloatType>& params = {},
    size_t seed = 0) {
  const auto bbox = distanceFunction.bbox();

  std::mt19937 gen(seed);
  std::uniform_real_distribution<FloatType> dis(0.0, 1.0);

  const RandomEngine engine_type = RandomEngine::AdditiveRecurrence;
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
        throw std::logic_error("Mesher: unknown random engine");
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
    if (distance.back() < 0) {
      seed_pts[found++] = pt;
    }
  }

  return {mesh(seed_pts, distanceFunction, fixed_pts, params), seed_pts};
}

/** @brief Generate a VulPoly mesh from caller-supplied seed points.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Mesh index type.
 * @tparam Dim Spatial dimension; currently 2 or 3.
 * @tparam D Distance-expression implementation type.
 * @param[in,out] center_pts Initial seed points; updated in place by the
 * meshing procedure, including reflected points retained in the final
 * iteration.
 * @param distanceFunction Signed-distance expression describing the domain.
 * @param fixed_pts Optional locations to preserve during meshing.
 * @param params VulPoly relaxation and cleanup parameters.
 * @return The generated 2D or 3D mesh.
 * @note The centroidal Voronoi meshing algorithm and boundary reflection are
 * based on PolyMesher; see the file reference.
 */
template <typename FloatType, typename IndexType, IndexType Dim, typename D>
Mesh<FloatType, IndexType, Dim> mesh(
    std::vector<Point<FloatType, Dim>>& center_pts,
    const DistanceExpression<FloatType, Dim, D>& distanceFunction,
    const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
    const VulPolyParams<FloatType>& params = {}) {
  const auto bbox = distanceFunction.bbox();
  // increase the bounding box of the half size of the box in each direction
  // the final size is thus two times the original
  const std::array<Point<FloatType, Dim>, 2> extended_bbox = {
      bbox[0].array() - 0.5 * (bbox[1] - bbox[0]).array(),
      bbox[1].array() + 0.5 * (bbox[1] - bbox[0]).array()};
  FloatType area = (bbox[1] - bbox[0]).prod();

  FloatType err = std::numeric_limits<FloatType>::infinity();
  for (size_t it = 0; it < params.max_iter; ++it) {
    const size_t n_elems = center_pts.size();
    // average relaxed width of an element
    const FloatType alpha =
        params.area_relax * std::pow(area / n_elems, 1.0 / Dim);
    const auto near_boundary_idxs =
        internal::vulPolyReflect(distanceFunction, alpha, params, center_pts);
    internal::vulPolyAdjustFixedPoints(
        fixed_pts, near_boundary_idxs, center_pts);

    // we break the loop before updating the centroid since we are
    // re-computing the voronoi, and this task needs updated fixed points
    // and reflected points
    if (err < params.toll || it == (params.max_iter - 1)) {
      break;
    }

    std::tie(err, area) = internal::updateVoronoiCentroid<Dim>(
        extended_bbox, center_pts, n_elems);

    // Select only the cells inside the domain
    std::vector<Point<FloatType, Dim>> new_center_pts;
    for (const auto& pt : center_pts) {
      if (computeDistance(pt, distanceFunction).back() <= 0.) {
        new_center_pts.push_back(pt);
      }
    }
    center_pts = new_center_pts;

    std::cout << "VulPoly: " << err << " " << it << std::endl;
  }

  // Increase mesh quality by collapsing and clipping
  if constexpr (Dim == 2) {
    auto tmp_mesh = internal::computeVoronoiMesh2D(
        extended_bbox, center_pts, distanceFunction);
    internal::vulPolyCollapseEdges<FloatType, IndexType>(
        tmp_mesh, distanceFunction, params.collapse_edge_toll);
    const auto alpha = std::pow(area / center_pts.size(), 1.0 / Dim);
    // TODO: do this before collapse to remove possible degenerate edges
    if (params.clip_to_bnd) {
      internal::vulPolyClipToBoundary<FloatType>(
          tmp_mesh, alpha, distanceFunction, params);
    }
    return tmp_mesh;
  } else if constexpr (Dim == 3) {
    auto tmp_mesh = internal::computeVoronoiMesh3D(
        extended_bbox, center_pts, distanceFunction);
    const auto alpha = std::pow(area / tmp_mesh.numCells(), 1.0 / Dim);
    if (params.clip_to_bnd) {
      internal::vulPolyClipToBoundary<FloatType>(
          tmp_mesh, alpha, distanceFunction, params);
    }
    return tmp_mesh;
  } else {
    static_assert(Dim * 0, "Not Implemented");
  }
}

/** @brief Build a 2D hexagonal seed tessellation and mesh its rectangle.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Division-count integer type.
 * @param corner_a First rectangle corner.
 * @param corner_b Opposite rectangle corner.
 * @param n_divisions Requested divisions along the two coordinate axes.
 * @return A VulPoly mesh initialized from a staggered hexagonal seed pattern.
 * @note The returned mesh uses the PolyMesher-derived VulPoly procedure.
 */
template <typename FloatType, typename IndexType>
auto buildHexagonTessellation(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions) {
  const auto distanceRectangle =
      dist2d::RectangleDistance<FloatType>(corner_a, corner_b);
  const std::vector<Point<FloatType, 2>> fixed_pts = {};

  constexpr FloatType sqrt3_2 = std::sqrt(3) / 2.0;
  const FloatType dx = (corner_b[0] - corner_a[0]) / n_divisions[0];
  const FloatType dy = (corner_b[1] - corner_a[1]) / n_divisions[1];
  const IndexType ny = IndexType(std::ceil(n_divisions[1] / sqrt3_2)) + 2;
  std::vector<Point<FloatType, 2>> seeds;
  for (IndexType i = 0; i < n_divisions[0] + 1; ++i) {
    for (IndexType j = 0; j < ny; ++j) {
      const FloatType x = corner_a[0] + i * dx + ((j % 2) * dx) / 2.0;
      const FloatType y = corner_a[1] + j * sqrt3_2 * dy;
      const Point<FloatType, 2> pt{x + dx / 4, y + dy / 4};
      if (computeDistance(pt, distanceRectangle).back() <= 0.0) {
        seeds.push_back(pt);
      }
    }
  }
  const VulPolyParams<FloatType> options = {.max_iter = 1};
  return vulpoly::mesh(seeds, distanceRectangle, fixed_pts, options);
}

/** @brief Build a 3D hexahedral-domain mesh from an octahedral seed pattern.
 * @tparam FloatType Coordinate scalar type.
 * @tparam IndexType Division-count integer type.
 * @param corner_a First box corner.
 * @param corner_b Opposite box corner.
 * @param n_divisions Requested divisions along the three coordinate axes.
 * @return A VulPoly mesh initialized from the generated 3D seed pattern.
 * @note The returned mesh uses the PolyMesher-derived VulPoly procedure.
 */
template <typename FloatType, typename IndexType>
auto buildOctahedronTessellation(
    const Point<FloatType, 3>& corner_a,
    const Point<FloatType, 3>& corner_b,
    const Point<IndexType, 3>& n_divisions) {
  const auto distanceFn =
      dist3d::HexahedronDistance<FloatType>(corner_a, corner_b);
  const std::vector<Point<FloatType, 3>> fixed_pts = {};

  const FloatType dt = 0.01;

  const FloatType dx =
      (corner_b[0] - corner_a[0]) / (n_divisions[0] - 1. + 2 * dt);
  const FloatType dy =
      (corner_b[1] - corner_a[1]) / (n_divisions[1] - 1. + 2 * dt);
  const FloatType dz =
      (corner_b[2] - corner_a[2]) / (n_divisions[2] - 1. + 2 * dt);

  std::vector<Point<FloatType, 3>> seeds;
  for (IndexType i = 0; i < n_divisions[0] + 2; ++i) {
    for (IndexType j = 0; j < n_divisions[1] + 2; ++j) {
      for (IndexType k = 0; k < n_divisions[2] + 2; ++k) {
        {
          const FloatType x = corner_a[0] + i * dx;
          const FloatType y = corner_a[1] + j * dy;
          const FloatType z = corner_a[2] + k * dz;
          const Point<FloatType, 3> pt{x + dx * dt, y + dy * dt, z + dz * dt};
          if (computeDistance(pt, distanceFn).back() < 0.0) {
            seeds.push_back(pt);
          }
        }
        {
          const FloatType x = corner_a[0] + (2 * i + 1) * dx / 2.0;
          const FloatType y = corner_a[1] + (2 * j + 1) * dy / 2.0;
          const FloatType z = corner_a[2] + (2 * k + 1) * dz / 2.0;
          const Point<FloatType, 3> pt{x + dx * dt, y + dy * dt, z + dz * dt};
          if (computeDistance(pt, distanceFn).back() < 0.0) {
            seeds.push_back(pt);
          }
        }
      }
    }
  }
  const VulPolyParams<FloatType> options = {.max_iter = 1};
  return vulpoly::mesh(seeds, distanceFn, fixed_pts, options);
}

}  // namespace vulpoly
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESHER_HPP_
