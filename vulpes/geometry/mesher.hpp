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

#include "voro++.hh"
#include "voro++_2d.hh"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/profiler.hpp"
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
  const size_t max_iter = 1;
  const FloatType clipping_relax = 0.3;
  const FloatType collapse_edge_toll = 0.1;  // \epsilon_a
};

template <typename FloatType, typename Distance>
class DistanceExpression {
 public:
  static constexpr bool is_leaf = false;
  static constexpr size_t size() { return Distance::size(); }
  void operator()(const Point<FloatType, 2>& point,
                  FloatType* distance_buffer) const {
    static_cast<const Distance&>(*this)(point, distance_buffer);
  }
  std::array<Point<FloatType, 2>, 2> bbox() const {
    return static_cast<const Distance*>(this)->bbox();
  }
};

template <typename FloatType>
class RectangleDistance
    : public DistanceExpression<FloatType, RectangleDistance<FloatType>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr size_t size() { return 5; }

  RectangleDistance(const Point<FloatType, 2>& corner_a,
                    const Point<FloatType, 2>& corner_b)
      : m_corner_a(corner_a), m_corner_b(corner_b) {}

  void operator()(const Point<FloatType, 2>& point,
                  FloatType* distance_buffer) const {
    distance_buffer[0] = m_corner_a[0] - point[0];
    distance_buffer[1] = point[0] - m_corner_b[0];
    distance_buffer[2] = m_corner_a[1] - point[1];
    distance_buffer[3] = point[1] - m_corner_b[1];
    distance_buffer[4] =
        *std::max_element(distance_buffer, distance_buffer + 4);
  }
  std::array<Point<FloatType, 2>, 2> bbox() const {
    return {m_corner_a, m_corner_b};
  }

 private:
  const Point<FloatType, 2> m_corner_a;
  const Point<FloatType, 2> m_corner_b;
};

template <typename FloatType>
class CircleDistance
    : public DistanceExpression<FloatType, CircleDistance<FloatType>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr size_t size() { return 2; }

  CircleDistance(const Point<FloatType, 2>& center, FloatType radius)
      : m_center(center), m_radius(radius) {}

  void operator()(const Point<FloatType, 2>& point,
                  FloatType* distance_buffer) const {
    const FloatType dx = point[0] - m_center[0];
    const FloatType dy = point[1] - m_center[1];
    distance_buffer[0] = std::sqrt(dx * dx + dy * dy) - m_radius;
    distance_buffer[1] = distance_buffer[0];
  }

  std::array<Point<FloatType, 2>, 2> bbox() const {
    return {m_center.array() - m_radius, m_center.array() + m_radius};
  }

 private:
  const Point<FloatType, 2> m_center;
  const FloatType m_radius;
};

template <typename FloatType, typename D1, typename D2>
class UnionDistance
    : public DistanceExpression<FloatType, UnionDistance<FloatType, D1, D2>> {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  UnionDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  void operator()(const Point<FloatType, 2>& point,
                  FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[size - 1] = std::min(tmp, distance_buffer[size - 1]);
  }

  std::array<Point<FloatType, 2>, 2> bbox() const {
    const auto bbox_u = m_u.bbox();
    const auto bbox_v = m_v.bbox();
    const FloatType minx = std::min(bbox_u[0][0], bbox_v[0][0]);
    const FloatType miny = std::min(bbox_u[0][1], bbox_v[0][1]);
    const FloatType maxx = std::max(bbox_u[1][0], bbox_v[1][0]);
    const FloatType maxy = std::max(bbox_u[1][1], bbox_v[1][1]);
    return {Point<FloatType, 2>{minx, miny}, Point<FloatType, 2>{maxx, maxy}};
  }
};

template <typename FloatType, typename D1, typename D2>
UnionDistance<FloatType, D1, D2> operator|(
    const DistanceExpression<FloatType, D1>& u,
    const DistanceExpression<FloatType, D2>& v) {
  return UnionDistance<FloatType, D1, D2>(*static_cast<const D1*>(&u),
                                          *static_cast<const D2*>(&v));
}

template <typename FloatType, typename D1, typename D2>
class IntersectDistance
    : public DistanceExpression<FloatType,
                                IntersectDistance<FloatType, D1, D2>> {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  IntersectDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  void operator()(const Point<FloatType, 2>& point,
                  FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[size - 1] = std::max(tmp, distance_buffer[size - 1]);
  }

  std::array<Point<FloatType, 2>, 2> bbox() const {
    const auto bbox_u = m_u.bbox();
    const auto bbox_v = m_v.bbox();
    return {{std::max(bbox_u[0][0], bbox_v[0][0]),
             std::max(bbox_u[0][1], bbox_v[0][1])},
            {std::min(bbox_u[1][0], bbox_v[1][0]),
             std::min(bbox_u[1][1], bbox_v[1][1])}};
  }
};

template <typename FloatType, typename D1, typename D2>
IntersectDistance<FloatType, D1, D2> operator&(
    const DistanceExpression<FloatType, D1>& u,
    const DistanceExpression<FloatType, D2>& v) {
  return IntersectDistance<FloatType, D1, D2>(*static_cast<const D1*>(&u),
                                              *static_cast<const D2*>(&v));
}

template <typename FloatType, typename D1, typename D2>
class DifferenceDistance
    : public DistanceExpression<FloatType,
                                DifferenceDistance<FloatType, D1, D2>> {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  DifferenceDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  void operator()(const Point<FloatType, 2>& point,
                  FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[size - 1] = std::max(tmp, -distance_buffer[size - 1]);
  }

  std::array<Point<FloatType, 2>, 2> bbox() const { return m_u.bbox(); }
};

template <typename FloatType, typename D1, typename D2>
DifferenceDistance<FloatType, D1, D2> operator-(
    const DistanceExpression<FloatType, D1>& u,
    const DistanceExpression<FloatType, D2>& v) {
  return DifferenceDistance<FloatType, D1, D2>(*static_cast<const D1*>(&u),
                                               *static_cast<const D2*>(&v));
}

template <typename FloatType, typename D>
auto computeDistance(
    const Point<FloatType, 2>& point,
    const DistanceExpression<FloatType, D>& distance_function) {
  constexpr size_t distance_size = DistanceExpression<FloatType, D>::size();
  std::array<FloatType, distance_size> distance_buffer;
  distance_function(point, distance_buffer.data());
  return distance_buffer;
}

}  // namespace polymesher

// Wrapper of voro++ and helper functions for polymesher
namespace {
template <typename FloatType>
void print(const std::vector<Point<FloatType, 2>>& pts, std::string s = "") {
  std::printf("# %ld %s\n", pts.size(), s.c_str());
  for (const auto& pt : pts) std::printf("%f,%f\n", pt[0], pt[1]);
}

void voronoi2D(
    const std::array<Point<double, 2>, 2>& bbox,
    std::vector<Point<double, 2>>& points,
    const std::function<void(const voro::voronoicell_neighbor_2d& cell,
                             int32_t id)>& cell_callback) {
  constexpr int particles_per_block = 16;
  const int n =
      std::round(std::sqrt((double)points.size() / particles_per_block));
  voro::container_2d voro_container(bbox[0][0], bbox[1][0], bbox[0][1],
                                    bbox[1][1], n, n, false, false,
                                    particles_per_block);

  for (size_t i = 0; i < points.size(); i++) {
    voro_container.put(i, points[i][0], points[i][1]);
  }

  voro::c_loop_all_2d vl(voro_container);
  voro::voronoicell_neighbor_2d cell;
  if (vl.start()) {
    do
      if (voro_container.compute_cell(cell, vl)) {
        const int32_t id = voro_container.id[vl.ij][vl.q];
        cell_callback(cell, id);
      }
    while (vl.inc());
  }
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
    const polymesher::DistanceExpression<double, D>& distanceFunction,
    IndexType idx, FloatType finite_difference_h) {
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

template <typename D>
Mesh2D<double, int32_t> computeVoronoiMesh2D(
    const std::array<Point<double, 2>, 2>& bbox,
    std::vector<Point<double, 2>>& points,
    const polymesher::DistanceExpression<double, D>& distanceFunction) {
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

        double cx, cy, area;
        cell.centroid(cx, cy, area);
        points[id][0] += cx;
        points[id][1] += cy;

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
    const polymesher::DistanceExpression<FloatType, D>& distanceFunction,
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
        const FloatType d_seed_j = std::abs(d_i[j]);
        if (d_seed_j < alpha) {
          // compute reflection with finite difference
          // R(x) = x - 2d(x)\nabla d(x)
          const Point<FloatType, Dim> gradient =
              computeGradient(seed_pt_i, distanceFunction, (IndexType)j,
                              params.finite_difference_h);
          const Point<FloatType, Dim> rflc_pt =
              seed_pts[i] + 2.0 * d_seed_j * gradient;
          const auto pt_d = computeDistance(rflc_pt, distanceFunction);
          // distance is positive (is outside) and necessary for this subdomain
          if (pt_d.back() > 0 &&
              pt_d.back() > params.reflection_relax * d_seed_j) {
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
    std::printf("WARNING: could not insert reflection %ld / %ld\n",
                reflected_with_success, near_boundary);
  }

  return near_boundary_idxs;
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void polyMesherClipToBoundary(
    Mesh2D<FloatType, IndexType>& mesh, FloatType alpha,
    const polymesher::DistanceExpression<FloatType, D>& distanceFunction,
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
      } else {
        std::cout << "WARNING: clipping failed" << std::endl;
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

  std::cout << "EDGE" << edge[0] << "," << edge[1] << std::endl;

  FloatType meanvy = 0.0, meanvx = 0.0;
  std::cout << "VID";
  for (const auto& vid : vtx_ids) {
    meanvx += pts[vid][0];
    meanvy += pts[vid][1];
    std::cout << vid << ",";
  }
  std::cout << std::endl;
  meanvx /= vtx_ids.size();
  meanvy /= vtx_ids.size();

  constexpr FloatType pi2 = 2 * vmath::pi<FloatType>();
  FloatType angle =
      std::atan2(pts[edge[1]][1] - meanvy, pts[edge[1]][0] - meanvx) -
      std::atan2(pts[edge[0]][1] - meanvy, pts[edge[0]][0] - meanvx);
  angle = std::fmod(angle + pi2, pi2);
  assert(angle >= 0 && angle <= vmath::pi<FloatType>());
  return angle * vtx_ids.size() / pi2;
}

template <typename FloatType, typename IndexType, typename D>
void polyMesherCollapseEdges(
    Mesh2D<FloatType, IndexType>& mesh,
    const polymesher::DistanceExpression<FloatType, D>& distanceFunction,
    FloatType edge_collapse_tol) {
  std::vector<IndexType> edges_to_remove;
  const IndexType n_edges = mesh.getEdgeToCellMap().size();
  for (IndexType i = 0; i < n_edges; ++i) {
    const auto& [edge, cells] = mesh.getEdgeToCellMap()[i];
    // if the edge does not belong to any triangle
    const auto& map = mesh.getCellToVtxMap();
    if ((cells[0] == -1 || map.getRow(cells[0]).size() > 3) &&
        (cells[1] == -1 || map.getRow(cells[1]).size() > 3)) {
      //
      const FloatType angle_normalized_size_0 =
          polyMesherComputeEdgeAngle(mesh, cells[0], edge);
      const FloatType angle_normalized_size_1 =
          polyMesherComputeEdgeAngle(mesh, cells[1], {edge[1], edge[0]});
      // if the edge is too small for one of the two cells
      if ((angle_normalized_size_0 < edge_collapse_tol) ||
          (angle_normalized_size_1 < edge_collapse_tol)) {
        edges_to_remove.push_back(i);
      }
    }
  }

  // we remove only the edges that do not form a path (are "alone")
  // we build the vertex to edge map to check for this ^
  std::unordered_map<IndexType, uint64_t> vertex_to_edges;
  for (size_t i = 0; i < edges_to_remove.size(); ++i) {
    const auto edge_id = edges_to_remove[i];
    const auto edge = mesh.getEdgeToCellMap()[edge_id].first;
    // assume that the edges are no more than 2^32
    // we store both the count of edges and the edge id (which is overwritte if
    // we have more than one edge, but it is fine since we skip them)
    vertex_to_edges[edge[0]] += (1ULL << 32) + i;
    vertex_to_edges[edge[1]] += (1ULL << 32) + i;
  }

  size_t removed_edge_count = 0;
  for (const auto& [vertex_id, edge_count_and_id] : vertex_to_edges) {
    // if the vertex belongs to only one edge, then we set to collapse it
    if ((edge_count_and_id >> 32) == 1) {
      edges_to_remove[edge_count_and_id & 0xFFFFFFFFULL] = -1;
      removed_edge_count++;
    }
  }

  std::vector<IndexType> vtxs_to_remove;
  auto new_cell_to_vtx = mesh.getCellToVtxMap();
  for (const auto edge_id : edges_to_remove) {
    if (edge_id != -1) {
      // check which vertex is closest to the boundary and we keep it
      // for point inside the domain which we keep does not matter
      // but near the boundary this allows to better approximate the border
      const auto v1_id = mesh.getEdgeToCellMap()[edge_id].first[0];
      const auto v2_id = mesh.getEdgeToCellMap()[edge_id].first[1];
      const auto& pt1 = mesh.getVertexes()[v1_id];
      const auto& pt2 = mesh.getVertexes()[v2_id];
      const auto d1 = computeDistance(pt1, distanceFunction).back();
      const auto d2 = computeDistance(pt2, distanceFunction).back();
      if (std::abs(d1) < std::abs(d2)) {
        vtxs_to_remove.push_back(v1_id);
      } else {
        vtxs_to_remove.push_back(v2_id);
      }
      for (const auto& cell : mesh.getEdgeToCellMap()[edge_id].second) {
        if (cell != -1) {
          for (IndexType& vtx_id : new_cell_to_vtx.getRow(cell)) {
            if (vtx_id == vtxs_to_remove.back()) {
              vtx_id = -1;
            }
          }
        }
      }
    }
  }
  // remove points
  std::sort(vtxs_to_remove.begin(), vtxs_to_remove.end());
  vtxs_to_remove.push_back(-1);  // dummy to avoid `j` problem in the merge
  std::vector<Point<FloatType, 2>> new_vxts;
  IndexType j = 0;  // vtx to remove idx
  const IndexType n_vtxs = mesh.getVertexes().size();
  for (IndexType i = 0; i < n_vtxs; ++i) {
    if (vtxs_to_remove[j] == i) {
      j++;
      continue;
    }
    new_vxts.push_back(mesh.getVertexes()[i]);
  }
  // recompute cell to vtx map removing -1 from `new_cell_to_vtx`
  std::vector<IndexType> crs_indexes = {0};
  std::vector<IndexType> crs_data;
  for (IndexType i = 0; i < new_cell_to_vtx.size(); ++i) {
    const auto row = new_cell_to_vtx.getRow(i);
    for (const auto elem : row) {
      if (elem != -1) crs_data.push_back(elem);
    }
    crs_indexes.push_back(crs_data.size());
  }

  mesh = Mesh2D(new_vxts, datastructure::CrsMap<IndexType, IndexType>(
                              crs_data, crs_indexes));

  // TODO: put data in mesh

  std::cout << "total edges:" << mesh.getEdgeToCellMap().size()
            << " possible removals: " << edges_to_remove.size()
            << " removed:" << removed_edge_count << std::endl;
}

}  // namespace

namespace polymesher {

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void mesh(const DistanceExpression<FloatType, D>& distanceFunction,
          size_t n_elems,
          const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
          const PolyMesherParams<FloatType>& params = {}, size_t seed = 0) {
  const auto bbox = distanceFunction.bbox();

  std::mt19937 gen(seed);
  std::uniform_real_distribution<FloatType> dis(0.0, 1.0);

  std::vector<Point<FloatType, Dim>> seed_pts(n_elems);
  size_t found = 0;
  while (found < n_elems) {
    Point<FloatType, Dim> p;
    for (size_t d = 0; d < Dim; ++d)
      p[d] = bbox[0][d] + dis(gen) * (bbox[1][d] - bbox[0][d]);

    const auto distance = computeDistance(p, distanceFunction);
    if (distance.back() < 0) seed_pts[found++] = p;
  }

  return mesh(seed_pts, distanceFunction, fixed_pts, params);
}

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void mesh(const std::vector<Point<FloatType, Dim>>& seed_pts,
          const DistanceExpression<FloatType, D>& distanceFunction,
          const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
          const PolyMesherParams<FloatType>& params = {}) {
  static_assert(Dim == 2 || Dim == 3);
  const size_t n_elems = seed_pts.size();
  const auto bbox = distanceFunction.bbox();
  const std::array<Point<FloatType, 2>, 2> extended_bbox = {
      2 * bbox[0].array() - bbox[1].array(),
      2 * bbox[1].array() - bbox[0].array()};
  FloatType area = 1.0;
  for (size_t d = 0; d < Dim; ++d) area *= bbox[1][d] - bbox[0][d];

  std::vector<Point<FloatType, Dim>> center_pts = seed_pts;
  for (size_t it = 0; it < params.max_iter; ++it) {
    // average relaxed width of an element
    const FloatType alpha =
        params.area_relax * std::pow(area / n_elems, 1.0 / Dim);
    const auto near_boundary_idxs =
        polyMesherReflect(distanceFunction, alpha, params, center_pts);
    polyMesherAdjustFixedPoints(fixed_pts, near_boundary_idxs, center_pts);

    FloatType err = std::numeric_limits<FloatType>::infinity();
    if constexpr (Dim == 2) {
      std::tie(err, area) =
          updateVoronoiCentroid2D(extended_bbox, center_pts, n_elems);
    } else if constexpr (Dim == 3) {
      // TODO:
      // err = updateVoronoiCentroid3D();
    }

    std::cout << "ERROR:" << err << std::endl;

    // Select only the cells inside the domain
    std::vector<Point<FloatType, Dim>> new_center_pts;
    for (const auto& pt : center_pts) {
      if (computeDistance(pt, distanceFunction).back() <= 0.) {
        new_center_pts.push_back(pt);
      }
    }
    center_pts = new_center_pts;

    if (err < params.toll) {
      break;
    }
  }

  // Increase mesh quality by collapsing and clipping
  if constexpr (Dim == 2) {
    auto mesh =
        computeVoronoiMesh2D(extended_bbox, center_pts, distanceFunction);
    mesh.outputVTK("voro-0.vtk");

    polyMesherCollapseEdges<FloatType, IndexType>(mesh, distanceFunction,
                                                  params.collapse_edge_toll);
    mesh.outputVTK("voro-1.vtk");
    const auto alpha = std::pow(area / n_elems, 1.0 / Dim);
    polyMesherClipToBoundary<FloatType, IndexType, Dim>(
        mesh, alpha, distanceFunction, params);
    mesh.outputVTK("voro-2.vtk");
  } else if constexpr (Dim == 3) {
    // TODO
  }

  // TODO: polyMesherResequenceNodes

  return;
}

}  // namespace polymesher
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESHER_HPP_