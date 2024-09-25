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
#include <cstdint>
#include <random>

#include "voro++.hh"
#include "voro++_2d.hh"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

namespace polymesher {

template <typename FloatType>
struct PolyMesherParams {
  const FloatType area_relax = 1.5;  // c
  const FloatType toll = 1e-5;
  const FloatType finite_difference_h = 1e-8;  // \epsilon
  const FloatType reflection_relax = 0.9;      // \eta
  const size_t max_iter = 10;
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

template <typename FloatType>
FloatType updateVoronoiCentroid2D(
    const std::array<Point<FloatType, 2>, 2>& bbox,
    std::vector<Point<FloatType, 2>>& points) {
  constexpr int particles_per_block = 16;
  const int n =
      std::round(std::sqrt(points.size() / (FloatType)particles_per_block));
  voro::container_2d voro_container(bbox[0][0], bbox[1][0], bbox[0][1],
                                    bbox[1][1], n, n, false, false,
                                    particles_per_block);

  for (size_t i = 0; i < points.size(); i++) {
    voro_container.put(i, points[i][0], points[i][1]);
  }

  FloatType err = 0.0;
  FloatType total_area = 0.0;

  voro::c_loop_all_2d vl(voro_container);
  voro::voronoicell_neighbor_2d cell;
  if (vl.start()) {
    do
      if (voro_container.compute_cell(cell, vl)) {
        const auto ijk = vl.ij;
        const auto q = vl.q;

        // Get cell ID
        const auto id = voro_container.id[ijk][q];

        std::vector<double> vertices;
        cell.ordered_vertices(points[id][0], points[id][1], vertices);
        // print(*(std::vector<Point<double, 2>>*)&vertices, "cell");

        FloatType cx, cy, area;
        cell.centroid(cx, cy, area);
        assert(area == cell.area());
        const FloatType dx = cx - points[id][0], dy = cy - points[id][1];
        err += std::sqrt(dx * dx + dy * dy) * area * area;
        points[id][0] += cx;
        points[id][1] += cy;
        total_area += area;
      }
    while (vl.inc());
  }

  return std::sqrt(err) * points.size() / std::pow(total_area, 1.5);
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
          Point<FloatType, Dim> gradient;
          for (size_t d = 0; d < Dim; ++d) {
            Point<FloatType, Dim> seed_pt_i_plus = seed_pt_i,
                                  seed_pt_i_minus = seed_pt_i;
            seed_pt_i_plus[d] += params.finite_difference_h;
            seed_pt_i_minus[d] -= params.finite_difference_h;
            // TODO: trunc computations of distance at j-th index
            const auto d_seed_pt_i_plus =
                computeDistance(seed_pt_i_plus, distanceFunction);
            const auto d_seed_pt_i_minus =
                computeDistance(seed_pt_i_minus, distanceFunction);
            gradient[d] = (d_seed_pt_i_plus[j] - d_seed_pt_i_minus[j]) / 2.0 /
                          params.finite_difference_h;
          }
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
}  // namespace

namespace polymesher {

template <typename FloatType, typename IndexType, IndexType Dim, typename D>
void mesh(const DistanceExpression<FloatType, D>& distanceFunction,
          size_t n_elems,
          const std::vector<Point<FloatType, Dim>>& fixed_pts = {},
          const PolyMesherParams<FloatType>& params = {}) {
  const auto bbox = distanceFunction.bbox();

  std::random_device rd;
  std::mt19937 gen(rd());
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
  Profiler::start("mesh-whole-loop");
  for (size_t it = 0; it < params.max_iter; ++it) {
    // average relaxed width of an element
    const FloatType alpha = params.area_relax * std::sqrt(area / n_elems);

    // print(center_pts);
    Profiler::start("mesh-reflect");
    const auto near_boundary_idxs =
        polyMesherReflect(distanceFunction, alpha, params, center_pts);
    Profiler::stop("mesh-reflect");
    // print(center_pts);
    Profiler::start("mesh-fixpt");
    polyMesherAdjustFixedPoints(fixed_pts, near_boundary_idxs, center_pts);
    Profiler::stop("mesh-fixpt");

    FloatType err = std::numeric_limits<FloatType>::infinity();
    Profiler::start("mesh-voro");

    if constexpr (Dim == 2) {
      err = updateVoronoiCentroid2D(extended_bbox, center_pts);
    } else if constexpr (Dim == 3) {
      // err = updateVoronoiCentroid3D();
    }
    Profiler::stop("mesh-voro");

    // std::cout << "ERROR:" << err << std::endl;

    // print(center_pts);

    Profiler::start("mesh-cp");
    std::vector<Point<FloatType, Dim>> center_pts_tmp;
    for (const auto& pt : center_pts) {
      if (computeDistance(pt, distanceFunction).back() <= 0.) {
        center_pts_tmp.push_back(pt);
      }
    }
    // std::cout << "NEW CENTER" << center_pts_tmp.size() << std::endl;
    center_pts = center_pts_tmp;
    Profiler::stop("mesh-cp");

    if (err < params.toll) {
      break;
    }
  }
  Profiler::stop("mesh-whole-loop");

  // TODO: polyMesherExtractNodes
  // TODO: polyMesherCollapseSmallEdges
  // TODO: polyMesherResequenceNodes
  Profiler::print();

  return;
}

}  // namespace polymesher
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESHER_HPP_