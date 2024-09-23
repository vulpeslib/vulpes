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

// #include "voro++.hh"
// #include "voro++_2d.hh"

namespace vulpes {
namespace geometry {

template <typename DataType, size_t Dim>
using Point = Eigen::Matrix<DataType, Dim, 1>;

namespace polymesher {

template <typename FloatType>
struct PolyMesherParams {
  const FloatType area_relax = 1.5;  // c
  const FloatType toll = 1e-5;
  const FloatType finite_difference_h = 1e-8;  // \epsilon
  const FloatType reflection_relax = 0.9;      // \eta
  const size_t max_iter = 1000;
};

template <typename Distance>
class DistanceExpression {
 public:
  static constexpr bool is_leaf = false;
  static constexpr size_t size() { return Distance::size(); }
  void operator()(const std::array<double, 2>& point,
                  double* distance_buffer) const {
    static_cast<const Distance&>(*this)(point, distance_buffer);
  }
};

class RectangleDistance : public DistanceExpression<RectangleDistance> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr size_t size() { return 4; }

  RectangleDistance(const std::array<double, 2>& corner_a,
                    const std::array<double, 2>& corner_b)
      : m_corner_a(corner_a), m_corner_b(corner_b) {}

  void operator()(const std::array<double, 2>& point,
                  double* distance_buffer) const {}

 private:
  const std::array<double, 2> m_corner_a;
  const std::array<double, 2> m_corner_b;
};

class CircleDistance : public DistanceExpression<CircleDistance> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr size_t size() { return 1; }

  CircleDistance(const std::array<double, 2>& center, double radius)
      : m_center(center), m_radius(radius) {}

  void operator()(const std::array<double, 2>& point,
                  double* distance_buffer) const {}

 private:
  const std::array<double, 2> m_center;
  const double m_radius;
};

template <typename D1, typename D2>
class UnionDistance : public DistanceExpression<UnionDistance<D1, D2> > {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  UnionDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() + 1;
  }

  void operator()(const std::array<double, 2>& point,
                  double* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    m_u(point, distance_buffer);
    double tmp = distance_buffer[u_distance_size - 2];
    m_v(point, distance_buffer + u_distance_size - 1);
  }
};

template <typename D1, typename D2>
UnionDistance<D1, D2> operator|(const DistanceExpression<D1>& u,
                                const DistanceExpression<D2>& v) {
  return UnionDistance<D1, D2>(*static_cast<const D1*>(&u),
                               *static_cast<const D2*>(&v));
}

template <typename D>
std::vector<double> computeDistance(
    const std::array<double, 2>& point,
    const DistanceExpression<D>& distance_function) {
  constexpr size_t distance_size = DistanceExpression<D>::size();
  std::vector<double> distance_buffer(distance_size);
  distance_function(point, distance_buffer.data());
  return distance_buffer;
}

}  // namespace polymesher

// // Wrapper of voro++ and helper functions for polymesher
// namespace {
// double updateVoronoiCentroid2D(const std::array<Point<double, 2>, 2> &bbox,
//                                std::vector<Point<double, 2>> &points,
//                                bool full = false) {
//   constexpr int particles_per_block = 16;
//   const int n =
//       std::round(std::sqrt(points.size() / (double)particles_per_block));
//   voro::container_2d voro_container(bbox[0][0], bbox[1][0], bbox[0][1],
//                                     bbox[1][1], n, n, false, false,
//                                     particles_per_block);

//   for (size_t i = 0; i < points.size(); i++) {
//     voro_container.put(i, points[i][0], points[i][1]);
//   }

//   double err = 0.0;
//   double total_area = 0.0;

//   voro::c_loop_all_2d vl(voro_container);
//   voro::voronoicell_neighbor_2d cell;
//   if (vl.start()) {
//     do
//       if (voro_container.compute_cell(cell, vl)) {
//         const auto ijk = vl.ij;
//         const auto q = vl.q;

//         // Get cell ID
//         const auto id = voro_container.id[ijk][q];

//         double cx, cy, area;
//         cell.centroid(cx, cy, area);
//         const double dx = cx - points[id][0], dy = cy - points[id][1];
//         err += std::sqrt(dx * dx + dy * dy) * area * area;
//         points[id][0] = cx;
//         points[id][1] = cy;
//         total_area += area;
//       }
//     while (vl.inc());
//   }

//   return std::sqrt(err) * points.size() / std::pow(total_area, 1.5);
// }

// double updateVoronoiCentroid3D(const std::array<Point<double, 3>, 2> &bbox,
//                                std::vector<Point<double, 3>> &points,
//                                bool full = false) {
//   constexpr int particles_per_block = 8;
//   const int n =
//       std::round(std::cbrt(points.size() / (double)particles_per_block));
//   voro::container voro_container(bbox[0][0], bbox[1][0], bbox[0][1],
//   bbox[1][1],
//                                  bbox[0][2], bbox[1][2], n, n, n, false,
//                                  false, false, particles_per_block);

//   for (size_t i = 0; i < points.size(); i++) {
//     voro_container.put(i, points[i][0], points[i][1], points[i][2]);
//   }

//   double err = 0.0;
//   double total_area = 0.0;

//   voro::c_loop_all vl(voro_container);
//   voro::voronoicell_neighbor cell;
//   if (vl.start()) {
//     do
//       if (voro_container.compute_cell(cell, vl)) {
//         const auto ijk = vl.ijk;
//         const auto q = vl.q;

//         // Get cell ID
//         const auto id = voro_container.id[ijk][q];

//         double cx, cy, cz, area;
//         cell.centroid(cx, cy, cz, area);
//         const double dx = cx - points[id][0], dy = cy - points[id][1],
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

// template <typename FloatType, typename IndexType, IndexType Dim>
// void polyMesherAdjustFixedPoints(
//     const std::vector<Point<FloatType, Dim>> &fixed_pts,
//     const std::vector<IndexType> &near_boundary_idxs,
//     std::vector<Point<FloatType, Dim>> &seed_pts) {
//   for (const auto &fix_pt : fixed_pts) {
//     // we need to find the 2 * dim (TODO: or 2 + Dim?) closest points to
//     // `fix_pt`
//     std::array<2 * Dim, std::pair<IndexType, FloatType>> closest_seed;
//     for (size_t d = 0; d < closest_seed.size(); ++d)
//       closest_seed[d] = {-1, std::numeric_limits<FloatType>::max()};
//     // TODO: here we could be much faster with a data stucture like a kdtree
//     // however this should have complexity sqrt(n_seeds) which is reasonable
//     for (const IndexType idx : near_boundary_idxs) {
//       const FloatType dist = (seed_pts[idx] - fix_pt).norm();
//       IndexType largest_idx = 0;
//       for (size_t d = 1; d < closest_seed.size(); ++d) {
//         if (closest_seed[d].second > closest_seed[largest_idx].second)
//           largest_idx = d;
//       }
//       if (dist < closest_seed[largest_idx].second) {
//         closest_seed[largest_idx].second = dist;
//         closest_seed[largest_idx].first = idx;
//       }
//     }

//     std::sort(closest_seed.beign(), closest_seed.end(),
//               [](const auto &lhs, const auto &rhs) {
//                 return lhs.second < rhs.second;
//               });

//     if (closest_seed.bacK().second == std::numeric_limits<FloatType>::max())
//     {
//       std::cout << "WARNING: could not find enough points near the fixed
//       point"
//                 << std::endl;
//     }

//     // fix the tesselation points
//     for (size_t i = 1; i < closest_seed.size(); ++i) {
//       Point<FloatType, dim> normal = seed_pts[closest_seed[i].first] -
//       fix_pt; seed_pts[closest_seed[i]] -=
//           normal * (1.0 - closest_seed[0].second / closest_seed[i].second);
//     }
//   }
// }

// template <typename FloatType, typename IndexType, IndexType Dim,
//           typename Distance>
// std::vector<IndexType> polyMesherReflect(
//     Distance &&distance, const polymesher::PolyMesherParams<FloatType>
//     &params, std::vector<Point<FloatType, Dim>> &seed_pts) {
//   using ConcreteDistance = Eigen::Matrix<FloatType, 1, -1, Eigen::RowMajor>;

//   std::vector<IndexType> near_boundary_idxs;

//   const size_t n_seed_pts = seed_pts.size();
//   for (size_t i = 0; i < n_seed_pts; ++i) {
//     const Point<FloatType, Dim> seed_pt_i = seed_pts[i];
//     const ConcreteDistance d_i = distance(seed_pt_i);
//     if (d_i[0] < alpha) {
//       near_boundary_idxs.push_back(i);
//       bool reflection_inserted = false;
//       // loop subdomains
//       for (size_t j = 1; j < d.cols(); ++j) {
//         // distance of point i from boundary j (positive)
//         const FloatType d_seed_j = -d_i[j];
//         if (d_seed_j < alpha) {
//           // compute reflection with finite difference
//           // R(x) = x - 2d(x)\nabla d(x)
//           const Point<FloatType, Dim> gradient;
//           for (size_t d = 0; d < Dim; ++d) {
//             Point<FloatType, Dim> seed_pt_i_plus = seed_pt_i,
//                                   seed_pt_i_minus = seed_pt_i;
//             seed_pt_i_plus[d] += params.finite_difference_h;
//             seed_pt_i_minus[d] -= params.finite_difference_h;
//             gradient[d] =
//                 (distance(seed_pt_i_plus)[j] - distance(seed_pt_i_minus)[j])
//                 / 2.0 / params.finite_difference_h;
//           }
//           const auto rflc_pt = seed_pts[i] + 2.0 * d_seed_j * gradient;
//           const Eigen::Matrix<FloatType, 1, -1, Eigen::RowMajor> pt_d =
//               distance(rflc_pt);
//           // distance is positive (is outside) and necessary for this
//           subdomain if (pt_d(0) > 0 && pt_d(0) > params.reflection_relax *
//           d_seed_j) {
//             near_boundary_idxs.push_back(seed_pts.size());
//             seed_pts.push_back(rflc_pt);
//             reflection_inserted = true;
//           }
//         }
//       }

//       if (!reflection_inserted) {
//         std::cout << "WARNING: could not insert reflection" << std::endl;
//       }
//     }
//   }

//   return near_boundary_idxs;
// }
// }  // namespace

// namespace polymesher {

// template <typename FloatType, typename IndexType, IndexType Dim,
//           typename Distance>
// void mesh(const std::array<Point<FloatType, Dim>, 2> &bbox,
//           const std::vector<Point<FloatType, Dim>> &fixed_pts,
//           Distance &&distance, size_t n_elems,
//           const PolyMesherParams<FloatType> &params) {
//   std::random_device rd;
//   std::mt19937 gen(rd());
//   std::uniform_real_distribution<T> dis(0.0, 1.0);

//   Points<FloatType, Dim> seed_pts(n_elems);
//   size_t found = 0;
//   while (found < n_elems) {
//     Point<FloatType, Dim> p;
//     for (size_t d = 0; d < Dim; ++d)
//       p[d] = bbox[0][d] + dis(gen) * (bbox[1][d] - bbox[0][d]);
//     if (distance(p) < 0) seed_pts[found++] = p;
//   }

//   return polyMesher(bbox, fixed_pts, seed_pts, params);
// }

// template <typename FloatType, typename IndexType, IndexType Dim,
//           typename Distance>
// void mesh(const std::array<Point<FloatType, Dim>, 2> &bbox,
//           const std::vector<Point<FloatType, Dim>> &fixed_pts,
//           const std::vector<Point<FloatType, Dim>> &seed_pts,
//           Distance &&distance, const PolyMesherParams<FloatType> &params) {
//   static_assert(Dim == 2 || Dim == 3);
//   const size_t n_elems = seed_pts.size();
//   FloatType area = 1.0;
//   for (size_t d = 0; d < Dim; ++d) area *= bbox[1][d] - bbox[0][d];

//   Points<FloatType, Dim> center_pts = seed_pts;
//   for (size_t it = 0; it < max_iter; ++it) {
//     // average relaxed width of an element
//     const FloatType alpha = area_relax * std::sqrt(area / n_elems);
//     const near_boundary_idxs =
//         polyMesherReflect(distance, params, alpha, center_pts);
//     polyMesherAdjustFixedPoints(fixed_pts, near_boundary_idxs, center_pts);

//     FloatType err;
//     if constexpr (Dim == 2) {
//       err = updateVoronoiCentroid2D();
//     } else if constexpr (Dim == 3) {
//       err = updateVoronoiCentroid3D();
//     }

//     if (err < toll) {
//       break;
//     }
//   }

//   // TODO: polyMesherExtractNodes
//   // TODO: polyMesherCollapseSmallEdges
//   // TODO: polyMesherResequenceNodes

//   return;
// }

//}  // namespace polymesher
}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESHER_HPP_