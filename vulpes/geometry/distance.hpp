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

#ifndef VULPES_GEOMETRY_DISTANCE_HPP_
#define VULPES_GEOMETRY_DISTANCE_HPP_

#include <Eigen/Dense>
#include <cassert>
#include <cstdint>
#include <random>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/voronoi.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, int32_t Dim, typename Distance>
class DistanceExpression {
 public:
  static constexpr bool is_leaf = false;
  static constexpr size_t size() { return Distance::size(); }
  void operator()(const Point<FloatType, Dim>& point,
                  FloatType* distance_buffer) const {
    static_cast<const Distance&>(*this)(point, distance_buffer);
  }
  std::array<Point<FloatType, Dim>, 2> bbox() const {
    return static_cast<const Distance*>(this)->bbox();
  }
};

namespace dist2d {
template <typename FloatType>
class RectangleDistance
    : public DistanceExpression<FloatType, 2, RectangleDistance<FloatType>> {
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
    : public DistanceExpression<FloatType, 2, CircleDistance<FloatType>> {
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
}  // namespace dist2d

namespace dist3d {
template <typename FloatType>
class HexahedronDistance
    : public DistanceExpression<FloatType, 3, HexahedronDistance<FloatType>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr size_t size() { return 7; }

  HexahedronDistance(const Point<FloatType, 3>& corner_a,
                     const Point<FloatType, 3>& corner_b)
      : m_corner_a(corner_a), m_corner_b(corner_b) {}

  void operator()(const Point<FloatType, 3>& point,
                  FloatType* distance_buffer) const {
    distance_buffer[0] = m_corner_a[0] - point[0];
    distance_buffer[1] = point[0] - m_corner_b[0];
    distance_buffer[2] = m_corner_a[1] - point[1];
    distance_buffer[3] = point[1] - m_corner_b[1];
    distance_buffer[4] = m_corner_a[2] - point[2];
    distance_buffer[5] = point[2] - m_corner_b[2];
    distance_buffer[6] =
        *std::max_element(distance_buffer, distance_buffer + 6);
  }
  std::array<Point<FloatType, 3>, 2> bbox() const {
    return {m_corner_a, m_corner_b};
  }

 private:
  const Point<FloatType, 3> m_corner_a;
  const Point<FloatType, 3> m_corner_b;
};

template <typename FloatType>
class SphereDistance
    : public DistanceExpression<FloatType, 3, SphereDistance<FloatType>> {
 public:
  static constexpr bool is_leaf = true;
  static constexpr size_t size() { return 2; }

  SphereDistance(const Point<FloatType, 3>& center, FloatType radius)
      : m_center(center), m_radius(radius) {}

  void operator()(const Point<FloatType, 3>& point,
                  FloatType* distance_buffer) const {
    const FloatType dx = point[0] - m_center[0];
    const FloatType dy = point[1] - m_center[1];
    const FloatType dz = point[2] - m_center[2];
    distance_buffer[0] = std::sqrt(dx * dx + dy * dy + dz * dz) - m_radius;
    distance_buffer[1] = distance_buffer[0];
  }

  std::array<Point<FloatType, 3>, 2> bbox() const {
    return {m_center.array() - m_radius, m_center.array() + m_radius};
  }

 private:
  const Point<FloatType, 3> m_center;
  const FloatType m_radius;
};
}  // namespace dist3d

template <typename FloatType, int32_t Dim, typename D1, typename D2>
class UnionDistance
    : public DistanceExpression<FloatType, Dim,
                                UnionDistance<FloatType, Dim, D1, D2>> {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  UnionDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  void operator()(const Point<FloatType, Dim>& point,
                  FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[size - 1] = std::min(tmp, distance_buffer[size - 1]);
  }

  std::array<Point<FloatType, Dim>, 2> bbox() const {
    const auto bbox_u = m_u.bbox();
    const auto bbox_v = m_v.bbox();
    Point<FloatType, Dim> corner_low, corner_high;
    for (size_t d = 0; d < Dim; ++d) {
      corner_low[d] = std::min(bbox_u[0][d], bbox_v[0][d]);
      corner_high[d] = std::max(bbox_u[1][d], bbox_v[1][d]);
    }
    return {corner_low, corner_high};
  }
};

template <typename FloatType, int32_t Dim, typename D1, typename D2>
UnionDistance<FloatType, Dim, D1, D2> operator|(
    const DistanceExpression<FloatType, Dim, D1>& u,
    const DistanceExpression<FloatType, Dim, D2>& v) {
  return UnionDistance<FloatType, Dim, D1, D2>(*static_cast<const D1*>(&u),
                                               *static_cast<const D2*>(&v));
}

template <typename FloatType, int32_t Dim, typename D1, typename D2>
class IntersectDistance
    : public DistanceExpression<FloatType, Dim,
                                IntersectDistance<FloatType, Dim, D1, D2>> {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  IntersectDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  void operator()(const Point<FloatType, Dim>& point,
                  FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[size - 1] = std::max(tmp, distance_buffer[size - 1]);
  }

  std::array<Point<FloatType, Dim>, 2> bbox() const {
    const auto bbox_u = m_u.bbox();
    const auto bbox_v = m_v.bbox();
    Point<FloatType, Dim> corner_low, corner_high;
    for (size_t d = 0; d < Dim; ++d) {
      corner_low[d] = std::max(bbox_u[0][d], bbox_v[0][d]);
      corner_high[d] = std::min(bbox_u[1][d], bbox_v[1][d]);
    }
    return {corner_low, corner_high};
  }
};

template <typename FloatType, int32_t Dim, typename D1, typename D2>
IntersectDistance<FloatType, Dim, D1, D2> operator&(
    const DistanceExpression<FloatType, Dim, D1>& u,
    const DistanceExpression<FloatType, Dim, D2>& v) {
  return IntersectDistance<FloatType, Dim, D1, D2>(*static_cast<const D1*>(&u),
                                                   *static_cast<const D2*>(&v));
}

template <typename FloatType, int32_t Dim, typename D1, typename D2>
class DifferenceDistance
    : public DistanceExpression<FloatType, Dim,
                                DifferenceDistance<FloatType, Dim, D1, D2>> {
  typename std::conditional<D1::is_leaf, const D1&, const D1>::type m_u;
  typename std::conditional<D2::is_leaf, const D2&, const D2>::type m_v;

 public:
  static constexpr bool is_leaf = false;

  DifferenceDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  void operator()(const Point<FloatType, Dim>& point,
                  FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[size - 1] = std::max(tmp, -distance_buffer[size - 1]);
  }

  std::array<Point<FloatType, Dim>, 2> bbox() const { return m_u.bbox(); }
};

template <typename FloatType, int32_t Dim, typename D1, typename D2>
DifferenceDistance<FloatType, Dim, D1, D2> operator-(
    const DistanceExpression<FloatType, Dim, D1>& u,
    const DistanceExpression<FloatType, Dim, D2>& v) {
  return DifferenceDistance<FloatType, Dim, D1, D2>(
      *static_cast<const D1*>(&u), *static_cast<const D2*>(&v));
}

template <typename FloatType, int32_t Dim, typename D>
auto computeDistance(
    const Point<FloatType, Dim>& point,
    const DistanceExpression<FloatType, Dim, D>& distance_function) {
  constexpr size_t distance_size =
      DistanceExpression<FloatType, Dim, D>::size();
  std::array<FloatType, distance_size> distance_buffer;
  distance_function(point, distance_buffer.data());
  return distance_buffer;
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_DISTANCE_HPP_