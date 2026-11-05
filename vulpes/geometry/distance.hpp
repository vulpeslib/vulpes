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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_GEOMETRY_DISTANCE_HPP_
#define VULPES_GEOMETRY_DISTANCE_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/voronoi.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief Template class representing a generic signed distance expression.
 *
 * This template class defines the interface for various distance functions via
 * CRTP. It provides static methods and operators to calculate the distance
 * between a given point and a shape, and to compute the bounding box (bbox) of
 * that shape. The distance expression keeps in "memory" the distances with each
 * shape it is composed of (e.g. in the intersection of a rectangle and a circle
 * the output distance gives the distance with respect to each segment of the
 * rectangle and the circle)
 *
 * @tparam FloatType The type of floating-point value (e.g., `float`, `double`).
 * @tparam Dim The dimensionality of the space (e.g., 2D or 3D).
 * @tparam Distance The specific distance function that will be used (e.g.,
 * RectangleDistance, CircleDistance).
 */
template <typename FloatType, int32_t Dim, typename Distance>
class DistanceExpression {
 public:
  /**
   * @brief A flag indicating whether this is a leaf node in a composite
   * expression.
   */
  static constexpr bool is_leaf = false;

  /**
   * @brief Get the size of the distance buffer required for this expression.
   *
   * This method delegates to the `size()` method of the `Distance` type.
   * E.g. a rectangle will need a buffer of 4 to save the distance with respect
   * to each side, plus one that is the distance with respect itself.
   *
   * @return The size of the distance buffer.
   */
  static constexpr size_t size() { return Distance::size(); }

  /**
   * @brief Evaluate the distance function for the given point.
   *
   * This function computes the signed distance between a point and the shape
   * defined by the `Distance` type. The result is stored in the provided
   * `distance_buffer`.
   *
   * @param point The point for which the distance needs to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, Dim>& point, FloatType* distance_buffer) const {
    static_cast<const Distance&>(*this)(point, distance_buffer);
  }

  /**
   * @brief Get the bounding box (bbox) of the shape.
   *
   * This function delegates to the `bbox()` method of the `Distance` type.
   *
   * @return The bounding box as an array of two points (lower and upper
   * corners).
   */
  std::array<Point<FloatType, Dim>, 2> bbox() const {
    return static_cast<const Distance*>(this)->bbox();
  }
};

namespace dist2d {

/**
 * @brief Signed distance function for a rectangle in 2D space.
 *
 * This class computes the signed distance between a point and a rectangle
 * defined by two corner points.
 *
 * @tparam FloatType The type of floating-point value.
 */
template <typename FloatType>
class RectangleDistance
    : public DistanceExpression<FloatType, 2, RectangleDistance<FloatType>> {
 public:
  /**
   * @brief A flag indicating that this is a leaf node in a composite
   * expression. Indeed we give an explicit formula to compute the distance.
   */
  static constexpr bool is_leaf = true;
  /**
   * @brief Get the size of the distance buffer for this distance function.
   *
   * @return The size of the buffer (4 for the sides + 1 for self).
   */
  static constexpr size_t size() { return 5; }

  /**
   * @brief Constructor for the rectangle distance function.
   *
   * @param corner_a lower left corner.
   * @param corner_b upper right corner.
   */
  RectangleDistance(
      const Point<FloatType, 2>& corner_a, const Point<FloatType, 2>& corner_b)
      : m_corner_a(corner_a), m_corner_b(corner_b) {}

  /**
   * @brief Compute the signed distance between a point and the rectangle.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, 2>& point, FloatType* distance_buffer) const {
    distance_buffer[0] = m_corner_a[0] - point[0];
    distance_buffer[1] = point[0] - m_corner_b[0];
    distance_buffer[2] = m_corner_a[1] - point[1];
    distance_buffer[3] = point[1] - m_corner_b[1];
    distance_buffer[4] =
        *std::max_element(distance_buffer, distance_buffer + 4);
  }

  /**
   * @brief Get the bounding box of the rectangle.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, 2>, 2> bbox() const {
    return {m_corner_a, m_corner_b};
  }

 private:
  const Point<FloatType, 2> m_corner_a;  ///< One corner of the rectangle.
  const Point<FloatType, 2> m_corner_b;  ///< Opposite corner of the rectangle.
};

/**
 * @brief Signed distance function for a polygon in 2D space.
 *
 * This class computes the signed distance between a point and a polygon,
 * convex or concave, without holes and without self-intersections. The distance
 * is negative inside the polygon and on its boundary, positive outside, and its
 * magnitude is the distance to the closest point of the boundary.
 *
 * The buffer also holds, for each edge, the signed distance to the line through
 * that edge, negative on the inner side: VulPoly reflects the seeds across
 * these lines, whose normal stays constant near the corners. The slots after
 * the last edge hold the largest value, so that VulPoly ignores them.
 *
 * @tparam FloatType The type of floating-point value.
 */
template <typename FloatType>
class PolygonDistance
    : public DistanceExpression<FloatType, 2, PolygonDistance<FloatType>> {
 public:
  /// Largest number of edges: the buffer size is a compile-time constant.
  static constexpr size_t max_edges = 2000;

  /**
   * @brief A flag indicating that this is a leaf node in a composite
   * expression. Indeed we give an explicit formula to compute the distance.
   */
  static constexpr bool is_leaf = true;
  /**
   * @brief Get the size of the distance buffer for this distance function.
   *
   * @return The size of the buffer (one entry per possible edge plus one for
   * the polygon distance).
   */
  static constexpr size_t size() { return max_edges + 1; }

  /**
   * @brief Constructor for the polygon distance function.
   *
   * @param vertices The vertices in order, in either orientation, without
   * repeating the first one at the end.
   * @throws std::invalid_argument if there are fewer than 3 or more than
   * max_edges vertices, if the enclosed area is zero, or if two edges that are
   * not consecutive cross or touch.
   */
  explicit PolygonDistance(const std::vector<Point<FloatType, 2>>& vertices)
      : m_vertices(vertices) {
    if (m_vertices.size() < 3) {
      throw std::invalid_argument(
          "A polygon must have at least three vertices");
    }
    if (m_vertices.size() > max_edges) {
      throw std::invalid_argument("Polygon has too many edges");
    }
    // Determine the vertex ordering so every edge distance points outward.
    FloatType signed_area = 0.;
    for (size_t i = 0; i < m_vertices.size(); ++i) {
      const auto& start = m_vertices[i];
      const auto& end = m_vertices[(i + 1) % m_vertices.size()];
      signed_area += start[0] * end[1] - end[0] * start[1];
    }
    if (signed_area == FloatType(0.)) {
      throw std::invalid_argument("Polygon has zero area");
    }
    if (hasIntersectingEdges()) {
      throw std::invalid_argument("Polygon has edges that cross or touch");
    }
    m_outward_sign = signed_area > 0. ? -1. : 1.;
  }

  /**
   * @brief Compute the signed distance between a point and the polygon.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, 2>& point, FloatType* distance_buffer) const {
    // Find the minimum Euclidean distance from the point to the polygon edges.
    const FloatType infinity = std::numeric_limits<FloatType>::max();
    FloatType min_distance = infinity;
    bool point_on_boundary = false;
    bool point_inside = false;

    // Unused edge slots must not be considered by VulPoly.
    std::fill(distance_buffer, distance_buffer + max_edges, infinity);

    // Process every edge, including the closing edge from the last vertex to
    // the first one.
    for (size_t i = 0; i < m_vertices.size(); ++i) {
      const auto& start = m_vertices[i];
      const auto& end = m_vertices[(i + 1) % m_vertices.size()];
      const FloatType dx = end[0] - start[0];
      const FloatType dy = end[1] - start[1];
      const FloatType edge_length_squared = dx * dx + dy * dy;

      // Project the point onto the edge and clamp the projection to the
      // segment endpoints.
      FloatType projection = 0.;
      if (edge_length_squared > 0.) {
        projection = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) /
                     edge_length_squared;
        projection = std::clamp(projection, FloatType(0.), FloatType(1.));
      }

      const FloatType closest_x = start[0] + projection * dx;
      const FloatType closest_y = start[1] + projection * dy;
      const FloatType diff_x = point[0] - closest_x;
      const FloatType diff_y = point[1] - closest_y;
      const FloatType edge_distance =
          std::sqrt(diff_x * diff_x + diff_y * diff_y);
      min_distance = std::min(min_distance, edge_distance);

      // Store the signed distance to the line through this edge.
      const FloatType cross =
          dx * (point[1] - start[1]) - dy * (point[0] - start[0]);
      distance_buffer[i] =
          edge_length_squared > 0.
              ? m_outward_sign * cross / std::sqrt(edge_length_squared)
              : infinity;

      // Use a scale-aware tolerance to classify points very close to an edge
      // as boundary points despite floating-point roundoff.
      const FloatType scale = std::max(
          {FloatType(1.), std::abs(point[0]), std::abs(point[1]),
           std::abs(start[0]), std::abs(start[1]), std::abs(end[0]),
           std::abs(end[1])});
      if (edge_distance <=
          FloatType(8.) * std::numeric_limits<FloatType>::epsilon() * scale) {
        point_on_boundary = true;
      }

      // Ray casting: each crossing of the horizontal ray toggles the
      // inside/outside state. An odd number of crossings means inside.
      if ((start[1] > point[1]) != (end[1] > point[1]) &&
          point[0] < (end[0] - start[0]) * (point[1] - start[1]) /
                             (end[1] - start[1]) +
                         start[0]) {
        point_inside = !point_inside;
      }
    }

    // Inside and boundary points are negative; outside points are positive.
    const FloatType signed_distance =
        point_on_boundary || point_inside ? -min_distance : min_distance;
    distance_buffer[max_edges] = signed_distance;
  }

  /**
   * @brief Get the bounding box of the polygon.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, 2>, 2> bbox() const {
    Point<FloatType, 2> lower = m_vertices.front();
    Point<FloatType, 2> upper = m_vertices.front();
    for (const auto& vertex : m_vertices) {
      lower[0] = std::min(lower[0], vertex[0]);
      lower[1] = std::min(lower[1], vertex[1]);
      upper[0] = std::max(upper[0], vertex[0]);
      upper[1] = std::max(upper[1], vertex[1]);
    }
    return {lower, upper};
  }

 private:
  /// True if two edges that are not consecutive cross or touch.
  bool hasIntersectingEdges() const {
    using Point2 = Point<FloatType, 2>;
    const auto orientation = [](const Point2& a, const Point2& b,
                                const Point2& c) {
      return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    };
    // For c collinear with a and b: true if c is on the segment between them
    const auto onSegment = [](const Point2& a, const Point2& b,
                              const Point2& c) {
      return std::min(a[0], b[0]) <= c[0] && c[0] <= std::max(a[0], b[0]) &&
             std::min(a[1], b[1]) <= c[1] && c[1] <= std::max(a[1], b[1]);
    };
    const size_t n = m_vertices.size();
    for (size_t i = 0; i < n; ++i) {
      const auto& a = m_vertices[i];
      const auto& b = m_vertices[(i + 1) % n];
      for (size_t j = i + 2; j < n; ++j) {
        // the first and the last edges share a vertex
        if (i == 0 && j == n - 1) {
          continue;
        }
        const auto& c = m_vertices[j];
        const auto& d = m_vertices[(j + 1) % n];
        const FloatType side_c = orientation(a, b, c);
        const FloatType side_d = orientation(a, b, d);
        const FloatType side_a = orientation(c, d, a);
        const FloatType side_b = orientation(c, d, b);
        if (side_c * side_d < 0. && side_a * side_b < 0.) {
          return true;
        }
        if ((side_c == 0. && onSegment(a, b, c)) ||
            (side_d == 0. && onSegment(a, b, d)) ||
            (side_a == 0. && onSegment(c, d, a)) ||
            (side_b == 0. && onSegment(c, d, b))) {
          return true;
        }
      }
    }
    return false;
  }

  const std::vector<Point<FloatType, 2>>
      m_vertices;            ///< The vertices of the polygon.
  FloatType m_outward_sign;  ///< Makes the edge distances positive outward.
};

/**
 * @brief Signed distance function for a circle in 2D space.
 *
 * This class computes the signed distance between a point and a circle defined
 * by its center and radius.
 *
 * @tparam FloatType The type of floating-point value.
 */
template <typename FloatType>
class CircleDistance
    : public DistanceExpression<FloatType, 2, CircleDistance<FloatType>> {
 public:
  /**
   * @brief A flag indicating that this is a leaf node in a composite
   * expression. Indeed we give an explicit formula to compute the distance.
   */
  static constexpr bool is_leaf = true;

  /**
   * @brief Get the size of the distance buffer for this distance function.
   *
   * @return The size of the buffer (1 for the circle and 1 for self).
   */
  static constexpr size_t size() { return 2; }

  /**
   * @brief Constructor for the circle distance function.
   *
   * @param center The center of the circle.
   * @param radius The radius of the circle.
   */
  CircleDistance(const Point<FloatType, 2>& center, FloatType radius)
      : m_center(center), m_radius(radius) {}

  /**
   * @brief Compute the signed distance between a point and the circle.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, 2>& point, FloatType* distance_buffer) const {
    const FloatType dx = point[0] - m_center[0];
    const FloatType dy = point[1] - m_center[1];
    distance_buffer[0] = std::sqrt(dx * dx + dy * dy) - m_radius;
    distance_buffer[1] = distance_buffer[0];
  }

  /**
   * @brief Get the bounding box of the circle.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, 2>, 2> bbox() const {
    return {m_center.array() - m_radius, m_center.array() + m_radius};
  }

 private:
  const Point<FloatType, 2> m_center;  ///< The center of the circle.
  const FloatType m_radius;            ///< The radius of the circle.
};
}  // namespace dist2d

namespace dist3d {
/**
 * @brief Signed distance function for a hexahedron (cuboid) in 3D space.
 *
 * This class computes the signed distance between a point and a hexahedron
 * defined by two corner points.
 *
 * @tparam FloatType The type of floating-point value.
 */
template <typename FloatType>
class HexahedronDistance
    : public DistanceExpression<FloatType, 3, HexahedronDistance<FloatType>> {
 public:
  /**
   * @brief A flag indicating that this is a leaf node in a composite
   * expression. Indeed we give an explicit formula to compute the distance.
   */
  static constexpr bool is_leaf = true;
  /**
   * @brief Get the size of the distance buffer for this distance function.
   *
   * @return The size of the buffer (6 for the sides + 1 for self).
   */
  static constexpr size_t size() { return 7; }

  /**
   * @brief Constructor for the hexahedron distance function.
   *
   * @param corner_a smallest corner.
   * @param corner_b largest corner.
   */
  HexahedronDistance(
      const Point<FloatType, 3>& corner_a, const Point<FloatType, 3>& corner_b)
      : m_corner_a(corner_a), m_corner_b(corner_b) {}

  /**
   * @brief Compute the signed distance between a point and the hexahedron.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, 3>& point, FloatType* distance_buffer) const {
    distance_buffer[0] = m_corner_a[0] - point[0];
    distance_buffer[1] = point[0] - m_corner_b[0];
    distance_buffer[2] = m_corner_a[1] - point[1];
    distance_buffer[3] = point[1] - m_corner_b[1];
    distance_buffer[4] = m_corner_a[2] - point[2];
    distance_buffer[5] = point[2] - m_corner_b[2];
    distance_buffer[6] =
        *std::max_element(distance_buffer, distance_buffer + 6);
  }

  /**
   * @brief Get the bounding box of the hexahedron.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, 3>, 2> bbox() const {
    return {m_corner_a, m_corner_b};
  }

 private:
  const Point<FloatType, 3> m_corner_a;  ///< Smallest corner of the hexahedron.
  const Point<FloatType, 3> m_corner_b;  ///< Largest corner of the hexahedron.
};

/**
 * @brief Signed distance function for a sphere in 3D space.
 *
 * This class computes the signed distance between a point and a sphere defined
 * by its center and radius.
 *
 * @tparam FloatType The type of floating-point value.
 */
template <typename FloatType>
class SphereDistance
    : public DistanceExpression<FloatType, 3, SphereDistance<FloatType>> {
 public:
  /**
   * @brief A flag indicating that this is a leaf node in a composite
   * expression. Indeed we give an explicit formula to compute the distance.
   */
  static constexpr bool is_leaf = true;
  /**
   * @brief Get the size of the distance buffer for this distance function.
   *
   * @return The size of the buffer (1 for the sphere + 1 for self).
   */
  static constexpr size_t size() { return 2; }

  /**
   * @brief Constructor for the sphere distance function.
   *
   * @param center The center of the sphere.
   * @param radius The radius of the sphere.
   */
  SphereDistance(const Point<FloatType, 3>& center, FloatType radius)
      : m_center(center), m_radius(radius) {}

  /**
   * @brief Compute the signed distance between a point and the sphere.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, 3>& point, FloatType* distance_buffer) const {
    const FloatType dx = point[0] - m_center[0];
    const FloatType dy = point[1] - m_center[1];
    const FloatType dz = point[2] - m_center[2];
    distance_buffer[0] = std::sqrt(dx * dx + dy * dy + dz * dz) - m_radius;
    distance_buffer[1] = distance_buffer[0];
  }

  /**
   * @brief Get the bounding box of the sphere.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, 3>, 2> bbox() const {
    return {m_center.array() - m_radius, m_center.array() + m_radius};
  }

 private:
  const Point<FloatType, 3> m_center;  ///< The center of the sphere.
  const FloatType m_radius;            ///< The radius of the sphere.
};
}  // namespace dist3d

/**
 * @brief Represents the union of two signed distance functions.
 *
 * This class computes the signed distance between a point and the union of two
 * shapes, where the distance to the union is defined as the minimum of the
 * distances to the individual shapes.
 *
 * @tparam FloatType The type of floating-point value.
 * @tparam Dim The dimensionality of the space (e.g., 2D or 3D).
 * @tparam D1 The first distance function (e.g., RectangleDistance,
 * CircleDistance).
 * @tparam D2 The second distance function.
 */
template <typename FloatType, int32_t Dim, typename D1, typename D2>
class UnionDistance : public DistanceExpression<
                          FloatType,
                          Dim,
                          UnionDistance<FloatType, Dim, D1, D2>> {
  /// The first distance function. If it is concrete we just need a reference,
  /// otherwise we copy the expression.
  typename std::conditional_t<D1::is_leaf, const D1&, const D1> m_u;
  /// The second distance function. If it is concrete we just need a reference,
  /// otherwise we copy the expression.
  typename std::conditional_t<D2::is_leaf, const D2&, const D2> m_v;

 public:
  static constexpr bool is_leaf = false;

  /**
   * @brief Constructor for the union distance function.
   *
   * @param u The first distance function.
   * @param v The second distance function.
   */
  UnionDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}

  /**
   * @brief Get the size of the distance buffer for this union operation.
   *
   * The size is the sum of the sizes of the individual distance buffers for D1
   * and D2.
   *
   * @return The size of the distance buffer.
   */
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  /**
   * @brief Compute the signed distance between a point and the union of two
   * shapes.
   *
   * The distance is the minimum of the distances to the two shapes.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, Dim>& point, FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto this_size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[this_size - 1] =
        std::min(tmp, distance_buffer[this_size - 1]);
  }

  /**
   * @brief Get the bounding box of the union of two shapes.
   *
   * The bounding box of the union is the box that encompasses both shapes.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, Dim>, 2> bbox() const {
    const auto bbox_u = m_u.bbox();
    const auto bbox_v = m_v.bbox();
    Point<FloatType, Dim> corner_low;
    Point<FloatType, Dim> corner_high;
    for (size_t d = 0; d < Dim; ++d) {
      corner_low[d] = std::min(bbox_u[0][d], bbox_v[0][d]);
      corner_high[d] = std::max(bbox_u[1][d], bbox_v[1][d]);
    }
    return {corner_low, corner_high};
  }
};

/**
 * @brief Create a union of two signed distance functions.
 *
 * @tparam FloatType The type of floating-point value.
 * @tparam Dim The dimensionality of the space.
 * @tparam D1 The first distance function.
 * @tparam D2 The second distance function.
 * @param u The first distance function object.
 * @param v The second distance function object.
 * @return A UnionDistance object representing the union of the two shapes.
 */
template <typename FloatType, int32_t Dim, typename D1, typename D2>
UnionDistance<FloatType, Dim, D1, D2> operator|(
    const DistanceExpression<FloatType, Dim, D1>& u,
    const DistanceExpression<FloatType, Dim, D2>& v) {
  return UnionDistance<FloatType, Dim, D1, D2>(
      *static_cast<const D1*>(&u), *static_cast<const D2*>(&v));
}

/**
 * @brief Represents the intersection of two signed distance functions.
 *
 * This class computes the signed distance between a point and the intersection
 * of two shapes, where the distance to the intersection is defined as the
 * maximum of the distances to the individual shapes.
 *
 * @tparam FloatType The type of floating-point value.
 * @tparam Dim The dimensionality of the space (e.g., 2D or 3D).
 * @tparam D1 The first distance function.
 * @tparam D2 The second distance function.
 */
template <typename FloatType, int32_t Dim, typename D1, typename D2>
class IntersectDistance : public DistanceExpression<
                              FloatType,
                              Dim,
                              IntersectDistance<FloatType, Dim, D1, D2>> {
  /// The first distance function. If it is concrete we just need a reference,
  /// otherwise we copy the expression.
  typename std::conditional_t<D1::is_leaf, const D1&, const D1> m_u;
  /// The second distance function. If it is concrete we just need a reference,
  /// otherwise we copy the expression.
  typename std::conditional_t<D2::is_leaf, const D2&, const D2> m_v;

 public:
  /**
   * @brief A flag indicating that this is a non-leaf node in a composite
   * expression.
   */
  static constexpr bool is_leaf = false;

  /**
   * @brief Constructor for the intersection distance function.
   *
   * @param u The first distance function.
   * @param v The second distance function.
   */
  IntersectDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}

  /**
   * @brief Get the size of the distance buffer for this intersection operation.
   *
   * The size is the sum of the sizes of the individual distance buffers for A
   * and B.
   *
   * @return The size of the distance buffer.
   */
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  /**
   * @brief Compute the signed distance between a point and the intersection of
   * two shapes.
   *
   * The distance is the maximum of the distances to the two shapes.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, Dim>& point, FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto this_size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[this_size - 1] =
        std::max(tmp, distance_buffer[this_size - 1]);
  }

  /**
   * @brief Get the bounding box of the intersection of two shapes.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, Dim>, 2> bbox() const {
    const auto bbox_u = m_u.bbox();
    const auto bbox_v = m_v.bbox();
    Point<FloatType, Dim> corner_low;
    Point<FloatType, Dim> corner_high;
    for (size_t d = 0; d < Dim; ++d) {
      corner_low[d] = std::max(bbox_u[0][d], bbox_v[0][d]);
      corner_high[d] = std::min(bbox_u[1][d], bbox_v[1][d]);
    }
    return {corner_low, corner_high};
  }
};

/**
 * @brief Create an intersection of two signed distance functions.
 *
 * @tparam FloatType The type of floating-point value.
 * @tparam Dim The dimensionality of the space.
 * @tparam D1 The first distance function.
 * @tparam D2 The second distance function.
 * @param u The first distance function object.
 * @param v The second distance function object.
 * @return An IntersectDistance object representing the intersection of the two
 * shapes.
 */
template <typename FloatType, int32_t Dim, typename D1, typename D2>
IntersectDistance<FloatType, Dim, D1, D2> operator&(
    const DistanceExpression<FloatType, Dim, D1>& u,
    const DistanceExpression<FloatType, Dim, D2>& v) {
  return IntersectDistance<FloatType, Dim, D1, D2>(
      *static_cast<const D1*>(&u), *static_cast<const D2*>(&v));
}

/**
 * @brief Represents the difference of two signed distance functions.
 *
 * This class computes the signed distance between a point and the difference of
 * two shapes, where the distance to the difference is defined as the maximum of
 * the negative distance to the second shape and the distance to the first
 * shape.
 *
 * @tparam FloatType The type of floating-point value.
 * @tparam Dim The dimensionality of the space (e.g., 2D or 3D).
 * @tparam D1 The first distance function.
 * @tparam D2 The second distance function.
 */
template <typename FloatType, int32_t Dim, typename D1, typename D2>
class DifferenceDistance : public DistanceExpression<
                               FloatType,
                               Dim,
                               DifferenceDistance<FloatType, Dim, D1, D2>> {
  /// The first distance function. If it is concrete we just need a reference,
  /// otherwise we copy the expression.
  typename std::conditional_t<D1::is_leaf, const D1&, const D1> m_u;
  /// The first distance function. If it is concrete we just need a reference,
  /// otherwise we copy the expression.
  typename std::conditional_t<D2::is_leaf, const D2&, const D2> m_v;

 public:
  /**
   * @brief A flag indicating that this is a non-leaf node in a composite
   * expression.
   */
  static constexpr bool is_leaf = false;

  /**
   * @brief Constructor for the difference distance function.
   *
   * @param u The first distance function.
   * @param v The second distance function.
   */
  DifferenceDistance(D1 const& u, D2 const& v) : m_u(u), m_v(v) {}

  /**
   * @brief Get the size of the distance buffer for this difference operation.
   *
   * The size is the sum of the sizes of the individual distance buffers for A
   * and B.
   *
   * @return The size of the distance buffer.
   */
  static constexpr size_t size() {
    return std::decay_t<decltype(m_v)>::size() +
           std::decay_t<decltype(m_u)>::size() - 1;
  }

  /**
   * @brief Compute the distance between a point and the difference of two
   * shapes.
   *
   * The distance is defined as the maximum of the negative distance to the
   * second shape and the distance to the first shape.
   *
   * @param point The point for which the distance is to be computed.
   * @param distance_buffer The buffer where the computed distances will be
   * stored.
   */
  void operator()(
      const Point<FloatType, Dim>& point, FloatType* distance_buffer) const {
    constexpr auto u_distance_size = std::decay_t<decltype(m_u)>::size();
    constexpr auto this_size = std::decay_t<decltype(*this)>::size();
    m_u(point, distance_buffer);
    FloatType tmp = distance_buffer[u_distance_size - 1];
    m_v(point, distance_buffer + u_distance_size - 1);
    distance_buffer[this_size - 1] =
        std::max(tmp, -distance_buffer[this_size - 1]);
  }

  /**
   * @brief Get the bounding box of the difference of two shapes.
   *
   * The bounding box of the difference is the bounding box of the first shape.
   *
   * @return The bounding box as an array of two points.
   */
  std::array<Point<FloatType, Dim>, 2> bbox() const { return m_u.bbox(); }
};

/**
 * @brief Create a difference of two distance functions.
 *
 * @tparam FloatType The type of floating-point value.
 * @tparam Dim The dimensionality of the space.
 * @tparam D1 The first distance function.
 * @tparam D2 The second distance function.
 * @param u The first distance function object.
 * @param v The second distance function object.
 * @return A DifferenceDistance object representing the difference of the two
 * shapes.
 */
template <typename FloatType, int32_t Dim, typename D1, typename D2>
DifferenceDistance<FloatType, Dim, D1, D2> operator-(
    const DistanceExpression<FloatType, Dim, D1>& u,
    const DistanceExpression<FloatType, Dim, D2>& v) {
  return DifferenceDistance<FloatType, Dim, D1, D2>(
      *static_cast<const D1*>(&u), *static_cast<const D2*>(&v));
}

/**
 * @brief Computes the signed distance between a point and a shape defined by a
 * distance function.
 *
 * This function takes a point and a distance function (which conforms to the
 * `DistanceExpression` interface) and computes the distance from the point to
 * the shape represented by the distance function. The result is stored in a
 * buffer and returned as a `std::array` of distances.
 *
 * @tparam FloatType The type of floating-point value used for distance
 * computation (e.g., `float`, `double`).
 * @tparam Dim The dimensionality of the space (e.g., 2 for 2D, 3 for 3D).
 * @tparam D The type of the distance function, which must inherit from
 * `DistanceExpression<FloatType, Dim, D>`.
 *
 * @param point The point for which the distance to the shape is to be computed.
 * @param distance_function The distance function object representing the shape.
 *
 * @return A `std::array` of distances, where the number of elements is
 * determined by the size of the distance buffer.
 */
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
