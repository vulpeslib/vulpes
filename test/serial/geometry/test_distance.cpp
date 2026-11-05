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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/distance.hpp"
#include "vulpes/geometry/mesher.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, RectangleBasicDistanceTest) {
  using FloatType = double;
  const Point<FloatType, 2> corner_a = {0.0, 0.0};
  const Point<FloatType, 2> corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(corner_a, corner_b);

  const Point<FloatType, 2> test_point = {3.0, 3.0};
  const auto distances = computeDistance(test_point, rectangle);

  EXPECT_EQ(distances[0], -3.0);
  EXPECT_EQ(distances[1], -2.0);
  EXPECT_EQ(distances[2], -3.0);
  EXPECT_EQ(distances[3], -2.0);
  EXPECT_EQ(distances[4], -2.0);

  const std::vector<Point<FloatType, 2>> test_points = {
      {-1.0, -.5}, {0.3, 0.7},  {4.9, 4.4},  {4.9, .01},
      {6.0, 7.0},  {2.0, 10.0}, {20.0, 1.0},
  };
  const std::vector<FloatType> test_distances = {1.0, -0.3, -0.1, -0.01,
                                                 2.0, 5.0,  15.0};

  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(
        computeDistance(test_points[i], rectangle).back(), test_distances[i],
        2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(GeometryTest, RectangleBoundingBoxTest) {
  using FloatType = double;
  const Point<FloatType, 2> corner_a = {1.0, 1.0};
  const Point<FloatType, 2> corner_b = {4.0, 3.0};
  const dist2d::RectangleDistance<FloatType> rectangle(corner_a, corner_b);

  const auto bbox = rectangle.bbox();

  EXPECT_EQ(bbox[0][0], 1.0);
  EXPECT_EQ(bbox[0][1], 1.0);
  EXPECT_EQ(bbox[1][0], 4.0);
  EXPECT_EQ(bbox[1][1], 3.0);
}

TEST(GeometryTest, CircleBasicDistanceTest) {
  using FloatType = double;
  const Point<FloatType, 2> center = {0.0, 0.0};
  const FloatType radius = 5.0;
  const dist2d::CircleDistance<FloatType> circle(center, radius);

  const Point<FloatType, 2> test_point = {3.0, 4.0};
  const std::array<FloatType, 2> distances =
      computeDistance(test_point, circle);

  EXPECT_DOUBLE_EQ(distances[0], 0.0);
  EXPECT_DOUBLE_EQ(distances[1], 0.0);

  const std::vector<Point<FloatType, 2>> test_points = {
      {-1.0, -.5}, {0.3, 0.7},  {4.9, 4.4},  {4.9, .01},
      {6.0, 7.0},  {2.0, 10.0}, {20.0, 1.0}, {-5.5, -6.0}};
  const std::vector<FloatType> test_distances = {
      -3.8819660112501051,   -4.2384226894136088, 1.585590330410783,
      -0.099989795928991931, 4.2195444572928871,  5.198039027185569,
      15.024984394500787,    3.1394102980498531,
  };

  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(
        computeDistance(test_points[i], circle).back(), test_distances[i],
        2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(GeometryTest, CircleBoundingBoxTest) {
  using FloatType = double;
  const Point<FloatType, 2> center = {0.0, 1.0};
  const FloatType radius = 5.0;
  const dist2d::CircleDistance<FloatType> circle(center, radius);

  const auto bbox = circle.bbox();

  EXPECT_EQ(bbox[0][0], -5.0);
  EXPECT_EQ(bbox[0][1], -4.0);
  EXPECT_EQ(bbox[1][0], 5.0);
  EXPECT_EQ(bbox[1][1], 6.0);
}

TEST(GeometryTest, HexahedronBasicDistanceTest) {
  using FloatType = double;
  const Point<FloatType, 3> corner_a = {0.0, 0.0, 0.0};
  const Point<FloatType, 3> corner_b = {5.0, 5.0, 5.0};
  const dist3d::HexahedronDistance<FloatType> hexahedron(corner_a, corner_b);

  const Point<FloatType, 3> test_point = {3.0, 3.0, 3.0};
  const std::array<FloatType, 7> distances =
      computeDistance(test_point, hexahedron);

  EXPECT_EQ(distances[0], -3.0);
  EXPECT_EQ(distances[1], -2.0);
  EXPECT_EQ(distances[2], -3.0);
  EXPECT_EQ(distances[3], -2.0);
  EXPECT_EQ(distances[4], -3.0);
  EXPECT_EQ(distances[5], -2.0);
  EXPECT_EQ(distances[6], -2.0);

  const std::vector<Point<FloatType, 3>> test_points = {
      {-1.0, -.5, -1.0}, {0.3, 0.7, 0.1},  {4.9, 4.4, 5.1},  {4.9, .01, 0.1},
      {6.0, 7.0, 8.0},   {2.0, 10.0, 1.0}, {20.0, 1.0, 4.0}, {-5.5, -6.0, 3.0}};
  const std::vector<FloatType> test_distances = {1.0, -0.1, 0.1,  -0.01,
                                                 3.0, 5.0,  15.0, 6.0};
  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(
        computeDistance(test_points[i], hexahedron).back(), test_distances[i],
        2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(HexahedronDistanceTest, HexahedronBoundingBoxTest) {
  using FloatType = double;
  const Point<FloatType, 3> corner_a = {0.0, 0.0, 0.0};
  const Point<FloatType, 3> corner_b = {5.0, 5.0, 5.0};
  const dist3d::HexahedronDistance<FloatType> hexahedron(corner_a, corner_b);

  const auto bbox = hexahedron.bbox();

  EXPECT_EQ(bbox[0][0], 0.0);
  EXPECT_EQ(bbox[0][1], 0.0);
  EXPECT_EQ(bbox[0][2], 0.0);
  EXPECT_EQ(bbox[1][0], 5.0);
  EXPECT_EQ(bbox[1][1], 5.0);
  EXPECT_EQ(bbox[1][2], 5.0);
}

TEST(GeometryTest, SphereBasicDistanceTest) {
  using FloatType = double;
  const Point<FloatType, 3> center = {0.0, 0.0, 0.0};
  const FloatType radius = 5.0;
  const dist3d::SphereDistance<FloatType> sphere(center, radius);

  const Point<FloatType, 3> test_point = {3.0, 4.0, 0.0};
  const std::array<FloatType, 2> distances =
      computeDistance(test_point, sphere);

  EXPECT_DOUBLE_EQ(distances[0], 0.0);
  EXPECT_DOUBLE_EQ(distances[1], 0.0);

  const std::vector<Point<FloatType, 3>> test_points = {
      {-1.0, -.5, -1.0}, {0.3, 0.7, 0.1},  {4.9, 4.4, 5.1},  {4.9, .01, 0.1},
      {6.0, 7.0, 8.0},   {2.0, 10.0, 1.0}, {20.0, 1.0, 4.0}, {-5.5, -6.0, 3.0}};
  const std::vector<FloatType> test_distances = {
      -3.5,
      -4.2318854252131395,
      3.3294657691835194,
      -0.098969496116147582,
      7.2065556157337021,
      5.246950765959598,
      15.420577856662138,
      3.674675786448736,
  };
  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(
        computeDistance(test_points[i], sphere).back(), test_distances[i],
        2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(GeometryTest, SphereBoundingBoxTest) {
  using FloatType = double;
  const Point<FloatType, 3> center = {0.0, 1.0, 2.0};
  const FloatType radius = 5.0;
  const dist3d::SphereDistance<FloatType> sphere(center, radius);

  const auto bbox = sphere.bbox();

  EXPECT_EQ(bbox[0][0], -5.0);
  EXPECT_EQ(bbox[0][1], -4.0);
  EXPECT_EQ(bbox[0][2], -3.0);
  EXPECT_EQ(bbox[1][0], 5.0);
  EXPECT_EQ(bbox[1][1], 6.0);
  EXPECT_EQ(bbox[1][2], 7.0);
}

TEST(GeometryTest, UnionBasicUnionTest) {
  using FloatType = double;
  const Point<FloatType, 2> rect_corner_a = {0.0, 0.0};
  const Point<FloatType, 2> rect_corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(
      rect_corner_a, rect_corner_b);

  const Point<FloatType, 2> circle_center = {5.0, 5.0};
  const FloatType radius = 3.0;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  const auto union_dist = rectangle | circle;
  {
    const Point<FloatType, 2> test_point = {2.0, 2.0};
    const auto distances = computeDistance(test_point, union_dist);
    EXPECT_EQ(distances.back(), -2.0);
  }

  {
    const Point<FloatType, 2> test_point = {6.0, 6.0};
    const auto distances = computeDistance(test_point, union_dist);
    EXPECT_DOUBLE_EQ(distances.back(), -(3.0 - std::sqrt(2.0)));
  }
}

TEST(GeometryTest, UnionBoundingBoxTest) {
  using FloatType = double;
  const Point<FloatType, 2> rect_corner_a = {0.0, 0.0};
  const Point<FloatType, 2> rect_corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(
      rect_corner_a, rect_corner_b);

  const Point<FloatType, 2> circle_center = {10.0, 10.0};
  const FloatType radius = 5.0;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  const auto union_dist = rectangle | circle;
  const auto bbox = union_dist.bbox();

  EXPECT_EQ(bbox[0][0], 0.0);
  EXPECT_EQ(bbox[0][1], 0.0);
  EXPECT_EQ(bbox[1][0], 15.0);
  EXPECT_EQ(bbox[1][1], 15.0);
}

TEST(GeometryTest, IntersectionBasicIntersectionTest) {
  using FloatType = double;

  // Define a rectangle
  const Point<FloatType, 2> rect_corner_a = {0.0, 0.0};
  const Point<FloatType, 2> rect_corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(
      rect_corner_a, rect_corner_b);

  // Define a circle overlapping with the rectangle
  const Point<FloatType, 2> circle_center = {3.0, 3.0};
  const FloatType radius = 2.0;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Intersection of the rectangle and circle
  const auto intersection_dist = rectangle & circle;

  // Test point inside both the circle and rectangle
  const Point<FloatType, 2> test_point = {3.0, 3.0};
  const auto distances = computeDistance(test_point, intersection_dist);

  // Distance should reflect being inside both objects
  EXPECT_EQ(distances.back(), -2.0);  // Minimum distance of both shapes
}

TEST(GeometryTest, IntersectionBoundingBoxTest) {
  using FloatType = double;

  // Define rectangle and circle with overlap
  const Point<FloatType, 2> rect_corner_a = {0.0, 0.0};
  const Point<FloatType, 2> rect_corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(
      rect_corner_a, rect_corner_b);

  const Point<FloatType, 2> circle_center = {3.0, 3.0};
  const FloatType radius = 2.0;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Intersection of both shapes
  const auto intersection_dist = rectangle & circle;

  // Bounding box should reflect the intersection area
  const auto bbox = intersection_dist.bbox();

  EXPECT_EQ(bbox[0][0], 1.0);
  EXPECT_EQ(bbox[0][1], 1.0);
  EXPECT_EQ(bbox[1][0], 5.0);
  EXPECT_EQ(bbox[1][1], 5.0);
}

TEST(GeometryTest, DifferenceBasicDifferenceTest) {
  using FloatType = double;

  // Define a rectangle
  const Point<FloatType, 2> rect_corner_a = {0.0, 0.0};
  const Point<FloatType, 2> rect_corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(
      rect_corner_a, rect_corner_b);

  // Define a circle that is subtracted from the rectangle
  const Point<FloatType, 2> circle_center = {5.0, 5.0};
  const FloatType radius = 2.0;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Difference between rectangle and circle
  const auto difference_dist = rectangle - circle;

  {
    // Test point inside the rectangle but outside the circle
    const Point<FloatType, 2> test_point = {1.0, 1.0};
    const auto distances = computeDistance(test_point, difference_dist);

    // The point is in the rectangle but outside the circle, so it should return
    // negative distance
    EXPECT_EQ(distances.back(), -1.0);
  }

  {
    // Test point inside the subtracted circle (should be outside the resulting
    // shape)
    const Point<FloatType, 2> test_point_in_circle = {3.0, 3.0};
    const auto distances =
        computeDistance(test_point_in_circle, difference_dist);

    // Point is inside the subtracted region, so positive distance should be
    // returned
    EXPECT_DOUBLE_EQ(distances.back(), 2.0 * (1.0 - std::sqrt(2.0)));
  }
}

TEST(GeometryTest, DifferenceBoundingBoxTest) {
  using FloatType = double;

  // Define rectangle and circle
  const Point<FloatType, 2> rect_corner_a = {0.0, 0.0};
  const Point<FloatType, 2> rect_corner_b = {5.0, 5.0};
  const dist2d::RectangleDistance<FloatType> rectangle(
      rect_corner_a, rect_corner_b);

  const Point<FloatType, 2> circle_center = {3.0, 3.0};
  const FloatType radius = 2.0;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Difference of rectangle and circle
  const auto difference_dist = rectangle - circle;

  // Bounding box should be same as the rectangle since we're subtracting from
  // it
  const auto bbox = difference_dist.bbox();

  EXPECT_EQ(bbox[0][0], 0.0);
  EXPECT_EQ(bbox[0][1], 0.0);
  EXPECT_EQ(bbox[1][0], 5.0);
  EXPECT_EQ(bbox[1][1], 5.0);
}

namespace {
// L-shaped domain, area 0.64, with a re-entrant corner at (0.4, 0.4)
std::vector<Point<double, 2>> lShapeVertices() {
  return {{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.4},
          {0.4, 0.4}, {0.4, 1.0}, {0.0, 1.0}};
}
}  // namespace

TEST(GeometryTest, PolygonSquareDistanceTest) {
  using FloatType = double;
  using Polygon = dist2d::PolygonDistance<FloatType>;
  const Polygon square({{0.0, 0.0}, {5.0, 0.0}, {5.0, 5.0}, {0.0, 5.0}});
  const dist2d::RectangleDistance<FloatType> rectangle({0.0, 0.0}, {5.0, 5.0});

  // Inside and facing a side the polygon agrees with the rectangle
  const std::vector<Point<FloatType, 2>> test_points = {
      {3.0, 3.0}, {0.3, 0.7}, {4.9, 4.4}, {2.0, 10.0}, {20.0, 1.0}, {-1.0, 2.5},
  };
  for (const auto& point : test_points) {
    EXPECT_NEAR(
        computeDistance(point, square).back(),
        computeDistance(point, rectangle).back(), 1e-14);
  }
  // Facing a corner the distance is to the corner itself
  EXPECT_DOUBLE_EQ(
      computeDistance(Point<FloatType, 2>{6.0, 7.0}, square).back(),
      std::sqrt(5.0));
}

TEST(GeometryTest, PolygonEdgeDistancesTest) {
  using FloatType = double;
  using Polygon = dist2d::PolygonDistance<FloatType>;
  const Point<FloatType, 2> point = {1.0, 2.0};

  // Counterclockwise: edges bottom, right, top, left
  const Polygon ccw({{0.0, 0.0}, {5.0, 0.0}, {5.0, 5.0}, {0.0, 5.0}});
  const auto d_ccw = computeDistance(point, ccw);
  ASSERT_EQ(d_ccw.size(), Polygon::max_edges + 1);
  EXPECT_DOUBLE_EQ(d_ccw[0], -2.0);
  EXPECT_DOUBLE_EQ(d_ccw[1], -4.0);
  EXPECT_DOUBLE_EQ(d_ccw[2], -3.0);
  EXPECT_DOUBLE_EQ(d_ccw[3], -1.0);
  EXPECT_EQ(d_ccw[4], std::numeric_limits<FloatType>::max());
  EXPECT_DOUBLE_EQ(d_ccw.back(), -1.0);

  // Clockwise: edges left, top, right, bottom, same signs
  const Polygon cw({{0.0, 0.0}, {0.0, 5.0}, {5.0, 5.0}, {5.0, 0.0}});
  const auto d_cw = computeDistance(point, cw);
  EXPECT_DOUBLE_EQ(d_cw[0], -1.0);
  EXPECT_DOUBLE_EQ(d_cw[1], -3.0);
  EXPECT_DOUBLE_EQ(d_cw[2], -4.0);
  EXPECT_DOUBLE_EQ(d_cw[3], -2.0);
  EXPECT_DOUBLE_EQ(d_cw.back(), -1.0);
}

TEST(GeometryTest, PolygonConcaveDistanceTest) {
  using FloatType = double;
  using Point2 = Point<FloatType, 2>;
  const dist2d::PolygonDistance<FloatType> polygon(lShapeVertices());
  const auto distance = [&](const Point2& point) {
    return computeDistance(point, polygon).back();
  };

  EXPECT_NEAR(distance(Point2{0.2, 0.15}), -0.15, 1e-14);
  // Inside, the closest boundary point is the re-entrant corner
  EXPECT_NEAR(distance(Point2{0.3, 0.3}), -std::sqrt(0.02), 1e-14);
  // In the notch, outside the polygon but inside its bounding box
  EXPECT_NEAR(distance(Point2{0.7, 0.7}), 0.3, 1e-14);
  // Outside, facing an edge and facing a corner
  EXPECT_NEAR(distance(Point2{1.2, 0.2}), 0.2, 1e-14);
  EXPECT_NEAR(distance(Point2{1.3, 0.7}), std::sqrt(0.18), 1e-14);
  // On the boundary, on an edge and on a vertex
  EXPECT_LE(distance(Point2{0.5, 0.0}), 0.0);
  EXPECT_NEAR(distance(Point2{0.5, 0.0}), 0.0, 1e-14);
  EXPECT_LE(distance(Point2{0.4, 0.4}), 0.0);
  EXPECT_NEAR(distance(Point2{0.4, 0.4}), 0.0, 1e-14);
}

TEST(GeometryTest, PolygonFarFromOriginTest) {
  using FloatType = double;
  using Point2 = Point<FloatType, 2>;
  // Only round-off counts as the boundary, also with large coordinates
  const FloatType x0 = 1e6;
  const std::vector<Point2> vertices{
      {x0, x0}, {x0 + 1.0, x0}, {x0 + 1.0, x0 + 1.0}, {x0, x0 + 1.0}};
  const dist2d::PolygonDistance<FloatType> polygon(vertices);
  const auto distance = [&](const Point2& point) {
    return computeDistance(point, polygon).back();
  };

  EXPECT_NEAR(distance(Point2{x0 + 0.5, x0 - 1e-3}), 1e-3, 1e-8);
  EXPECT_NEAR(distance(Point2{x0 + 0.5, x0 + 1e-3}), -1e-3, 1e-8);
  EXPECT_LE(distance(Point2{x0 + 0.5, x0}), 0.0);
}

TEST(GeometryTest, PolygonBoundingBoxTest) {
  const dist2d::PolygonDistance<double> polygon(
      {{1.0, -2.0}, {4.0, 1.0}, {2.0, 3.0}, {-1.0, 0.5}});
  const auto bbox = polygon.bbox();
  EXPECT_EQ(bbox[0][0], -1.0);
  EXPECT_EQ(bbox[0][1], -2.0);
  EXPECT_EQ(bbox[1][0], 4.0);
  EXPECT_EQ(bbox[1][1], 3.0);
}

TEST(GeometryTest, PolygonInvalidVerticesTest) {
  using Polygon = dist2d::PolygonDistance<double>;
  using Vertices = std::vector<Point<double, 2>>;
  EXPECT_THROW(
      Polygon(Vertices{{0.0, 0.0}, {1.0, 0.0}}), std::invalid_argument);
  EXPECT_THROW(
      Polygon(Vertices{{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}}),
      std::invalid_argument);
  EXPECT_THROW(
      Polygon(Vertices(Polygon::max_edges + 1, Point<double, 2>{0.0, 0.0})),
      std::invalid_argument);
  // Two edges that cross
  EXPECT_THROW(
      Polygon(Vertices{{0.0, 0.0}, {2.0, 2.0}, {2.0, 0.0}, {0.0, 1.0}}),
      std::invalid_argument);
  // A vertex on an edge that is not consecutive
  EXPECT_THROW(
      Polygon(Vertices{
          {0.0, 0.0}, {2.0, 0.0}, {2.0, 2.0}, {1.0, 0.0}, {0.0, 2.0}}),
      std::invalid_argument);
  // Collinear edges that do not touch are valid
  EXPECT_NO_THROW(Polygon(Vertices{
      {0.0, 0.0},
      {1.0, 0.0},
      {1.0, 0.2},
      {0.3, 0.2},
      {0.3, 0.4},
      {0.8, 0.4},
      {0.8, 0.6},
      {0.3, 0.6},
      {0.3, 0.8},
      {1.0, 0.8},
      {1.0, 1.0},
      {0.0, 1.0}}));
}

TEST(GeometryTest, PolygonDifferenceDistanceTest) {
  using FloatType = double;
  const dist2d::PolygonDistance<FloatType> polygon(lShapeVertices());
  const dist2d::CircleDistance<FloatType> circle({0.0, 0.0}, 0.1);
  const auto difference_dist = polygon - circle;

  // Inside the polygon, far from the circle
  EXPECT_NEAR(
      computeDistance(Point<FloatType, 2>{0.2, 0.15}, difference_dist).back(),
      -0.15, 1e-14);
  // Inside the circle, so outside the difference
  EXPECT_GT(
      computeDistance(Point<FloatType, 2>{0.01, 0.01}, difference_dist).back(),
      0.0);
}

TEST(GeometryTest, PolygonVulPolyMeshTest) {
  using FloatType = double;
  const dist2d::PolygonDistance<FloatType> polygon(lShapeVertices());
  const auto [mesh, centroids] = vulpoly::mesh(
      polygon, 100, {}, vulpoly::VulPolyParams<FloatType>{.max_iter = 50});

  EXPECT_GT(mesh.numCells(), 90);
  FloatType area = 0.0;
  for (int32_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    const Cell2D<FloatType, int32_t> cell(mesh, cell_id, CellInitMeasure);
    EXPECT_GT(cell.measure(), 0.0);
    area += cell.measure();
  }
  EXPECT_NEAR(area, 0.64, 0.01);
}

}  // namespace geometry
}  // namespace vulpes
