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

#include <gtest/gtest.h>

#include <limits>
#include <vector>

#include "vulpes/geometry/distance.hpp"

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

}  // namespace geometry
}  // namespace vulpes
