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

#include "vulpes/geometry/distance.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, RectangleBasicDistanceTest) {
  using FloatType = float;
  const Point<FloatType, 2> corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(corner_a, corner_b);

  const Point<FloatType, 2> test_point = {3.0f, 3.0f};
  const auto distances = computeDistance(test_point, rectangle);

  EXPECT_EQ(distances[0], -3.0f);
  EXPECT_EQ(distances[1], -2.0f);
  EXPECT_EQ(distances[2], -3.0f);
  EXPECT_EQ(distances[3], -2.0f);
  EXPECT_EQ(distances[4], -2.0f);

  const std::vector<Point<FloatType, 2>> test_points = {
      {-1.f, -.5f}, {0.3f, 0.7f}, {4.9f, 4.4f}, {4.9f, .01f},
      {6.0f, 7.0f}, {2.0f, 10.f}, {20.f, 1.0f},
  };
  const std::vector<FloatType> test_distances = {1.f, -0.3f, -0.1f, -0.01f,
                                                 2.f, 5.f,   15.f};

  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(computeDistance(test_points[i], rectangle).back(),
                test_distances[i],
                2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(GeometryTest, RectangleBoundingBoxTest) {
  using FloatType = float;
  const Point<FloatType, 2> corner_a = {1.0f, 1.0f};
  const Point<FloatType, 2> corner_b = {4.0f, 3.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(corner_a, corner_b);

  const auto bbox = rectangle.bbox();

  EXPECT_EQ(bbox[0][0], 1.0f);
  EXPECT_EQ(bbox[0][1], 1.0f);
  EXPECT_EQ(bbox[1][0], 4.0f);
  EXPECT_EQ(bbox[1][1], 3.0f);
}

TEST(GeometryTest, CircleBasicDistanceTest) {
  using FloatType = float;
  const Point<FloatType, 2> center = {0.0f, 0.0f};
  const FloatType radius = 5.0f;
  const dist2d::CircleDistance<FloatType> circle(center, radius);

  const Point<FloatType, 2> test_point = {3.0f, 4.0f};
  const std::array<FloatType, 2> distances =
      computeDistance(test_point, circle);

  EXPECT_FLOAT_EQ(distances[0], 0.0f);
  EXPECT_FLOAT_EQ(distances[1], 0.0f);

  const std::vector<Point<FloatType, 2>> test_points = {
      {-1.f, -.5f}, {0.3f, 0.7f}, {4.9f, 4.4f}, {4.9f, .01f},
      {6.0f, 7.0f}, {2.0f, 10.f}, {20.f, 1.0f}, {-5.5f, -6.f}};
  const std::vector<FloatType> test_distances = {
      -3.88196611f, -4.23842287f, 1.58559036f, -0.0999898911f,
      4.21954441f,  5.19803905f,  15.0249844f, 3.13941002f,
  };

  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(computeDistance(test_points[i], circle).back(),
                test_distances[i],
                2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(GeometryTest, CircleBoundingBoxTest) {
  using FloatType = float;
  const Point<FloatType, 2> center = {0.0f, 1.0f};
  const FloatType radius = 5.0f;
  const dist2d::CircleDistance<FloatType> circle(center, radius);

  const auto bbox = circle.bbox();

  EXPECT_EQ(bbox[0][0], -5.0f);
  EXPECT_EQ(bbox[0][1], -4.0f);
  EXPECT_EQ(bbox[1][0], 5.0f);
  EXPECT_EQ(bbox[1][1], 6.0f);
}

TEST(GeometryTest, HexahedronBasicDistanceTest) {
  using FloatType = float;
  const Point<FloatType, 3> corner_a = {0.0f, 0.0f, 0.0f};
  const Point<FloatType, 3> corner_b = {5.0f, 5.0f, 5.0f};
  const dist3d::HexahedronDistance<FloatType> hexahedron(corner_a, corner_b);

  const Point<FloatType, 3> test_point = {3.0f, 3.0f, 3.0f};
  const std::array<FloatType, 7> distances =
      computeDistance(test_point, hexahedron);

  EXPECT_EQ(distances[0], -3.0f);
  EXPECT_EQ(distances[1], -2.0f);
  EXPECT_EQ(distances[2], -3.0f);
  EXPECT_EQ(distances[3], -2.0f);
  EXPECT_EQ(distances[4], -3.0f);
  EXPECT_EQ(distances[5], -2.0f);
  EXPECT_EQ(distances[6], -2.0f);

  const std::vector<Point<FloatType, 3>> test_points = {
      {-1.f, -.5f, -1.f}, {0.3f, 0.7f, 0.1f}, {4.9f, 4.4f, 5.1f},
      {4.9f, .01f, 0.1f}, {6.0f, 7.0f, 8.0f}, {2.0f, 10.f, 1.f},
      {20.f, 1.0f, 4.f},  {-5.5f, -6.f, 3.f}};
  const std::vector<FloatType> test_distances = {1.f, -0.1f, 0.1f, -0.01f,
                                                 3.f, 5.f,   15.f, 6.f};
  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(computeDistance(test_points[i], hexahedron).back(),
                test_distances[i],
                2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(HexahedronDistanceTest, HexahedronBoundingBoxTest) {
  using FloatType = float;
  const Point<FloatType, 3> corner_a = {0.0f, 0.0f, 0.0f};
  const Point<FloatType, 3> corner_b = {5.0f, 5.0f, 5.0f};
  const dist3d::HexahedronDistance<FloatType> hexahedron(corner_a, corner_b);

  const auto bbox = hexahedron.bbox();

  EXPECT_EQ(bbox[0][0], 0.0f);
  EXPECT_EQ(bbox[0][1], 0.0f);
  EXPECT_EQ(bbox[0][2], 0.0f);
  EXPECT_EQ(bbox[1][0], 5.0f);
  EXPECT_EQ(bbox[1][1], 5.0f);
  EXPECT_EQ(bbox[1][2], 5.0f);
}

TEST(GeometryTest, SphereBasicDistanceTest) {
  using FloatType = float;
  const Point<FloatType, 3> center = {0.0f, 0.0f, 0.0f};
  const FloatType radius = 5.0f;
  const dist3d::SphereDistance<FloatType> sphere(center, radius);

  const Point<FloatType, 3> test_point = {3.0f, 4.0f, 0.0f};
  const std::array<FloatType, 2> distances =
      computeDistance(test_point, sphere);

  EXPECT_FLOAT_EQ(distances[0], 0.0f);
  EXPECT_FLOAT_EQ(distances[1], 0.0f);

  const std::vector<Point<FloatType, 3>> test_points = {
      {-1.f, -.5f, -1.f}, {0.3f, 0.7f, 0.1f}, {4.9f, 4.4f, 5.1f},
      {4.9f, .01f, 0.1f}, {6.0f, 7.0f, 8.0f}, {2.0f, 10.f, 1.f},
      {20.f, 1.0f, 4.f},  {-5.5f, -6.f, 3.f}};
  const std::vector<FloatType> test_distances = {
      -3.5f,       -4.23188543f, 3.32946587f, -0.0989694595f,
      7.20655537f, 5.2469511f,   15.420578f,  3.67467594f};
  for (size_t i = 0; i < test_points.size(); ++i) {
    EXPECT_NEAR(computeDistance(test_points[i], sphere).back(),
                test_distances[i],
                2 * std::numeric_limits<FloatType>::epsilon());
  }
}

TEST(GeometryTest, SphereBoundingBoxTest) {
  using FloatType = float;
  const Point<FloatType, 3> center = {0.0f, 1.0f, 2.0f};
  const FloatType radius = 5.0f;
  const dist3d::SphereDistance<FloatType> sphere(center, radius);

  const auto bbox = sphere.bbox();

  EXPECT_EQ(bbox[0][0], -5.0f);
  EXPECT_EQ(bbox[0][1], -4.0f);
  EXPECT_EQ(bbox[0][2], -3.0f);
  EXPECT_EQ(bbox[1][0], 5.0f);
  EXPECT_EQ(bbox[1][1], 6.0f);
  EXPECT_EQ(bbox[1][2], 7.0f);
}

TEST(GeometryTest, UnionBasicUnionTest) {
  using FloatType = float;
  const Point<FloatType, 2> rect_corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> rect_corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(rect_corner_a,
                                                       rect_corner_b);

  const Point<FloatType, 2> circle_center = {5.0f, 5.0f};
  const FloatType radius = 3.0f;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  const auto union_dist = rectangle | circle;
  {
    Point<FloatType, 2> test_point = {2.0f, 2.0f};
    auto distances = computeDistance(test_point, union_dist);
    EXPECT_EQ(distances.back(), -2.0f);
  }

  {
    Point<FloatType, 2> test_point = {6.0f, 6.0f};
    auto distances = computeDistance(test_point, union_dist);
    EXPECT_FLOAT_EQ(distances.back(), -(3.0f - std::sqrt(2.f)));
  }
}

TEST(GeometryTest, UnionBoundingBoxTest) {
  using FloatType = float;
  const Point<FloatType, 2> rect_corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> rect_corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(rect_corner_a,
                                                       rect_corner_b);

  const Point<FloatType, 2> circle_center = {10.0f, 10.0f};
  const FloatType radius = 5.0f;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  const auto union_dist = rectangle | circle;
  const auto bbox = union_dist.bbox();

  EXPECT_EQ(bbox[0][0], 0.0f);
  EXPECT_EQ(bbox[0][1], 0.0f);
  EXPECT_EQ(bbox[1][0], 15.0f);
  EXPECT_EQ(bbox[1][1], 15.0f);
}

TEST(GeometryTest, IntersectionBasicIntersectionTest) {
  using FloatType = float;

  // Define a rectangle
  const Point<FloatType, 2> rect_corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> rect_corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(rect_corner_a,
                                                       rect_corner_b);

  // Define a circle overlapping with the rectangle
  const Point<FloatType, 2> circle_center = {3.0f, 3.0f};
  const FloatType radius = 2.0f;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Intersection of the rectangle and circle
  const auto intersection_dist = rectangle & circle;

  // Test point inside both the circle and rectangle
  Point<FloatType, 2> test_point = {3.0f, 3.0f};
  const auto distances = computeDistance(test_point, intersection_dist);

  // Distance should reflect being inside both objects
  EXPECT_EQ(distances.back(), -2.0f);  // Minimum distance of both shapes
}

TEST(GeometryTest, IntersectionBoundingBoxTest) {
  using FloatType = float;

  // Define rectangle and circle with overlap
  const Point<FloatType, 2> rect_corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> rect_corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(rect_corner_a,
                                                       rect_corner_b);

  const Point<FloatType, 2> circle_center = {3.0f, 3.0f};
  const FloatType radius = 2.0f;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Intersection of both shapes
  const auto intersection_dist = rectangle & circle;

  // Bounding box should reflect the intersection area
  const auto bbox = intersection_dist.bbox();

  EXPECT_EQ(bbox[0][0], 1.0f);
  EXPECT_EQ(bbox[0][1], 1.0f);
  EXPECT_EQ(bbox[1][0], 5.0f);
  EXPECT_EQ(bbox[1][1], 5.0f);
}

TEST(GeometryTest, DifferenceBasicDifferenceTest) {
  using FloatType = float;

  // Define a rectangle
  const Point<FloatType, 2> rect_corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> rect_corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(rect_corner_a,
                                                       rect_corner_b);

  // Define a circle that is subtracted from the rectangle
  const Point<FloatType, 2> circle_center = {5.0f, 5.0f};
  const FloatType radius = 2.0f;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Difference between rectangle and circle
  const auto difference_dist = rectangle - circle;

  {
    // Test point inside the rectangle but outside the circle
    const Point<FloatType, 2> test_point = {1.0f, 1.0f};
    const auto distances = computeDistance(test_point, difference_dist);

    // The point is in the rectangle but outside the circle, so it should return
    // negative distance
    EXPECT_EQ(distances.back(), -1.0f);
  }

  {
    // Test point inside the subtracted circle (should be outside the resulting
    // shape)
    const Point<FloatType, 2> test_point_in_circle = {3.0f, 3.0f};
    const auto distances =
        computeDistance(test_point_in_circle, difference_dist);

    // Point is inside the subtracted region, so positive distance should be
    // returned
    EXPECT_FLOAT_EQ(distances.back(), 2.f * (1.f - std::sqrt(2.f)));
  }
}

TEST(GeometryTest, DifferenceBoundingBoxTest) {
  using FloatType = float;

  // Define rectangle and circle
  const Point<FloatType, 2> rect_corner_a = {0.0f, 0.0f};
  const Point<FloatType, 2> rect_corner_b = {5.0f, 5.0f};
  const dist2d::RectangleDistance<FloatType> rectangle(rect_corner_a,
                                                       rect_corner_b);

  const Point<FloatType, 2> circle_center = {3.0f, 3.0f};
  const FloatType radius = 2.0f;
  const dist2d::CircleDistance<FloatType> circle(circle_center, radius);

  // Difference of rectangle and circle
  const auto difference_dist = rectangle - circle;

  // Bounding box should be same as the rectangle since we're subtracting from
  // it
  const auto bbox = difference_dist.bbox();

  EXPECT_EQ(bbox[0][0], 0.0f);
  EXPECT_EQ(bbox[0][1], 0.0f);
  EXPECT_EQ(bbox[1][0], 5.0f);
  EXPECT_EQ(bbox[1][1], 5.0f);
}

}  // namespace geometry
}  // namespace vulpes