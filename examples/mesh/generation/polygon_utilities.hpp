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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Polygons read from GeoJSON files and meshed with VulPoly, shared by the mesh
// generation example and the wave example.

#ifndef VULPES_EXAMPLES_MESH_GENERATION_POLYGON_UTILITIES_HPP_
#define VULPES_EXAMPLES_MESH_GENERATION_POLYGON_UTILITIES_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "vulpes/geometry/distance.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesher.hpp"

namespace polygon_utilities {

using real_t = double;
using index_t = int32_t;
using Point2 = vulpes::geometry::Point<real_t, 2>;
using Mesh2D = vulpes::geometry::Mesh2D<real_t, index_t>;

/**
 * @brief Read the outer ring of the first feature of a GeoJSON file, without
 * the closing vertex. Coordinates in EPSG:4326 (degrees) are converted to local
 * coordinates in metres, centred on the mean of the vertices.
 */
inline std::vector<Point2> readGeoJson(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("unable to open GeoJSON file: " + path);
  }

  std::vector<Point2> vertices;
  bool is_epsg4326 = false;
  try {
    const auto document = nlohmann::json::parse(file);
    const auto crs_name = document.value("crs", nlohmann::json::object())
                              .value("properties", nlohmann::json::object())
                              .value("name", "");
    is_epsg4326 = crs_name.find("4326") != std::string::npos;

    const auto& geometry = document.at("features").at(0).at("geometry");
    if (geometry.at("type") != "Polygon") {
      throw std::runtime_error(
          "only Polygon geometries are supported: " + path);
    }
    for (const auto& coordinate : geometry.at("coordinates").at(0)) {
      vertices.push_back(
          {coordinate.at(0).get<real_t>(), coordinate.at(1).get<real_t>()});
    }
  } catch (const nlohmann::json::exception& error) {
    throw std::runtime_error(
        "invalid GeoJSON file '" + path + "': " + error.what());
  }

  // GeoJSON repeats the first coordinate at the end of a ring.
  if (vertices.size() > 1 && vertices.front() == vertices.back()) {
    vertices.pop_back();
  }

  if (is_epsg4326) {
    Point2 reference = Point2::Zero();
    for (const auto& vertex : vertices) {
      reference += vertex;
    }
    reference /= vertices.size();
    const real_t metres_per_degree_latitude = 110540.0;
    const real_t metres_per_degree_longitude =
        111320.0 * std::cos(reference[1] * M_PI / 180.0);
    for (auto& vertex : vertices) {
      vertex = {
          (vertex[0] - reference[0]) * metres_per_degree_longitude,
          (vertex[1] - reference[1]) * metres_per_degree_latitude};
    }
  }
  return vertices;
}

/// Keep one vertex out of `stride` and the last one.
inline std::vector<Point2> sampleVertices(
    const std::vector<Point2>& vertices, std::size_t stride) {
  std::vector<Point2> sampled;
  for (std::size_t i = 0; i < vertices.size(); i += stride) {
    sampled.push_back(vertices[i]);
  }
  if (sampled.back() != vertices.back()) {
    sampled.push_back(vertices.back());
  }
  return sampled;
}

/// Translate the vertices so that the lower corner of their bounding box is the
/// origin.
inline void translateToOrigin(std::vector<Point2>& vertices) {
  Point2 lower = vertices.front();
  for (const auto& vertex : vertices) {
    lower = lower.cwiseMin(vertex);
  }
  for (auto& vertex : vertices) {
    vertex -= lower;
  }
}

/// Area enclosed by the vertices, in either orientation.
inline real_t polygonArea(const std::vector<Point2>& vertices) {
  real_t area = 0.0;
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const auto& start = vertices[i];
    const auto& end = vertices[(i + 1) % vertices.size()];
    area += start[0] * end[1] - end[0] * start[1];
  }
  return 0.5 * std::abs(area);
}

/// True if two edges of the polygon cross: PolygonDistance needs a polygon
/// without self-intersections, which sampling a detailed boundary can produce.
inline bool selfIntersects(const std::vector<Point2>& vertices) {
  const auto orientation = [](const Point2& a, const Point2& b,
                              const Point2& c) {
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  };
  const std::size_t n = vertices.size();
  for (std::size_t i = 0; i < n; ++i) {
    const auto& a = vertices[i];
    const auto& b = vertices[(i + 1) % n];
    for (std::size_t j = i + 2; j < n; ++j) {
      // the first and the last edges share a vertex
      if (i == 0 && j == n - 1) {
        continue;
      }
      const auto& c = vertices[j];
      const auto& d = vertices[(j + 1) % n];
      if (orientation(a, b, c) * orientation(a, b, d) < 0.0 &&
          orientation(c, d, a) * orientation(c, d, b) < 0.0) {
        return true;
      }
    }
  }
  return false;
}

/**
 * @brief Mesh a polygon with VulPoly.
 *
 * Moving the vertices onto the boundary can leave very short boundary edges, so
 * the edges shorter than 2% of the average cell size are collapsed.
 *
 * @param vertices The vertices of the polygon.
 * @param n_seeds The number of Voronoi seeds, about the number of cells.
 * @param max_iter The maximum number of VulPoly iterations.
 */
inline Mesh2D meshPolygon(
    const std::vector<Point2>& vertices,
    std::size_t n_seeds,
    std::size_t max_iter) {
  if (selfIntersects(vertices)) {
    throw std::runtime_error(
        "the polygon intersects itself: if its vertices were sampled, change "
        "the stride");
  }
  const vulpes::geometry::dist2d::PolygonDistance<real_t> polygon(vertices);
  const auto [mesh, centroids] = vulpes::geometry::vulpoly::mesh(
      polygon, n_seeds, {},
      vulpes::geometry::vulpoly::VulPolyParams<real_t>{.max_iter = max_iter});
  const real_t cell_size = std::sqrt(polygonArea(vertices) / mesh.numCells());
  const real_t tolerance = 0.02 * cell_size;
  // Two passes: a pass skips the edges next to one it has just collapsed.
  return vulpes::geometry::mesh2d::collapseEdges(
      vulpes::geometry::mesh2d::collapseEdges(mesh, tolerance), tolerance);
}

}  // namespace polygon_utilities

#endif  // VULPES_EXAMPLES_MESH_GENERATION_POLYGON_UTILITIES_HPP_
