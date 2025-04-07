// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <vector>

#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

double computePolygonArea3DNewell(
    const Eigen::Matrix<double, 3, Eigen::Dynamic>& polygon) {
  // Check if we have enough points for a polygon
  const int numPoints = polygon.cols();
  if (numPoints < 3) {
    return 0.0;
  }

  // First, find the normal vector of the polygon using Newell's method
  Eigen::Vector3d normal = Eigen::Vector3d::Zero();
  for (int i = 0; i < numPoints; ++i) {
    const Eigen::Vector3d& current = polygon.col(i);
    const Eigen::Vector3d& next = polygon.col((i + 1) % numPoints);

    normal(0) += (current(1) - next(1)) * (current(2) + next(2));
    normal(1) += (current(2) - next(2)) * (current(0) + next(0));
    normal(2) += (current(0) - next(0)) * (current(1) + next(1));
  }

  // Normalize the normal vector
  double normalMagnitude = normal.norm();
  if (normalMagnitude < 1e-10) {
    return 0.0;  // Degenerate polygon
  }
  normal /= normalMagnitude;

  // Find the dominant axis of the normal to project the polygon
  int dominantAxis = 0;
  for (int i = 1; i < 3; ++i) {
    if (std::abs(normal(i)) > std::abs(normal(dominantAxis))) {
      dominantAxis = i;
    }
  }

  // Get the other two axes
  int axis1 = (dominantAxis + 1) % 3;
  int axis2 = (dominantAxis + 2) % 3;

  // Project the polygon onto the plane defined by the two axes
  double area = 0.0;
  for (int i = 0; i < numPoints; ++i) {
    const Eigen::Vector3d& current = polygon.col(i);
    const Eigen::Vector3d& next = polygon.col((i + 1) % numPoints);

    area += current(axis1) * next(axis2) - current(axis2) * next(axis1);
  }

  // Scale by 0.5 and adjust sign based on normal direction
  area = 0.5 * std::abs(area);

  // Correct for the projection by dividing by the cosine of the angle between
  // the normal and the axis perpendicular to the projection plane
  return area / std::abs(normal(dominantAxis));
}

int main() {
  using namespace vulpes::geometry;
  {
    const auto distanceR =
        dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
    const auto distanceC = dist3d::SphereDistance<double>({2., 2., 2.}, 0.8);
    const auto distanceFunction = distanceR - distanceC;

    const std::vector<Point<double, 3>> fixed_pts = {};
    const Mesh3D<double, int32_t> mesh =
        polymesher::mesh(distanceFunction, 200, fixed_pts);

    MeshDataAttachement<double, int32_t> data;
    for (const auto& pt : mesh.getVertexes()) {
      data.vertex_data["field"].push_back(pt[0] + pt[1] + pt[2]);
    }
    for (int i = 0; i < mesh.numCells(); ++i) {
      data.cell_data["id"].push_back(i);
    }

    {
      MeshExporter exporter(mesh);
      exporter.setData(data);
      exporter.save("voro3d.vtu");
    }
    {
      MeshExporter exporter(mesh, 1);
      exporter.save("voro3d_1.vtu");
    }
  }
  {
    const auto mesh = polymesher::buildOctahedronTessellation<double,
    int32_t>(
        {0., 0., 0.}, {1., 1., 1.}, {10, 10, 10});
    MeshExporter exporter(mesh);
    exporter.save("octa3d.vtu");
  }
  {
    const auto mesh_2d = polymesher::buildHexagonTessellation<double,
    int32_t>(
        {0., 0.}, {1., 1.}, {10, 10});
    const auto mesh = Mesh3D<double, int32_t>::extrude(mesh_2d, {0, 1.}, 3);

    for (const auto& pt : mesh.getVertexes()) {
      std::cout << pt.transpose() << std::endl;
    }
    std::cout << mesh.getCellToVtxMap() << std::endl;
    for (const auto& e : mesh.getFacetToCellMap()) {
      std::cout << e[0] << " " << e[1] << std::endl;
    }
    std::cout << mesh.getCellToFacetMap() << std::endl;
    std::cout << mesh.getFacetToVtxMap() << std::endl;

    MeshExporter exporter(mesh);
    exporter.save("hexa3d.vtu", VtuOptions{.data_mode = Ascii});
  }
  return 0;
}
