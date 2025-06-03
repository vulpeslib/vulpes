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

int main() {
  using namespace vulpes::geometry;

  {
    const auto distanceRectangle =
        dist2d::RectangleDistance<double>({0., 0.}, {1., 1.});
    const auto distanceCircle1 = dist2d::CircleDistance<double>({0, 0}, 0.2);
    const auto distanceCircle2 = dist2d::CircleDistance<double>({1, 1}, 0.2);

    const auto distanceFunction1 =
        (distanceRectangle - distanceCircle1) - distanceCircle2;
    const auto distanceFunction2 = distanceRectangle & distanceCircle1;
    const auto distanceFunction3 = distanceRectangle & distanceCircle2;

    const auto [mesh1, centroid1] =
        polymesher::mesh(distanceFunction1, 1000, {});
    const auto [mesh2, centroid2] =
        polymesher::mesh(distanceFunction2, 300, {});
    const auto [mesh3, centroid3] =
        polymesher::mesh(distanceFunction3, 300, {});

    {
      MeshExporter exporter(mesh1);
      exporter.save("mesh1.vtu");
    }
    {
      MeshExporter exporter(mesh2);
      exporter.save("mesh2.vtu");
    }
    {
      MeshExporter exporter(mesh3);
      exporter.save("mesh3.vtu");
    }

    std::vector<Point<double, 2>> centroids;
    for (const auto& pt : centroid1) {
      if (computeDistance(pt, distanceFunction1).back() < 0.0) {
        centroids.push_back(pt);
      }
    }
    for (const auto& pt : centroid2) {
      if (computeDistance(pt, distanceFunction2).back() < 0.0) {
        centroids.push_back(pt);
      }
    }
    for (const auto& pt : centroid3) {
      if (computeDistance(pt, distanceFunction3).back() < 0.0) {
        centroids.push_back(pt);
      }
    }

    auto mesh4 = polymesher::mesh(
        centroids, distanceRectangle, {},
        polymesher::PolyMesherParams<double>{
            .max_iter = 1, .clip_to_bnd = false});

    {
      MeshExporter exporter(mesh4);
      exporter.save("mesh4.vtu");
    }

    {
      Point<double, 2> C(0.0, 0.0);
      double r = 0.191;
      for (auto& vtx : mesh4.getVertexes()) {
        const auto d = (vtx - C).norm();
        if (d > .186 && d < .196) {
          const auto v = vtx - C;
          const double distance = v.norm();
          const auto v_normalized = v / distance;
          vtx = C + r * v_normalized;
        }
      }
    }
    {
      Point<double, 2> C(1.0, 1.0);
      double r = 0.193;
      for (auto& vtx : mesh4.getVertexes()) {
        const auto d = (vtx - C).norm();
        if (d > .185 && d < .198) {
          const auto v = vtx - C;
          const double distance = v.norm();
          const auto v_normalized = v / distance;
          vtx = C + r * v_normalized;
        }
      }
    }

    {
      MeshExporter exporter(mesh4);
      MeshExporterSubmesh sub_exporter(mesh4, 10);
      exporter.save("mesh4_v2.vtu");
      sub_exporter.setData({});
      sub_exporter.save("sub_mesh4_v2.vtu");
    }
  }

  return 0;

  ////////////////////////////////////////////////////////////////////////////

  {
    const auto distanceRectangle =
        dist2d::RectangleDistance<double>({1., 1.}, {3., 2.});
    const auto distanceCircle = dist2d::CircleDistance<double>({3, 2}, 0.5);
    const auto distanceFunction = distanceRectangle | distanceCircle;

    const std::vector<Point<double, 2>> fixed_pts = {
        {2.5, 2.0}, {3.0, 1.5}, {1, 1}, {1, 2}, {3, 1},
    };

    const auto [mesh, centroid] =
        polymesher::mesh(distanceFunction, 100, fixed_pts);

    {
      MeshExporter exporter(mesh);
      decltype(exporter)::MeshDataAttachement data;
      for (const auto& pt : mesh.getVertexes()) {
        data.vertex_data["field"].push_back(pt[0] + pt[1]);
      }
      for (int i = 0; i < mesh.numCells(); ++i) {
        data.cell_data["id"].push_back(i % 4);
      }
      exporter.setData(data);
      exporter.save("voro2d.vtu");
    }
    {
      MeshExporterSubmesh exporter(mesh, 1);
      exporter.save("voro2d_1.vtu");
    }
    {
      MeshExporterSubmesh exporter(mesh, 10);
      exporter.save("voro2d_10.vtu");
    }
  }

  ////////////////////////////////////////////////////////////////////////////

  {
    const auto mesh = polymesher::buildHexagonTessellation<double, int32_t>(
        {0., 0.}, {1., 1.}, {10, 10});
    MeshExporter exporter(mesh);
    exporter.save("hexa2d.vtu");
  }

  return 0;
}
