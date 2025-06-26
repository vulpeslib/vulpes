#include <iostream>
#include <fstream>

#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes::geometry;

  auto dist_rect = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
  auto dist = dist_rect;

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};

  Mesh2D<double, int32_t> mesh = polymesher::mesh(dist, 50, fixed_points);

  MeshMetrics mesh_metrics(mesh);

  auto metrics = mesh_metrics.getMetrics();

  std::string filename = "metrics.csv";
  std::ofstream file(filename, std::ostream::app);

  file << "CircleRatio,AreaToPerimeterRatio,UniformityFactor,"
          "VolumeDifference"
       << std::endl;
  for (int32_t i = 0; i < metrics[0].size(); i++) {
    file << metrics[0][i] << ',' << metrics[1][i] << ',' << metrics[2][i] << ','
         << metrics[3][i] << std::endl;
  }

  return 0;
}
