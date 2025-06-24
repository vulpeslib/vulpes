
#include <iostream>

#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/gnn_agglomeration.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

int main(int argc, char* argv[]) {
  using namespace vulpes::geometry;
  // Mesh generation
  auto dist_rect = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
  auto dist = dist_rect;

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};

  Mesh2D<double, int32_t> mesh = polymesher::mesh(dist, 100, fixed_points);

  // Creation of the GNNagglomerate object
  std::string models_dir =  "/workspaces/vulpes/vulpes/geometry/gnn_models/";
  GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Base> gnn_agg(mesh, models_dir);

  auto agg_mesh = gnn_agg.bisectNRef(2);

  //Save agglomerated mesh
  MeshExporter exporter(agg_mesh);
  exporter.save("gnn_agglomerated.vtu");

  return 0;
}
