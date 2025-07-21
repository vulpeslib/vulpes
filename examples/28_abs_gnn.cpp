
#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);

  constexpr int32_t n_initial_cells = 256;
  constexpr int32_t n_target_agg_cell = 64;
  std::string model_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";

  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh creation/loading
  //----------------------------

  auto dist = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};
  Mesh2D<double, int32_t> mesh_p =
      polymesher::mesh(dist, n_initial_cells, fixed_points);

  std::string mesh_name =
      "/workspaces/vulpes/vulpes/geometry/mesh_examples/inclusions_4.vtk";
  Mesh2D<double, int32_t> mesh_incl = mesh2d::read<double, int32_t>(mesh_name);

  MeshMetrics<Mesh2D<double, int32_t>> metrics(mesh_incl);

  //---------------
  // Test gnn on mesh from polymeshed
  //--------------------------
  /*

  I think this works pretty well!
  
  GNNAgglomeration<Mesh2D<double, int32_t>> gnn_agg(model_dir, SAGEType::Base);
  auto base_agg_mesh = gnn_agg.agglomerate(
      mesh_p, MethodType::BisectNRef,
      static_cast<int32_t>(std::floor(std::log2(n_target_agg_cell))));

  MeshExporter<Mesh2D<double, int32_t>> exp_p(base_agg_mesh);
  exp_p.save("GNNBasePolymesher.vtu");
  */
  //-----------------------
  // Test heterogeneous gnn
  //----------------------------
  GNNAgglomeration<Mesh2D<double, int32_t>> gnn_agg_het(
      model_dir, SAGEType::Heterogeneous);
  auto het_agg_mesh =
      gnn_agg_het.agglomerate(mesh_incl, MethodType::BisectNRef, 5);

  MeshExporter<Mesh2D<double, int32_t>> exp_inc(het_agg_mesh);
  exp_inc.save("GNNHeteroInclusions.vtu");

  return 0;
}
