
#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>

int main(int argc, char* argv[]) {
  //-----------------
  // Options
  //-------------

  vulpes::mpi::MpiHandle::init(&argc, &argv);

  constexpr int32_t n_initial_cells = 100;
  constexpr int32_t n_target_agg_cell = 256;

  using namespace vulpes::geometry;
  std::map<std::string, Mesh2D<double, int32_t>> meshes;
  //-------------------------------
  // Mesh creation
  //----------------------------

  auto dist = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};
  Mesh2D<double, int32_t> mesh =
      polymesher::mesh(dist, n_initial_cells, fixed_points);

  //-----------------------------
  // KMeans
  //-----------------------------

  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Parallel);
  auto k_mesh = kmeans.agglomerate(mesh, MethodType::MultFactor, 0.9);

  MeshExporter k_exp(k_mesh);
  k_exp.save("kmeans_agg.vtu");

  meshes["Kmeans"] = k_mesh;

  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans_direct(
      KMeansAlgType::Parallel);
  auto k_mesh_direct =
      kmeans_direct.agglomerate(mesh, MethodType::DirectKWay, 16);

  MeshExporter k_exp_direct(k_mesh_direct);
  k_exp_direct.save("kmeans_direct_agg.vtu");
  meshes["Kmeans_direct"] = k_mesh_direct;
  //--------------------------
  // GNNAgglomeration
  //-------------------------

  std::string models_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";

  GNNAgglomeration<Mesh2D<double, int32_t>> gnn_agg(models_dir, SAGEType::Base);
  auto gnn_mesh = gnn_agg.agglomerate(mesh, MethodType::BisectNRef, 4);

  MeshExporter g_exp(gnn_mesh);
  g_exp.save("gnn_agg.vtu");
  meshes["Gnn"] = gnn_mesh;

  std::string filename = "comparison.csv";
  std::ofstream file(filename, std::ostream::app);

  file << "CircleRatio,AreaToPerimeterRatio,UniformityFactor,"
          "VolumeDifference,Model"
       << std::endl;

  for (auto& [key, value] : meshes) {
    MeshMetrics mesh_metrics(value);
    auto metrics = mesh_metrics.getMetrics();

    for (int32_t i = 0; i < metrics[0].size(); i++) {
      file << metrics[0][i] << ',' << metrics[1][i] << ',' << metrics[2][i]
           << ',' << metrics[3][i] << ',' << key << std::endl;
    }
  }

  return 0;
}
