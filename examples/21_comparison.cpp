

#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/gnn_agglomeration.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesh_vtk_reader.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/geometry/metis_agg.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>

int main(int argc, char* argv[]) {
  /*
  Confronto a tre:
  -Metis
  -KMeans
  -SAGEBase

    Con metis e kmeans possiamo scegliere il numero finale di celle
    Con sage base è necessario scegliere il numero di bisezioni

    N_celle iniziali 1024
    N_celle finali 256
    (8 bisezioni)

  Mesh -> Voronoi

  */

  //-----------------
  // Options
  //-------------

  constexpr int32_t n_initial_cells = 2048;
  constexpr int32_t n_target_agg_cell = 1024;

  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh creation
  //----------------------------

  vulpes::mpi::MpiHandle::init(&argc, &argv);
  auto dist = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};
  Mesh2D<double, int32_t> mesh =
      polymesher::mesh(dist, n_initial_cells, fixed_points);

  std::map<std::string, Mesh2D<double, int32_t>> meshes;

  //-----------------------------
  // KMeans
  //-----------------------------

  auto [k_mesh, k_labels] = agglomerateWithKMeans(mesh, n_target_agg_cell);
  VTKExportLabelledMesh<Mesh2D<double, int32_t>, int32_t>(
      mesh, k_labels, "kmeans_comp.vtu");
  MeshExporter k_exp(k_mesh);
  k_exp.save("kmeans_agg.vtu");
  
  meshes["KMeans"] = k_mesh;

  //------------------
  // SAGEConv
  //-------------------
  std::string models_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";

  GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Base> gnn_agg(
      mesh, models_dir);
  auto gnn_mesh = gnn_agg.bisectNRef(5);

  MeshExporter g_exp(gnn_mesh);
  g_exp.save("gnn_agg.vtu");
  meshes["GNNAgglomeration"] = gnn_mesh;

  //-----------------
  // Metis
  //---------------------

  auto [p_mesh, p_labels] = agglomerateWithParmetis(mesh, n_target_agg_cell);
  VTKExportLabelledMesh<Mesh2D<double, int32_t>, int32_t>(
      mesh, p_labels, "parmetis_comp.vtu");

  MeshExporter p_exp(p_mesh);
  p_exp.save("part_agg.vtu");
  meshes["Parmetis"] = p_mesh;

  //------------------
  // Save result to a csv
  //---------------------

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
