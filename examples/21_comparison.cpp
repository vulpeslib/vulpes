

#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/gnn_agglomeration.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/geometry/metis_agg.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/geometry/mesh_vtk_reader.hpp>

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

  //-------------------------------
  // Mesh creation
  //----------------------------

  using namespace vulpes::geometry;
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  auto dist = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};
  Mesh2D<double, int32_t> mesh = polymesher::mesh(dist, 128, fixed_points);

  std::map<std::string, Mesh2D<double, int32_t>> meshes;

  //-----------------------------
  // KMeans
  //-----------------------------

  size_t n_cells = mesh.numCells();
  std::vector<Cell2D<double>> cell_v;

  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  Eigen::Matrix<double, 2, Eigen::Dynamic> centroid_mat(2, n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    centroid_mat.col(i) = cell_v[i].barycenter();
  }

  ParallelKMeansElkan<double, 2> kmeans(centroid_mat, 32, 10e6, 10e-6, 0);

  kmeans.fit();
  auto kmeans_labels = kmeans.getGlobalLabels();

  std::vector<int32_t> labels_32i(kmeans_labels.size());
  std::transform(
      kmeans_labels.begin(), kmeans_labels.end(), labels_32i.begin(),
      [](size_t elem) { return static_cast<int32_t>(elem); });

  auto kmeans_mesh = mesh.agglomerate(labels_32i);
  meshes["KMeans"] = kmeans_mesh;

    

  VTKExportLabelledMesh<Mesh2D<double, int32_t>, int32_t>(mesh, labels_32i, "kmeans.vtu");

  //------------------
  // SAGEConv
  //-------------------
  std::string models_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";

  GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Base> gnn_agg(
      mesh, models_dir);
  auto gnn_mesh = gnn_agg.bisectNRef(5);

  meshes["GNNAgglomeration"] = gnn_mesh;

  //-----------------
  // Metis
  //---------------------

  auto csr_map = mesh.getDualMap();
  auto parmetis_labels = agglomerateWithParmetis<int32_t>(csr_map, 32);
  VTKExportLabelledMesh<Mesh2D<double, int32_t>, int32_t>(mesh, parmetis_labels, "parmetis.vtu");
  auto parmetis_mesh = mesh.agglomerate(parmetis_labels);

  meshes["Parmetis"] = parmetis_mesh;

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
