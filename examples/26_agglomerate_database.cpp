#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>

int main() {
  /*
      initial grid 16*16
      final target number of grups 4*4
  */

  int32_t N_parts = 16;
  int32_t N_bisect = 4;
  using namespace vulpes::geometry;
  vulpes::mpi::MpiHandle::init();
  //--------
  // Mesh reading
  //------------

  std::vector<int32_t> n_list = {8, 16, 32, 64, 128, 256};
  std::vector<Mesh2D<double, int32_t>> meshes;

  for (auto n : n_list) {
    std::string mesh_name =
        "/workspaces/vulpes/vulpes/geometry/meshes_examples/Squares" +
        std::to_string(n) + ".vtu";

    meshes.push_back(mesh2d::read<double, int32_t>(mesh_name));
  }
  //------------------
  // KMeans
  //----------------------------

  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans;
  auto kmeans_meshes =
      kmeans.agglomerateDataSet(meshes, MethodType::BisectNRef, N_bisect);

  int32_t i = 0;
  for (const auto& mesh : kmeans_meshes) {
    MeshExporter k_exp(mesh);
    std::string name = "KMeansSquares" + std::to_string(n_list[i++]) + ".vtu";
    k_exp.save(name);
  }

  return 0;
}