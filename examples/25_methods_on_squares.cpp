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
  std::string mesh_name =
      "/workspaces/vulpes/vulpes/geometry/meshes_examples/Squares128.vtu";
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(mesh_name);

  //------------------
  // KMeans
  //----------------------------

  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans;
  auto kmeans_mesh = kmeans.agglomerate(mesh, MethodType::BisectNRef, N_bisect);
  MeshExporter k_exp(kmeans_mesh);
  k_exp.save("KMeansSquares.vtu");

  //-------------------
  // GNN
  //---------------------
  std::string model_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";
  GNNAgglomeration<Mesh2D<double, int32_t>> gnn(model_dir, SAGEType::Base);
  auto gnn_mesh = gnn.agglomerate(mesh, MethodType::BisectNRef, N_bisect);
  MeshExporter g_exp(gnn_mesh);
  g_exp.save("GNNSquares.vtu");

  //--------
  // Parmetis
  //------------------
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis;
  auto parmetis_mesh =
      parmetis.agglomerate(mesh, MethodType::DirectKWay, N_parts);
  MeshExporter p_exp(parmetis_mesh);
  p_exp.save("ParmetisSquares.vtu");

  return 0;
}
