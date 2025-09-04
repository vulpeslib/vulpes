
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
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  //-----------------
  // Options
  //-------------
  const int32_t n_initial_cells = std::stoi(argv[1]);
  const int32_t n_target_agg_cell = std::stoi(argv[2]);

  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh creation
  //----------------------------
  auto dist = dist2d::RectangleDistance<double>({-1.0, -1.0}, {1.0, 1.0});

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
  Mesh2D<double, int32_t> mesh =
      polymesher::mesh(dist, n_initial_cells, fixed_points);

  MeshExporter exp(mesh);
  exp.save("KMeansOriginal.vtu");

  //----------------------
  // Mult fact
  //----------------
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Base);

  auto k_mesh_mult = kmeans.agglomerate(
      mesh, MethodType::MultFactor,
      std::sqrt(4. / (std::numbers::pi * n_target_agg_cell)));

  MeshExporter k_exp_mult(k_mesh_mult);
  k_exp_mult.save("KMeansMultFact.vtu");

  //----------------------
  // Direct K ways
  //----------------
  auto k_mesh_direct =
      kmeans.agglomerate(mesh, MethodType::DirectKWay, n_target_agg_cell);

  MeshExporter k_exp_direct(k_mesh_direct);
  k_exp_direct.save("KMeansDirectKWay.vtu");

  //----------------------
  // Bisect
  //----------------
  auto k_mesh_bisect = kmeans.agglomerate(
      mesh, MethodType::BisectNRef,
      static_cast<int32_t>(std::floor(std::log2(n_target_agg_cell))));

  MeshExporter k_exp_bisect(k_mesh_bisect);
  k_exp_bisect.save("KMeansBisect.vtu");

  return 0;
}
