#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  //-------------------------------
  // Options
  //----------------------------
  const int32_t n_initial_cells = std::stoi(argv[1]);
  const int32_t n_target_agg_cell = std::stoi(argv[2]);

  std::string model_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";

  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh creation
  //----------------------------
  const int n = std::sqrt(n_initial_cells);
  Mesh2D<double, int32_t> mesh = mesh2d::rectangle<double, int32_t>(
      {-1.0, -1.0}, {1.0, 1.0}, {n, n}, true);
  exportMesh(mesh, "GNNOriginal.vtu");

  //---------------
  // BisectNRef
  //--------------------------
  Profiler::start("agg");
  const int32_t target_lvl = std::floor(std::log2(n_target_agg_cell));
  std::cout << "target lvl:" << target_lvl << std::endl;
  GNNAgglomeration<Mesh2D<double, int32_t>> gnn_agg(model_dir, SAGEType::Base);
  auto gnn_bisect =
      gnn_agg.agglomerate(mesh, MethodType::BisectNRef, target_lvl, true);

  // for (int i = 0; i < gnn_bisect.size(); ++i) {
  //   exportMesh(gnn_bisect[i], "SageBisectNRef_" + std::to_string(i) + ".vtu");
  // }

  //---------------
  // MultFact
  //--------------------------
  const auto target_h = std::sqrt(4. / n_target_agg_cell);
  std::cout << "target h:" << target_h << std::endl;
  auto gnn_mult_fact =
      gnn_agg.agglomerate(mesh, MethodType::MultFactor, target_h, true);

  // for (int i = 0; i < gnn_mult_fact.size(); ++i) {
  //   exportMesh(gnn_mult_fact[i], "SageMultFact_" + std::to_string(i) + ".vtu");
  // }
  Profiler::stop("agg");
  Profiler::print();
  return 0;
}
