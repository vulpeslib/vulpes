#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);

  const int32_t n_initial_cells = std::stoi(argv[1]);
  const int32_t n_target_agg_cell = std::stoi(argv[2]);

  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh creation
  //----------------------------
  const int n = std::sqrt(n_initial_cells);
  Mesh2D<double, int32_t> mesh = mesh2d::rectangle<double, int32_t>(
      {-1.0, -1.0}, {1.0, 1.0}, {n, n}, true);
  // exportMesh(mesh, "ParmetisOriginal.vtu");

  //---------------
  // DirectKWay
  //--------------------------
  Profiler::start("agg");
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;
  auto parm_direct_k = parmetis_agg.agglomerate(
      mesh, MethodType::DirectKWay, n_target_agg_cell)[0];
  // exportMesh(parm_direct_k, "ParmetisDirectKWay.vtu");

  //---------------
  // BisectNRef
  //--------------------------
  const int32_t target_lvl = std::floor(std::log2(n_target_agg_cell));
  std::cout << "target lvl:" << target_lvl << std::endl;
  auto parmetis_bisect =
      parmetis_agg.agglomerate(mesh, MethodType::BisectNRef, target_lvl);
  // for (int i = 0; i < parmetis_bisect.size(); ++i) {
  //   exportMesh(
  //       parmetis_bisect[i], "ParmetisBisectNRef_" + std::to_string(i) +
  //       ".vtu");
  // }

  //---------------
  // MultFact
  //--------------------------
  const auto target_h = std::sqrt(4. / n_target_agg_cell);
  std::cout << "target h:" << target_h << std::endl;
  const auto parmetis_mult =
      parmetis_agg.agglomerate(mesh, MethodType::MultFactor, target_h);
  // for (int i = 0; i < parmetis_mult.size(); ++i) {
  //   exportMesh(parmetis_mult[i], "ParmetisFact_" + std::to_string(i) +
  //   ".vtu");
  // }
  Profiler::stop("agg");
  Profiler::print();
  return 0;
}
