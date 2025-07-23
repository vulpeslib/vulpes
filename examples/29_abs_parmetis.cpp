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

  constexpr int32_t n_initial_cells = 256;
  constexpr int32_t n_target_agg_cell = 64;

  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh creation/loading
  //----------------------------

  auto dist = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, 0.0}, {1.0, 0.0}, {1., 2.}, {-1., 2.}};
  Mesh2D<double, int32_t> mesh_p =
      polymesher::mesh(dist, n_initial_cells, fixed_points);

  //---------------
  // Test Parmetis on mesh from polymeshed
  //--------------------------

  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;


  auto parm_direct_k = parmetis_agg.agglomerate(
      mesh_p, MethodType::DirectKWay, n_target_agg_cell);

  MeshExporter<Mesh2D<double, int32_t>> exp_p(parm_direct_k);
  exp_p.save("ParmetisDirect.vtu");

  auto parmetis_bisect =
      parmetis_agg.agglomerate(mesh_p, MethodType::BisectNRef, 2);

  MeshExporter<Mesh2D<double, int32_t>> exp_b(parmetis_bisect);
  exp_b.save("ParmetisBisect.vtu");

  return 0;
}
