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
  auto dist = dist2d::RectangleDistance<double>({-1.0, -1.0}, {1.0, 1.0});

  std::vector<Point<double, 2>> fixed_points = {
      {-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
  Mesh2D<double, int32_t> mesh =
      polymesher::mesh(dist, n_initial_cells, fixed_points);
  
  MeshExporter exp(mesh);
  exp.save("ParmetisOriginal.vtu");
  //---------------
  // DirectKWay
  //--------------------------
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agg;

  auto parm_direct_k =
      parmetis_agg.agglomerate(mesh, MethodType::DirectKWay, n_target_agg_cell);

  MeshExporter<Mesh2D<double, int32_t>> exp_p(parm_direct_k);
  exp_p.save("ParmetisDirectKWay.vtu");

  //---------------
  // BisectNRef
  //--------------------------
  auto parmetis_bisect = parmetis_agg.agglomerate(
      mesh, MethodType::BisectNRef,
      static_cast<int32_t>(std::floor(std::log2(n_target_agg_cell))));

  MeshExporter<Mesh2D<double, int32_t>> exp_b(parmetis_bisect);
  exp_b.save("ParmetisBisectNRef.vtu");

  //---------------
  // MultFact
  //--------------------------
  /*
  ParmetisAgglomeration<Mesh2D<double, int32_t>> parmetis_agglomeration;
  auto parmetis_mult_fact = parmetis_agglomeration.agglomerate(
      mesh, MethodType::MultFactor,
      std::sqrt(4. / (std::numbers::pi * n_target_agg_cell)));

  MeshExporter<Mesh2D<double, int32_t>> exp_m(parmetis_mult_fact);
  exp_m.save("ParmetisMultFact.vtu");
 */
  return 0;
}
