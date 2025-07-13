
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

  vulpes::mpi::MpiHandle::init(&argc, &argv);

  constexpr int32_t n_initial_cells = 64;
  constexpr int32_t n_target_agg_cell = 64;

  using namespace vulpes::geometry;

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

  /*
      KMeans -> parallel, base
  */

  //----------------------
  // Mult fact
  //----------------
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans(KMeansAlgType::Parallel);

  Profiler::start("KMeans mult fact");
  auto k_mesh = kmeans.agglomerate(
      mesh, MethodType::MultFactor,
      std::sqrt(4. / (std::numbers::pi * n_target_agg_cell)));
  Profiler::stop("KMeans mult fact");

  MeshExporter k_exp(k_mesh);
  k_exp.save("KMeansMultFact.vtu");

  //----------------------
  // Direct K ways
  //----------------
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans_direct(
      KMeansAlgType::Parallel);

  Profiler::start("KMeans kways");
  auto k_mesh_direct = kmeans_direct.agglomerate(
      mesh, MethodType::DirectKWay, n_target_agg_cell);
  Profiler::stop("KMeans kways");

  MeshExporter k_exp_direct(k_mesh_direct);
  k_exp_direct.save("KMeansDirectKWay.vtu");

  //----------------------
  // Bisect
  //----------------
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans_bisect(
      KMeansAlgType::Parallel);

  Profiler::start("KMeans bisect nref");
  auto k_mesh_bisect = kmeans_bisect.agglomerate(
      mesh, MethodType::BisectNRef,
      static_cast<int32_t>(std::floor(std::log2(n_target_agg_cell))));
  Profiler::stop("KMeans bisect nref");

  MeshExporter k_exp_bisect(k_mesh_bisect);
  k_exp_bisect.save("KMeansBisect.vtu");

  auto j = Profiler::dumpJson();
  std::ostringstream fname;
  fname << "agg_profiling.json";
  std::ofstream ofs(fname.str());
  if (!ofs) {
    std::cerr << "failed to open " << fname.str() << "\n";
  } else {
    ofs << j.dump(2) << std::endl;
  }

  return 0;
}
