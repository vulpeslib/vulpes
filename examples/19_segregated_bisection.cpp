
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
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  std::string model_dir = "/workspaces/vulpes/vulpes/geometry/gnn_models/";
  using namespace vulpes::geometry;

  //-------------------------------
  // Mesh loading
  //----------------------------

  std::string mesh_name =
      "/workspaces/vulpes/vulpes/geometry/mesh_examples/inclusions_4.vtk";
  Mesh2D<double, int32_t> mesh_incl = mesh2d::read<double, int32_t>(mesh_name);

  //-----------------------
  // Test segregated bisection
  //----------------------------
  KMeansAgglomeration<Mesh2D<double, int32_t>> kmeans_agg(KMeansAlgType::Base);
  auto seg_agg_mesh =
      kmeans_agg.agglomerate(mesh_incl, MethodType::SegregateBisection, 0.25)
          .back();

  MeshExporter<Mesh2D<double, int32_t>> exp_inc(seg_agg_mesh);
  exp_inc.save("GNNSegregatedBisection.vtu");

  return 0;
}
