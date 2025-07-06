

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <vulpes/datastructure/crs_map.hpp>
#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>

int32_t ijToID(int32_t i, int32_t j, int32_t ncols) {
  return i * ncols + j;
}

int main(int argc, char* argv[]) {
  using namespace vulpes::geometry;
  using SelfPoint = typename Mesh2D<double, int32_t>::SelfPoint;

  double L = 1.0;
  int32_t N = 10;

  if (argc == 2) {
    N = std::stoi(argv[1]);
  }
  double h = L / N;
  //----------------------
  // Vertex Generation
  //-------------------------
  std::vector<SelfPoint> vertexes;
  vertexes.reserve((N + 1) * (N + 1));

  for (int32_t i = 0; i <= N; i++) {
    for (int32_t j = 0; j <= N; j++) {
      double x = j * h;
      double y = i * h;
      vertexes.emplace_back(x, y);
    }
  }

  //----------------------
  // Cell Connectivity
  //-------------------------
  vulpes::datastructure::CrsMapUncompressed<int32_t> cells;

  for (int32_t i = 0; i < N; i++) {
    for (int32_t j = 0; j < N; j++) {
      int32_t cell_id = ijToID(i, j, N);          // cell ID in N x N grid
      int32_t v00 = ijToID(i, j, N + 1);          // bottom-left
      int32_t v10 = ijToID(i, j + 1, N + 1);      // top-left
      int32_t v11 = ijToID(i + 1, j + 1, N + 1);  // top-right
      int32_t v01 = ijToID(i + 1, j, N + 1);      // bottom-right

      auto& row = cells.getRow(cell_id);
      row.push_back(v00);
      row.push_back(v10);
      row.push_back(v11);
      row.push_back(v01);
    }
  }

  //-------------------------
  // Create Mesh
  //-------------------------
  Mesh2D<double, int32_t> mesh(vertexes, cells);
  MeshExporter k_exp_direct(mesh);
  k_exp_direct.save("Squares" + std::to_string(N) + ".vtu");
}
