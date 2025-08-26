#include <vector>
#include <string>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes::geometry;
  using std::to_string;

  // Numeri di celle desiderati
  std::vector<int> n_cells_list = {200, 500, 1000, 2000, 3000, 4000, 5000, 8000, 10000, 12000, 15000, 20000, 25000};

  // --- Mesh Voronoi 3D ---
  /*for (int n_cells : n_cells_list) {
    const auto distanceR =
        dist3d::HexahedronDistance<double>({1., 1., 1.}, {2., 2., 2.});
    const std::vector<Point<double, 3>> fixed_pts = {};
    const auto [mesh, centroids] = polymesher::mesh(
        distanceR, n_cells, fixed_pts,
        polymesher::PolyMesherParams<double>{
            .max_iter = 1000,
            .clipping_relax = 0.0,
        });
    MeshExporter exporter(mesh);
    exporter.save("mesh_voro_" + to_string(mesh.numCells()) + ".vtu");
  }*/

  // --- Mesh per estrusione ---
  for (int n_cells : n_cells_list) {
    // Calcola la griglia 2D di base per avere circa n_cells celle 3D dopo estrusione
    int n_layers = std::max(1, int(std::round(std::cbrt(n_cells))));
    int n_side = std::max(1, int(std::round(std::sqrt(n_cells / n_layers))));
    // Mesh 2D esagonale
    const auto mesh_2d = polymesher::buildHexagonTessellation<double, int32_t>(
        {0., 0.}, {1., 1.}, {n_side, n_side});
    // Estrudi in 3D
    const auto mesh = Mesh3D<double, int32_t>::extrude(mesh_2d, {0, 1.}, n_layers);
    MeshExporter exporter(mesh);
    exporter.save("mesh_voro_extr_" + to_string(mesh.numCells()) + ".vtu");
  }

  return 0;
}