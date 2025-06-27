

#include <vulpes/geometry/cell.hpp>
#include <vulpes/geometry/distance.hpp>
#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh/mesh_3d.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_vtk_reader.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  // Read the vtu of the statue
  using namespace vulpes::geometry;

  dist3d::HexahedronDistance<double> box({-1.0, -1.0, -1.0}, {1.0, 1.0, 1.0});
  std::vector<Point<double, 3>> fixed_points{
      {-1.0, -1.0, -1.0}, {-1.0, -1.0, 1.0},  {-1.0, 1.0, -1.0},
      {1.0, -1.0, -1.0},  {1.0, 1.0, 1.0}, {1.0, 1.0, -1.0},
      {1.0, -1.0, 1.0},  {-1.0, 1.0, 1.0}};

  auto mesh = polymesher::mesh(box, 100, fixed_points);

  size_t n_cells = mesh.numCells();

  std::vector<Cell3D<double, int32_t>> cell_v;
  cell_v.reserve(n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    /*
    
    There's some error in the Cell3D constructor
    
    */
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  Eigen::Matrix<double, 3, Eigen::Dynamic> centroid_mat(3, n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    centroid_mat.col(i) = cell_v[i].barycenter();
  }

  // Perfomrm kmeans

  KMeansNaive<double, 3> kmeans(
      Eigen::Map<const Eigen::Matrix<double, 3, -1>>(
          centroid_mat.data(), centroid_mat.rows(), centroid_mat.cols()),
      30, 10e6);
  kmeans.fit();

  auto labels = kmeans.getLabels();
  std::vector<int32_t> label_i32;
  std::transform(
      labels.begin(), labels.end(), label_i32.begin(),
      [](size_t elem) { return static_cast<int32_t>(elem); });

  auto agg_mesh = mesh.agglomerate(label_i32);

  // Save the agglomerated mesh
  MeshExporter exp(agg_mesh);
  exp.save("AgglomeratedStatue.vtu");
  return 0;
}
