#include <iostream>
#include <vector>

#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLPolyDataWriter.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/utils/mpi_wrappers.hpp>
#include <vulpes/utils/profiler.hpp>

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);

  const auto my_rank = vulpes::mpi::rank();

  using namespace vulpes::geometry;

  Eigen::Matrix<double, 2, Eigen::Dynamic> centroid_mat;
  Mesh2D<double, int32_t> mesh;
  size_t n_cells;

  // First rank loads data
  if (my_rank == 0) {
    // Mesh generation
    auto dist_rect = dist2d::RectangleDistance<double>({-1.0, 0}, {1.0, 2.0});
    auto dist_circle1 = dist2d::CircleDistance<double>({-1, 2}, 1);
    auto dist_circle2 = dist2d::CircleDistance<double>({1, 2}, 1);
    auto dist = dist_rect | dist_circle1 | dist_circle2;

    std::vector<Point<double, 2>> fixed_points = {
        {-1.0, 0.0}, {1.0, 0.0}, {1, 1}, {-1, 1}, {0, 2}};

    mesh = polymesher::mesh(dist, 50000, fixed_points);

    n_cells = mesh.numCells();

    std::vector<Cell2D<double>> cell_v;
    cell_v.reserve(n_cells);
    for (size_t i = 0; i < n_cells; i++) {
      cell_v.emplace_back(mesh, i, CellInitBarycenter);
    }

    centroid_mat.resize(2, n_cells);
    for (size_t i = 0; i < n_cells; i++) {
      centroid_mat.col(i) = cell_v[i].barycenter();
    }
  }

  // KMeans clustering
  size_t K = 10;
  size_t max_iter = 1000;
  double tol = 10e-12;
  int seed = 0;
  MPI_Barrier(MPI_COMM_WORLD);
  ParallelKMeansElkan<double, 2> kmeans(centroid_mat, K, max_iter, tol, seed);
  kmeans.fit();

  if (my_rank == 0) {
    Profiler::print();
  }

  auto j = Profiler::dumpJson();
  // Creare il nome del file
  std::ostringstream file_name;
  file_name << "profile_rank_" << my_rank << ".json";
  // aprire il file di output
  std::ofstream ofs(file_name.str());

  if (ofs) {
    ofs << j.dump(2) << std::endl;
    std::cout << "Rank " << my_rank << " wrote profiling data to "
              << file_name.str() << std::endl;
  } else {
    std::cerr << "Impossibile aprire il file" << std::endl;
  }

  return 0;
}
