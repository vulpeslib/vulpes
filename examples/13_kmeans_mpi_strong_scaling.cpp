// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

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

constexpr int NUM_CELLS = 100000;

int main(int argc, char* argv[]) {
  vulpes::mpi::MpiHandle::init(&argc, &argv);

  const auto my_rank = vulpes::mpi::rank();
  const auto comm_sz = vulpes::mpi::size();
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

    mesh = polymesher::mesh(dist, NUM_CELLS, fixed_points);

    n_cells = mesh.numCells();
    std::cout << "Num cells: " << n_cells << std::endl;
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

  Profiler::start("ParallelKMeans initialization");
  ParallelKMeansElkan<double, 2> kmeans(centroid_mat, K, max_iter, tol, seed);
  Profiler::stop("ParallelKMeans initialization");

  Profiler::start("ParallelKMeans fit");
  kmeans.fit();
  Profiler::stop("ParallelKMeans fit");

  if (my_rank == 0) {
    Profiler::print();
    auto init_time = Profiler::getDuration("ParallelKMeans initialization");
    auto fit_time = Profiler::getDuration("ParallelKMeans fit");
    std::cout << init_time << "  " << fit_time << std::endl;
    std::ofstream ofs("./build/StrongScaling.log", std::ios::app);
    if (!ofs) {
      std::cerr << "Impossibile aprire il file" << std::endl;
    }
    { ofs << comm_sz << ' ' << init_time << ' ' << fit_time << std::endl; }
  }

  return 0;
}
