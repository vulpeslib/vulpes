// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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

// Author: Nicola De March <nicola.demarch@polimi.it>

// Types and utilities shared by the Fisher-Kolmogorov examples. The space
// dimension 'dim' and the model 'modified_fk' are set in fk_physics.hpp.

#ifndef VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_CONFIG_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_CONFIG_HPP_

#include <mpi.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <type_traits>

#include "examples/assembly/fisher-kolmogorov/fk_physics.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace fk_example {

using scalar_t = double;
using index_t = int32_t;
using MeshType = std::conditional_t<
    dim == 2,
    vulpes::geometry::Mesh2D<scalar_t, index_t>,
    vulpes::geometry::Mesh3D<scalar_t, index_t>>;
using ParallelMeshType = vulpes::geometry::ParallelMesh<MeshType>;
using FeSpaceType = vulpes::fe::FeSpaceModalLegendreDQ<dim>;

// "fk_3d", "mfk_2d", ...: used in the names of the output files
inline std::string modelTag() {
  return std::string(modified_fk ? "mfk" : "fk") + "_" + std::to_string(dim) +
         "d";
}

[[noreturn]] inline void abortRun(const std::string& msg) {
  std::cout << "ERROR: " << msg << std::endl;
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::abort();
}

// Seconds elapsed since start on this rank, reduced to the max over all
// ranks (valid on rank 0 only). The barrier waits for every rank to finish
// the timed phase.
inline double maxElapsedTime(
    const std::chrono::steady_clock::time_point& start) {
  MPI_Barrier(MPI_COMM_WORLD);
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  return vulpes::mpi::reduce(elapsed, MPI_MAX, 0);
}

}  // namespace fk_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_CONFIG_HPP_
