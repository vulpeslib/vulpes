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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

// MPI-specific execution details for the MPI Laplacian DG examples.
// Configuration parsing (JSON + CLI) is shared with the sequential
// Laplacian examples via examples/assembly/laplacian/lap_common.hpp
// (LapMpiConfigResolved / parseMpiLapParameters / printUsageMpi). This file
// only keeps what genuinely differs under MPI: aborting the whole job on
// error, and the dimension-specific mesh-kind option lists.
//
// The MPI examples are single-run solves (one mesh per run), not
// convergence studies: the coarsest mesh in a convergence hierarchy caps
// the usable MPI rank count, and building agglomerated hierarchies is too
// expensive to do routinely under MPI. See README.md for details and
// known limitations.

#ifndef VULPES_EXAMPLES_LAPLACIAN_MPI_LAP_MPI_COMMON_HPP_
#define VULPES_EXAMPLES_LAPLACIAN_MPI_LAP_MPI_COMMON_HPP_

#include <cstdlib>
#include <iostream>

#include "examples/assembly/laplacian/lap_common.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace lap_mpi_example {

[[noreturn]] inline void abortMpi() {
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::abort();
}

inline void printMeshKindOptions2DMpi() {
  std::cout
      << "Available 2D MPI mesh kinds:\n"
      << "  tria          : structured cartesian triangular elements, "
         "nel x nel cells\n"
      << "  sqr           : structured cartesian square elements, nel x "
         "nel cells\n"
      << "  poly_meshes   : single polygonal mesh, test/data/mesh/"
         "Mesh_P_<nel>.vtk\n"
      << "                  (nel selects the file: one of 8, 16, 20, 32, "
         "64, 128, 256, 512, 1024, 2048)\n"
      << "  kway_kmeans   : k-means direct k-way agglomeration, target "
         "nel*nel groups\n"
      << "  bisect_kmeans : k-means bisection agglomeration, nel bisection "
         "levels\n"
      << "  bisect_gnn    : GNN-based bisection agglomeration, nel "
         "bisection levels\n"
      << "  load_file     : read mesh_file directly (.vtk or .vtu); nel is "
         "ignored\n\n"
      << "  NOT yet supported: 'kway_metis', 'bisect_metis' (ParMETIS "
         "agglomeration)\n"
      << "  and periodic mesh kinds. See README.md for why.\n"
      << std::endl;
}

inline void printMeshKindOptions3DMpi() {
  std::cout
      << "Available 3D MPI mesh kinds:\n"
      << "  tet       : structured cartesian tetrahedral elements, nel x "
         "nel x nel cells\n"
      << "  hexa      : structured cartesian hexahedral elements, nel x "
         "nel x nel cells\n"
      << "  cart      : alias for 'hexa'\n"
      << "  poly      : pre-tetrahedralized mesh, test/data/mesh/"
         "mesh_tet_<nel>p.vtu\n"
      << "              (nel selects the file: one of 48, 384, 1296, "
         "3072)\n"
      << "  load_file : read mesh_file directly (a full 3D .vtu mesh); nel "
         "is ignored\n\n"
      << "  NOT yet supported: ParMETIS agglomerated meshes. See "
         "README.md for why.\n"
      << std::endl;
}

inline void printUsage2DMpi(const char* prog) {
  lap_example::printUsageMpi(prog);
  printMeshKindOptions2DMpi();
}

inline void printUsage3DMpi(const char* prog) {
  lap_example::printUsageMpi(prog);
  printMeshKindOptions3DMpi();
}

}  // namespace lap_mpi_example

#endif  // VULPES_EXAMPLES_LAPLACIAN_MPI_LAP_MPI_COMMON_HPP_
