// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#ifndef VULPES_LA_BOOMER_AMG_HPP_
#define VULPES_LA_BOOMER_AMG_HPP_

namespace vulpes {
namespace la {

struct DataBoomerAMG {
  /**
   * Defines the available relaxation types for BoomerAMG.
   */
  enum class RelaxationType {
    Jacobi,
    sequentialGaussSeidel,
    seqboundaryGaussSeidel,
    SORJacobi,
    backwardSORJacobi,
    symmetricSORJacobi,
    l1scaledSORJacobi,
    GaussianElimination,
    l1GaussSeidel,
    backwardl1GaussSeidel,
    CG,
    Chebyshev,
    FCFJacobi,
    l1scaledJacobi,
    None
  };

  /**
   * Set this flag to true if you have a symmetric system matrix and you
   * want to use a solver which assumes a symmetric preconditioner like
   * CG.
   */
  bool symmetric_operator = false;

  /**
   * Threshold of when nodes are considered strongly connected. See
   * HYPRE_BoomerAMGSetStrongThreshold(). Recommended values are 0.25 for
   * 2d and 0.5 for 3d problems, but it is problem dependent.
   */
  double strong_threshold = 0.25;

  /**
   * If set to a value smaller than 1.0 then diagonally dominant parts of
   * the matrix are treated as having no strongly connected nodes. If the
   * row sum weighted by the diagonal entry is bigger than the given
   * value, it is considered diagonally dominant. This feature is turned
   * of by setting the value to 1.0. This is the default as some matrices
   * can result in having only diagonally dominant entries and thus no
   * multigrid levels are constructed. The default in BoomerAMG for this
   * is 0.9. When you try this, check for a reasonable number of levels
   * created.
   */
  double max_row_sum = 0.9;

  /**
   * Number of levels of aggressive coarsening. Increasing this value
   * reduces the construction time and memory requirements but may
   * decrease effectiveness.
   */
  unsigned int aggressive_coarsening_num_levels = 0;

  /**
   * Setting this flag to true produces debug output from HYPRE, when the
   * preconditioner is constructed.
   */
  bool output_details = false;

  /**
   * Choose relaxation type up.
   */
  RelaxationType relaxation_type_up = RelaxationType::SORJacobi;

  /**
   * Choose relaxation type down.
   */
  RelaxationType relaxation_type_down = RelaxationType::SORJacobi;

  /**
   * Choose relaxation type coarse.
   */
  RelaxationType relaxation_type_coarse = RelaxationType::GaussianElimination;

  /**
   * Choose number of sweeps on coarse grid.
   */
  unsigned int n_sweeps_coarse = 1;

  /**
   * Choose BommerAMG tolerance.
   */
  double tol = 0.0;

  /**
   * Choose BommerAMG maximum number of cycles.
   */
  unsigned int max_iter = 1;

  /**
   * Defines whether a w-cycle should be used instead of the standard
   * setting of a v-cycle.
   */
  bool w_cycle = false;
};


}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_BOOMER_AMG_HPP_
