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

#ifndef VULPES_LA_GAMG_HPP_
#define VULPES_LA_GAMG_HPP_

#include <cassert>
#include <cmath>
#include <type_traits>

#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace la {

/**
 * Options of the PETSc smoothed aggregation algebraic multigrid (PCGAMG).
 *
 * The smoother is the PETSc default (Chebyshev with Jacobi), which is
 * symmetric and can be used with CG.
 *
 * @note For DG discretizations GAMG needs the near null space of the operator
 * (e.g. the constant function for the Laplacian): set it on the matrix with
 * SparseMatrix::setNearNullSpace() before LinearSolver::setOperators().
 */
struct DataGAMG {
  /**
   * Relative threshold to drop the weak edges of the graph used for the
   * aggregation, see PCGAMGSetThreshold(). 0.0 keeps all the nonzero edges,
   * negative values keep also the zero ones. Typical values are 0.0 - 0.08.
   */
  double threshold = 0.0;

  /**
   * Number of smoothing steps of the tentative prolongator, see
   * PCGAMGSetNSmooths(). 1 gives smoothed aggregation, 0 plain aggregation.
   */
  unsigned int n_smooths = 1;

  /**
   * Number of levels with aggressive coarsening, see
   * PCGAMGSetAggressiveLevels(). It reduces the setup time and the memory
   * but may weaken the preconditioner.
   */
  unsigned int aggressive_levels = 1;

  /**
   * Maximum number of equations on the coarsest level, see
   * PCGAMGSetCoarseEqLim().
   */
  unsigned int coarse_eq_limit = 1000;

  /**
   * Use point-block Jacobi (PCPBJACOBI) in the Chebyshev smoother of every
   * level instead of Jacobi: the diagonal blocks of the size of the matrix
   * block size (e.g. the dofs of a DG cell, see the aij_block_size of
   * SparseMatrix) are inverted exactly. On the coarse levels the block size
   * is the number of near null space vectors.
   */
  bool point_block_smoother = false;

  /**
   * Reuse the prolongators when the operator changes its values but not its
   * sparsity pattern (e.g. a linearized operator at every time step), see
   * PCGAMGSetReuseInterpolation(): only the coarse operators are recomputed.
   */
  bool reuse_interpolation = false;
};

/**
 * @brief Coefficients of a constant function in a modal DG space
 *
 * The constant is represented exactly by the first basis function of each
 * cell, which is the constant mode of the modal Legendre basis, so the
 * coefficients are computed cell by cell without solving any system. Only
 * the coefficients of the owned cells are set (the others are zero). Typical
 * use: near null space of the Laplacian for algebraic multigrid (see
 * la::SparseMatrix::setNearNullSpace()).
 *
 * @param cell_manager Cell manager of the modal FE space
 * @param dof_handler The DOF handler
 * @param value The constant value
 * @return Modal coefficients of the constant function
 */
template <typename CellManagerType, typename DofHandlerType>
Vector constantModalCoefficients(
    CellManagerType& cell_manager,
    const DofHandlerType& dof_handler,
    double value = 1.0) {
  const auto& mesh = cell_manager.getMesh();
  const auto& fe_space = cell_manager.getFeSpace();
  const auto& constant_mode = fe_space.getBasisFast()[0];
  using Point = typename std::decay_t<decltype(mesh)>::SelfPoint;
  const double mode_value = constant_mode.evaluate(Point::Zero());
  assert(
      std::abs(constant_mode.evaluate(Point::Ones()) - mode_value) <=
          1e-12 * std::abs(mode_value) &&
      "the first basis function must be the constant mode");

  const auto n_cells = [&]() {
    if constexpr (std::decay_t<decltype(mesh)>::parallel()) {
      return mesh.nOwnedCells();
    } else {
      return mesh.numCells();
    }
  }();
  Vector coeffs(dof_handler);
  for (std::decay_t<decltype(n_cells)> cell_id = 0; cell_id < n_cells;
       ++cell_id) {
    cell_manager.getCell(cell_id);  // builds the mapping if needed
    // Same basis scaling as the integrators (IntegratorBase::
    // applyBasisScaling): physical basis = reference basis / sqrt(det J)
    double basis_value = mode_value;
    if constexpr (std::decay_t<decltype(fe_space)>::needBasisScaling()) {
      basis_value /=
          std::sqrt(cell_manager.getMapping(cell_id)->jacobianDet({}));
    }
    coeffs.setValue(
        dof_handler.getCellToDof()[cell_id][0], value / basis_value);
  }
  coeffs.compress();
  return coeffs;
}

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_GAMG_HPP_
